#!/usr/bin/env python3
"""
基于 GStreamer 的 WebRTC 摄像头管理器
提供与 RealSenseCameraManager 相同的接口，同时支持视频显示

用法:
    from gst_camera_manager import GStreamerWebRTCCameraManager
    
    camera = GStreamerWebRTCCameraManager(ws_url="ws://192.168.10.123:8555/quad_tile")
    img = camera.get_image()  # 获取 RGB 图像 (H, W, 3), uint8
    camera.stop()
"""

import sys
sys.path.append("/usr/lib/python3/dist-packages")

import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstWebRTC', '1.0')
gi.require_version('GstSdp', '1.0')
gi.require_version('GstApp', '1.0')
from gi.repository import Gst, GstWebRTC, GstSdp, GstApp, GLib
import asyncio
import websockets
import json
import threading
import queue
import numpy as np
from typing import Optional

# 尝试导入 OpenCV（可选，用于显示）
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class GStreamerWebRTCCameraManager:
    """
    基于 GStreamer 的 WebRTC 摄像头管理器
    提供与 RealSenseCameraManager 相同的接口
    """
    
    def __init__(self, ws_url: str, show_video: bool = True, timeout: float = 10.0, 
                 quad_tile_view: int = 0):
        """
        初始化 GStreamer WebRTC 摄像头管理器
        
        Args:
            ws_url: WebSocket URL，例如 "ws://192.168.10.123:8555/quad_tile"
            show_video: 是否显示视频窗口（使用 GStreamer autovideosink）
            timeout: 连接超时时间（秒）
            quad_tile_view: 如果是四宫格图像，选择使用哪个视角 (0=左上, 1=右上, 2=左下, 3=右下)
        """
        self.ws_url = ws_url
        self.show_video = show_video
        self.timeout = timeout
        self.quad_tile_view = quad_tile_view  # 0-3: 左上、右上、左下、右下
        
        # 图像队列：用于在线程间传递图像
        self._image_queue = queue.Queue(maxsize=1)
        
        # 控制标志
        self._stop_event = threading.Event()
        self._connected = False
        self._last_image = None
        
        # GStreamer 对象
        self.pipeline = None
        self.webrtcbin = None
        self.appsink = None
        self.videosink = None
        self.glib_loop = None
        self.ws_conn = None
        self.ws_loop = asyncio.new_event_loop()
        
        # 初始化 GStreamer
        Gst.init(None)
        
        # 启动后台线程运行 asyncio 事件循环
        self._ws_thread = threading.Thread(target=self._run_ws_loop, daemon=True)
        self._ws_thread.start()
        
        # 等待连接建立
        print("⏳ 等待 WebRTC 连接建立...")
        import time
        time.sleep(2)
    
    def _run_ws_loop(self):
        """在独立线程中运行 WebSocket 事件循环"""
        asyncio.set_event_loop(self.ws_loop)
        try:
            self.ws_loop.run_until_complete(self._ws_task())
        except Exception as e:
            print(f"❌ WebSocket 错误: {e}")
    
    async def _ws_task(self):
        """WebSocket 连接和消息处理"""
        print(f"🔌 连接到 {self.ws_url} ...")
        try:
            async with websockets.connect(self.ws_url) as ws:
                self.ws_conn = ws
                print("✅ WebSocket 已连接，等待服务器 offer...")
                
                async for raw in ws:
                    if self._stop_event.is_set():
                        break
                    
                    try:
                        msg = json.loads(raw)
                    except Exception:
                        continue
                    
                    t = msg.get("type", "")
                    data = msg.get("data", {})
                    
                    if t == "sdp":
                        sdp_type = data.get("type", "")
                        sdp_text = data.get("sdp", "")
                        if sdp_type == "offer":
                            GLib.idle_add(self._handle_server_offer, sdp_text)
                    
                    elif t == "ice":
                        candidate = data.get("candidate", "")
                        mline = data.get("sdpMLineIndex", 0)
                        GLib.idle_add(self._handle_remote_ice, candidate, mline)
        
        except Exception as e:
            print(f"❌ WebSocket 连接错误: {e}")
    
    def _handle_server_offer(self, sdp_text):
        """处理服务器发送的 SDP offer"""
        print(f"📥 设置远程 offer...")
        _, sdpmsg = GstSdp.SDPMessage.new_from_text(sdp_text)
        offer = GstWebRTC.WebRTCSessionDescription.new(
            GstWebRTC.WebRTCSDPType.OFFER, sdpmsg
        )
        promise = Gst.Promise.new_with_change_func(self._on_remote_desc_set, self.webrtcbin, None)
        self.webrtcbin.emit("set-remote-description", offer, promise)
        return False
    
    def _on_remote_desc_set(self, promise, webrtcbin, _):
        """远程描述设置完成，创建 answer"""
        promise.wait()
        print("📤 创建 answer...")
        promise2 = Gst.Promise.new_with_change_func(self._on_answer_created, webrtcbin, None)
        webrtcbin.emit("create-answer", None, promise2)
    
    def _on_answer_created(self, promise, webrtcbin, _):
        """Answer 创建完成，发送给服务器"""
        promise.wait()
        reply = promise.get_reply()
        answer = reply.get_value("answer")
        
        promise2 = Gst.Promise.new()
        webrtcbin.emit("set-local-description", answer, promise2)
        promise2.interrupt()
        
        sdp = answer.sdp.as_text()
        print(f"📤 发送 answer...")
        msg = json.dumps({"type": "sdp", "data": {"type": "answer", "sdp": sdp}})
        asyncio.run_coroutine_threadsafe(self.ws_conn.send(msg), self.ws_loop)
    
    def _handle_remote_ice(self, candidate, mlineindex):
        """处理远程 ICE 候选"""
        self.webrtcbin.emit("add-ice-candidate", mlineindex, candidate)
        return False
    
    def _on_ice_candidate(self, element, mlineindex, candidate):
        """发送本地 ICE 候选到服务器"""
        msg = json.dumps({
            "type": "ice",
            "data": {"sdpMLineIndex": mlineindex, "candidate": candidate}
        })
        asyncio.run_coroutine_threadsafe(self.ws_conn.send(msg), self.ws_loop)
    
    def _on_pad_added(self, element, pad):
        """当 webrtcbin 添加 pad 时调用"""
        caps = pad.get_current_caps()
        if not caps:
            pad.connect("notify::caps", lambda p, _: self._link_pad(p))
            return
        self._link_pad(pad)
    
    def _link_pad(self, pad):
        """链接视频 pad 到处理 pipeline"""
        caps = pad.get_current_caps()
        if not caps:
            pad.connect("notify::caps", lambda p, _: self._link_pad(p))
            return
        
        struct = caps.get_structure(0)
        media = struct.get_string("media")
        enc = struct.get_string("encoding-name")
        
        print(f"🔗 链接 pad: media={media}, encoding={enc}")
        
        if media != "video":
            print(f"⚠️  跳过非视频流: {media}")
            return
        
        # 创建解码 pipeline
        if enc == "H264":
            depay = Gst.ElementFactory.make("rtph264depay", None)
            parse = Gst.ElementFactory.make("h264parse", None)
            decode = Gst.ElementFactory.make("avdec_h264", None)
        elif enc == "VP8":
            depay = Gst.ElementFactory.make("rtpvp8depay", None)
            parse = Gst.ElementFactory.make("identity", None)
            decode = Gst.ElementFactory.make("vp8dec", None)
        elif enc == "VP9":
            depay = Gst.ElementFactory.make("rtpvp9depay", None)
            parse = Gst.ElementFactory.make("identity", None)
            decode = Gst.ElementFactory.make("vp9dec", None)
        else:
            print(f"❌ 不支持的视频编码: {enc}")
            return
        
        convert = Gst.ElementFactory.make("videoconvert", None)
        
        # 创建 appsink 用于提取帧数据
        self.appsink = Gst.ElementFactory.make("appsink", "appsink")
        self.appsink.set_property("emit-signals", True)
        self.appsink.set_property("max-buffers", 1)
        self.appsink.set_property("drop", True)  # 丢弃旧帧，只保留最新
        
        # 设置 appsink 的 caps 为 BGR 格式，确保输出格式一致
        caps = Gst.Caps.from_string("video/x-raw,format=BGR")
        self.appsink.set_property("caps", caps)
        
        self.appsink.connect("new-sample", self._on_new_sample)
        
        # 如果启用显示，创建 videosink
        if self.show_video:
            self.videosink = Gst.ElementFactory.make("autovideosink", None)
            self.videosink.set_property("sync", False)
        
        # 先添加所有基础元素到 pipeline
        elements = [depay, parse, decode, convert]
        for el in elements:
            self.pipeline.add(el)
        
        # 根据是否显示视频，设置不同的 pipeline
        if self.show_video:
            # 使用 tee 分流：一路到 appsink，一路到 videosink
            tee = Gst.ElementFactory.make("tee", None)
            queue1 = Gst.ElementFactory.make("queue", None)
            queue2 = Gst.ElementFactory.make("queue", None)
            
            # 添加分流元素到 pipeline
            self.pipeline.add(tee)
            self.pipeline.add(queue1)
            self.pipeline.add(queue2)
            self.pipeline.add(self.appsink)
            self.pipeline.add(self.videosink)
            
            # 同步所有元素状态
            for el in elements + [tee, queue1, queue2, self.appsink, self.videosink]:
                el.sync_state_with_parent()
            
            # 链接基础 pipeline: depay -> parse -> decode -> convert
            depay.link(parse)
            parse.link(decode)
            decode.link(convert)
            
            # 链接分流: convert -> tee
            convert.link(tee)
            
            # 链接 appsink 分支: tee -> queue1 -> appsink
            tee.link(queue1)
            queue1.link(self.appsink)
            
            # 链接 videosink 分支: tee -> queue2 -> videosink
            tee.link(queue2)
            queue2.link(self.videosink)
        else:
            # 只使用 appsink
            self.pipeline.add(self.appsink)
            
            # 同步所有元素状态
            for el in elements + [self.appsink]:
                el.sync_state_with_parent()
            
            # 链接基础 pipeline: depay -> parse -> decode -> convert -> appsink
            depay.link(parse)
            parse.link(decode)
            decode.link(convert)
            convert.link(self.appsink)
        
        # 最后链接 pad（必须在所有元素都添加到 pipeline 之后）
        ret = pad.link(depay.get_static_pad("sink"))
        if ret != Gst.PadLinkReturn.OK:
            print(f"❌ Pad 链接失败: {ret}")
            return
        
        print(f"✅ {enc} 视频 pipeline 已链接!")
        self._connected = True
    
    def _on_new_sample(self, appsink):
        """当 appsink 收到新样本时调用"""
        sample = appsink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.ERROR
        
        buffer = sample.get_buffer()
        caps = sample.get_caps()
        structure = caps.get_structure(0)
        
        # 获取图像尺寸和格式
        width = structure.get_int("width").value
        height = structure.get_int("height").value
        format_str = structure.get_string("format").value if structure.has_field("format") else "unknown"
        
        # 提取数据
        success, map_info = buffer.map(Gst.MapFlags.READ)
        if not success:
            return Gst.FlowReturn.ERROR
        
        try:
            # 创建 numpy 数组
            img_data = np.frombuffer(map_info.data, dtype=np.uint8)
            buffer_size = len(img_data)
            expected_size = height * width * 3  # BGR24 格式
            
            # 验证 buffer 大小
            if buffer_size != expected_size:
                # 计算实际可能的尺寸（考虑 stride/padding）
                # 尝试推断实际的宽度（可能有 stride）
                possible_width = buffer_size // (height * 3)
                if possible_width >= width and (possible_width * height * 3) == buffer_size:
                    # 有 stride，使用实际宽度
                    img_bgr = img_data.reshape((height, possible_width, 3))
                    # 裁剪到实际宽度
                    img_bgr = img_bgr[:, :width, :]
                else:
                    # 尝试其他可能的尺寸组合
                    print(f"⚠️  Buffer 大小不匹配: 期望 {expected_size}, 实际 {buffer_size}, 格式 {format_str}")
                    print(f"   尺寸: {width}x{height}, 尝试推断...")
                    # 尝试计算实际尺寸
                    total_pixels = buffer_size // 3
                    if total_pixels > 0:
                        # 尝试找到最接近的尺寸
                        possible_height = total_pixels // width
                        if possible_height > 0 and (possible_height * width * 3) == buffer_size:
                            img_bgr = img_data.reshape((possible_height, width, 3))
                            if possible_height > height:
                                img_bgr = img_bgr[:height, :, :]
                        else:
                            print(f"   无法推断尺寸，跳过此帧")
                            return Gst.FlowReturn.ERROR
                    else:
                        print(f"   无法处理，跳过此帧")
                        return Gst.FlowReturn.ERROR
            else:
                # 大小匹配，直接 reshape
                img_bgr = img_data.reshape((height, width, 3))
            
            # 转换为 RGB（与 RealSense 格式一致）
            if CV2_AVAILABLE:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            else:
                # 手动转换 BGR -> RGB
                img_rgb = img_bgr[:, :, ::-1]
            
            # 处理四宫格图像：如果是四宫格格式，提取单个视角
            img_rgb = self._extract_quad_tile_view(img_rgb)
            
            # 放入队列（非阻塞，丢弃旧帧）
            try:
                self._image_queue.put_nowait(img_rgb)
                self._last_image = img_rgb
            except queue.Full:
                try:
                    self._image_queue.get_nowait()
                    self._image_queue.put_nowait(img_rgb)
                    self._last_image = img_rgb
                except queue.Empty:
                    pass
        
        except Exception as e:
            print(f"⚠️  处理图像时出错: {e}, 格式: {format_str}, 尺寸: {width}x{height}, buffer 大小: {buffer_size}")
            return Gst.FlowReturn.ERROR
        finally:
            buffer.unmap(map_info)
        
        return Gst.FlowReturn.OK
    
    def _extract_quad_tile_view(self, img: np.ndarray) -> np.ndarray:
        """
        从四宫格图像中提取单个视角
        
        Args:
            img: 输入图像，可能是四宫格格式 (2H, 2W, 3) 或单个视角 (H, W, 3)
        
        Returns:
            提取的单个视角图像 (H, W, 3)
        """
        h, w = img.shape[:2]
        
        # 检测是否是四宫格：如果高度和宽度都比较大，且比例接近 2:1 或 1:2
        # 四宫格通常是 2x2 布局，所以总尺寸是单个视角的 2 倍
        is_quad_tile = False
        
        # 检查是否是明显的四宫格格式
        # 如果图像很大（比如 > 1000 像素），可能是四宫格
        if h > 1000 and w > 1000:
            # 尝试检测是否是 2x2 布局
            # 检查是否可以均匀分割
            if h % 2 == 0 and w % 2 == 0:
                # 可能是四宫格，提取指定视角
                tile_h = h // 2
                tile_w = w // 2
                
                # 根据 quad_tile_view 选择视角
                # 0: 左上, 1: 右上, 2: 左下, 3: 右下
                if self.quad_tile_view == 0:  # 左上
                    return img[0:tile_h, 0:tile_w, :]
                elif self.quad_tile_view == 1:  # 右上
                    return img[0:tile_h, tile_w:w, :]
                elif self.quad_tile_view == 2:  # 左下
                    return img[tile_h:h, 0:tile_w, :]
                elif self.quad_tile_view == 3:  # 右下
                    return img[tile_h:h, tile_w:w, :]
        
        # 如果不是四宫格或尺寸正常，直接返回原图
        return img
    
    def get_image(self) -> Optional[np.ndarray]:
        """
        获取图像（与 RealSenseCameraManager 接口一致）
        
        Returns:
            numpy array in RGB format (H, W, 3), uint8, 或 None 如果相机不可用
        """
        if self._stop_event.is_set():
            return None
        
        # 尝试从队列获取最新图像
        try:
            img = self._image_queue.get_nowait()
            return img
        except queue.Empty:
            # 如果队列为空，返回最后一帧（如果有）
            return self._last_image
    
    def start(self):
        """启动 GStreamer pipeline"""
        if self.pipeline is None:
            # 创建 pipeline
            self.pipeline = Gst.Pipeline.new("webrtc-recv")
            self.webrtcbin = Gst.ElementFactory.make("webrtcbin", "recv")
            
            if not self.webrtcbin:
                print("❌ webrtcbin 缺失 — 请安装 gstreamer1.0-plugins-bad")
                return False
            
            self.webrtcbin.set_property("bundle-policy", GstWebRTC.WebRTCBundlePolicy.MAX_BUNDLE)
            self.webrtcbin.set_property("stun-server", "stun://stun.l.google.com:19302")
            self.pipeline.add(self.webrtcbin)
            
            # 连接信号
            self.webrtcbin.connect("on-ice-candidate", self._on_ice_candidate)
            self.webrtcbin.connect("pad-added", self._on_pad_added)
            self.webrtcbin.connect("notify::ice-connection-state", self._on_ice_state)
            self.webrtcbin.connect("notify::connection-state", self._on_connection_state)
            
            # 设置 bus
            self.glib_loop = GLib.MainLoop()
            bus = self.pipeline.get_bus()
            bus.add_signal_watch()
            bus.connect("message", self._on_gst_message, self.glib_loop)
            
            # 启动 pipeline
            self.pipeline.set_state(Gst.State.PLAYING)
            print("▶️  Pipeline 运行中，等待服务器 offer...")
            
            # 在独立线程中运行 GLib main loop
            self._glib_thread = threading.Thread(target=self._run_glib_loop, daemon=True)
            self._glib_thread.start()
            
            return True
        return False
    
    def _run_glib_loop(self):
        """在独立线程中运行 GLib main loop"""
        self.glib_loop.run()
    
    def _on_ice_state(self, element, pspec):
        """ICE 连接状态变化"""
        state = element.get_property("ice-connection-state")
        print(f"📡 ICE 状态: {state}")
    
    def _on_connection_state(self, element, pspec):
        """WebRTC 连接状态变化"""
        state = element.get_property("connection-state")
        print(f"🔗 WebRTC 连接状态: {state}")
        if state == GstWebRTC.WebRTCPeerConnectionState.CONNECTED:
            self._connected = True
    
    def _on_gst_message(self, bus, message, loop):
        """处理 GStreamer 消息"""
        t = message.type
        if t == Gst.MessageType.ERROR:
            err, dbg = message.parse_error()
            print(f"❌ GST 错误: {err}\n{dbg}")
            loop.quit()
        elif t == Gst.MessageType.EOS:
            print("🔚 GST EOS")
            loop.quit()
        elif t == Gst.MessageType.WARNING:
            w, dbg = message.parse_warning()
            print(f"⚠️  GST 警告: {w}\n{dbg}")
    
    def stop(self):
        """停止摄像头"""
        self._stop_event.set()
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
        if self.glib_loop:
            self.glib_loop.quit()
        print("🛑 已停止 GStreamer WebRTC 摄像头")


# =========================
# 测试代码
# =========================

def main():
    """测试函数"""
    import argparse
    import time
    
    parser = argparse.ArgumentParser(description="测试 GStreamer WebRTC 摄像头管理器")
    parser.add_argument("--url", default="ws://192.168.10.123:8555/quad_tile", help="WebSocket URL")
    parser.add_argument("--no-display", action="store_true", help="不显示视频窗口")
    parser.add_argument("--quad-tile-view", type=int, default=0, choices=[0, 1, 2, 3],
                       help="四宫格视角选择: 0=左上, 1=右上, 2=左下, 3=右下 (默认: 0)")
    args = parser.parse_args()
    
    print("=" * 60)
    print("🧪 GStreamer WebRTC 摄像头测试")
    print("=" * 60)
    
    try:
        camera = GStreamerWebRTCCameraManager(
            ws_url=args.url,
            show_video=not args.no_display,
            quad_tile_view=args.quad_tile_view
        )
        
        view_names = ["左上", "右上", "左下", "右下"]
        print(f"📷 使用四宫格视角: {view_names[args.quad_tile_view]} (索引 {args.quad_tile_view})")
        
        # 启动 pipeline
        if not camera.start():
            print("❌ 启动失败")
            return 1
        
        # 等待连接
        print("⏳ 等待连接建立...")
        for i in range(10):
            if camera._connected:
                print("✅ 连接已建立！")
                break
            time.sleep(1)
        
        # 测试读取图像
        frame_count = 0
        start_time = time.time()
        
        print("\n📸 开始读取图像...")
        print("按 Ctrl+C 退出\n")
        
        try:
            while True:
                img = camera.get_image()
                if img is not None:
                    frame_count += 1
                    if frame_count % 30 == 0:
                        elapsed = time.time() - start_time
                        fps = frame_count / elapsed if elapsed > 0 else 0
                        print(f"📊 已接收 {frame_count} 帧, FPS: {fps:.2f}, 形状: {img.shape}")
                else:
                    time.sleep(0.1)
        
        except KeyboardInterrupt:
            print("\n🛑 用户中断")
        
        finally:
            camera.stop()
            elapsed = time.time() - start_time
            if frame_count > 0:
                fps = frame_count / elapsed if elapsed > 0 else 0
                print(f"\n✅ 测试完成: {frame_count} 帧, 平均 FPS: {fps:.2f}")
    
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

