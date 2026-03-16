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
import os
import time
from datetime import datetime
import numpy as np

# ROS2 输出支持（把三视角作为 Image 话题发布）
try:
    import rclpy
    from rclpy.node import Node as _RosNode
    from sensor_msgs.msg import Image as _RosImage
    ROS2_AVAILABLE = True
except Exception:
    ROS2_AVAILABLE = False

# 尝试导入图像保存库
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

if not CV2_AVAILABLE:
    print("ERROR: 需要安装 OpenCV (cv2) 来保存和可视化图片")
    print("安装命令: pip install opencv-python")
    sys.exit(1)

WS_URL = "ws://192.168.10.123:8555/quad_tile"
OUTPUT_BASE_DIR = "saved_frames"  # 保存图片的基础目录

# 三个视角的输出目录（英文命名）
OUTPUT_DIRS = {
    "main_view": os.path.join(OUTPUT_BASE_DIR, "main_view"),    # 右上 -> 主视角
    "left_hand": os.path.join(OUTPUT_BASE_DIR, "left_hand"),   # 左下 -> 左手
    "right_hand": os.path.join(OUTPUT_BASE_DIR, "right_hand"),  # 右下 -> 右手
}

pipeline  = None
webrtcbin = None
glib_loop = None
ws_conn   = None
ws_loop   = asyncio.new_event_loop()
frame_count = 0
save_interval = 1  # 保存间隔（每N帧保存一次，1表示每帧都保存）
SKIP_FRAMES = 30  # 跳过前N帧不保存

# 用于可视化线程的全局变量（内存直传）
latest_frames = {
    "main_view": None,
    "left_hand": None,
    "right_hand": None
}
visualize_running = False
visualize_lock = threading.Lock()

# ROS 相关全局（仅发布 Image，不订阅）
ros_node = None
ros_pub_main = None
ros_pub_left = None
ros_pub_right = None


def _init_ros2_publishers():
    """
    初始化 ROS2，并创建三个 Image publisher：
      /camera/main_view, /camera/left_hand, /camera/right_hand
    仅在 ROS2 可用时调用。
    """
    global ros_node, ros_pub_main, ros_pub_left, ros_pub_right
    if not ROS2_AVAILABLE:
        return
    if ros_node is not None:
        return
    try:
        rclpy.init()
    except Exception:
        # 可能已经在其他地方 init 过，忽略
        pass
    ros_node = rclpy.create_node("webrtc_image_publisher")
    ros_pub_main = ros_node.create_publisher(_RosImage, "/camera/main_view", 10)
    ros_pub_left = ros_node.create_publisher(_RosImage, "/camera/left_hand", 10)
    ros_pub_right = ros_node.create_publisher(_RosImage, "/camera/right_hand", 10)
    print("✅ ROS2 image publishers created: /camera/main_view, /camera/left_hand, /camera/right_hand")


def _bgr_to_ros_image(frame_bgr: np.ndarray) -> "_RosImage | None":
    """
    将 BGR numpy 数组转换为 ROS2 Image 消息（encoding='bgr8'）。
    """
    if not ROS2_AVAILABLE or ros_node is None:
        return None
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray):
        return None
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        return None
    h, w, _ = frame_bgr.shape
    msg = _RosImage()
    msg.height = h
    msg.width = w
    msg.encoding = "bgr8"
    msg.is_bigendian = False
    msg.step = w * 3
    msg.data = frame_bgr.tobytes()
    return msg


# ── 图片保存函数 ────────────────────────────────────────────────────────────

def save_frame(sample):
    """从 GStreamer sample 中提取帧并保存为numpy数组"""
    global frame_count, latest_files
    
    # 检查是否有可用的图像库
    if not CV2_AVAILABLE:
        return Gst.FlowReturn.OK
    
    # 从 sample 获取 caps 和 buffer
    caps = sample.get_caps()
    if not caps:
        return Gst.FlowReturn.OK
    
    buffer = sample.get_buffer()
    if not buffer:
        return Gst.FlowReturn.OK
    
    struct = caps.get_structure(0)
    ok_w, width = struct.get_int("width")
    ok_h, height = struct.get_int("height")
    format_str = struct.get_string("format") if struct.has_field("format") else "RGB"

    if not ok_w or not ok_h:
        print("WARNING: 无法从 caps 中读取 width/height")
        return Gst.FlowReturn.OK
    
    # 读取 buffer 数据
    success, map_info = buffer.map(Gst.MapFlags.READ)
    if not success:
        return Gst.FlowReturn.OK
    
    try:
        # 将数据转换为 numpy 数组
        data = np.frombuffer(map_info.data, dtype=np.uint8)
        
        # 根据格式处理数据（caps filter 确保输出 RGB，但也要处理其他情况）
        img_array = None
        expected_size = width * height * 3
        
        # 处理 RGB 格式（最常见，caps filter 确保）
        if format_str in ["RGB", "RGBx"] or len(data) == expected_size:
            if len(data) >= expected_size:
                img_array = data[:expected_size].reshape((height, width, 3))
        # 处理 RGBA 格式
        elif format_str in ["RGBA"] and len(data) >= width * height * 4:
            img_array = data[:width * height * 4].reshape((height, width, 4))
            img_array = img_array[:, :, :3]  # 去掉 alpha 通道
        # 处理 BGR 格式（某些情况下可能出现）
        elif format_str == "BGR" and len(data) >= expected_size:
            img_array = data[:expected_size].reshape((height, width, 3))
        
        if img_array is None:
            if frame_count % 100 == 0:  # 减少警告频率
                print(f"WARNING: 无法解析格式 {format_str}, 数据大小 {len(data)}, 期望 {expected_size}")
            frame_count += 1
            return Gst.FlowReturn.OK
        
        # 转换为 BGR 格式（OpenCV 需要）
        if format_str in ["RGB", "RGBx"] or format_str not in ["BGR", "BGRA"]:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_array  # 已经是 BGR
        
        # 跳过前N帧
        if frame_count < SKIP_FRAMES:
            frame_count += 1
            if frame_count == SKIP_FRAMES:
                print(f"已跳过前 {SKIP_FRAMES} 帧，开始保存图片...")
            return Gst.FlowReturn.OK
        
        # 按间隔处理（内存直传，不保存到磁盘）
        if frame_count % save_interval == 0:
            # 将四宫格图片分割成4个部分
            # 计算每个子图片的尺寸（假设是2x2的网格）
            sub_h = height // 2
            sub_w = width // 2
            
            # 定义三个位置：右上(主视角)、左下(左手)、右下(右手)
            positions = [
                (0, sub_w, "main_view"),      # 右上 -> 主视角
                (sub_h, 0, "left_hand"),      # 左下 -> 左手
                (sub_h, sub_w, "right_hand"), # 右下 -> 右手
            ]
            
            try:
                with visualize_lock:
                    for y, x, view_name in positions:
                        # 提取子图片（BGR格式）
                        sub_img = img_bgr[y:y+sub_h, x:x+sub_w]
                        
                        # 确保图片格式正确
                        if sub_img.dtype != np.uint8:
                            sub_img = sub_img.astype(np.uint8)
                        
                        # 直接复制到内存（内存直传）
                        latest_frames[view_name] = sub_img.copy()

                        # 额外：发布到 ROS2（若已初始化）
                        if ros_node is not None and ROS2_AVAILABLE:
                            msg = _bgr_to_ros_image(sub_img)
                            if msg is not None:
                                if view_name == "main_view" and ros_pub_main is not None:
                                    ros_pub_main.publish(msg)
                                elif view_name == "left_hand" and ros_pub_left is not None:
                                    ros_pub_left.publish(msg)
                                elif view_name == "right_hand" and ros_pub_right is not None:
                                    ros_pub_right.publish(msg)
                        
                        # 调试信息（仅第一次处理时打印）
                        if frame_count == SKIP_FRAMES + 1:
                            print(f"DEBUG: 处理 {view_name} - shape={sub_img.shape}, dtype={sub_img.dtype}, min={sub_img.min()}, max={sub_img.max()}")
                
                if (frame_count - SKIP_FRAMES) % 30 == 0:  # 每30帧打印一次
                    processed_groups = (frame_count - SKIP_FRAMES) // save_interval
                    print(f"已处理 {processed_groups} 组帧 (每组3个: main_view/left_hand/right_hand)")
            except Exception as e:
                if frame_count % 100 == 0:  # 减少错误打印频率
                    print(f"处理帧失败: {e}")
        
        frame_count += 1
        
    except Exception as e:
        if frame_count % 100 == 0:
            print(f"处理帧时出错: {e}")
    finally:
        buffer.unmap(map_info)
    
    return Gst.FlowReturn.OK

def on_new_sample(appsink):
    """appsink 的新样本回调"""
    sample = appsink.emit("pull-sample")
    if sample:
        return save_frame(sample)
    return Gst.FlowReturn.OK

# ── 可视化函数 ──────────────────────────────────────────────────────────────

# 可视化相关的全局变量
visualize_windows_created = False
window_names = {
    "main_view": "Main View (主视角)",
    "left_hand": "Left Hand (左手)",
    "right_hand": "Right Hand (右手)"
}
last_displayed_files = {key: None for key in window_names.keys()}  # 用于跟踪是否已显示过（调试用）

def update_visualization():
    """在主线程中更新可视化（通过GLib.timeout_add调用）"""
    global visualize_windows_created, last_displayed_files, frame_count, visualize_running
    
    if not CV2_AVAILABLE or not visualize_running:
        return False  # 停止定时器
    
    try:
        # 首次调用时创建窗口
        if not visualize_windows_created:
            for view_name in window_names.keys():
                cv2.namedWindow(window_names[view_name], cv2.WINDOW_NORMAL)
            visualize_windows_created = True
            print("可视化窗口已创建")
        
        # 直接从内存读取最新帧（快速读取，不复制）
        with visualize_lock:
            current_frames = {
                "main_view": latest_frames["main_view"],
                "left_hand": latest_frames["left_hand"],
                "right_hand": latest_frames["right_hand"],
            }
        
        # 显示所有可用的帧
        for view_name, img in current_frames.items():
            if img is not None:
                try:
                    # 检查图片是否有效
                    if img.size > 0:
                        # 确保图片格式正确（BGR格式，uint8）
                        if img.dtype != np.uint8:
                            img = img.astype(np.uint8)
                        if len(img.shape) == 3 and img.shape[2] == 3:
                            # 直接显示（内存直传）
                            cv2.imshow(window_names[view_name], img)
                            
                            # 调试信息（仅前几次显示）
                            if last_displayed_files[view_name] is None:
                                print(f"DEBUG: 显示 {view_name} - shape={img.shape}, dtype={img.dtype}, min={img.min()}, max={img.max()}")
                                last_displayed_files[view_name] = True
                        else:
                            if frame_count % 100 == 0:
                                print(f"WARNING: {view_name} 图片格式不正确: shape={img.shape}, dtype={img.dtype}")
                    else:
                        if frame_count % 100 == 0:
                            print(f"WARNING: {view_name} 图片为空")
                except Exception as e:
                    if frame_count % 100 == 0:
                        print(f"显示 {view_name} 失败: {e}")
        
        # 检查按键（按 'q' 退出）
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("用户按下 'q'，退出可视化...")
            visualize_running = False
            return False  # 停止定时器
        
    except Exception as e:
        print(f"更新可视化时出错: {e}")
        import traceback
        traceback.print_exc()
    
    return True  # 继续定时器

def start_visualization_timer():
    """启动可视化定时器（在主线程中）"""
    if not CV2_AVAILABLE:
        print("ERROR: OpenCV不可用，无法可视化")
        return
    
    global visualize_running
    visualize_running = True
    print("可视化定时器启动，开始实时显示图片...")
    
    # 使用GLib.timeout_add在主线程中定期更新
    GLib.timeout_add(33, update_visualization)  # 约30fps (33ms)

# ── SDP / ICE handlers (run in GLib thread via idle_add) ──────────────────

def handle_server_offer(sdp_text):
    print(f"Setting remote offer:\n{sdp_text[:200]}")
    _, sdpmsg = GstSdp.SDPMessage.new_from_text(sdp_text)
    offer = GstWebRTC.WebRTCSessionDescription.new(
        GstWebRTC.WebRTCSDPType.OFFER, sdpmsg
    )
    promise = Gst.Promise.new_with_change_func(on_remote_desc_set, webrtcbin, None)
    webrtcbin.emit("set-remote-description", offer, promise)
    return False  # remove idle callback

def on_remote_desc_set(promise, webrtcbin, _):
    promise.wait()
    print("Remote description set, creating answer...")
    promise2 = Gst.Promise.new_with_change_func(on_answer_created, webrtcbin, None)
    webrtcbin.emit("create-answer", None, promise2)

def on_answer_created(promise, webrtcbin, _):
    promise.wait()
    reply = promise.get_reply()
    answer = reply.get_value("answer")

    promise2 = Gst.Promise.new()
    webrtcbin.emit("set-local-description", answer, promise2)
    promise2.interrupt()

    sdp = answer.sdp.as_text()
    print(f"Sending answer:\n{sdp[:200]}")
    msg = json.dumps({"type": "sdp", "data": {"type": "answer", "sdp": sdp}})
    asyncio.run_coroutine_threadsafe(ws_conn.send(msg), ws_loop)

def handle_remote_ice(candidate, mlineindex):
    print(f"Remote ICE [{mlineindex}]: {candidate[:80]}")
    webrtcbin.emit("add-ice-candidate", mlineindex, candidate)
    return False

# ── GStreamer signals ─────────────────────────────────────────────────────

def on_ice_candidate(element, mlineindex, candidate):
    """Forward our local ICE candidates to server."""
    print(f"Local ICE [{mlineindex}]: {candidate[:80]}")
    msg = json.dumps({
        "type": "ice",
        "data": {"sdpMLineIndex": mlineindex, "candidate": candidate}
    })
    asyncio.run_coroutine_threadsafe(ws_conn.send(msg), ws_loop)

def on_ice_connection_state(element, pspec):
    state = element.get_property("ice-connection-state")
    print(f"ICE state: {state}")

def on_connection_state(element, pspec):
    state = element.get_property("connection-state")
    print(f"WebRTC connection state: {state}")

def on_pad_added(element, pad):
    caps = pad.get_current_caps()
    print(f"Pad added: {pad.get_name()} caps={caps.to_string() if caps else 'None'}")
    if not caps:
        pad.connect("notify::caps", lambda p, _: link_pad(p))
        return
    link_pad(pad)

def link_pad(pad):
    caps = pad.get_current_caps()
    if not caps:
        pad.connect("notify::caps", lambda p, _: link_pad(p))
        return

    struct = caps.get_structure(0)
    name   = struct.get_name()  # "application/x-rtp"
    media  = struct.get_string("media")       # "video" or "audio"
    enc    = struct.get_string("encoding-name")  # "H264", "VP8", etc.

    print(f"Linking pad: media={media} encoding={enc} caps={name}")

    if media == "video":
        if enc == "H264":
            depay   = Gst.ElementFactory.make("rtph264depay",  None)
            parse   = Gst.ElementFactory.make("h264parse",     None)
            decode  = Gst.ElementFactory.make("avdec_h264",    None)
        elif enc == "VP8":
            depay   = Gst.ElementFactory.make("rtpvp8depay",   None)
            parse   = Gst.ElementFactory.make("identity",      None)  
            decode  = Gst.ElementFactory.make("vp8dec",        None)
        elif enc == "VP9":
            depay   = Gst.ElementFactory.make("rtpvp9depay",   None)
            parse   = Gst.ElementFactory.make("identity",      None)
            decode  = Gst.ElementFactory.make("vp9dec",        None)
        else:
            print(f"Unsupported video encoding: {enc}")
            return

        convert = Gst.ElementFactory.make("videoconvert",  None)
        
        # 添加 caps filter 确保输出 RGB 格式
        caps_filter = Gst.ElementFactory.make("capsfilter", None)
        caps = Gst.Caps.from_string("video/x-raw,format=RGB")
        caps_filter.set_property("caps", caps)
        
        # 使用 appsink 替代 autovideosink 来获取帧
        appsink = Gst.ElementFactory.make("appsink", None)
        appsink.set_property("emit-signals", True)
        appsink.set_property("max-buffers", 1)  # 只保留最新的一帧
        appsink.set_property("drop", True)  # 如果处理慢，丢弃旧帧
        appsink.connect("new-sample", on_new_sample)

        for el in [depay, parse, decode, convert, caps_filter, appsink]:
            pipeline.add(el)
            el.sync_state_with_parent()

        ret = pad.link(depay.get_static_pad("sink"))
        if ret != Gst.PadLinkReturn.OK:
            print(f"ERROR: pad link failed: {ret}")
            return
        depay.link(parse)
        parse.link(decode)
        decode.link(convert)
        convert.link(caps_filter)
        caps_filter.link(appsink)
        print(f"✓ {enc} video pipeline linked! 实时显示三个视角: main_view/left_hand/right_hand")

    elif media == "audio":
        # 音频处理保持不变（可选，如果不需要可以跳过）
        enc_map = {
            "OPUS":   ("rtpopusdepay",  "opusdec"),
            "PCMU":   ("rtppcmudepay",  "mulawdec"),
            "PCMA":   ("rtppcmadepay",  "alawdec"),
        }
        if enc in enc_map:
            depay_name, dec_name = enc_map[enc]
        else:
            print(f"Unsupported audio encoding: {enc}, skipping audio")
            return

        convert  = Gst.ElementFactory.make("audioconvert",  None)
        resample = Gst.ElementFactory.make("audioresample",  None)
        asink    = Gst.ElementFactory.make("autoaudiosink",  None)

        depay  = Gst.ElementFactory.make(depay_name, None)
        decode = Gst.ElementFactory.make(dec_name,   None)
        for el in [depay, decode, convert, resample, asink]:
            pipeline.add(el)
            el.sync_state_with_parent()
        pad.link(depay.get_static_pad("sink"))
        depay.link(decode)
        decode.link(convert)
        convert.link(resample)
        resample.link(asink)
        print(f"✓ {enc} audio pipeline linked!")

    else:
        print(f"Unknown media type: {media}, skipping.")

# ── WebSocket ─────────────────────────────────────────────────────────────

async def ws_task():
    global ws_conn
    print(f"Connecting to {WS_URL} ...")
    async with websockets.connect(WS_URL) as ws:
        ws_conn = ws
        print("WebSocket connected, waiting for server offer...")

        async for raw in ws:
            print(f"WS ← {raw[:150]}")
            try:
                msg = json.loads(raw)
            except Exception:
                print(f"Non-JSON: {raw}")
                continue

            t    = msg.get("type", "")
            data = msg.get("data", {})

            if t == "sdp":
                sdp_type = data.get("type", "")
                sdp_text = data.get("sdp",  "")
                if sdp_type == "offer":
                    GLib.idle_add(handle_server_offer, sdp_text)
                elif sdp_type == "answer":
                    print("Unexpected answer from server (we expected offer)")

            elif t == "ice":
                candidate = data.get("candidate", "")
                mline     = data.get("sdpMLineIndex", 0)
                GLib.idle_add(handle_remote_ice, candidate, mline)

            else:
                print(f"Unknown message: {msg}")

def start_ws():
    asyncio.set_event_loop(ws_loop)
    ws_loop.run_until_complete(ws_task())

# ── GStreamer bus ─────────────────────────────────────────────────────────

def on_gst_message(bus, message, loop):
    t = message.type
    if t == Gst.MessageType.ERROR:
        err, dbg = message.parse_error()
        print(f"GST ERROR: {err}\n{dbg}")
        loop.quit()
    elif t == Gst.MessageType.EOS:
        print("GST EOS")
        loop.quit()
    elif t == Gst.MessageType.WARNING:
        w, dbg = message.parse_warning()
        print(f"GST WARNING: {w}\n{dbg}")

# ── Main ──────────────────────────────────────────────────────────────────

def main():
    global pipeline, webrtcbin, glib_loop, visualize_running, ros_node
    
    # 检查图像库
    if not CV2_AVAILABLE:
        print("ERROR: 需要安装 OpenCV 来保存和可视化图片")
        print("安装命令: pip install opencv-python")
        return

    Gst.init(None)

    pipeline  = Gst.Pipeline.new("webrtc-recv-save")
    webrtcbin = Gst.ElementFactory.make("webrtcbin", "recv")
    if not webrtcbin:
        print("ERROR: webrtcbin missing — install gstreamer1.0-plugins-bad")
        return

    webrtcbin.set_property("bundle-policy", GstWebRTC.WebRTCBundlePolicy.MAX_BUNDLE)
    webrtcbin.set_property("stun-server", "stun://stun.l.google.com:19302")
    pipeline.add(webrtcbin)

    webrtcbin.connect("on-ice-candidate",              on_ice_candidate)
    webrtcbin.connect("pad-added",                     on_pad_added)
    webrtcbin.connect("notify::ice-connection-state",  on_ice_connection_state)
    webrtcbin.connect("notify::connection-state",      on_connection_state)
    # NO on-negotiation-needed — server sends offer first

    glib_loop = GLib.MainLoop()
    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", on_gst_message, glib_loop)

    # 注意：现在使用内存直传，不再保存到磁盘
    print(f"使用内存直传模式，实时显示三个视角:")
    for view_name in OUTPUT_DIRS.keys():
        print(f"  - {view_name}")

    # 初始化 ROS2（如果可用），用于发布三视角图像
    if ROS2_AVAILABLE:
        _init_ros2_publishers()

    # 启动WebSocket线程
    ws_thread = threading.Thread(target=start_ws, daemon=True)
    ws_thread.start()
    
    # 启动可视化定时器（在主线程中）
    start_visualization_timer()
    print("可视化窗口已启动，按 'q' 键可退出可视化（程序继续运行）")

    pipeline.set_state(Gst.State.PLAYING)
    print("Pipeline running, waiting for server offer...")

    try:
        glib_loop.run()
    except KeyboardInterrupt:
        pass
    finally:
        # 停止可视化
        visualize_running = False
        # 关闭所有窗口
        if CV2_AVAILABLE and visualize_windows_created:
            for view_name in window_names.keys():
                try:
                    cv2.destroyWindow(window_names[view_name])
                except:
                    pass
        
        pipeline.set_state(Gst.State.NULL)
        processed_groups = max(0, (frame_count - SKIP_FRAMES) // save_interval) if frame_count > SKIP_FRAMES else 0
        print(f"\nDone. 共接收 {frame_count} 帧，跳过前 {SKIP_FRAMES} 帧，处理了 {processed_groups} 组帧 (每组3个视角)")
        # 关闭 ROS2
        if ROS2_AVAILABLE and ros_node is not None:
            try:
                ros_node.destroy_node()
            except Exception:
                pass
            try:
                rclpy.shutdown()
            except Exception:
                pass

# ── WebRTCFrameReceiver 封装（给 Openpi_client / 集成客户端用） ────────────────

import threading as _threading


if GST_AVAILABLE:
    class WebRTCFrameReceiver:
        """
        正常情况下使用 GStreamer WebRTC pipeline。
        - frame_lock: 与 latest_frames 共同保护访问
        - latest_frames: 直接引用本模块的全局 latest_frames
        - run(): 调用 main()，启动 GStreamer 管道和可视化/ROS 线程
        """

        def __init__(self):
            self.frame_lock = visualize_lock
            self.latest_frames = latest_frames

        def run(self):
            # 直接运行上面的 main()，会阻塞当前线程；通常由上层在后台线程中启动
            main()


if __name__ == "__main__":
    main()


