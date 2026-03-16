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
# 尝试导入 gi，如果失败则提供友好的错误信息
try:
    import gi
except ImportError as e:
    raise ImportError(
        f"无法导入 gi 模块: {e}\n"
        f"当前 Python: {sys.executable}\n"
        f"sys.path: {sys.path}\n"
        "请确保已安装 python3-gi: sudo apt install python3-gi"
    ) from e
gi.require_version('Gst', '1.0')
gi.require_version('GstWebRTC', '1.0')
gi.require_version('GstSdp', '1.0')
gi.require_version('GstApp', '1.0')
from gi.repository import Gst, GstWebRTC, GstSdp, GstApp, GLib
import websockets
import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

if not CV2_AVAILABLE:
    print("ERROR: 需要安装 OpenCV (cv2) 来保存和可视化图片")
    print("安装命令: pip install opencv-python")
    sys.exit(1)

DEFAULT_WS_URL = "ws://192.168.10.123:8555/quad_tile"

# ── 图片保存函数 ────────────────────────────────────────────────────────────

class WebRTCFrameReceiver:
    def __init__(self, ws_url: str = DEFAULT_WS_URL, save_interval: int = 1, skip_frames: int = 30, recv_fps: int = 30):
        self.ws_url = ws_url
        self.save_interval = save_interval
        self.skip_frames = skip_frames
        self.recv_fps = recv_fps

        self.pipeline = None
        self.webrtcbin = None
        self.glib_loop = None
        self.ws_conn = None
        self.ws_loop = asyncio.new_event_loop()
        self.frame_count = 0
        self.fps = 0.0
        self._fps_window_start = time.monotonic()
        self._fps_window_frames = 0
        self._last_shape = None
        self._positions = None
        self._sub_h = None
        self._sub_w = None

        self.latest_frames = {
            "main_view": None,
            "left_hand": None,
            "right_hand": None
        }
        self.frame_lock = threading.Lock()

    def on_new_sample(self, appsink):
        """appsink 的新样本回调"""
        sample = appsink.emit("pull-sample")
        if sample:
            return self.save_frame(sample)
        return Gst.FlowReturn.OK

    def save_frame(self, sample):
        """从 GStreamer sample 中提取帧并保存为numpy数组"""
        if not CV2_AVAILABLE:
            return Gst.FlowReturn.OK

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

        success, map_info = buffer.map(Gst.MapFlags.READ)
        if not success:
            return Gst.FlowReturn.OK

        try:
            self.frame_count += 1
            self._fps_window_frames += 1
            now = time.monotonic()
            dt = now - self._fps_window_start
            if dt >= 1.0:
                self.fps = self._fps_window_frames / dt
                self._fps_window_start = now
                self._fps_window_frames = 0
                print(f"FPS: {self.fps:.2f}")

            if self.frame_count <= self.skip_frames:
                if self.frame_count == self.skip_frames:
                    print(f"已跳过前 {self.skip_frames} 帧，开始保存图片...")
                return Gst.FlowReturn.OK

            if self.frame_count % self.save_interval != 0:
                return Gst.FlowReturn.OK

            data = np.frombuffer(map_info.data, dtype=np.uint8)
            img_array = None
            expected_size = width * height * 3

            if format_str in ["RGB", "RGBx"] or len(data) == expected_size:
                if len(data) >= expected_size:
                    img_array = data[:expected_size].reshape((height, width, 3))
            elif format_str in ["RGBA"] and len(data) >= width * height * 4:
                img_array = data[:width * height * 4].reshape((height, width, 4))
                img_array = img_array[:, :, :3]
            elif format_str == "BGR" and len(data) >= expected_size:
                img_array = data[:expected_size].reshape((height, width, 3))

            if img_array is None:
                if self.frame_count % 100 == 0:
                    print(f"WARNING: 无法解析格式 {format_str}, 数据大小 {len(data)}, 期望 {expected_size}")
                return Gst.FlowReturn.OK

            if format_str in ["RGB", "RGBx"] or format_str not in ["BGR", "BGRA"]:
                img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            else:
                img_bgr = img_array

            if self._last_shape != (height, width):
                self._sub_h = height // 2
                self._sub_w = width // 2
                self._positions = [
                    (0, self._sub_w, "main_view"),
                    (self._sub_h, 0, "left_hand"),
                    (self._sub_h, self._sub_w, "right_hand"),
                ]
                self._last_shape = (height, width)

            if not self._positions or self._sub_h is None or self._sub_w is None:
                return Gst.FlowReturn.OK

            try:
                with self.frame_lock:
                    for y, x, view_name in self._positions:
                        sub_img = img_bgr[y:y+self._sub_h, x:x+self._sub_w]
                        if sub_img.dtype != np.uint8:
                            sub_img = sub_img.astype(np.uint8)
                        self.latest_frames[view_name] = sub_img.copy()

                        if self.frame_count == self.skip_frames + 1:
                            print(
                                f"DEBUG: 处理 {view_name} - shape={sub_img.shape}, "
                                f"dtype={sub_img.dtype}, min={sub_img.min()}, max={sub_img.max()}"
                            )

                if (self.frame_count - self.skip_frames) % 30 == 0:
                    processed_groups = (self.frame_count - self.skip_frames) // self.save_interval
                    print(f"已处理 {processed_groups} 组帧 (每组3个: main_view/left_hand/right_hand)")
            except Exception as e:
                if self.frame_count % 100 == 0:
                    print(f"处理帧失败: {e}")
        except Exception as e:
            if self.frame_count % 100 == 0:
                print(f"处理帧时出错: {e}")
        finally:
            buffer.unmap(map_info)

        return Gst.FlowReturn.OK

# ── SDP / ICE handlers (run in GLib thread via idle_add) ──────────────────

    def handle_server_offer(self, sdp_text):
        print(f"Setting remote offer:\n{sdp_text[:200]}")
        _, sdpmsg = GstSdp.SDPMessage.new_from_text(sdp_text)
        offer = GstWebRTC.WebRTCSessionDescription.new(
            GstWebRTC.WebRTCSDPType.OFFER, sdpmsg
        )
        promise = Gst.Promise.new_with_change_func(self.on_remote_desc_set, self.webrtcbin, None)
        self.webrtcbin.emit("set-remote-description", offer, promise)
        return False

    def on_remote_desc_set(self, promise, webrtcbin, _):
        promise.wait()
        print("Remote description set, creating answer...")
        promise2 = Gst.Promise.new_with_change_func(self.on_answer_created, webrtcbin, None)
        webrtcbin.emit("create-answer", None, promise2)

    def on_answer_created(self, promise, webrtcbin, _):
        promise.wait()
        reply = promise.get_reply()
        answer = reply.get_value("answer")

        promise2 = Gst.Promise.new()
        webrtcbin.emit("set-local-description", answer, promise2)
        promise2.interrupt()

        sdp = answer.sdp.as_text()
        print(f"Sending answer:\n{sdp[:200]}")
        msg = json.dumps({"type": "sdp", "data": {"type": "answer", "sdp": sdp}})
        asyncio.run_coroutine_threadsafe(self.ws_conn.send(msg), self.ws_loop)

    def handle_remote_ice(self, candidate, mlineindex):
        print(f"Remote ICE [{mlineindex}]: {candidate[:80]}")
        self.webrtcbin.emit("add-ice-candidate", mlineindex, candidate)
        return False

# ── GStreamer signals ─────────────────────────────────────────────────────

    def on_ice_candidate(self, element, mlineindex, candidate):
        print(f"Local ICE [{mlineindex}]: {candidate[:80]}")
        msg = json.dumps({
            "type": "ice",
            "data": {"sdpMLineIndex": mlineindex, "candidate": candidate}
        })
        asyncio.run_coroutine_threadsafe(self.ws_conn.send(msg), self.ws_loop)

    def on_ice_connection_state(self, element, pspec):
        state = element.get_property("ice-connection-state")
        print(f"ICE state: {state}")

    def on_connection_state(self, element, pspec):
        state = element.get_property("connection-state")
        print(f"WebRTC connection state: {state}")

    def on_pad_added(self, element, pad):
        caps = pad.get_current_caps()
        print(f"Pad added: {pad.get_name()} caps={caps.to_string() if caps else 'None'}")
        if not caps:
            pad.connect("notify::caps", lambda p, _: self.link_pad(p))
            return
        self.link_pad(pad)

    def link_pad(self, pad):
        caps = pad.get_current_caps()
        if not caps:
            pad.connect("notify::caps", lambda p, _: self.link_pad(p))
            return

        struct = caps.get_structure(0)
        name = struct.get_name()
        media = struct.get_string("media")
        enc = struct.get_string("encoding-name")

        print(f"Linking pad: media={media} encoding={enc} caps={name}")

        if media == "video":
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
                print(f"Unsupported video encoding: {enc}")
                return

            convert = Gst.ElementFactory.make("videoconvert", None)

            caps_filter = Gst.ElementFactory.make("capsfilter", None)
            caps = Gst.Caps.from_string("video/x-raw,format=RGB")
            caps_filter.set_property("caps", caps)

            videorate = None
            rate_filter = None
            if self.recv_fps and self.recv_fps > 0:
                videorate = Gst.ElementFactory.make("videorate", None)
                rate_filter = Gst.ElementFactory.make("capsfilter", None)
                rate_caps = Gst.Caps.from_string(f"video/x-raw,framerate={self.recv_fps}/1")
                rate_filter.set_property("caps", rate_caps)

            appsink = Gst.ElementFactory.make("appsink", None)
            appsink.set_property("emit-signals", True)
            appsink.set_property("max-buffers", 1)
            appsink.set_property("drop", True)
            appsink.connect("new-sample", self.on_new_sample)

            elements = [depay, parse, decode, convert]
            if videorate is not None and rate_filter is not None:
                elements.extend([videorate, rate_filter])
            elements.extend([caps_filter, appsink])

            for el in elements:
                self.pipeline.add(el)
                el.sync_state_with_parent()

            ret = pad.link(depay.get_static_pad("sink"))
            if ret != Gst.PadLinkReturn.OK:
                print(f"ERROR: pad link failed: {ret}")
                return
            depay.link(parse)
            parse.link(decode)
            decode.link(convert)
            if videorate is not None and rate_filter is not None:
                convert.link(videorate)
                videorate.link(rate_filter)
                rate_filter.link(caps_filter)
            else:
                convert.link(caps_filter)
            caps_filter.link(appsink)
            print("✓ video pipeline linked! views: main_view/left_hand/right_hand")

        elif media == "audio":
            enc_map = {
                "OPUS": ("rtpopusdepay", "opusdec"),
                "PCMU": ("rtppcmudepay", "mulawdec"),
                "PCMA": ("rtppcmadepay", "alawdec"),
            }
            if enc in enc_map:
                depay_name, dec_name = enc_map[enc]
            else:
                print(f"Unsupported audio encoding: {enc}, skipping audio")
                return

            convert = Gst.ElementFactory.make("audioconvert", None)
            resample = Gst.ElementFactory.make("audioresample", None)
            asink = Gst.ElementFactory.make("autoaudiosink", None)

            depay = Gst.ElementFactory.make(depay_name, None)
            decode = Gst.ElementFactory.make(dec_name, None)
            for el in [depay, decode, convert, resample, asink]:
                self.pipeline.add(el)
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

    async def ws_task(self):
        print(f"Connecting to {self.ws_url} ...")
        async with websockets.connect(self.ws_url) as ws:
            self.ws_conn = ws
            print("WebSocket connected, waiting for server offer...")

            async for raw in ws:
                print(f"WS ← {raw[:150]}")
                try:
                    msg = json.loads(raw)
                except Exception:
                    print(f"Non-JSON: {raw}")
                    continue

                t = msg.get("type", "")
                data = msg.get("data", {})

                if t == "sdp":
                    sdp_type = data.get("type", "")
                    sdp_text = data.get("sdp", "")
                    if sdp_type == "offer":
                        GLib.idle_add(self.handle_server_offer, sdp_text)
                    elif sdp_type == "answer":
                        print("Unexpected answer from server (we expected offer)")

                elif t == "ice":
                    candidate = data.get("candidate", "")
                    mline = data.get("sdpMLineIndex", 0)
                    GLib.idle_add(self.handle_remote_ice, candidate, mline)

                else:
                    print(f"Unknown message: {msg}")

    def start_ws(self):
        asyncio.set_event_loop(self.ws_loop)
        self.ws_loop.run_until_complete(self.ws_task())

# ── GStreamer bus ─────────────────────────────────────────────────────────

    def on_gst_message(self, bus, message, loop):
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

    def run(self):
        if not CV2_AVAILABLE:
            print("ERROR: 需要安装 OpenCV 来保存和可视化图片")
            print("安装命令: pip install opencv-python")
            return

        Gst.init(None)

        self.pipeline = Gst.Pipeline.new("webrtc-recv-save")
        self.webrtcbin = Gst.ElementFactory.make("webrtcbin", "recv")
        if not self.webrtcbin:
            print("ERROR: webrtcbin missing — install gstreamer1.0-plugins-bad")
            return

        self.webrtcbin.set_property("bundle-policy", GstWebRTC.WebRTCBundlePolicy.MAX_BUNDLE)
        self.webrtcbin.set_property("stun-server", "stun://stun.l.google.com:19302")
        self.pipeline.add(self.webrtcbin)

        self.webrtcbin.connect("on-ice-candidate", self.on_ice_candidate)
        self.webrtcbin.connect("pad-added", self.on_pad_added)
        self.webrtcbin.connect("notify::ice-connection-state", self.on_ice_connection_state)
        self.webrtcbin.connect("notify::connection-state", self.on_connection_state)

        self.glib_loop = GLib.MainLoop()
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self.on_gst_message, self.glib_loop)

        print("使用内存直传模式:")
        for view_name in self.latest_frames.keys():
            print(f"  - {view_name}")

        ws_thread = threading.Thread(target=self.start_ws, daemon=True)
        ws_thread.start()

        self.pipeline.set_state(Gst.State.PLAYING)
        print("Pipeline running, waiting for server offer...")

        try:
            self.glib_loop.run()
        except KeyboardInterrupt:
            pass
        finally:
            self.pipeline.set_state(Gst.State.NULL)
            if self.frame_count > self.skip_frames:
                processed_groups = (self.frame_count - self.skip_frames) // self.save_interval
            else:
                processed_groups = 0
            print(
                f"\nDone. 共接收 {self.frame_count} 帧，跳过前 {self.skip_frames} 帧，"
                f"处理了 {processed_groups} 组帧 (每组3个视角)"
            )
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ws-url", default=DEFAULT_WS_URL)
    parser.add_argument("--save-interval", type=int, default=1)
    parser.add_argument("--skip-frames", type=int, default=30)
    parser.add_argument("--recv-fps", type=int, default=0, help="0 means no throttling")
    args = parser.parse_args()

    receiver = WebRTCFrameReceiver(
        ws_url=args.ws_url,
        save_interval=args.save_interval,
        skip_frames=args.skip_frames,
        recv_fps=args.recv_fps,
    )
    receiver.run()

