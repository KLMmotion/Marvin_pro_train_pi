#!/usr/bin/env python3
"""
WebRTC → ROS2 图像桥接节点

- 复用现有的 `gst_py_save_images.py`，不修改其代码逻辑
- 在后台线程中启动 `gst_py_save_images.main()`，让它负责：
    - WebRTC/GStreamer 连接
    - 四宫格视频流拆成 3 个视角
    - 将三视角图片保存在 `latest_frames` 字典中（BGR 格式）
- 当前文件作为 ROS2 节点，每隔一小段时间读取 `latest_frames`：
    - /camera/main_view   : main_view
    - /camera/left_hand   : left_hand
    - /camera/right_hand  : right_hand
  并发布为 `sensor_msgs/msg/Image`（encoding='bgr8'）

这样其他 ROS2 节点（例如 `pose_subscriber_pick_blue_bottle_gst.py`）只需要订阅
这些图像话题即可，不需要知道 WebRTC/GStreamer 细节。
"""

import sys
import threading
import time

import numpy as np
import cv2
try:
    import rerun as rr
    RERUN_AVAILABLE = True
except Exception:
    RERUN_AVAILABLE = False


# 为了兼容当前仓库结构（/home/wyz/openpi/aiowebrtc/gst_py_save_images.py 不是标准包），
# 手动把 aiowebrtc 目录加到 sys.path，再导入 gst_py_save_images 作为模块。
try:
    from aiowebrtc import gst_py_save_images as gst_cam
except Exception:
    import pathlib as _pathlib

    project_root = _pathlib.Path(__file__).parent.parent.absolute()
    aiowebrtc_dir = project_root / "aiowebrtc"
    if str(aiowebrtc_dir) not in sys.path:
        sys.path.insert(0, str(aiowebrtc_dir))
    import gst_py_save_images as gst_cam  # type: ignore[import]



def start_gst_pipeline_in_thread(receiver):
    """
    在后台线程中启动 WebRTC/GStreamer 管道。
    """

    def _run():
        try:
            print("🚀 [bridge] Starting WebRTCFrameReceiver in background thread...")
            receiver.run()
        except Exception as e:
            print(f"❌ [bridge] gst_py_save_images exited with error: {e}")

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def main():
    receiver = gst_cam.WebRTCFrameReceiver(ws_url="ws://192.168.10.123:8555/quad_tile")
    start_gst_pipeline_in_thread(receiver)
    frame_idx = 0

    if RERUN_AVAILABLE:
        rr.init("webrtc_image_bridge", spawn=True)
        rr.log("camera/main_view", rr.ViewCoordinates.RDF)
        rr.log("camera/left_hand", rr.ViewCoordinates.RDF)
        rr.log("camera/right_hand", rr.ViewCoordinates.RDF)
        print("✅ Rerun enabled")
    else:
        print("⚠️ Rerun not available, skip logging")

    try:
        while True:
            with receiver.frame_lock:
                frames = {
                    "main_view": receiver.latest_frames.get("main_view"),
                    "left_hand": receiver.latest_frames.get("left_hand"),
                    "right_hand": receiver.latest_frames.get("right_hand"),
                }

            if RERUN_AVAILABLE:
                rr.set_time("frame",sequence=frame_idx)
                for name, img in frames.items():
                    if isinstance(img, np.ndarray) and img.size > 0:
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        rr.log(f"camera/{name}", rr.Image(img_rgb))
                frame_idx += 1
            time.sleep(0.10)
    except KeyboardInterrupt:
        print("Shutting down bridge node...")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


