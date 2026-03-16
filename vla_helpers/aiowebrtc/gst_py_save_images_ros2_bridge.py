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

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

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


class WebrtcImagePublisher(Node):
    """
    周期性读取 gst_cam.latest_frames 中的三视角，并发布为 ROS2 Image。
    """

    def __init__(self):
        super().__init__("webrtc_image_publisher")

        self.declare_parameter("main_view_topic", "/camera/main_view")
        self.declare_parameter("left_hand_topic", "/camera/left_hand")
        self.declare_parameter("right_hand_topic", "/camera/right_hand")
        self.declare_parameter("publish_rate_hz", 15.0)  # 发布频率

        main_topic = self.get_parameter("main_view_topic").get_parameter_value().string_value
        left_topic = self.get_parameter("left_hand_topic").get_parameter_value().string_value
        right_topic = self.get_parameter("right_hand_topic").get_parameter_value().string_value
        rate_hz = self.get_parameter("publish_rate_hz").get_parameter_value().double_value

        self.pub_main = self.create_publisher(Image, main_topic, 10)
        self.pub_left = self.create_publisher(Image, left_topic, 10)
        self.pub_right = self.create_publisher(Image, right_topic, 10)

        self.get_logger().info(f"Publishing main_view to:  {main_topic}")
        self.get_logger().info(f"Publishing left_hand to:  {left_topic}")
        self.get_logger().info(f"Publishing right_hand to: {right_topic}")

        period = 1.0 / max(rate_hz, 1e-3)
        self.timer = self.create_timer(period, self.timer_callback)

    def _frame_to_msg(self, frame: np.ndarray) -> Image | None:
        """
        将 BGR 格式的 numpy 数组转换为 ROS2 Image 消息（encoding='bgr8'）。
        """
        if frame is None:
            return None
        if not isinstance(frame, np.ndarray):
            return None
        if frame.ndim != 3 or frame.shape[2] != 3:
            return None

        h, w, _ = frame.shape
        msg = Image()
        msg.height = h
        msg.width = w
        msg.encoding = "bgr8"
        msg.is_bigendian = False
        msg.step = w * 3
        # 注意：latest_frames 中已经是 uint8
        msg.data = frame.tobytes()
        return msg

    def timer_callback(self):
        """
        每次定时器触发时，从 gst_cam.latest_frames 中取最新帧发布。
        """
        try:
            with gst_cam.visualize_lock:
                main_view = gst_cam.latest_frames.get("main_view", None)
                left_hand = gst_cam.latest_frames.get("left_hand", None)
                right_hand = gst_cam.latest_frames.get("right_hand", None)

            msg_main = self._frame_to_msg(main_view)
            msg_left = self._frame_to_msg(left_hand)
            msg_right = self._frame_to_msg(right_hand)

            if msg_main is not None:
                self.pub_main.publish(msg_main)
            if msg_left is not None:
                self.pub_left.publish(msg_left)
            if msg_right is not None:
                self.pub_right.publish(msg_right)

        except Exception as e:
            self.get_logger().warn(f"Failed to publish WebRTC images: {e}")


def start_gst_pipeline_in_thread():
    """
    在后台线程中启动 WebRTC/GStreamer 管道（gst_cam.main）。
    """

    def _run():
        try:
            print("🚀 [bridge] Starting gst_py_save_images.main() in background thread...")
            gst_cam.main()
        except Exception as e:
            print(f"❌ [bridge] gst_py_save_images exited with error: {e}")

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def main():
    # 先起 GStreamer/WebRTC 管道
    start_gst_pipeline_in_thread()
    # 再起 ROS2 节点
    rclpy.init()
    node = WebrtcImagePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()


