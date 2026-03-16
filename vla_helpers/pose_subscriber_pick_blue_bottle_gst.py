#!/usr/bin/env python3
"""
Minimal TEST version for OpenPI LIBERO policy (Pick Blue Bottle, WebRTC 三视角版本).

原始版本是用 RealSense + ROS2 直接拿相机图像。
现在的设备改成走 WebRTC，我们复用 `aiowebrtc/gst_py_save_images.py`：

- `gst_py_save_images.py` 通过 WebRTC/GStreamer 接收四宫格视频流，
  并在内存中维护三路视角：
    latest_frames["main_view"], latest_frames["left_hand"], latest_frames["right_hand"]
- 本脚本通过导入该模块，从其内存中的 latest_frames 里取出 **右下角 right_hand 视角**
- 对于 LIBERO，如果只有两个 image 当输入，统一都用 right_hand：
    "observation/image"        ← right_hand
    "observation/wrist_image"  ← right_hand
"""

import argparse
import sys
import time
import collections
import math

import numpy as np

from openpi_client import websocket_client_policy

# OpenCV 仅用于 BGR<->RGB 转换，如果没有也可以跑，只是颜色通道假定为 RGB
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("⚠️  cv2 not available. Install with: pip install opencv-python")


# =========================
# Configuration
# =========================

IMG_SIZE = 224

# LIBERO expects 8-dim joint state
state = [0.0] * 8

# Default task instruction (can be overridden via --prompt argument)
task_instruction = "Pick up the blue square and move it in the  blue plate and return to the original position"


# =========================
# Quaternion to Axis-Angle
# =========================

def _quat2axisangle(quat):
    """
    Convert quaternion to axis-angle representation.
    Copied from robosuite.

    Args:
        quat: quaternion [x, y, z, w]

    Returns:
        axis-angle vector [x, y, z]
    """
    quat = np.asarray(quat)

    if len(quat) == 4:
        x, y, z, w = quat[0], quat[1], quat[2], quat[3]
    else:
        raise ValueError(f"Quaternion must have 4 elements, got {len(quat)}")

    if w > 1.0:
        w = 1.0
    elif w < -1.0:
        w = -1.0

    den = np.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)

    return (np.array([x, y, z]) * 2.0 * math.acos(w)) / den


# =========================
# ROS2 Node
# =========================

class PoseSubscriber:
    def __init__(self, pose_topic: str, action_topic: str, gripper_topic: str = "/gripper/feedback_R"):
        pass

    def publish_action(self, action: np.ndarray):
        pass


    # =========================
    # Image helpers (LIBERO)
    # =========================


# =========================
# Main
# =========================

def main(argv=None):
    parser = argparse.ArgumentParser(
        description='ROS2 Pose subscriber with OpenPI LIBERO policy inference (WebRTC 三视角版)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test mode (no ROS2 required), 使用 WebRTC 三视角（右下角作为输入）
  python3 packages/pose_subscriber_pick_blue_bottle_gst.py --test-mode

  # With ROS2:
  python3 packages/pose_subscriber_pick_blue_bottle_gst.py --topic /info/eef_right
        """
    )
    parser.add_argument('--topic', '-t', default='/info/eef_right',
                        help='ROS2 topic to subscribe to (eef_pose, 7-dim: pos+quat)')
    parser.add_argument('--action-topic', default='/libero/actions',
                        help='ROS2 topic to publish actions (default: /libero/actions)')
    parser.add_argument('--gripper-topic', default='/gripper/feedback_R',
                        help='ROS2 topic to subscribe to for right gripper value (default: /gripper/feedback_R)')

    parser.add_argument('--host', default='localhost', help='Policy server host (default: localhost)')
    parser.add_argument('--port', type=int, default=8000, help='Policy server port (default: 8000)')
    parser.add_argument('--test-mode', action='store_true',
                        help='Run in test mode without ROS2 (for testing policy server connection)')
    parser.add_argument('--publish-actions', action='store_true', default=True,
                        help='Publish actions to ROS2 topic (default: True)')
    parser.add_argument('--image-topic', default='/camera/right_hand',
                        help='ROS2 topic to subscribe to for image input (default: /camera/right_hand)')

    args = parser.parse_args(argv)

    # =========================
    # TEST MODE（无 ROS2）
    # =========================
    if args.test_mode:
        print("🧪 TEST MODE: Running without ROS2 (LIBERO, WebRTC three-view input)")

        try:
            client = websocket_client_policy.WebsocketClientPolicy(
                host=args.host,
                port=args.port,
            )
            print("✅ Connected to policy server")
        except Exception as e:
            print(f"❌ Failed to connect to policy server: {e}")
            print("   Make sure the policy server is running, e.g.:")
            print("   uv run scripts/serve_policy_pick_blue_bottle.py")
            return 1

        action_plan = collections.deque()
        replan_steps = 5  # 每执行 5 个动作后重新规划（使用新的 chunk）

        try:
            while True:
                # TEST 模式下当前不依赖 ROS 图像，使用零图像（用于调试 policy）
                base_img_fixed = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                wrist_img_fixed = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

                # 在测试模式下使用默认状态
                current_state = np.array(state, dtype=np.float32)

                print("🧪 INPUT SOURCE: Fake / zero image (TEST MODE, no ROS image)")

                print(f"🔍 base mean: {base_img_fixed.mean():.2f}, wrist mean: {wrist_img_fixed.mean():.2f}")

                # 如果 action 队列为空，调用推理获取新的 chunk
                if not action_plan:
                    observation = {
                        "observation/state": current_state,
                        "observation/image": base_img_fixed,
                        "observation/wrist_image": wrist_img_fixed,
                        "prompt": task_instruction,
                    }

                    try:
                        print("🔄 Action queue empty, requesting new action chunk...")
                        result = client.infer(observation)
                        action_chunk = result.get("actions")
                        if action_chunk is not None:
                            print(f"✅ Action chunk received: shape={action_chunk.shape}")
                            action_plan.extend(action_chunk[:replan_steps])
                            print(f"   Added {len(action_plan)} actions to queue")
                        else:
                            print("⚠️  No actions in response")
                            time.sleep(0.2)
                            continue
                    except Exception as e:
                        print(f"❌ Inference error: {e}")
                        import traceback
                        traceback.print_exc()
                        time.sleep(0.2)
                        continue

                # 从队列中取出一个动作
                action = action_plan.popleft()
                print(f"📤 Executing action from queue ({len(action_plan)} remaining)")
                print(f"   Action: {action}")

                # 打印 gripper 信息（第 6 维）
                if len(action) >= 7:
                    gripper_value = action[6]
                    gripper_cmd = 1.0 if gripper_value > 0.02 else 0.0
                    print(f"   🔍 Gripper value (dim 6): {gripper_value:.6f}")
                    print(f"      → Would be set to {gripper_cmd:.1f} "
                          f"({'close' if gripper_cmd > 0.5 else 'open'})")
                else:
                    print(f"   ⚠️  Action has {len(action)} dims, expected at least 7")

                time.sleep(0.5)

        except KeyboardInterrupt:
            print("\n🛑 Interrupted")
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            return 1

        return 0

    # =========================
    # ROS2 MODE
    # =========================
    if rclpy is None:
        print("❌ rclpy not available. Run inside ROS2 environment or use --test-mode")
        sys.exit(1)

    # 连接 OpenPI 推理服务器
    print(f"🔌 Connecting to policy server at {args.host}:{args.port}...")
    try:
        client = websocket_client_policy.WebsocketClientPolicy(
            host=args.host,
            port=args.port,
        )
        print("✅ Connected to policy server")
    except Exception as e:
        print(f"❌ Failed to connect to policy server: {e}")
        print("   Make sure the policy server is running, e.g.:")
        print("   uv run scripts/serve_policy_pick_blue_bottle.py")
        return 1

    rclpy.init()
    node = PoseSubscriber(args.topic, args.action_topic, args.gripper_topic, args.image_topic)

    if args.publish_actions:
        print(f"📤 Publishing actions to: {args.action_topic}")

    # 在进入主循环前等待第一帧图像，避免在没有视觉的情况下规划
    print(f"⏳ Waiting for first image on topic: {args.image_topic} ...")
    first_image_wait_start = time.time()
    while node.latest_image_bgr is None and (time.time() - first_image_wait_start) < 15.0:
        rclpy.spin_once(node, timeout_sec=0.1)
    if node.latest_image_bgr is None:
        print("⚠️  No image received within 15s, will proceed with zero images.")
    else:
        print("✅ First image received, starting control loop.")

    action_plan = collections.deque()
    replan_steps = 5

    try:
        while True:
            # 从 ROS 图像缓存获取最新图像（来自 WebRTC 桥接节点）
            if node.latest_image_bgr is not None:
                img_bgr = node.latest_image_bgr
                if CV2_AVAILABLE:
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                else:
                    img_rgb = img_bgr[:, :, ::-1]
                base_img_fixed = ensure_hwc_uint8(img_rgb)
                wrist_img_fixed = base_img_fixed.copy()
            else:
                base_img_fixed = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                wrist_img_fixed = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

            # 获取当前 8 维 state
            if hasattr(node, 'latest_state'):
                current_state = node.latest_state
            else:
                current_state = np.array(state, dtype=np.float32)

            # 判断输入源并打印
            if node.latest_image_bgr is not None:
                print("📷 INPUT SOURCE: ROS image from WebRTC bridge (right_hand)")
            else:
                print("🧪 INPUT SOURCE: Fake / zero image (no ROS image yet)")

            print(f"🔍 base mean: {base_img_fixed.mean():.2f}, wrist mean: {wrist_img_fixed.mean():.2f}")

            # 如果 action 队列为空，调用推理获取新的 chunk
            if not action_plan:
                observation = {
                    "observation/state": current_state,
                    "observation/image": base_img_fixed,
                    "observation/wrist_image": wrist_img_fixed,
                    "prompt": task_instruction,
                }

                try:
                    print("🔄 Action queue empty, requesting new action chunk...")
                    result = client.infer(observation)
                    action_chunk = result.get("actions")

                    if action_chunk is not None:
                        print(f"✅ Action chunk received: shape={action_chunk.shape}")
                        action_plan.extend(action_chunk[:replan_steps])
                        print(f"   Added {len(action_plan)} actions to queue")
                    else:
                        print("⚠️  No actions in response")
                        rclpy.spin_once(node, timeout_sec=0.1)
                        continue

                except Exception as e:
                    print(f"❌ Inference error: {e}")
                    import traceback
                    traceback.print_exc()
                    rclpy.spin_once(node, timeout_sec=0.1)
                    continue

            # 从队列中取出一个动作
            action = action_plan.popleft()
            print(f"📤 Executing action from queue ({len(action_plan)} remaining)")
            print(f"   Action: {action}")

            # 打印 gripper 信息（第 6 维）
            if len(action) >= 7:
                gripper_value = action[6]
                print(f"   🔍 Gripper value (dim 6): {gripper_value:.6f}")

            # 发布到 ROS2
            if args.publish_actions:
                node.publish_action(action)

            rclpy.spin_once(node, timeout_sec=0.1)
            time.sleep(0.2)  # 5 Hz

    except KeyboardInterrupt:
        print("\n🛑 Interrupted")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()


