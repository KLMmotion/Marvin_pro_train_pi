#!/usr/bin/env python3
"""
相机+控制客户端 - 运行在 Python 3.10 环境（支持 gi/GStreamer）
- 接收 WebRTC 相机图像
- 通过 WebSocket 连接策略服务器进行推理
- 通过 WebSocket 发送动作到机器人
"""

import sys
import argparse
import asyncio
import json
import threading
import time
import collections
import math

import numpy as np
import cv2

try:
    import rerun as rr
    RERUN_AVAILABLE = True
except Exception:
    RERUN_AVAILABLE = False

try:
    from scipy.spatial.transform import Rotation as R
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# 导入策略客户端（通过 WebSocket 连接策略服务器）
try:
    from openpi_client import websocket_client_policy
    POLICY_CLIENT_AVAILABLE = True
except ImportError:
    POLICY_CLIENT_AVAILABLE = False
    print("⚠️  openpi_client 不可用，将无法连接策略服务器")
    print("   请确保在 Python 3.11 环境下安装了 openpi-client")

# 导入 WebRTC 相机模块（需要 gi，Python 3.10）
try:
    from aiowebrtc import gst_py_save_images as gst_cam
except Exception:
    import pathlib as _pathlib
    project_root = _pathlib.Path(__file__).parent.parent.absolute()
    aiowebrtc_dir = project_root / "aiowebrtc"
    if str(aiowebrtc_dir) not in sys.path:
        sys.path.insert(0, str(aiowebrtc_dir))
    import gst_py_save_images as gst_cam

IMG_SIZE = 224
DEFAULT_TASK_INSTRUCTION = "Pick up the blue square and move it to the blue plate"


def start_gst_pipeline_in_thread(receiver):
    """在后台线程启动 WebRTC 接收器"""
    def _run():
        try:
            print("🚀 [camera] Starting WebRTCFrameReceiver...")
            receiver.run()
        except Exception as e:
            print(f"❌ [camera] Error: {e}")
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def quat_to_axisangle(quat):
    """四元数转轴角"""
    if SCIPY_AVAILABLE:
        return R.from_quat(quat).as_rotvec()
    quat = np.asarray(quat)
    x, y, z, w = quat[0], quat[1], quat[2], quat[3]
    w = np.clip(w, -1.0, 1.0)
    den = np.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (np.array([x, y, z]) * 2.0 * math.acos(w)) / den


def ensure_hwc_uint8(img):
    """确保图像是 (H, W, 3) uint8 格式"""
    img = np.asarray(img)
    # 如果是只读缓冲区，创建可写副本
    if not img.flags.writeable:
        img = img.copy()
    if img.ndim == 4 and img.shape[0] == 1:
        img = img[0]
    if img.ndim == 3 and img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    if img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    if img.shape != (IMG_SIZE, IMG_SIZE, 3):
        from PIL import Image
        img = np.array(Image.fromarray(img).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
    return img.astype(np.uint8)


class WSJointStateClient:
    """WebSocket 客户端：接收机器人状态，发送动作"""
    
    def __init__(self, uri: str, reconnect_sec: float = 1.0, send_rate_hz: float = 10.0):
        self.uri = uri
        self.reconnect_sec = reconnect_sec
        self.send_rate_hz = max(0.1, float(send_rate_hz))
        self._latest_joint_state = None
        self._latest_eef_left = None
        self._latest_eef_right = None
        self._pending_action = None
        self._last_send_ts = 0.0
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()

    def get_latest_joint_state(self):
        with self._lock:
            return self._latest_joint_state

    def get_latest_eef_poses(self):
        with self._lock:
            return self._latest_eef_left, self._latest_eef_right

    def update_action(self, eef_left, eef_right, gripper_left=None, gripper_right=None):
        payload = {
            "type": "action",
            "stamp_ns": time.time_ns(),
            "eef_left": eef_left,
            "eef_right": eef_right,
            "gripper_left": gripper_left,
            "gripper_right": gripper_right
        }
        with self._lock:
            self._pending_action = payload

    def _run(self):
        try:
            asyncio.run(self._run_async())
        except Exception as e:
            print(f"❌ [ws] Error: {e}")

    async def _run_async(self):
        try:
            # 使用新的 websockets.client API 以避免 Python 3.10+ 兼容性问题
            from websockets.client import connect as ws_connect
        except Exception as e:
            print(f"⚠️ [ws] websockets import failed: {e}")
            return

        while not self._stop_event.is_set():
            try:
                async with ws_connect(self.uri) as ws:
                    print(f"✅ [ws] Connected to {self.uri}")
                    while not self._stop_event.is_set():
                        now = time.time()
                        if (now - self._last_send_ts) >= (1.0 / self.send_rate_hz):
                            with self._lock:
                                action_payload = self._pending_action
                            if action_payload is not None:
                                await ws.send(json.dumps(action_payload))
                                self._last_send_ts = now

                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=0.02)
                        except asyncio.TimeoutError:
                            continue

                        payload = self._try_parse_json(msg)
                        if payload is None:
                            continue
                        js = self._extract_joint_state(payload)
                        eef_left = self._extract_pose(payload, "eef_left")
                        eef_right = self._extract_pose(payload, "eef_right")
                        if js is not None or eef_left is not None or eef_right is not None:
                            with self._lock:
                                self._latest_joint_state = js
                                if eef_left is not None:
                                    self._latest_eef_left = eef_left
                                if eef_right is not None:
                                    self._latest_eef_right = eef_right
            except Exception as e:
                if not self._stop_event.is_set():
                    print(f"⚠️ [ws] Reconnecting: {e}")
                    await asyncio.sleep(self.reconnect_sec)

    @staticmethod
    def _try_parse_json(msg):
        try:
            return json.loads(msg)
        except Exception:
            return None

    @staticmethod
    def _extract_joint_state(payload):
        if not isinstance(payload, dict):
            return None
        candidate = payload.get("joint_states", payload)
        if not isinstance(candidate, dict):
            return None
        names = candidate.get("name")
        positions = candidate.get("position", candidate.get("positions", []))
        if not isinstance(names, list):
            return None
        if not isinstance(positions, list):
            positions = []
        joint_count = len(names)
        if joint_count == 0:
            return None
        return {
            "name": [str(x) for x in names[:joint_count]],
            "position": [float(x) for x in positions[:joint_count]],
        }

    @staticmethod
    def _extract_pose(payload, key):
        if not isinstance(payload, dict):
            return None
        pose = payload.get(key)
        if not isinstance(pose, dict):
            return None
        position = pose.get("position")
        orientation = pose.get("orientation")
        if not isinstance(position, dict) or not isinstance(orientation, dict):
            return None
        try:
            return {
                "x": float(position["x"]),
                "y": float(position["y"]),
                "z": float(position["z"]),
                "quat_xyzw": [
                    float(orientation["x"]),
                    float(orientation["y"]),
                    float(orientation["z"]),
                    float(orientation["w"]),
                ],
            }
        except (KeyError, TypeError, ValueError):
            return None


def build_state_from_eef(eef_pose, gripper_value=0.0):
    """从末端执行器位姿构建 8 维状态"""
    if eef_pose is None:
        return np.zeros(8, dtype=np.float32)
    pos = np.array([eef_pose["x"], eef_pose["y"], eef_pose["z"]], dtype=np.float32)
    quat = eef_pose["quat_xyzw"]
    rotvec = quat_to_axisangle(quat)
    return np.concatenate([
        pos, rotvec,
        np.array([gripper_value], dtype=np.float32),
        np.array([-gripper_value], dtype=np.float32),
    ])


def parse_args():
    parser = argparse.ArgumentParser(
        description="相机+控制客户端 (Python 3.10) - 连接策略服务器进行推理"
    )
    parser.add_argument("--ws-host", default="192.168.10.123", help="机器人 WebSocket 地址")
    parser.add_argument("--ws-port", type=int, default=8765, help="机器人 WebSocket 端口")
    parser.add_argument("--policy-host", default="localhost", help="策略服务器地址")
    parser.add_argument("--policy-port", type=int, default=8000, help="策略服务器端口")
    parser.add_argument("--disable-ws", action="store_true", help="禁用机器人 WebSocket")
    parser.add_argument("--ws-send-rate", type=float, default=10.0, help="动作发送频率 (Hz)")
    parser.add_argument("--task-prompt", type=str, default=DEFAULT_TASK_INSTRUCTION, help="任务提示词")
    parser.add_argument("--replan-steps", type=int, default=5, help="每次规划执行的动作数")
    parser.add_argument("--action-rate", type=float, default=5.0, help="动作执行频率 (Hz)")
    parser.add_argument("--disable-rerun", action="store_true", help="禁用 Rerun 可视化")
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 80)
    print("📷 相机+控制客户端 (Python 3.10)")
    print(f"   策略服务器: {args.policy_host}:{args.policy_port}")
    print(f"   机器人 WebSocket: {args.ws_host}:{args.ws_port}")
    print("=" * 80)

    # 启动 WebRTC 相机接收器
    receiver = gst_cam.WebRTCFrameReceiver()
    start_gst_pipeline_in_thread(receiver)
    print("✅ WebRTC 相机接收器已启动")

    # 启动机器人 WebSocket 客户端
    ws_client = None
    if not args.disable_ws:
        ws_uri = f"ws://{args.ws_host}:{args.ws_port}"
        ws_client = WSJointStateClient(ws_uri, send_rate_hz=args.ws_send_rate)
        ws_client.start()
        print(f"✅ 机器人 WebSocket 客户端: {ws_uri}")
    else:
        print("ℹ️  机器人 WebSocket 已禁用")

    # 连接策略服务器
    policy_client = None
    if POLICY_CLIENT_AVAILABLE:
        try:
            policy_client = websocket_client_policy.WebsocketClientPolicy(
                host=args.policy_host,
                port=args.policy_port,
            )
            print(f"✅ 策略服务器连接成功: {args.policy_host}:{args.policy_port}")
        except Exception as e:
            print(f"❌ 策略服务器连接失败: {e}")
            print("   请确保策略服务器正在运行:")
            print("   uv run scripts/serve_policy_pick_blue_bottle.py")
            return 1
    else:
        print("⚠️  策略客户端不可用，将无法进行推理")
        print("   提示：策略客户端需要在 Python 3.11 环境下安装")

    # 初始化 Rerun
    if RERUN_AVAILABLE and not args.disable_rerun:
        rr.init("camera_control_client", spawn=True)
        print("✅ Rerun 可视化已启用")

    # 主循环
    action_plan = collections.deque()
    current_gripper_state = 0.0
    frame_idx = 0
    action_interval = 1.0 / args.action_rate

    try:
        while True:
            # 获取相机图像
            with receiver.frame_lock:
                frames = {
                    "main_view": receiver.latest_frames.get("main_view"),
                    "left_hand": receiver.latest_frames.get("left_hand"),
                    "right_hand": receiver.latest_frames.get("right_hand"),
                }

            # 获取机器人状态
            if ws_client is not None:
                joint_state = ws_client.get_latest_joint_state()
                eef_left, eef_right = ws_client.get_latest_eef_poses()
            else:
                joint_state = None
                eef_left, eef_right = None, None

            # 处理图像
            base_img = frames.get("main_view")
            wrist_img = frames.get("right_hand") or frames.get("left_hand")

            if base_img is None or not isinstance(base_img, np.ndarray) or base_img.size == 0:
                base_img_fixed = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            else:
                base_img_fixed = ensure_hwc_uint8(base_img)

            if wrist_img is None or not isinstance(wrist_img, np.ndarray) or wrist_img.size == 0:
                wrist_img_fixed = base_img_fixed
            else:
                wrist_img_fixed = ensure_hwc_uint8(wrist_img)

            # 构建状态
            if eef_right is not None:
                current_state = build_state_from_eef(eef_right, current_gripper_state)
            else:
                current_state = np.zeros(8, dtype=np.float32)

            # 如果动作队列为空，请求新的动作
            if policy_client is not None and not action_plan:
                observation = {
                    "observation/state": current_state,
                    "observation/image": base_img_fixed,
                    "observation/wrist_image": wrist_img_fixed,
                    "prompt": args.task_prompt,
                }

                try:
                    print("🔄 请求新的动作序列...")
                    result = policy_client.infer(observation)
                    action_chunk = result.get("actions")
                    
                    if action_chunk is not None:
                        print(f"✅ 收到动作序列: shape={action_chunk.shape}")
                        num_actions = min(args.replan_steps, len(action_chunk))
                        action_plan.extend(action_chunk[:num_actions])
                        print(f"   已添加 {len(action_plan)} 个动作到队列")
                    else:
                        print("⚠️  策略服务器未返回动作")
                except Exception as e:
                    print(f"❌ 推理错误: {e}")
                    import traceback
                    traceback.print_exc()

            # 执行动作
            if action_plan and ws_client is not None and eef_right is not None:
                action = action_plan.popleft()
                
                if len(action) >= 7:
                    delta_pos = action[:3]
                    delta_rotvec = action[3:6]
                    action_gripper = action[6]
                    
                    # 计算新位姿
                    current_pos = np.array([eef_right["x"], eef_right["y"], eef_right["z"]])
                    current_quat = eef_right["quat_xyzw"]
                    
                    new_pos = current_pos + delta_pos
                    
                    if SCIPY_AVAILABLE:
                        current_rot = R.from_quat(current_quat)
                        delta_rot = R.from_rotvec(delta_rotvec)
                        new_rot = delta_rot * current_rot
                        new_quat = new_rot.as_quat()
                    else:
                        new_quat = current_quat
                    
                    # 处理夹爪
                    if action_gripper > 0.02:
                        current_gripper_state = 1.0
                    elif action_gripper < -0.01:
                        current_gripper_state = 0.0
                    
                    # 构建动作消息
                    eef_right_action = {
                        "position": {"x": float(new_pos[0]), "y": float(new_pos[1]), "z": float(new_pos[2])},
                        "orientation": {"x": float(new_quat[0]), "y": float(new_quat[1]), 
                                       "z": float(new_quat[2]), "w": float(new_quat[3])},
                    }
                    
                    eef_left_action = None
                    if eef_left is not None:
                        eef_left_action = {
                            "position": {"x": eef_left["x"], "y": eef_left["y"], "z": eef_left["z"]},
                            "orientation": {"x": eef_left["quat_xyzw"][0], "y": eef_left["quat_xyzw"][1],
                                           "z": eef_left["quat_xyzw"][2], "w": eef_left["quat_xyzw"][3]},
                        }
                    
                    ws_client.update_action(
                        eef_left_action,
                        eef_right_action,
                        gripper_left=None,
                        gripper_right=current_gripper_state
                    )
                    
                    print(f"📤 执行动作 (剩余 {len(action_plan)}) | 位置: [{new_pos[0]:.3f}, {new_pos[1]:.3f}, {new_pos[2]:.3f}] | 夹爪: {current_gripper_state:.1f}")

            # Rerun 可视化
            if RERUN_AVAILABLE and not args.disable_rerun:
                rr.set_time("frame", sequence=frame_idx)
                for name, img in frames.items():
                    if isinstance(img, np.ndarray) and img.size > 0:
                        # 如果是只读缓冲区，创建可写副本
                        if not img.flags.writeable:
                            img = img.copy()
                        # 检查图像格式并正确转换
                        if img.ndim == 2:
                            # 单通道图像，转换为 RGB
                            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                        elif img.ndim == 3:
                            if img.shape[2] == 3:
                                # 3通道图像，假设是 BGR，转换为 RGB
                                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            elif img.shape[2] == 4:
                                # 4通道图像（BGRA），转换为 RGB
                                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
                            else:
                                # 其他情况，直接使用
                                img_rgb = img
                        else:
                            # 不支持的格式，跳过
                            continue
                        rr.log(f"camera/{name}", rr.Image(img_rgb))

                if joint_state is not None:
                    for index, j_name in enumerate(joint_state["name"]):
                        if index < len(joint_state["position"]):
                            rr.log(
                                f"robot/joint_states/{j_name.replace('/', '_')}/position",
                                rr.Scalars(float(joint_state["position"][index])),
                            )

                for side, pose in (("eef_left", eef_left), ("eef_right", eef_right)):
                    if pose is None:
                        continue
                    rr.log(
                        f"robot/{side}",
                        rr.Transform3D(
                            translation=[pose["x"], pose["y"], pose["z"]],
                            quaternion=rr.Quaternion(xyzw=pose["quat_xyzw"]),
                        ),
                        rr.TransformAxes3D(0.5),
                    )
                frame_idx += 1

            time.sleep(action_interval)

    except KeyboardInterrupt:
        print("\n🛑 正在关闭...")
    finally:
        if ws_client is not None:
            ws_client.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
