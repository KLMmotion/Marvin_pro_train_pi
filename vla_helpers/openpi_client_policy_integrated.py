#!/usr/bin/env python3
"""
集成的 OpenPI 客户端 - 合并了图像接收、策略推理和动作发送功能
结合了 Openpi_client.py 和 serve_policy_pick_blue_bottle.py 的功能
"""

import sys
import argparse
import asyncio
import json
import threading
import time
import pathlib
import logging
import math
import collections

import numpy as np
import cv2
try:
    import rerun as rr
    RERUN_AVAILABLE = True
except Exception:
    RERUN_AVAILABLE = False

# 确保 openpi 模块可以被导入
project_root = pathlib.Path(__file__).parent.parent.absolute()
if str(project_root / "src") not in sys.path:
    sys.path.insert(0, str(project_root / "src"))
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# 导入 WebRTC 相机模块
try:
    from aiowebrtc import gst_py_save_images as gst_cam
except Exception:
    import pathlib as _pathlib
    aiowebrtc_dir = project_root / "aiowebrtc"
    if str(aiowebrtc_dir) not in sys.path:
        sys.path.insert(0, str(aiowebrtc_dir))
    import gst_py_save_images as gst_cam  # type: ignore[import]

# 导入策略相关模块
try:
    from openpi.policies import policy as _policy
    from openpi.policies import policy_config as _policy_config
    from openpi.training import config as _config
    from openpi_client import base_policy as _base_policy
except ImportError as e:
    print(f"❌ Failed to import openpi modules: {e}")
    print("   Please run this script with: uv run scripts/openpi_client_policy_integrated.py")
    sys.exit(1)


# =========================
# Hard-coded Configuration
# =========================

# Checkpoint 路径（硬编码）
CHECKPOINT_DIR = pathlib.Path(
    "/home/wyz/openpi/checkpoints/"
    "pi05_pick_blue_bottle_libero_downsample4x/"
    "plate_new_finetune/"
    "30000"  # 使用最新的 30000 步 checkpoint
)

# Config 名称
CONFIG_NAME = "pi05_pick_blue_bottle_libero_downsample4x"

# 默认 prompt
DEFAULT_PROMPT = "Pick up the blue square and move it to the blue plate"

# 图像尺寸
IMG_SIZE = 224


# =========================
# Helper Functions
# =========================

def start_gst_pipeline_in_thread(receiver):
    """在后台线程中启动 WebRTC/GStreamer 管道。"""
    def _run():
        try:
            print("🚀 [bridge] Starting WebRTCFrameReceiver in background thread...")
            receiver.run()
        except Exception as e:
            print(f"❌ [bridge] gst_py_save_images exited with error: {e}")

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def _quat2axisangle(quat):
    """
    Convert quaternion to axis-angle representation.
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


def ensure_hwc_uint8(img: np.ndarray) -> np.ndarray:
    """
    Ensure image is (H, W, 3) uint8 for LIBERO policy.
    """
    img = np.asarray(img)

    # 去掉 batch 维
    if img.ndim == 4 and img.shape[0] == 1:
        img = img[0]

    # CHW -> HWC (如果当前是 CHW 格式)
    if img.ndim == 3 and img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))

    # 灰度 -> RGB
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)

    # 单通道 -> 3 通道
    if img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)

    # 确保是 (224, 224, 3)
    if img.shape != (IMG_SIZE, IMG_SIZE, 3):
        from PIL import Image
        img_pil = Image.fromarray(img)
        img_pil = img_pil.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        img = np.array(img_pil)

    assert img.shape == (IMG_SIZE, IMG_SIZE, 3), f"Bad image shape: {img.shape}, expected ({IMG_SIZE}, {IMG_SIZE}, 3)"

    return img.astype(np.uint8)


def _safe_joint_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


# =========================
# WebSocket Client for Joint States
# =========================

class WSJointStateClient:
    """Background WebSocket client that tracks latest joint states."""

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
            "eef_left": (eef_left),
            "eef_right": (eef_right),
            "gripper_left": gripper_left,
            "gripper_right": gripper_right
        }
        with self._lock:
            self._pending_action = payload

    def _run(self):
        try:
            asyncio.run(self._run_async())
        except Exception as e:
            print(f"❌ [ws] client exited with error: {e}")

    async def _run_async(self):
        try:
            import websockets
        except Exception as e:
            print(f"⚠️ [ws] websockets import failed: {e}")
            return

        while not self._stop_event.is_set():
            try:
                async with websockets.connect(self.uri) as ws:
                    print(f"✅ [ws] Connected to {self.uri}")
                    while not self._stop_event.is_set():
                        # same client connection send action payloads (rate-limited)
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
                    print(f"⚠️ [ws] reconnecting after error: {e}")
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
        velocities = candidate.get("velocity", candidate.get("vel", []))
        efforts = candidate.get("effort", [])

        if not isinstance(names, list):
            return None

        if not isinstance(positions, list):
            positions = []
        if not isinstance(velocities, list):
            velocities = []
        if not isinstance(efforts, list):
            efforts = []

        joint_count = len(names)
        if joint_count == 0:
            return None
        return {
            "name": [str(x) for x in names[:joint_count]],
            "position": [float(x) for x in positions[:joint_count]],
            "velocity": [float(x) for x in velocities[:joint_count]],
            "effort": [float(x) for x in efforts[:joint_count]],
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


# =========================
# Policy Creation
# =========================

def create_policy(default_prompt: str) -> _base_policy.BasePolicy:
    """Create a policy from the hard-coded checkpoint."""
    checkpoint_path = CHECKPOINT_DIR
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint directory not found: {checkpoint_path}\n"
            f"Please check the path in the script."
        )
    
    logging.info(f"Loading checkpoint from: {checkpoint_path}")
    logging.info(f"Using config: {CONFIG_NAME}")
    
    # Load config
    train_config = _config.get_config(CONFIG_NAME)
    
    # Create base policy
    base_policy = _policy_config.create_trained_policy(
        train_config,
        str(checkpoint_path),
        default_prompt=default_prompt,
    )
    
    logging.info("✅ Policy created (actions already unnormalized by OpenPI)")
    
    return base_policy


def warmup_policy(policy: _base_policy.BasePolicy, default_prompt: str) -> None:
    """Warmup the policy by running a dummy inference."""
    logging.info("🔥 Warming up policy (compiling model for faster inference)...")
    
    dummy_observation = {
        "observation/state": np.zeros(8, dtype=np.float32),
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "prompt": default_prompt,
    }
    
    try:
        result = policy.infer(dummy_observation)
        logging.info(f"✅ Policy warmup completed. Action shape: {result.get('actions', 'N/A')}")
    except Exception as e:
        logging.warning(f"⚠️  Policy warmup failed (non-fatal): {e}")


# =========================
# State Construction
# =========================

def build_state_from_eef_pose(eef_pose, gripper_value=0.0):
    """
    从末端执行器位姿构建 8 维状态向量。
    
    Args:
        eef_pose: 包含位置和四元数的字典，格式为:
            {"x": float, "y": float, "z": float, "quat_xyzw": [x, y, z, w]}
        gripper_value: 夹爪值 (默认 0.0)
    
    Returns:
        8 维状态向量: [pos(3), rotvec(3), gripper(1), -gripper(1)]
    """
    if eef_pose is None:
        # 如果位姿不可用，使用零值
        ee_pos = np.zeros(3, dtype=np.float32)
        ee_rotvec = np.zeros(3, dtype=np.float32)
    else:
        # 提取位置
        ee_pos = np.array([eef_pose["x"], eef_pose["y"], eef_pose["z"]], dtype=np.float32)
        
        # 提取四元数并转换为 axis-angle
        quat = np.array(eef_pose["quat_xyzw"], dtype=np.float32)
        ee_rotvec = _quat2axisangle(quat)
    
    # 组合：位置(3) + 旋转向量(3) + 夹爪值(1) + 夹爪值相反数(1) = 8维
    state = np.concatenate([
        ee_pos,                    # 3-dim: EEF position
        ee_rotvec,                 # 3-dim: EEF rotation (axis-angle)
        np.array([gripper_value], dtype=np.float32),  # 7th dim: gripper value
        np.array([-gripper_value], dtype=np.float32),  # 8th dim: -gripper value
    ])
    
    return state


# =========================
# Main Function
# =========================

def parse_args():
    parser = argparse.ArgumentParser(
        description="集成的 OpenPI 客户端 - 接收图像和状态，运行策略推理，发送动作"
    )
    parser.add_argument("--ws-host", default="192.168.10.123", help="WebSocket 服务器地址")
    parser.add_argument("--ws-port", type=int, default=8765, help="WebSocket 服务器端口")
    parser.add_argument("--disable-ws", action="store_true", help="禁用 WebSocket 连接")
    parser.add_argument("--ws-send-rate", type=float, default=10.0, help="WebSocket 动作发送频率 (Hz)")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="任务提示词")
    parser.add_argument("--action-rate", type=float, default=5.0, help="动作执行频率 (Hz)")
    parser.add_argument("--replan-steps", type=int, default=5, help="每执行多少个动作后重新规划")
    parser.add_argument("--disable-rerun", action="store_true", help="禁用 Rerun 可视化")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, force=True)

    # 创建策略
    print("=" * 80)
    print("🔧 正在加载策略模型...")
    print(f"   Checkpoint: {CHECKPOINT_DIR}")
    print(f"   Config: {CONFIG_NAME}")
    print(f"   Prompt: {args.prompt}")
    print("=" * 80)
    
    try:
        policy = create_policy(args.prompt)
        warmup_policy(policy, args.prompt)
        print("✅ 策略模型加载完成")
    except Exception as e:
        print(f"❌ 策略模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # 启动 WebRTC 图像接收器
    receiver = gst_cam.WebRTCFrameReceiver()
    start_gst_pipeline_in_thread(receiver)
    print("✅ WebRTC 图像接收器已启动")

    # 启动 WebSocket 客户端（用于接收状态和发送动作）
    ws_client = None
    if not args.disable_ws:
        ws_uri = f"ws://{args.ws_host}:{args.ws_port}"
        ws_client = WSJointStateClient(ws_uri, send_rate_hz=args.ws_send_rate)
        ws_client.start()
        print(f"✅ WebSocket 客户端已连接到 {ws_uri}")
    else:
        print("ℹ️  WebSocket 已禁用")

    # 初始化 Rerun（如果可用）
    if RERUN_AVAILABLE and not args.disable_rerun:
        rr.init("openpi_client_policy_integrated", spawn=True)
        print("✅ Rerun 可视化已启用")
    else:
        print("⚠️  Rerun 不可用或已禁用")

    # 维护 action chunk 队列
    action_plan = collections.deque()
    frame_idx = 0
    action_interval = 1.0 / args.action_rate

    try:
        while True:
            # 获取最新图像
            with receiver.frame_lock:
                frames = {
                    "main_view": receiver.latest_frames.get("main_view"),
                    "left_hand": receiver.latest_frames.get("left_hand"),
                    "right_hand": receiver.latest_frames.get("right_hand"),
                }

            # 获取 base 图像（使用 main_view）
            base_img = frames.get("main_view")
            if base_img is None or not isinstance(base_img, np.ndarray) or base_img.size == 0:
                base_img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            else:
                base_img = ensure_hwc_uint8(base_img)

            # 获取 wrist 图像（使用 right_hand，如果没有则使用 left_hand）
            wrist_img = frames.get("right_hand") or frames.get("left_hand")
            if wrist_img is None or not isinstance(wrist_img, np.ndarray) or wrist_img.size == 0:
                wrist_img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            else:
                wrist_img = ensure_hwc_uint8(wrist_img)

            # 获取状态
            if ws_client is not None:
                joint_state = ws_client.get_latest_joint_state()
                eef_left, eef_right = ws_client.get_latest_eef_poses()
                
                # 使用右臂位姿构建状态（如果可用）
                if eef_right is not None:
                    # 假设 gripper 值为 0.0（可以从 joint_state 或其他地方获取）
                    gripper_value = 0.0
                    current_state = build_state_from_eef_pose(eef_right, gripper_value)
                else:
                    # 如果位姿不可用，使用零状态
                    current_state = np.zeros(8, dtype=np.float32)
            else:
                joint_state = None
                eef_left, eef_right = None, None
                current_state = np.zeros(8, dtype=np.float32)

            # 如果 action 队列为空，调用推理获取新的 chunk
            if not action_plan:
                observation = {
                    "observation/state": current_state,
                    "observation/image": base_img,
                    "observation/wrist_image": wrist_img,
                    "prompt": args.prompt,
                }

                try:
                    print("🔄 动作队列为空，向策略请求新的 action chunk ...")
                    result = policy.infer(observation)
                    action_chunk = result.get("actions")
                    if isinstance(action_chunk, np.ndarray) and action_chunk.size > 0:
                        # 只把前 replan_steps 个动作加入队列
                        action_plan.extend(action_chunk[: args.replan_steps])
                        print(f"✅ 收到 action chunk，shape={action_chunk.shape}，队列长度={len(action_plan)}")
                    else:
                        print("⚠️ 策略返回的 actions 为空或格式不正确")
                except Exception as e:
                    print(f"❌ 推理出错: {e}")
                    import traceback
                    traceback.print_exc()

            # 直接每个循环都尝试执行一个动作（由外层 sleep 控制频率）
            if action_plan:
                action = action_plan.popleft()
                print(f"📤 执行动作（剩余 {len(action_plan)} 个）")
                print(f"   Action: {action}")

                # 将 LIBERO 动作映射到 eef + gripper 指令
                # 约定: [dx, dy, dz, drx, dry, drz, gripper] （至少 7 维）
                if isinstance(action, np.ndarray):
                    a = action.astype(float).flatten()
                else:
                    a = np.array(action, dtype=float).flatten()

                # 默认 6 维 eef delta，最后一维是 gripper
                eef_delta = np.zeros(6, dtype=float)
                gripper_cmd = 0.0
                if a.size >= 6:
                    eef_delta[:6] = a[:6]
                if a.size >= 7:
                    # 简单阈值：>0.02 认为 close，其他 open
                    raw_g = a[6]
                    gripper_cmd = 1.0 if raw_g > 0.02 else 0.0
                    print(f"   🔍 Gripper raw={raw_g:.6f} → cmd={gripper_cmd:.1f}")

                # 这里只控制右臂，左臂保持不动
                eef_left_action = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                eef_right_action = eef_delta.tolist()

                if ws_client is not None:
                    ws_client.update_action(
                        eef_left_action,
                        eef_right_action,
                        gripper_left=gripper_cmd,
                        gripper_right=gripper_cmd,
                    )

            # Rerun 可视化
            if RERUN_AVAILABLE and not args.disable_rerun:
                for name, img in frames.items():
                    if isinstance(img, np.ndarray) and img.size > 0:
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        rr.log(f"camera/{name}", rr.Image(img_rgb))

                if joint_state is not None:
                    for index, j_name in enumerate(joint_state["name"]):
                        joint_path = f"robot/joint_states/{_safe_joint_name(j_name)}"
                        if index < len(joint_state["position"]):
                            rr.log(
                                f"{joint_path}/position",
                                rr.Scalars(float(joint_state["position"][index])),
                            )
                        if index < len(joint_state["velocity"]):
                            rr.log(
                                f"{joint_path}/velocity",
                                rr.Scalars(float(joint_state["velocity"][index])),
                            )
                        if index < len(joint_state["effort"]):
                            rr.log(
                                f"{joint_path}/effort",
                                rr.Scalars(float(joint_state["effort"][index])),
                            )

                    for side, pose in (("eef_left", eef_left), ("eef_right", eef_right)):
                        if pose is None:
                            continue
                        side_path = f"robot/{side}"
                        rr.log(
                            side_path,
                            rr.Transform3D(
                                translation=[pose["x"], pose["y"], pose["z"]],
                                quaternion=rr.Quaternion(xyzw=pose["quat_xyzw"]),
                            ),
                            rr.TransformAxes3D(0.5),
                        )

                frame_idx += 1

            # 控制循环频率
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n🛑 用户中断，准备退出...")
    finally:
        if ws_client is not None:
            ws_client.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main() or 0)