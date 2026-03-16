#!/usr/bin/env python3
"""
整合的策略客户端 - 结合 WebRTC 视频流、WebSocket 状态通信和策略推理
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

try:
    from openpi_client import websocket_client_policy
    POLICY_CLIENT_AVAILABLE = True
except ImportError:
    POLICY_CLIENT_AVAILABLE = False

try:
    from aiowebrtc import gst_py_save_images as gst_cam
except Exception:
    import pathlib as _pathlib
    project_root = _pathlib.Path(__file__).parent.parent.absolute()
    aiowebrtc_dir = project_root / "aiowebrtc"
    if str(aiowebrtc_dir) not in sys.path:
        sys.path.insert(0, str(aiowebrtc_dir))
    import gst_py_save_images as gst_cam

IMG_SIZE = 256
DEFAULT_TASK_INSTRUCTION = "Pick up the blue square and move it to the blue plate"

def start_gst_pipeline_in_thread(receiver):
    def _run():
        try:
            print("🚀 [bridge] Starting WebRTCFrameReceiver...")
            receiver.run()
        except Exception as e:
            print(f"❌ [bridge] Error: {e}")
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t

def quat_to_axisangle(quat):
    if SCIPY_AVAILABLE:
        return R.from_quat(quat).as_rotvec()
    quat = np.asarray(quat)
    x, y, z, w = quat[0], quat[1], quat[2], quat[3]
    w = np.clip(w, -1.0, 1.0)
    den = np.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (np.array([x, y, z]) * 2.0 * math.acos(w)) / den

def axisangle_to_quat(axis_angle):
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy required")
    return R.from_rotvec(axis_angle).as_quat()

def ensure_hwc_uint8(img):
    img = np.asarray(img)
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
            import websockets
        except Exception as e:
            print(f"⚠️ [ws] websockets import failed: {e}")
            return

        while not self._stop_event.is_set():
            try:
                async with websockets.connect(self.uri) as ws:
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

def _safe_joint_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")

def build_state_from_eef(eef_pose, gripper_value=0.0):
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
    parser = argparse.ArgumentParser(description="OpenPI Policy Client")
    parser.add_argument("--ws-host", default="192.168.10.123")
    parser.add_argument("--ws-port", type=int, default=8765)
    parser.add_argument("--policy-host", default="localhost")
    parser.add_argument("--policy-port", type=int, default=8000)
    parser.add_argument("--disable-ws", action="store_true")
    parser.add_argument("--ws-send-rate", type=float, default=10.0)
    parser.add_argument("--task-prompt", type=str, default=DEFAULT_TASK_INSTRUCTION)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--action-rate", type=float, default=5.0)
    return parser.parse_args()

def main():
    args = parse_args()

    receiver = gst_cam.WebRTCFrameReceiver()
    start_gst_pipeline_in_thread(receiver)
    print("✅ WebRTC receiver started")

    ws_client = None
    if not args.disable_ws:
        ws_uri = f"ws://{args.ws_host}:{args.ws_port}"
        ws_client = WSJointStateClient(ws_uri, send_rate_hz=args.ws_send_rate)
        ws_client.start()
        print(f"✅ WebSocket client: {ws_uri}")
    else:
        print("ℹ️ [ws] disabled")

    policy_client = None
    if POLICY_CLIENT_AVAILABLE:
        try:
            policy_client = websocket_client_policy.WebsocketClientPolicy(
                host=args.policy_host,
                port=args.policy_port,
            )
            print(f"✅ Policy client: {args.policy_host}:{args.policy_port}")
        except Exception as e:
            print(f"❌ Policy server connection failed: {e}")
            return 1
    else:
        print("⚠️ Policy client not available")

    if RERUN_AVAILABLE:
        rr.init("openpi_policy_client", spawn=True)
        print("✅ Rerun enabled")

    action_plan = collections.deque()
    current_gripper_state = 0.0
    frame_idx = 0

    try:
        while True:
            with receiver.frame_lock:
                frames = {
                    "main_view": receiver.latest_frames.get("main_view"),
                    "left_hand": receiver.latest_frames.get("left_hand"),
                    "right_hand": receiver.latest_frames.get("right_hand"),
                }

            if ws_client is not None:
                joint_state = ws_client.get_latest_joint_state()
                eef_left, eef_right = ws_client.get_latest_eef_poses()
            else:
                joint_state = None
                eef_left, eef_right = None, None

            base_img = frames.get("main_view")
            wrist_img = frames.get("right_hand")

            if base_img is None or not isinstance(base_img, np.ndarray) or base_img.size == 0:
                base_img_fixed = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            else:
                base_img_fixed = ensure_hwc_uint8(base_img)

            if wrist_img is None or not isinstance(wrist_img, np.ndarray) or wrist_img.size == 0:
                wrist_img_fixed = base_img_fixed
            else:
                wrist_img_fixed = ensure_hwc_uint8(wrist_img)

            if eef_right is not None:
                current_state = build_state_from_eef(eef_right, current_gripper_state)
            else:
                current_state = np.zeros(8, dtype=np.float32)

            if policy_client is not None and not action_plan:
                observation = {
                    "observation/state": current_state,
                    "observation/image": base_img_fixed,
                    "observation/wrist_image": wrist_img_fixed,
                    "prompt": args.task_prompt,
                }

                try:
                    print("🔄 Requesting new action chunk...")
                    result = policy_client.infer(observation)
                    action_chunk = result.get("actions")
                    
                    if action_chunk is not None:
                        print(f"✅ Action chunk: shape={action_chunk.shape}")
                        num_actions = min(args.replan_steps, len(action_chunk))
                        action_plan.extend(action_chunk[:num_actions])
                        print(f"   Added {len(action_plan)} actions")
                    else:
                        print("⚠️  No actions")
                except Exception as e:
                    print(f"❌ Inference error: {e}")
                    import traceback
                    traceback.print_exc()

            if action_plan and ws_client is not None:
                action = action_plan.popleft()
                
                if len(action) >= 7:
                    # 确保是可写的 numpy 数组，避免 scipy 对只读 buffer 报错
                    a = np.array(action, dtype=np.float32, copy=True)

                    # 将前 6 维增量动作放大 5 倍: [dx, dy, dz, drotvec_x, drotvec_y, drotvec_z]
                    # 只放大位姿增量，不改变夹爪的输出
                    scaled_delta = (a[:6] * 3.0).tolist()
                    eef_right_action = scaled_delta

                    # 提取夹爪值（第7维），直接使用 action 输出的值
                    action_gripper = float(a[6])
                    current_gripper_state = action_gripper
                    
                    # 左手保持不动（发送全0增量，6维）
                    eef_left_action = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                    
                    ws_client.update_action(
                        eef_left_action,
                        eef_right_action,
                        gripper_left=None,
                        gripper_right=current_gripper_state
                    )

                    # 日志里显示放大后的 6 维 delta
                    print(
                        f"📤 Action ({len(action_plan)} remaining) | "
                        f"Delta_scaled: [{scaled_delta[0]:.3f}, {scaled_delta[1]:.3f}, {scaled_delta[2]:.3f}, "
                        f"{scaled_delta[3]:.3f}, {scaled_delta[4]:.3f}, {scaled_delta[5]:.3f}] | "
                        f"Gripper: {current_gripper_state:.3f}"
                    )

            if RERUN_AVAILABLE:
                # Keep only a rolling window of 100 frame slots in Rerun.
                # rr.set_time("frame", sequence=frame_idx % 100)
                # 记录原始相机图像
                for name, img in frames.items():
                    if isinstance(img, np.ndarray) and img.size > 0:
                        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        rr.log(f"camera/{name}", rr.Image(img_rgb))
                
                # 记录输入到模型的预处理图像（224x224）
                if isinstance(base_img_fixed, np.ndarray) and base_img_fixed.size > 0:
                    # 转换为 RGB 格式（原始可能是 BGR）
                    base_img_rgb = cv2.cvtColor(base_img_fixed, cv2.COLOR_BGR2RGB)
                    rr.log("model_input/base_image", rr.Image(base_img_rgb))
                
                if isinstance(wrist_img_fixed, np.ndarray) and wrist_img_fixed.size > 0:
                    # 转换为 RGB 格式（原始可能是 BGR）
                    wrist_img_rgb = cv2.cvtColor(wrist_img_fixed, cv2.COLOR_BGR2RGB)
                    rr.log("model_input/wrist_image", rr.Image(wrist_img_rgb))

                if joint_state is not None:
                    for index, j_name in enumerate(joint_state["name"]):
                        joint_path = f"robot/joint_states/{_safe_joint_name(j_name)}"
                        if index < len(joint_state["position"]):
                            rr.log(
                                f"{joint_path}/position",
                                rr.Scalars(float(joint_state["position"][index])),
                            )
                        if index < len(joint_state.get("velocity", [])):
                            rr.log(
                                f"{joint_path}/velocity",
                                rr.Scalars(float(joint_state["velocity"][index])),
                            )
                        if index < len(joint_state.get("effort", [])):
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
                            # rr.TransformAxes3D(0.5),
                        )
                frame_idx += 1

            time.sleep(1.0 / args.action_rate)

    except KeyboardInterrupt:
        print("\n🛑 Shutting down...")
    finally:
        if ws_client is not None:
            ws_client.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
