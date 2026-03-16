#!/usr/bin/env python3

import sys
import argparse
import asyncio
import json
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

        # 支持两种格式：
        # 1) {"joint_states": {"name": [...], "position": [...]}}
        # 2) {"name": [...], "position": [...]}  (直接 joint_state)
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

    @staticmethod
    def _pose_to_msg(pose):
        if pose is None:
            return None
        qx, qy, qz, qw = pose["quat_xyzw"]
        return {
            "position": {"x": pose["x"], "y": pose["y"], "z": pose["z"]},
            "orientation": {"x": qx, "y": qy, "z": qz, "w": qw},
        }

def _safe_joint_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ws-host", default="192.168.10.123")
    parser.add_argument("--ws-port", type=int, default=8765)
    parser.add_argument("--disable-ws", action="store_true")
    parser.add_argument("--ws-send-rate", type=float, default=10.0, help="WS action send rate (Hz)")
    return parser.parse_args()


def main():
    args = parse_args()

    receiver = gst_cam.WebRTCFrameReceiver()
    start_gst_pipeline_in_thread(receiver)
    frame_idx = 0

    ws_client = None
    if not args.disable_ws:
        ws_uri = f"ws://{args.ws_host}:{args.ws_port}"
        ws_client = WSJointStateClient(ws_uri, send_rate_hz=args.ws_send_rate)
        ws_client.start()
    else:
        print("ℹ️ [ws] disabled by --disable-ws")
    print("ℹ️ [ws_sender] 使用同一个 ws client 连接发送 action")

    if RERUN_AVAILABLE:
        rr.init("webrtc_image_bridge", spawn=True)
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

            if ws_client is not None:
                joint_state = ws_client.get_latest_joint_state()
                eef_left, eef_right = ws_client.get_latest_eef_poses()
                eef_left_action = ([0,0,0.01,0,0,0])
                eef_right_action = ([0,0,0.01,0,0,0])
                
                left_gripper = 0.5
                right_gripper = 0.5
                ws_client.update_action(eef_left_action, eef_right_action, left_gripper, right_gripper)
            else:
                joint_state = None
                eef_left, eef_right = None, None

            if RERUN_AVAILABLE:
                # Keep only a rolling window of 100 frame slots in Rerun.
                # rr.set_time("frame", sequence=frame_idx % 100)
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
                            # rr.TransformAxes3D(0.5),
                        )
                frame_idx += 1
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("Shutting down bridge node...")
    finally:
        if ws_client is not None:
            ws_client.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


