"""
从现有的 LeRobot v2.1 parquet+video 数据集（如 `lerobot_datasets0313`）重新生成一个
几何 action + 下采样 4x 的数据集。

需求对应：
- 输入: 现有的数据集根目录，例如 `/home/wyz/openpi/lerobot_datasets0313`
  - meta/info.json: v2.1 schema，含 `data_path`, `video_path`, `features`
  - data/chunk-XXX/episode_XXXXXX.parquet: 含 `observation.state`, `action` 等
  - videos/chunk-XXX/observation.images.right_eye/episode_XXXXXX.mp4
  - videos/chunk-XXX/observation.images.right_wrist/episode_XXXXXX.mp4
- 输出: 一个新的 LeRobot 数据集（v2.1 风格），
  - 只保留两路图像: `image` = right_eye, `wrist_image` = right_wrist，尺寸 224x224
  - `state`: 8 维 [3D EEF 位置, 3D EEF 轴角, 1D 夹爪值, 1D 夹爪值相反数]
  - `actions`: 7 维 [6D EEF 几何增量, 1D 夹爪动作]，和 hdf5 转 lerobot 的脚本一致
  - 时间下采样 4 倍

使用示例:
uv run examples/libero/convert_parquet_libero_to_lerobot_downsample4x.py \
  --src_root /home/wyz/openpi/lerobot_datasets0313 \
  --repo_name your_hf_username/libero_from_parquet_downsample4x
"""

from pathlib import Path

import json

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from scipy.spatial.transform import Rotation as R
import tyro


def handle_nan_values(data: np.ndarray) -> np.ndarray:
    """与 hdf5 转换脚本中相同的 NaN 处理逻辑。"""
    data_clean = data.copy()

    if len(data_clean.shape) == 1:
        for i in range(len(data_clean)):
            if np.isnan(data_clean[i]):
                if i == 0:
                    for j in range(1, len(data_clean)):
                        if not np.isnan(data_clean[j]):
                            data_clean[i] = data_clean[j]
                            break
                elif i == len(data_clean) - 1:
                    for j in range(len(data_clean) - 2, -1, -1):
                        if not np.isnan(data_clean[j]):
                            data_clean[i] = data_clean[j]
                            break
                else:
                    for j in range(i - 1, -1, -1):
                        if not np.isnan(data_clean[j]):
                            data_clean[i] = data_clean[j]
                            break
    else:
        for i in range(len(data_clean)):
            if np.isnan(data_clean[i]).any():
                if i == 0:
                    for j in range(1, len(data_clean)):
                        if not np.isnan(data_clean[j]).any():
                            data_clean[i] = data_clean[j]
                            break
                elif i == len(data_clean) - 1:
                    for j in range(len(data_clean) - 2, -1, -1):
                        if not np.isnan(data_clean[j]).any():
                            data_clean[i] = data_clean[j]
                            break
                else:
                    for j in range(i - 1, -1, -1):
                        if not np.isnan(data_clean[j]).any():
                            data_clean[i] = data_clean[j]
                            break

    return data_clean


def axisangle_to_quat(axis_angle: np.ndarray) -> np.ndarray:
    """axis-angle -> quat(xyzw)"""
    return R.from_rotvec(axis_angle).as_quat()


def quat_to_axisangle(quat: np.ndarray) -> np.ndarray:
    """quat(xyzw) -> axis-angle"""
    return R.from_quat(quat).as_rotvec()


def relative_axisangle(aa_t: np.ndarray, aa_t1: np.ndarray) -> np.ndarray:
    """Compute relative rotation from t -> t+1 in axis-angle."""
    q_t = axisangle_to_quat(aa_t)
    q_t1 = axisangle_to_quat(aa_t1)
    q_rel = R.from_quat(q_t1) * R.from_quat(q_t).inv()
    return q_rel.as_rotvec()


def compute_geom_action(
    ee_pos_t: np.ndarray,
    ee_ori_t: np.ndarray,
    ee_pos_t1: np.ndarray,
    ee_ori_t1: np.ndarray,
) -> np.ndarray:
    """与 hdf5 转换脚本保持一致的 6D 几何 action."""
    delta_pos = ee_pos_t1 - ee_pos_t
    delta_ori = relative_axisangle(ee_ori_t, ee_ori_t1)
    return np.concatenate([delta_pos, delta_ori], axis=0)


def resize_image(image: np.ndarray, target_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """调整图像大小到 224x224，并保证 uint8 RGB。"""
    if image is None:
        return np.zeros((*target_size, 3), dtype=np.uint8)
    if image.shape[:2] != target_size:
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_CUBIC)
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
    return image


def read_video_frames(video_path: Path, expected_len: int | None = None) -> np.ndarray:
    """读取整段 MP4，返回 (T, H, W, 3) RGB uint8。"""
    if not video_path.exists():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # BGR -> RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError(f"视频中没有帧: {video_path}")

    frames_np = np.stack(frames, axis=0)
    if expected_len is not None and frames_np.shape[0] != expected_len:
        print(
            f"⚠️ 视频帧数 {frames_np.shape[0]} 与 parquet 行数 {expected_len} 不一致，"
            "将按较小值截断对齐。"
        )
    return frames_np


def load_info_json(root: Path) -> dict:
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"找不到 info.json: {info_path}")
    with info_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def iter_episode_parquets(root: Path, info: dict):
    """根据 info.json 中的 data_path 模板，遍历所有 episode parquet 文件。"""
    data_path_tmpl = info["data_path"]  # e.g. "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    total_episodes = info["total_episodes"]
    chunks_size = info.get("chunks_size", 1000)

    for episode_idx in range(total_episodes):
        episode_chunk = episode_idx // chunks_size
        rel_path = data_path_tmpl.format(
            episode_chunk=episode_chunk,
            episode_index=episode_idx,
        )
        pq_path = root / rel_path
        if not pq_path.exists():
            print(f"⚠️ 跳过缺失的 episode parquet: {pq_path}")
            continue
        yield episode_idx, episode_chunk, pq_path


def process_episode(
    root: Path,
    info: dict,
    episode_index: int,
    episode_chunk: int,
    parquet_path: Path,
    downsample_factor: int,
) -> list[dict]:
    """
    从 v2.1 episode parquet + right_eye/right_wrist 视频中，生成下采样且重新计算 action 的步骤列表。
    """
    print(f"\n📄 处理 episode {episode_index:06d} ({parquet_path})")
    table = pq.read_table(parquet_path)
    df = table.to_pandas()

    if "observation.state" not in df.columns:
        raise KeyError("parquet 中没有 'observation.state' 列，无法解析状态")

    states_raw = np.stack(df["observation.state"].to_numpy())  # (T, 26)
    T = states_raw.shape[0]
    print(f"  原始帧数: {T}")

    # 假设前 6 维是 [EEF 位置(3), EEF 轴角(3)]，第 7 维是夹爪值
    eef_positions = states_raw[:, 0:3]
    eef_axis_angles = states_raw[:, 3:6]
    gripper_raw = states_raw[:, 6]

    # NaN 处理
    eef_positions = handle_nan_values(eef_positions)
    eef_axis_angles = handle_nan_values(eef_axis_angles)
    gripper_states_for_state = handle_nan_values(gripper_raw)

    # 计算 6D EEF 几何 action
    eef_actions = np.zeros((T, 6), dtype=np.float32)
    for i in range(T - 1):
        eef_actions[i] = compute_geom_action(
            eef_positions[i],
            eef_axis_angles[i],
            eef_positions[i + 1],
            eef_axis_angles[i + 1],
        )
    # 最后一帧 action 设为 0
    eef_actions[-1] = 0.0

    # 夹爪动作：读取下一时刻的夹爪值并阈值化（与 hdf5 脚本保持一致逻辑）
    gripper_actions = np.zeros(T, dtype=np.float32)
    for i in range(T - 1):
        nxt = gripper_states_for_state[i + 1]
        gripper_actions[i] = 0.0 if nxt <= 0.4 else 1.0
    gripper_actions[-1] = 0.0

    actions = np.concatenate([eef_actions, gripper_actions[:, None]], axis=1)  # (T, 7)

    # 生成 8 维 state (与 hdf5 版本保持一致的前 8 维定义)
    states_8d = np.concatenate(
        [
            eef_positions,
            eef_axis_angles,
            gripper_states_for_state[:, None],
            -gripper_states_for_state[:, None],
        ],
        axis=1,
    ).astype(np.float32)

    # 读取 right_eye & right_wrist 视频
    video_path_tmpl = info["video_path"]
    # info["features"] 的 key 就是 video_key
    right_eye_key = "observation.images.right_eye"
    right_wrist_key = "observation.images.right_wrist"

    def _video_path(video_key: str) -> Path:
        rel = video_path_tmpl.format(
            episode_chunk=episode_chunk,
            video_key=video_key,
            episode_index=episode_index,
        )
        return root / rel

    right_eye_path = _video_path(right_eye_key)
    right_wrist_path = _video_path(right_wrist_key)

    eye_frames = read_video_frames(right_eye_path, expected_len=T)
    wrist_frames = read_video_frames(right_wrist_path, expected_len=T)

    # 对齐长度（取三者最小）
    min_T = min(T, eye_frames.shape[0], wrist_frames.shape[0])
    if min_T != T:
        print(f"  ⚠️ 对齐长度: 从 {T} 截断到 {min_T}")
    T = min_T
    states_8d = states_8d[:T]
    actions = actions[:T]
    eye_frames = eye_frames[:T]
    wrist_frames = wrist_frames[:T]

    # 下采样
    ds_idx = np.arange(0, T, downsample_factor)
    states_8d = states_8d[ds_idx]
    actions = actions[ds_idx]
    eye_frames = eye_frames[ds_idx]
    wrist_frames = wrist_frames[ds_idx]

    print(f"  下采样后帧数: {len(states_8d)} (factor={downsample_factor})")

    # 去掉两头各 2 帧（如果长度足够）
    trim_frames = 2
    if len(states_8d) > trim_frames * 2:
        states_8d = states_8d[trim_frames:-trim_frames]
        actions = actions[trim_frames:-trim_frames]
        eye_frames = eye_frames[trim_frames:-trim_frames]
        wrist_frames = wrist_frames[trim_frames:-trim_frames]
        print(f"  ✂️ 去掉前后各 {trim_frames} 帧，最终帧数: {len(states_8d)}")
    else:
        print("  ⚠️ 帧数过少，跳过裁剪两端")

    # 读取任务描述（如果 tasks.parquet 中有，也可以后续加；这里简单设为固定文案）
    task_desc = "Pick blue bottle and place it in blue plate"

    steps: list[dict] = []
    for i in range(len(states_8d)):
        img = resize_image(eye_frames[i], (224, 224))
        wrist_img = resize_image(wrist_frames[i], (224, 224))
        steps.append(
            {
                "image": img,
                "wrist_image": wrist_img,
                "state": states_8d[i],
                "action": actions[i].astype(np.float32),
                "task": task_desc,
            }
        )

    return steps


def main(
    src_root: str,
    *,
    repo_name: str = "your_hf_username/libero_from_parquet_downsample4x",
    push_to_hub: bool = False,
    downsample_factor: int = 4,
    fps: float | None = None,
):
    """
    从 v2.1 parquet+video 数据集重新生成一个几何 action + 下采样 4x 的 LeRobot 数据集。

    Args:
        src_root: 源数据集根目录，例如 `/home/wyz/openpi/lerobot_datasets0313`
        repo_name: 新数据集在 HF 上的 repo_id
        push_to_hub: 是否推送到 HF Hub
        downsample_factor: 下采样因子（每 N 帧取 1 帧）
        fps: 输出数据集的 fps；如果为 None，则用 info.json 中 fps / downsample_factor
    """
    src_root = Path(src_root)
    info = load_info_json(src_root)

    src_fps = info.get("fps", 30)
    if fps is None:
        fps = src_fps / downsample_factor

    print(f"源数据集: {src_root}")
    print(f"源 fps: {src_fps}, 下采样因子: {downsample_factor}, 输出 fps: {fps}")

    # 输出目录位于 HF_LEROBOT_HOME 下
    output_path = HF_LEROBOT_HOME / repo_name
    if output_path.exists():
        import shutil

        print(f"🧹 清理已有输出目录: {output_path}")
        shutil.rmtree(output_path)

    dataset = LeRobotDataset.create(
        repo_id=repo_name,
        robot_type="panda",
        fps=fps,
        features={
            "image": {
                "dtype": "image",
                "shape": (224, 224, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (224, 224, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (7,),
                "names": ["actions"],
            },
        },
        image_writer_threads=8,
        image_writer_processes=4,
    )

    total_steps = 0
    for episode_index, episode_chunk, pq_path in iter_episode_parquets(src_root, info):
        try:
            steps = process_episode(
                src_root,
                info,
                episode_index,
                episode_chunk,
                pq_path,
                downsample_factor=downsample_factor,
            )
        except Exception as e:
            import traceback

            print(f"❌ 处理 episode {episode_index:06d} 失败: {e}")
            traceback.print_exc()
            continue

        for step in steps:
            dataset.add_frame(
                {
                    "image": step["image"],
                    "wrist_image": step["wrist_image"],
                    "state": step["state"].astype(np.float32),
                    "actions": step["action"].astype(np.float32),
                    "task": step["task"],
                }
            )
        dataset.save_episode()
        total_steps += len(steps)
        print(f"✅ 完成 episode {episode_index:06d}，共 {len(steps)} 步")

    print(f"\n✅ 全部完成，总步数: {total_steps}")
    print(f"新数据集保存在: {output_path}")

    if push_to_hub:
        print("\n推送到 Hugging Face Hub...")
        dataset.push_to_hub(
            tags=["libero", "panda", "downsampled", "from_parquet"],
            private=False,
            push_videos=True,
            license="apache-2.0",
        )
        print(f"✅ 已推送到 Hub: {repo_name}")


if __name__ == "__main__":
    tyro.cli(main)


