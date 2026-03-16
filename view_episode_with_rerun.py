"""
使用 rerun 打开并可视化一个 LeRobot episode parquet 文件及对应的视频。

示例用法：
    python view_episode_with_rerun.py \
        /home/wyz/openpi/lerobot_datasets0313/data/chunk-000/episode_000000.parquet

依赖：
    pip install rerun-sdk pyarrow pandas numpy opencv-python
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rerun as rr


def find_dataset_root(parquet_path: Path) -> Path:
    """
    尝试根据 parquet 路径推断数据集根目录。

    典型结构：
        <root>/data/chunk-000/episode_000000.parquet
    """

    # /root/data/chunk-000/episode_000000.parquet -> /root
    return parquet_path.parent.parent.parent


def open_episode_videos(dataset_root: Path, episode_index: int) -> Dict[str, cv2.VideoCapture]:
    """
    打开该 episode 对应的所有相机视频（如果存在）。

    当前假设 v2.1 布局：
        videos/chunk-000/<camera_key>/episode_000000.mp4

    camera_key 取：
        - observation.images.left_eye
        - observation.images.right_eye
        - observation.images.left_wrist
        - observation.images.right_wrist
    """

    camera_keys = [
        "observation.images.left_eye",
        "observation.images.right_eye",
        "observation.images.left_wrist",
        "observation.images.right_wrist",
    ]

    caps: Dict[str, cv2.VideoCapture] = {}
    ep_name = f"episode_{episode_index:06d}.mp4"

    # 目前你的数据集 chunk 固定是 000，这里直接用 chunk-000
    for camera_key in camera_keys:
        v21_path = dataset_root / "videos" / "chunk-000" / camera_key / ep_name
        if not v21_path.exists():
            print(f"⚠️  未找到视频: {camera_key} -> {v21_path}")
            continue

        cap = cv2.VideoCapture(str(v21_path))
        if not cap.isOpened():
            print(f"⚠️  无法打开视频: {v21_path}")
            continue

        print(f"✓ 打开视频: {camera_key} -> {v21_path}")
        caps[camera_key] = cap

    return caps


def visualize_episode_with_rerun(parquet_path: Path) -> None:
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet 文件不存在: {parquet_path}")

    print(f"读取 parquet: {parquet_path}")

    table = pq.read_table(parquet_path)
    df = table.to_pandas()

    print(f"数据行数: {len(df)}")
    print(f"列名: {list(df.columns)}")

    # 基本字段
    actions = np.stack(df["action"].to_numpy())  # (T, 42)
    states = np.stack(df["observation.state"].to_numpy())  # (T, 26)
    timestamps = df["timestamp"].to_numpy()
    frame_indices = df["frame_index"].to_numpy()
    episode_index = int(df["episode_index"].iloc[0])

    print(f"Actions shape: {actions.shape}")
    print(f"States shape: {states.shape}")
    print(f"时间戳范围: [{timestamps[0]:.3f}, {timestamps[-1]:.3f}]")

    dataset_root = find_dataset_root(parquet_path)
    print(f"推断数据集根目录: {dataset_root}")

    video_caps = open_episode_videos(dataset_root, episode_index)

    # 初始化 rerun
    rr.init(f"LeRobot Episode {episode_index:06d}", spawn=True)

    num_frames = len(df)
    max_frames = num_frames  # 如果太慢，可以改小一点
    print(f"开始可视化 {max_frames} / {num_frames} 帧 ...")

    for i in range(max_frames):
        # 使用时间序列轴；当前版本推荐使用 rr.set_time，但 rr.set_time_sequence 依然可用
        # 为了兼容性，这里只使用 frame 这一条时间轴
        rr.set_time_sequence("frame", int(frame_indices[i]))

        # 记录所有相机图像
        for camera_key, cap in video_caps.items():
            # 确保视频帧位置与数据帧同步
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok:
                if i == 0:
                    print(f"⚠️  无法读取 {camera_key} 的第 {i} 帧")
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cam_name = camera_key.split(".")[-1]  # e.g. left_eye
            rr.log(f"cameras/{cam_name}", rr.Image(frame_rgb))

        state = states[i]
        action = actions[i]

        # 假设 state 的前 3 维是 EEF 位置（和 notebook 一致的猜测）
        if state.shape[0] >= 3:
            pos = state[:3]
            if np.all(np.isfinite(pos)) and np.all(np.abs(pos) < 1000):
                rr.log("robot/eef_position", rr.Points3D([pos], colors=[[255, 0, 0]]))
                rr.log("timeseries/state/eef_x", rr.Scalars(pos[0]))
                rr.log("timeseries/state/eef_y", rr.Scalars(pos[1]))
                rr.log("timeseries/state/eef_z", rr.Scalars(pos[2]))

        # 记录状态的所有维度（state是26维）
        for j in range(state.shape[0]):
            val = state[j]
            if np.isfinite(val):
                rr.log(f"timeseries/state/dim_{j}", rr.Scalars(val))

        # 记录动作范数和所有维度（action是42维）
        if np.all(np.isfinite(action)):
            rr.log("timeseries/action/norm", rr.Scalars(float(np.linalg.norm(action))))
            for j in range(action.shape[0]):
                val = action[j]
                if np.isfinite(val):
                    rr.log(f"timeseries/action/dim_{j}", rr.Scalars(float(val)))

    # 轨迹
    if states.shape[1] >= 3:
        pos_all = states[:, :3]
        mask = np.all(np.isfinite(pos_all), axis=1) & np.all(np.abs(pos_all) < 1000, axis=1)
        if mask.any():
            rr.log("trajectory/eef_path", rr.LineStrips3D([pos_all[mask]], colors=[[0, 0, 255]]))

    # 释放视频资源
    for cap in video_caps.values():
        cap.release()

    print("✅ 可视化结束，已发送所有数据到 rerun viewer。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 rerun 可视化 LeRobot episode parquet。")
    parser.add_argument(
        "parquet_path",
        type=str,
        help="episode parquet 文件路径，例如 /path/to/episode_000000.parquet",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    visualize_episode_with_rerun(Path(args.parquet_path))


if __name__ == "__main__":
    main()


