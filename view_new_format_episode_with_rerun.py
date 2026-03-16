"""
使用 rerun 打开并可视化新格式的 LeRobot episode parquet 文件。

新格式数据：
- State: 8维 [EEF xyz(3), 欧拉角(3), 夹爪值(1), 夹爪相反数(1)]
- Action: 7维 [EEF xyz差值(3), 欧拉角差值(3), 后一帧夹爪状态(1)]
- 图像: right_eye 和 right_wrist (224x224x3)

示例用法：
    python view_new_format_episode_with_rerun.py \
        /home/wyz/.cache/huggingface/lerobot/lerobot_datasets_new_down/data/chunk-000/episode_000000.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rerun as rr
from PIL import Image
from io import BytesIO


def _decode_single_image(img_data) -> np.ndarray | None:
    """解码单个图像元素，支持 LeRobot 常见的 dict/bytes/ndarray/list 形式。"""
    # 已经是 ndarray
    if isinstance(img_data, np.ndarray):
        return img_data

    # list -> ndarray
    if isinstance(img_data, list):
        arr = np.array(img_data)
        return arr

    # LeRobot 风格 dict: {"bytes": ..., "path": ...}
    if isinstance(img_data, dict):
        # 优先 bytes
        if "bytes" in img_data and img_data["bytes"] is not None:
            b = img_data["bytes"]
            if isinstance(b, bytes):
                try:
                    img = np.array(Image.open(BytesIO(b)).convert("RGB"))
                    return img
                except Exception:
                    # 如果不是压缩格式，尝试按 uint8 原始数组
                    arr = np.frombuffer(b, dtype=np.uint8)
                    # 尝试常见尺寸；如果不匹配就返回 None
                    for h, w in [(224, 224), (256, 256), (480, 640), (640, 480)]:
                        if arr.size == h * w * 3:
                            return arr.reshape(h, w, 3)
        # 其次 path（通常是相对路径）
        if "path" in img_data and img_data["path"]:
            p = Path(img_data["path"])
            if p.exists():
                return np.array(Image.open(p).convert("RGB"))

    # bytes 直接解码
    if isinstance(img_data, bytes):
        try:
            return np.array(Image.open(BytesIO(img_data)).convert("RGB"))
        except Exception:
            arr = np.frombuffer(img_data, dtype=np.uint8)
            for h, w in [(224, 224), (256, 256), (480, 640), (640, 480)]:
                if arr.size == h * w * 3:
                    return arr.reshape(h, w, 3)

    return None


def decode_image_column(series: pd.Series) -> np.ndarray:
    """
    解码 LeRobot parquet 中的 image / wrist_image 列。
    统一返回形状为 (T, H, W, 3) 的 uint8 数组。
    """
    images: list[np.ndarray] = []
    for idx, v in enumerate(series.to_list()):
        img = _decode_single_image(v)
        if img is None:
            raise TypeError(f"无法解码第 {idx} 个图像，类型: {type(v)}")
        # 确保是 HWC, uint8
        if img.dtype != np.uint8:
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            else:
                img = img.astype(np.uint8)
        if img.ndim == 2:  # 灰度 -> RGB
            img = np.repeat(img[..., None], 3, axis=-1)
        images.append(img)

    # 对齐到统一形状（取第一张的形状，多余部分裁剪）
    h0, w0, c0 = images[0].shape
    for i in range(len(images)):
        h, w, c = images[i].shape
        if (h, w, c) != (h0, w0, c0):
            h_min, w_min = min(h, h0), min(w, w0)
            images[i] = images[i][:h_min, :w_min, :c0]

    return np.stack(images)


def visualize_episode_with_rerun(parquet_path: Path) -> None:
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet 文件不存在: {parquet_path}")
    
    print(f"读取 parquet: {parquet_path}")
    
    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    
    print(f"数据行数: {len(df)}")
    print(f"列名: {list(df.columns)}")
    
    # 提取数据
    actions = np.stack(df["actions"].to_numpy())  # (T, 7)
    states = np.stack(df["state"].to_numpy())  # (T, 8)
    timestamps = df["timestamp"].to_numpy() if "timestamp" in df.columns else np.arange(len(df))
    frame_indices = df["frame_index"].to_numpy() if "frame_index" in df.columns else np.arange(len(df))
    episode_index = int(df["episode_index"].iloc[0]) if "episode_index" in df.columns else 0
    
    print(f"Actions shape: {actions.shape}")
    print(f"States shape: {states.shape}")
    print(f"时间戳范围: [{timestamps[0]:.3f}, {timestamps[-1]:.3f}]")
    
    # 解析state: [EEF xyz(3), 欧拉角(3), 夹爪值(1), 夹爪相反数(1)]
    eef_positions = states[:, :3]  # (T, 3) - EEF位置
    euler_angles = states[:, 3:6]  # (T, 3) - 欧拉角
    gripper_values = states[:, 6]  # (T,) - 夹爪值
    
    # 解析action: [EEF xyz差值(3), 欧拉角差值(3), 后一帧夹爪状态(1)]
    eef_action_deltas = actions[:, :3]  # (T, 3) - EEF位置差值
    euler_action_deltas = actions[:, 3:6]  # (T, 3) - 欧拉角差值
    gripper_actions = actions[:, 6]  # (T,) - 后一帧夹爪状态
    
    print(f"\nState解析:")
    print(f"  EEF位置范围: x=[{eef_positions[:, 0].min():.3f}, {eef_positions[:, 0].max():.3f}], "
          f"y=[{eef_positions[:, 1].min():.3f}, {eef_positions[:, 1].max():.3f}], "
          f"z=[{eef_positions[:, 2].min():.3f}, {eef_positions[:, 2].max():.3f}]")
    print(f"  欧拉角范围: roll=[{euler_angles[:, 0].min():.3f}, {euler_angles[:, 0].max():.3f}], "
          f"pitch=[{euler_angles[:, 1].min():.3f}, {euler_angles[:, 1].max():.3f}], "
          f"yaw=[{euler_angles[:, 2].min():.3f}, {euler_angles[:, 2].max():.3f}]")
    print(f"  夹爪值范围: [{gripper_values.min():.3f}, {gripper_values.max():.3f}]")
    
    # 解码图像（直接从 parquet 的 image / wrist_image 列）
    print("\n解码图像列...")
    if "image" in df.columns:
        eye_images = decode_image_column(df["image"])
        print(f"image 图像形状: {eye_images.shape}")
    else:
        eye_images = None
        print("⚠️  parquet 中没有 'image' 列")

    if "wrist_image" in df.columns:
        wrist_images = decode_image_column(df["wrist_image"])
        print(f"wrist_image 图像形状: {wrist_images.shape}")
    else:
        wrist_images = None
        print("⚠️  parquet 中没有 'wrist_image' 列")

    # 初始化 rerun
    rr.init(f"LeRobot Episode {episode_index:06d} (新格式)", spawn=True)
    
    num_frames = len(df)
    print(f"\n开始可视化 {num_frames} 帧数据...")
    
    for i in range(num_frames):
        # 使用时间序列轴（只用一个 frame 轴，避免不兼容的 set_time 调用）
        rr.set_time_sequence("frame", int(frame_indices[i]))

        # 记录图像（来自 parquet）
        if eye_images is not None and i < len(eye_images):
            rr.log("cameras/right_eye", rr.Image(eye_images[i]))
        if wrist_images is not None and i < len(wrist_images):
            rr.log("cameras/right_wrist", rr.Image(wrist_images[i]))
        
        # 记录EEF位置（3D点）
        eef_pos = eef_positions[i]
        if np.all(np.isfinite(eef_pos)) and np.all(np.abs(eef_pos) < 1000):
            rr.log("robot/eef_position", rr.Points3D([eef_pos], colors=[[255, 0, 0]]))
        
        # 记录欧拉角（转换为方向向量显示）
        euler = euler_angles[i]
        if np.all(np.isfinite(euler)):
            # 将欧拉角转换为旋转矩阵，然后显示方向
            from scipy.spatial.transform import Rotation as R
            rot = R.from_euler('xyz', euler, degrees=False)
            direction = rot.apply([0, 0, 0.1])  # z方向，长度0.1
            eef_pos_for_arrow = eef_pos if np.all(np.isfinite(eef_pos)) else np.zeros(3)
            rr.log(
                "robot/eef_orientation",
                rr.Arrows3D(
                    origins=[eef_pos_for_arrow],
                    vectors=[direction],
                    colors=[[0, 255, 0]],
                ),
            )
        
        # 记录夹爪状态
        gripper_val = gripper_values[i]
        if np.isfinite(gripper_val):
            rr.log("robot/gripper_value", rr.Scalars(gripper_val))
        
        # 记录所有state维度
        state = states[i]
        for j in range(len(state)):
            if np.isfinite(state[j]):
                if j < 3:
                    # EEF位置
                    rr.log(f"timeseries/state/eef_{['x', 'y', 'z'][j]}", rr.Scalars(state[j]))
                elif j < 6:
                    # 欧拉角
                    rr.log(f"timeseries/state/euler_{['roll', 'pitch', 'yaw'][j-3]}", rr.Scalars(state[j]))
                elif j == 6:
                    # 夹爪值
                    rr.log("timeseries/state/gripper", rr.Scalars(state[j]))
                else:
                    # 其他维度
                    rr.log(f"timeseries/state/dim_{j}", rr.Scalars(state[j]))
        
        # 记录所有action维度
        action = actions[i]
        for j in range(len(action)):
            if np.isfinite(action[j]):
                if j < 3:
                    # EEF位置差值
                    rr.log(f"timeseries/action/eef_delta_{['x', 'y', 'z'][j]}", rr.Scalars(action[j]))
                elif j < 6:
                    # 欧拉角差值
                    rr.log(f"timeseries/action/euler_delta_{['roll', 'pitch', 'yaw'][j-3]}", rr.Scalars(action[j]))
                elif j == 6:
                    # 后一帧夹爪状态
                    rr.log("timeseries/action/gripper_next", rr.Scalars(action[j]))
        
        # 记录action的范数
        if np.all(np.isfinite(action)):
            rr.log("timeseries/action/norm", rr.Scalars(float(np.linalg.norm(action))))
    
    # 记录完整轨迹
    if states.shape[1] >= 3:
        pos_all = states[:, :3]
        mask = np.all(np.isfinite(pos_all), axis=1) & np.all(np.abs(pos_all) < 1000, axis=1)
        if mask.any():
            rr.log("trajectory/eef_path", rr.LineStrips3D([pos_all[mask]], colors=[[0, 0, 255]]))
    
    print(f"\n✅ 可视化完成！已发送所有 {num_frames} 帧数据到 rerun viewer。")
    print("\n在 rerun viewer 中可以查看:")
    print("  📷 cameras/: 相机图像（right_eye, right_wrist）")
    print("  🤖 robot/: EEF位置和方向")
    print("  📈 timeseries/: 状态和动作的时间序列数据")
    print("  🛤️  trajectory/: EEF完整轨迹")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 rerun 可视化新格式的 LeRobot episode parquet。")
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

