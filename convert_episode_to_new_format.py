"""
将现有的 episode parquet 文件转换为新格式。

新格式要求：
- State: [EEF xyz(3维), 欧拉角(3维), 夹爪值(1维), 夹爪相反数(1维)] = 8维
  - 从原state的第7-9维提取EEF xyz
  - 从原state的第10-13维提取四元数，转换为欧拉角
  - 从原state的第20维提取夹爪值
- Action: [EEF xyz差值(3维), 欧拉角差值(3维), 后一帧夹爪状态(1维)] = 7维
- 图像: 只保留right_eye和right_wrist，resize到256x256x3，dtype为image

Usage:
    # 单个文件转换
    python convert_episode_to_new_format.py \
        --input_parquet /path/to/episode_000000.parquet \
        --output_dir /path/to/output
    
    # 批量转换目录下所有episode文件
    python convert_episode_to_new_format.py \
        --input_dir /path/to/chunk-000 \
        --output_dir /path/to/output
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

# 添加项目路径以导入lerobot
if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parents[0]
    sys.path.insert(0, str(project_root))

try:
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
except ImportError as e:
    print("❌ 错误: 无法导入 lerobot 模块")
    print(f"   错误信息: {e}")
    print("\n请确保已安装 lerobot 包:")
    print("   pip install lerobot")
    print("   或者")
    print("   pip install -e .")
    print("\n如果 lerobot 在项目目录中，请确保在项目根目录运行脚本。")
    sys.exit(1)


def quat_to_euler(quat: np.ndarray) -> np.ndarray:
    """
    将四元数转换为欧拉角 (xyz顺序，即roll, pitch, yaw)。
    
    Args:
        quat: 四元数数组，形状为 (4,) 或 (T, 4)，格式为 [x, y, z, w]
    
    Returns:
        欧拉角数组，形状为 (3,) 或 (T, 3)，单位为弧度
    """
    if quat.ndim == 1:
        # 单个四元数
        # 检查四元数是否有效（范数不为0）
        quat_norm = np.linalg.norm(quat)
        if quat_norm < 1e-6:
            # 无效四元数，返回零欧拉角
            return np.zeros(3)
        # 归一化四元数
        quat_normalized = quat / quat_norm
        rot = R.from_quat(quat_normalized,scalar_first=False)
        euler = rot.as_euler('xyz', degrees=False)
        return euler
    else:
        # 多个四元数
        euler = np.zeros((len(quat), 3))
        for i in range(len(quat)):
            quat_norm = np.linalg.norm(quat[i])
            if quat_norm < 1e-6:
                # 无效四元数，使用零欧拉角
                euler[i] = np.zeros(3)
            else:
                # 归一化四元数
                quat_normalized = quat[i] / quat_norm
                rot = R.from_quat(quat_normalized)
                euler[i] = rot.as_euler('xyz', degrees=False)
        return euler


def compute_relative_euler(euler_prev: np.ndarray, euler_next: np.ndarray) -> np.ndarray:
    """
    计算两个欧拉角之间的相对旋转（从prev到next）。
    
    直接相减欧拉角会导致周期性问题（例如从-179°到179°会得到358°而不是2°）。
    正确的方法是通过旋转矩阵计算相对旋转。
    
    Args:
        euler_prev: 前一帧的欧拉角，形状为 (3,)，单位为弧度，xyz顺序
        euler_next: 后一帧的欧拉角，形状为 (3,)，单位为弧度，xyz顺序
    
    Returns:
        相对旋转的欧拉角，形状为 (3,)，单位为弧度
    """
    # 将欧拉角转换为旋转矩阵
    rot_prev = R.from_euler('xyz', euler_prev, degrees=False)
    rot_next = R.from_euler('xyz', euler_next, degrees=False)
    
    # 计算相对旋转：R_rel = R_next * R_prev^(-1)
    rot_rel = rot_next * rot_prev.inv()
    
    # 将相对旋转转换回欧拉角
    euler_rel = rot_rel.as_euler('xyz', degrees=False)
    return euler_rel


def resize_image(image: np.ndarray, target_size: tuple[int, int] = (256, 256)) -> np.ndarray:
    """调整图像大小到目标尺寸"""
    if image.shape[:2] == target_size:
        return image
    pil_image = Image.fromarray(image)
    resized = pil_image.resize(target_size, Image.BICUBIC)
    return np.array(resized)


def extract_video_frames(
    video_path: Path, 
    frame_indices: np.ndarray,
    target_size: tuple[int, int] = (256, 256)
) -> np.ndarray:
    """
    从视频文件中提取指定帧并resize。
    
    Args:
        video_path: 视频文件路径
        frame_indices: 要提取的帧索引数组
        target_size: 目标图像尺寸
    
    Returns:
        图像数组，形状为 (len(frame_indices), H, W, 3)
    """
    if not video_path.exists():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")
    
    images = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError(f"无法读取视频第 {idx} 帧: {video_path}")
        
        # OpenCV读取的是BGR格式，转换为RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Resize到目标尺寸
        frame_resized = resize_image(frame_rgb, target_size)
        images.append(frame_resized)
    
    cap.release()
    return np.array(images, dtype=np.uint8)


def convert_episode_data(
    input_parquet_path: Path,
    dataset_root: Path,
) -> Dict:
    """
    转换episode parquet文件的数据到新格式，返回转换后的数据（不保存）。
    
    Args:
        input_parquet_path: 输入的parquet文件路径
        dataset_root: 数据集根目录（用于查找视频文件）
    
    Returns:
        包含转换后数据的字典，包含：
        - images: right_eye图像数组
        - wrist_images: right_wrist图像数组
        - states: state数组
        - actions: action数组
        - task: 任务描述
        - episode_index: episode索引
    """
    print(f"读取输入parquet: {input_parquet_path}")
    
    # 读取parquet文件
    table = pq.read_table(input_parquet_path)
    df = table.to_pandas()
    
    print(f"原始数据行数: {len(df)}")
    print(f"列名: {list(df.columns)}")
    
    # 提取数据
    actions_old = np.stack(df["action"].to_numpy())  # (T, 42)
    states_old = np.stack(df["observation.state"].to_numpy())  # (T, 26)
    timestamps = df["timestamp"].to_numpy()
    frame_indices = df["frame_index"].to_numpy()
    episode_index = int(df["episode_index"].iloc[0])
    
    print(f"原始state形状: {states_old.shape}")
    print(f"原始action形状: {actions_old.shape}")
    
    # 提取新的state组件
    # 第7-9维：EEF xyz位置
    eef_xyz = states_old[:, 7:10]  # (T, 3)
    print(f"EEF xyz形状: {eef_xyz.shape}, 范围: [{eef_xyz.min():.3f}, {eef_xyz.max():.3f}]")
    
    # 第10-13维：四元数 [x, y, z, w]
    quaternions = states_old[:, 10:14]  # (T, 4)
    print(f"四元数形状: {quaternions.shape}")
    
    # 转换为欧拉角
    euler_angles = quat_to_euler(quaternions)  # (T, 3)
    print(f"欧拉角形状: {euler_angles.shape}, 范围: [{euler_angles.min():.3f}, {euler_angles.max():.3f}]")
    
    # 第20维：夹爪值
    gripper_values = states_old[:, 20]  # (T,)
    print(f"夹爪值形状: {gripper_values.shape}, 范围: [{gripper_values.min():.3f}, {gripper_values.max():.3f}]")
    
    # 组成新的state: [EEF xyz(3), 欧拉角(3), 夹爪值(1), 夹爪相反数(1)] = 8维
    states_new = np.concatenate([
        eef_xyz,  # (T, 3)
        euler_angles,  # (T, 3)
        gripper_values[:, None],  # (T, 1)
        -gripper_values[:, None],  # (T, 1)
    ], axis=1)  # (T, 8)
    print(f"新state形状: {states_new.shape}")
    
    print(f"数据行数: {len(states_new)}")
    
    # 计算新的action
    # Action: [EEF xyz差值(3维), 欧拉角差值(3维), 后一帧夹爪状态(1维)] = 7维
    actions_new = np.zeros((len(states_new), 7))
    
    for i in range(len(states_new) - 1):
        # EEF xyz差值
        delta_xyz = states_new[i + 1, :3] - states_new[i, :3]
        # 欧拉角差值（使用相对旋转计算，避免周期性问题）
        euler_prev = states_new[i, 3:6]
        euler_next = states_new[i + 1, 3:6]
        delta_euler = compute_relative_euler(euler_prev, euler_next)
        # 后一帧的夹爪状态
        next_gripper = states_new[i + 1, 6]
        
        actions_new[i] = np.concatenate([delta_xyz, delta_euler, [next_gripper]])
    
    # 最后一帧的action设为0（没有下一帧）
    actions_new[-1] = np.zeros(7)
    
    print(f"新action形状: {actions_new.shape}")
    
    # 提取视频帧
    print("\n提取视频帧...")
    right_eye_path = dataset_root / "videos" / "chunk-000" / "observation.images.right_eye" / f"episode_{episode_index:06d}.mp4"
    right_wrist_path = dataset_root / "videos" / "chunk-000" / "observation.images.right_wrist" / f"episode_{episode_index:06d}.mp4"
    
    print(f"读取right_eye视频: {right_eye_path}")
    right_eye_images = extract_video_frames(right_eye_path, frame_indices, target_size=(256, 256))
    print(f"right_eye图像形状: {right_eye_images.shape}")
    
    print(f"读取right_wrist视频: {right_wrist_path}")
    right_wrist_images = extract_video_frames(right_wrist_path, frame_indices, target_size=(256, 256))
    print(f"right_wrist图像形状: {right_wrist_images.shape}")
    
    task_description = "Pick blue bottle and place it in blue plate"  # 可以根据需要修改
    
    return {
        "images": right_eye_images,
        "wrist_images": right_wrist_images,
        "states": states_new,
        "actions": actions_new,
        "task": task_description,
        "episode_index": episode_index,
    }


def convert_episode(
    input_parquet_path: Path,
    output_dir: Path,
    dataset_root: Path,
) -> None:
    """
    转换单个episode parquet文件到新格式（单文件模式）。
    
    Args:
        input_parquet_path: 输入的parquet文件路径
        output_dir: 输出目录
        dataset_root: 数据集根目录（用于查找视频文件）
    """
    # 转换数据
    data = convert_episode_data(input_parquet_path, dataset_root)
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建LeRobot数据集
    print("\n创建LeRobot数据集...")
    dataset = LeRobotDataset.create(
        repo_id=output_dir.name,
        robot_type="panda",
        fps=30,  # 原始fps，不降采样
        features={
            "image": {  # right_eye
                "dtype": "image",
                "shape": (256, 256, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {  # right_wrist
                "dtype": "image",
                "shape": (256, 256, 3),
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
        image_writer_threads=10,
        image_writer_processes=5,
    )
    
    # 添加数据帧
    print("\n添加数据帧...")
    for i in tqdm(range(len(data["states"])), desc="添加帧"):
        dataset.add_frame({
            "image": data["images"][i],
            "wrist_image": data["wrist_images"][i],
            "state": data["states"][i].astype(np.float32),
            "actions": data["actions"][i].astype(np.float32),
            "task": data["task"],
        })
    
    # 保存episode
    dataset.save_episode()
    
    # LeRobotDataset 会将数据保存到 HF_LEROBOT_HOME / repo_id
    # 需要将文件复制到用户指定的 output_dir
    actual_output_path = HF_LEROBOT_HOME / output_dir.name
    if actual_output_path.exists() and actual_output_path != output_dir:
        print(f"\n数据集已保存到: {actual_output_path}")
        print(f"正在复制到指定目录: {output_dir}...")
        
        import shutil
        # 如果输出目录已存在，先删除
        if output_dir.exists():
            shutil.rmtree(output_dir)
        
        # 复制整个目录
        shutil.copytree(actual_output_path, output_dir)
        print(f"✅ 已复制到: {output_dir}")
    else:
        print(f"\n数据集保存在: {actual_output_path}")
    
    print(f"\n✅ 转换完成！")
    print(f"输出目录: {output_dir}")
    print(f"新数据统计:")
    print(f"  - State维度: {data['states'].shape[1]} (EEF xyz + 欧拉角 + 夹爪 + 夹爪相反数)")
    print(f"  - Action维度: {data['actions'].shape[1]} (EEF xyz差值 + 欧拉角差值 + 后一帧夹爪)")
    print(f"  - 图像尺寸: 256x256x3")
    print(f"  - 图像数量: 2 (right_eye, right_wrist)")
    print(f"  - 总帧数: {len(data['states'])}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="转换episode parquet到新格式")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--input_parquet",
        type=str,
        default=None,
        help="输入的episode parquet文件路径（单个文件）",
    )
    input_group.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="输入目录（批量转换该目录下所有episode_*.parquet文件）",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出目录（单个文件时使用，批量转换时会在该目录下为每个episode创建子目录）",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=None,
        help="数据集根目录（用于查找视频文件，默认从parquet路径推断）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    # 批量转换模式
    if args.input_dir:
        input_dir = Path(args.input_dir)
        if not input_dir.exists():
            raise FileNotFoundError(f"输入目录不存在: {input_dir}")
        
        # 查找所有episode_*.parquet文件
        episode_files = sorted(input_dir.glob("episode_*.parquet"))
        if not episode_files:
            raise FileNotFoundError(f"在目录 {input_dir} 中未找到任何 episode_*.parquet 文件")
        
        print(f"找到 {len(episode_files)} 个episode文件")
        print(f"输入目录: {input_dir}")
        
        # 推断数据集根目录
        if args.dataset_root:
            dataset_root = Path(args.dataset_root)
        else:
            # 从目录路径推断: .../data/chunk-000 -> .../
            dataset_root = input_dir.parent.parent
        
        # 设置输出目录
        if args.output_dir:
            base_output_dir = Path(args.output_dir)
        else:
            # 默认输出到HF_LEROBOT_HOME下的chunk目录
            base_output_dir = HF_LEROBOT_HOME / input_dir.name
        
        print(f"数据集根目录: {dataset_root}")
        print(f"输出目录: {base_output_dir}")
        print()
        
        # 创建统一的LeRobot数据集
        print("创建LeRobot数据集...")
        base_output_dir.mkdir(parents=True, exist_ok=True)
        
        # 如果输出目录已存在，先删除（避免冲突）
        actual_output_path = HF_LEROBOT_HOME / base_output_dir.name
        if actual_output_path.exists():
            import shutil
            print(f"清理已存在的数据集: {actual_output_path}")
            shutil.rmtree(actual_output_path)
        
        dataset = LeRobotDataset.create(
            repo_id=base_output_dir.name,
            robot_type="panda",
            fps=30,  # 原始fps，不降采样
            features={
                "image": {  # right_eye
                    "dtype": "image",
                    "shape": (256, 256, 3),
                    "names": ["height", "width", "channel"],
                },
                "wrist_image": {  # right_wrist
                    "dtype": "image",
                    "shape": (256, 256, 3),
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
            image_writer_threads=10,
            image_writer_processes=5,
        )
        
        # 批量转换所有episode
        for i, episode_file in enumerate(episode_files, 1):
            print(f"\n{'='*60}")
            print(f"处理 [{i}/{len(episode_files)}]: {episode_file.name}")
            print(f"{'='*60}")
            
            try:
                # 转换数据
                data = convert_episode_data(
                    input_parquet_path=episode_file,
                    dataset_root=dataset_root,
                )
                
                # 添加到数据集
                print(f"\n添加数据帧到数据集...")
                for j in tqdm(range(len(data["states"])), desc=f"添加 {episode_file.name} 的帧"):
                    dataset.add_frame({
                        "image": data["images"][j],
                        "wrist_image": data["wrist_images"][j],
                        "state": data["states"][j].astype(np.float32),
                        "actions": data["actions"][j].astype(np.float32),
                        "task": data["task"],
                    })
                
                # 保存episode（会自动保存到 data/chunk-000/episode_XXXXXX.parquet）
                dataset.save_episode()
                print(f"✅ [{i}/{len(episode_files)}] {episode_file.name} 转换完成 ({len(data['states'])} 帧)")
                
            except Exception as e:
                print(f"❌ [{i}/{len(episode_files)}] {episode_file.name} 转换失败: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # 数据集已保存在 HF_LEROBOT_HOME / repo_id
        # 如果需要复制到指定目录
        if actual_output_path.exists() and actual_output_path != base_output_dir:
            print(f"\n数据集已保存到: {actual_output_path}")
            if base_output_dir != actual_output_path:
                print(f"正在复制到指定目录: {base_output_dir}...")
                import shutil
                # 如果输出目录已存在，先删除
                if base_output_dir.exists():
                    shutil.rmtree(base_output_dir)
                # 复制整个目录
                shutil.copytree(actual_output_path, base_output_dir)
                print(f"✅ 已复制到: {base_output_dir}")
        else:
            print(f"\n数据集保存在: {actual_output_path}")
        
        print(f"\n{'='*60}")
        print(f"批量转换完成！共处理 {len(episode_files)} 个文件")
        print(f"输出目录: {base_output_dir}")
        print(f"数据集结构: data/chunk-000/episode_XXXXXX.parquet")
        print(f"{'='*60}")
    
    # 单个文件转换模式
    else:
        input_parquet_path = Path(args.input_parquet)
        if not input_parquet_path.exists():
            raise FileNotFoundError(f"输入文件不存在: {input_parquet_path}")
        
        # 推断数据集根目录
        if args.dataset_root:
            dataset_root = Path(args.dataset_root)
        else:
            # 从parquet路径推断: .../data/chunk-000/episode_000000.parquet -> .../
            dataset_root = input_parquet_path.parent.parent.parent
        
        # 设置输出目录
        if args.output_dir:
            output_dir = Path(args.output_dir)
        else:
            # 默认输出到HF_LEROBOT_HOME
            output_dir = HF_LEROBOT_HOME / f"{input_parquet_path.stem}_converted"
        
        print(f"输入文件: {input_parquet_path}")
        print(f"数据集根目录: {dataset_root}")
        print(f"输出目录: {output_dir}")
        print()
        
        convert_episode(
            input_parquet_path=input_parquet_path,
            output_dir=output_dir,
            dataset_root=dataset_root,
        )


if __name__ == "__main__":
    main()

