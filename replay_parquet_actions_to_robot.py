#!/usr/bin/env python3
"""
从 parquet 文件读取 action 并回放到真实机器人上。

Parquet 文件中的 action 格式：
- 7维: [EEF xyz差值(3), 欧拉角差值(3), 后一帧夹爪状态(1)]

WebSocket 需要的格式：
- 6维增量: [dx, dy, dz, drotvec_x, drotvec_y, drotvec_z]
- 单独的夹爪值

直接运行即可，会自动读取指定的 parquet 文件并执行 actions:
    python replay_parquet_actions_to_robot.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as R

try:
    import rerun as rr
    RERUN_AVAILABLE = True
except Exception:
    RERUN_AVAILABLE = False

# 导入 WebSocket 客户端
try:
    from vla_helpers.Openpi_client import WSJointStateClient
except ImportError:
    # 如果导入失败，尝试从当前目录导入
    import pathlib as _pathlib
    project_root = _pathlib.Path(__file__).parent.absolute()
    sys.path.insert(0, str(project_root))
    from vla_helpers.Openpi_client import WSJointStateClient


def euler_delta_to_rotvec_delta(euler_delta: np.ndarray) -> np.ndarray:
    """
    将欧拉角差值转换为轴角（rotvec）差值。
    
    Args:
        euler_delta: 欧拉角差值，形状为 (3,)，xyz顺序，单位为弧度
    
    Returns:
        轴角差值，形状为 (3,)，单位为弧度
    """
    # 将欧拉角差值转换为旋转矩阵
    # 欧拉角差值表示一个相对旋转
    rot = R.from_euler('xyz', euler_delta, degrees=False)
    
    # 转换为轴角表示
    rotvec = rot.as_rotvec()
    return rotvec


def convert_action_to_websocket_format(action: np.ndarray) -> tuple[list, float]:
    """
    将 parquet 中的 7维 action 转换为 WebSocket 需要的格式。
    
    Args:
        action: 7维数组 [EEF xyz差值(3), 欧拉角差值(3), 后一帧夹爪状态(1)]
    
    Returns:
        (eef_action_6d, gripper_value)
        - eef_action_6d: 6维列表 [dx, dy, dz, drotvec_x, drotvec_y, drotvec_z]
        - gripper_value: 浮点数，夹爪状态 (0.0 或 1.0)
    """
    if len(action) != 7:
        raise ValueError(f"Action 必须是 7 维，但得到 {len(action)} 维")
    
    # 提取 EEF xyz 差值（前3维）
    delta_xyz = action[:3]  # (3,)
    
    # 提取欧拉角差值（第3-6维）
    delta_euler = action[3:6]  # (3,)
    
    # 转换为轴角差值
    delta_rotvec = euler_delta_to_rotvec_delta(delta_euler)  # (3,)
    
    # 组合成 6维增量 action
    eef_action_6d = np.concatenate([delta_xyz, delta_rotvec]).tolist()
    
    # 提取夹爪值（第7维）
    gripper_raw = float(action[6])
    
    # 将夹爪值转换为 0.0 或 1.0
    if gripper_raw > 0.5:
        gripper_value = 1.0
    else:
        gripper_value = 0.0
    
    return eef_action_6d, gripper_value


def load_actions_from_parquet(parquet_path: Path) -> np.ndarray:
    """
    从 parquet 文件加载 actions。
    
    Args:
        parquet_path: parquet 文件路径
    
    Returns:
        actions 数组，形状为 (T, 7)
    """
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet 文件不存在: {parquet_path}")
    
    print(f"📖 读取 parquet 文件: {parquet_path}")
    
    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    
    print(f"   数据行数: {len(df)}")
    print(f"   列名: {list(df.columns)}")
    
    if "actions" not in df.columns:
        raise ValueError("Parquet 文件中没有 'actions' 列")
    
    # 提取 actions
    actions = np.stack(df["actions"].to_numpy())  # (T, 7)
    
    print(f"   Actions 形状: {actions.shape}")
    print(f"   Actions 范围:")
    print(f"     EEF xyz差值: [{actions[:, :3].min():.4f}, {actions[:, :3].max():.4f}]")
    print(f"     欧拉角差值: [{actions[:, 3:6].min():.4f}, {actions[:, 3:6].max():.4f}]")
    print(f"     夹爪值: [{actions[:, 6].min():.4f}, {actions[:, 6].max():.4f}]")
    
    # 如果有 state 列，也打印一些信息
    if "state" in df.columns:
        states = np.stack(df["state"].to_numpy())
        print(f"   States 形状: {states.shape}")
    
    return actions


def main():
    # 直接使用指定的 parquet 文件路径
    parquet_path = Path("/home/wyz/.cache/huggingface/lerobot/lerobot_datasets_new_down/data/chunk-000/episode_000000.parquet")
    
    # WebSocket 配置
    ws_host = "192.168.10.123"
    ws_port = 8765
    action_rate = 7.5  # Hz，对应下采样4倍后的帧率
    ws_send_rate = 10.0  # Hz
    
    # 加载 actions
    actions = load_actions_from_parquet(parquet_path)
    
    # 回放所有 actions
    actions_to_replay = actions
    print(f"\n🎬 准备回放 {len(actions_to_replay)} 个 actions")
    
    # 初始化 WebSocket 客户端
    ws_uri = f"ws://{ws_host}:{ws_port}"
    ws_client = WSJointStateClient(ws_uri, send_rate_hz=ws_send_rate)
    ws_client.start()
    print(f"✅ WebSocket 客户端已连接: {ws_uri}")
    print(f"   等待 2 秒以确保连接稳定...")
    time.sleep(2.0)
    
    # 初始化 Rerun（如果可用）
    if RERUN_AVAILABLE:
        rr.init("replay_parquet_actions", spawn=True)
        print("✅ Rerun 可视化已启用")
    
    # 回放 actions
    print(f"\n🚀 开始回放 actions (频率: {action_rate} Hz)...")
    print("   按 Ctrl+C 停止回放\n")
    
    current_gripper_state = 0.0
    action_interval = 1.0 / action_rate
    total_actions = len(actions_to_replay)
    
    try:
        for i, action in enumerate(actions_to_replay):
            # 转换为 WebSocket 格式
            eef_action_6d, gripper_value = convert_action_to_websocket_format(action)
            
            # 更新夹爪状态
            if gripper_value != current_gripper_state:
                current_gripper_state = gripper_value
                gripper_status = "🟢 关闭" if gripper_value > 0.5 else "🔴 打开"
            else:
                gripper_status = "保持"
            
            # 打印 action 信息（带进度）
            action_idx = i
            progress = (i + 1) / total_actions * 100
            print(f"[{action_idx:4d}/{total_actions-1}] ({progress:5.1f}%) "
                  f"Delta XYZ: [{eef_action_6d[0]:7.4f}, {eef_action_6d[1]:7.4f}, {eef_action_6d[2]:7.4f}] | "
                  f"Delta RotVec: [{eef_action_6d[3]:7.4f}, {eef_action_6d[4]:7.4f}, {eef_action_6d[5]:7.4f}] | "
                  f"Gripper: {gripper_value:.1f} ({gripper_status})")
            
            # 发送到 WebSocket
            # 左手保持不动（发送全0增量，6维）
            eef_left_action = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            
            ws_client.update_action(
                eef_left_action,
                eef_action_6d,
                gripper_left=None,
                gripper_right=current_gripper_state
            )
            
            # 记录到 Rerun（如果可用）
            if RERUN_AVAILABLE:
                rr.set_time_sequence("action", action_idx)
                
                # 记录 action 的各个维度
                rr.log("action/delta_xyz", rr.Scalars(eef_action_6d[:3]))
                rr.log("action/delta_rotvec", rr.Scalars(eef_action_6d[3:6]))
                rr.log("action/gripper", rr.Scalars(gripper_value))
                rr.log("action/norm", rr.Scalars(float(np.linalg.norm(eef_action_6d))))
                
                # 记录当前机器人状态
                eef_left, eef_right = ws_client.get_latest_eef_poses()
                if eef_right is not None:
                    rr.log(
                        "robot/eef_right",
                        rr.Transform3D(
                            translation=[eef_right["x"], eef_right["y"], eef_right["z"]],
                            quaternion=rr.Quaternion(xyzw=eef_right["quat_xyzw"]),
                        ),
                    )
            
            # 等待下一个 action
            time.sleep(action_interval)
        
        print(f"\n✅ 回放完成！共回放了 {len(actions_to_replay)} 个 actions")
        
    except KeyboardInterrupt:
        print("\n\n🛑 用户中断回放")
    finally:
        if ws_client is not None:
            ws_client.stop()
            print("✅ WebSocket 客户端已关闭")


if __name__ == "__main__":
    main()

