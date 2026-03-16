#!/usr/bin/env python3
"""
对比测试：RealSense vs WebRTC 图像格式
验证 WebRTC 输出的图像格式是否与 RealSense 兼容
"""

import numpy as np
import cv2
from typing import Optional, Tuple


def test_image_compatibility(img: np.ndarray, source_name: str = "图像") -> Tuple[bool, dict]:
    """
    测试图像格式兼容性
    
    Returns:
        (is_compatible, info_dict)
    """
    info = {
        "shape": img.shape if img is not None else None,
        "dtype": str(img.dtype) if img is not None else None,
        "ndim": img.ndim if img is not None else None,
        "min": float(img.min()) if img is not None else None,
        "max": float(img.max()) if img is not None else None,
        "mean": float(img.mean()) if img is not None else None,
    }
    
    if img is None:
        print(f"❌ {source_name}: None")
        return False, info
    
    # RealSense 格式要求：
    # - RGB 格式 (H, W, 3)
    # - uint8 类型
    # - 3 维数组
    
    is_compatible = (
        img.ndim == 3 and
        img.shape[2] == 3 and
        img.dtype == np.uint8
    )
    
    status = "✅" if is_compatible else "❌"
    print(f"{status} {source_name}:")
    print(f"   形状: {img.shape}")
    print(f"   类型: {img.dtype}")
    print(f"   维度: {img.ndim}D")
    print(f"   值范围: [{img.min()}, {img.max()}]")
    print(f"   平均值: {img.mean():.2f}")
    
    return is_compatible, info


def ensure_hwc_uint8(img: np.ndarray, target_size: int = 224) -> np.ndarray:
    """
    确保图像是 (H, W, 3) uint8 格式
    与 pose_subscriber_pick.py 中的函数完全一致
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
    
    # 调整大小到目标尺寸
    if img.shape[:2] != (target_size, target_size):
        from PIL import Image
        img_pil = Image.fromarray(img)
        img_pil = img_pil.resize((target_size, target_size), Image.BILINEAR)
        img = np.array(img_pil)
    
    assert img.shape == (target_size, target_size, 3), \
        f"图像形状错误: {img.shape}, 期望 ({target_size}, {target_size}, 3)"
    
    return img.astype(np.uint8)


def simulate_realsense_image() -> np.ndarray:
    """模拟 RealSense 图像输出（RGB, uint8, HWC）"""
    # 创建一个模拟的 RGB 图像
    h, w = 480, 640
    img = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    return img


def simulate_webrtc_image() -> np.ndarray:
    """模拟 WebRTC 图像输出（从 BGR 转换为 RGB）"""
    # WebRTC 输出 BGR 格式，需要转换为 RGB
    h, w = 480, 640
    img_bgr = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def main():
    print("=" * 60)
    print("🔬 图像格式兼容性测试")
    print("=" * 60)
    print()
    
    # 测试 1: RealSense 格式
    print("📷 测试 1: RealSense 格式")
    print("-" * 60)
    realsense_img = simulate_realsense_image()
    is_rs_ok, rs_info = test_image_compatibility(realsense_img, "RealSense 模拟图像")
    print()
    
    # 测试 2: WebRTC 格式
    print("📡 测试 2: WebRTC 格式")
    print("-" * 60)
    webrtc_img = simulate_webrtc_image()
    is_webrtc_ok, webrtc_info = test_image_compatibility(webrtc_img, "WebRTC 模拟图像")
    print()
    
    # 测试 3: 格式转换测试
    print("🔄 测试 3: 格式转换（ensure_hwc_uint8）")
    print("-" * 60)
    
    # 测试 RealSense 图像转换
    rs_processed = ensure_hwc_uint8(realsense_img, target_size=224)
    is_rs_proc_ok, rs_proc_info = test_image_compatibility(rs_processed, "RealSense 处理后 (224x224)")
    print()
    
    # 测试 WebRTC 图像转换
    webrtc_processed = ensure_hwc_uint8(webrtc_img, target_size=224)
    is_webrtc_proc_ok, webrtc_proc_info = test_image_compatibility(webrtc_processed, "WebRTC 处理后 (224x224)")
    print()
    
    # 测试 4: 格式对比
    print("📊 测试 4: 格式对比")
    print("-" * 60)
    
    print("原始图像格式对比:")
    print(f"  RealSense: {rs_info['shape']}, {rs_info['dtype']}")
    print(f"  WebRTC:    {webrtc_info['shape']}, {webrtc_info['dtype']}")
    print(f"  格式一致: {'✅' if rs_info['shape'] == webrtc_info['shape'] and rs_info['dtype'] == webrtc_info['dtype'] else '❌'}")
    print()
    
    print("处理后图像格式对比:")
    print(f"  RealSense: {rs_proc_info['shape']}, {rs_proc_info['dtype']}")
    print(f"  WebRTC:    {webrtc_proc_info['shape']}, {webrtc_proc_info['dtype']}")
    print(f"  格式一致: {'✅' if rs_proc_info['shape'] == webrtc_proc_info['shape'] and rs_proc_info['dtype'] == webrtc_proc_info['dtype'] else '❌'}")
    print()
    
    # 总结
    print("=" * 60)
    print("📋 测试总结")
    print("=" * 60)
    
    all_passed = (
        is_rs_ok and
        is_webrtc_ok and
        is_rs_proc_ok and
        is_webrtc_proc_ok and
        rs_proc_info['shape'] == webrtc_proc_info['shape'] and
        rs_proc_info['dtype'] == webrtc_proc_info['dtype']
    )
    
    if all_passed:
        print("✅ 所有测试通过！")
        print("✅ WebRTC 图像格式与 RealSense 兼容")
        print("✅ 可以作为 pose_subscriber_pick.py 的输入源")
    else:
        print("❌ 部分测试失败")
        if not is_rs_ok:
            print("   - RealSense 格式不符合要求")
        if not is_webrtc_ok:
            print("   - WebRTC 格式不符合要求")
        if not is_rs_proc_ok:
            print("   - RealSense 处理后格式不符合要求")
        if not is_webrtc_proc_ok:
            print("   - WebRTC 处理后格式不符合要求")
        if rs_proc_info['shape'] != webrtc_proc_info['shape']:
            print("   - 处理后图像形状不一致")
        if rs_proc_info['dtype'] != webrtc_proc_info['dtype']:
            print("   - 处理后图像类型不一致")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())

