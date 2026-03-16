#!/usr/bin/env python3
"""
将四宫格图片分割成四个单独的图片

使用方法:
    python split_quad_images.py [输入目录] [输出目录]
    或
    python split_quad_images.py [单个图片路径] [输出目录]
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np

# 尝试导入图像库
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

if not CV2_AVAILABLE and not PIL_AVAILABLE:
    print("ERROR: 需要安装 OpenCV 或 Pillow")
    print("安装命令: pip install opencv-python 或 pip install pillow")
    sys.exit(1)


def load_image(image_path):
    """加载图片，返回 numpy 数组 (H, W, 3) RGB 格式"""
    if CV2_AVAILABLE:
        img = cv2.imread(str(image_path))
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img
    elif PIL_AVAILABLE:
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        return np.array(img)
    return None


def save_image(img, output_path):
    """保存图片"""
    if CV2_AVAILABLE:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), img_bgr)
    elif PIL_AVAILABLE:
        img_pil = Image.fromarray(img)
        img_pil.save(output_path)


def split_quad_image(image_path, output_dir, prefix=None):
    """
    将四宫格图片分割成四个单独的图片
    
    Args:
        image_path: 输入图片路径
        output_dir: 输出目录
        prefix: 输出文件名前缀（如果不提供，使用输入文件名）
    
    Returns:
        成功分割的图片数量
    """
    # 加载图片
    img = load_image(image_path)
    if img is None:
        print(f"❌ 无法加载图片: {image_path}")
        return 0
    
    height, width = img.shape[:2]
    print(f"📷 图片尺寸: {width}x{height}")
    
    # 计算每个子图片的尺寸（假设是2x2的网格）
    sub_h = height // 2
    sub_w = width // 2
    
    # 生成输出文件名前缀
    if prefix is None:
        prefix = Path(image_path).stem
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 分割图片（四宫格布局：左上、右上、左下、右下）
    positions = [
        (0, 0, "top_left"),
        (0, sub_w, "top_right"),
        (sub_h, 0, "bottom_left"),
        (sub_h, sub_w, "bottom_right"),
    ]
    
    saved_count = 0
    for i, (y, x, pos_name) in enumerate(positions):
        # 提取子图片
        sub_img = img[y:y+sub_h, x:x+sub_w]
        
        # 生成输出文件名
        output_filename = f"{prefix}_{pos_name}_{i+1}.jpg"
        output_path = Path(output_dir) / output_filename
        
        # 保存图片
        try:
            save_image(sub_img, output_path)
            print(f"  ✓ 保存: {output_filename} ({sub_w}x{sub_h})")
            saved_count += 1
        except Exception as e:
            print(f"  ❌ 保存失败 {output_filename}: {e}")
    
    return saved_count


def process_directory(input_dir, output_dir):
    """处理目录中的所有图片"""
    input_path = Path(input_dir)
    if not input_path.exists():
        print(f"❌ 目录不存在: {input_dir}")
        return
    
    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    # 查找所有图片文件
    image_files = [f for f in input_path.iterdir() 
                   if f.suffix.lower() in image_extensions and f.is_file()]
    
    if not image_files:
        print(f"❌ 在目录 {input_dir} 中未找到图片文件")
        return
    
    print(f"📁 找到 {len(image_files)} 张图片")
    print(f"📂 输出目录: {output_dir}\n")
    
    total_saved = 0
    for img_file in sorted(image_files):
        print(f"处理: {img_file.name}")
        saved = split_quad_image(img_file, output_dir, prefix=img_file.stem)
        total_saved += saved
        print()
    
    print(f"✅ 完成! 共处理 {len(image_files)} 张图片，生成 {total_saved} 个子图片")


def main():
    parser = argparse.ArgumentParser(
        description="将四宫格图片分割成四个单独的图片",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理单个图片
  python split_quad_images.py frame_001.jpg output/
  
  # 处理整个目录
  python split_quad_images.py saved_frames/ output_split/
        """
    )
    parser.add_argument(
        "input",
        help="输入图片文件或目录路径"
    )
    parser.add_argument(
        "output",
        help="输出目录路径"
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    if not input_path.exists():
        print(f"❌ 路径不存在: {args.input}")
        sys.exit(1)
    
    if input_path.is_file():
        # 处理单个文件
        print(f"处理单个图片: {input_path.name}\n")
        saved = split_quad_image(input_path, args.output)
        if saved == 4:
            print(f"\n✅ 成功分割为 4 张图片，保存到: {args.output}")
        else:
            print(f"\n⚠️  只成功分割了 {saved}/4 张图片")
    elif input_path.is_dir():
        # 处理目录
        process_directory(input_path, args.output)
    else:
        print(f"❌ 无效的路径: {args.input}")
        sys.exit(1)


if __name__ == "__main__":
    main()




















