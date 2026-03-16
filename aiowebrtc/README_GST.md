# GStreamer WebRTC 摄像头管理器使用说明

## 概述

`gst_camera_manager.py` 提供了一个基于 GStreamer 的 WebRTC 摄像头管理器，它：

- ✅ **支持视频输出界面**（使用 GStreamer 的 `autovideosink`）
- ✅ **可以获取图像数据**（使用 `appsink` 提取帧）
- ✅ **接口与 RealSenseCameraManager 完全一致**
- ✅ **性能更好**（GStreamer 硬件加速）

## 安装依赖

### 1. 系统级依赖（GStreamer）

```bash
sudo apt-get update
sudo apt-get install -y \
    python3-gi \
    python3-gi-cairo \
    gir1.2-gstreamer-1.0 \
    gir1.2-gst-plugins-base-1.0 \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav \
    python3-gst-1.0
```

### 2. Python 依赖

```bash
pip install websockets numpy
```

## 使用方法

### 1. 作为独立脚本运行

```bash
# 显示视频窗口并获取数据
python3 gst_camera_manager.py --url ws://192.168.10.123:8555/quad_tile

# 只获取数据，不显示视频
python3 gst_camera_manager.py --url ws://192.168.10.123:8555/quad_tile --no-display
```

### 2. 作为模块导入使用

```python
from aiowebrtc.gst_camera_manager import GStreamerWebRTCCameraManager

# 创建摄像头管理器
camera = GStreamerWebRTCCameraManager(
    ws_url="ws://192.168.10.123:8555/quad_tile",
    show_video=True  # 是否显示视频窗口
)

# 启动 pipeline
camera.start()

# 获取图像（与 RealSense 接口一致）
img = camera.get_image()  # RGB, uint8, (H, W, 3)

# 停止
camera.stop()
```

## 与 RealSense 的对比

### RealSenseCameraManager

```python
camera = RealSenseCameraManager(camera_serial="...")
img = camera.get_image()  # RGB, uint8, (H, W, 3)
camera.stop()
```

### GStreamerWebRTCCameraManager

```python
camera = GStreamerWebRTCCameraManager(ws_url="...")
camera.start()  # 需要显式启动
img = camera.get_image()  # RGB, uint8, (H, W, 3)
camera.stop()
```

**接口完全兼容！** 可以直接替换使用。

## 集成到 pose_subscriber_pick.py

在 `pose_subscriber_pick.py` 中添加 WebRTC 支持：

```python
# 在文件开头添加导入
try:
    from aiowebrtc.gst_camera_manager import GStreamerWebRTCCameraManager
    GST_WEBRTC_AVAILABLE = True
except ImportError:
    GST_WEBRTC_AVAILABLE = False
    print("⚠️  GStreamer WebRTC 不可用")

# 在 main() 函数中添加参数
parser.add_argument('--use-webrtc', action='store_true',
                   help='Use WebRTC camera instead of RealSense')
parser.add_argument('--webrtc-url', default='ws://192.168.10.123:8555/quad_tile',
                   help='WebRTC WebSocket URL')

# 在相机初始化部分
if args.use_webrtc:
    if not GST_WEBRTC_AVAILABLE:
        print("❌ GStreamer WebRTC not available")
        return 1
    try:
        camera_manager = GStreamerWebRTCCameraManager(
            ws_url=args.webrtc_url,
            show_video=args.show_camera
        )
        camera_manager.start()
        using_realsense = False  # 标记为 WebRTC
        print("✅ WebRTC camera initialized")
    except Exception as e:
        print(f"❌ Failed to initialize WebRTC camera: {e}")
        return 1
```

## 优势

1. **视频显示**：使用 GStreamer 的原生视频输出，性能更好
2. **硬件加速**：GStreamer 支持硬件解码（如果可用）
3. **稳定性**：GStreamer 是成熟的媒体框架
4. **灵活性**：可以同时显示视频和获取数据

## 故障排除

### 1. 找不到 gi 模块

```bash
sudo apt-get install python3-gi python3-gi-cairo
```

### 2. 找不到 webrtcbin

```bash
sudo apt-get install gstreamer1.0-plugins-bad
```

### 3. 视频无法显示

- 检查是否有显示设备（X11 或 Wayland）
- 尝试使用 `--no-display` 只获取数据
- 检查 GStreamer 视频插件：`gst-inspect-1.0 autovideosink`

### 4. 连接失败

- 检查 WebSocket URL 是否正确
- 确认服务器正在运行
- 检查网络连接

## 与 aiortc 版本的对比

| 特性 | GStreamer 版本 | aiortc 版本 |
|------|--------------|------------|
| 系统依赖 | 需要 GStreamer | 只需 pip 安装 |
| 视频显示 | 原生 GStreamer | OpenCV imshow |
| 性能 | 更好（硬件加速） | 良好 |
| 安装难度 | 中等 | 简单 |
| 推荐场景 | 需要视频显示 | 只需数据获取 |




















