#!/bin/bash
# 清理 WebRTC/GStreamer 残留资源的脚本

echo "🧹 清理 WebRTC/GStreamer 残留资源..."

# 查找并终止可能的 GStreamer 进程
pkill -f "gst.*webrtc" 2>/dev/null
pkill -f "python.*pose_subscriber_pick_webrtc" 2>/dev/null

# 等待进程结束
sleep 1

# 检查是否还有残留进程
if pgrep -f "gst.*webrtc" > /dev/null; then
    echo "⚠️  仍有 GStreamer 进程在运行，尝试强制终止..."
    pkill -9 -f "gst.*webrtc" 2>/dev/null
fi

# 清理可能的共享内存（如果存在）
# ipcrm -a 2>/dev/null || true

echo "✅ 清理完成"
echo "💡 如果 gst_py.py 仍然无法运行，请等待几秒钟后重试"


















