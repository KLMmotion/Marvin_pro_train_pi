#!/bin/bash
# 策略服务器启动脚本 - 自动处理 transformers_replace 安装

set -e

cd "$(dirname "$0")/.."

echo "🔧 检查 transformers_replace 安装..."

# 获取虚拟环境的 transformers 路径
TRANSFORMERS_PATH=$(uv run python -c "import transformers; import os; print(os.path.dirname(transformers.__file__))" 2>/dev/null | tail -1)

if [ -z "$TRANSFORMERS_PATH" ]; then
    echo "❌ 无法找到 transformers 安装路径"
    exit 1
fi

# 检查是否需要复制
if [ ! -f "$TRANSFORMERS_PATH/models/siglip/check.py" ] || \
   ! grep -q "check_whether_transformers_replace_is_installed_correctly" "$TRANSFORMERS_PATH/models/siglip/check.py" 2>/dev/null; then
    echo "📦 复制 transformers_replace 文件..."
    cp -r src/openpi/models_pytorch/transformers_replace/* "$TRANSFORMERS_PATH/"
    echo "✅ transformers_replace 已安装"
else
    echo "✅ transformers_replace 已存在，跳过安装"
fi

echo ""
echo "🚀 启动策略服务器..."
echo ""

uv run scripts/serve_policy_pick_blue_bottle.py "$@"
















