#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "========================================================"
echo "  特殊装束与遮面提示系统 (SAIG #08) - 一键启动"
echo "  全本地离线运行 · 默认提示关闭 · 默认端口 8008"
echo "========================================================"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ ! -f "frontend/dist/index.html" ]; then
  echo "[1/2] 未检测到前端构建产物，正在构建 frontend/dist ..."
  (
    cd frontend
    if [ ! -d "node_modules" ]; then
      npm install --no-audit --no-fund
    fi
    npm run build
  )
else
  echo "[1/2] 已检测到前端构建产物 frontend/dist"
fi

echo "[2/2] 正在启动 FastAPI 后端服务 (http://127.0.0.1:8008) ..."
exec python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8008
