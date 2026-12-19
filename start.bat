@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ========================================================
echo   特殊装束与遮面提示系统 (SAIG #08) - Windows 一键启动
echo   全本地离线运行 · 默认提示关闭 · 默认端口 8008
echo ========================================================

set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1

if not exist "frontend\dist\index.html" (
    echo [1/2] 未检测到前端构建产物，正在构建 frontend\dist ...
    pushd frontend
    if not exist "node_modules" (
        call npm.cmd install --no-audit --no-fund
    )
    call npm.cmd run build
    popd
) else (
    echo [1/2] 已检测到前端构建产物 frontend\dist
)

echo [2/2] 正在启动 FastAPI 后端服务 (http://127.0.0.1:8008) ...
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8008
endlocal
