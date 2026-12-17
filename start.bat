@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ========================================================
echo   QQ 群图 ^& 表情包本地离线搜索引擎 (QQ Image Search)
echo ========================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [首次运行] 未检测到 .venv 虚拟环境，准备使用 uv 自动安装依赖...
    where uv >nul 2>nul
    if errorlevel 1 (
        echo.
        echo [提示] 未检测到 uv，请先在 PowerShell 中运行以下命令安装 uv：
        echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        echo.
        echo 安装完成后重新双击本脚本即可。
        pause
        exit /b 1
    )
    echo 正在安装 Python 3.12 依赖（含 PyTorch CUDA，首次可能需几分钟）...
    uv sync --python 3.12
    if errorlevel 1 (
        echo.
        echo [错误] 依赖安装失败，请检查网络连接或上方报错信息。
        pause
        exit /b 1
    )
    echo.
)

echo 正在启动本地服务并自动打开浏览器...
echo 按 Ctrl+C 可随时停止服务。
echo.
.venv\Scripts\python.exe -m app.main serve --open
pause
