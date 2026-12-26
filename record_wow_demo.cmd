@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo ================================================================
echo   WoW 真人示范同步录制器 (视频 + 键盘 + 鼠标 + 原生转镜头 + 无损关键帧)
echo   - 输出目录: logs\demos\demo-YYYYMMDD-HHMMSS\
echo   - F8=打重点标记   F9=暂停/恢复   F12=停止并封盘保存
echo ================================================================
echo.
"%PY%" -X utf8 tools\wow_record_demo.py %*
echo.
pause
