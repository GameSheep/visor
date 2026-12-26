@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo ============================================================
echo   WoW 1.12 视觉与决策逐帧审核工作台 (懒加载 / 单帧审核)
echo   地址: http://127.0.0.1:8778/
echo   意见文件: logs\wow-review-feedback.json
echo ============================================================
"%PY%" -X utf8 tools\wow_review_workbench.py --port 8778 %*
pause
