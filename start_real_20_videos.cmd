@echo off
cd /d "%~dp0"
.\.venv\Scripts\python.exe scripts\run_real_20_with_video.py %*
pause
