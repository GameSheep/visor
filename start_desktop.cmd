@echo off
setlocal
cd /d "%~dp0"
if not exist desktop.local.yaml copy /-Y desktop.example.yaml desktop.local.yaml >nul
call start_webgame.cmd --background
".venv\Scripts\python.exe" run_server.py --host 127.0.0.1
pause
