@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="--diagnose" (
    ".venv\Scripts\python.exe" run_webgame.py %*
    exit /b
)
if /i "%~1"=="--stop" (
    ".venv\Scripts\python.exe" run_webgame.py --stop
    exit /b
)
if not exist "logs" mkdir "logs"
if not exist "logs\webgame.log" type nul > "logs\webgame.log"
start "" ".venv\Scripts\pythonw.exe" run_webgame.py --background %*
if /i "%~1"=="--background" exit /b
title AutoGame - F8 Start / F9 Stop
powershell.exe -NoLogo -NoProfile -Command "Get-Content -LiteralPath 'logs/webgame.log' -Encoding UTF8 -Tail 12 -Wait"
