@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" run_webgame.py %*
if errorlevel 1 pause
