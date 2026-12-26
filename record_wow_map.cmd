@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================================
echo   WoW 1.12 NavGraph Recorder (2-minute walkable map setup)
echo   - Walk normally in WoW (script NEVER sends input)
echo   - F6 = GRIND zone   F7 = ROAD / doorway   F8 = mark NPC
echo   - F9 = Save now     F12 = Save and exit
echo ============================================================
echo.

if "%~1"=="" goto :default_rec
"%PY%" scripts\wow_bot.py --record-graph %*
goto :done

:default_rec
"%PY%" scripts\wow_bot.py --record-graph profiles\wow-map\tirisfal.json

:done
echo.
pause
