@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================================
echo   WoW 1.12 CleanBot (Dual-Eye Vision: DeepSeek-Flash + OpenCV, Zero Grid)
echo   Usage:
echo     start_wow_addon.cmd                          (default: Dual-Eye Vision grind to Lv10)
echo     start_wow_addon.cmd --mode quest             (Dual-Eye Vision + !/? quest pickup/turn-in)
echo     start_wow_addon.cmd --mode walk              (Dual-Eye Vision pure walking test)
echo     start_wow_addon.cmd --mode walk --goto 30.84,66.20  (direct coordinate navigation)
echo   Alt+Tab pauses safely / F12 exits / Log: logs\wow-bot.jsonl
echo ============================================================
echo.

if "%~1"=="" goto :default_run
"%PY%" scripts\wow_bot.py --vision-first --no-graph %*
goto :done

:default_run
"%PY%" scripts\wow_bot.py --vision-first --no-graph --mode grind --target-level 10

:done
echo.
pause
