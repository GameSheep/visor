@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================================
echo   WoW 1.12 Visual Leveler (PC / J1900+USB+RP2040)
echo   - Focus WoW window to start automatically
echo   - Alt+Tab pauses safely / F12 exits
echo   - Log: logs\wow-leveler.jsonl
echo ============================================================
echo.

if "%~1"=="" goto :default_run
"%PY%" scripts\wow_leveler.py %*
goto :done

:default_run
"%PY%" scripts\wow_leveler.py --backend pc --target-level 10

:done
echo.
pause
