@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

if "%~1"=="" goto :auto_install
"%PY%" scripts\wow_leveler.py --install-addon "%~1"
goto :done

:auto_install
"%PY%" scripts\wow_leveler.py --install-addon auto

:done
echo.
pause
