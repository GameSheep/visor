@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================================
echo   Visor Core v2 (Pure Vision / Zero Addons / 3-Tier Brain)
echo ============================================================
echo.
"%PY%" -m visor.core %*
set "RC=%ERRORLEVEL%"
echo.
if "%~1"=="" pause
exit /b %RC%
