@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "PYTHONPATH=%~dp0.scratch\p0-deps;%~dp0"
echo WoW P0 - Human gameplay capture only. No game inputs are sent.
echo Enter the game world before recording. F8 mark / F9 pause / F12 finish.
"%PY%" -X utf8 -c "import mss,psutil" 2>nul
if errorlevel 1 (
  echo Preparing local capture dependencies...
  "%PY%" -m pip install --disable-pip-version-check --no-deps --target ".scratch\p0-deps" mss==10.2.0 psutil==7.2.2
  if errorlevel 1 goto failed
)
"%PY%" -X utf8 -m tools.wow_p0 %*
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Check the errors above and logs\p0. Keep any recorded files.
pause
exit /b 1
