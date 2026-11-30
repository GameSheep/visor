@echo off
chcp 65001 >nul
setlocal
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

echo ====================================================================
echo   autogame - SuperTuxKart 1.5 Autonomous Driver
echo   Game driveline aligned to the minimap with OpenCV hazard detection
echo   Press F9 anytime to release all keys and emergency stop!
echo ====================================================================
echo.
echo   [1] Auto-Launch Fresh Solo Race (3 rounds, sandtrack, 1 kart) [Recommended]
echo   [2] Attach to Running SuperTuxKart Window (active race, not paused)
echo   [3] Start Web Workbench Server on Desktop (http://127.0.0.1:8765)
echo.
set "MODE="
set /p MODE=Select mode [1/2/3, default 1]: 
if "%MODE%"=="" set "MODE=1"

if "%MODE%"=="3" goto RUN_SERVER
if "%MODE%"=="2" goto RUN_ATTACH

echo.
echo Starting fresh SuperTuxKart solo time-trial on sandtrack (3 rounds, up to 150 seconds per round)...
"%~dp0.venv\Scripts\python.exe" -m autogame.stk_driver --launch --track sandtrack --laps 1 --rounds 3 --round-s 150
pause
goto :EOF

:RUN_ATTACH
echo.
echo Attaching to running SuperTuxKart window (OpenCV + Local 0.8B)...
"%~dp0.venv\Scripts\python.exe" -m autogame.stk_driver --attach --track sandtrack --rounds 3 --round-s 90
pause
goto :EOF

:RUN_SERVER
echo.
echo Starting autogame Web Workbench on http://127.0.0.1:8765 ...
"%~dp0.venv\Scripts\python.exe" "%~dp0run_server.py" --host 127.0.0.1 --port 8765
pause
goto :EOF
