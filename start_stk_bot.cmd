@echo off
chcp 65001 >nul
setlocal
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

echo ====================================================================
echo   Visor - SuperTuxKart 1.5 Autonomous Driver
echo   Game driveline aligned to the minimap with OpenCV hazard detection
echo   Press F9 anytime to release all keys and emergency stop!
echo ====================================================================
echo.
echo   [1] Auto-Launch Fresh Solo Race (3 rounds, 1 kart) [Recommended]
echo   [2] Attach to Running SuperTuxKart Window (active race, not paused)
echo   [3] Start Web Workbench Server on Desktop (http://127.0.0.1:8765)
echo   [4] Cold-Start Cross-Track Transfer Benchmark (sandtrack -^> 3 tracks)
echo   [5] Paired Dynamics A/B Benchmark (OFF vs ON + Holdout Track)
echo   [6] Paired Early-Coast A/B Benchmark (Dynamics ON: shadow vs early_coast)
echo.
set "MODE="
set /p "MODE=Select mode [1/2/3/4/5/6, default 1]: "
if "%MODE%"=="" set "MODE=1"

if "%MODE%"=="3" goto RUN_SERVER
if "%MODE%"=="4" goto RUN_TRANSFER
if "%MODE%"=="5" goto RUN_AB
if "%MODE%"=="6" goto RUN_AB_COAST

set "TRACK=%~1"
if not "%TRACK%"=="" goto TRACK_READY

echo.
echo   Select track (Enter=sandtrack, 1-9, or type any track ID):
echo     [1] sandtrack            [2] olivermath
echo     [3] lighthouse           [4] hacienda
echo     [5] snowmountain         [6] snowtuxpeak
echo     [7] zengarden            [8] cornfield_crossing
echo     [9] gran_paradiso_island
echo   Other installed: abyss, black_forest, candela_city, cocoa_temple,
echo     fortmagma, mines, minigolf, ravenbridge_mansion, scotland,
echo     stk_enterprise, volcano_island, xr591
echo.
set "TRACK_INPUT="
set /p "TRACK_INPUT=Track [default 1]: "
if "%TRACK_INPUT%"=="" set "TRACK=sandtrack"
if "%TRACK_INPUT%"=="1" set "TRACK=sandtrack"
if "%TRACK_INPUT%"=="2" set "TRACK=olivermath"
if "%TRACK_INPUT%"=="3" set "TRACK=lighthouse"
if "%TRACK_INPUT%"=="4" set "TRACK=hacienda"
if "%TRACK_INPUT%"=="5" set "TRACK=snowmountain"
if "%TRACK_INPUT%"=="6" set "TRACK=snowtuxpeak"
if "%TRACK_INPUT%"=="7" set "TRACK=zengarden"
if "%TRACK_INPUT%"=="8" set "TRACK=cornfield_crossing"
if "%TRACK_INPUT%"=="9" set "TRACK=gran_paradiso_island"
if "%TRACK%"=="" set "TRACK=%TRACK_INPUT%"

:TRACK_READY
if "%MODE%"=="2" goto RUN_ATTACH

echo.
echo Starting fresh SuperTuxKart solo time-trial on %TRACK% (3 rounds, up to 150 seconds per round)...
"%~dp0.venv\Scripts\python.exe" -m visor.stk_driver --launch --track "%TRACK%" --laps 1 --rounds 3 --round-s 150
pause
goto :EOF

:RUN_ATTACH
echo.
echo Attaching to running SuperTuxKart window on %TRACK% (OpenCV + Local 0.8B)...
"%~dp0.venv\Scripts\python.exe" -m visor.stk_driver --attach --track "%TRACK%" --rounds 3 --round-s 90
pause
goto :EOF

:RUN_SERVER
echo.
echo Starting visor Web Workbench on http://127.0.0.1:8765 ...
"%~dp0.venv\Scripts\python.exe" "%~dp0run_server.py" --host 127.0.0.1 --port 8765
pause
goto :EOF

:RUN_TRANSFER
echo.
echo Starting Cold-Start Cross-Track Transfer Benchmark (sandtrack -^> lighthouse / snowmountain / hacienda)...
"%~dp0.venv\Scripts\python.exe" -m tools.stk_transfer
pause
goto :EOF

:RUN_AB
echo.
echo Starting Paired Dynamics A/B Benchmark (same snapshot OFF vs ON + holdout cornfield_crossing)...
"%~dp0.venv\Scripts\python.exe" -m tools.stk_ab_benchmark
pause
goto :EOF

:RUN_AB_COAST
echo.
echo Starting Paired Early-Coast A/B Benchmark (both Dynamics ON: shadow vs early_coast + holdout)...
"%~dp0.venv\Scripts\python.exe" -m tools.stk_ab_benchmark --experiment early_coast
pause
goto :EOF
