@echo off
setlocal
rem Lumine2 client launcher for WoW 1.12 (client runs on this Windows box, 9B server runs on a CUDA GPU).
rem Usage: start_lumine2_wow.cmd [MODEL_API_URL]   e.g. start_lumine2_wow.cmd http://192.168.1.10:8000
set "CLIENT=%~dp0third_party\Lumine2\client"

if "%~1"=="" (
  if not defined MODEL_API_URL set "MODEL_API_URL=http://127.0.0.1:8000"
) else (
  set "MODEL_API_URL=%~1"
)

if not exist "%CLIENT%\.venv\Scripts\python.exe" (
  echo [Lumine2] Client venv is missing. Install it once with:
  echo   cd /d "%CLIENT%"
  echo   powershell -ExecutionPolicy Bypass -File install.ps1
  exit /b 1
)

cd /d "%CLIENT%"
if not exist "execution_data" mkdir "execution_data"
echo [Lumine2] Server: %MODEL_API_URL%
echo [Lumine2] Press Ctrl+F12 or Ctrl+C to stop. Switch to the WoW window during the countdown.
".venv\Scripts\python.exe" run.py --game wow_112_cn --process-name WoW.exe --start-delay 5 --max-steps 0 --execution-data-path "execution_data\wow_112_%RANDOM%.jsonl"
endlocal
