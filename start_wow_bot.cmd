@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================================
echo   WoW pure-vision mode (no addon / no lamp strip / reads screen)
echo   Profile: profiles\wow-capybara  (Classic Era 1920x1080 Cinder UI)
echo   - Keep the game window focused; F12 or focus loss stops
echo   - Log: logs\wow-vision.jsonl; debug frames: logs\vision-frames
echo   - Default class hunter; add --class-name warrior etc.
echo   - Old lamp-strip version: start_wow_addon.cmd
echo ============================================================
echo.

if "%~1"=="" (
  "%PY%" -m visor.games.wow_classic.screen_runner --profile profiles\wow-capybara --class-name hunter --auto-ui --mode agent
) else (
  "%PY%" -m visor.games.wow_classic.screen_runner --profile profiles\wow-capybara --class-name hunter --auto-ui %*
)
echo.
pause
