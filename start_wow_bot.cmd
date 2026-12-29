@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================================
echo   WoW 纯画面模式（无插件 / 不用灯条 / 直接读界面）
echo   Profile: profiles\wow-capybara  （Capybara Classic Era 1920x1080 Cinder UI）
echo   - 保持游戏窗口在前台；F12 或失焦停止
echo   - 日志：logs\wow-vision.jsonl
echo   - 默认职业 hunter；其他职业加 --class-name warrior 等
echo   - 需要旧版灯条模式请用 start_wow_addon.cmd
echo ============================================================
echo.

if "%~1"=="" (
  "%PY%" -m visor.games.wow_classic.screen_runner --profile profiles\wow-capybara --class-name hunter --auto-ui --mode agent
) else (
  "%PY%" -m visor.games.wow_classic.screen_runner --profile profiles\wow-capybara --class-name hunter --auto-ui %*
)
echo.
pause
