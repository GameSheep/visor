@echo off
setlocal
pushd "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m visor.games.wow_classic.screen_runner %*
) else (
    python -m visor.games.wow_classic.screen_runner %*
)
set "wow_exit=%errorlevel%"
if not "%wow_exit%"=="0" pause
popd
exit /b %wow_exit%

