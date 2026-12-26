@echo off
cd /d "%~dp0.."
echo Starting WoW synced gameplay recorder (Video + Keys + Mouse + Camera Turn)...
.venv\Scripts\python.exe -X utf8 tools\wow_record_demo.py %*
pause
