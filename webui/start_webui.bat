@echo off
chcp 65001 >nul
rem NSLM-2 WebUI: double-click to start, then the browser opens http://127.0.0.1:7860 (close this window to stop).
rem Extra options are passed through, e.g.  start_webui.bat --host 0.0.0.0   (let other devices on the LAN connect)
cd /d "%~dp0.."
start "" cmd /c "timeout /t 12 >nul & start http://127.0.0.1:7860"
.venv\Scripts\python.exe webui\app.py %*
pause
