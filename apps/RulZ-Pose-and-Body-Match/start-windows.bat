@echo off
rem RulZ Pose and Body Match - opens the window from source (double-click me).
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo RulZ Pose and Body Match is not installed yet: run install.bat in this folder first.
    pause
    exit /b 1
)
rem pythonw: no console window stays open behind the app window.
start "" ".venv\Scripts\pythonw.exe" -m posematch.ui %*
endlocal
exit /b 0
