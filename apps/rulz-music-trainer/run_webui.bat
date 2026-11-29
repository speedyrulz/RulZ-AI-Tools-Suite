@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Run install.bat first.
    pause
    exit /b 1
)
set PORT=7880
if not "%~1"=="" set PORT=%~1
"venv\Scripts\python.exe" webui.py --port %PORT% --open
if errorlevel 1 pause
