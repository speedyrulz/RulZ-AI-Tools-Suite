@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Run install.bat first.
    pause
    exit /b 1
)

rem run_webui.bat [port] [--console]
rem   By default the WebUI runs with a system tray icon and no console window (rulz_tray.py). --console (or the
rem   environment variable RULZ_CONSOLE=1) runs it in this console window as before: close the window to stop it.
set PORT=7880
set CONSOLE=0
set POS1=
:args
if "%~1"=="" goto args_done
if /i "%~1"=="--console" goto arg_console
if not defined POS1 set "POS1=%~1"
shift
goto args
:arg_console
set CONSOLE=1
shift
goto args
:args_done
if defined POS1 set PORT=%POS1%

rem tray mode needs pythonw.exe, rulz_tray.py and pystray + Pillow in the venv (an install from before pystray was
rem added keeps the console until the next install or update)
set TRAY=1
if "%CONSOLE%"=="1" set TRAY=0
if "%RULZ_CONSOLE%"=="1" set TRAY=0
if not exist "venv\Scripts\pythonw.exe" set TRAY=0
if not exist "rulz_tray.py" set TRAY=0
if "%TRAY%"=="1" (
    "venv\Scripts\python.exe" -c "import pystray, PIL" >nul 2>nul
    if errorlevel 1 set TRAY=0
)

if "%TRAY%"=="1" (
    if not exist "logs" mkdir "logs"
    start "" "venv\Scripts\pythonw.exe" rulz_tray.py --name "RulZ Music Trainer" --icon "assets\icon.ico" --port %PORT% --log "logs\webui.log" --start-timeout 300 -- "venv\Scripts\python.exe" webui.py --port %PORT% --open
    exit /b 0
)

"venv\Scripts\python.exe" webui.py --port %PORT% --open
if errorlevel 1 pause
