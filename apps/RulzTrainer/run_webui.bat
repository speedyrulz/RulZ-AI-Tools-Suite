@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] No venv found. Run install.bat first.
    pause
    exit /b 1
)

rem run_webui.bat [port] [tailscale] [--console]
rem   "tailscale" also serves the UI to your Tailscale devices over HTTPS.
rem   By default the WebUI runs with a system tray icon and no console window (rulz_tray.py). --console (or the
rem   environment variable RULZ_CONSOLE=1) runs it in this console window as before: close the window to stop it.
set PORT=7870
set EXTRA=
set CONSOLE=0
set POS1=
set POS2=
:args
if "%~1"=="" goto args_done
if /i "%~1"=="--console" goto arg_console
if not defined POS1 (
    set "POS1=%~1"
) else (
    if not defined POS2 set "POS2=%~1"
)
shift
goto args
:arg_console
set CONSOLE=1
shift
goto args
:args_done
if defined POS1 set PORT=%POS1%
if /i "%POS2%"=="tailscale" set EXTRA=--tailscale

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

rem -m webui, not webui.py: Python keeps the compiled form of a module, but compiles a script again at every start
if "%TRAY%"=="1" (
    if not exist "logs" mkdir "logs"
    start "" "venv\Scripts\pythonw.exe" rulz_tray.py --name "RulZ AI Trainer" --icon "assets\icon.ico" --port %PORT% --log "logs\webui.log" --quit-timeout 25 -- "venv\Scripts\python.exe" -m webui --port %PORT% --open %EXTRA%
    exit /b 0
)

echo Starting RulZ AI Trainer WebUI on http://127.0.0.1:%PORT%  (close this window to stop)
echo.
"venv\Scripts\python.exe" -m webui --port %PORT% --open %EXTRA%
if errorlevel 1 (
    echo.
    echo [ERROR] The WebUI exited with an error. See the messages above.
    pause
)
