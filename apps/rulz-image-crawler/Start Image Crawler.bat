@echo off
setlocal
rem Both before delayed expansion is on: that would drop a "!" in the folder's name.
set "HERE=%~dp0"
cd /d "%~dp0"
setlocal enabledelayedexpansion
rem Double-click to start the model, the app, and open it in your browser.
rem By default it runs with a system tray icon and no console window (rulz_tray.py): right-click the icon for Open in
rem browser, Open log and Quit. --console (or the environment variable RULZ_CONSOLE=1) runs it in this console window as
rem before: close the window or press Ctrl+C to stop. Other arguments (-Port, -Gpu, -NoBrowser ...) go to start_app.ps1.
set "CONSOLE=0"
set "PORT=8000"
rem ARGS is the command line as typed, without --console: the loop below also splits at commas (-Gpu 0,1), so it only looks
set ARGS=%*
if defined ARGS set ARGS=!ARGS:"--console"=!
if defined ARGS set ARGS=!ARGS:--console=!
set "NEXT="
for %%A in (%*) do (
    if /i "%%~A"=="--console" (
        set "CONSOLE=1"
    ) else (
        if defined NEXT (set "PORT=%%~A"& set "NEXT=")
        if /i "%%~A"=="-Port" set "NEXT=1"
    )
)
if "%RULZ_CONSOLE%"=="1" set "CONSOLE=1"

rem tray mode needs the app's own venv with pythonw.exe, rulz_tray.py and pystray + Pillow (an install from before pystray
rem was added keeps the console until the next install or update)
set "TRAY=1"
if "%CONSOLE%"=="1" set "TRAY=0"
if not exist ".venv\Scripts\pythonw.exe" set "TRAY=0"
if not exist "rulz_tray.py" set "TRAY=0"
if "%TRAY%"=="1" (
    ".venv\Scripts\python.exe" -c "import pystray, PIL" >nul 2>nul
    if errorlevel 1 set "TRAY=0"
)

if "%TRAY%"=="1" (
    if not exist "logs" mkdir "logs"
    start "" ".venv\Scripts\pythonw.exe" rulz_tray.py --name "RulZ Image Crawler" --icon "assets\icon.ico" --port %PORT% --log "logs\start_app.log" --start-timeout 360 --quit-timeout 30 -- powershell.exe -NoProfile -ExecutionPolicy Bypass -File start_app.ps1 -Hidden %ARGS%
    exit /b 0
)

title RulZ Image Crawler
powershell -NoProfile -ExecutionPolicy Bypass -File "!HERE!start_app.ps1" %ARGS%
if errorlevel 1 pause
