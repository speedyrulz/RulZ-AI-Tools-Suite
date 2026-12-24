@echo off
REM RulZ Huggingface Manager - Windows launcher (double-click me)
REM   start-windows.bat [server options] [--console]
REM   By default the app runs with a system tray icon and no console window (rulz_tray.py). --console (or the
REM   environment variable RULZ_CONSOLE=1) runs it in this console window as before: close the window to stop it.
setlocal
cd /d "%~dp0"

set "VENV=.venv"
set "PY="

rem NiceGUI 4 needs Python 3.11 or newer.
set "NEW_ENOUGH=import sys; sys.exit(sys.version_info < (3, 11))"
if not exist "%VENV%\Scripts\python.exe" goto :make_venv
"%VENV%\Scripts\python.exe" -m rulz_hf_manager.depcheck >nul 2>nul && goto :installed
rem the libraries can still be installed, unless it is from an older Python or was cut off half-made
"%VENV%\Scripts\python.exe" -c "import pip; %NEW_ENOUGH%" >nul 2>nul && goto :install

:make_venv
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python 3.11+ was not found. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^).
    pause
    exit /b 1
)

%PY% -c "%NEW_ENOUGH%" >nul 2>nul
if errorlevel 1 (
    echo Python 3.11 or newer is needed. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^).
    pause
    exit /b 1
)
if exist "%VENV%" rmdir /s /q "%VENV%"

echo Creating virtual environment in %VENV% ...
%PY% -m venv "%VENV%" || (echo Failed to create the virtual environment. & pause & exit /b 1)

:install
echo Installing dependencies ...
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip >nul
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt && goto :installed
rem offline with older libraries: they may still work
"%VENV%\Scripts\python.exe" -c "import nicegui, huggingface_hub" >nul 2>nul || (echo Dependency install failed. & pause & exit /b 1)
echo The dependencies could not be updated; starting with the installed ones.
:installed

rem Read the arguments: --console is ours, everything else goes to the server. The port is the one the server will
rem listen on (--port or --port=N from the arguments, else the saved setting, else the default), because the tray
rem icon has to watch that port. (The for /f command starts with the redirection so that cmd keeps its first quote.)
set CONSOLE=0
set "PORT="
set "LISTEN="
set "ARGS="
:args
if "%~1"=="" goto args_done
if /i "%~1"=="--console" goto arg_console
rem these print something and end: the tray would hide it
if /i "%~1"=="--version" set CONSOLE=1
if /i "%~1"=="--help" set CONSOLE=1
if /i "%~1"=="-h" set CONSOLE=1
set "ARG=%~1"
if /i "%ARG:~0,7%"=="--port=" set "PORT=%ARG:~7%"
if /i "%ARG:~0,7%"=="--host=" set "LISTEN=%ARG:~7%"
if /i "%~1"=="--port" (
    set "PORT=%~2"
    set ARGS=%ARGS% %1 %2
    shift
    shift
    goto args
)
if /i "%~1"=="--host" (
    set "LISTEN=%~2"
    set ARGS=%ARGS% %1 %2
    shift
    shift
    goto args
)
set ARGS=%ARGS% %1
shift
goto args
:arg_console
set CONSOLE=1
shift
goto args
:args_done
set "SAVED="
set "SAVEDHOST="
set "ASK="
if not defined PORT set ASK=1
if not defined LISTEN set ASK=1
rem one Python call reads both saved values; what the arguments gave is kept
if defined ASK for /f "tokens=1,*" %%p in ('2^>nul "%VENV%\Scripts\python.exe" -c "from rulz_hf_manager import config; s = config.get(); print(s.port or 8765, s.host or '127.0.0.1')"') do (
    set "SAVED=%%p"
    set "SAVEDHOST=%%q"
)
if defined PORT set "SAVED="
if not defined LISTEN if defined SAVEDHOST set "LISTEN=%SAVEDHOST%"
if defined SAVED (
    set "PORT=%SAVED%"
    set ARGS=%ARGS% --port %SAVED%
)
if not defined PORT set "PORT=8765"
rem not a number: the app says so in this window (the tray program would end without a word)
for /f "delims=0123456789" %%d in ("%PORT%") do set CONSOLE=1

rem Tray mode needs pythonw.exe, rulz_tray.py and pystray + Pillow in the venv (an install from before pystray was
rem added keeps the console until the next dependency install).
set TRAY=1
if "%CONSOLE%"=="1" set TRAY=0
if "%RULZ_CONSOLE%"=="1" set TRAY=0
if not exist "%VENV%\Scripts\pythonw.exe" set TRAY=0
if not exist "rulz_tray.py" set TRAY=0
rem the tray icon reaches the app on 127.0.0.1 only
set LOOPBACK=0
if not defined LISTEN set LOOPBACK=1
if "%LISTEN%"=="127.0.0.1" set LOOPBACK=1
if /i "%LISTEN%"=="localhost" set LOOPBACK=1
if "%LISTEN%"=="0.0.0.0" set LOOPBACK=1
if "%TRAY%%LOOPBACK%"=="10" (
    echo Listening on %LISTEN%: the tray icon only works with 127.0.0.1, localhost or 0.0.0.0, so the app runs in this window.
    set TRAY=0
)
if "%TRAY%"=="1" (
    "%VENV%\Scripts\python.exe" -c "import pystray, PIL" >nul 2>nul
    if errorlevel 1 (
        rem only the tray packages are missing - the dependency check leaves them out so that a failed install,
        rem for example offline, never stops the app. Try once, and keep the console when it fails.
        echo Installing the tray icon packages ...
        "%VENV%\Scripts\python.exe" -m pip install pystray Pillow >nul 2>nul
        "%VENV%\Scripts\python.exe" -c "import pystray, PIL" >nul 2>nul
        if errorlevel 1 set TRAY=0
    )
)

if "%TRAY%"=="1" (
    if not exist "logs" mkdir "logs"
    rem the tray icon watches one port: a busy port is an error in the log, not a move to another port
    set "RULZ_STRICT_PORT=1"
    start "" "%VENV%\Scripts\pythonw.exe" rulz_tray.py --name "RulZ Huggingface Manager" --icon "assets\icon.ico" --port %PORT% --log "logs\hf-manager.log" -- "%VENV%\Scripts\python.exe" -m rulz_hf_manager%ARGS%
    exit /b 0
)

"%VENV%\Scripts\python.exe" -m rulz_hf_manager%ARGS%
if errorlevel 1 pause
endlocal
