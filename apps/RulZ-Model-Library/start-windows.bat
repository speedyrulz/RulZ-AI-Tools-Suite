@echo off
REM RulZ Model Library - Windows launcher (double-click me)
REM   start-windows.bat [server options] [--console]
REM   By default the app runs with a system tray icon and no console window (rulz_tray.py). --console (or the
REM   environment variable RULZ_CONSOLE=1) runs it in this console window as before: close the window to stop it.
setlocal
cd /d "%~dp0"

set "VENV=.venv"
set "PY="

set "MADE="

rem NiceGUI 4 needs Python 3.11 or newer.
set "NEW_ENOUGH=import sys; sys.exit(sys.version_info < (3, 11))"
rem An environment that can still be used: its Python runs and is new enough, and it has the libraries or a pip that works.
set "USABLE=import sys, importlib.util as u, subprocess as s; sys.exit(sys.version_info < (3, 11) or not (u.find_spec('nicegui') or s.run([sys.executable, '-m', 'pip', '--version'], capture_output=True).returncode == 0))"

if exist "%VENV%\Scripts\python.exe" goto :have_venv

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
    echo RulZ Model Library needs Python 3.11 or newer. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^).
    pause
    exit /b 1
)
if exist "%VENV%" rmdir /s /q "%VENV%"
if exist "%VENV%\Scripts\python.exe" (
    echo The folder %VENV% could not be removed: a program still uses it. Close RulZ Model Library and start again.
    pause
    exit /b 1
)
echo Creating virtual environment in %VENV% ...
%PY% -m venv "%VENV%" || (echo Failed to create the virtual environment. & pause & exit /b 1)
set "MADE=1"

:have_venv
rem depcheck.py: the libraries are looked up, not imported (that takes most of a second, and the app does it again)
"%VENV%\Scripts\python.exe" -m rulz_model_library.depcheck >nul 2>nul
if not errorlevel 1 goto :installed
if defined MADE goto :install
"%VENV%\Scripts\python.exe" -c "%USABLE%" >nul 2>nul && goto :install
echo The environment in %VENV% is not complete, or its Python is gone or too old: making a new one.
goto :make_venv

:install
echo Installing dependencies ...
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip >nul
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt || goto :install_failed
goto :installed
:install_failed
rem offline with other versions than asked for: they may still work
"%VENV%\Scripts\python.exe" -c "import nicegui" >nul 2>nul || (echo Dependency install failed. & pause & exit /b 1)
echo The dependencies could not be updated; starting with the installed ones.
:installed

rem Read the arguments: --console is ours, everything else goes to the server. The port is the one the server will
rem listen on (--port or --port=N from the arguments, else the saved setting, else the default), because the tray
rem icon has to watch that port. (The for /f command starts with the redirection so that cmd keeps its first quote.)
set CONSOLE=0
set "PORT="
set "ARGS="
:args
if "%~1"=="" goto args_done
if /i "%~1"=="--console" goto arg_console
rem these two only print something, which needs this window
if /i "%~1"=="--version" set CONSOLE=1
if /i "%~1"=="--help" set CONSOLE=1
set "ARG=%~1"
if /i "%ARG:~0,7%"=="--port=" set "PORT=%ARG:~7%"
if /i "%~1"=="--port" (
    set "PORT=%~2"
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
if not defined PORT for /f "delims=" %%p in ('2^>nul "%VENV%\Scripts\python.exe" -c "from rulz_model_library import config; print(config.read_settings(config.data_dir())[0].port or 8785)"') do set "SAVED=%%p"
if defined SAVED (
    set "PORT=%SAVED%"
    set ARGS=%ARGS% --port %SAVED%
)
if not defined PORT set "PORT=8785"

rem Tray mode needs pythonw.exe, rulz_tray.py and pystray + Pillow in the venv (an install from before pystray was
rem added keeps the console until the next dependency install).
set TRAY=1
if "%CONSOLE%"=="1" set TRAY=0
if "%RULZ_CONSOLE%"=="1" set TRAY=0
if not exist "%VENV%\Scripts\pythonw.exe" set TRAY=0
if not exist "rulz_tray.py" set TRAY=0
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
    start "" "%VENV%\Scripts\pythonw.exe" rulz_tray.py --name "RulZ Model Library" --icon "assets\icon.ico" --port %PORT% --log "logs\model-library.log" -- "%VENV%\Scripts\python.exe" -m rulz_model_library%ARGS%
    exit /b 0
)

"%VENV%\Scripts\python.exe" -m rulz_model_library%ARGS%
if errorlevel 1 pause
endlocal
