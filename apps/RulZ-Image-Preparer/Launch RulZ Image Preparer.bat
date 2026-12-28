@echo off
rem Starts RulZ Image Preparer: the built .exe if present, otherwise from source.
setlocal
cd /d "%~dp0"

set "EXE=%~dp0dist\RulZ Image Preparer\RulZ Image Preparer.exe"
if exist "%EXE%" (
    start "" "%EXE%"
    exit /b 0
)

if not exist ".venv\Scripts\pythonw.exe" (
    echo Setting up RulZ Image Preparer for the first time...
    python -m venv .venv || goto :nopython
)
rem Asked at every start: after an install that failed or was closed halfway, the app could not start, and said nothing.
rem Exit code 2: only what opens HEIC and AVIF pictures is missing, asked for at most once a day when it can't be had.
".venv\Scripts\python.exe" -c "import PySide6.QtWidgets, cv2, numpy; from rulz import heif; heif.start_check()" >nul 2>nul
if %errorlevel%==2 (
    echo Adding what opens HEIC and AVIF pictures...
    ".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check --retries 1 --timeout 10 --only-binary :all: -r requirements.txt || echo That failed. The app starts without them.
) else if errorlevel 1 (
    echo Installing what RulZ Image Preparer needs...
    ".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt || (
        echo Trying without what opens HEIC and AVIF pictures...
        ".venv\Scripts\python.exe" -m pip install --quiet "PySide6-Essentials>=6.7" "opencv-python>=4.8.1.78" "numpy>=1.26" || goto :failed
    )
)
start "" ".venv\Scripts\pythonw.exe" run.py
exit /b 0

:nopython
echo Python 3.10 or newer is required to run from source. Install it from https://www.python.org/
pause
exit /b 1

:failed
echo Installing dependencies failed. See the messages above.
pause
exit /b 1
