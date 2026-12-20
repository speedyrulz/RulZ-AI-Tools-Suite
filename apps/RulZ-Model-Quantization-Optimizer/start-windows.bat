@echo off
REM RulZ Model Quantization Optimizer - Windows launcher (double-click me)
setlocal
cd /d "%~dp0"

REM Jobs need the ComfyUI venv; the app itself needs only Python, so it uses the same one when it is there.
set "PY="
if defined MQO_COMFY_ROOT if exist "%MQO_COMFY_ROOT%\venv\Scripts\python.exe" set "PY=%MQO_COMFY_ROOT%\venv\Scripts\python.exe"
if not defined PY if exist "C:\ai\ComfyUI\venv\Scripts\python.exe" set "PY=C:\ai\ComfyUI\venv\Scripts\python.exe"
if not defined PY (
    where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^).
    pause
    exit /b 1
)

%PY% -m mqo app %*
if errorlevel 1 pause
endlocal
