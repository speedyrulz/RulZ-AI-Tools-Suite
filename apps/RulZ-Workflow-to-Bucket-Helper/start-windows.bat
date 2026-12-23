@echo off
REM RulZ Workflow to Bucket Helper - Windows starter (double-click me)
REM   Runs the app on this PC with the Python environment in .venv (setup.bat makes it on the first start) and opens
REM   http://localhost:7865 in your browser when the server answers. Close this window to stop the app.
REM   WF2BUCKET_PORT changes the port; COMFYUI_DIR sets the ComfyUI folder the page starts with.
setlocal
cd /d "%~dp0"
title RulZ Workflow to Bucket Helper

set "PORT=7865"
if defined WF2BUCKET_PORT set "PORT=%WF2BUCKET_PORT%"

rem First start, or requirements.txt changed since the last install: run the setup first.
set "SETUP=0"
if not exist ".venv\Scripts\python.exe" set "SETUP=1"
fc /b requirements.txt ".venv\.wf2bucket-requirements" >nul 2>nul || set "SETUP=1"
if "%SETUP%"=="0" goto start
call setup.bat
if errorlevel 1 (
    pause
    exit /b 1
)

:start
rem Open the browser once the server answers, for up to 2 minutes. Not when a coding agent started the app to test it
rem (RULZ_BACKGROUND is 1, true, yes or on): then nothing opens by itself.
set "BG=0"
for %%v in (1 true yes on) do if /i "%RULZ_BACKGROUND%"=="%%v" set "BG=1"
if "%BG%"=="0" start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 120; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 'http://127.0.0.1:%PORT%/api/config' | Out-Null; Start-Process 'http://localhost:%PORT%/'; break } catch { Start-Sleep -Seconds 1 } }"

echo Open http://localhost:%PORT%  (close this window to stop the app)
".venv\Scripts\python.exe" -m wf2bucket serve --port %PORT%
if errorlevel 1 pause
endlocal
