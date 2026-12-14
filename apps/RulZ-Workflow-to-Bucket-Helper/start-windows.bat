@echo off
REM RulZ Workflow to Bucket Helper - Windows starter (double-click me)
REM   The app runs inside WSL, next to your ComfyUI: this window starts run.sh there and opens the page in your
REM   browser when the server answers. Close this window to stop the app.
REM   WF2BUCKET_DISTRO picks a WSL distro other than the default one.
setlocal
cd /d "%~dp0"
title RulZ Workflow to Bucket Helper

where wsl.exe >nul 2>nul || (echo WSL is not installed. This app runs inside WSL, next to ComfyUI. & pause & exit /b 1)

set "DISTRO="
if defined WF2BUCKET_DISTRO set "DISTRO=-d %WF2BUCKET_DISTRO%"
set "PORT=7865"
if defined WF2BUCKET_PORT set "PORT=%WF2BUCKET_PORT%"

rem Open the browser once the server answers (WSL forwards localhost), for up to 10 minutes: the first start
rem installs the requirements.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 600; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 'http://127.0.0.1:%PORT%/' | Out-Null; Start-Process 'http://localhost:%PORT%/'; break } catch { Start-Sleep -Seconds 1 } }"

rem "%~dp0." because a path that ends in a backslash would escape the closing quote.
wsl.exe %DISTRO% --cd "%~dp0." -e bash ./run.sh
if errorlevel 1 pause
endlocal
