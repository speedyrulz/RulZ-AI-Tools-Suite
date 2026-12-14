@echo off
REM RulZ Workflow to Bucket Helper - setup: creates the Python environment inside WSL and installs the requirements.
setlocal
cd /d "%~dp0"
where wsl.exe >nul 2>nul || (echo WSL is not installed. This app runs inside WSL, next to ComfyUI. & exit /b 1)
set "DISTRO="
if defined WF2BUCKET_DISTRO set "DISTRO=-d %WF2BUCKET_DISTRO%"
wsl.exe %DISTRO% --cd "%~dp0." -e bash ./run.sh --setup
exit /b %errorlevel%
