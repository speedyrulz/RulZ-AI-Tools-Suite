@echo off
rem RulZ Pose and Body Match - one-time download of the model files into the models folder (about 1.01 GB).
rem It lists each file with its source and size, shows the licence notes and asks before downloading.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo RulZ Pose and Body Match is not installed yet: run install.bat in this folder first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m posematch.modelfiles %*
set "SETUP_EXIT=%ERRORLEVEL%"
pause
exit /b %SETUP_EXIT%
