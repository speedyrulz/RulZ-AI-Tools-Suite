@echo off
"%~dp0posematch.exe" setup-models %*
set "SETUP_EXIT=%ERRORLEVEL%"
pause
exit /b %SETUP_EXIT%
