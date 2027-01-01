@echo off
rem The command line of RulZ Video Upscaler. Start with: rulz-upscale --help
rem The app itself runs the program here, as plain Node. ELECTRON_RUN_AS_NODE ends with this file.
rem Without delayed expansion, a ! in a path or a text stays as it is.
setlocal DisableDelayedExpansion
set ELECTRON_RUN_AS_NODE=1
"%~dp0RulZ Video Upscaler.exe" "%~dp0resources\app.asar\out\main\cli.js" %*
exit /b %ERRORLEVEL%
