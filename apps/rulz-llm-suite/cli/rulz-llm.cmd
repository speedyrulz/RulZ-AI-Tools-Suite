@echo off
where node >nul 2>nul || (echo Node.js is required and was not found on PATH. & exit /b 2)
node "%~dp0rulz-llm.mjs" %*
exit /b %ERRORLEVEL%
