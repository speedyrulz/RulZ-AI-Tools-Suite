@echo off
rem The full path of the video, before the folder changes: a name alone means one in the folder you are in.
set "VIDEO="
if not "%~1"=="" set "VIDEO=%~f1"
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
rem Install the packages on the first run and again whenever requirements.txt changes.
fc /b requirements.txt .venv\requirements.installed >nul 2>&1 || (
  .venv\Scripts\python -m pip install -r requirements.txt && copy /y requirements.txt .venv\requirements.installed >nul
)
rem A name dropped here without quotes is split at a comma, semicolon or equals sign: pass the line on as it is.
if not "%~2"=="" goto raw
if defined VIDEO (start "" .venv\Scripts\pythonw.exe -m simplecut.app "%VIDEO%") else (start "" .venv\Scripts\pythonw.exe -m simplecut.app)
goto :eof
:raw
start "" .venv\Scripts\pythonw.exe -m simplecut.app %*
