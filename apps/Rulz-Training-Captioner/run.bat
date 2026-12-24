@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\pythonw.exe (
  echo First run: creating virtual environment...
  python -m venv .venv || goto :err
)
rem An install that was interrupted is finished here; without the packages the app would not open and not say why.
.venv\Scripts\python -c "import sys, importlib.util as u; sys.exit(not (u.find_spec('PySide6.QtWidgets') and u.find_spec('requests')))" >nul 2>nul
if errorlevel 1 (
  echo Installing the packages...
  .venv\Scripts\python -m pip install -r requirements.txt || goto :err
)
start "" .venv\Scripts\pythonw.exe main.py
exit /b 0
:err
echo Setup failed. Make sure Python 3.10+ is installed and on PATH, and that you are online.
pause
