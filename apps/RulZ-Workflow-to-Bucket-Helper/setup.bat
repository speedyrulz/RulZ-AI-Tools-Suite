@echo off
REM RulZ Workflow to Bucket Helper - setup: creates the Python environment (.venv in this folder) and installs the
REM requirements. start-windows.bat runs it too, on the first start and whenever requirements.txt changes.
setlocal
cd /d "%~dp0"
set "VENV=.venv"
set "STAMP=%VENV%\.wf2bucket-requirements"

if not exist "%VENV%\Scripts\python.exe" goto make_venv
rem An environment whose making was cut off can have Python but no pip: repair pip, and if that fails make it again.
"%VENV%\Scripts\python.exe" -m pip --version >nul 2>nul && goto have_venv
echo The Python environment has no working pip; repairing it ...
"%VENV%\Scripts\python.exe" -m ensurepip --upgrade --default-pip >nul 2>nul
"%VENV%\Scripts\python.exe" -m pip --version >nul 2>nul && goto have_venv
rmdir /s /q "%VENV%"

:make_venv
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^).
    exit /b 1
)
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 (
    echo This app needs Python 3.10 or newer. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^).
    exit /b 1
)
echo Creating the Python environment in %VENV% ...
%PY% -m venv "%VENV%"
if errorlevel 1 (
    echo Could not create the Python environment.
    exit /b 1
)

:have_venv
rem Install again only when requirements.txt changed since the last install (huggingface_hub is kept current: the
rem bucket APIs are new).
fc /b requirements.txt "%STAMP%" >nul 2>nul && goto done
echo Installing the requirements ...
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check --upgrade -r requirements.txt
if errorlevel 1 (
    echo Installing the requirements failed.
    exit /b 1
)
copy /y requirements.txt "%STAMP%" >nul

:done
echo Setup done.
exit /b 0
