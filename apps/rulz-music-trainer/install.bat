@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 goto :fail
rem asks for pip: a venv whose making was cut off holds a python without it, and is made again
"venv\Scripts\python.exe" -m pip --version >nul 2>nul
if errorlevel 1 python -m venv --clear venv
if errorlevel 1 goto :fail
set PY=venv\Scripts\python.exe
"%PY%" -m pip install --upgrade pip wheel
if errorlevel 1 goto :fail
rem PyTorch is a ~3 GB download: keep a CUDA build of 2.9+ that is already in the venv (an update or repair
rem would otherwise download it again). Passing an index URL always reinstalls it from there.
if not "%~1"=="" goto :install_torch
"%PY%" -c "import sys, torch, torchaudio; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if torch.version.cuda and v >= (2, 9) else 1)" >nul 2>nul
if errorlevel 1 goto :install_torch
echo A CUDA build of PyTorch 2.9+ is already installed; skipping the PyTorch download.
echo (Run install.bat with an index URL to reinstall it, e.g. install.bat https://download.pytorch.org/whl/cu130)
goto :requirements

:install_torch
set "TORCH_INDEX=%~1"
if "%TORCH_INDEX%"=="" for /f "delims=" %%u in ('%PY% scripts\torch_index.py') do set "TORCH_INDEX=%%u"
if "%TORCH_INDEX%"=="" set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
rem torchaudio comes from the same index: the beat tracker needs it, and a torchaudio from PyPI would replace CUDA torch
rem with an index URL, --force-reinstall: pip counts an installed 2.9.1+cu130 as newer than 2.9.1+cu126 and keeps it
set "FORCE="
if not "%~1"=="" set "FORCE=--force-reinstall"
"%PY%" -m pip install --upgrade %FORCE% "torch>=2.9" torchaudio --index-url %TORCH_INDEX%
if errorlevel 1 goto :fail

:requirements
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fail
"%PY%" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
echo Install complete. Run run_webui.bat to start.
pause
exit /b 0
:fail
echo [ERROR] Installation failed. See the messages above.
pause
exit /b 1
