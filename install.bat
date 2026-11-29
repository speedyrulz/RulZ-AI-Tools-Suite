@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 goto :fail
if not exist "venv\Scripts\python.exe" python -m venv venv
if errorlevel 1 goto :fail
set PY=venv\Scripts\python.exe
"%PY%" -m pip install --upgrade pip wheel
if errorlevel 1 goto :fail
set "TORCH_INDEX=%~1"
if "%TORCH_INDEX%"=="" for /f "delims=" %%u in ('%PY% scripts\torch_index.py') do set "TORCH_INDEX=%%u"
if "%TORCH_INDEX%"=="" set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
"%PY%" -m pip install --upgrade "torch>=2.9" --index-url %TORCH_INDEX%
if errorlevel 1 goto :fail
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
