@echo off
setlocal
cd /d "%~dp0"
echo ============================================
echo  RulZ AI Trainer installer
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH. Install Python 3.10 - 3.12 from python.org
    echo         and tick "Add python.exe to PATH" during setup.
    pause
    exit /b 1
)

for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo Using Python %PYVER%

if exist "venv\Scripts\python.exe" (
    echo venv already exists, reusing it.
) else (
    echo Creating virtual environment in .\venv ...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create the virtual environment.
        pause
        exit /b 1
    )
)

set PY=venv\Scripts\python.exe
set "TORCH_INDEX="
if not "%~1"=="" set "TORCH_INDEX=%~1"
set "REINSTALL="
if not "%~1"=="" set "REINSTALL=--force-reinstall"

echo.
echo Upgrading pip ...
"%PY%" -m pip install --upgrade pip wheel
if errorlevel 1 goto :fail

rem PyTorch is a ~3 GB download: keep a CUDA build of 2.9+ that is already in the venv (an update or repair
rem would otherwise download it again). Passing an index URL always reinstalls it from there.
if not "%~1"=="" goto :install_torch
"%PY%" -c "import sys, torch, torchvision; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if torch.version.cuda and v >= (2, 9) else 1)" >nul 2>nul
if errorlevel 1 goto :install_torch
echo.
echo A CUDA build of PyTorch 2.9+ is already installed; skipping the PyTorch download.
echo (Run install.bat with an index URL to reinstall it, e.g. install.bat https://download.pytorch.org/whl/cu130)
goto :requirements

:install_torch
rem No index URL given: the newest CUDA build (cu130, cu128 or cu126) the NVIDIA driver runs, since a newer one
rem installs but sees no GPU. scripts\torch_index.py reads nvidia-smi and warns when the driver is old.
if "%TORCH_INDEX%"=="" for /f "delims=" %%u in ('%PY% scripts\torch_index.py') do set "TORCH_INDEX=%%u"
if "%TORCH_INDEX%"=="" set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
echo.
echo Installing PyTorch (CUDA) from %TORCH_INDEX% ...
echo (Pass a different index URL as the first argument, e.g. install.bat https://download.pytorch.org/whl/cu128)
"%PY%" -m pip install --upgrade %REINSTALL% "torch>=2.9" torchvision --index-url %TORCH_INDEX%
if errorlevel 1 goto :fail

:requirements

echo.
echo Installing requirements ...
"%PY%" -m pip install -r requirements.txt
if not errorlevel 1 goto :onnxruntime
echo.
echo [WARN] Some optional packages failed to install (insightface needs a C++ compiler on some setups).
echo        Installing the core requirements only; face/body similarity scoring will be unavailable.
findstr /v /i "insightface onnxruntime mediapipe" requirements.txt > "%TEMP%\rulz-core-req.txt"
"%PY%" -m pip install -r "%TEMP%\rulz-core-req.txt"
if errorlevel 1 goto :fail

:onnxruntime
rem insightface 1.0 and later ask for the CPU onnxruntime beside requirements.txt's onnxruntime-gpu: both write the
rem same onnxruntime folder, the import then fails and face scoring is off. The GPU build is kept alone, after every
rem install (each one brings the CPU build back), which also repairs an install made before this check.
echo.
echo Checking onnxruntime ...
"%PY%" scripts\fix_onnxruntime.py
if errorlevel 1 echo [WARN] onnxruntime is not set up right: face scoring may be off or run on the CPU. See the lines above; run install.bat again when the package index can be reached.

:check_cuda
echo.
echo Checking CUDA ...
"%PY%" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"

echo.
echo ============================================
echo  Install complete. Run run_webui.bat to start.
echo ============================================
pause
exit /b 0

:fail
echo.
echo [ERROR] Installation failed. See the messages above.
pause
exit /b 1
