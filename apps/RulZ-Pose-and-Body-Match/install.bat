@echo off
rem RulZ Pose and Body Match - install from source into .venv (run by the RulZ AI Tools Suite launcher, or double-click).
rem Downloads about 3 GB (CUDA PyTorch) plus the other packages. The model files come later, from "Setup models.bat".
setlocal
cd /d "%~dp0"
set "PY_BASE="
rem Python 3.12 to 3.14: onnxruntime-gpu has no Windows wheel for a newer one. When it has, raise the limit in the
rem two version checks below, in this list and in pyproject.toml.
for %%V in (3.12 3.13 3.14) do if not defined PY_BASE (
    where py >nul 2>nul && py -%%V -c "import sys" >nul 2>nul && set "PY_BASE=py -%%V"
)
if not defined PY_BASE (
    where python >nul 2>nul && python -c "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>nul && set "PY_BASE=python"
)
if not defined PY_BASE (
    echo [ERROR] Python 3.12, 3.13 or 3.14 was not found. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^), then run install.bat again.
    goto :fail
)
if not exist ".venv\Scripts\python.exe" goto :make_venv
rem A .venv made with a Python outside that range can never be completed: build it again.
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>nul && goto :check_pip
echo The Python in the .venv folder does not start or is not 3.12, 3.13 or 3.14; building .venv again ...
goto :make_venv
:check_pip
rem An install that was cut off can leave a .venv without a working pip: repair pip first, and only if
rem that fails build the .venv again (that also deletes a PyTorch that is in it).
".venv\Scripts\python.exe" -m pip --version >nul 2>nul && goto :have_venv
echo The .venv folder has no working pip; repairing it ...
".venv\Scripts\python.exe" -m ensurepip --upgrade --default-pip >nul 2>nul
".venv\Scripts\python.exe" -m pip --version >nul 2>nul && goto :have_venv
:make_venv
echo Creating the virtual environment in .venv ...
%PY_BASE% -m venv --clear .venv
if errorlevel 1 (
    echo [ERROR] The virtual environment could not be created.
    goto :fail
)
:have_venv
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] %PY% is missing. Delete the .venv folder and run install.bat again.
    goto :fail
)
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto :pipfail
rem CUDA PyTorch (about 3 GB). A CUDA build of 2.9 to 2.15 that is already in .venv is kept, so a repair does not download it again.
rem Not 2.16 or newer: it has no torch.jit.load, which the NLF engine needs.
rem Pass an index URL to force a reinstall, e.g. install.bat https://download.pytorch.org/whl/cu130
if not "%~1"=="" goto :install_torch
"%PY%" -c "import sys, torch, torchvision; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if torch.version.cuda and (2, 9) <= v < (2, 16) else 1)" >nul 2>nul
if not "%ERRORLEVEL%"=="0" goto :install_torch
echo A CUDA build of PyTorch is already installed; skipping the PyTorch download.
goto :requirements
:install_torch
set "TORCH_INDEX=%~1"
if "%TORCH_INDEX%"=="" set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
echo Installing CUDA PyTorch from %TORCH_INDEX% ^(about 3 GB, this takes a while^) ...
rem Plain --upgrade keeps a build of the same or a newer version, so a given index needs the forced form first.
if "%~1"=="" goto :torch_upgrade
"%PY%" -m pip install --upgrade --force-reinstall --no-deps "torch>=2.9,<2.16" "torchvision>=0.24" --index-url %TORCH_INDEX%
if errorlevel 1 goto :pipfail
:torch_upgrade
"%PY%" -m pip install --upgrade "torch>=2.9,<2.16" "torchvision>=0.24" --index-url %TORCH_INDEX%
if errorlevel 1 goto :pipfail
:requirements
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :pipfail
rem rtmlib without its own requirements: they would pull a CPU-only onnxruntime and a second OpenCV.
"%PY%" -m pip install --no-deps -r requirements-rtmw3d.txt
if errorlevel 1 goto :pipfail
"%PY%" -c "import torch, torchvision, cv2, onnxruntime, rtmlib, PySide6, PIL, pillow_heif, posematch; print('posematch', posematch.__version__, '| torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
if not "%ERRORLEVEL%"=="0" (
    echo [ERROR] The installed packages do not import. See the messages above.
    goto :fail
)
echo.
echo Install complete.
echo Next: run "Setup models.bat" once ^(about 1.01 GB, it shows the licence notes and asks first^), then "start-windows.bat".
if not "%POSEMATCH_NO_PAUSE%"=="1" pause
exit /b 0
:pipfail
echo [ERROR] A package could not be installed. Check the internet connection and the messages above, then run install.bat again.
:fail
echo.
echo [ERROR] Installation failed.
if not "%POSEMATCH_NO_PAUSE%"=="1" pause
exit /b 1
