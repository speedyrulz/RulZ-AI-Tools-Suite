@echo off
setlocal
cd /d "%~dp0"
rem RulZ LLM Trainer: venv, CUDA PyTorch, requirements, Liger kernels and llama.cpp's GGUF converter.
rem Usage: install.bat [torch index URL]   (default https://download.pytorch.org/whl/cu130)
set "LLAMA_SHA=d141011c25781519123be51019441cd710260cb2"
set "LLAMA_URL=https://github.com/ggml-org/llama.cpp"
where python >nul 2>nul
if errorlevel 1 goto :fail
if not exist "venv\Scripts\python.exe" python -m venv venv
if errorlevel 1 goto :fail
set "PY=venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip wheel
if errorlevel 1 goto :fail
rem PyTorch is a ~3 GB download: keep a CUDA build of 2.14+ that is already in the venv (an update or repair would
rem otherwise download it again). Passing an index URL always reinstalls it from there.
if not "%~1"=="" goto :install_torch
"%PY%" -c "import sys, torch; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if torch.version.cuda and v >= (2, 14) else 1)" >nul 2>nul
if errorlevel 1 goto :install_torch
echo A CUDA build of PyTorch 2.14+ is already installed; skipping the PyTorch download.
echo (Run install.bat with an index URL to reinstall it, e.g. install.bat https://download.pytorch.org/whl/cu130)
goto :requirements

:install_torch
set "TORCH_INDEX=%~1"
if "%TORCH_INDEX%"=="" set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
"%PY%" -m pip install --upgrade "torch>=2.14" --index-url %TORCH_INDEX%
if errorlevel 1 goto :fail

:requirements
rem liger-kernel asks for triton, and triton-windows provides it: install it on its own with --no-deps.
findstr /v /b /i /c:"liger-kernel" requirements.txt > "%TEMP%\rulzllm-requirements.txt"
"%PY%" -m pip install -r "%TEMP%\rulzllm-requirements.txt"
if errorlevel 1 goto :fail
"%PY%" -m pip install --no-deps liger-kernel==0.8.5
if errorlevel 1 goto :fail

rem llama.cpp: only its converter scripts and gguf-py are needed (shallow clone of the pinned commit).
where git >nul 2>nul
if errorlevel 1 goto :no_git
if exist "llama.cpp" if not exist "llama.cpp\.git" goto :llama_as_is
if not exist "llama.cpp\.git" (
    git init -q llama.cpp
    if errorlevel 1 goto :llama_fail
    git -C llama.cpp remote add origin %LLAMA_URL%
)
rem long paths and only the files the converter needs: the full tree has paths Windows cannot create
git -C llama.cpp config core.longpaths true
git -C llama.cpp sparse-checkout set --no-cone "/*.py" "/conversion/" "/gguf-py/" "/requirements/" "/requirements.txt"
if errorlevel 1 goto :llama_fail
set "HAVE="
for /f "delims=" %%h in ('git -C llama.cpp rev-parse HEAD 2^>nul') do set "HAVE=%%h"
if /i "%HAVE%"=="%LLAMA_SHA%" goto :llama_pip
git -C llama.cpp fetch --depth 1 origin %LLAMA_SHA%
if errorlevel 1 goto :llama_fail
git -C llama.cpp checkout -q FETCH_HEAD
if errorlevel 1 goto :llama_fail
goto :llama_pip

:llama_as_is
echo A llama.cpp folder is already here and is not a git checkout: leaving it as it is.

:llama_pip
"%PY%" -m pip install -e llama.cpp\gguf-py
if errorlevel 1 goto :gguf_pypi
goto :done

:no_git
echo git was not found, so llama.cpp was not downloaded. GGUF export needs a llama.cpp folder:
echo install git and run install.bat again, or choose a llama.cpp folder on the Settings page.
goto :gguf_pypi

:llama_fail
echo Could not download llama.cpp. GGUF export needs a llama.cpp folder: run install.bat again, or choose one on the
echo Settings page.

:gguf_pypi
"%PY%" -m pip install gguf
if errorlevel 1 goto :fail

:done
"%PY%" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
echo Install complete. Run run_webui.bat to start.
pause
exit /b 0
:fail
echo [ERROR] Installation failed. See the messages above.
pause
exit /b 1
