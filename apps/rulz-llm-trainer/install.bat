@echo off
setlocal
cd /d "%~dp0"
rem RulZ LLM Trainer: venv, CUDA PyTorch, requirements, Liger kernels and llama.cpp's GGUF converter.
rem Usage: install.bat [torch index URL]   (default https://download.pytorch.org/whl/cu130)
rem Every step is checked with "if %errorlevel% neq 0" (a crash gives a negative code that "if errorlevel 1" misses).
set "LLAMA_SHA=d141011c25781519123be51019441cd710260cb2"
set "LLAMA_URL=https://github.com/ggml-org/llama.cpp"
set "PY=venv\Scripts\python.exe"
set "CLEAR="
if not exist "%PY%" goto :make_venv
"%PY%" -m pip --version >nul 2>nul
if %errorlevel% equ 0 goto :have_venv
rem an install that was interrupted: the folder is there, pip is not. Putting pip back keeps what is installed; only
rem when that fails is the venv made again from nothing.
echo The Python environment (venv) has no working pip: repairing it.
"%PY%" -m ensurepip --upgrade
if %errorlevel% equ 0 goto :have_venv
set "CLEAR=--clear"

:make_venv
where python >nul 2>nul
if %errorlevel% neq 0 goto :no_python
call python -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)"
if %errorlevel% neq 0 goto :no_python
call python -m venv %CLEAR% venv
if %errorlevel% neq 0 goto :fail

:have_venv
"%PY%" -m pip install --upgrade pip wheel setuptools
if %errorlevel% neq 0 goto :fail
rem PyTorch is a ~3 GB download: keep a CUDA build of 2.14+ that is already in the venv (an update or repair would
rem otherwise download it again). Passing an index URL always replaces torch with the build from that index.
if not "%~1"=="" goto :replace_torch
"%PY%" -c "import sys, torch; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if torch.version.cuda and v >= (2, 14) else 1)" >nul 2>nul
if %errorlevel% neq 0 goto :install_torch
echo A CUDA build of PyTorch 2.14+ is already installed; skipping the PyTorch download.
echo (Run install.bat with an index URL to switch it, e.g. install.bat https://download.pytorch.org/whl/cu130)
goto :requirements

:replace_torch
rem uninstall first: pip would keep an installed torch that already satisfies the version, whatever its CUDA build
"%PY%" -m pip uninstall -y torch
if %errorlevel% neq 0 goto :fail

:install_torch
set "TORCH_INDEX=%~1"
if "%TORCH_INDEX%"=="" set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
"%PY%" -m pip install --upgrade "torch>=2.14" --index-url "%TORCH_INDEX%"
if %errorlevel% neq 0 goto :fail

:requirements
rem liger-kernel asks for triton, and triton-windows provides it: install it on its own with --no-deps.
set "REQ=%TEMP%\rulzllm-requirements.txt"
if exist "%REQ%" del "%REQ%"
findstr /v /b /i /c:"liger-kernel" requirements.txt > "%REQ%"
if %errorlevel% neq 0 goto :fail
for %%F in ("%REQ%") do if %%~zF==0 goto :fail
"%PY%" -m pip install -r "%REQ%"
if %errorlevel% neq 0 goto :fail
"%PY%" -m pip install --no-deps liger-kernel==0.8.5
if %errorlevel% neq 0 goto :fail

rem llama.cpp: only its converter scripts and gguf-py are needed (shallow fetch of the pinned commit, sparse checkout).
rem The download goes to llama.cpp.new and replaces llama.cpp only once it is complete, so a failure leaves a llama.cpp
rem that already works alone.
if exist "llama.cpp" if not exist "llama.cpp\.git" goto :llama_as_is
set "HAVE_LLAMA="
if exist "llama.cpp\convert_lora_to_gguf.py" if exist "llama.cpp\convert_hf_to_gguf.py" set "HAVE_LLAMA=1"
where git >nul 2>nul
if %errorlevel% neq 0 goto :no_git
if not defined HAVE_LLAMA goto :llama_fresh
set "HAVE="
for /f "delims=" %%h in ('git -C llama.cpp rev-parse HEAD 2^>nul') do set "HAVE=%%h"
if /i not "%HAVE%"=="%LLAMA_SHA%" goto :llama_fresh
goto :llama_pip

:llama_fresh
rem always start from an empty folder, so a partial one from an earlier attempt is never reused
if exist "llama.cpp.new" rmdir /s /q llama.cpp.new
git init -q llama.cpp.new
if %errorlevel% neq 0 goto :llama_fail
git -C llama.cpp.new remote add origin %LLAMA_URL%
if %errorlevel% neq 0 goto :llama_fail
git -C llama.cpp.new config core.longpaths true
if %errorlevel% neq 0 goto :llama_fail
git -C llama.cpp.new config core.sparseCheckout true
if %errorlevel% neq 0 goto :llama_fail
rem the sparse list is written by hand (the sparse-checkout command needs Git 2.37)
> "llama.cpp.new\.git\info\sparse-checkout" (
    echo /*.py
    echo /conversion/
    echo /gguf-py/
    echo /requirements/
    echo /requirements.txt
)
if %errorlevel% neq 0 goto :llama_fail
git -C llama.cpp.new fetch --depth 1 origin %LLAMA_SHA%
if %errorlevel% neq 0 goto :llama_fail
git -C llama.cpp.new checkout -q FETCH_HEAD
if %errorlevel% neq 0 goto :llama_fail
if not exist "llama.cpp.new\convert_lora_to_gguf.py" goto :llama_fail
if not exist "llama.cpp.new\convert_hf_to_gguf.py" goto :llama_fail
rem swap: a folder that is in use cannot be renamed, and then the old one stays whole
if exist "llama.cpp.old" rmdir /s /q llama.cpp.old
if exist "llama.cpp" ren llama.cpp llama.cpp.old
if exist "llama.cpp" goto :llama_fail
ren llama.cpp.new llama.cpp
if exist "llama.cpp\convert_lora_to_gguf.py" goto :llama_swapped
if exist "llama.cpp.old" ren llama.cpp.old llama.cpp
goto :llama_fail

:llama_swapped
if exist "llama.cpp.old" rmdir /s /q llama.cpp.old
goto :llama_pip

:llama_as_is
echo A llama.cpp folder is already here and is not a git checkout: leaving it as it is.

:llama_pip
"%PY%" -m pip install -e llama.cpp\gguf-py
if %errorlevel% neq 0 goto :gguf_pypi
goto :done

:no_git
if not defined HAVE_LLAMA goto :no_git_no_llama
echo git was not found, so llama.cpp was not checked for an update: keeping the one that is here.
goto :llama_pip

:no_git_no_llama
echo git was not found, so llama.cpp was not downloaded. GGUF export needs a llama.cpp folder:
echo install git and run install.bat again, or choose a llama.cpp folder on the Settings page.
goto :gguf_pypi

:llama_fail
if exist "llama.cpp.new" rmdir /s /q llama.cpp.new
if not defined HAVE_LLAMA goto :no_llama
echo llama.cpp could not be updated: keeping the version that is here. Run install.bat again to update it.
goto :llama_pip

:no_llama
if exist "llama.cpp" rmdir /s /q llama.cpp
echo Could not download llama.cpp. GGUF export needs a llama.cpp folder: run install.bat again, or choose one on the
echo Settings page.

:gguf_pypi
"%PY%" -m pip install gguf
if %errorlevel% neq 0 goto :fail
rem pip also calls a gguf installed whose llama.cpp folder is gone: only an import shows that it works
"%PY%" -c "import gguf" >nul 2>nul
if %errorlevel% equ 0 goto :done
"%PY%" -m pip install --force-reinstall --no-deps gguf
if %errorlevel% neq 0 goto :fail

:done
echo The GGUF logits check runs llama.cpp's llama-perplexity.exe: LLM Suite's llama.cpp engine folder has it and is
echo found by itself. Without LLM Suite, choose a llama.cpp folder that has it on the Settings page
echo (export.llama_cpp_dir); GGUF export works without it, only the check reports it missing.
"%PY%" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
if %errorlevel% neq 0 goto :fail
echo Install complete. Run run_webui.bat to start.
pause
exit /b 0
:no_python
echo Python 3.12 or newer is needed, and the "python" command is missing or older. Install it from https://www.python.org
echo with "Add python.exe to PATH" ticked, then run install.bat again in a new window.
:fail
echo [ERROR] Installation failed. See the messages above.
pause
exit /b 1
