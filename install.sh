#!/usr/bin/env bash
# RulZ LLM Trainer: venv, CUDA PyTorch, requirements, Liger kernels and llama.cpp's GGUF converter.
# Usage: ./install.sh [torch index URL]   (default https://download.pytorch.org/whl/cu130)
set -eo pipefail
cd "$(dirname "$0")"
LLAMA_SHA=d141011c25781519123be51019441cd710260cb2
LLAMA_URL=https://github.com/ggml-org/llama.cpp
if [ ! -x venv/bin/python ]; then python3 -m venv venv; fi
PY=venv/bin/python
"$PY" -m pip install --upgrade pip wheel
# PyTorch is a ~3 GB download: keep a CUDA build of 2.14+ that is already in the venv (an update or repair would
# otherwise download it again). Passing an index URL always reinstalls it from there.
if [ -z "${1:-}" ] && "$PY" -c "import sys, torch; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if torch.version.cuda and v >= (2, 14) else 1)" >/dev/null 2>&1; then
    echo 'A CUDA build of PyTorch 2.14+ is already installed; skipping the PyTorch download.'
    echo '(Run ./install.sh with an index URL to reinstall it, e.g. ./install.sh https://download.pytorch.org/whl/cu130)'
else
    "$PY" -m pip install --upgrade 'torch>=2.14' --index-url "${1:-https://download.pytorch.org/whl/cu130}"
fi
# liger-kernel is installed on its own with --no-deps (it asks for triton; on Linux torch brings its own)
TMP_REQ="$(mktemp)"
grep -v -i '^liger-kernel' requirements.txt > "$TMP_REQ"
"$PY" -m pip install -r "$TMP_REQ"
rm -f "$TMP_REQ"
"$PY" -m pip install --no-deps liger-kernel==0.8.5

# llama.cpp: only its converter scripts and gguf-py are needed (shallow clone of the pinned commit).
llama_ok=0
if ! command -v git >/dev/null 2>&1; then
    echo 'git was not found, so llama.cpp was not downloaded. GGUF export needs a llama.cpp folder:'
    echo 'install git and run ./install.sh again, or choose a llama.cpp folder on the Settings page.'
elif [ -d llama.cpp ] && [ ! -d llama.cpp/.git ]; then
    echo 'A llama.cpp folder is already here and is not a git checkout: leaving it as it is.'
    llama_ok=1
else
    if [ ! -d llama.cpp/.git ]; then
        git init -q llama.cpp && git -C llama.cpp remote add origin "$LLAMA_URL"
    fi
    # long paths and only the files the converter needs
    git -C llama.cpp config core.longpaths true
    git -C llama.cpp sparse-checkout set --no-cone "/*.py" "/conversion/" "/gguf-py/" "/requirements/" "/requirements.txt"
    if [ "$(git -C llama.cpp rev-parse HEAD 2>/dev/null || true)" = "$LLAMA_SHA" ] \
        || { git -C llama.cpp fetch --depth 1 origin "$LLAMA_SHA" && git -C llama.cpp checkout -q FETCH_HEAD; }; then
        llama_ok=1
    else
        echo 'Could not download llama.cpp. GGUF export needs a llama.cpp folder: run ./install.sh again, or choose'
        echo 'one on the Settings page.'
    fi
fi
if [ "$llama_ok" = 1 ] && "$PY" -m pip install -e llama.cpp/gguf-py; then
    :
else
    "$PY" -m pip install gguf
fi
"$PY" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
echo 'Install complete. Run ./run_webui.sh to start.'
