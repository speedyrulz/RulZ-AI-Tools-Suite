#!/usr/bin/env bash
# RulZ LLM Trainer: venv, CUDA PyTorch, requirements, Liger kernels and llama.cpp's GGUF converter.
# Usage: ./install.sh [torch index URL]   (default https://download.pytorch.org/whl/cu130)
set -eo pipefail
cd "$(dirname "$0")"
LLAMA_SHA=d141011c25781519123be51019441cd710260cb2
LLAMA_URL=https://github.com/ggml-org/llama.cpp
fail() { echo "[ERROR] $*" >&2; exit 1; }
if [ ! -x venv/bin/python ]; then python3 -m venv venv; fi
PY=venv/bin/python
"$PY" -m pip install --upgrade pip wheel
# PyTorch is a ~3 GB download: keep a CUDA build of 2.14+ that is already in the venv (an update or repair would
# otherwise download it again). Passing an index URL always replaces torch with the build from that index.
if [ -z "${1:-}" ] && "$PY" -c "import sys, torch; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if torch.version.cuda and v >= (2, 14) else 1)" >/dev/null 2>&1; then
    echo 'A CUDA build of PyTorch 2.14+ is already installed; skipping the PyTorch download.'
    echo '(Run ./install.sh with an index URL to switch it, e.g. ./install.sh https://download.pytorch.org/whl/cu130)'
else
    if [ -n "${1:-}" ]; then
        # uninstall first: pip would keep an installed torch that already satisfies the version, whatever its CUDA build
        "$PY" -m pip uninstall -y torch || true
    fi
    "$PY" -m pip install --upgrade 'torch>=2.14' --index-url "${1:-https://download.pytorch.org/whl/cu130}"
fi
# liger-kernel is installed on its own with --no-deps (it asks for triton; on Linux torch brings its own)
TMP_REQ="$(mktemp)"
grep -v -i '^liger-kernel' requirements.txt > "$TMP_REQ" || true
[ -s "$TMP_REQ" ] || fail "could not read requirements.txt"
"$PY" -m pip install -r "$TMP_REQ"
rm -f "$TMP_REQ"
"$PY" -m pip install --no-deps liger-kernel==0.8.5

# llama.cpp: only its converter scripts and gguf-py are needed (shallow fetch of the pinned commit, sparse checkout).
# Every git step is checked by hand (inside an `if`, `set -e` does not stop a function), so any failure falls back
# to the PyPI gguf package and the partial folder is removed.
fetch_llama() {
    command -v git >/dev/null 2>&1 || {
        echo 'git was not found, so llama.cpp was not downloaded. GGUF export needs a llama.cpp folder:'
        echo 'install git and run ./install.sh again, or choose a llama.cpp folder on the Settings page.'
        return 1
    }
    if [ -d llama.cpp ] && [ ! -d llama.cpp/.git ]; then
        echo 'A llama.cpp folder is already here and is not a git checkout: leaving it as it is.'
        return 0
    fi
    if [ -d llama.cpp/.git ] && [ -f llama.cpp/convert_lora_to_gguf.py ] \
        && [ "$(git -C llama.cpp rev-parse HEAD 2>/dev/null || true)" = "$LLAMA_SHA" ]; then
        return 0
    fi
    rm -rf llama.cpp  # always start from an empty folder: a partial one from an earlier attempt is never reused
    git init -q llama.cpp || return 1
    git -C llama.cpp remote add origin "$LLAMA_URL" || return 1
    git -C llama.cpp config core.longpaths true || return 1
    git -C llama.cpp config core.sparseCheckout true || return 1
    # the sparse list is written by hand (the sparse-checkout command needs Git 2.37)
    mkdir -p llama.cpp/.git/info || return 1
    printf '%s\n' '/*.py' '/conversion/' '/gguf-py/' '/requirements/' '/requirements.txt' \
        > llama.cpp/.git/info/sparse-checkout || return 1
    git -C llama.cpp fetch --depth 1 origin "$LLAMA_SHA" || return 1
    git -C llama.cpp checkout -q FETCH_HEAD || return 1
    [ -f llama.cpp/convert_lora_to_gguf.py ] && [ -f llama.cpp/convert_hf_to_gguf.py ] || return 1
    return 0
}
llama_ok=0
if fetch_llama; then
    llama_ok=1
else
    echo 'Could not set up llama.cpp: GGUF export needs a llama.cpp folder (run ./install.sh again, or choose one on the'
    echo 'Settings page).'
    if [ -d llama.cpp/.git ]; then rm -rf llama.cpp; fi  # the partial clone is not picked up
fi
if [ "$llama_ok" = 1 ] && "$PY" -m pip install -e llama.cpp/gguf-py; then
    :
else
    "$PY" -m pip install gguf
fi
"$PY" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())" \
    || fail "torch cannot be imported"
echo 'Install complete. Run ./run_webui.sh to start.'
