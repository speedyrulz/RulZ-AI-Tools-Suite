#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
# asks for pip: a venv whose making failed (no python3-venv package) holds a python without it, and is made again
if ! venv/bin/python -m pip --version >/dev/null 2>&1; then python3 -m venv --clear venv; fi
PY=venv/bin/python
"$PY" -m pip install --upgrade pip wheel
# PyTorch is a ~3 GB download: keep a CUDA build of 2.9+ that is already in the venv (an update or repair would
# otherwise download it again). Passing an index URL always reinstalls it from there.
if [ -z "${1:-}" ] && "$PY" -c "import sys, torch, torchaudio; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if torch.version.cuda and v >= (2, 9) else 1)" >/dev/null 2>&1; then
    echo 'A CUDA build of PyTorch 2.9+ is already installed; skipping the PyTorch download.'
    echo '(Run ./install.sh with an index URL to reinstall it, e.g. ./install.sh https://download.pytorch.org/whl/cu130)'
else
    TORCH_INDEX="${1:-$("$PY" scripts/torch_index.py --default cu128)}"
    # torchaudio from the same index: the beat tracker needs it, and one from PyPI would replace CUDA torch
    # with an index URL, --force-reinstall: pip counts an installed 2.9.1+cu130 as newer than 2.9.1+cu126 and keeps it
    "$PY" -m pip install --upgrade ${1:+--force-reinstall} 'torch>=2.9' torchaudio --index-url "$TORCH_INDEX"
fi
"$PY" -m pip install -r requirements.txt
"$PY" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
echo 'Install complete. Run ./run_webui.sh to start.'
