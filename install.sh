#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
if [ ! -x venv/bin/python ]; then python3 -m venv venv; fi
PY=venv/bin/python
"$PY" -m pip install --upgrade pip wheel
TORCH_INDEX="${1:-$("$PY" scripts/torch_index.py --default cu128)}"
"$PY" -m pip install --upgrade 'torch>=2.9' --index-url "$TORCH_INDEX"
"$PY" -m pip install -r requirements.txt
"$PY" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
echo 'Install complete. Run ./run_webui.sh to start.'
