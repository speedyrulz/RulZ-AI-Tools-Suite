#!/usr/bin/env bash
# RulzTrainer installer for Linux (desktop or server). Creates ./venv, installs CUDA PyTorch and the requirements.
#   ./install.sh                                        # cu128 wheels (RTX 30/40/50 series, driver >= 570);
#                                                       # cu126 when the driver is older (scripts/torch_index.py)
#   ./install.sh https://download.pytorch.org/whl/cu130 # another PyTorch index
#   ./install.sh system                                 # keep the torch already installed in the active Python
#                                                       # (e.g. vast.ai / cloud images with /venv/main)
set -eo pipefail
cd "$(dirname "$0")"
TORCH_INDEX="${1:-}"
REINSTALL=()  # a named index: pip keeps an installed cu130 build over the same version's cu128 one ("already satisfied")
if [ -n "$TORCH_INDEX" ]; then REINSTALL=(--force-reinstall); fi
if [ -z "$TORCH_INDEX" ]; then  # a newer CUDA build than the driver runs installs but sees no GPU
    TORCH_INDEX="$(python3 scripts/torch_index.py --default cu128 || echo https://download.pytorch.org/whl/cu128)"
fi

if [ "$TORCH_INDEX" = "system" ]; then
    PY="$(command -v python3 || command -v python)"
    echo "Using the current Python: $PY ($("$PY" --version 2>&1))"
else
    if [ ! -x venv/bin/python ]; then
        echo "Creating virtual environment in ./venv ..."
        python3 -m venv venv
    fi
    PY=venv/bin/python
    "$PY" -m pip install --upgrade pip wheel
    echo "Installing PyTorch (CUDA) from $TORCH_INDEX ..."
    "$PY" -m pip install --upgrade ${REINSTALL[@]+"${REINSTALL[@]}"} "torch>=2.9" torchvision --index-url "$TORCH_INDEX"
fi

# uv installs the same packages several times faster than pip (it resolves quicker and downloads in parallel), and
# vast.ai's images ship it. It is only ever a shortcut: whatever it cannot do, pip does next, as before.
# RULZ_NO_UV=1 goes straight to pip.
UV=""
[ -z "${RULZ_NO_UV:-}" ] && UV="$(command -v uv || true)"
install_requirements() {  # install_requirements FILE
    if [ -n "$UV" ]; then
        "$UV" pip install --python "$PY" -r "$1" && return 0
        echo "[WARN] uv could not install $1; trying pip"
    fi
    "$PY" -m pip install -r "$1"
}

echo "Installing requirements ..."
if ! install_requirements requirements.txt; then
    echo "[WARN] Full install failed (usually the optional face/body packages: insightface needs a C++ compiler)."
    echo "       Installing the core requirements only; face/body similarity scoring will be unavailable."
    CORE_REQ="$(mktemp "${TMPDIR:-/tmp}/rulz-core-req.XXXXXX")"
    grep -v -E "^\s*(#|$)|insightface|onnxruntime|mediapipe" requirements.txt > "$CORE_REQ"
    install_requirements "$CORE_REQ"
    rm -f "$CORE_REQ"
fi

# insightface 1.0 and later ask for the CPU onnxruntime beside requirements.txt's onnxruntime-gpu: both write the same
# onnxruntime/ folder, the import then fails and face scoring is off. The GPU build is kept alone, after every install
# (each one brings the CPU build back), which also repairs an instance provisioned before this check.
echo "Checking onnxruntime ..."
if ! "$PY" scripts/fix_onnxruntime.py ${UV:+--uv "$UV"}; then
    echo "[WARN] onnxruntime is not set up right: face scoring may be off or run on the CPU (see the lines above)."
    echo "       Run this installer again when the package index can be reached."
fi

# comfy-kitchen: the INT8 attention kernel that sample_int8_attention uses for MiniMax-H3-Image samples. Optional and
# never fatal: without it the setting logs a warning and samples use normal attention. It does not depend on torch,
# so the image's torch stays as it is. RULZ_NO_COMFY_KITCHEN=1 skips it.
if [ -z "${RULZ_NO_COMFY_KITCHEN:-}" ]; then
    echo "Installing comfy-kitchen (optional: INT8 attention in MiniMax-H3-Image samples) ..."
    CK_SPEC="comfy-kitchen>=0.2.42,<0.3"
    if ! { [ -n "$UV" ] && "$UV" pip install --python "$PY" "$CK_SPEC"; } && ! "$PY" -m pip install "$CK_SPEC"; then
        echo "[WARN] comfy-kitchen could not be installed: sample_int8_attention will use normal attention."
    fi
fi

echo "Checking CUDA ..."
"$PY" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())"
echo "Install complete. Start the UI with ./run_webui.sh [port] [host]"
