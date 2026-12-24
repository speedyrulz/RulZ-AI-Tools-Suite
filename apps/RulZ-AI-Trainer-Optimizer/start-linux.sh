#!/usr/bin/env bash
# RulZ AI Trainer Optimizer - launcher for Ubuntu / WSL (and other Linux distros).
# Usage: ./start-linux.sh [--port 8775] [--no-browser]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

# Separate venv from Windows (.venv) so the same folder can be used from both Windows and WSL.
VENV=".venv-linux"

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "python3 not found. Install it with:  sudo apt update && sudo apt install -y python3 python3-venv"
    exit 1
fi

# NiceGUI 4 needs Python 3.11 or newer.
new_enough() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 11))' >/dev/null 2>&1; }

if ! { [ -x "$VENV/bin/python" ] && new_enough "$VENV/bin/python"; }; then
    if ! new_enough "$PYTHON"; then
        echo "Python 3.11 or newer is needed; $PYTHON is $("$PYTHON" -V 2>&1)."
        echo "Install a newer one (for example python3.12 and python3.12-venv) and start with:  PYTHON=python3.12 ./start-linux.sh"
        exit 1
    fi
    rm -rf "$VENV"  # nothing yet, or one made with an older Python
    echo "Creating virtual environment in $VENV ..."
    if ! "$PYTHON" -m venv "$VENV"; then
        echo
        echo "Could not create a virtual environment. On Ubuntu/WSL run:"
        echo "    sudo apt update && sudo apt install -y python3-venv"
        rm -rf "$VENV"
        exit 1
    fi
fi

if ! "$VENV/bin/python" -m rulz_optimizer.depcheck >/dev/null 2>&1; then
    echo "Installing dependencies ..."
    # a first start that was interrupted can leave an environment without pip
    if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
        "$VENV/bin/python" -m ensurepip --upgrade >/dev/null 2>&1 || true
    fi
    "$VENV/bin/python" -m pip install --upgrade pip >/dev/null || true
    if ! "$VENV/bin/python" -m pip install -r requirements.txt; then
        # offline with older libraries: they may still work
        "$VENV/bin/python" -c "import nicegui, yaml, PIL" >/dev/null 2>&1 || {
            echo "Dependency install failed. If this keeps happening, delete the $VENV folder and start again."
            exit 1
        }
        echo "The dependencies could not be updated; starting with the installed ones."
    fi
fi

exec "$VENV/bin/python" -m rulz_optimizer "$@"
