#!/usr/bin/env bash
# RulZ Model Library - launcher for Ubuntu / WSL (and other Linux distros).
# Usage: ./start-linux.sh [--port 8785] [--no-browser]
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

# An environment that can still be used: its Python runs and is new enough, and it has the libraries or a pip that works.
USABLE="import sys, importlib.util as u, subprocess as s; sys.exit(sys.version_info < (3, 11) or not (u.find_spec('nicegui') or s.run([sys.executable, '-m', 'pip', '--version'], capture_output=True).returncode == 0))"

make_venv() {
    if ! new_enough "$PYTHON"; then
        echo "RulZ Model Library needs Python 3.11 or newer; $PYTHON is $("$PYTHON" -V 2>&1)."
        echo "Install a newer one (for example python3.12 and python3.12-venv) and start with:  PYTHON=python3.12 ./start-linux.sh"
        exit 1
    fi
    rm -rf "$VENV"
    echo "Creating virtual environment in $VENV ..."
    if ! "$PYTHON" -m venv "$VENV"; then
        echo
        echo "Could not create a virtual environment. On Ubuntu/WSL run:"
        echo "    sudo apt update && sudo apt install -y python3-venv"
        rm -rf "$VENV"
        exit 1
    fi
}

[ -x "$VENV/bin/python" ] || make_venv

# depcheck.py: the libraries are looked up, not imported (that takes most of a second, and the app does it again)
if ! "$VENV/bin/python" -m rulz_model_library.depcheck >/dev/null 2>&1; then
    if ! "$VENV/bin/python" -c "$USABLE" >/dev/null 2>&1; then
        echo "The environment in $VENV is not complete, or its Python is gone or too old: making a new one."
        make_venv
    fi
    echo "Installing dependencies ..."
    "$VENV/bin/python" -m pip install --upgrade pip >/dev/null || true
    if ! "$VENV/bin/python" -m pip install -r requirements.txt; then
        # offline with other versions than asked for: they may still work
        "$VENV/bin/python" -c "import nicegui" >/dev/null 2>&1 || exit 1
        echo "The dependencies could not be updated; starting with the installed ones."
    fi
fi

exec "$VENV/bin/python" -m rulz_model_library "$@"
