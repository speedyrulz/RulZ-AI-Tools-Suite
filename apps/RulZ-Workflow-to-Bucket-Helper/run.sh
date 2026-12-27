#!/usr/bin/env bash
# Starts RulZ Workflow to Bucket Helper on http://localhost:7865 on Linux (or inside WSL, if you prefer it there).
# On Windows, start-windows.bat runs the app instead.
#   run.sh           install what is missing, then start the server
#   run.sh --setup   only install
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${WF2BUCKET_VENV:-$HOME/.venvs/comfy-wf2bucket}"
PORT="${WF2BUCKET_PORT:-7865}"

# Written after an install that worked: the requirements that are in the environment.
STAMP="$VENV/.wf2bucket-requirements"

# An environment whose making was cut off can have Python but no pip: repair pip, and if that fails make it again
# (never delete a folder that WF2BUCKET_VENV names: it may hold more than this app).
if [ -x "$VENV/bin/python" ] && [ ! -e "$STAMP" ] && ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  echo "The Python environment has no working pip; repairing it ..."
  "$VENV/bin/python" -m ensurepip --upgrade --default-pip >/dev/null 2>&1 || true
  if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    if [ -n "${WF2BUCKET_VENV:-}" ]; then
      echo "The Python environment in $VENV has no pip and could not be repaired. Delete that folder, then start again." >&2
      exit 1
    fi
    rm -rf "$VENV"
  fi
fi

if [ ! -x "$VENV/bin/python" ]; then
  echo "Creating the Python environment in $VENV ..."
  mkdir -p "$(dirname "$VENV")"
  if ! python3 -m venv "$VENV"; then
    rm -rf "$VENV"
    echo "Could not create a Python environment. On Ubuntu, install the venv module first:" >&2
    echo "  sudo apt install python3-venv" >&2
    exit 1
  fi
fi

# Install the requirements again only when requirements.txt changed (huggingface_hub is kept current: the bucket
# APIs are new).
if ! cmp -s "$HERE/requirements.txt" "$STAMP"; then
  echo "Installing the requirements ..."
  "$VENV/bin/python" -m pip install -q --upgrade -r "$HERE/requirements.txt"
  cp "$HERE/requirements.txt" "$STAMP"
fi

if [ "${1:-}" = "--setup" ]; then
  echo "Setup done."
  exit 0
fi

cd "$HERE"
echo "Open http://localhost:$PORT  (close this window to stop the app)"
exec "$VENV/bin/python" -m uvicorn wf2bucket.app:app --host 127.0.0.1 --port "$PORT"
