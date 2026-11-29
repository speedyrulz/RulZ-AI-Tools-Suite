#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -x venv/bin/python ]; then echo 'Run ./install.sh first.'; exit 1; fi
exec venv/bin/python webui.py --host "${2:-127.0.0.1}" --port "${1:-7870}" --open
