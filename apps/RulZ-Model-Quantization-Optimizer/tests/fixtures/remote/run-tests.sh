#!/usr/bin/env bash
# Remote-runner tests only. MQO_PYTHON picks the Python (default: python).
set -euo pipefail
cd "$(dirname "$0")/../../.."
"${MQO_PYTHON:-python}" -m unittest discover -s tests -p 'test_sources.py' -v
"${MQO_PYTHON:-python}" -m unittest discover -s tests -p 'test_vast.py' -v
