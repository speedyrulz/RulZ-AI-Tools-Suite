"""What the WebUI loads and does before its page answers. Nothing here is timed: the tests look at which modules are
loaded and at how often the garbage collector looked through everything."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
# main() itself, up to the arguments of ui.run (background_mode decides `show`): everything is loaded by then
START = """import gc, json, os, sys
full = []
gc.callbacks.append(lambda phase, info: phase == "start" and info["generation"] == 2 and full.append(1))
{before}
from rulzllm.webui import app
def loaded():
    print(json.dumps([len(full), gc.isenabled(), gc.get_freeze_count(), "numpy" in sys.modules, "torch" in sys.modules,
                      "nicegui" in sys.modules]), flush=True)
    os._exit(0)
app.background_mode = loaded
app.main(["--open", "--port", sys.argv[1]])
"""


def start(tmp_path, before=""):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    done = subprocess.run([sys.executable, "-c", START.format(before=before), str(port)], cwd=APP, capture_output=True,
                          text=True, timeout=120, env={**os.environ, "RULZLLM_APP_DIR": str(tmp_path)})
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def test_the_start_loads_no_numpy_and_sets_off_no_full_collection(tmp_path):
    full, collecting, frozen, numpy, torch, nicegui = start(tmp_path)
    assert nicegui and not torch
    assert not numpy  # only the logits check of an export needs it
    assert full == 0 and collecting and frozen > 50000


def test_a_collector_that_is_off_stays_off(tmp_path):
    _full, collecting, frozen, *_ = start(tmp_path, before="gc.disable()")
    assert not collecting and frozen < 5000


def test_the_logits_check_is_still_a_name_of_the_export_package():
    from rulzllm import export
    from rulzllm.export import logits, logits_check

    assert logits_check is export.logits_check is logits.logits_check
    assert all(getattr(export, name) for name in export.__all__)
    with pytest.raises(AttributeError, match="has no attribute 'nothing'"):
        export.nothing
