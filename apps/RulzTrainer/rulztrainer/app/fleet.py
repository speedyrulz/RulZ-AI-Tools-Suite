"""rulz_fleet.py's Fleet (the vast.ai instances this computer looks after): one object for the whole process, made on
first use. webui.fleet is this module's fleet(); webui._FLEET reads and writes HOLDER.fleet (webui.forward_names), so
a test that resets it starts a new one."""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]  # apps/RulzTrainer
HOLDER = SimpleNamespace(fleet=None)
_LOCK = threading.Lock()


def fleet():
    """rulz_fleet.py's Fleet for this WebUI: one for the whole process, as it holds the lock of the one that looks."""
    with _LOCK:
        if HOLDER.fleet is None:
            vast = str(ROOT / "scripts" / "vast")
            if vast not in sys.path:
                sys.path.insert(0, vast)
            import rulz_fleet

            HOLDER.fleet = rulz_fleet.Fleet()
        return HOLDER.fleet
