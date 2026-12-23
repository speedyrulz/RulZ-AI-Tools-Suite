"""Temporary: times on the Windows runner. Removed before the merge."""
import socket
import sys
import time
import warnings
from pathlib import Path

import pytest

from rulz_comfy_launcher import startup, winlaunch


@pytest.mark.skipif(sys.platform != "win32", reason="Windows")
def test_measure(monkeypatch, tmp_path):
    out = []

    def timed(name, call):
        t = time.perf_counter()
        result = call()
        out.append(f"{name}={(time.perf_counter() - t) * 1000:.0f}ms({result})")

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    for _ in range(3):
        timed("port-old", lambda: winlaunch.port_in_use("127.0.0.1", free, 2.0))
        timed("port-new", lambda: winlaunch.port_in_use("127.0.0.1", free))
    with socket.create_server(("127.0.0.1", 0)) as server:
        timed("port-busy", lambda: winlaunch.port_in_use("127.0.0.1", server.getsockname()[1]))
    monkeypatch.setattr(startup, "startup_folder", lambda: tmp_path / "Startup")
    monkeypatch.setattr(startup, "_last_read", None)
    config = Path(r"C:\Data\second.json")
    startup.create_shortcut(config, Path(r"C:\x\config.json"))
    for name in ("read-1", "read-2", "read-3"):
        timed(name, lambda: startup.shortcut_state(config, Path(r"C:\x\config.json")))
    startup._last_read = None
    timed("read-uncached", lambda: startup.shortcut_state(config, Path(r"C:\x\config.json")))
    startup.create_shortcut(config, Path(r"C:\x\config.json"))
    timed("read-after-rewrite", lambda: startup.shortcut_state(config, Path(r"C:\x\config.json")))
    warnings.warn("MEASURED " + " ".join(out))
