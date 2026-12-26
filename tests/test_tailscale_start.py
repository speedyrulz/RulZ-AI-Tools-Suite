"""`--tailscale` reads the tailscale CLI's answers as UTF-8, whatever the Windows code page is: the JSON holds the names
of the tailnet's people and devices, and a byte the code page does not define left subprocess without any output."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402


def _windows_run(answers):
    """subprocess.run as it decodes on a Windows PC with the code page cp1252: where a byte cannot be decoded the
    reader thread dies and the output is None."""
    def run(argv, *, capture_output=False, text=None, encoding=None, errors=None, timeout=None, check=False, **kw):
        def read(data: bytes):
            if not (text or encoding or errors):
                return data
            try:
                return data.decode(encoding or "cp1252", errors or "strict")
            except UnicodeDecodeError:
                return None
        code, out, err = answers[argv[1]]
        return SimpleNamespace(returncode=code, stdout=read(out), stderr=read(err))
    return run


@pytest.mark.parametrize("name", ["Ákos", "Łukasz", "José", "Anna"])
def test_a_name_in_the_tailnet_does_not_stop_the_start(monkeypatch, name):
    state = {"BackendState": "Running", "Self": {"DNSName": "mypc.tail1234.ts.net."},
             "User": {"1": {"DisplayName": name}}}
    monkeypatch.setattr(webui, "_tailscale_exe", lambda: "tailscale")
    monkeypatch.setattr(subprocess, "run", _windows_run({
        "status": (0, json.dumps(state, ensure_ascii=False).encode("utf-8"), b""),
        "serve": (0, f"Serve started, {name}".encode("utf-8"), b"")}))
    assert webui.tailscale_serve(7870) == "https://mypc.tail1234.ts.net:7870"


def test_a_failed_serve_says_why_in_any_language(monkeypatch):
    state = {"BackendState": "Running", "Self": {"DNSName": "mypc.tail1234.ts.net."}}
    monkeypatch.setattr(webui, "_tailscale_exe", lambda: "tailscale")
    failed = (1, b"", "no certificate for Ákos".encode("utf-8"))
    monkeypatch.setattr(subprocess, "run", _windows_run({"status": (0, json.dumps(state).encode(), b""),
                                                         "serve": failed}))
    with pytest.raises(RuntimeError, match="no certificate for Ákos"):
        webui.tailscale_serve(7870)
