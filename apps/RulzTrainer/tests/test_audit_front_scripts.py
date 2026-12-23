"""Regression tests for the start-up and install scripts (audit 2026-12-22): rulz_tray.py's port check, install.sh,
scripts/vast/download_models.sh."""
import os
import shutil
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import rulz_tray  # noqa: E402

linux_only = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="a bash script")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_tray_never_asks_a_proxy_about_its_own_port(monkeypatch):
    class Proxy(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(502)
            self.end_headers()

        def log_message(self, *_a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setattr("urllib.request._opener", None)  # (urlopen keeps the proxies of its first call)
    try:
        assert rulz_tray.http_answers(rulz_tray.local_url(free_port(), rulz_tray.STATUS_PATH)) is False
    finally:
        srv.shutdown()
        srv.server_close()
        monkeypatch.setattr("urllib.request._opener", None)


def test_a_port_held_by_a_server_that_is_not_http_counts_as_in_use():
    with socket.socket() as lst:
        lst.bind(("127.0.0.1", 0))
        lst.listen()

        def serve():
            c, _ = lst.accept()
            with c:
                c.sendall(b"SSH-2.0-OpenSSH_9.6\r\n")
                c.recv(1000)

        threading.Thread(target=serve, daemon=True).start()
        assert rulz_tray.http_answers(rulz_tray.local_url(lst.getsockname()[1])) is True


def fake(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + text, encoding="utf-8")
    path.chmod(0o755)


@linux_only
def test_the_bucket_patterns_are_not_expanded_against_the_folder(tmp_path):
    log = tmp_path / "hf.log"
    fake(tmp_path / "bin" / "hf", f'printf "%s\\n" "$@" >> {log}\n')
    cwd = tmp_path / "ws" / "RulzTrainer"
    (cwd / "models").mkdir(parents=True)
    (cwd / "models" / "bucket_download.log").write_text("")  # (provision.sh writes it before the script runs)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "WORKSPACE": str(tmp_path / "ws"),
           "RULZ_MODEL_BUCKET": "a/b", "RULZ_MODEL_INCLUDE": "models/* vae/*"}
    env.pop("RULZ_MODEL_DIR", None)
    subprocess.run(["bash", str(ROOT / "scripts/vast/download_models.sh")], cwd=cwd, env=env, check=True, timeout=60,
                   capture_output=True)
    said = log.read_text().splitlines()
    assert [said[i + 1] for i, a in enumerate(said) if a == "--include"] == ["models/*", "vae/*"]


@linux_only
@pytest.mark.parametrize("args, forced", [(["https://example.invalid/whl/cu128"], True), ([], False)])
def test_a_named_torch_index_is_installed_over_another_build(tmp_path, args, forced):
    """pip keeps torch 2.9.1+cu130 when 2.9.1+cu128 is asked for with --upgrade alone ("already satisfied")."""
    log = tmp_path / "py.log"
    fake(tmp_path / "venv" / "bin" / "python", f'echo "$*" >> {log}\n')
    shutil.copy(ROOT / "install.sh", tmp_path)
    shutil.copytree(ROOT / "scripts", tmp_path / "scripts", ignore=shutil.ignore_patterns("vast", "__pycache__"))
    (tmp_path / "requirements.txt").write_text("")
    subprocess.run(["bash", "install.sh", *args], cwd=tmp_path, env={**os.environ, "RULZ_NO_UV": "1"}, check=True,
                   timeout=60, capture_output=True)
    torch = [ln for ln in log.read_text().splitlines() if "torch>=2.9" in ln]
    assert len(torch) == 1 and ("--force-reinstall" in torch[0]) is forced
