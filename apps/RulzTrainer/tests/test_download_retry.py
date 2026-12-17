"""download_url survives a bad connection: urllib and curl alternate over up to four attempts; only network trouble
is retried (a 404 and a local file error are not). A local HTTP server and a fake curl: no internet, no GPU."""
import errno
import shutil
import ssl
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import downloads  # noqa: E402

BODY = b"x" * 100_000


class Handler(BaseHTTPRequestHandler):
    hits: list = []
    flaky_left = 0

    def log_message(self, *a):
        pass

    def do_GET(self):
        mode = self.path.strip("/")
        type(self).hits.append(mode)
        if mode == "flaky" and type(self).flaky_left > 0:
            type(self).flaky_left -= 1
            mode = "503"
        if mode == "moved":  # as GitHub's release files answer
            self.send_response(302)
            self.send_header("Location", "/ok")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if mode in ("503", "404"):
            self.send_response(int(mode))
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY[:1000] if mode == "short" else BODY)


@pytest.fixture
def server():
    Handler.hits, Handler.flaky_left = [], 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(downloads, "RETRY_WAITS", (0.0, 0.0, 0.0))


def _ssl_eof(*a, **k):
    raise urllib.error.URLError(ssl.SSLEOFError(8, "EOF occurred in violation of protocol (_ssl.c:1000)"))


class FakeCurl:
    """subprocess.Popen standing in for curl: `script` gives each run's (exit code, http code, stderr, bytes written)."""
    script: list = []
    runs: list = []

    def __init__(self, argv, **kw):
        self.argv, self.kw = argv, kw
        type(self).runs.append(argv)
        code, http, err, data = type(self).script.pop(0)
        if data is not None:
            Path(argv[argv.index("-o") + 1]).write_bytes(data)
        self.returncode, self._out, self._err = code, http.encode(), err.encode()

    def communicate(self):
        return self._out, self._err

    def kill(self):
        pass

    def wait(self, timeout=None):
        return self.returncode


@pytest.fixture
def fake_curl(monkeypatch):
    FakeCurl.script, FakeCurl.runs = [], []
    monkeypatch.setattr(downloads.shutil, "which", lambda name: "/usr/bin/curl")
    monkeypatch.setattr(downloads.subprocess, "Popen", FakeCurl)
    return FakeCurl


def test_a_failed_attempt_is_tried_again_and_the_file_arrives(server, tmp_path):
    Handler.flaky_left = 2
    dest, seen = tmp_path / "m.bin", []
    downloads.download_url(f"{server}/flaky", dest, "m", lambda text, frac: seen.append(text))
    assert dest.read_bytes() == BODY and not (tmp_path / "m.bin.part").exists()
    assert any("attempt 2 of 4 (HTTP 503" in t for t in seen) and any("attempt 3 of 4" in t for t in seen)


def test_curl_fetches_what_urlopen_cannot(monkeypatch, fake_curl, tmp_path):
    """The field case: urlopen dies with an SSL EOF before any byte, curl gets the same file."""
    calls = []
    monkeypatch.setattr(downloads.urllib.request, "urlopen", lambda *a, **k: calls.append(1) or _ssl_eof())
    fake_curl.script = [(0, "200", "", BODY)]
    dest, seen = tmp_path / "m.bin", []
    downloads.download_url("https://example.invalid/m.bin", dest, "m", lambda text, frac: seen.append(text))
    assert dest.read_bytes() == BODY and not (tmp_path / "m.bin.part").exists()
    assert len(calls) == 1 and len(fake_curl.runs) == 1
    argv = fake_curl.runs[0]
    assert argv[:2] == ["/usr/bin/curl", "-q"] and argv[-2:] == ["--url", "https://example.invalid/m.bin"]
    assert "-k" not in argv and "--insecure" not in argv and "-w" in argv
    assert any("attempt 2 of 4" in t and "EOF" in t for t in seen)


def test_the_attempts_alternate_urllib_curl_urllib_curl(monkeypatch, fake_curl, tmp_path):
    order = []
    monkeypatch.setattr(downloads.urllib.request, "urlopen", lambda *a, **k: order.append("urllib") or _ssl_eof())

    class Recording(FakeCurl):
        def __init__(self, argv, **kw):
            order.append("curl")
            super().__init__(argv, **kw)

    monkeypatch.setattr(downloads.subprocess, "Popen", Recording)
    fake_curl.script = [(35, "000", "curl: (35) SSL connect error", None)] * 2
    with pytest.raises(OSError, match="m could not be downloaded after 4 attempts: "):
        downloads.download_url("https://example.invalid/m.bin", tmp_path / "m.bin", "m")
    assert order == ["urllib", "curl", "urllib", "curl"]


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is not installed")
def test_a_real_curl_run_against_the_local_server(monkeypatch, server, tmp_path):
    monkeypatch.setattr(downloads.urllib.request, "urlopen", _ssl_eof)  # attempt 1 fails, attempt 2 is the real curl
    dest = tmp_path / "m.bin"
    downloads.download_url(f"{server}/moved", dest, "m")
    assert dest.read_bytes() == BODY and not (tmp_path / "m.bin.part").exists() and Handler.hits == ["moved", "ok"]


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is not installed")
def test_a_real_curl_run_does_not_retry_a_404(monkeypatch, server, tmp_path):
    monkeypatch.setattr(downloads.urllib.request, "urlopen", _ssl_eof)
    with pytest.raises(OSError, match="HTTP 404"):
        downloads.download_url(f"{server}/404", tmp_path / "m.bin", "m")
    assert Handler.hits == ["404"] and not (tmp_path / "m.bin.part").exists()


def test_without_curl_urllib_is_tried_every_time(monkeypatch, tmp_path):
    monkeypatch.setattr(downloads.shutil, "which", lambda name: None)
    calls = []
    real = urllib.request.urlopen

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) < 3:
            return _ssl_eof()
        return real(*a, **k)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(downloads.urllib.request, "urlopen", flaky)
        downloads.download_url(f"http://127.0.0.1:{srv.server_address[1]}/ok", tmp_path / "m.bin", "m")
    finally:
        srv.shutdown()
    assert len(calls) == 3 and (tmp_path / "m.bin").read_bytes() == BODY


def test_a_404_is_tried_once(server, tmp_path):
    with pytest.raises(urllib.error.HTTPError) as got:
        downloads.download_url(f"{server}/404", tmp_path / "m.bin", "m")
    assert got.value.code == 404 and Handler.hits == ["404"]


def test_a_local_write_error_is_not_retried(monkeypatch, server, tmp_path):
    def full_disk(path, mode="r", *a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(downloads, "open", full_disk, raising=False)
    with pytest.raises(OSError) as got:
        downloads.download_url(f"{server}/ok", tmp_path / "m.bin", "m")
    assert got.value.errno == errno.ENOSPC and Handler.hits == ["ok"]


def test_a_curl_write_error_is_not_retried(monkeypatch, fake_curl, tmp_path):
    monkeypatch.setattr(downloads.urllib.request, "urlopen", _ssl_eof)
    fake_curl.script = [(23, "200", "curl: (23) Failure writing output to destination", b"half")] * 2
    with pytest.raises(OSError, match="Failure writing") as got:
        downloads.download_url("https://example.invalid/m.bin", tmp_path / "m.bin", "m")
    assert len(fake_curl.runs) == 1 and not (tmp_path / "m.bin.part").exists()
    assert "could not be downloaded after" not in str(got.value)


def test_every_attempt_failing_gives_one_readable_error_and_keeps_the_good_file(server, tmp_path):
    dest = tmp_path / "m.bin"
    dest.write_bytes(b"good")
    with pytest.raises(OSError) as got:
        downloads.download_url(f"{server}/503", dest, "the model", None)
    assert str(got.value).startswith("the model could not be downloaded after 4 attempts: ")
    assert "HTTP 503" in str(got.value) and len(str(got.value)) < 200
    assert len(Handler.hits) == 4 and dest.read_bytes() == b"good" and not (tmp_path / "m.bin.part").exists()


def test_a_short_curl_body_is_a_failed_attempt_and_leaves_no_part_file(monkeypatch, server, tmp_path):
    monkeypatch.setattr(downloads.urllib.request, "urlopen", _ssl_eof)
    FakeCurl.runs, FakeCurl.script = [], [(18, "200", "curl: (18) transfer closed with outstanding read data",
                                          b"x" * 10)] * 2
    monkeypatch.setattr(downloads.shutil, "which", lambda name: "/usr/bin/curl")
    monkeypatch.setattr(downloads.subprocess, "Popen", FakeCurl)
    dest = tmp_path / "m.bin"
    dest.write_bytes(b"good")
    with pytest.raises(OSError, match="curl exit 18"):
        downloads.download_url("https://example.invalid/m.bin", dest, "m")
    assert len(FakeCurl.runs) == 2 and dest.read_bytes() == b"good" and not (tmp_path / "m.bin.part").exists()


def test_curl_that_cannot_start_is_a_failed_attempt(monkeypatch, server, tmp_path):
    def broken(*a, **k):
        raise FileNotFoundError("curl vanished")

    monkeypatch.setattr(downloads.shutil, "which", lambda name: "/usr/bin/curl")
    monkeypatch.setattr(downloads.subprocess, "Popen", broken)
    Handler.flaky_left = 1  # attempt 1 (urllib) fails, attempt 2 (curl) cannot start, attempt 3 (urllib) works
    downloads.download_url(f"{server}/flaky", tmp_path / "m.bin", "m")
    assert (tmp_path / "m.bin").read_bytes() == BODY
