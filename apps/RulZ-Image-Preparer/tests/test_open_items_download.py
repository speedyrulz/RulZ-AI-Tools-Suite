"""The AI setup's model download: prompt Cancel, resume of a .part file, a bad finished file's .part deleted.
Runs against a small local HTTP server on 127.0.0.1 (never the internet). The server can honour Range, ignore it,
answer 416, stall, or drop the connection part-way."""
import http.server
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from PySide6.QtCore import QCoreApplication, QSettings
from PySide6.QtWidgets import QApplication

from rulz import config

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ui import ai_setup  # noqa: E402

app = QApplication.instance() or QApplication([])

DATA = bytes((i * 7 + i // 251) % 256 for i in range(600_000))


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        cfg = self.server.cfg
        cfg["requests"].append(self.headers.get("Range"))
        data = cfg["data"]
        rng = self.headers.get("Range")
        start = 0
        if rng and not cfg.get("ignore_range"):
            start = int(rng.split("=")[1].rstrip("-"))
            if cfg.get("always_416") or start >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        # drop: only the first connection(s) are cut after `drop_after` bytes
        if cfg.get("drops", 0) > 0:
            cfg["drops"] -= 1
            self.wfile.write(body[:cfg["drop_after"]])
            self.wfile.flush()
            self.close_connection = True
            return
        if cfg.get("stall_after") is not None:
            # only the first connection gets some bytes; a reconnect gets none (a real stall)
            self.wfile.write(body[:cfg["stall_after"]] if len(cfg["requests"]) == 1 else b"")
            self.wfile.flush()
            cfg["stalled"].set()
            cfg["release"].wait(30)
            self.close_connection = True
            return
        try:
            self.wfile.write(body)
        except OSError:
            pass


class _Server:
    def __init__(self, **cfg):
        self.cfg = {"data": DATA, "requests": [], "stalled": threading.Event(), "release": threading.Event(), **cfg}
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.daemon_threads = True
        self.httpd.cfg = self.cfg
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/model.bin"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.cfg["release"].set()
        self.httpd.shutdown()
        self.httpd.server_close()


def _wait_for(pred, seconds=15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        if pred():
            return True
        time.sleep(0.01)
    return False


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.dest = Path(self.dir.name) / "model.bin"
        self.part = self.dest.with_name("model.bin.part")
        self.srv = None
        # short timeouts so the stall paths run quickly
        self._saved = (getattr(ai_setup._Download, "SOCKET_TIMEOUT", 30), getattr(ai_setup._Download, "STALL_LIMIT", 30))
        ai_setup._Download.SOCKET_TIMEOUT, ai_setup._Download.STALL_LIMIT = 1, 4
        self.addCleanup(self._restore)

    def _restore(self):
        ai_setup._Download.SOCKET_TIMEOUT, ai_setup._Download.STALL_LIMIT = self._saved
        if self.srv:
            self.srv.close()

    def server(self, **cfg):
        self.srv = _Server(**cfg)
        return self.srv

    def download(self, check=None, size=None, wait=20):
        """Runs a _Download to its end; returns (error or None, progress list)."""
        size = len(DATA) if size is None else size
        check = check or (lambda p: p.stat().st_size == len(DATA) and p.read_bytes() == DATA)
        dl = ai_setup._Download([(self.srv.url, self.dest, size, check)])
        out = {"err": None, "done": False, "progress": []}
        dl.failed.connect(lambda m: out.update(err=m))
        dl.done.connect(lambda: out.update(done=True))
        dl.progress.connect(lambda g, t: out["progress"].append((g, t)))
        dl.start()
        self.assertTrue(_wait_for(lambda: out["err"] is not None or out["done"], wait), "download did not end")
        dl.wait()
        QCoreApplication.processEvents()
        return out

    # ---- resume -------------------------------------------------------------
    def test_fresh_download(self):
        self.server()
        out = self.download()
        self.assertTrue(out["done"], out["err"])
        self.assertEqual(self.dest.read_bytes(), DATA)
        self.assertFalse(self.part.exists())

    def test_resume_206_appends_and_counts_existing_bytes(self):
        self.server()
        self.part.write_bytes(DATA[:250_000])
        out = self.download()
        self.assertTrue(out["done"], out["err"])
        self.assertEqual(self.dest.read_bytes(), DATA)
        self.assertEqual(self.srv.cfg["requests"], ["bytes=250000-"])
        self.assertEqual(out["progress"][0], (250_000, len(DATA)))  # counts what the part already holds
        self.assertEqual(out["progress"][-1], (len(DATA), len(DATA)))
        got = [g for g, _ in out["progress"]]
        self.assertEqual(got, sorted(got))

    def test_server_ignores_range_starts_over(self):
        self.server(ignore_range=True)
        self.part.write_bytes(DATA[:250_000])
        out = self.download()
        self.assertTrue(out["done"], out["err"])
        self.assertEqual(self.dest.read_bytes(), DATA)

    def test_416_with_a_bad_part_starts_over(self):
        self.server(always_416=True)
        self.part.write_bytes(DATA[:250_000])
        out = self.download()
        self.assertTrue(out["done"], out["err"])
        self.assertEqual(self.dest.read_bytes(), DATA)
        self.assertEqual(self.srv.cfg["requests"], ["bytes=250000-", None])

    def test_complete_part_goes_to_the_check(self):
        self.server(always_416=True)
        self.part.write_bytes(DATA)
        out = self.download()
        self.assertTrue(out["done"], out["err"])
        self.assertEqual(self.dest.read_bytes(), DATA)

    def test_part_larger_than_expected_is_deleted_and_started_over(self):
        self.server()
        self.part.write_bytes(DATA + b"extra")
        out = self.download()
        self.assertTrue(out["done"], out["err"])
        self.assertEqual(self.dest.read_bytes(), DATA)
        self.assertEqual(self.srv.cfg["requests"], [None])

    def test_dropped_connection_is_resumed(self):
        self.server(drops=2, drop_after=100_000)
        out = self.download()
        self.assertTrue(out["done"], out["err"])
        self.assertEqual(self.dest.read_bytes(), DATA)
        self.assertEqual(self.srv.cfg["requests"], [None, "bytes=100000-", "bytes=200000-"])

    def test_stall_longer_than_the_limit_fails_and_keeps_the_part(self):
        self.server(stall_after=120_000)
        t = time.monotonic()
        out = self.download(wait=25)
        self.assertIsNotNone(out["err"])
        self.assertLess(time.monotonic() - t, 15)
        self.assertEqual(self.part.stat().st_size, 120_000)  # a later try resumes from here

    # ---- a bad finished file ------------------------------------------------
    def test_failed_check_deletes_the_part(self):
        self.server()
        out = self.download(check=lambda p: False)
        self.assertIn("didn't match", out["err"])
        self.assertFalse(self.part.exists())
        self.assertFalse(self.dest.exists())

    def test_retry_after_a_bad_file_downloads_everything_again(self):
        bad = bytes(len(DATA))
        self.server(data=bad)
        out = self.download(check=lambda p: p.read_bytes() == DATA)
        self.assertIsNotNone(out["err"])
        self.assertFalse(self.part.exists())
        self.srv.cfg["data"] = DATA
        self.srv.cfg["requests"].clear()
        out = self.download()
        self.assertTrue(out["done"], out["err"])
        self.assertEqual(self.srv.cfg["requests"], [None])

    # ---- cancel -------------------------------------------------------------
    def test_cancel_during_a_stall_returns_quickly(self):
        self.server(stall_after=50_000)
        ai_setup._Download.SOCKET_TIMEOUT, ai_setup._Download.STALL_LIMIT = 5, 30  # the real values

        class Dlg(ai_setup._SetupDialog):
            title = "t"
            intro = "i"
            model_label = "m"

            def steps(s):
                return []

            def packages_needed(s):
                return False

            def downloads(s):
                return [(srv.url, dest, len(DATA), lambda p: True)]

        srv, dest = self.srv, self.dest
        dlg = Dlg()
        dlg._download()
        self.assertTrue(self.srv.cfg["stalled"].wait(10))
        # Cancel once some bytes are on disk: pressed earlier, the download correctly stops before it writes any
        # (on a slow CI machine it hadn't yet), and there is no part to keep
        self.assertTrue(_wait_for(lambda: self.part.exists() and self.part.stat().st_size > 0, 10))
        dl = dlg._dl
        t = time.monotonic()
        dlg.reject()
        took = time.monotonic() - t
        self.assertLess(took, 2.5, f"reject() blocked the GUI for {took:.1f} s")
        # the thread ends by itself once its read times out, and the dialog shows no failure after closing
        self.assertTrue(dl.wait(8000))
        QCoreApplication.processEvents()
        self.assertFalse(dlg.status.text().startswith("Download failed"))
        self.assertTrue(_wait_for(lambda: dl not in ai_setup._orphans, 5))
        self.assertTrue(self.part.exists())  # kept for a later resume


if __name__ == "__main__":
    unittest.main()
