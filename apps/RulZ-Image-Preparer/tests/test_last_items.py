"""The last open items from 0.9.0: leftover side files behind links, kept file attributes, download resume
through a redirect (as the model host answers)."""
import http.server
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication  # noqa: E402

from rulz import imageio  # noqa: E402
from rulz.ui import ai_setup  # noqa: E402

app = QApplication.instance() or QApplication([])

OLD = time.time() - 2 * imageio.PART_MAX_AGE
PART = ".pic." + "a" * 32 + ".part"


class LinkTargetSweepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.out = self.tmp / "out"
        self.real = self.tmp / "real"
        self.out.mkdir()
        self.real.mkdir()

    def _fake_link(self, link: Path, target: Path):
        """This PC can't make symlinks: pretend `link` is one pointing at `target`."""
        islink, realpath = os.path.islink, os.path.realpath
        patches = [mock.patch.object(imageio.os.path, "islink", lambda p: Path(p) == link or islink(p)),
                   mock.patch.object(imageio.os.path, "realpath",
                                     lambda p, **k: str(target) if Path(p) == link else realpath(p, **k))]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_the_folder_behind_a_link_is_listed(self):
        link, target = self.out / "a.png", self.real / "a.png"
        self._fake_link(link, target)
        self.assertEqual(imageio.part_folders([link, self.out / "b.png"]), {self.out, self.real})

    def test_save_all_sweeps_the_folder_behind_a_link(self):
        from rulz.ui.workers import SaveAll

        link, target = self.out / "a.png", self.real / "a.png"
        target.write_bytes(b"old")
        left = self.real / PART  # left by a save through the link that was killed
        left.write_bytes(b"x")
        os.utime(left, (OLD, OLD))
        self._fake_link(link, target)
        swept = []
        with mock.patch.object(imageio, "remove_stale_parts", lambda f: swept.append(Path(f))):
            saver = SaveAll([(self.tmp / "missing.png", link, {}, None)], "balanced")
            saver.run()
        self.assertIn(self.real, swept)
        self.assertIn(self.out, swept)

    def test_real_symlink_target_folder_is_swept(self):
        link, target = self.out / "a.png", self.real / "a.png"
        target.write_bytes(b"old")
        try:
            os.symlink(target, link)
        except OSError:
            self.skipTest("this user can't make symlinks")
        left = self.real / PART
        left.write_bytes(b"x")
        os.utime(left, (OLD, OLD))
        for folder in imageio.part_folders([link]):
            imageio.remove_stale_parts(folder)
        self.assertFalse(left.exists())


class KeptAttributesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    @unittest.skipUnless(sys.platform == "win32", "Windows file attributes")
    def test_a_hidden_file_stays_hidden(self):
        import ctypes

        k = ctypes.windll.kernel32
        f = self.tmp / "a.png"
        f.write_bytes(b"old")
        k.SetFileAttributesW(str(f), 0x2)  # hidden
        imageio.write_atomic(f, b"new")
        self.assertEqual(f.read_bytes(), b"new")
        self.assertTrue(k.GetFileAttributesW(str(f)) & 0x2)
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["a.png"])  # no side file left

    def test_a_plain_file_stays_plain_and_a_new_one_is_written(self):
        f = self.tmp / "a.png"
        imageio.write_atomic(f, b"one")
        imageio.write_atomic(f, b"two")
        self.assertEqual(f.read_bytes(), b"two")
        if sys.platform == "win32":
            import ctypes

            self.assertFalse(ctypes.windll.kernel32.GetFileAttributesW(str(f)) & 0x2)

    @unittest.skipIf(sys.platform == "win32", "POSIX permissions")
    def test_permissions_are_kept(self):
        f = self.tmp / "a.png"
        f.write_bytes(b"old")
        os.chmod(f, 0o640)
        imageio.write_atomic(f, b"new")
        self.assertEqual(stat.S_IMODE(os.stat(f).st_mode), 0o640)


DATA = bytes(range(256)) * 400  # 102,400 bytes


class _Redirecting(http.server.BaseHTTPRequestHandler):
    """/model 302-redirects to /files/model (as the model host sends to its storage), which honours Range."""

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.server.log.append((self.path, self.headers.get("Range")))
        if self.path == "/model":
            self.send_response(302)
            self.send_header("Location", "/files/model")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        body = DATA[start:]
        self.send_response(206 if rng else 200)
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{len(DATA) - 1}/{len(DATA)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class RedirectResumeTests(unittest.TestCase):
    def test_resume_keeps_the_range_through_a_redirect(self):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Redirecting)
        srv.log = []
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        part = Path(tempfile.mkdtemp()) / "m.bin.part"
        part.write_bytes(DATA[:30_000])  # an earlier try got this far
        dl = ai_setup._Download([])
        dl._fetch(f"http://127.0.0.1:{srv.server_address[1]}/model", part, len(DATA), 0, len(DATA))
        self.assertEqual(part.read_bytes(), DATA)
        self.assertEqual(srv.log, [("/model", "bytes=30000-"), ("/files/model", "bytes=30000-")])


if __name__ == "__main__":
    unittest.main()
