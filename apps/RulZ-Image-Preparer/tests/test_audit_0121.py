"""Regression tests for the bugs fixed in 0.12.1. Offscreen; settings go to a temporary file, never the registry."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QProgressDialog

from rulz import ai_jpeg, ai_mask, batch, config, imageio, jobs

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ui import ai_setup, auto_crop, main_window, theme  # noqa: E402
from rulz.ui.auto_crop import SETTINGS_KEY, AutoCropDialog  # noqa: E402
from rulz.ui.workers import ImageItem  # noqa: E402

app = QApplication.instance() or QApplication([])
auto_crop.ensure_crop_ready = lambda _parent: True  # SAM is not set up here: the tests put their own search in its place
theme.apply(app)
G = {"color": 0, "jpeg": 0, "detail": 0}
APP = Path(__file__).resolve().parent.parent


def tearDownModule():
    import shiboken6
    from PySide6.QtCore import QCoreApplication

    auto_crop.finish_searches()
    for w in QApplication.topLevelWidgets():
        if shiboken6.isValid(w):
            shiboken6.delete(w)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _wait(cond, timeout=20.0):
    end = time.time() + timeout
    while not cond():
        if time.time() > end:
            raise TimeoutError
        app.processEvents()
        time.sleep(0.005)


def _bytes(b: bytes) -> np.ndarray:
    return np.frombuffer(b, np.uint8)


def _tiff(px: np.ndarray, photometric=2, planar=1, extra=None, big=False, orientation=None, fmt=1) -> np.ndarray:
    """A plain uncompressed little-endian TIFF or BigTIFF of px (h, w[, channels]), written by hand."""
    h, w = px.shape[:2]
    n = 1 if px.ndim == 2 else px.shape[2]
    planes = [px] if planar == 1 else [px[..., c] for c in range(n)]
    body = [p.tobytes() for p in planes]
    head, off, cell = (16, "Q", 8) if big else (8, "I", 4)
    out = bytearray(head)
    at = []
    for b in body:
        at.append(len(out))
        out += b + b"\0" * (len(b) % 2)

    def value(kind, vals):
        raw = struct.pack("<" + {3: "H", 4: "I"}[kind] * len(vals), *vals)
        if len(raw) <= cell:
            return raw.ljust(cell, b"\0")
        pos = len(out)
        out.extend(raw)
        return struct.pack("<" + off, pos)

    tags = [(256, 3, [w]), (257, 3, [h]), (258, 3, [px.dtype.itemsize * 8] * n), (259, 3, [1]),
            (262, 3, [photometric]), (273, 4, at), (277, 3, [n]), (278, 3, [h]),
            (279, 4, [len(b) for b in body]), (284, 3, [planar]), (339, 3, [fmt] * n)]
    if orientation:
        tags.append((274, 3, [orientation]))
    if extra is not None:
        tags.append((338, 3, [extra]))
    entries = [struct.pack("<HH" + off, t, k, len(v)) + value(k, v) for t, k, v in sorted(tags)]
    ifd = len(out)
    out += struct.pack("<" + ("Q" if big else "H"), len(entries)) + b"".join(entries) + bytes(cell)
    out[:head] = struct.pack("<2sHHHQ", b"II", 43, 8, 0, ifd) if big else struct.pack("<2sHI", b"II", 42, ifd)
    return _bytes(bytes(out))


class PictureFormats(unittest.TestCase):
    def test_a_bmp_with_no_alpha_mask_is_not_see_through(self):
        px = np.zeros((4, 6, 4), np.uint8)
        px[..., :3] = (50, 100, 200)  # B, G, R; the fourth byte is unused and 0
        for size in (40, 52):
            masks = struct.pack("<III", 0xFF0000, 0xFF00, 0xFF)
            dib = struct.pack("<IiiHHIIiiII", size, 6, 4, 1, 32, 3, px.nbytes, 0, 0, 0, 0) + masks
            data = b"BM" + struct.pack("<IHHI", 14 + len(dib) + px.nbytes, 0, 0, 14 + len(dib)) + dib + px.tobytes()
            img = imageio.decode(_bytes(data), "a.bmp")
            self.assertEqual(img.shape, (4, 6, 3), size)
            self.assertEqual(img[0, 0].tolist(), [50, 100, 200])
            self.assertTrue(img.flags["C_CONTIGUOUS"])

    def test_a_bmp_with_real_alpha_keeps_it(self):
        px = np.full((4, 6, 4), 77, np.uint8)
        ok, buf = cv2.imencode(".bmp", px)
        img = imageio.decode(buf, "a.bmp")
        if img.shape[2] == 4:  # (an OpenCV that writes alpha)
            self.assertEqual(int(img[0, 0, 3]), 77)

    def test_16_bit_tiff_stored_per_channel_is_refused_not_scrambled(self):
        rgb = np.random.default_rng(0).integers(0, 65535, (8, 10, 3), dtype=np.uint16)
        self.assertTrue(np.array_equal(imageio.decode(_tiff(rgb), "a.tif"), rgb[..., ::-1]))
        for big in (False, True):
            with self.assertRaises(ValueError):
                imageio.decode(_tiff(rgb, planar=2, big=big), "a.tif")
        rgb8 = (rgb >> 8).astype(np.uint8)
        self.assertTrue(np.array_equal(imageio.decode(_tiff(rgb8, planar=2), "a.tif"), rgb8[..., ::-1]))

    def test_bigtiff_with_straight_alpha_keeps_its_colors(self):
        px = np.full((8, 10, 4), (200, 100, 50, 128), np.uint8)
        for big in (False, True):
            got = imageio.decode(_tiff(px, extra=2, big=big), "a.tif")[0, 0]
            self.assertLessEqual(int(np.abs(got.astype(int) - (50, 100, 200, 128)).max()), 1, (big, got))

    def test_a_turned_bigtiff_comes_upright_like_a_tiff(self):
        px = np.random.default_rng(1).integers(0, 255, (8, 10, 3), dtype=np.uint8)
        for o in (3, 6, 8):
            a, b = (_tiff(px, orientation=o, big=big) for big in (False, True))
            self.assertTrue(np.array_equal(imageio.decode(a, "a"), imageio.decode(b, "b")), o)
            self.assertFalse(imageio.can_copy_unchanged(b))

    def test_damaged_bigtiff_header_is_no_error(self):
        for tail in (b"\xff" * 8, struct.pack("<Q", 16) + b"\xff" * 40, b""):
            self.assertIsNone(imageio._ifd_value(b"II" + struct.pack("<HHH", 43, 8, 0) + tail, 0, 60, 0x0112))

    def test_white_is_zero_16_bit_tiff_is_no_negative(self):
        px = np.random.default_rng(2).integers(0, 65535, (8, 10), dtype=np.uint16)
        for o in (None, 6):
            black = imageio.decode(_tiff(px, photometric=1, orientation=o), "a.tif")
            white = imageio.decode(_tiff(65535 - px, photometric=0, orientation=o), "a.tif")
            self.assertTrue(np.array_equal(black, white), o)

    def test_other_whole_number_pixels_are_refused_not_saved_black(self):
        for dtype, fmt in ((np.int16, 2), (np.int32, 2), (np.uint32, 1)):
            with self.assertRaises(ValueError):
                imageio.decode(_tiff(np.full((8, 10), 900, dtype), photometric=1, fmt=fmt), "a.tif")
        f = np.full((8, 10), 0.5, np.float32)
        self.assertEqual(imageio.decode(_tiff(f, photometric=1, fmt=3), "a.tif").dtype, np.float32)

    @staticmethod
    def _gray_png(rows: bytes, w, h, bits, shade) -> np.ndarray:
        def chunk(kind, b):
            return struct.pack(">I", len(b)) + kind + b + struct.pack(">I", zlib.crc32(kind + b))

        return _bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bits, 0, 0, 0, 0))
                      + chunk(b"tRNS", struct.pack(">H", shade)) + chunk(b"IDAT", zlib.compress(rows))
                      + chunk(b"IEND", b""))

    def test_a_see_through_shade_of_a_gray_png_is_kept(self):
        cases = ((8, bytes([0, 7, 9]), 7, 9, 255), (16, b"\0" + struct.pack(">HH", 700, 900), 700, 900, 65535),
                 (4, bytes([0, 0x3A]), 3, 170, 255), (1, bytes([0, 0b01000000]), 0, 255, 255))
        for bits, row, shade, other, full in cases:
            img = imageio.decode(self._gray_png(row, 2, 1, bits, shade), "a.png")
            self.assertEqual(img.shape, (1, 2, 4), bits)
            self.assertEqual(img[0, :, 3].tolist(), [0, full], bits)
            self.assertEqual(img[0, 1, :3].tolist(), [other] * 3, bits)
        self.assertEqual(imageio.decode(self._gray_png(cases[0][1], 2, 1, 8, 200), "a.png").ndim, 2)  # not used


class _Window(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        config.settings().clear()  # (in a full run, the last test module's temporary file)
        for i in range(3):
            cv2.imwrite(str(self.dir / f"p{i}.png"), np.random.default_rng(i).integers(0, 255, (90, 60, 3), np.uint8))
        self.out = self.dir / "out"
        self.out.mkdir()

    def window(self):
        w = main_window.MainWindow()
        self.addCleanup(w.close)
        w.show()
        w.add_paths(sorted(self.dir.glob("*.png")))
        _wait(lambda: all(it.thumb is not None for it in w.items))
        return w


class SavingAgain(_Window):
    def test_a_second_save_waits_for_the_cancelled_one(self):
        w = self.window()
        gate, real, started = threading.Event(), batch.save_one, []
        self.addCleanup(gate.set)
        start = main_window.SaveAll.start

        def slow(*a, **k):
            gate.wait(20)
            return real(*a, **k)

        def noted(saver):
            started.append(saver)
            start(saver)

        with mock.patch.object(batch, "save_one", slow), mock.patch.object(main_window.SaveAll, "start", noted), \
                mock.patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.out)), \
                mock.patch.object(QMessageBox, "exec", lambda box: 0), \
                mock.patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            w._save_all()
            w.findChildren(QProgressDialog)[0].canceled.emit()
            w._save_all()
            self.assertEqual(len(started), 1)
            self.assertIn("still finishing", w.statusBar().currentMessage())
            gate.set()
            _wait(lambda: w._saver is None)
            self.assertTrue(started[0].isFinished())
            w._save_all()  # and now it works again
            self.assertEqual(len(started), 2)
            _wait(lambda: w._saver is None)
        self.assertEqual(len(list(self.out.glob("*.png"))), 3)


class DamagedSettings(_Window):
    def test_the_app_starts(self):
        for value, brush in (("abc", 40), ("", 40), ("nan", 40), ("1e999", 40), ("50.5", 50), ("5000", 100), ("-5", 1)):
            config.settings().setValue("global/color", value)
            config.settings().setValue("shadow_brush", value)
            w = main_window.MainWindow()
            self.assertEqual(w.editor.brush.value(), brush, value)
            self.assertEqual(w.globals["color"], w.global_rows["color"].slider.value(), value)
            w.close()

    def test_auto_crop_opens(self):
        for d in ({"crop": {"divisible_by": 1e20}}, {"crop": {"divisible_by": 2 ** 31}}, {"confidence": 10 ** 400}):
            config.settings().setValue(SETTINGS_KEY, json.dumps(d))
            dlg = AutoCropDialog([ImageItem(Path("a.jpg"))], G, "balanced")
            self.assertLessEqual(dlg.divisible.value(), 1024)
            dlg.done(0)


def _mouse(kind, x, y, button=Qt.LeftButton):
    return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, button, Qt.NoModifier)


class Strokes(_Window):
    def setUp(self):
        super().setUp()
        self.w = self.window()
        self.w._open(0)
        self.view = self.w.editor.view
        _wait(lambda: self.w.editor._full is not None)
        self.w.editor._set_tool("paint")
        self.c = self.view._panes()[0].center()

    def press(self, x, button=Qt.LeftButton):
        self.view.mousePressEvent(_mouse(QEvent.MouseButtonPress, x, self.c.y(), button))

    def move(self, x):
        self.view.mouseMoveEvent(_mouse(QEvent.MouseMove, x, self.c.y()))

    def release(self, x, button=Qt.LeftButton):
        self.view.mouseReleaseEvent(_mouse(QEvent.MouseButtonRelease, x, self.c.y(), button))

    def test_a_stroke_is_not_carried_to_the_next_picture(self):
        self.press(self.c.x())
        self.move(self.c.x() + 20)
        self.w.items[1].thumb = None  # not loaded yet: a move raised an error as well
        self.w._navigate(1)
        self.move(self.c.x() + 40)
        self.release(self.c.x() + 40)
        self.assertEqual([it.shadow_edit() for it in self.w.items], [None] * 3)

    def test_another_button_does_not_end_a_stroke(self):
        for other in (Qt.RightButton, Qt.MiddleButton):
            self.press(self.c.x())
            self.move(self.c.x() + 20)
            self.press(self.c.x() + 20, other)
            self.release(self.c.x() + 20, other)
            self.move(self.c.x() + 40)
            self.release(self.c.x() + 40)
            self.assertEqual(len(self.w.items[0].shadow.strokes[-1].points), 3)
            self.assertEqual(self.view._stroke, [])
        self.assertEqual(len(self.w.items[0].shadow.strokes), 2)

    def test_painting_beside_the_picture_paints_nothing(self):
        t = self.view._target(self.view._panes()[0])
        r = self.view._brush_px() * self.view.scale()
        self.assertGreater(t.left(), r + 5)
        self.press(t.left() - r - 4)
        self.release(t.left() - r - 4)
        self.assertIsNone(self.w.items[0].shadow_edit())
        self.press(t.left() - r + 4)  # the brush reaches in
        self.release(t.left() - r + 4)
        self.assertEqual(len(self.w.items[0].shadow.strokes), 1)
        far = [QPointF(-3, 0.5), QPointF(-3, -3), QPointF(0.5, -3)]  # round the corner, never near it
        with mock.patch.object(self.view, "_drag", "paint"):
            self.view._stroke = far
            self.view._finish_stroke()
        self.assertEqual(len(self.w.items[0].shadow.strokes), 1)
        self.press(t.left() - r - 4)  # right across, both ends outside
        self.move(t.right() + r + 4)
        self.release(t.right() + r + 4)
        self.assertEqual(len(self.w.items[0].shadow.strokes), 2)


class BestQualityLeft(_Window):
    def test_a_job_that_loaded_the_model_again_lets_it_go(self):
        w = self.window()
        w._open(0)
        e = w.editor
        _wait(lambda: e._full is not None)
        key = ((("color", 0), ("detail", 0), ("jpeg", 40)), "best", None)
        with mock.patch.object(ai_jpeg, "release") as release:
            e._on_done((e._gen - 1, key), RuntimeError("x"))
            self.assertEqual(release.call_count, 1)
            e.mode = "best"
            e._on_done((e._gen - 1, key), RuntimeError("x"))
            self.assertEqual(release.call_count, 1)


class AutoCrop(_Window):
    def setUp(self):
        super().setUp()
        self.items = [ImageItem(p) for p in sorted(self.dir.glob("*.png"))]
        self.gate = threading.Event()
        self.addCleanup(self.gate.set)
        self.calls = 0
        self.broken = False

        def find(img, *a, **k):
            self.calls += 1
            self.gate.wait(20)
            if self.broken:
                raise RuntimeError("CUDA out of memory")
            return np.ones(img.shape[:2], bool), [0.9]

        for p in (mock.patch.object(ai_mask, "find", find), mock.patch.object(QMessageBox, "exec", lambda box: 0),
                  mock.patch.object(QMessageBox, "question", return_value=QMessageBox.Yes),
                  mock.patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.out))):
            p.start()
            self.addCleanup(p.stop)

    def dialog(self):
        dlg = AutoCropDialog(self.items, G, "balanced")
        self.addCleanup(lambda: dlg.done(0))
        dlg.prompt.setText("dog")
        return dlg

    def test_a_search_has_ended_before_it_is_let_go(self):
        self.gate.set()
        real = auto_crop.FindAll.run

        def lingering(finder):
            real(finder)
            time.sleep(0.3)  # still inside run() after its last signal, as the scheduler can make it

        with mock.patch.object(auto_crop.FindAll, "run", lingering):
            dlg = self.dialog()
            dlg._preview()
            finder = dlg._finder
            _wait(lambda: dlg._finder is None)
            self.assertTrue(finder.isFinished())

    def test_preview_tries_failed_pictures_again(self):
        self.gate.set()
        self.broken = True
        dlg = self.dialog()
        dlg._preview()
        _wait(lambda: dlg._finder is None)
        self.assertIn("3 couldn't be checked", dlg.info.text())
        self.broken = False
        dlg._preview()
        _wait(lambda: dlg._finder is None)
        self.assertEqual(self.calls, 6)
        self.assertEqual(dlg.info.text(), "Checked 3 of 3.")
        dlg._preview()  # the ones found are not searched again
        self.assertIsNone(dlg._finder)

    def _cancelled_crop(self, dlg):
        dlg._crop()
        worker = dlg._cropper
        _wait(lambda: self.calls == 1)
        dlg.findChildren(QProgressDialog)[0].canceled.emit()
        self.assertTrue(worker.isRunning())
        return worker

    def test_crop_waits_for_the_cancelled_one(self):
        dlg = self.dialog()
        worker = self._cancelled_crop(dlg)
        self.assertFalse(dlg.crop_btn.isEnabled())
        self.assertIn("Stopping", dlg.info.text())
        dlg._crop()
        self.assertIs(dlg._cropper, worker)
        self.gate.set()
        _wait(lambda: dlg._cropper is None)
        self.assertTrue(worker.isFinished())
        self.assertTrue(dlg.crop_btn.isEnabled())
        self.assertEqual(dlg.info.text(), "Checked 1 of 3.")  # not "Stopping…" any more; what it found is kept
        dlg._crop()
        _wait(lambda: dlg._cropper is None)
        self.assertEqual(len(list(self.out.glob("*.png"))), 3)

    def test_close_does_not_wait_for_a_cancelled_crop(self):
        dlg = self.dialog()
        worker = self._cancelled_crop(dlg)
        t0 = time.perf_counter()
        dlg.done(0)
        self.assertLess(time.perf_counter() - t0, 2.0)
        self.assertTrue(worker.isRunning())
        self.assertIn(worker, auto_crop._finishing)
        with mock.patch.object(ai_mask, "release") as release:
            self.gate.set()
            auto_crop.finish_searches()
            release.assert_called()
        self.assertTrue(worker.isFinished())
        self.assertEqual(list(self.out.iterdir()), [])  # and it writes nothing over what was saved there since


class Setup(unittest.TestCase):
    def test_python_that_cannot_start_is_reported(self):
        with mock.patch.object(ai_setup, "_python_exe", return_value=str(Path(_tmp.name) / "gone.exe")), \
                mock.patch.object(ai_jpeg, "torch_installed", return_value=False):
            dlg = ai_setup.AISetupDialog()
            dlg._start()
            _wait(lambda: "could not be started" in dlg.status.text(), 10)
            ok = dlg.buttons.button(ai_setup.QDialogButtonBox.Ok)
            self.assertTrue(ok.isEnabled())
            self.assertIsNone(dlg._proc)
            dlg._start()  # Try again
            _wait(ok.isEnabled, 10)
            dlg.reject()


class PrepareStep(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.work = self.dir / ".work"
        self.work.mkdir()
        ok, buf = cv2.imencode(".jpg", np.full((40, 40, 3), 90, np.uint8))
        (self.dir / "a.jpg").write_bytes(buf.tobytes())
        self.items = [SimpleNamespace(id="0001", file="a.jpg"), SimpleNamespace(id="0002", file="a.jpg")]
        self.source = SimpleNamespace(items=self.items, folder=self.dir, read=lambda item: buf.tobytes())
        for p in (mock.patch.object(jobs, "_crop_problems", list), mock.patch.object(ai_mask, "cuda_ready", lambda: True)):
            p.start()
            self.addCleanup(p.stop)

    def job(self, words, clean_up="none", finished=()):
        settings = {"cropAround": words, "cleanUp": clean_up, "notFound": "leave-out"}
        job = mock.Mock(settings=settings, request={"settings": settings}, source=self.source, work=self.work)
        job.finished = set(finished)
        return job

    def test_a_model_that_does_not_load_is_no_unreadable_picture(self):
        job = self.job("dog")
        with mock.patch.object(ai_mask, "_load", side_effect=ValueError("bad json")):
            with self.assertRaises(jobs.rj.JobError) as e:
                jobs.Prepare().run(job)
        self.assertEqual(e.exception.code, "failed")
        job.leave_out.assert_not_called()

    def test_the_model_is_not_loaded_when_nothing_is_left_to_do(self):
        with mock.patch.object(ai_mask, "load") as load:
            jobs.Prepare().run(self.job("dog", finished=("0001", "0002")))
            jobs.Prepare().run(self.job(""))
            load.assert_not_called()

    def test_a_held_temporary_file_does_not_end_the_step(self):
        job = self.job("")
        real = Path.unlink

        def held(path, *a, **k):
            if path.parent == self.work and path.suffix == ".jpg":
                raise PermissionError(13, "in use")
            return real(path, *a, **k)

        with mock.patch.object(Path, "unlink", held):
            jobs.Prepare().run(job)
        self.assertEqual(job.done.call_count, 2)

    def test_disk_need_covers_pictures_written_again(self):
        size = 3 * 2 ** 20
        (self.dir / "big.jpg").write_bytes(bytes(size))
        source = SimpleNamespace(items=[SimpleNamespace(id="1", file="big.jpg")], folder=self.dir)
        for words, clean_up, want in (("", "none", 6), ("", "light", 12), ("dog", "none", 12)):
            request = {"settings": {"cropAround": words, "cleanUp": clean_up, "notFound": "leave-out"}}
            self.assertEqual(jobs.Prepare().check(request, source).disk_mb, want)


@unittest.skipUnless(sys.platform == "win32", "runs the Windows start file")
class StartFile(unittest.TestCase):
    def test_a_failed_first_install_is_done_again(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            d = Path(d)
            bat = d / "Launch RulZ Image Preparer.bat"
            bat.write_bytes((APP / bat.name).read_bytes())
            (d / "run.py").write_text("import cv2, numpy, PySide6.QtWidgets\nopen('started.txt', 'w').close()\n")
            (d / "requirements.txt").write_text("./fake-1.0-py3-none-any.whl\n")
            (d / "rulz").mkdir()  # the start file asks this part of the app whether HEIC pictures can be read
            (d / "rulz" / "heif.py").write_text("def start_check():\n    pass\n")
            env = {**os.environ, "PATH": f"{Path(sys.executable).parent};{os.environ['PATH']}", "PIP_NO_INDEX": "1"}

            def start():
                return subprocess.run(["cmd", "/c", str(bat)], cwd=d, env=env, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)

            first = start()  # the package can't be had: the install fails, but .venv is there
            self.assertEqual(first.returncode, 1, first.stdout)
            self.assertTrue((d / ".venv" / "Scripts" / "pythonw.exe").exists())
            with zipfile.ZipFile(d / "fake-1.0-py3-none-any.whl", "w") as z:
                for name in ("PySide6/__init__.py", "PySide6/QtWidgets.py", "cv2.py", "numpy.py"):
                    z.writestr(name, "")
                z.writestr("fake-1.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: fake\nVersion: 1.0\n")
                z.writestr("fake-1.0.dist-info/WHEEL",
                           "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
                z.writestr("fake-1.0.dist-info/RECORD", "")
            for n in range(2):  # the second time everything is there, and nothing is installed
                (d / "started.txt").unlink(missing_ok=True)
                again = start()
                self.assertEqual(again.returncode, 0, again.stdout)
                _wait((d / "started.txt").exists, 60)
                self.assertEqual(b"Installing" in again.stdout, n == 0, again.stdout)
            time.sleep(0.5)  # pythonw lets go of the folder


if __name__ == "__main__":
    unittest.main()
