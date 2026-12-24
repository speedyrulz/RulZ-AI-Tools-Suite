"""Regression tests for the fixes of 0.12.6: a models folder that can't be made, clear reasons for a failed picture,
color profiles that unpack to gigabytes, floating-point pictures that came out white. Offscreen; settings go to a
temporary file, never the registry."""
import errno
import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QSettings
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QCheckBox, QListWidget

from rulz import ai_jpeg, ai_mask, batch, config, imageio, jobs

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ui import ai_setup, main_window, theme  # noqa: E402
from rulz.ui.workers import problem_list  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)
OFF = {"color": 0, "jpeg": 0, "detail": 0}


def tearDownModule():
    import shiboken6

    for w in QApplication.topLevelWidgets():
        if shiboken6.isValid(w):
            shiboken6.delete(w)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _no_memory(*_a, **_k):
    e = cv2.error("OpenCV(4.10.0) alloc.cpp:73: error: (-4:Insufficient memory) Failed to allocate 144000000 bytes")
    e.code = -4
    raise e


class ModelsFolder(unittest.TestCase):
    """`models` is a file here, as a stand-in for a link to a drive that is gone: a folder there can't be made."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = mock.patch.dict(os.environ, {"LOCALAPPDATA": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.data = config.data_path()

    def _blocked(self):
        self.data.mkdir(parents=True)
        (self.data / "models").write_bytes(b"")

    def test_looking_for_the_models_makes_no_folder(self):
        with mock.patch.object(ai_jpeg, "torch_installed", return_value=True), \
                mock.patch.object(ai_mask, "torch_installed", return_value=True), \
                mock.patch.object(ai_mask, "libs_installed", return_value=True):
            self.assertEqual(ai_jpeg.status(), ai_jpeg.NO_MODEL)
            self.assertEqual(ai_mask.status(), ai_mask.NO_MODEL)
        self.assertFalse(self.data.exists())

    def test_the_app_starts_with_best_quality_saved(self):
        self._blocked()
        settings = config.settings()  # in a full run, the last test module's temporary file
        settings.setValue(main_window.JPEG_MODE_KEY, main_window.BEST)
        self.addCleanup(settings.remove, main_window.JPEG_MODE_KEY)
        with mock.patch.object(ai_jpeg, "torch_installed", return_value=True):
            w = main_window.MainWindow()  # raised FileExistsError
        self.addCleanup(w.close)
        self.assertEqual(w.mode, main_window.BALANCED)

    def test_the_setup_says_why_it_cannot_download(self):
        self._blocked()
        for cls, module in ((ai_setup.AISetupDialog, ai_jpeg), (ai_setup.CropSetupDialog, ai_mask)):
            with mock.patch.object(module, "torch_installed", return_value=True), \
                    mock.patch.object(ai_mask, "libs_installed", return_value=True), \
                    mock.patch.object(ai_setup._Download, "start", side_effect=AssertionError("must not download")):
                dlg = cls()
                dlg._start()
            self.assertIn("could not be made", dlg.status.text())
            self.assertEqual(dlg.buttons.button(dlg.buttons.StandardButton.Ok).text(), "Try again")
            dlg.reject()

    def test_the_setup_makes_the_folder(self):
        with mock.patch.object(ai_jpeg, "torch_installed", return_value=True), \
                mock.patch.object(ai_setup._Download, "start"):
            dlg = ai_setup.AISetupDialog()
            dlg._start()
            dlg.reject()
        self.assertTrue((self.data / "models").is_dir())


class ModelFiles(unittest.TestCase):
    def test_every_file_has_a_checksum_and_a_changed_one_is_refused(self):
        for name, _size, sha in ai_mask.FILES:
            self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
        with tempfile.TemporaryDirectory() as d:
            size, sha = next((s, h) for n, s, h in ai_mask.FILES if n == "config.json")
            p = Path(d) / "config.json"
            p.write_bytes(b"x" * size)  # the right size, but not the file
            self.assertFalse(ai_mask.verify_download(p, size, sha))


class Pictures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    @staticmethod
    def _png_with_profile(profile: bytes) -> np.ndarray:
        png = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
        body = b"p\0\0" + zlib.compress(profile, 9)
        chunk = struct.pack(">I", len(body)) + b"iCCP" + body + struct.pack(">I", zlib.crc32(b"iCCP" + body))
        return np.frombuffer(png[:33] + chunk + png[33:], np.uint8)

    def test_a_profile_is_not_unpacked_without_a_limit(self):
        real = bytes(range(256)) * 64
        self.assertEqual(imageio.icc_profile(self._png_with_profile(real)), real)
        self.assertEqual(len(imageio.icc_profile(self._png_with_profile(b"\1" * imageio.ICC_MAX))), imageio.ICC_MAX)
        self.assertIsNone(imageio.icc_profile(self._png_with_profile(b"\1" * (imageio.ICC_MAX + 1))))

    def test_a_float_picture_of_0_to_255_is_refused_not_saved_white(self):
        rng = np.random.default_rng(0)
        for top, fine in ((1.0, True), (4.0, True), (255.0, False), (65535.0, False)):
            img = (rng.random((20, 30, 3)) * top).astype(np.float32)
            img[0, 0] = top
            img[1, 1] = np.nan
            data = cv2.imencode(".tif", img)[1].reshape(-1)
            if fine:
                self.assertEqual(imageio.decode(data, "a.tif").dtype, np.float32)
            else:
                with self.assertRaisesRegex(ValueError, "Can't read a.tif: .*16-bit"):
                    imageio.decode(data, "a.tif")

    def test_too_little_memory_is_not_blamed_on_the_file(self):
        data = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))[1].reshape(-1)
        with mock.patch.object(cv2, "imdecode", _no_memory), self.assertRaisesRegex(MemoryError, "too big"):
            imageio.decode(data, "a.png")
        with mock.patch.object(cv2, "imencode", _no_memory), self.assertRaisesRegex(MemoryError, "too big"):
            imageio.save(self.dir / "a.bmp", np.zeros((8, 8, 3), np.uint8))
        try:
            _no_memory()
        except cv2.error as e:
            self.assertEqual(jobs._reason(e), imageio.TOO_BIG)
            self.assertEqual(batch.problem_text(e), imageio.TOO_BIG)

    def test_a_picture_too_long_for_its_type_says_so(self):
        for name, most in (("a.webp", 16383), ("a.jpg", 65500)):
            with self.assertRaisesRegex(ValueError, f"Can't encode {name}: .*{most} pixels") as cm:
                imageio.save(self.dir / name, np.zeros((2, most + 1, 3), np.uint8))
            self.assertEqual(jobs._reason(cm.exception), "This picture could not be saved in its own type.")
            self.assertEqual(list(self.dir.iterdir()), [])


class Messages(unittest.TestCase):
    def test_reasons_are_plain_words(self):
        with tempfile.TemporaryDirectory() as d:
            for do, words in ((lambda: imageio.write_atomic(Path(d) / "gone" / "a.png", b"x"), "output folder"),
                              (lambda: imageio.read(Path(d) / "a.png"), "file is not there")):
                with self.assertRaises(FileNotFoundError) as cm:
                    do()
                self.assertIn(words, batch.problem_text(cm.exception))
        part = r"C:\out\.a.0123.part"
        for e, words in ((OSError(errno.ENOSPC, "No space left on device"), "drive is full"),
                         (PermissionError(errno.EACCES, "Permission denied", part), "output folder"),
                         (PermissionError(errno.EACCES, "Access is denied", part, None, r"C:\out\a.png"), "another program"),
                         (PermissionError(errno.EACCES, "Permission denied", r"C:\in\a.png"), "can't be opened"),
                         (MemoryError(), "too big")):
            text = batch.problem_text(e)
            self.assertIn(words, text)
            self.assertNotIn("Errno", text)
            self.assertNotIn(".part", text)
        self.assertEqual(batch.problem_text(ValueError("Can't read a.png")), "Can't read a.png")

    def test_a_cut_list_of_problems_says_how_many_more(self):
        errors = [(f"{i}.jpg", "why") for i in range(30)]
        self.assertTrue(problem_list(errors).endswith("9.jpg: why\n…and 20 more"))
        self.assertTrue(problem_list(errors[:10]).endswith("9.jpg: why"))


class Theme(unittest.TestCase):
    def test_the_switch_works_with_an_older_pyside(self):
        class OldList(QListWidget):  # as in PySide6 6.7 to 6.10.0: only update(index)
            def update(self, index):
                raise AssertionError("not called")

        old = OldList()
        self.addCleanup(old.deleteLater)
        theme.apply(app)  # raised TypeError, and left the old logo and button

    def test_the_check_mark_shows_with_an_apostrophe_in_the_temp_folder(self):
        with tempfile.TemporaryDirectory() as d:
            check = Path(d) / "O'Brien (x)" / "check.png"
            check.parent.mkdir()
            mark = QImage(16, 16, QImage.Format_ARGB32)
            mark.fill("#00ff00")
            mark.save(str(check))
            with mock.patch.object(theme, "_check_image", return_value=check.as_posix()):
                theme.apply(app)
                self.addCleanup(theme.apply, app)
                box = QCheckBox("x")
                box.setChecked(True)
                box.resize(80, 30)
                img = box.grab().toImage()
            colors = [img.pixelColor(x, y) for x in range(24) for y in range(img.height())]
            self.assertTrue(any(c.green() > 200 and c.red() < 60 for c in colors))


if __name__ == "__main__":
    unittest.main()
