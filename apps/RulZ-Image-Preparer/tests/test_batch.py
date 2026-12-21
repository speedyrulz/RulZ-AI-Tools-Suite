"""rulz/batch.py: the functions called directly and through Save all and Crop all's threads make byte-identical
files (QT_QPA_PLATFORM=offscreen python -m unittest discover tests). No model: the finder is replaced by a function
that returns a ready mask."""
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import cv2
import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from rulz import ai_mask, batch, config, imageio

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.crop import CropSettings  # noqa: E402
from rulz.ui.auto_crop import CropAll, FindSettings, Found  # noqa: E402
from rulz.ui.workers import ImageItem, SaveAll  # noqa: E402

app = QApplication.instance() or QApplication([])

ZERO = {"color": 0, "jpeg": 0, "detail": 0}
CLEAN = {"color": 40, "jpeg": 30, "detail": 20}
CROP = CropSettings(aspect_limit="off", padding_percent=0)


def _picture(h=48, w=72, channels=3, seed=3):
    img = np.random.default_rng(seed).integers(0, 256, (h, w, channels), dtype=np.uint8)
    img[:12, :12, :3] = (0, 0, 255)
    return img


def _rotated_jpeg(img) -> bytes:
    """A JPEG whose EXIF says "turn it 90 degrees" (orientation 6), made by hand: Pillow is not needed."""
    buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    tiff = b"II*\0" + struct.pack("<IH", 8, 1) + struct.pack("<HHIHH", 0x0112, 3, 1, 6, 0) + struct.pack("<I", 0)
    body = b"Exif\0\0" + tiff
    at = 4 + struct.unpack_from(">H", buf, 4)[0]  # after the JFIF header
    return buf[:at] + b"\xff\xe1" + struct.pack(">H", 2 + len(body)) + body + buf[at:]


def _write_sources(folder: Path) -> list[Path]:
    img = _picture()
    alpha = _picture(channels=4)
    alpha[..., 3] = np.linspace(0, 255, alpha.shape[1], dtype=np.uint8)  # a real see-through ramp
    files = {
        "plain.jpg": cv2.imencode(".jpg", img)[1].tobytes(),
        "alpha.png": cv2.imencode(".png", alpha)[1].tobytes(),
        "photo.webp": cv2.imencode(".webp", img)[1].tobytes(),
        "deep.png": cv2.imencode(".png", img.astype(np.uint16) * 257)[1].tobytes(),
        "turned.jpg": _rotated_jpeg(img),
        "broken.jpg": b"\xff\xd8\xff this is not a picture " * 20,
    }
    paths = []
    for name, data in files.items():
        (folder / name).write_bytes(data)
        paths.append(folder / name)
    return paths


class _Dir(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.dir.name)
        self.src = self.tmp / "src"
        self.src.mkdir()
        self.sources = _write_sources(self.src)

    def tearDown(self):
        self.dir.cleanup()

    def made(self, folder: Path) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


class SaveOneTests(_Dir):
    def run_thread(self, jobs, mode="balanced"):
        got = {}
        t = SaveAll(jobs, mode)
        t.finished_all.connect(lambda n, errs: got.update(saved=n, errors=errs))
        t.start()
        self.assertTrue(t.wait(60000))
        app.processEvents()
        return got

    def test_direct_and_thread_make_the_same_files(self):
        for name, settings in (("clean", CLEAN), ("copy", ZERO)):
            with self.subTest(name):
                via_thread, direct = self.tmp / f"{name}-thread", self.tmp / f"{name}-direct"
                via_thread.mkdir()
                direct.mkdir()
                got = self.run_thread([(s, via_thread / s.name, settings, None) for s in self.sources])
                errors = {}
                for s in self.sources:
                    try:
                        batch.save_one(imageio.read(s), s.name, direct / s.name, settings, None, "balanced")
                    except Exception as e:  # noqa: BLE001
                        errors[s.name] = str(e)
                self.assertEqual(self.made(via_thread), self.made(direct))
                self.assertEqual(set(self.made(direct)), {s.name for s in self.sources} - {"broken.jpg"})
                self.assertEqual(got["saved"], len(self.sources) - 1)
                self.assertEqual(dict(got["errors"]), errors)  # the same sentence
                self.assertEqual(errors, {"broken.jpg": "Can't read broken.jpg"})

    def test_a_picture_nothing_changes_is_copied_byte_for_byte(self):
        out = self.tmp / "out"
        out.mkdir()
        s = self.src / "plain.jpg"
        self.assertTrue(batch.save_one(imageio.read(s), s.name, out / s.name, ZERO, None, "balanced"))
        self.assertEqual((out / s.name).read_bytes(), s.read_bytes())
        self.assertFalse(batch.save_one(imageio.read(s), s.name, out / "b.jpg", CLEAN, None, "balanced"))
        self.assertNotEqual((out / "b.jpg").read_bytes(), s.read_bytes())

    def test_cancel_stops_the_picture_and_writes_nothing(self):
        from rulz.ai_jpeg import Cancelled

        s = self.src / "plain.jpg"
        out = self.tmp / "gone.jpg"
        with mock.patch.object(batch, "process", side_effect=Cancelled()):
            with self.assertRaises(Cancelled):
                batch.save_one(imageio.read(s), s.name, out, CLEAN, None, "best")
        self.assertFalse(out.exists())


class CropOneTests(_Dir):
    def setUp(self):
        super().setUp()
        self.items = [s for s in self.sources if s.name != "broken.jpg"]
        self.mask = np.zeros((48, 72), bool)
        self.mask[10:30, 20:50] = True
        self.finder = mock.patch.object(ai_mask, "find", lambda img, *a: (self.mask, [0.9]))
        self.finder.start()
        self.addCleanup(self.finder.stop)

    def run_thread(self, jobs, find=FindSettings("thing")):
        got = {}
        t = CropAll(jobs, find, CROP, "balanced")
        t.finished_all.connect(lambda n, empty, errs: got.update(saved=n, empty=empty, errors=errs))
        t.start()
        self.assertTrue(t.wait(60000))
        app.processEvents()
        return got

    def test_direct_and_thread_make_the_same_files(self):
        found = Found.of(self.mask, [0.9], (48, 72))
        for name, cleanup, known in (("plain", None, None), ("cleaned", CLEAN, None), ("known", None, found)):
            with self.subTest(name):
                via_thread, direct = self.tmp / f"{name}-thread", self.tmp / f"{name}-direct"
                via_thread.mkdir()
                direct.mkdir()
                paths = self.items + [self.src / "broken.jpg"]
                got = self.run_thread([(ImageItem(s), via_thread / s.name, cleanup, known) for s in paths])
                errors = {}
                for s in paths:
                    try:
                        wrote = batch.crop_one(imageio.read(s), s.name, direct / s.name, FindSettings("thing"), CROP,
                                               "balanced", cleanup, None, known)
                    except Exception as e:  # noqa: BLE001
                        errors[s.name] = str(e)
                    else:
                        self.assertTrue(wrote)
                self.assertEqual(self.made(via_thread), self.made(direct))
                self.assertEqual(len(self.made(direct)), len(self.items))
                self.assertEqual((got["saved"], got["empty"]), (len(self.items), []))
                self.assertEqual(dict(got["errors"]), errors)
                self.assertEqual(errors, {"broken.jpg": "Can't read broken.jpg"})

    def test_nothing_found_writes_nothing_and_is_listed(self):
        self.mask[:] = False
        out = self.tmp / "out"
        out.mkdir()
        s = self.src / "plain.jpg"
        self.assertFalse(batch.crop_one(imageio.read(s), s.name, out / s.name, FindSettings("thing"), CROP, "balanced"))
        got = self.run_thread([(ImageItem(s), out / s.name, None, None)])
        self.assertEqual((got["saved"], got["empty"], got["errors"]), (0, ["plain.jpg"], []))
        self.assertEqual(list(out.iterdir()), [])

    def test_the_finder_gets_the_settings(self):
        seen = []
        s = self.src / "plain.jpg"
        with mock.patch.object(ai_mask, "find", lambda *a: seen.append(a[1:]) or (self.mask, [0.9])):
            batch.crop_one(imageio.read(s), s.name, self.tmp / "o.jpg", FindSettings("a dog", 0.3, 0.6, True), CROP,
                           "balanced")
        self.assertEqual(seen, [("a dog", 0.3, 0.6, True)])

    def test_the_old_places_still_export_the_types(self):
        self.assertIs(FindSettings, batch.FindSettings)
        self.assertIs(Found, batch.Found)


if __name__ == "__main__":
    unittest.main()
