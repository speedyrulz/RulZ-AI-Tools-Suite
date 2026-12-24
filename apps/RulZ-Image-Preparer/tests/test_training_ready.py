"""Tests for the File types choice and captions: output names, TIFF saved as PNG, camera details from TIFF,
captions that go with their pictures, the question before replacing, and the workflow command's TIFF
(QT_QPA_PLATFORM=offscreen python -m unittest discover tests). Settings go to a temporary file, never the
registry. TIFF files are made by hand here, so no library beyond the app's own is needed."""
import os
import struct
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import cv2
import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from rulz import ai_jpeg, ai_mask, batch, config, imageio

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz import jobs  # noqa: E402
from rulz.crop import CropSettings  # noqa: E402
from rulz.ui import saving  # noqa: E402
from rulz.ui.auto_crop import AutoCropDialog, CropAll, FindSettings  # noqa: E402
from rulz.ui.main_window import MainWindow  # noqa: E402
from rulz.ui.workers import ImageItem, SaveAll, output_paths, plan_captions  # noqa: E402

app = QApplication.instance() or QApplication([])

ZERO = {"color": 0, "jpeg": 0, "detail": 0}
COLOR = {"color": 40, "jpeg": 0, "detail": 0}  # forces a re-save of a color picture
PNG = b"\x89PNG\r\n\x1a\n"


def _rgb(h=30, w=40, seed=1) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _tiff(rgb: np.ndarray, orientation=1, icc=None, camera=False, bo="<", extra=2) -> bytes:
    """An uncompressed TIFF of an RGB or RGBA array (8-bit, 16-bit or float). `camera` adds a maker, a date, an
    Exif IFD with an exposure time, and a GPS IFD that no re-saved picture may carry."""
    h, w, ch = rgb.shape
    pixels = rgb.astype(rgb.dtype.newbyteorder(bo)).tobytes()
    head = (b"II*\0" if bo == "<" else b"MM\0*") + bytes(4)
    out = bytearray(head + pixels)

    def put(raw: bytes) -> int:
        out.extend(b"\0" * (len(out) & 1))
        at = len(out)
        out.extend(raw)
        return at

    def ifd(entries: list) -> int:
        cells = b""
        for tag, kind, count, raw in sorted(entries):
            cells += struct.pack(bo + "HHI", tag, kind, count)
            cells += raw.ljust(4, b"\0") if len(raw) <= 4 else struct.pack(bo + "I", put(raw))
        return put(struct.pack(bo + "H", len(entries)) + cells + bytes(4))

    def short(tag, *v):
        return tag, 3, len(v), struct.pack(bo + "H" * len(v), *v)

    def long(tag, v):
        return tag, 4, 1, struct.pack(bo + "I", v)

    def text(tag, v: bytes):
        return tag, 2, len(v) + 1, v + b"\0"

    bits = rgb.dtype.itemsize * 8
    entries = [short(256, w), short(257, h), short(258, *([bits] * ch)), short(259, 1), short(262, 2), long(273, 8),
               short(274, orientation), short(277, ch), short(278, h), long(279, len(pixels)), short(284, 1)]
    if ch == 4:
        entries.append(short(338, extra))  # 2: straight alpha, 0: not said what it is
    if rgb.dtype.kind == "f":
        entries.append(short(339, *([3] * ch)))
    if icc:
        entries.append((34675, 7, len(icc), icc))
    if camera:
        exif = ifd([(0x829A, 5, 1, struct.pack(bo + "II", 1, 250)), text(0x9003, b"2026:01:02 03:04:05")])
        gps = ifd([text(0x001B, b"SECRETGPS1")])
        entries += [text(0x010F, b"MarkCam"), long(0x8769, exif), long(0x8825, gps)]
    struct.pack_into(bo + "I", out, 4, ifd(entries))
    return bytes(out)


def _icc() -> bytes:
    """A profile header that passes for an RGB profile."""
    body = bytearray(200)
    body[:4] = (200).to_bytes(4, "big")
    body[16:20] = b"RGB "
    return bytes(body)


def _wait(cond, seconds=30):
    end = time.monotonic() + seconds
    while not cond():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        app.processEvents()
        time.sleep(0.01)


class _Dir(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tmp = Path(self.dir.name)
        self.src, self.out = self.tmp / "src", self.tmp / "out"
        self.src.mkdir()
        self.out.mkdir()
        config.settings = lambda: _settings  # with all test files in one process, another one's was set last
        _settings.clear()

    def put(self, name: str, data: bytes = b"x", folder: Path | None = None) -> Path:
        path = (folder or self.src) / name
        path.write_bytes(data)
        return path

    def jpg(self, name="a.jpg", seed=1) -> Path:
        return self.put(name, cv2.imencode(".jpg", _rgb(seed=seed))[1].tobytes())


class Names(_Dir):
    def names(self, pictures, out=None, file_types=batch.TRAINING, others=()):
        items = [ImageItem(Path(p)) for p in pictures]
        return [d.name for d in output_paths(items, out or self.out, others, file_types)]

    def test_the_extension_follows_the_choice(self):
        pictures = [self.src / n for n in ("a.tif", "b.TIFF", "c.jpe", "d.JFIF", "e.JPG", "f.Png", "g.webp")]
        self.assertEqual(self.names(pictures), ["a.png", "b.png", "c.jpg", "d.jpg", "e.JPG", "f.Png", "g.webp"])
        self.assertEqual(self.names(pictures, file_types=batch.KEEP), [p.name for p in pictures])
        # the old positional call keeps every type
        self.assertEqual(output_paths([ImageItem(pictures[0])], self.out)[0].name, "a.tif")

    def test_names_differ_without_the_extension(self):
        pictures = [self.src / n for n in ("a.jpg", "a.png", "A.webp", "a_prepared.bmp")]
        self.assertEqual(self.names(pictures, file_types=batch.KEEP),
                         ["a.jpg", "a_prepared.png", "A_prepared_2.webp", "a_prepared_prepared.bmp"])

    def test_a_picture_or_video_in_the_folder_takes_its_name(self):
        for name in ("a.png", "B.MP4", "c.heic", "d.txt", "e.jpg", "F.JPG"):
            self.put(name, folder=self.out)
        pictures = [self.src / f"{n}.jpg" for n in "abcdef"]
        # d: a caption alone takes nothing. e and f: the very file is being replaced, in any letter case
        self.assertEqual(self.names(pictures),
                         ["a_prepared.jpg", "b_prepared.jpg", "c_prepared.jpg", "d.jpg", "e.jpg", "f.jpg"])
        self.put("e.webp", folder=self.out)  # now another one shares the name
        self.assertEqual(self.names([self.src / "e.jpg"]), ["e_prepared.jpg"])

    def test_saving_twice_gives_the_same_names(self):
        self.put("b.png", folder=self.out)
        pictures = [self.src / n for n in ("a.jpg", "a.tif", "b.jpg")]
        first = self.names(pictures)
        for name in first:
            self.put(name, folder=self.out)
        self.assertEqual(self.names(pictures), first)

    def test_saving_into_the_source_folder(self):
        pictures = [self.put(n) for n in ("a.jpg", "b.tif")]
        for file_types, want in ((batch.TRAINING, ["a_prepared.jpg", "b_prepared.png"]),
                                 (batch.KEEP, ["a_prepared.jpg", "b_prepared.tif"])):
            self.assertEqual(self.names(pictures, self.src, file_types), want)

    def test_a_folder_that_is_not_there_yet(self):
        self.assertEqual(self.names([self.src / "a.tif"], self.tmp / "new"), ["a.png"])

    def test_the_output_folder_is_listed_once(self):
        with mock.patch.object(os, "scandir", wraps=os.scandir) as scandir:
            self.names([self.src / f"{i}.jpg" for i in range(200)])
        self.assertLessEqual(scandir.call_count, 4)


class Tiff(_Dir):
    def save(self, data: bytes, name="p.tif", settings=ZERO, file_types=batch.TRAINING):
        src = self.put(name, data)
        dst = output_paths([ImageItem(src)], self.out, file_types=file_types)[0]
        copied = batch.save_one(imageio.read(src), name, dst, settings, None, "balanced")
        return dst, copied

    def png(self, dst: Path) -> np.ndarray:
        self.assertEqual(dst.suffix, ".png")
        self.assertEqual(dst.read_bytes()[:8], PNG)
        return cv2.imread(str(dst), cv2.IMREAD_UNCHANGED)

    def test_8_bit_with_nothing_to_change_is_still_a_real_png(self):
        rgb = _rgb()
        for bo, name in (("<", "a.tif"), (">", "b.tiff")):
            dst, copied = self.save(_tiff(rgb, bo=bo), name)
            self.assertFalse(copied)
            np.testing.assert_array_equal(self.png(dst), rgb[..., ::-1])

    def test_a_saved_mask_does_not_become_transparency(self):
        rgba = np.dstack([_rgb(), np.zeros((30, 40), np.uint8)])
        for settings in (ZERO, COLOR):
            out = self.png(self.save(_tiff(rgba, extra=0), settings=settings)[0])
            self.assertEqual(out.shape, (30, 40, 3))
            if settings is ZERO:
                np.testing.assert_array_equal(out, _rgb()[..., ::-1])
        rgba[..., 3] = 255
        self.assertEqual(self.png(self.save(_tiff(rgba), "q.tif")[0]).shape, (30, 40, 4))  # real alpha stays

    def test_16_bit_stays_16_bit(self):
        rgb = np.random.default_rng(2).integers(0, 65536, (30, 40, 3), dtype=np.uint16)
        dst, _ = self.save(_tiff(rgb))
        np.testing.assert_array_equal(self.png(dst), rgb[..., ::-1])

    def test_alpha_is_kept(self):
        rgba = np.dstack([_rgb(), np.full((30, 40), 255, np.uint8)])
        rgba[:10, :, 3] = 0
        dst, _ = self.save(_tiff(rgba))
        np.testing.assert_array_equal(self.png(dst)[..., 3], rgba[..., 3])

    def test_float_is_scaled_to_16_bit(self):
        rgb = np.full((30, 40, 3), 0.5, np.float32)
        rgb[0, 0], rgb[0, 1], rgb[0, 2], rgb[0, 3] = np.nan, 2.0, -1.0, 1.0
        for settings in (ZERO, COLOR):
            dst, _ = self.save(_tiff(rgb), settings=settings)
            got = self.png(dst)
            self.assertEqual(got.dtype, np.uint16)
            self.assertAlmostEqual(int(got[10, 10, 0]), 32768, delta=400)
        dst, _ = self.save(_tiff(rgb), "q.tif")
        self.assertEqual([int(v) for v in self.png(dst)[0, :4, 0]], [0, 65535, 0, 65535])

    def test_the_picture_is_upright_and_turned_once(self):
        rgb = _rgb()
        for channels in (rgb, np.dstack([rgb, np.full((30, 40), 255, np.uint8)])):
            dst, copied = self.save(_tiff(channels, orientation=6, camera=True))
            self.assertFalse(copied)
            np.testing.assert_array_equal(self.png(dst)[..., :3], np.rot90(rgb, -1)[..., ::-1])
            self.assertEqual(imageio._orientation(imageio.read(dst)), 1)
            np.testing.assert_array_equal(imageio.load(dst)[..., :3], np.rot90(rgb, -1)[..., ::-1])

    def test_the_color_profile_is_kept(self):
        dst, _ = self.save(_tiff(_rgb(), icc=_icc()))
        self.assertEqual(imageio.icc_profile(dst), _icc())

    def test_png_content_named_tif_is_copied(self):
        data = cv2.imencode(".png", _rgb())[1].tobytes()
        dst, copied = self.save(data)
        self.assertTrue(copied)
        self.assertEqual((dst.name, dst.read_bytes()), ("p.png", data))

    def test_jpeg_content_named_tif_is_written_again(self):
        dst, copied = self.save(cv2.imencode(".jpg", _rgb())[1].tobytes())
        self.assertFalse(copied)
        self.png(dst)

    def test_jfif_and_jpe_are_copied_byte_for_byte_to_jpg(self):
        data = cv2.imencode(".jpg", _rgb())[1].tobytes()
        for name in ("a.jfif", "b.jpe"):
            dst, copied = self.save(data, name)
            self.assertTrue(copied)
            self.assertEqual((dst.suffix, dst.read_bytes()), (".jpg", data))

    def test_keeping_the_type_copies_a_tiff(self):
        data = _tiff(_rgb())
        dst, copied = self.save(data, file_types=batch.KEEP)
        self.assertTrue(copied)
        self.assertEqual((dst.name, dst.read_bytes()), ("p.tif", data))

    def test_save_all_and_crop_all_write_png(self):
        src = self.put("a.tif", _tiff(_rgb()))
        saver = SaveAll([(src, self.out / "a.png", ZERO, None)], "balanced")
        saver.run()
        self.png(self.out / "a.png")
        with mock.patch.object(ai_mask, "find", lambda img, *a, **k: (np.ones(img.shape[:2], bool), [0.9])):
            worker = CropAll([(ImageItem(src), self.out / "c.png", None, None)], FindSettings("dog"), CropSettings(),
                             "balanced")
            worker.run()
        self.png(self.out / "c.png")


class TiffCamera(_Dir):
    def test_camera_details_are_kept_and_the_location_is_not(self):
        for bo in "<>":
            src = self.put("p.tif", _tiff(_rgb(), camera=True, bo=bo))
            ifd0, sub = imageio.camera_exif(imageio.read(src))
            self.assertEqual(ifd0[0x010F][2], b"MarkCam\0")
            self.assertEqual(set(sub), {0x829A, 0x9003})
            self.assertEqual(imageio.camera_exif(src), (ifd0, sub))
            dst = self.out / "p.png"
            batch.save_one(imageio.read(src), src.name, dst, ZERO, None, "balanced")
            self.assertEqual(imageio.camera_exif(dst)[0][0x010F][2], b"MarkCam\0")
            self.assertNotIn(b"SECRETGPS1", dst.read_bytes())

    def test_a_tiff_output_still_gets_none(self):
        src = self.put("p.tif", _tiff(_rgb(), camera=True))
        batch.save_one(imageio.read(src), src.name, self.out / "p.tif", COLOR, None, "balanced")
        self.assertNotIn(b"MarkCam", (self.out / "p.tif").read_bytes())

    def test_damaged_and_bigtiff_give_none_and_no_error(self):
        good = _tiff(_rgb(), camera=True)
        for data in (good[:len(good) - 40], b"II*\0" + struct.pack("<I", 10 ** 6), b"II*\0",
                     b"II+\0" + bytes(40), good[:4] + struct.pack("<I", 2) + good[8:]):
            self.assertIsNone(imageio.camera_exif(np.frombuffer(data, np.uint8)))


class CaptionFiles(_Dir):
    def save_all(self, pictures, out=None, file_types=batch.TRAINING, keep=False, settings=ZERO):
        out = out or self.out
        items = [ImageItem(p) for p in pictures]
        dests = output_paths(items, out, file_types=file_types)
        captions = plan_captions(items, dests, out)
        captions.keep_differing = keep
        saver = SaveAll([(p, d, settings, None) for p, d in zip(pictures, dests)], "balanced", captions)
        done = {}
        saver.finished_all.connect(lambda n, e: done.update(saved=n, errors=e))
        saver.run()
        return dests, captions, done

    def test_captions_are_copied_and_renamed_with_their_pictures(self):
        a, b, c = self.jpg("a.jpg"), self.put("a.tif", _tiff(_rgb())), self.jpg("c.jpg")
        text = "a dog, naïve\r\n".encode("utf-8-sig")
        self.put("a.TXT", text)
        dests, captions, done = self.save_all([a, b, c])
        self.assertEqual([d.name for d in dests], ["a.jpg", "a_prepared.png", "c.jpg"])
        self.assertEqual((self.out / "a.txt").read_bytes(), text)
        self.assertEqual((self.out / "a_prepared.txt").read_bytes(), text)
        self.assertFalse((self.out / "c.txt").exists())
        self.assertEqual((captions.copied, captions.kept, captions.left, done["errors"]), (2, 0, 0, []))
        self.assertIn("Copied 2 caption file(s) with them.", captions.summary())

    def test_a_failed_picture_gets_no_caption(self):
        broken = self.put("bad.jpg", b"\xff\xd8\xff not a picture " * 20)
        self.put("bad.txt", b"words")
        _, captions, done = self.save_all([broken])
        self.assertEqual((done["saved"], captions.copied, list(self.out.iterdir())), (0, 0, []))

    def test_a_cancelled_picture_gets_no_caption(self):
        src = self.jpg()
        self.put("a.txt", b"words")
        with mock.patch.object(batch, "save_one", side_effect=ai_jpeg.Cancelled):
            _, captions, done = self.save_all([src])
        self.assertEqual((done["errors"], captions.copied, list(self.out.iterdir())), ([], 0, []))

    def test_a_caption_that_cannot_be_copied_is_a_problem_and_the_picture_counts(self):
        src = self.jpg()
        self.put("a.txt", b"words")
        (self.out / "a.txt").mkdir()  # nothing can be written there
        _, captions, done = self.save_all([src])
        self.assertEqual((done["saved"], captions.copied), (1, 0))
        self.assertEqual(done["errors"][0][0], "a.jpg")
        self.assertIn("the picture was saved, but its caption could not be copied (", done["errors"][0][1])

    def test_nothing_found_means_no_caption(self):
        src = self.jpg()
        self.put("a.txt", b"words")
        items = [ImageItem(src)]
        dests = output_paths(items, self.out)
        captions = plan_captions(items, dests, self.out)
        with mock.patch.object(ai_mask, "find", lambda img, *a, **k: (np.zeros(img.shape[:2], bool), [])):
            CropAll([(items[0], dests[0], None, None)], FindSettings("dog"), CropSettings(), "balanced",
                    captions).run()
        self.assertEqual((list(self.out.iterdir()), captions.copied), ([], 0))

    def test_kept_captions_stay_and_missing_ones_are_copied(self):
        a, b = self.jpg("a.jpg"), self.jpg("b.jpg", 2)
        self.put("a.txt", b"new a")
        self.put("b.txt", b"new b")
        self.put("a.txt", b"edited there", self.out)
        _, captions, _ = self.save_all([a, b], keep=True)
        self.assertEqual((self.out / "a.txt").read_bytes(), b"edited there")
        self.assertEqual((self.out / "b.txt").read_bytes(), b"new b")
        self.assertEqual((captions.copied, captions.kept), (1, 1))
        self.assertIn("Kept 1 caption file(s) already in the folder.", captions.summary())

    def test_the_same_text_there_is_not_a_difference(self):
        a = self.jpg()
        self.put("a.txt", b"words")
        self.put("a.txt", b"words", self.out)
        items = [ImageItem(a)]
        self.assertFalse(plan_captions(items, output_paths(items, self.out), self.out).differ)

    def test_a_leftover_caption_of_another_picture_is_reported(self):
        a = self.jpg()
        self.put("a.txt", b"someone else's", self.out)
        _, captions, _ = self.save_all([a])
        self.assertEqual((self.out / "a.txt").read_bytes(), b"someone else's")
        self.assertIn("1 picture(s) had no caption of their own", captions.summary())

    def test_a_source_s_caption_is_never_written_over(self):
        a, t = self.jpg("a.jpg"), self.put("b.tif", _tiff(_rgb()))
        self.put("a.txt", b"caption a")
        self.put("b.txt", b"caption b")
        dests, captions, _ = self.save_all([a, t], out=self.src)
        self.assertEqual([d.name for d in dests], ["a_prepared.jpg", "b_prepared.png"])
        self.assertEqual((self.src / "a.txt").read_bytes(), b"caption a")
        self.assertEqual((self.src / "a_prepared.txt").read_bytes(), b"caption a")
        self.assertEqual((self.src / "b_prepared.txt").read_bytes(), b"caption b")

        # the source picture was deleted meanwhile: its caption is still not a destination
        a.unlink()
        other = self.tmp / "other"
        other.mkdir()
        twin = self.put("a.png", cv2.imencode(".png", _rgb())[1].tobytes(), other)
        self.put("a.txt", b"caption of the twin", other)
        items = [ImageItem(a), ImageItem(twin)]
        dests = [self.src / "a_new.jpg", self.src / "a.png"]
        self.assertNotIn(dests[1], plan_captions(items, dests, self.src).copy)

    def test_a_link_in_the_folder_to_a_source_s_caption_is_not_written_through(self):
        a, b = self.jpg("a.jpg"), self.jpg("b.jpg", 2)
        self.put("a.txt", b"caption a")
        theirs = self.put("b.txt", b"caption b")
        try:
            os.symlink(theirs, self.out / "a.txt")
        except OSError:
            self.skipTest("this account can't make symbolic links")
        items = [ImageItem(a)]
        captions = plan_captions(items, output_paths(items, self.out), self.out, [b])
        self.assertEqual(captions.copy, {})

    def test_a_caption_edited_after_the_plan_is_kept(self):
        a = self.jpg("a.jpg")
        self.put("a.txt", b"words")
        there = self.put("a.txt", b"words", self.out)
        items = [ImageItem(a)]
        dests = output_paths(items, self.out)
        captions = plan_captions(items, dests, self.out)
        there.write_bytes(b"edited meanwhile")
        self.assertIsNone(captions.carry(dests[0]))
        self.assertEqual(there.read_bytes(), b"edited meanwhile")
        self.assertEqual((captions.copied, captions.kept), (0, 1))

    def test_names_windows_keeps_apart_do_not_share_a_caption(self):
        sharp, plain = self.src / "stra\u00dfe.jpg", self.src / "strasse.jpg"
        self.put("strasse.txt", b"words")
        with mock.patch.object(batch.sys, "platform", "win32"):
            self.assertEqual(list(batch.find_captions([sharp, plain])), [plain])

    def test_each_source_folder_is_listed_once(self):
        pictures = [self.src / f"{i}.jpg" for i in range(100)]
        with mock.patch.object(os, "scandir", wraps=os.scandir) as scandir:
            batch.find_captions(pictures)
        self.assertEqual(scandir.call_count, 1)


class _Answers(_Dir):
    """Presses a button by its text in boxes with buttons of their own; records what boxes and questions said."""

    def setUp(self):
        super().setUp()
        self.press, self.boxes, self.asked, self.defaults = None, [], [], []
        self.yes = QMessageBox.Yes
        test = self

        def exec_(box):
            test.boxes.append(box.text())
            if box.windowTitle() == "Replace files?" or box.text().count("caption file(s) with other text"):
                test.defaults.append((box.defaultButton().text(), box.escapeButton().text().lstrip("&")))
            return 0

        def clicked(box):
            return next((b for b in box.buttons() if b.text().lstrip("&") == test.press), None)

        def question(_parent, _title, text, *a):
            test.asked.append(text)
            return test.yes

        for target, name, new in ((QMessageBox, "exec", exec_), (QMessageBox, "clickedButton", clicked),
                                  (QMessageBox, "question", staticmethod(question)),
                                  (QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(self.out))),
                                  (ai_mask, "find", lambda img, *a, **k: (np.ones(img.shape[:2], bool), [0.9]))):
            p = mock.patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)
        self.picture = self.jpg()
        self.put("a.txt", b"new words")

    def existing(self):
        self.put("a.jpg", b"old picture", self.out)
        self.put("a.txt", b"edited words", self.out)

    def check_answers(self, run):
        for press, picture, caption in (("Cancel", b"old picture", b"edited words"),
                                        ("Keep the captions there", None, b"edited words"),
                                        ("Replace both", None, b"new words")):
            self.existing()
            self.press = press
            self.boxes.clear()
            run()
            self.assertIn("1 picture file(s) and 1 caption file(s) with other text", self.boxes[0])
            self.assertIn("would be lost", self.boxes[0])
            self.assertEqual((self.out / "a.txt").read_bytes(), caption, press)
            self.assertEqual((self.out / "a.jpg").read_bytes() == b"old picture", picture is not None, press)
            if press == "Cancel":
                self.assertEqual(len(self.boxes), 1)
            else:
                done = self.boxes[-1]
                self.assertIn("Kept 1 caption" if caption == b"edited words" else "Copied 1 caption", done)
        self.assertEqual(self.defaults[0], ("Keep the captions there", "Cancel"))
        self.assertEqual(self.asked, [])

        # no caption differs: today's question, or none
        self.boxes.clear()
        run()
        self.assertEqual(self.asked, ["1 file(s) with the same name already exist in that folder. Replace them?"])
        (self.out / "a.jpg").unlink()
        self.asked.clear()
        run()
        self.assertEqual(self.asked, [])

    def test_captions_alone_are_counted_without_pictures(self):
        self.put("a.txt", b"edited words", self.out)
        captions = plan_captions([ImageItem(self.picture)], [self.out / "a.jpg"], self.out)
        self.press = None
        self.assertFalse(saving.confirm_replace(None, [self.out / "a.jpg"], captions))
        self.assertTrue(self.boxes[0].startswith("1 caption file(s) with other text are already"))

    def test_save_all(self):
        win = MainWindow()
        self.addCleanup(win.close)
        win.add_paths([str(self.picture)])

        def run():
            win._save_all()
            _wait(lambda: win._saver is None)

        self.check_answers(run)

    def test_auto_crop(self):
        dlg = AutoCropDialog([ImageItem(self.picture)], ZERO, "balanced")
        self.addCleanup(lambda: dlg.done(0))
        dlg.prompt.setText("dog")

        def run():
            dlg._crop()
            _wait(lambda: dlg._cropper is None)

        self.check_answers(run)


class Setting(_Dir):
    def test_saved_shown_in_both_places_and_damaged_is_training(self):
        self.assertEqual(saving.stored_file_types(), batch.TRAINING)
        for damaged in ("nonsense", 7, ["keep", "keep"], ""):
            _settings.setValue("file_types", damaged)
            self.assertEqual(saving.stored_file_types(), batch.TRAINING, damaged)
        win = MainWindow()
        self.addCleanup(win.close)
        self.assertEqual(win.file_types.currentText(), "Training-ready")
        self.assertEqual([win.file_types.itemText(i) for i in range(2)],
                         ["Training-ready", "Keep each picture's type"])
        dlg = AutoCropDialog([ImageItem(self.jpg())], ZERO, "balanced")
        dlg.file_types.setCurrentIndex(1)
        dlg.done(0)
        self.assertEqual(_settings.value("file_types"), batch.KEEP)
        win.file_types.refresh()
        self.assertEqual(win.file_types.value(), batch.KEEP)
        win.file_types.setCurrentIndex(0)
        self.assertEqual(saving.stored_file_types(), batch.TRAINING)

    def test_the_window_shows_what_was_picked_on_the_auto_crop_screen(self):
        from rulz.ui import main_window

        win = MainWindow()
        self.addCleanup(win.close)
        win.add_paths([str(self.jpg())])

        def exec_(dlg):
            dlg.file_types.setCurrentIndex(1)
            dlg.done(0)

        with mock.patch.object(main_window, "ensure_crop_ready", return_value=True), \
                mock.patch.object(AutoCropDialog, "exec", exec_), \
                mock.patch.object(ai_mask, "warm_up_task", return_value=lambda: None):
            win._auto_crop()
        self.assertEqual(win.file_types.value(), batch.KEEP)


class Wheel(_Dir):
    def test_the_mouse_wheel_does_not_change_the_choice(self):
        box = saving.FileTypesBox()
        event = mock.Mock()
        box.wheelEvent(event)
        event.ignore.assert_called_once_with()
        self.assertEqual(box.value(), batch.TRAINING)


class WorkflowCommand(_Dir):
    """jobs.Prepare in this process, with a stand-in for the shared job (the whole program is in test_jobs.py)."""

    def test_tiff_becomes_png_and_captions_are_left_alone(self):
        data = {"0001.tif": _tiff(_rgb()), "0002.jfif": cv2.imencode(".jpg", _rgb())[1].tobytes()}
        for name, raw in data.items():
            self.put(name, raw)
        self.put("0001.txt", b"words")
        work = self.tmp / "work"
        work.mkdir()
        items = [SimpleNamespace(id=n[:4], file=n) for n in data]
        placed = {}
        request = {"settings": {"cropAround": "", "notFound": "leave-out", "cleanUp": "none"}}
        job = SimpleNamespace(
            settings=request["settings"], request=request, work=work, finished=set(),
            source=SimpleNamespace(items=items, folder=self.src, read=lambda item: data[item.file]),
            progress=lambda *a: None, check_stop=lambda: None, done=lambda *a: None,
            leave_out=lambda *a: self.fail(a[1]),
            place=lambda name, tmp: placed.__setitem__(name, tmp.read_bytes()))
        jobs.Prepare().run(job)
        self.assertEqual(sorted(placed), ["0001.png", "0002.jpg"])
        self.assertEqual(placed["0001.png"][:8], PNG)
        self.assertEqual(placed["0002.jpg"], data["0002.jfif"])

    def test_the_disk_estimate_leaves_room_for_the_png(self):
        self.put("0001.tif", bytes(3 * 2 ** 20))
        self.put("0002.jpg", bytes(1 * 2 ** 20))
        items = [SimpleNamespace(id="0001", file="0001.tif"), SimpleNamespace(id="0002", file="0002.jpg")]
        request = {"settings": {"cropAround": "", "notFound": "leave-out", "cleanUp": "none"}}
        check = jobs.Prepare().check(request, SimpleNamespace(folder=self.src, items=items))
        self.assertEqual(check.disk_mb, 3 * 10 + 1 * 2)


if __name__ == "__main__":
    unittest.main()
