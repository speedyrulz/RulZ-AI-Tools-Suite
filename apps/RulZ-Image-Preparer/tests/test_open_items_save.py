"""Tests for the open items of saving: camera details (EXIF) in re-saved pictures without GPS, thumbnails or maker
notes; TIFF color profiles; writing through links in the output folder; leftover .part files; and Cancel during a
Best quality picture (QT_QPA_PLATFORM=offscreen python -m unittest discover tests). Settings go to a temporary
file, never the registry."""
import importlib.util
import os
import struct
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import cv2
import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from rulz import ai_jpeg, config, imageio

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.crop import CropSettings  # noqa: E402
from rulz.ui.auto_crop import CropAll, FindSettings, Found  # noqa: E402
from rulz.ui.workers import ImageItem, SaveAll  # noqa: E402

app = QApplication.instance() or QApplication([])

try:
    from PIL import Image
except ImportError:  # Pillow comes with the Auto crop extras only
    Image = None

HAVE_TORCH = importlib.util.find_spec("torch") is not None
try:  # not in the app's requirements (nor on CI)
    import tifffile  # noqa: F401
    HAVE_TIFFFILE = True
except ImportError:
    HAVE_TIFFFILE = False
ZERO = {"color": 0, "jpeg": 0, "detail": 0}
COLOR = {"color": 40, "jpeg": 0, "detail": 0}  # forces a re-save of a color picture

# Planted in places a re-saved picture must never carry
MARKERS = (b"SECRETGPS1", b"SECRETGPS2", b"SECRETTHUMBJPG", b"SECRETSTRIP", b"SECRETMAKER", b"SECRETXMP",
           b"SECRETSERIAL", b"SECRETUNIQUE", b"SECRETCOMMENT", b"SECRETINTEROP", b"SECRETDESC", b"SECRETNUL",
           b"SECRETLONG")


def _picture(h=40, w=60, channels=3, seed=1):
    img = np.random.default_rng(seed).integers(0, 256, (h, w, channels), dtype=np.uint8)
    img[:10, :10] = (0, 0, 255)[:channels] if channels == 3 else img[:10, :10]
    return img


class _Exif:
    """Hand-made EXIF blocks (TIFF structure) for the tests, kept apart from the app's own writer."""

    def __init__(self, bo):
        self.bo = bo
        self.buf = bytearray((b"II*\0" if bo == "<" else b"MM\0*") + bytes(4))

    def put(self, raw: bytes) -> int:
        if len(self.buf) % 2:
            self.buf += b"\0"
        at = len(self.buf)
        self.buf += raw
        return at

    def ifd(self, entries, next_ifd=0) -> int:
        """entries: (tag, type, count, value bytes in this byte order); returns the IFD's offset."""
        cells = []
        for tag, typ, count, raw in sorted(entries):
            cell = raw.ljust(4, b"\0") if len(raw) <= 4 else struct.pack(self.bo + "I", self.put(raw))
            cells.append(struct.pack(self.bo + "HHI", tag, typ, count) + cell)
        return self.put(struct.pack(self.bo + "H", len(cells)) + b"".join(cells) + struct.pack(self.bo + "I", next_ifd))

    def done(self, first: int) -> bytes:
        struct.pack_into(self.bo + "I", self.buf, 4, first)
        return bytes(self.buf)


def _fixture(bo="<", orientation=1) -> bytes:
    """A camera's EXIF with everything a re-saved picture must drop: GPS, maker note, IFD1 thumbnails (JPEG and
    strips), XMP, comments, serial and unique IDs, an Interop IFD, text after a NUL and an over-long value."""
    t = _Exif(bo)

    def p(fmt, *v):
        return struct.pack(bo + fmt, *v)

    def asc(s):
        return 2, len(s) + 1, s + b"\0"

    gps = t.ifd([(0x0001, 2, 2, b"N\0"), (0x0002, 5, 3, p("6I", 51, 1, 30, 1, 12, 1)),
                 (0x0012, *asc(b"SECRETGPS1")), (0x001B, 7, 10, b"SECRETGPS2")])
    interop = t.ifd([(0x0001, *asc(b"R98")), (0x0002, 7, 13, b"SECRETINTEROP")])
    exif = t.ifd([
        (0x9003, *asc(b"2024:05:06 07:08:09")), (0x829D, 5, 1, p("2I", 28, 10)), (0x8827, 3, 1, p("H", 400)),
        (0x829A, 5, 1, p("2I", 1, 250)), (0x9204, 10, 1, p("2i", -1, 3)), (0xA434, *asc(b"Lens 50mm")),
        (0xA432, 5, 4, p("8I", 50, 1, 50, 1, 18, 10, 18, 10)),
        (0x927C, 7, 33, b"SECRETMAKER" * 3), (0x9286, 7, 21, b"ASCII\0\0\0SECRETCOMMENT"),
        (0xA420, *asc(b"SECRETUNIQUE")), (0xA431, *asc(b"SECRETSERIAL")), (0xA005, 4, 1, p("I", interop)),
    ])
    thumb = t.put(b"\xff\xd8SECRETTHUMBJPG\xff\xd9")
    strip = t.put(b"SECRETSTRIP" * 4)
    ifd1 = t.ifd([(0x0103, 3, 1, p("H", 6)), (0x0201, 4, 1, p("I", thumb)), (0x0202, 4, 1, p("I", 18)),
                  (0x0111, 4, 1, p("I", strip)), (0x0117, 4, 1, p("I", 44))])
    ifd0 = t.ifd([
        (0x010F, 2, 18, b"MarkCam\0SECRETNUL\0"), (0x0110, *asc(b"Model X100")), (0x0112, 3, 1, p("H", orientation)),
        (0x013B, *asc(b"SECRETLONG" * 30)), (0x010E, *asc(b"SECRETDESC")), (0x02BC, 1, 19, b"<x>SECRETXMP</x>\0\0\0"),
        (0x8769, 4, 1, p("I", exif)), (0x8825, 4, 1, p("I", gps)),
    ], next_ifd=ifd1)
    return t.done(ifd0)


def _jpeg_with(img, tiff: bytes) -> bytes:
    buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    at = 4 + struct.unpack_from(">H", buf, 4)[0]  # after the JFIF header
    body = b"Exif\0\0" + tiff
    return buf[:at] + b"\xff\xe1" + struct.pack(">H", 2 + len(body)) + body + buf[at:]


def _png_with(img, tiff: bytes) -> bytes:
    buf = cv2.imencode(".png", img)[1].tobytes()
    at = 8 + 12 + struct.unpack_from(">I", buf, 8)[0]  # after IHDR
    chunk = struct.pack(">I", len(tiff)) + b"eXIf" + tiff + struct.pack(">I", zlib.crc32(b"eXIf" + tiff))
    return buf[:at] + chunk + buf[at:]


def _webp_with(img, tiff: bytes, path: Path) -> None:
    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(path, lossless=True, exif=tiff)


def _profile(space=b"RGB ", size=3001):
    """A stand-in ICC profile: the header fields that matter here, then filler (odd size on purpose)."""
    head = bytearray(128)
    head[0:4] = size.to_bytes(4, "big")
    head[16:20] = space
    head[20:24] = b"XYZ "
    head[36:40] = b"acsp"
    return bytes(head) + bytes(4) + bytes((i * 7) % 251 for i in range(size - 132))


class _Dir(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def sources(self, tiff: bytes, img=None):
        """The same picture and EXIF as a JPEG, a PNG and (with Pillow) a WebP source."""
        img = _picture() if img is None else img
        out = []
        (self.tmp / "src.jpg").write_bytes(_jpeg_with(img, tiff))
        out.append(self.tmp / "src.jpg")
        (self.tmp / "src.png").write_bytes(_png_with(img, tiff))
        out.append(self.tmp / "src.png")
        if Image is not None:
            _webp_with(img, tiff, self.tmp / "src.webp")
            out.append(self.tmp / "src.webp")
        return out

    def assert_clean(self, path: Path, what: str):
        data = path.read_bytes()
        for m in MARKERS:
            self.assertNotIn(m, data, f"{what}: {m!r}")
        self.assertIsNotNone(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED), what)

    def assert_camera_info(self, path: Path, what: str, size):
        kept = imageio.camera_exif(path)
        self.assertIsNotNone(kept, what)
        ifd0, sub = kept
        self.assertEqual(ifd0[0x010F][2], b"MarkCam\0", what)
        self.assertEqual(ifd0[0x0110][2], b"Model X100\0", what)
        self.assertEqual(sub[0x9003][2], b"2024:05:06 07:08:09\0", what)
        if Image is not None:
            with Image.open(path) as im:
                ex = im.getexif()
                self.assertEqual(ex.get(0x010F), "MarkCam", what)
                self.assertEqual(ex.get(0x0110), "Model X100", what)
                self.assertEqual(ex.get(0x0112), 1, what)
                self.assertNotIn(0x8825, ex, what)
                sub = ex.get_ifd(0x8769)
                self.assertEqual(sub.get(0x9003), "2024:05:06 07:08:09", what)
                self.assertEqual(float(sub.get(0x829D)), 2.8, what)
                self.assertEqual(sub.get(0x8827), 400, what)
                self.assertEqual((sub.get(0xA002), sub.get(0xA003)), (size[1], size[0]), what)
                for tag in (0x927C, 0x9286, 0xA420, 0xA431, 0xA005):
                    self.assertNotIn(tag, sub, f"{what}: {tag:#x}")


class ExifTests(_Dir):
    def test_the_fixture_carries_every_marker(self):
        """So the 'not in the output' checks below mean something."""
        for bo in "<>":
            for src in self.sources(_fixture(bo)):
                data = src.read_bytes()
                for m in MARKERS:
                    self.assertIn(m, data, f"{src.name} {bo}: {m!r}")

    def test_kept_tags_from_every_source_and_byte_order(self):
        for bo in "<>":
            for src in self.sources(_fixture(bo)):
                kept = imageio.camera_exif(src)
                self.assertIsNotNone(kept, f"{src.name} {bo}")
                ifd0, sub = kept
                self.assertEqual(sorted(ifd0), [0x010F, 0x0110], f"{src.name} {bo}")  # Artist too long: dropped
                self.assertEqual(sorted(sub), [0x829A, 0x829D, 0x8827, 0x9003, 0x9204, 0xA432, 0xA434])
                self.assertEqual(sub[0x9204], (10, 1, struct.pack("<2i", -1, 3)))  # rewritten little-endian

    def test_resaved_pictures_keep_camera_info_and_nothing_else(self):
        img = _picture()
        for bo in "<>":
            for src in self.sources(_fixture(bo), img):
                for ext in (".jpg", ".png", ".webp"):
                    what = f"{src.name} {bo} -> {ext}"
                    dst = self.tmp / f"out{ext}"
                    imageio.save(dst, imageio.load(src), imageio.icc_profile(src), imageio.camera_exif(src))
                    self.assert_clean(dst, what)
                    self.assert_camera_info(dst, what, img.shape[:2])
                    # read back by our own parser: the same tags as the source's
                    self.assertEqual(imageio.camera_exif(dst), imageio.camera_exif(src), what)

    def test_no_exif_in_bmp_and_tiff_outputs(self):
        src = self.sources(_fixture())[0]
        for ext in (".bmp", ".tif"):
            dst = self.tmp / f"out{ext}"
            imageio.save(dst, imageio.load(src), None, imageio.camera_exif(src))
            self.assert_clean(dst, ext)
            self.assertNotIn(b"MarkCam", dst.read_bytes(), ext)

    def test_save_all_keeps_camera_info(self):
        img = _picture()
        for bo in "<>":
            for src in self.sources(_fixture(bo), img):
                for ext in (".jpg", ".png", ".webp"):
                    what = f"Save all {src.name} {bo} -> {ext}"
                    dst = self.tmp / f"saved{ext}"
                    done = {}
                    saver = SaveAll([(src, dst, COLOR, None)], "balanced")
                    saver.finished_all.connect(lambda n, e: done.update(saved=n, errors=e))
                    saver.run()
                    self.assertEqual(done, {"saved": 1, "errors": []}, what)
                    self.assert_clean(dst, what)
                    self.assert_camera_info(dst, what, img.shape[:2])

    def test_auto_crop_keeps_camera_info(self):
        img = _picture(80, 120)
        for bo in "<>":
            for src in self.sources(_fixture(bo), img):
                for ext in (".jpg", ".png", ".webp"):
                    what = f"Crop {src.name} {bo} -> {ext}"
                    dst = self.tmp / f"crop{ext}"
                    mask = np.zeros((80, 120), bool)
                    mask[20:60, 30:90] = True
                    jobs = [(ImageItem(src), dst, None, Found.of(mask, [0.9], (80, 120)))]
                    done = {}
                    worker = CropAll(jobs, FindSettings("thing"), CropSettings(aspect_limit="off", padding_percent=0),
                                     "balanced")
                    worker.finished_all.connect(lambda s, e, err: done.update(saved=s, empty=e, errors=err))
                    worker.run()
                    self.assertEqual(done, {"saved": 1, "empty": [], "errors": []}, what)
                    self.assert_clean(dst, what)
                    self.assert_camera_info(dst, what, (40, 60))

    def test_unchanged_copies_still_keep_everything(self):
        src = self.sources(_fixture())[0]
        dst = self.tmp / "copy.jpg"
        SaveAll([(src, dst, ZERO, None)], "balanced").run()
        self.assertEqual(dst.read_bytes(), src.read_bytes())

    def test_a_rotated_source_is_not_rotated_twice(self):
        img = _picture()  # stored 40 x 60; orientation 6 shows it 60 x 40
        for src in self.sources(_fixture("<", orientation=6), img):
            shown = imageio.load(src)
            self.assertEqual(shown.shape[:2], (60, 40), src.name)
            for ext in (".jpg", ".png", ".webp"):
                dst = self.tmp / f"rot{ext}"
                SaveAll([(src, dst, COLOR, None)], "balanced").run()
                self.assertEqual(imageio.load(dst).shape[:2], (60, 40), f"{src.name} -> {ext}")
                self.assertEqual(imageio._orientation(imageio.read(dst)) if ext != ".jpg"
                                 else imageio._jpeg_orientation(imageio.read(dst)), 1, f"{src.name} -> {ext}")
                self.assertIsNotNone(imageio.camera_exif(dst), f"{src.name} -> {ext}")

    def test_orientation_alone_is_not_kept(self):
        t = _Exif("<")
        tiff = t.done(t.ifd([(0x0112, 3, 1, struct.pack("<H", 6))]))
        src = self.sources(tiff)[0]
        self.assertIsNone(imageio.camera_exif(src))
        dst = self.tmp / "o.jpg"
        SaveAll([(src, dst, COLOR, None)], "balanced").run()
        self.assertNotIn(b"Exif\0\0", dst.read_bytes())

    def test_damaged_exif_gives_no_exif_and_no_crash(self):
        good = _fixture()
        damaged = [
            good[:20],  # cut short
            good[:4] + struct.pack("<I", 10 ** 6) + good[8:],  # first IFD past the end
            b"XX" + good[2:],  # no byte order
        ]
        # an Exif IFD pointer far past the end
        t = _Exif("<")
        damaged.append(t.done(t.ifd([(0x010F, 2, 4, b"Cam\0"), (0x8769, 4, 1, struct.pack("<I", 99999))])))
        # a value offset past the end
        t = _Exif("<")
        damaged.append(t.done(t.ifd([(0x010F, 2, 4, b"Cam\0"), (0x0110, 2, 9, struct.pack("<I", 99999))])))
        for n, tiff in enumerate(damaged):
            src = self.sources(tiff)[0]
            self.assertIsNone(imageio.camera_exif(src), n)
            dst = self.tmp / "d.jpg"
            done = {}
            saver = SaveAll([(src, dst, COLOR, None)], "balanced")
            saver.finished_all.connect(lambda s, e: done.update(saved=s, errors=e))
            saver.run()
            self.assertEqual(done, {"saved": 1, "errors": []}, n)
            self.assertNotIn(b"Exif\0\0", dst.read_bytes(), n)
        rng = np.random.default_rng(5)
        img = _picture()
        for n in range(300):  # random damage never raises, and never lets a marker through
            raw = bytearray(good)
            for i in rng.integers(0, len(raw), 6):
                raw[i] = int(rng.integers(0, 256))
            kept = imageio.camera_exif(np.frombuffer(_jpeg_with(img, bytes(raw)), np.uint8))
            for ext in (".jpg", ".png", ".webp"):
                dst = self.tmp / f"fuzz{ext}"
                imageio.save(dst, img, None, kept)
                data = dst.read_bytes()
                for m in (b"SECRETGPS", b"SECRETTHUMB", b"SECRETSTRIP", b"SECRETMAKER", b"SECRETXMP"):
                    self.assertNotIn(m, data, n)


class TiffProfileTests(_Dir):
    def _cases(self):
        rng = np.random.default_rng(4)
        return (("rgb8.tif", rng.integers(0, 256, (30, 50, 3), dtype=np.uint8), _profile()),
                ("rgba16.tiff", rng.integers(0, 65536, (30, 50, 4), dtype=np.uint16), _profile()),
                ("gray8.tif", rng.integers(0, 256, (30, 50), dtype=np.uint8), _profile(b"GRAY", 4000)))

    def test_the_profile_is_written_and_read_back(self):
        from PySide6.QtGui import QImage, QImageReader

        self.assertIn(b"tiff", [bytes(f) for f in QImageReader.supportedImageFormats()])
        for name, img, icc in self._cases():
            dst, plain = self.tmp / name, self.tmp / f"plain_{name}"
            imageio.save(dst, img, icc)
            imageio.save(plain, img)
            self.assertEqual(imageio.icc_profile(dst), icc, name)
            self.assertIsNone(imageio.icc_profile(plain), name)
            got = cv2.imdecode(np.fromfile(str(dst), np.uint8), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(got, img, err_msg=name)
            np.testing.assert_array_equal(imageio.load(dst), imageio.load(plain), err_msg=name)
            # another reader: Qt's TIFF plugin
            reader = QImageReader(str(dst))
            q = reader.read()
            self.assertFalse(q.isNull(), f"{name}: {reader.errorString()}")
            self.assertEqual((q.height(), q.width()), img.shape[:2], name)
            if img.dtype == np.uint8 and img.ndim == 3:
                q = q.convertToFormat(QImage.Format_RGB888)
                arr = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())[:, :q.width() * 3]
                np.testing.assert_array_equal(arr.reshape(img.shape)[:, :, ::-1], img, err_msg=name)
            if Image is not None:
                with Image.open(dst) as im:
                    self.assertEqual(im.info.get("icc_profile"), icc, name)

    @unittest.skipIf(Image is None or not HAVE_TIFFFILE, "needs Pillow and tifffile to write TIFF sources")
    def test_profiles_of_tiff_sources_are_read_in_both_byte_orders(self):
        import tifffile

        img = _picture()
        icc = _profile()
        src = self.tmp / "pil.tif"
        Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(src, icc_profile=icc)
        self.assertEqual(imageio.icc_profile(src), icc)
        for order in "<>":
            src = self.tmp / f"tf{order == '>'}.tif"
            tifffile.imwrite(src, img[:, :, ::-1], byteorder=order, photometric="rgb",
                             extratags=[(34675, 7, len(icc), icc, True)])
            self.assertEqual(imageio.icc_profile(src), icc, order)
        src = self.tmp / "big.tif"
        tifffile.imwrite(src, img[:, :, ::-1], bigtiff=True, photometric="rgb", extratags=[(34675, 7, len(icc), icc, True)])
        self.assertIsNone(imageio.icc_profile(src))  # BigTIFF: not read

    @unittest.skipUnless(HAVE_TIFFFILE, "needs tifffile to write BigTIFF and multi-page files")
    def test_bigtiff_and_several_pages_get_no_profile(self):
        import tifffile

        img = _picture()
        for kw in ({"bigtiff": True}, {}):
            path = self.tmp / "x.tif"
            pages = [img, img] if not kw else [img]
            with tifffile.TiffWriter(path, **kw) as w:
                for p in pages:
                    w.write(p, photometric="rgb")
            buf = path.read_bytes()
            self.assertEqual(imageio._tiff_with_icc(buf, _profile()), buf, kw)

    def test_save_all_keeps_a_tiff_profile(self):
        src = self.tmp / "src.tif"
        imageio.save(src, _picture(), _profile())
        dst = self.tmp / "out.tif"
        SaveAll([(src, dst, COLOR, None)], "balanced").run()
        self.assertEqual(imageio.icc_profile(dst), _profile())


class LinkTests(_Dir):
    def test_a_link_in_the_output_folder_is_written_through(self):
        """The link check is mocked here: this PC's account can't make symbolic links."""
        real, link = self.tmp / "real" / "a.png", self.tmp / "out" / "a.png"
        real.parent.mkdir()
        link.parent.mkdir()
        real.write_bytes(b"old")
        islink, realpath = os.path.islink, os.path.realpath
        with mock.patch("os.path.islink", lambda p: os.fspath(p) == os.fspath(link) or islink(p)), \
                mock.patch("os.path.realpath", lambda p, *a, **k: os.fspath(real) if os.fspath(p) == os.fspath(link)
                           else realpath(p, *a, **k)):
            imageio.save(link, _picture())
        self.assertFalse(link.exists())  # the "link" itself wasn't replaced by a plain file
        np.testing.assert_array_equal(imageio.load(real), _picture())
        self.assertEqual(sorted(p.name for p in real.parent.iterdir()), ["a.png"])  # no side file left

    def test_a_plain_file_is_not_resolved(self):
        """Resolving costs ~20 ms a file on Windows: only a link is."""
        target = self.tmp / "a.png"
        with mock.patch("os.path.realpath", side_effect=AssertionError("resolved")):
            imageio.save(target, _picture())
        self.assertTrue(target.exists())

    def test_a_real_symlink_is_written_through(self):
        real = self.tmp / "real.png"
        real.write_bytes(b"old")
        link = self.tmp / "link.png"
        try:
            os.symlink(real, link)
        except (OSError, NotImplementedError):
            self.skipTest("this account can't make symbolic links")
        imageio.save(link, _picture())
        self.assertTrue(link.is_symlink())
        np.testing.assert_array_equal(imageio.load(real), _picture())


class PartFileTests(_Dir):
    def _make(self):
        out = self.tmp / "out"
        (out / "sub").mkdir(parents=True)
        old = time.time() - 2 * 3600
        hexa = "0123456789abcdef" * 2
        files = {
            "old": out / f".photo.{hexa}.part",
            "dots": out / f".my.photo.v2.{hexa}.part",
            "fresh": out / f".fresh.{hexa}.part",
            "other": out / ".photo.part",
            "plain": out / "photo.jpg",
            "sub": out / "sub" / f".photo.{hexa}.part",
        }
        for key, p in files.items():
            p.write_bytes(b"x")
            if key != "fresh":
                os.utime(p, (old, old))
        folder = out / f".dir.{hexa}.part"
        folder.mkdir()
        os.utime(folder, (old, old))
        files["dir"] = folder
        return out, files

    def _check(self, files):
        self.assertFalse(files["old"].exists())
        self.assertFalse(files["dots"].exists())
        for key in ("fresh", "other", "plain", "sub", "dir"):
            self.assertTrue(files[key].exists(), key)

    def test_save_all_removes_old_part_files(self):
        out, files = self._make()
        src = self.tmp / "a.png"
        imageio.save(src, _picture())
        SaveAll([(src, out / "a.png", ZERO, None)], "balanced").run()
        self._check(files)
        self.assertTrue((out / "a.png").exists())

    def test_crop_removes_old_part_files(self):
        out, files = self._make()
        src = self.tmp / "a.png"
        imageio.save(src, _picture())
        jobs = [(ImageItem(src), out / "a.png", None, Found.of(np.ones((40, 60), bool), [0.9], (40, 60)))]
        CropAll(jobs, FindSettings("thing"), CropSettings(aspect_limit="off", padding_percent=0), "balanced").run()
        self._check(files)
        self.assertTrue((out / "a.png").exists())

    def test_errors_are_ignored(self):
        imageio.remove_stale_parts(self.tmp / "not there")
        with mock.patch("os.scandir", side_effect=PermissionError("no")):
            imageio.remove_stale_parts(self.tmp)


class _CancellingNet:
    """Stands in for FBCNN: returns its input, and presses Cancel during the first tile."""

    def __init__(self):
        self.calls, self.worker = 0, None

    def __call__(self, t, qf):
        self.calls += 1
        self.worker.cancel()
        return t


@unittest.skipUnless(HAVE_TORCH, "needs PyTorch")
class CancelTests(_Dir):
    def setUp(self):
        super().setUp()
        import torch

        self.net = _CancellingNet()
        self.saved = ai_jpeg._model
        ai_jpeg._model = (self.net, torch.device("cpu"))  # never _load(): no GPU, no weights
        self.status = mock.patch.object(ai_jpeg, "status", lambda: ai_jpeg.READY)
        self.status.start()
        self.src = self.tmp / "big.png"
        imageio.save(self.src, _picture(800, 800))  # 4 tiles of 768 with overlap

    def tearDown(self):
        self.status.stop()
        ai_jpeg._model, ai_jpeg._release_pending = self.saved, False
        super().tearDown()

    def _lock_free(self):
        self.assertTrue(ai_jpeg._lock.acquire(blocking=False))
        ai_jpeg._lock.release()

    def test_save_all_stops_mid_picture(self):
        dst = self.tmp / "out" / "big.png"
        dst.parent.mkdir()
        saver = SaveAll([(self.src, dst, {"color": 0, "jpeg": 50, "detail": 0}, None)], "best")
        self.net.worker = saver
        done = {}
        saver.finished_all.connect(lambda n, e: done.update(saved=n, errors=e))
        saver.run()
        self.assertEqual(self.net.calls, 1)
        self.assertEqual(done, {"saved": 0, "errors": []})
        self.assertEqual(list(dst.parent.iterdir()), [])
        self._lock_free()

    def test_crop_stops_mid_picture(self):
        dst = self.tmp / "out" / "big.png"
        dst.parent.mkdir()
        jobs = [(ImageItem(self.src), dst, {"color": 0, "jpeg": 50, "detail": 0},
                 Found.of(np.ones((100, 100), bool), [0.9], (800, 800)))]
        worker = CropAll(jobs, FindSettings("thing"), CropSettings(aspect_limit="off", padding_percent=0), "best")
        self.net.worker = worker
        done = {}
        worker.finished_all.connect(lambda s, e, err: done.update(saved=s, empty=e, errors=err))
        worker.run()
        self.assertEqual(self.net.calls, 1)
        self.assertEqual(done, {"saved": 0, "empty": [], "errors": []})
        self.assertEqual(list(dst.parent.iterdir()), [])
        self._lock_free()

    def test_without_cancel_every_tile_runs(self):
        from rulz import filters

        self.net.worker = mock.Mock()
        img = _picture(800, 800)
        filters.process(img, {"color": 0, "jpeg": 50, "detail": 0}, "best")
        self.assertEqual(self.net.calls, 4)


class ReleaseDuringImportTests(unittest.TestCase):
    """The window's closeEvent releases both models, maybe while a warm-up is still in its first `import torch`."""

    def setUp(self):
        from rulz import ai_mask

        self.mods = (ai_jpeg, ai_mask)
        self.saved = [(m._model, m._release_pending) for m in self.mods]

    def tearDown(self):
        for m, (model, pending) in zip(self.mods, self.saved):
            m._model, m._release_pending = model, pending

    def test_drop_with_a_half_imported_torch(self):
        import sys
        import types

        for m in self.mods:
            m._model = object()
            with mock.patch.dict(sys.modules, {"torch": types.ModuleType("torch")}):  # no `cuda` yet
                m.release()
            self.assertIsNone(m._model, m.__name__)

    @unittest.skipUnless(HAVE_TORCH, "needs PyTorch")
    def test_a_release_during_the_import_skips_loading_the_model(self):
        import builtins

        real_import = builtins.__import__
        for m, call in ((ai_jpeg, lambda r: ai_jpeg.remove_artifacts(np.zeros((16, 16, 3), np.float32), 50, r)),
                        (__import__("rulz.ai_mask").ai_mask,
                         lambda r: __import__("rulz.ai_mask").ai_mask.find(np.zeros((16, 16, 3), np.uint8), "x",
                                                                         _released=r))):
            pressed = []

            def importing(name, *a, **k):
                if name == "torch" and not pressed:  # Close pressed while torch is being imported
                    pressed.append(True)
                    m.release()
                return real_import(name, *a, **k)

            loads = []
            with mock.patch.object(m, "_load", side_effect=lambda: loads.append(1) or (_ for _ in ()).throw(
                    AssertionError("loaded"))), mock.patch("builtins.__import__", importing):
                call(m._releases)
            self.assertEqual(pressed, [True], m.__name__)
            self.assertEqual(loads, [], m.__name__)
            self.assertFalse(m._release_pending, m.__name__)


if __name__ == "__main__":
    unittest.main()
