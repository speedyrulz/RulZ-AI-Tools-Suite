"""Audit tests for what a saved picture keeps: transparency under a .jpg name, the colors of CMYK pictures, a gray
picture's profile, a camera's Adobe RGB mark, and lossless WebP files written the quick way. No window, no model."""
import io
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
from PIL import Image, ImageCms
from PySide6.QtCore import QSettings

from rulz import ai_mask, batch, config, imageio, remove

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.crop import CropSettings  # noqa: E402
from rulz.shadows import Stroke  # noqa: E402
from rulz.ui.workers import ImageItem, output_paths  # noqa: E402

ZERO = {"color": 0, "jpeg": 0, "detail": 0}
CLEAN = {"color": 30, "jpeg": 0, "detail": 0}
CROP = CropSettings(aspect_limit="off", padding_percent=0)


def _bytes(image: Image.Image, kind: str, **more) -> bytes:
    out = io.BytesIO()
    image.save(out, kind, **more)
    return out.getvalue()


def _array(data: bytes) -> np.ndarray:
    return np.frombuffer(data, np.uint8)


def _open(path: Path) -> Image.Image:
    """The file read whole first: one that Pillow still has open can't be deleted on Windows."""
    image = Image.open(io.BytesIO(path.read_bytes()))
    image.load()
    return image


def _cutout() -> Image.Image:
    """A thing on a clear background, with a green hidden in the clear part."""
    a = np.zeros((60, 90, 4), np.uint8)
    a[..., 1] = 255
    a[15:45, 20:70] = (200, 120, 90, 255)
    return Image.fromarray(a)


def _icc(kind: bytes, space: bytes, pcs: bytes, tags: dict[bytes, bytes]) -> bytes:
    """A color profile (version 2) of these tags."""
    at, table, body = 132 + 12 * len(tags), b"", b""
    for tag, value in tags.items():
        value += b"\0" * (-len(value) % 4)
        table += tag + struct.pack(">II", at + len(body), len(value))
        body += value
    head = struct.pack(">I4sI", at + len(body), b"\0\0\0\0", 0x02400000) + kind + space + pcs
    head += struct.pack(">6H", 2026, 1, 1, 0, 0, 0) + b"acsp" + bytes(28) + struct.pack(">3i", 63190, 65536, 54061)
    return head.ljust(128, b"\0") + struct.pack(">I", len(tags)) + table + body


WHITE = b"XYZ \0\0\0\0" + struct.pack(">3i", 63190, 65536, 54061)


def _cmyk_icc() -> bytes:
    """A small profile of a printing press: what each mix of full inks looks like on the paper (Lab), in between mixed."""
    inks = {0: (160, 100, 90), 1: (125, 190, 125), 2: (225, 125, 210), 3: (50, 128, 128)}  # cyan, magenta, yellow, black
    corners = b""
    for mix in range(16):  # the first ink changes slowest
        lab = np.array([255.0, 128, 128])
        for ink, seen in inks.items():
            if mix >> (3 - ink) & 1:
                lab = np.array([lab[0] * seen[0] / 255, lab[1] + seen[1] - 128, lab[2] + seen[2] - 128])
        corners += bytes(int(v) for v in np.clip(lab, 0, 255))
    unit = struct.pack(">9i", 65536, 0, 0, 0, 65536, 0, 0, 0, 65536)
    table = b"mft1\0\0\0\0" + bytes((4, 3, 2, 0)) + unit + bytes(range(256)) * 4 + corners + bytes(range(256)) * 3
    return _icc(b"prtr", b"CMYK", b"Lab ", {b"wtpt": WHITE, b"A2B0": table})


def _gray_icc(gamma: float) -> bytes:
    curve = b"curv\0\0\0\0" + struct.pack(">IH", 1, round(gamma * 256))
    return _icc(b"mntr", b"GRAY", b"XYZ ", {b"wtpt": WHITE, b"kTRC": curve})


def _shown(image: Image.Image, icc: bytes) -> np.ndarray:
    """What a program that goes by the profile shows."""
    srgb = ImageCms.createProfile("sRGB")
    got = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(io.BytesIO(icc)), srgb, outputMode="RGB",
                                    renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                    flags=ImageCms.Flags.BLACKPOINTCOMPENSATION)
    return np.asarray(got).astype(int)


class _Dir(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.out = self.tmp / "out"
        self.out.mkdir()

    def save(self, name: str, data: bytes, settings: dict, types=batch.TRAINING) -> Path:
        """As Save all does it."""
        src = self.tmp / name
        src.write_bytes(data)
        png = batch.becomes_png(src, name)
        dst, = output_paths(items := [ImageItem(src)], self.out, file_types=types, as_png=items if png else [])
        batch.save_one(imageio.read(src), name, dst, settings, None, "balanced", as_png=png)
        return dst


class NamedJpg(_Dir):
    """A PNG or WebP that a download named .jpg."""

    def test_transparency_is_kept(self):
        pic = _cutout()
        files = {"PNG": _bytes(pic, "PNG"), "WEBP": _bytes(pic, "WEBP", lossless=True, exact=True),
                 "lossy WEBP": _bytes(pic, "WEBP", quality=90), "TIFF": _bytes(pic, "TIFF"),
                 "palette PNG": _bytes(pic.quantize(8), "PNG")}
        for (kind, data), name, types, settings in ((f, n, t, s) for f in files.items()
                                                    for n in ("a.jpg", "a.JPEG", "a.jfif")
                                                    for t in (batch.TRAINING, batch.KEEP) for s in (ZERO, CLEAN)):
            with self.subTest(kind=kind, name=name, types=types, cleaned=settings is CLEAN):
                dst = self.save(name, data, settings, types)
                saved = _open(dst)
                self.assertEqual((dst.name, saved.format), ("a.png", "PNG"))
                alpha = np.asarray(saved.convert("RGBA"))[..., 3]
                self.assertEqual((alpha[2, 2], alpha[30, 45]), (0, 255))

    def test_a_crop_keeps_it_too(self):
        data = _array(_bytes(_cutout(), "PNG"))
        self.assertTrue(batch.becomes_png(data, "a.jpg"))
        found = batch.Found.of(np.ones((60, 90), bool), [0.9], (60, 90))
        batch.crop_one(data, "a.jpg", self.out / "a.png", batch.FindSettings("x"), CROP, "balanced", found=found,
                       as_png=True)
        self.assertEqual(_open(self.out / "a.png").getpixel((2, 2))[3], 0)

    def test_the_others_keep_their_name(self):
        opaque, full = _cutout().convert("RGB"), _cutout()
        full.putalpha(255)
        extra = struct.pack("<HHI", 0x0152, 3, 1)  # ExtraSamples: 2 is transparency, 0 some mask
        masked = _bytes(_cutout(), "TIFF").replace(extra + b"\2", extra + b"\0")
        self.assertTrue(imageio.has_plain_extra(_array(masked)))
        for kind, data in (("jpg", _bytes(opaque, "JPEG")), ("png", _bytes(opaque, "PNG")),
                           ("png, nothing clear", _bytes(full, "PNG")), ("webp", _bytes(opaque, "WEBP")),
                           ("webp with a profile", _bytes(opaque, "WEBP", icc_profile=_gray_icc(2.2))),
                           ("webp, nothing clear", _bytes(full, "WEBP", lossless=True)), ("tif with a mask", masked)):
            with self.subTest(kind):
                self.assertFalse(batch.becomes_png(_array(data), "a.jpg"))
        with mock.patch.object(imageio, "decode", side_effect=AssertionError):  # and are not decoded for the answer
            for data in (_bytes(opaque, "JPEG"), _bytes(opaque, "PNG"), _bytes(opaque, "WEBP")):
                self.assertFalse(batch.becomes_png(_array(data), "a.jpg"))
        # under a name that can hold transparency nothing changes
        for kind, name in (("PNG", "a.png"), ("WEBP", "a.webp"), ("WEBP", "a.png"), ("TIFF", "a.tif")):
            self.assertFalse(batch.becomes_png(_array(_bytes(_cutout(), kind)), name), (kind, name))


class Cmyk(_Dir):
    ICC = _cmyk_icc()

    def picture(self, h=48, w=64) -> Image.Image:
        """Bands of ink: none, some sky, grass, skin, a dark one."""
        inks = ((0, 0, 0, 0), (60, 25, 5, 0), (65, 35, 90, 20), (10, 32, 42, 0), (70, 65, 65, 70), (0, 90, 90, 10))
        a = np.zeros((h, w, 4), np.uint8)
        for n, ink in enumerate(inks):
            a[n * h // len(inks):(n + 1) * h // len(inks)] = [round(2.55 * v) for v in ink]
        return Image.fromarray(a, "CMYK")

    def near(self, got: np.ndarray, want: np.ndarray, most=4):
        self.assertEqual(got.shape, want.shape)
        self.assertLessEqual(int(np.abs(got.astype(int) - want).max()), most)

    def test_the_colors_are_those_of_the_profile(self):
        pic = self.picture()
        want = _shown(pic, self.ICC)
        for name, data in (("a.jpg", _bytes(pic, "JPEG", quality=100, subsampling=0, icc_profile=self.ICC)),
                           ("a.tif", _bytes(pic, "TIFF", icc_profile=self.ICC)),
                           ("b.tif", _bytes(pic, "TIFF", icc_profile=self.ICC, compression="tiff_lzw"))):
            with self.subTest(name):
                img = imageio.decode(_array(data), name)
                self.near(img[:, :, ::-1], want)
                # more than rounding: OpenCV's own way is far off, so this would not pass without the profile
                plain = cv2.imdecode(_array(data), cv2.IMREAD_COLOR)[:, :, ::-1]
                self.assertGreater(int(np.abs(plain.astype(int) - want).max()), 30)
                dst = self.save(name, data, ZERO)
                saved = _open(dst)
                self.assertEqual((saved.mode, saved.info.get("icc_profile")), ("RGB", None))  # sRGB, which needs none
                self.near(np.asarray(saved), want, 6)

    def test_turned_and_small(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        pic = self.picture(480, 640)
        data = _array(_bytes(pic, "JPEG", quality=100, subsampling=0, icc_profile=self.ICC, exif=exif))
        want = np.rot90(_shown(pic, self.ICC), -1)
        self.near(imageio.decode(data, "a.jpg")[:, :, ::-1], want)
        small = imageio.decode(data, "a.jpg", 100)
        self.assertEqual(small.shape, (160, 120, 3))
        self.near(small[5:-5, 5:-5:20, ::-1], want[22:-20:4, 22:-20:80], 6)
        self.assertEqual(imageio._full_size(data, small), (640, 480))

    def test_without_a_usable_profile_as_before(self):
        pic = self.picture()
        broken = self.ICC[:300]
        plain = cv2.imdecode(_array(_bytes(pic, "JPEG", quality=95)), cv2.IMREAD_COLOR)
        for icc in (None, broken, _gray_icc(2.2)):
            data = _array(_bytes(pic, "JPEG", quality=95, icc_profile=icc))
            np.testing.assert_array_equal(imageio.decode(data, "a.jpg"), plain)

    def test_what_the_remove_brush_filled_in_the_old_colors_is_not_used(self):
        edit = remove.RemoveEdit((Stroke(((0.1, 0.5), (0.9, 0.5)), 0.05),))
        img = np.zeros((48, 64, 3), np.uint8)
        data = _array(_bytes(self.picture(), "JPEG", icc_profile=self.ICC))
        key = remove.patch_key(data, img, edit)
        with mock.patch.object(imageio, "cmyk_profile", return_value=None):
            self.assertNotEqual(key, remove.patch_key(data, img, edit))


class GrayProfile(_Dir):
    def test_gray_with_transparency_looks_the_same(self):
        gray = np.tile(np.arange(256, dtype=np.uint8), (40, 1))
        for gamma in (1.8, 2.2):
            icc = _gray_icc(gamma)
            clear = np.full_like(gray, 255)
            clear[:5] = 0
            data = _bytes(Image.fromarray(np.dstack([gray, clear])), "PNG", icc_profile=icc)
            saved = _open(self.save("a.png", data, CLEAN))
            self.assertEqual(saved.mode, "RGBA")
            got = _shown(saved.convert("RGB"), saved.info["icc_profile"])
            want = _shown(Image.fromarray(gray), icc)
            self.assertLessEqual(int(np.abs(got - want).max()), 1, gamma)

    def test_one_that_does_not_fit_the_picture_is_left_out(self):
        colored = np.full((40, 50, 4), (10, 200, 90, 255), np.uint8)
        imageio.save(self.tmp / "a.png", colored, _gray_icc(2.2))
        self.assertIsNone(imageio.icc_profile(self.tmp / "a.png"))

    def test_one_without_a_plain_curve_is_left_out(self):
        clear = np.full((40, 50, 4), 128, np.uint8)
        good = _gray_icc(2.2)
        for icc in (good[:16] + b"GRAYLab " + good[24:], good.replace(b"kTRC", b"xTRC"), good[:140]):
            self.assertIsNone(imageio._gray_icc_as_rgb(icc))
            imageio.save(self.tmp / "a.png", clear, icc)
            self.assertIsNone(imageio.icc_profile(self.tmp / "a.png"))


class AdobeRgbMark(_Dir):
    def source(self, interop: dict) -> bytes:
        exif = Image.Exif()
        exif[0x010F] = "NIKON"
        exif.get_ifd(0x8769).update({0xA001: 65535, 0x8827: 400, 0xA005: interop})
        noise = np.random.default_rng(2).integers(0, 256, (40, 60, 3), np.uint8)
        return _bytes(Image.fromarray(noise), "JPEG", exif=exif.tobytes())

    @staticmethod
    def interop(path: Path) -> dict:
        return dict(_open(path).getexif().get_ifd(0xA005))

    def test_r03_is_kept_and_nothing_else_of_it(self):
        dst = self.save("_DSC0001.jpg", self.source({1: "R03", 2: b"0100", 0x1001: 4000}), CLEAN)
        self.assertEqual(self.interop(dst), {1: "R03", 2: b"0100"})
        exif = _open(dst).getexif()
        self.assertEqual((exif[0x010F], exif.get_ifd(0x8769)[0xA001], exif.get_ifd(0x8769)[0x8827]),
                         ("NIKON", 65535, 400))
        again = self.save("again.jpg", dst.read_bytes(), CLEAN)  # what it wrote can be read
        self.assertEqual(self.interop(again), {1: "R03", 2: b"0100"})

    def test_others_are_not(self):
        self.assertEqual(self.interop(self.save("a.jpg", self.source({1: "R98", 2: b"0100"}), CLEAN)), {})

    def test_a_damaged_one_costs_nothing_else(self):
        data = self.source({1: "R03", 2: b"0100"})
        at = data.index(struct.pack(">HHI", 0xA005, 4, 1) if b"MM\0*" in data[:40] else struct.pack("<HHI", 0xA005, 4, 1))
        dst = self.save("a.jpg", data[:at + 8] + b"\x7f\x7f\x7f\x7f" + data[at + 12:], CLEAN)
        self.assertEqual((self.interop(dst), _open(dst).getexif()[0x010F]), ({}, "NIKON"))


class QuickWebp(_Dir):
    """OpenCV's lossless WebP takes many seconds for a big photo; one without repeated patterns is written quicker."""

    H, W = 640, 800

    def photo(self) -> np.ndarray:
        rng = np.random.default_rng(5)
        img = cv2.resize(rng.integers(0, 256, (8, 10, 3), np.uint8), (self.W, self.H), interpolation=cv2.INTER_CUBIC)
        return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)

    def page(self) -> np.ndarray:
        img = np.full((self.H, self.W, 3), 245, np.uint8)
        for y in range(30, self.H, 28):
            cv2.putText(img, "The quick brown fox jumps over the lazy dog", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (30, 30, 30), 1, cv2.LINE_AA)
        return img

    def saved(self, img, **more) -> tuple[bytes, bool]:
        """(the file, whether OpenCV wrote it)"""
        real, whole = cv2.imencode, []

        def watched(ext, picture, params=()):
            if ext == ".webp":
                whole.append(picture.shape == img.shape)
            return real(ext, picture, params)

        with mock.patch.object(cv2, "imencode", watched):
            imageio.save(self.tmp / "a.webp", img, **more)
        return (self.tmp / "a.webp").read_bytes(), any(whole)

    def test_a_photo_is_written_the_quick_way_without_loss(self):
        img = self.photo()
        clear = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
        clear[:200, :, 3] = 0
        exif = {0x010F: (2, 4, b"Cam\0")}, {}
        icc = _icc(b"mntr", b"RGB ", b"XYZ ", {b"wtpt": WHITE})
        for name, pic in (("opaque", img), ("clear", clear)):
            with self.subTest(name):
                data, by_opencv = self.saved(pic, icc=icc, exif=exif)
                self.assertFalse(by_opencv)
                usual = cv2.imencode(".webp", pic, [cv2.IMWRITE_WEBP_QUALITY, 101])[1]
                self.assertLess(len(data), 1.05 * len(usual) + 1000)
                back = imageio.decode(_array(data), "a.webp")
                np.testing.assert_array_equal(back, cv2.imdecode(usual, cv2.IMREAD_UNCHANGED))
                self.assertEqual((back.shape, imageio.icc_profile(_array(data))), (pic.shape, icc))
                self.assertEqual(imageio.camera_exif(_array(data))[0][0x010F], exif[0][0x010F])

    def test_a_page_of_text_and_a_pattern_stay_as_small(self):
        tile = np.random.default_rng(6).integers(0, 256, (64, 64, 3), np.uint8)
        for name, img in (("page", self.page()), ("pattern", np.tile(tile, (10, 13, 1))[:, :self.W])):
            with self.subTest(name):
                self.assertTrue(self.saved(img)[1])

    def test_without_pillow(self):
        img = self.photo()
        with mock.patch.dict("sys.modules", {"PIL": None}):
            data, by_opencv = self.saved(img)
        self.assertTrue(by_opencv)
        np.testing.assert_array_equal(imageio.decode(_array(data), "a.webp"), img)


class SearchedAgain(_Dir):
    def test_what_was_found_at_another_size_is_not_used(self):
        img = np.full((60, 90, 3), 255, np.uint8)
        img[5:25, 60:85] = (0, 0, 255)
        old = batch.Found.of(img[:, :, 1] == 0, [0.9], (60, 90))
        now = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)  # by another program, after the search
        data = cv2.imencode(".png", now)[1].reshape(-1)
        searched, kept = [], []

        def find(picture, *_):
            searched.append(picture.shape[:2])
            return picture[:, :, 1] == 0, [0.8]

        with mock.patch.object(ai_mask, "find", find):
            self.assertTrue(batch.crop_one(data, "a.png", self.out / "a.png", batch.FindSettings("red"), CROP, "balanced",
                                           found=old, keep=kept.append))
        self.assertEqual((searched, [f.size for f in kept]), ([(90, 60)], [(90, 60)]))
        crop = cv2.imread(str(self.out / "a.png"))
        self.assertGreater((crop[:, :, 1] == 0).mean(), 0.9)


if __name__ == "__main__":
    unittest.main()
