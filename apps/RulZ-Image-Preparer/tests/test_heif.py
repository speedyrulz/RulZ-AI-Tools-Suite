"""Tests for HEIC and AVIF: read by content, upright once, 8 bits, transparency, color, camera details, names of the
saved files, limits, damaged files, missing libraries and the start file's check
(QT_QPA_PLATFORM=offscreen python -m unittest discover tests). The files are made here by the libraries' own encoders;
no real phone photo is among them."""
import io
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import cv2
import numpy as np

from rulz import batch, heif, imageio, jobs

APP = Path(__file__).resolve().parents[1]
HEIC, AVIF = heif.available(".heic"), heif.available(".avif")
need_heic = unittest.skipUnless(HEIC, "pillow-heif (see requirements.txt) is not installed")
need_avif = unittest.skipUnless(AVIF, "a Pillow that reads AVIF (see requirements.txt) is not installed")
ZERO = {"color": 0, "jpeg": 0, "detail": 0}

if HEIC:
    import pillow_heif
if HEIC or AVIF:
    from PIL import Image
    from PIL.TiffImagePlugin import IFDRational


def _bytes(b: bytes) -> np.ndarray:
    return np.frombuffer(b, np.uint8)


def _heic(rgb: np.ndarray, mode="RGB", **options) -> np.ndarray:
    """A HEIC file; without loss unless a quality is given."""
    out = io.BytesIO()
    h, w = rgb.shape[:2]
    pillow_heif.encode(mode, (w, h), rgb.tobytes(), out, **{"quality": -1, "chroma": 444, "matrix_coefficients": 0,
                                                            **options})
    return _bytes(out.getvalue())


def _avif(rgb: np.ndarray, **options) -> np.ndarray:
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "AVIF", **{"quality": 100, "subsampling": "4:4:4", "speed": 8, **options})
    return _bytes(out.getvalue())


def _exif(orientation: int) -> bytes:
    exif = Image.Exif()
    exif[0x0112], exif[0x010F] = orientation, "MarkCam"
    exif.get_ifd(0x8769)[0x829A] = IFDRational(1, 100)
    exif.get_ifd(0x8769)[0x927C] = b"secret maker note"
    exif.get_ifd(0x8825)[1] = "N"
    exif.get_ifd(0x8825)[2] = (52.0, 1.0, 2.0)
    return exif.tobytes()


def _corners(h=48, w=80) -> np.ndarray:
    """RGB with another color in each quarter, so every way of turning it looks different."""
    img = np.full((h, w, 3), 255, np.uint8)
    img[:h // 2, :w // 2] = 255, 0, 0
    img[:h // 2, w // 2:] = 0, 255, 0
    img[h // 2:, :w // 2] = 0, 0, 255
    return img


def _smooth(h=65, w=97) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w]
    return np.dstack([x * 255 // (w - 1), y * 255 // (h - 1), (x + y) * 255 // (h + w - 2)]).astype(np.uint8)


def _bgr(rgb: np.ndarray) -> np.ndarray:
    return rgb[:, :, [2, 1, 0, 3][:rgb.shape[2]]]


def _swap(data: np.ndarray, old: bytes, new: bytes, times: int | None = None) -> np.ndarray:
    raw = data.tobytes()
    assert old in raw and len(old) == len(new)
    return _bytes(raw.replace(old, new) if times is None else raw.replace(old, new, times))


def _ftyp(major: bytes, *others: bytes) -> np.ndarray:
    body = major + b"\0\0\0\0" + b"".join(others)
    return _bytes(struct.pack(">I", 8 + len(body)) + b"ftyp" + body + bytes(16))


class _Pixels(unittest.TestCase):
    def near(self, got, want, most=2):
        self.assertEqual((got.shape, got.dtype), (want.shape, np.dtype(np.uint8)))
        self.assertTrue(got.flags.c_contiguous and got.flags.writeable)
        self.assertLessEqual(int(np.abs(got.astype(int) - want.astype(int)).max()), most)


class Kind(unittest.TestCase):
    def test_told_apart_by_content(self):
        for data, want in ((_ftyp(b"heic", b"mif1", b"heic"), ".heic"), (_ftyp(b"avif", b"mif1", b"miaf"), ".avif"),
                           (_ftyp(b"mif1", b"mif1", b"avif"), ".avif"), (_ftyp(b"mif1", b"heix"), ".heic"),
                           (_ftyp(b"mif1", b"miaf"), ".heic"), (_ftyp(b"avis", b"msf1"), ".avif"),
                           (_ftyp(b"isom", b"mp42"), None), (_ftyp(b"qt  "), None), (_ftyp(b"crx ", b"isom"), None),
                           (_bytes(b"\xff\xd8\xff\xe0" + bytes(40)), None), (_bytes(b"\0\0\0"), None)):
            self.assertEqual(heif.kind(data), want, bytes(data[:32]))

    def test_the_names_are_taken_in_any_case(self):
        for name in ("a.heic", "a.HEIC", "a.Heif", "a.AVIF"):
            self.assertTrue(imageio.is_image(name))
        for name in ("a.jxl", "a.gif"):
            self.assertFalse(imageio.is_image(name))


class Upright(_Pixels):
    def check(self, data, orientation):
        want = _bgr(np.ascontiguousarray(imageio.orient(_corners(), orientation)))
        self.near(imageio.decode(data, "a"), want)
        self.assertEqual(heif.size(data), want.shape[:2])
        self.assertEqual(imageio._full_size(data, want), want.shape[:2])

    @need_heic
    def test_heic_turned_by_its_boxes(self):
        for o in range(1, 9):  # the encoder writes the boxes and leaves the EXIF as it was, as phones do
            with self.subTest(o):
                data = _heic(_corners(), exif=_exif(o))
                self.assertEqual(imageio._exif_orientation(heif.exif(data), 0, len(heif.exif(data))), o)
                self.check(data, o)

    @need_heic
    def test_heic_with_only_an_exif_orientation_stays_as_it_is(self):
        # The standard has the boxes alone turn the picture; viewers that follow it show it like that.
        for o in range(2, 9):
            with self.subTest(o):
                plain = _heic(_corners(), exif=_exif(1))
                self.check(_swap(plain, _exif(1), _exif(o)), 1)

    @need_avif
    def test_avif_turned_by_its_boxes(self):
        for o in range(1, 9):
            with self.subTest(o):
                self.check(_avif(_corners(), exif=_exif(o)), o)

    def _with_whole_exif(self, orientation):
        """An AVIF that keeps the orientation in its EXIF as well: Pillow's encoder moves it to the boxes only, when it
        sees it. (libavif then still makes the boxes from the EXIF.)"""
        with mock.patch.object(Image.Exif, "__contains__", lambda self, tag: False):
            data = _avif(_corners(), exif=_exif(orientation))
        self.assertIn(_exif(orientation)[6:], data.tobytes())
        return data

    @need_avif
    def test_avif_with_boxes_and_exif_is_turned_once(self):
        for o in range(2, 9):
            with self.subTest(o):
                data = self._with_whole_exif(o)
                self.assertTrue({b"irot", b"imir"} & {name for name, _ in heif._meta(data).props[1]})
                self.check(data, o)

    @need_avif
    def test_avif_with_only_an_exif_orientation_stays_as_it_is(self):
        for o in range(2, 9):
            with self.subTest(o):
                data = _swap(self._with_whole_exif(1), _exif(1)[6:], _exif(o)[6:])
                self.assertFalse({b"irot", b"imir"} & {name for name, _ in heif._meta(data).props[1]})
                self.check(data, 1)

    @need_heic
    @need_avif
    def test_both_encoders_mean_the_same_by_the_boxes(self):
        def turn(data):
            meta = heif._meta(data)
            props = dict(meta.props[meta.primary])
            angle, mirror = props.get(b"irot"), props.get(b"imir")
            img = np.rot90(_corners(), angle[0] & 3) if angle else _corners()
            if mirror:
                img = img[:, ::-1] if mirror[0] & 1 else img[::-1]
            return img

        for o in range(1, 9):
            want = imageio.orient(_corners(), o)
            np.testing.assert_array_equal(turn(_heic(_corners(), exif=_exif(o))), want)
            np.testing.assert_array_equal(turn(_avif(_corners(), exif=_exif(o))), want)


class Pixels(_Pixels):
    @need_heic
    def test_heic_odd_sizes_gray_and_transparency(self):
        for h, w in ((65, 97), (1, 1), (3, 200), (129, 2)):
            rgb = _smooth(max(h, 2), max(w, 2))[:h, :w]
            self.near(imageio.decode(_heic(rgb), "a"), _bgr(rgb), 0)
        gray = _smooth()[:, :, 0]
        self.near(imageio.decode(_heic(gray, "L"), "a"), gray, 0)
        rgba = np.dstack([_smooth(), gray])
        self.near(imageio.decode(_heic(rgba, "RGBA"), "a"), _bgr(rgba), 0)
        self.near(imageio.decode(_heic(np.dstack([gray, 255 - gray]), "LA"), "a"),
                  np.dstack([gray, gray, gray, 255 - gray]), 0)

    @need_heic
    def test_heic_gray_in_the_range_of_video(self):
        gray = np.repeat(np.arange(256, dtype=np.uint8)[None], 16, 0)
        got = imageio.decode(_heic(gray, "L", full_range_flag=0), "a")
        self.near(got, np.clip(np.round((gray.astype(float) - 16) * 255 / 219), 0, 255), 1)

    @need_avif
    def test_avif_odd_sizes_gray_and_transparency(self):
        self.near(imageio.decode(_avif(_smooth()), "a"), _bgr(_smooth()), 3)
        gray = _smooth()[:, :, 0]
        got = imageio.decode(_avif(gray), "a")
        self.near(got, gray if got.ndim == 2 else np.dstack([gray] * 3), 1)  # 3 channels from older Pillows
        rgba = np.dstack([_smooth(), gray])
        self.near(imageio.decode(_avif(rgba), "a"), _bgr(rgba), 3)

    @need_heic
    def test_heic_with_10_and_12_bits_is_rounded(self):
        for bits in (10, 12):
            top = 2 ** bits - 1
            v = np.repeat(np.linspace(0, top, 1024).round().astype(np.uint16)[None], 16, 0)
            want = np.round(v.astype(float) * 255 / top)
            self.near(imageio.decode(_heic(np.dstack([v] * 3), f"RGB;{bits}"), "a"), np.dstack([want] * 3), 0)
            self.near(imageio.decode(_heic(v, f"L;{bits}"), "a"), want, 0)
            rgba = np.dstack([v, v, v, v[:, ::-1]])
            self.near(imageio.decode(_heic(rgba, f"RGBA;{bits}"), "a"),
                      np.dstack([want] * 3 + [np.round(v[:, ::-1].astype(float) * 255 / top)]), 0)

    @need_avif
    def test_avif_with_10_and_12_bits_is_rounded(self):
        if not cv2.haveImageWriter("a.avif"):
            self.skipTest("this OpenCV can't write AVIF, and Pillow writes only 8 bits")
        for bits in (10, 12):
            top = 2 ** bits - 1
            v = np.repeat(np.linspace(0, top, 1024).round().astype(np.uint16)[None], 64, 0)
            ok, data = cv2.imencode(".avif", np.dstack([v] * 3), [cv2.IMWRITE_AVIF_DEPTH, bits,
                                                                  cv2.IMWRITE_AVIF_QUALITY, 100])
            self.assertTrue(ok)
            got = imageio.decode(data.reshape(-1), "a")
            self.near(got, np.dstack([np.round(v.astype(float) * 255 / top)] * 3), 1)
            self.assertLess(abs(float(np.mean(got[:, :, 0] - v * (255 / top)))), 0.1)  # not darker as a whole

    @need_heic
    def test_multiplied_transparency_is_undone(self):
        rgba = np.dstack([_smooth(), np.repeat(np.linspace(0, 255, 97).astype(np.uint8)[None], 65, 0)])
        flat = rgba.copy()
        flat[:, :, :3] = np.round(rgba[:, :, :3] * (rgba[:, :, 3:] / 255))
        got = imageio.decode(_heic(flat, "RGBa"), "a")
        seen = rgba[:, :, 3] > 100
        self.assertLessEqual(int(np.abs(got.astype(int) - _bgr(rgba).astype(int))[seen].max()), 2)

    @need_avif
    def test_multiplied_transparency_is_undone_in_avif(self):
        rgba = np.dstack([_smooth(), np.full((65, 97), 128, np.uint8)])
        self.near(imageio.decode(_avif(rgba, alpha_premultiplied=True), "a"), _bgr(rgba), 6)

    def test_transparency_that_is_solid_is_dropped(self):
        rgba = np.dstack([_smooth(), np.full((65, 97), 255, np.uint8)])
        if HEIC:
            data = _heic(rgba, "RGBA")
            self.assertTrue(heif.has_alpha(data))  # the header can't tell
            self.near(imageio.decode(data, "a"), _bgr(_smooth()), 0)
        if AVIF:
            self.near(imageio.decode(_avif(rgba), "a"), _bgr(_smooth()), 3)

    @need_heic
    def test_the_primary_picture_of_several(self):
        file = pillow_heif.HeifFile()
        for i, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):
            file.add_frombytes("RGB", (64, 48 + 16 * i), bytes(color) * (64 * (48 + 16 * i)))
        for first, want in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0))):
            out = io.BytesIO()
            file.save(out, primary_index=first, quality=95, chroma=444)
            got = imageio.decode(_bytes(out.getvalue()), "a")
            self.assertEqual(got.shape[:2], (48 + 16 * first, 64))
            self.assertLess(int(np.abs(got[20, 20].astype(int) - want).max()), 5)

    @need_avif
    def test_the_first_picture_of_an_animation(self):
        frames = [Image.new("RGB", (64, 48), c) for c in ("red", "blue")]
        out = io.BytesIO()
        frames[0].save(out, "AVIF", save_all=True, append_images=frames[1:], quality=95)
        got = imageio.decode(_bytes(out.getvalue()), "a")
        self.assertLess(int(np.abs(got[20, 20].astype(int) - (0, 0, 255)).max()), 8)

    @need_heic
    def test_a_picture_in_tiles(self):
        rgb = _smooth(700, 1100)
        data = _heic(rgb, tile_size=512, exif=_exif(6))
        self.assertIn(b"grid", data.tobytes())
        self.near(imageio.decode(data, "a"), _bgr(np.ascontiguousarray(imageio.orient(rgb, 6))), 0)

    @need_heic
    def test_the_small_copy_in_a_heic_serves_as_thumbnail(self):
        im = Image.fromarray(_smooth(900, 1200))
        out = io.BytesIO()
        file = pillow_heif.from_pillow(im)
        file[0].info["thumbnails"] = [320]
        file.save(out, quality=90, exif=_exif(6))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.heic"
            path.write_bytes(out.getvalue())
            for side, want in ((200, (320, 240)), (320, (320, 240)), (321, (1200, 900))):
                img, size = imageio.load_sized(path, side)
                self.assertEqual((img.shape[:2], size), (want, (1200, 900)), side)
            small = imageio.load(path, 300)
            full = cv2.resize(imageio.load(path), (240, 320), interpolation=cv2.INTER_AREA)
            self.assertLess(float(np.abs(small.astype(int) - full).mean()), 3)


class Color(_Pixels):
    def _described(self, icc):
        from PIL import ImageCms

        return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()

    @need_heic
    def test_the_files_own_profile_is_kept(self):
        icc = heif._make_icc(9, None)
        for data in (_heic(_smooth(), icc_profile=icc, icc_profile_type="prof"),
                     *([_avif(_smooth(), icc_profile=icc)] if AVIF else [])):
            self.assertEqual(imageio.icc_profile(data), icc)

    @need_heic
    def test_display_p3_by_number_gets_its_profile(self):
        from PIL import ImageCms

        srgb = _heic(_smooth(), color_primaries=1, transfer_characteristics=13)
        self.assertIsNone(imageio.icc_profile(srgb))
        icc = imageio.icc_profile(_heic(_smooth(), color_primaries=12, transfer_characteristics=13))
        self.assertEqual(self._described(icc), "Display P3")
        # as in Apple's own Display P3 profile
        profile = ImageCms.ImageCmsProfile(io.BytesIO(icc)).profile
        for got, want in zip((profile.red_colorant, profile.green_colorant, profile.blue_colorant),
                             ((0.51512, 0.2412, -0.00105), (0.29198, 0.69225, 0.04189), (0.1571, 0.06657, 0.78407))):
            np.testing.assert_allclose(got[0], want, atol=0.0002)
        # pure sRGB red, written in Display P3's numbers
        red = ImageCms.profileToProfile(Image.new("RGB", (1, 1), (234, 51, 35)),
                                        ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"))
        np.testing.assert_allclose(red.getpixel((0, 0)), (255, 0, 0), atol=2)

    @need_avif
    def test_the_color_of_an_avif_is_read_from_its_box(self):
        data = _swap(_avif(_smooth()), b"nclx\0\x01\0\x0d", b"nclx\0\x0c\0\x0d")
        self.assertEqual(self._described(imageio.icc_profile(data)), "Display P3")

    def test_colors_named_on_the_tiles_only(self):
        """As phones write them: nothing about color on the grid, which is the primary picture."""
        def box(name, *parts):
            body = b"".join(parts)
            return struct.pack(">I4s", len(body) + 8, name) + body

        def file(first_tile):
            owners = [(1, [1]), (2, first_tile), (3, [1, 2])]  # item, its properties; 1 is the grid
            ipma = struct.pack(">II", 0, len(owners)) + b"".join(
                struct.pack(">HB", item, len(numbers)) + bytes(numbers) for item, numbers in owners)
            profile = b"prof" + bytes(range(200))
            return _bytes(box(b"ftyp", b"heic", bytes(4), b"mif1heic") + box(
                b"meta", bytes(4), box(b"pitm", bytes(4), struct.pack(">H", 1)),
                box(b"iref", bytes(4), box(b"dimg", struct.pack(">HHHH", 1, 2, 2, 3))),
                box(b"iprp", box(b"ipco", box(b"ispe", bytes(12)), box(b"colr", profile)), box(b"ipma", ipma))))

        self.assertEqual(heif.icc_profile(file([1, 2])), bytes(range(200)))
        self.assertIsNone(heif.icc_profile(file([1])))

    @need_heic
    def test_the_profile_is_saved_with_the_picture(self):
        data = _heic(_smooth(), color_primaries=12, transfer_characteristics=13)
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a.jpg", "a.png"):
                dst = Path(tmp) / name
                self.assertFalse(batch.save_one(data, "a.heic", dst, ZERO, None, "balanced"))
                self.assertEqual(imageio.icc_profile(dst), heif._make_icc(12, None))

    @need_heic
    def test_hdr_becomes_srgb(self):
        # paper white of 203 nits and half of it (ITU-R BT.2408: 58 % in PQ, 75 % in HLG)
        for transfer, signals in ((16, (0.0, 0.5081, 0.5807, 1.0)), (18, (0.0, 0.6303, 0.75, 1.0))):
            v = np.repeat(np.repeat(np.round(np.array(signals) * 1023).astype(np.uint16), 16)[None], 16, 0)
            for primaries in (9, 12):
                data = _heic(np.dstack([v] * 3), "RGB;10", color_primaries=primaries, transfer_characteristics=transfer)
                got = imageio.decode(data, "a")[8, 8::16]
                self.assertLessEqual(int((got.max(axis=1) - got.min(axis=1)).max()), 1)  # gray stays gray
                np.testing.assert_allclose(got[:, 1], (0, 188, 243, 255), atol=3)
                self.assertIsNone(imageio.icc_profile(data))

    @need_heic
    def test_hdr_colors_come_through(self):
        """An sRGB color, written in BT.2020 and PQ, comes back as it was."""
        rgb = np.array([0.7, 0.2, 0.1])
        linear = ((rgb + 0.055) / 1.055) ** 2.4
        wide = np.linalg.inv(heif._to_xyz(9)) @ heif._to_xyz(1) @ linear * 203 / 10000
        p = wide ** (2610 / 16384)
        pq = ((3424 / 4096 + 2413 / 128 * p) / (1 + 2392 / 128 * p)) ** (2523 / 32)
        img = np.full((16, 16, 3), np.round(pq * 1023), np.uint16)
        data = _heic(img, "RGB;10", color_primaries=9, transfer_characteristics=16)
        np.testing.assert_allclose(imageio.decode(data, "a")[8, 8, ::-1], rgb * 255, atol=2)

    @need_avif
    def test_hdr_avif(self):
        data = _swap(_avif(np.full((16, 16, 3), 148, np.uint8)), b"nclx\0\x01\0\x0d", b"nclx\0\x09\0\x10")
        np.testing.assert_allclose(imageio.decode(data, "a")[8, 8], (243, 243, 243), atol=4)
        self.assertIsNone(imageio.icc_profile(data))


class CameraDetails(_Pixels):
    def check(self, data):
        kept = imageio.camera_exif(data)
        self.assertEqual(kept[0], {0x010F: (2, 8, b"MarkCam\0")})
        self.assertEqual(list(kept[1]), [0x829A])  # the exposure; no maker note, and no GPS location
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "a.jpg"
            batch.save_one(data, "a.heic", dst, ZERO, None, "balanced")
            raw = dst.read_bytes()
            self.assertIn(b"MarkCam", raw)
            for gone in (b"secret", b"GPS", b"xmpmeta"):
                self.assertNotIn(gone, raw)
            self.assertEqual(imageio._jpeg_orientation(_bytes(raw)), 1)

    @need_heic
    def test_heic(self):
        self.check(_heic(_smooth(), exif=_exif(6), xmp=b"<x:xmpmeta>secret</x:xmpmeta>"))

    @need_avif
    def test_avif(self):
        self.check(_avif(_smooth(), exif=_exif(6), xmp=b"<x:xmpmeta>secret</x:xmpmeta>"))

    @need_avif
    def test_a_damaged_exif_does_not_stop_the_picture(self):
        data = _avif(_smooth(), exif=_exif(1))
        at = data.tobytes().index(b"MM\0*") if b"MM\0*" in data.tobytes() else data.tobytes().index(b"II*\0")
        broken = data.copy()
        broken[at:at + 4] = 0
        self.near(imageio.decode(broken, "a"), _bgr(_smooth()), 3)
        self.assertIsNone(imageio.camera_exif(broken))


class Transparency(unittest.TestCase):
    def test_from_the_header_of_a_file(self):
        rgba = np.dstack([_smooth(), _smooth()[:, :, 0]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.bin"
            for data, want in ([(_heic(rgba, "RGBA"), True), (_heic(_smooth()), False),
                                (_heic(rgba, "RGBa"), True)] if HEIC else []) + (
                               [(_avif(rgba), True), (_avif(_smooth()), False)] if AVIF else []):
                path.write_bytes(data)
                self.assertEqual((heif.has_alpha(data), heif.has_alpha(path), heif.has_alpha(str(path))), (want,) * 3)

    @need_heic
    def test_a_depth_map_is_none(self):
        data = _heic(np.dstack([_smooth(), _smooth()[:, :, 0]]), "RGBA")
        other = _swap(data, b"urn:mpeg:hevc:2015:auxid:1", b"urn:mpeg:hevc:2015:auxid:2")
        self.assertFalse(heif.has_alpha(other))
        self.assertEqual(imageio.decode(other, "a").shape, (65, 97, 3))

    def test_other_and_damaged_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(heif.has_alpha(Path(tmp) / "not there.heic"))
            for i, data in enumerate((b"", b"\x89PNG\r\n\x1a\n" + bytes(50), _ftyp(b"heic").tobytes(),
                                      _ftyp(b"heic").tobytes()[:24] + b"\xff\xff\xff\xffmeta" + bytes(20))):
                path = Path(tmp) / f"{i}.heic"
                path.write_bytes(data)
                self.assertFalse(heif.has_alpha(path))

    def test_names(self):
        for ext in (".heic", ".HEIF", ".avif"):
            for types in (batch.TRAINING, batch.KEEP):
                self.assertEqual((batch.output_ext(ext, types), batch.output_ext(ext, types, alpha=True)),
                                 (".jpg", ".png"))
        self.assertEqual([batch.output_ext(e, alpha=True) for e in (".JPG", ".tif", ".webp")],
                         [".JPG", ".png", ".webp"])


class Save(_Pixels):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    @need_heic
    def test_never_copied_also_under_a_wrong_name(self):
        data = _heic(_smooth())
        self.assertFalse(imageio.can_copy_unchanged(data))
        for name, dst in (("a.heic", "a.jpg"), ("b.jpg", "b.jpg"), ("c.png", "c.png")):
            path = self.dir / dst
            self.assertFalse(batch.save_one(data, name, path, ZERO, None, "balanced"))
            self.assertEqual(batch._content_family(imageio.read(path)), path.suffix)
            self.near(imageio.load(path), _bgr(_smooth()), 12)

    @need_avif
    def test_avif_too(self):
        data = _avif(_smooth())
        self.assertFalse(imageio.can_copy_unchanged(data))
        batch.save_one(data, "a.avif", self.dir / "a.jpg", ZERO, None, "balanced")
        self.near(imageio.load(self.dir / "a.jpg"), _bgr(_smooth()), 12)

    def test_a_jpeg_named_heic_is_copied(self):
        data = cv2.imencode(".jpg", _smooth())[1].reshape(-1)
        self.assertTrue(batch.save_one(data, "a.heic", self.dir / "a.jpg", ZERO, None, "balanced"))
        self.assertEqual((self.dir / "a.jpg").read_bytes(), data.tobytes())

    @need_heic
    def test_transparency_in_a_png(self):
        rgba = np.dstack([_smooth(), _smooth()[:, :, 0]])
        batch.save_one(_heic(rgba, "RGBA"), "a.heic", self.dir / "a.png", ZERO, None, "balanced")
        self.near(imageio.load(self.dir / "a.png"), _bgr(rgba), 0)

    @need_heic
    def test_two_saves_and_four_thumbnails_at_once(self):
        rgb = _smooth(600, 800)
        files = [_heic(rgb, exif=_exif(6)), _avif(rgb, exif=_exif(6)) if AVIF else _heic(rgb, exif=_exif(6))]
        paths = []
        for i, data in enumerate(files):
            paths.append(self.dir / f"{i}.heic")
            paths[-1].write_bytes(data)
        want, problems = _bgr(np.ascontiguousarray(imageio.orient(rgb, 6))), []

        def work(n):
            try:
                for i in range(4):
                    if n < 2:
                        dst = self.dir / f"out{n}_{i}.png"
                        batch.save_one(imageio.read(paths[(n + i) % 2]), "a.heic", dst, ZERO, None, "balanced")
                        got = imageio.load(dst)
                    else:
                        got = imageio.load(paths[(n + i) % 2], 300)
                    self.near(got, want, 3)
            except BaseException as e:  # noqa: BLE001 - reported below
                problems.append(e)

        threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(problems, [])


class Damaged(unittest.TestCase):
    def refuses(self, data, words="Can't read p.heic$"):
        with self.assertRaisesRegex(ValueError, words):
            imageio.decode(data, "p.heic")

    @need_heic
    def test_cut_off_and_random(self):
        whole = _heic(_smooth(300, 400), quality=80)
        for part in (0.02, 0.1, 0.5, 0.95):
            self.refuses(whole[:max(24, int(len(whole) * part))])
        rng = np.random.default_rng(1)
        noise = rng.integers(0, 256, 5000, dtype=np.uint8)
        noise[:24] = whole[:24]
        self.refuses(noise)
        self.refuses(_ftyp(b"heic"))

    @need_avif
    def test_cut_off_and_random_avif(self):
        whole = _avif(_smooth(300, 400))
        for part in (0.02, 0.1, 0.5, 0.95):
            self.refuses(whole[:max(24, int(len(whole) * part))])
        self.refuses(_ftyp(b"avif"))

    def test_flipped_bytes_never_crash(self):
        rng = np.random.default_rng(2)
        for whole in ([_heic(_smooth(), exif=_exif(6))] if HEIC else []) + ([_avif(_smooth())] if AVIF else []):
            for _ in range(150):
                data = whole.copy()
                data[rng.integers(24, min(len(data), 900), 3)] = rng.integers(0, 256, 3)
                try:
                    imageio.decode(data, "p.heic")
                except (ValueError, MemoryError):
                    pass
                heif.has_alpha(data), imageio.icc_profile(data), imageio.camera_exif(data)

    def test_a_giant_size_is_refused_before_decoding(self):
        for whole in ([_heic(_smooth()[:64, :96])] if HEIC else []) + ([_avif(_smooth())] if AVIF else []):
            size = struct.pack(">II", 96, 64) if heif.kind(whole) == ".heic" else struct.pack(">II", 97, 65)
            for w, h in ((30000, 30000), (2 ** 31 - 1, 2 ** 31 - 1)):
                data = _swap(whole, b"ispe\0\0\0\0" + size, b"ispe\0\0\0\0" + struct.pack(">II", w, h))
                started = time.monotonic()
                self.refuses(data, "Can't read p.heic")
                self.assertLess(time.monotonic() - started, 2)

    def test_the_limit(self):
        class Fake:
            size = (16385, 16384)

        with mock.patch.object(heif, "_open_heic", lambda data: Fake()):
            with mock.patch.object(heif, "available", lambda kind: True):
                self.refuses(_ftyp(b"heic"), "Can't read p.heic: it says it has 16385 x 16384 pixels, .* open$")

    def test_out_of_memory_is_told(self):
        with mock.patch.object(heif, "available", lambda kind: True):
            for error in (MemoryError(), RuntimeError("Memory allocation error: security limit")):
                with mock.patch.object(heif, "_open_heic", side_effect=error):
                    with self.assertRaisesRegex(MemoryError, "too big for the memory"):
                        imageio.decode(_ftyp(b"heic"), "p.heic")


class Missing(unittest.TestCase):
    """The app without one of the libraries, or with an old one."""

    def setUp(self):
        heif.available.cache_clear()
        self.addCleanup(heif.available.cache_clear)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mark = Path(tmp.name) / "tried"
        patch = mock.patch.object(heif, "_tried_file", lambda: self.mark)
        patch.start()
        self.addCleanup(patch.stop)

    def test_each_type_on_its_own(self):
        with mock.patch.dict(sys.modules, {"pillow_heif": None}):
            self.assertEqual((heif.available(".heic"), heif.available(".heif"), heif.available(".avif")),
                             (False, False, AVIF))
        heif.available.cache_clear()
        with mock.patch.object(heif, "PILLOW_MIN", (99, 0)):
            self.assertEqual((heif.available(".heic"), heif.available(".avif")), (HEIC, False))
        heif.available.cache_clear()
        with mock.patch.object(heif, "PILLOW_HEIF_MIN", (99, 0)):
            self.assertFalse(heif.available(".heic"))

    def test_the_sentence(self):
        for data, words in ((_ftyp(b"heic"), "HEIC pictures need the package pillow-heif"),
                            (_ftyp(b"avif"), "AVIF pictures need the package Pillow")):
            with mock.patch.object(heif, "available", lambda kind: False):
                with self.assertRaises(ValueError) as e:
                    imageio.decode(data, "p.jpg")
                self.assertRegex(batch.problem_text(e.exception), f"^Can't read p.jpg: {words}, .*Launch RulZ Image")
                self.assertRegex(jobs._reason(e.exception), f"^{words}")
                self.assertIsNone(imageio.camera_exif(data))
                self.assertFalse(heif.has_alpha(data))

    def test_the_versions_are_those_of_the_requirements(self):
        lines = (APP / "requirements.txt").read_text("utf-8").splitlines()
        self.assertIn("pillow>=" + ".".join(map(str, heif.PILLOW_MIN)), lines)
        self.assertIn("pillow-heif>=" + ".".join(map(str, heif.PILLOW_HEIF_MIN)), lines)
        self.assertEqual([heif._version(v) for v in ("11.3.0", "12", "1.8.1rc2", "13.0.0.dev0")],
                         [(11, 3), (12,), (1, 8), (13, 0)])

    def test_the_start_file_asks_once_a_day(self):
        with mock.patch.object(heif, "available", lambda kind: True):
            heif.start_check()  # all there: nothing to install, no mark
            self.assertFalse(self.mark.exists())
        with mock.patch.object(heif, "available", lambda kind: kind == ".avif"):
            with self.assertRaises(SystemExit) as e:
                heif.start_check()
            self.assertEqual(e.exception.code, 2)
            heif.start_check()  # the install failed: not again right away
            soon = time.time() + 1  # as Windows' clock can make it look
            os.utime(self.mark, (soon, soon))
            heif.start_check()
            old = time.time() - heif.TRY_AGAIN - 60
            os.utime(self.mark, (old, old))
            with self.assertRaises(SystemExit):
                heif.start_check()
            with mock.patch.object(sys, "base_prefix", "elsewhere"):  # as in the app's .venv
                with self.assertRaises(heif.Missing):  # such a picture was met: the next start tries again
                    heif.decode(_ftyp(b"heic"))
            self.assertFalse(self.mark.exists())

    def test_starting_imports_neither(self):
        code = ("import sys; from rulz import heif, batch, jobs; "
                "sys.exit(any(m in sys.modules for m in ('PIL', 'pillow_heif')))")
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=APP, timeout=60).returncode, 0)

    def test_the_start_file_itself(self):
        raw = (APP / "Launch RulZ Image Preparer.bat").read_bytes()
        self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"))
        text = raw.decode("ascii")
        code = text.split(' -c "')[1].split('"')[0]
        # exactly 2: a .venv whose Python is gone ends with 103, and needs the message of a failed install
        self.assertIn("if %errorlevel%==2 (", text)
        for line in (APP / "requirements.txt").read_text("utf-8").splitlines():  # the install without those two
            if line and not line.startswith(("#", "pillow")):
                self.assertIn(f'"{line}"', text)
        with tempfile.TemporaryDirectory() as tmp:  # what the start file runs, with neither library to be found
            Path(tmp, "sitecustomize.py").write_text(
                "import sys\nsys.modules['pillow_heif'] = None\nsys.prefix = " + repr(tmp) + "\n")
            env = {**os.environ, "PYTHONPATH": tmp}
            codes = [subprocess.run([sys.executable, "-c", code], cwd=APP, env=env, timeout=60).returncode
                     for _ in range(2)]
        self.assertEqual(codes, [2, 0])


class Workflow(unittest.TestCase):
    """jobs.Prepare in this process, with a stand-in for the shared job (as in test_training_ready.py)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.request = {"settings": {"cropAround": "", "notFound": "leave-out", "cleanUp": "none"}}

    def run_job(self, data):
        placed, left = {}, {}
        items = [SimpleNamespace(id=n.split(".")[0], file=n) for n in data]
        job = SimpleNamespace(
            settings=self.request["settings"], request=self.request, work=self.dir, finished=set(),
            source=SimpleNamespace(items=items, folder=self.dir, read=lambda item: data[item.file]),
            progress=lambda *a: None, check_stop=lambda: None, done=lambda *a: None,
            leave_out=lambda id_, why, item: left.__setitem__(id_, why),
            place=lambda name, tmp: placed.__setitem__(name, tmp.read_bytes()))
        jobs.Prepare().run(job)
        return placed, left

    @need_heic
    def test_names_and_types(self):
        rgba = np.dstack([_smooth(), _smooth()[:, :, 0]])
        solid = np.dstack([_smooth(), np.full((65, 97), 255, np.uint8)])
        placed, left = self.run_job({"1.HEIC": _heic(_smooth()).tobytes(), "2.heif": _heic(rgba, "RGBA").tobytes(),
                                     "3.jpg": _heic(_smooth()).tobytes(), "4.heic": b"nothing",
                                     "5.heic": _heic(solid, "RGBA").tobytes(), "6.jpg": _heic(rgba, "RGBA").tobytes(),
                                     "7.avif": cv2.imencode(".png", _bgr(rgba))[1].tobytes()})
        self.assertEqual({n: batch._content_family(_bytes(b)) for n, b in placed.items()},
                         {"1.jpg": ".jpg", "2.png": ".png", "3.jpg": ".jpg", "5.jpg": ".jpg", "6.png": ".png",
                          "7.png": ".png"})
        self.assertEqual(left, {"4": "This picture cannot be read."})

    @need_heic
    def test_disk(self):
        rgba = np.dstack([_smooth(), _smooth()[:, :, 0]])
        items, want = [], 0
        for name, data, grows in (("1.heic", _heic(_smooth()), 6), ("2.heic", _heic(rgba, "RGBA"), 15)):
            raw = data.tobytes() + struct.pack(">I4s", 2 ** 21, b"free") + bytes(2 ** 21 - 8)
            (self.dir / name).write_bytes(raw)
            items.append(SimpleNamespace(id=name[0], file=name))
            want += len(raw) * grows
        check = jobs.Prepare().check(self.request, SimpleNamespace(folder=self.dir, items=items))
        self.assertEqual(check.disk_mb, -(-want // 2 ** 20))


if __name__ == "__main__":
    unittest.main()
