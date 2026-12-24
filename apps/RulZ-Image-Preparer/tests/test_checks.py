"""rulz/checks.py: which pictures are too small to train on, and which are copies of one another."""
import re
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from rulz import checks
from rulz.checks import Print, fingerprint, look_alikes, too_small

# (seed, height, width, hash) of _blocks() pictures
CRAWLER_HASHES = (
    (1, 300, 400, 0xdbb1a6666c30352d),
    (2, 400, 267, 0xa5cc3112cf5b2c26),
    (3, 398, 114, 0xeb2af5e46ad25409),
    (4, 122, 17, 0x3626ab96ce193126),
    (5, 400, 400, 0x533072abd9d5cb2c),
    (6, 225, 400, 0xf636a88a5e6688ac),
)


def _picture(seed, h=600, w=900):
    """Soft blotches and a few discs, different for every seed: what a hash has something to say about."""
    rng = np.random.default_rng(seed)
    soft = cv2.resize(rng.integers(0, 256, (6, 7, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(6):
        center = (int(rng.integers(w)), int(rng.integers(h)))
        radius = int(rng.integers(min(h, w) // 10, min(h, w) // 4))
        cv2.circle(soft, center, radius, rng.integers(0, 256, 3).tolist(), -1)
    return soft


def _blocks(seed, h, w):
    """A picture of flat blocks made with NumPy alone, so it is the same everywhere."""
    cells = np.random.default_rng(seed).integers(0, 256, (10, 12), dtype=np.uint8)
    return cells[np.arange(h) * 10 // h][:, np.arange(w) * 12 // w]


def _print_of(img, max_side=400):
    """As the window makes it: from the thumbnail, with the full picture's size."""
    h, w = img.shape[:2]
    f = min(1.0, max_side / max(h, w))
    thumb = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    return fingerprint(thumb, w, h)


def _recompressed(img, ext, quality):
    flag = cv2.IMWRITE_JPEG_QUALITY if ext == ".jpg" else cv2.IMWRITE_WEBP_QUALITY
    return cv2.imdecode(cv2.imencode(ext, img, [flag, quality])[1], cv2.IMREAD_UNCHANGED)


def _bits(p, q):
    return bin(p.hash ^ q.hash).count("1")


class TooSmallTest(unittest.TestCase):
    def test_exactly_the_limit_is_fine(self):
        self.assertFalse(too_small(1280, 1024, 1280))  # 1280² / (1280 * 1024) is 1.25 exactly
        self.assertTrue(too_small(1280, 1023, 1280))
        self.assertFalse(too_small(1024, 820))  # 1024² / 1.25 is 838860.8 pixels
        self.assertTrue(too_small(1024, 819))
        self.assertFalse(too_small(916, 916))
        self.assertTrue(too_small(915, 915))

    def test_shape_does_not_matter_only_area(self):
        self.assertFalse(too_small(4096, 256))
        self.assertTrue(too_small(2000, 100))

    def test_no_size_is_not_listed(self):
        self.assertFalse(too_small(0, 500))
        self.assertFalse(too_small(500, 0))

    def test_targets(self):
        self.assertEqual(checks.TARGETS, (512, 768, 1024, 1280, 1536, 2048))
        self.assertTrue(too_small(1024, 1024, 1536))
        self.assertFalse(too_small(1024, 1024, 1024))

    def test_same_number_as_the_trainer(self):
        source = Path(__file__).resolve().parents[2] / "RulzTrainer" / "rulztrainer" / "datacheck.py"
        if not source.is_file():
            self.skipTest("RulZ Trainer is not beside this app")
        text = source.read_text(encoding="utf-8")
        self.assertEqual(float(re.search(r"^UPSCALE_AREA = ([\d.]+)", text, re.M)[1]), checks.UPSCALE_AREA)
        self.assertIn("target / (w * h) > UPSCALE_AREA", text)


class FingerprintTest(unittest.TestCase):
    def test_same_hash_as_the_crawler(self):
        # made once with the Crawler's neardup.dhash() and Pillow 13.0; (398, 114) has the height done first
        for seed, h, w, value in CRAWLER_HASHES:
            with self.subTest(size=(h, w)):
                self.assertEqual(fingerprint(_blocks(seed, h, w), w, h).hash, value)

    def test_full_size_is_kept(self):
        p = fingerprint(_picture(1, 200, 300), 3000, 2000)
        self.assertEqual((p.width, p.height), (3000, 2000))

    def test_copies_are_close(self):
        for seed in range(8):
            img = _picture(seed)
            half = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            copies = {"jpeg": _recompressed(img, ".jpg", 60), "webp": _recompressed(img, ".webp", 70),
                      "half": half, "small": cv2.resize(img, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_CUBIC),
                      "half jpeg": _recompressed(half, ".jpg", 80)}
            first = _print_of(img)
            for name, copy in copies.items():
                for side in (400, 200):
                    with self.subTest(seed=seed, copy=name, side=side):
                        self.assertEqual(look_alikes([first, _print_of(copy, side)]), [[0, 1]])

    def test_turned_cropped_and_different_are_not(self):
        pictures = [_picture(seed) for seed in range(12)]
        for i, img in enumerate(pictures[:4]):
            pictures += [cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(img, cv2.ROTATE_180),
                         cv2.flip(img, 1), img[100:, 150:]]
        self.assertEqual(look_alikes([_print_of(img) for img in pictures]), [])

    def test_flat_pictures_have_none(self):
        ramp = np.tile(np.linspace(0, 255, 400, dtype=np.uint8), (300, 1))
        for img in (np.zeros((300, 400, 3), np.uint8), np.full((300, 400), 255, np.uint8), ramp, ramp[:, ::-1],
                    np.full((1, 1, 3), 7, np.uint8)):
            self.assertIsNone(fingerprint(img, 400, 300))

    def test_gray_and_opaque_alpha_match_color(self):
        gray = _blocks(2, 300, 400)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        bgra = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
        want = fingerprint(gray, 400, 300)
        self.assertIsNotNone(want)
        for img in (bgr, bgra, gray[:, :, None]):
            self.assertEqual(fingerprint(img, 400, 300), want)

    def test_hidden_colors_do_not_count(self):
        img = cv2.cvtColor(_picture(3, 300, 400), cv2.COLOR_BGR2BGRA)
        img[:, :200, 3] = 0
        other = img.copy()
        other[:, :200, :3] = _picture(4, 300, 200)
        self.assertIsNotNone(fingerprint(img, 400, 300))
        self.assertEqual(fingerprint(img, 400, 300), fingerprint(other, 400, 300))
        laid = img[:, :, :3].copy()
        laid[:, :200] = checks.CLEAR_GRAY
        self.assertLessEqual(_bits(fingerprint(img, 400, 300), fingerprint(laid, 400, 300)), 1)
        other[:, :, 3] = 0  # nothing to see at all
        self.assertIsNone(fingerprint(other, 400, 300))

    def test_odd_shapes(self):
        for shape in ((1, 400), (400, 1), (5, 7, 3), (9, 8), (8, 9, 4), (400, 17)):
            with self.subTest(shape=shape):
                img = np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)
                p = fingerprint(img, shape[1], shape[0])
                self.assertTrue(p is None or 0 <= p.hash < 1 << 64)

    def test_never_raises(self):
        good = _picture(1)
        for img, w, h in ((None, 1, 1), ("x", 1, 1), (np.zeros((0, 5), np.uint8), 5, 1),
                          (good.astype(np.uint16), 9, 9), (np.zeros((9, 9, 2), np.uint8), 9, 9),
                          (np.zeros((2, 2, 2, 2), np.uint8), 2, 2), (good, 0, 9), (good, 9, -1), (good, None, 9)):
            self.assertIsNone(fingerprint(img, w, h))


class LookAlikesTest(unittest.TestCase):
    def test_not_transitive(self):
        # A - B - C are 3 bits apart, A - C 6: C joins only when B leads
        a, b, c = Print(0, 100, 100), Print(0b111, 90, 90), Print(0b111111, 80, 80)
        self.assertEqual(look_alikes([a, b, c]), [[0, 1]])
        self.assertEqual(look_alikes([c, b, a]), [[2, 1]])
        self.assertEqual(look_alikes([Print(0, 90, 90), Print(0b111, 100, 100), c]), [[1, 0, 2]])

    def test_order_and_leader(self):
        x, y = 0, (1 << 40) - 1
        prints = [Print(y, 10, 10), None, Print(x, 50, 50), Print(y, 30, 30), Print(x, 100, 100), Print(x, 60, 60),
                  Print(y, 30, 30)]
        # the y pictures come first as picture 0 is one of them; of the two largest, the first leads
        self.assertEqual(look_alikes(prints), [[3, 0, 6], [4, 2, 5]])

    def test_distance_and_shape(self):
        a = Print(0, 1000, 1000)
        self.assertEqual(look_alikes([a, Print(0b1111, 500, 500)]), [[0, 1]])
        self.assertEqual(look_alikes([a, Print(0b11111, 500, 500)]), [])
        self.assertEqual(look_alikes([a, Print(0b11111, 500, 500)], max_distance=8), [[0, 1]])
        self.assertEqual(look_alikes([a, Print(0, 981, 1000)]), [[0, 1]])
        self.assertEqual(look_alikes([a, Print(0, 979, 1000)]), [])
        top = Print(1 << 63, 5, 5)
        self.assertEqual(look_alikes([top, top]), [[0, 1]])

    def test_nothing(self):
        for prints in ([], [None, None], [Print(1, 2, 2)], [None, Print(1, 2, 2)]):
            self.assertEqual(look_alikes(prints), [])

    def test_without_numpy_2(self):
        values = np.random.default_rng(5).integers(0, 2 ** 64, 1000, dtype=np.uint64)
        values[:2] = 0, 2 ** 64 - 1
        with mock.patch.object(checks, "np", mock.Mock(wraps=np, spec=["uint64"], uint64=np.uint64)):
            counts = checks._bit_count(values)
        self.assertEqual(counts.tolist(), [bin(int(v)).count("1") for v in values])

    def test_speed(self):
        values = np.random.default_rng(6).integers(0, 2 ** 64, 5000, dtype=np.uint64)
        prints = [Print(int(v), 1000, 800 + i % 7) for i, v in enumerate(values)]  # all different: the slowest
        start = time.perf_counter()
        self.assertEqual(look_alikes(prints), [])
        self.assertLess(time.perf_counter() - start, 2.0)
        pairs = look_alikes(prints[:2500] * 2)
        self.assertEqual((len(pairs), pairs[0]), (2500, [0, 2500]))


if __name__ == "__main__":
    unittest.main()
