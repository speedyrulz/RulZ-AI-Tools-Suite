"""One crop per match: which matches count, their boxes, the numbered names, what an earlier run left, writing the
crops, and SAM's matches one by one (QT_QPA_PLATFORM=offscreen python -m unittest discover tests). No model: the
tests of ai_mask use made-up network answers with Transformers' own post-processing, and need PyTorch."""
import importlib.util
import itertools
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
import tracemalloc
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import cv2
import numpy as np

from rulz import ai_jpeg, ai_mask, batch, filters, imageio, matches
from rulz.crop import ASPECT_LIMITS, PADDING_MODES, PADDING_REFERENCES, CropSettings, crop_box
from rulz.matches import LeftOut, Match
from rulz.shadows import ShadowEdit, Stroke

APP = Path(__file__).resolve().parent.parent
HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_SAM_LIBS = HAVE_TORCH and ai_mask.libs_installed()


class ImportTests(unittest.TestCase):
    def test_matches_needs_no_window_and_no_model(self):
        code = ("import sys, rulz.matches; "
                "sys.exit(any(m.split('.')[0] in ('torch', 'transformers', 'PySide6') for m in sys.modules))")
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=APP, timeout=60).returncode, 0)


class DistinctTests(unittest.TestCase):
    def test_nearly_the_same_box_counts_once_and_the_surest_wins(self):
        a, b = Match(0.6, (10, 10, 110, 110)), Match(0.9, (12, 10, 112, 112))
        self.assertEqual(matches.distinct([a, b]), ([b], LeftOut(same=1)))

    def test_a_person_right_behind_another_stays(self):
        front, behind = np.zeros((300, 100), bool), np.zeros((300, 100), bool)
        front[60:, :70] = True  # the one behind: a head and one side, around the front one
        behind[:60] = behind[:, 70:] = True
        again = front.copy()
        again[290:] = False
        front, behind, again, nothing = matches.shapes_of(np.stack([front, behind, again, np.zeros_like(front)]))
        self.assertLessEqual(front.nbytes, 2048)
        a, b = Match(0.9, (0, 0, 100, 300), front), Match(0.8, (0, 0, 100, 300), behind)
        self.assertEqual(matches.distinct([a, b]), ([a, b], LeftOut()))
        self.assertEqual(matches.distinct([a, Match(0.8, a.box, again)]), ([a], LeftOut(same=1)))
        # too thin for the small shape: the boxes decide
        self.assertEqual(len(matches.distinct([Match(0.9, a.box, nothing), Match(0.8, a.box, nothing)])[0]), 1)

    def test_a_small_box_does_not_push_out_a_bigger_one(self):
        a, b = Match(0.9, (0, 0, 39, 39)), Match(0.8, (0, 0, 41, 41))
        self.assertEqual(matches.distinct([a, b], smallest=40), ([b], LeftOut(small=1)))

    def test_exactly_the_share_counts_as_the_same(self):
        a, b = Match(0.9, (0, 0, 10, 10)), Match(0.8, (0, 0, 7, 10))  # 70 of 100
        self.assertEqual(matches.distinct([a, b], same=0.7)[0], [a])
        self.assertEqual(len(matches.distinct([a, b], same=0.71)[0]), 2)

    def test_a_small_thing_inside_a_big_one_stays(self):
        person, face = Match(0.9, (0, 0, 100, 300)), Match(0.8, (30, 10, 70, 60))
        self.assertEqual(matches.distinct([person, face])[1], LeftOut())

    def test_only_kept_matches_push_others_out(self):
        # b is the same as a, c the same as b but not as a: c is another thing
        a, b, c = Match(0.9, (0, 0, 100, 10)), Match(0.8, (15, 0, 115, 10)), Match(0.7, (30, 0, 130, 10))
        self.assertEqual(matches.distinct([a, b, c]), ([a, c], LeftOut(same=1)))

    def test_numbered_left_to_right_then_top_to_bottom(self):
        right, left = Match(0.9, (200, 0, 240, 40)), Match(0.5, (0, 90, 40, 130))
        low, high = Match(0.8, (100, 100, 140, 140)), Match(0.7, (90, 0, 150, 60))  # the same centre across
        self.assertEqual(matches.distinct([right, low, high, left])[0], [left, high, low, right])

    def test_small_ones_go_by_the_pictures_pixels(self):
        thin, square = Match(0.9, (0, 0, 9, 100)), Match(0.8, (200, 0, 210, 10))
        self.assertEqual(matches.distinct([thin, square], smallest=40, scale=4.0), ([square], LeftOut(small=1)))
        self.assertEqual(matches.distinct([thin, square], smallest=40), ([], LeftOut(small=2)))
        self.assertEqual(matches.distinct([thin, square])[1], LeftOut())

    def test_the_limit_keeps_the_surest_and_comes_last(self):
        row = [Match(s, (50 * i, 0, 50 * i + 40, 40)) for i, s in enumerate((0.5, 0.9, 0.6, 0.8))]
        tiny, twin = Match(0.99, (300, 0, 302, 2)), Match(0.4, (51, 0, 91, 40))
        kept, out = matches.distinct([*row, tiny, twin], limit=2, smallest=10)
        self.assertEqual((kept, out), ([row[1], row[3]], LeftOut(same=1, small=1, limit=2)))
        self.assertEqual(matches.distinct(row, limit=0), ([], LeftOut(limit=4)))
        self.assertEqual(matches.distinct([]), ([], LeftOut()))

    def test_the_order_they_come_in_does_not_matter(self):
        rng = random.Random(5)
        for _ in range(60):
            some = []
            for _ in range(rng.randint(1, 25)):  # few different places and scores: many ties
                x, y = rng.randint(0, 12) * 5, rng.randint(0, 6) * 5
                some.append(Match(rng.choice((0.5, 0.6, 0.9)), (x, y, x + rng.randint(3, 40), y + rng.randint(3, 40))))
            want = matches.distinct(some, 0.6, 6, 8, 1.5)
            kept, out = want
            self.assertEqual(len(kept) + out.same + out.small + out.limit, len(some))
            self.assertTrue(all(matches._overlap(a.box, b.box) < 0.6 for a, b in itertools.combinations(kept, 2)))
            for _ in range(5):
                rng.shuffle(some)
                self.assertEqual(matches.distinct(some, 0.6, 6, 8, 1.5), want)


class BoxTests(unittest.TestCase):
    def test_the_same_box_as_the_matchs_own_mask_gives(self):
        rng = np.random.default_rng(11)
        pick = lambda options: options[rng.integers(len(options))]  # noqa: E731
        for round_ in range(300):
            mh, mw = (int(n) for n in rng.integers(1, 90, 2))
            size = (mh, mw) if round_ % 4 == 0 else tuple(int(n) for n in rng.integers(1, 700, 2))
            crop = CropSettings(pick(PADDING_MODES), *(float(p) for p in rng.uniform(0, 60, 5)),
                                pick(PADDING_REFERENCES), pick(list(ASPECT_LIMITS)), pick((1, 1, 8, 16, 64)),
                                pick((0.0, 0.0, 0.5, 1.0)))
            some, want = [], []
            for _ in range(rng.integers(1, 5)):  # scattered pixels: nothing like a rectangle
                own = np.zeros((mh, mw), bool)
                ys, xs = rng.integers(0, mh, 6), rng.integers(0, mw, 6)
                own[ys, xs] = True
                some.append(Match(0.9, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)))
                want.append(crop_box(own, crop, *size))
            self.assertEqual(matches.boxes(some, (mh, mw), size, crop), want)

    def test_none_kept(self):
        self.assertEqual(matches.boxes([], (10, 10), (20, 20), CropSettings()), [])


def _stems(names):
    return [os.path.splitext(n)[0].lower() for n in names]


class NameTests(unittest.TestCase):
    def test_numbered(self):
        self.assertEqual(matches.number_names([("photo", ".jpg", 2), ("Dog", ".PNG", 1), ("none", ".jpg", 0)], set()),
                         [["photo_1.jpg", "photo_2.jpg"], ["Dog_1.PNG"], []])

    def test_a_clash_moves_all_of_a_pictures_files(self):
        self.assertEqual(matches.number_names([("photo", ".jpg", 3)], {"photo_3"}),
                         [["photo_prepared_1.jpg", "photo_prepared_2.jpg", "photo_prepared_3.jpg"]])
        self.assertEqual(matches.number_names([("Photo", ".jpg", 2)], {"photo_1", "photo_prepared_2"}),
                         [["Photo_prepared_2_1.jpg", "Photo_prepared_2_2.jpg"]])
        self.assertEqual(matches.number_names([("photo", ".jpg", 2)], {"photo_3", "photo"}),
                         [["photo_1.jpg", "photo_2.jpg"]])  # not in the way

    def test_one_stem_twice_whatever_the_type_and_case(self):
        self.assertEqual(matches.number_names([("a", ".jpg", 2), ("A", ".png", 1), ("a", ".webp", 1)], set()),
                         [["a_1.jpg", "a_2.jpg"], ["A_prepared_1.png"], ["a_prepared_2_1.webp"]])

    def test_a_picture_that_is_called_like_a_numbered_file(self):
        both = [("photo", ".jpg", 2), ("photo_1", ".jpg", 2)]
        self.assertEqual(matches.number_names(both, set()),
                         [["photo_1.jpg", "photo_2.jpg"], ["photo_1_1.jpg", "photo_1_2.jpg"]])
        # saved into their own folder: the source photo_1.jpg must stay
        self.assertEqual(matches.number_names(both, {"photo", "photo_1"}),
                         [["photo_prepared_1.jpg", "photo_prepared_2.jpg"], ["photo_1_1.jpg", "photo_1_2.jpg"]])

    def test_what_is_taken_is_not_changed(self):
        taken = {"x"}
        matches.number_names([("photo", ".jpg", 2)], taken)
        self.assertEqual(taken, {"x"})

    def test_never_a_name_twice_and_always_the_first_base_that_fits(self):
        rng = random.Random(3)
        stems = ["a", "A", "a_1", "a_prepared", "a_prepared_2", "a_1_1", "b"]
        for _ in range(400):
            wanted = [(rng.choice(stems), rng.choice((".jpg", ".png")), rng.randint(0, 3)) for _ in range(9)]
            taken = {f"{rng.choice(stems).lower()}_{rng.randint(1, 3)}" for _ in range(3)}
            used = set(taken)
            for (stem, ext, count), names in zip(wanted, matches.number_names(wanted, taken)):
                for n in itertools.count():  # the rule, spelled out
                    base = stem + ("" if n == 0 else "_prepared" if n == 1 else f"_prepared_{n}")
                    want = [f"{base}_{i}{ext}" for i in range(1, count + 1)]
                    if not used & set(_stems(want)):
                        break
                self.assertEqual(names, want)
                used |= set(_stems(names))

    def test_fast_with_thousands(self):
        for stem in ("photo", None):  # all with one name, from many folders, is the slow case
            t0 = time.perf_counter()
            names = matches.number_names([(stem or f"p{i}", ".jpg", 4) for i in range(5000)], set())
            self.assertLess(time.perf_counter() - t0, 2)  # 0.05 s
            self.assertEqual(len({n for some in names for n in some}), 20000)


class LeftoverTests(unittest.TestCase):
    def test_only_higher_numbers_of_this_picture(self):
        there = ["photo_10.png", "photo_3.jpg", "PHOTO_4.JPG", "photo_4.txt", "photo_5.webp", "photo_04.jpg",
                 "photo_4b.jpg", "photo_prepared_4.jpg", "photo_1_4.jpg", "photo_4", "photo_4.zip", "photo_4.jpg.txt",
                 "my photo_4.jpg", "photo.jpg", "photo_.jpg", "photo_\u0664.jpg", "photo_-4.jpg", "_4.jpg"]
        self.assertEqual(matches.leftovers(there, "Photo", 3),
                         ["PHOTO_4.JPG", "photo_4.txt", "photo_5.webp", "photo_10.png"])
        self.assertEqual(matches.leftovers(there, "photo_prepared", 1), ["photo_prepared_4.jpg"])
        self.assertEqual(matches.leftovers(there, "photo_1", 4), [])
        self.assertEqual(matches.leftovers(["photo_1.jpg", "photo_0.jpg"], "photo", 0), ["photo_1.jpg"])

    def test_signs_in_a_name_mean_nothing(self):
        self.assertEqual(matches.leftovers(["a.b (1)_2.jpg", "axb (1)_2.jpg"], "a.b (1)", 1), ["a.b (1)_2.jpg"])

    def test_every_type_the_app_writes_counts(self):
        there = [f"p_2{ext}" for ext in sorted(imageio.IMAGE_EXTS)]
        self.assertEqual(sorted(matches.leftovers(there, "p", 1)), there)

    def test_many_pictures_in_one_go(self):
        there = [f"P{i}_{n}.jpg" for i in range(5000) for n in range(1, 5)]
        t0 = time.perf_counter()
        left = matches.all_leftovers(there, {f"p{i}": 3 for i in range(5000)})
        self.assertLess(time.perf_counter() - t0, 2)  # 0.05 s
        self.assertEqual(set(left), {f"P{i}_4.jpg" for i in range(5000)})


def _picture(h=240, w=320, channels=3, dtype=np.uint8, seed=3):
    """Noise on slow waves: every filter has something to do."""
    rng = np.random.default_rng(seed)
    waves = np.sin(np.arange(w) / 23)[None, :, None] * np.cos(np.arange(h) / 17)[:, None, None] * 60 + 128
    img = np.clip(waves + rng.normal(0, 25, (h, w, channels)), 0, 255).astype(np.uint8)
    return img if dtype == np.uint8 else img.astype(np.uint16) * 257


def _tiff_with_a_mask(rgba) -> bytes:
    """An uncompressed RGB TIFF with a fourth channel that isn't said to be transparency."""
    h, w = rgba.shape[:2]
    entries = [(256, 4, 1, w), (257, 4, 1, h), (258, 3, 4, 0), (259, 3, 1, 1), (262, 3, 1, 2), (273, 4, 1, 8),
               (277, 3, 1, 4), (278, 4, 1, h), (279, 4, 1, rgba.size), (284, 3, 1, 1), (338, 3, 1, 0)]
    at = 8 + rgba.size
    body = struct.pack("<H", len(entries))
    for tag, kind, count, value in entries:
        body += struct.pack("<HHII", tag, kind, count, at + 2 + 12 * len(entries) + 4 if tag == 258 else value)
    return b"II*\0" + struct.pack("<I", at) + rgba.tobytes() + body + bytes(4) + struct.pack("<4H", 8, 8, 8, 8)


PAINTED = ShadowEdit((Stroke(((0.3, 0.4), (0.6, 0.5)), 0.2),))
BOXES = [(3, 5, 90, 121), (60, 40, 201, 180), (150, 17, 317, 239), (0, 0, 320, 240), (100, 100, 133, 131)]


class CropEachTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tmp = Path(self.dir.name)

    def one_by_one(self, data, name, ext, boxes, cleanup, shadow, mode="balanced"):
        """What crop_one writes for each box: a search that finds just that box, and no border."""
        crop, out = CropSettings(padding_percent=0, aspect_limit="off"), []
        size = imageio.decode(data, name).shape[:2]
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            mask = np.zeros(size, bool)
            mask[y0:y1, x0:x1] = True
            dst = self.tmp / f"one_{i}{ext}"
            self.assertTrue(batch.crop_one(data, name, dst, None, crop, mode, cleanup, shadow,
                                           batch.Found.of(mask, [0.9], size)))
            out.append(dst.read_bytes())
        return out

    def check(self, data, name, ext, cleanup=None, shadow=None, boxes=BOXES):
        data, seen = np.frombuffer(data, np.uint8), []
        targets = [(self.tmp / f"each_{i}{ext}", box) for i, box in enumerate(boxes)]
        with mock.patch.object(ai_mask, "find", side_effect=AssertionError), \
                mock.patch.object(imageio, "decode", side_effect=imageio.decode) as decode:
            self.assertEqual(batch.crop_each(data, name, targets, "balanced", cleanup, shadow, written=seen.append),
                             len(boxes))
        self.assertEqual(decode.call_count, 1)
        self.assertEqual(seen, [dst for dst, _ in targets])
        self.assertEqual([dst.read_bytes() for dst in seen], self.one_by_one(data, name, ext, boxes, cleanup, shadow))

    def test_the_same_files_as_crop_one(self):
        for channels, dtype in itertools.product((1, 3, 4), (np.uint8, np.uint16)):
            data = cv2.imencode(".png", _picture(channels=channels, dtype=dtype))[1].tobytes()
            for cleanup, shadow in ((None, PAINTED), ({}, None), ({"jpeg": 40}, ShadowEdit()), ({"detail": 70}, None),
                                    ({"color": 40}, None), ({"color": 60, "jpeg": 30, "detail": 50}, PAINTED),
                                    ({"detail": 50}, PAINTED)):
                with self.subTest(channels=channels, dtype=dtype.__name__, cleanup=cleanup, shadow=shadow):
                    self.check(data, "a.png", ".png", cleanup, shadow)

    def test_a_masks_channel_stays_out_of_a_png(self):
        data = _tiff_with_a_mask(_picture(channels=4))
        for cleanup in (None, {"color": 40}, {"detail": 40}):
            with self.subTest(cleanup):
                self.check(data, "a.tif", ".png", cleanup)
                self.assertEqual(cv2.imread(str(self.tmp / "each_0.png"), cv2.IMREAD_UNCHANGED).shape[2], 3)

    def test_colour_profile_and_camera_details_come_along(self):
        exif = b"Exif\0\0II*\0" + struct.pack("<IH", 8, 1) + struct.pack("<HHI4s", 0x010F, 2, 4, b"Cam\0") + bytes(4)
        profile = bytearray(range(256))
        profile[:4], profile[16:20], profile[36:40] = struct.pack(">I", 256), b"RGB ", b"acsp"
        icc = b"ICC_PROFILE\0\x01\x01" + profile
        jpeg = cv2.imencode(".jpg", _picture())[1].tobytes()
        parts = b"".join(m + struct.pack(">H", 2 + len(b)) + b for m, b in ((b"\xff\xe1", exif), (b"\xff\xe2", icc)))
        self.check(jpeg[:2] + parts + jpeg[2:], "a.jpg", ".jpg", {"color": 30})
        for i in range(len(BOXES)):
            made = (self.tmp / f"each_{i}.jpg").read_bytes()
            self.assertIn(b"Cam\0", made)
            self.assertIn(bytes(profile), made)

    def test_the_slow_whole_picture_steps_run_once(self):
        data = np.frombuffer(cv2.imencode(".png", _picture())[1].tobytes(), np.uint8)
        targets = [(self.tmp / f"{i}.png", box) for i, box in enumerate(BOXES)]
        for cleanup, shadow in (({"color": 40}, None), ({}, PAINTED)):
            with mock.patch.object(filters, "_prepare", side_effect=filters._prepare) as prepare:
                batch.crop_each(data, "a.png", targets, "balanced", cleanup, shadow)
            self.assertEqual(prepare.call_count, 1)

    def test_an_error_keeps_and_reports_the_files_before_it(self):
        data, seen = np.frombuffer(cv2.imencode(".png", _picture())[1].tobytes(), np.uint8), []
        targets = [(self.tmp / "a.png", BOXES[0]), (self.tmp / "gone" / "b.png", BOXES[1]),
                   (self.tmp / "c.png", BOXES[2])]
        with self.assertRaises(FileNotFoundError):
            batch.crop_each(data, "a.png", targets, "balanced", written=seen.append)
        self.assertEqual(seen, [self.tmp / "a.png"])
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["a.png"])

    def test_cancel_between_files_and_before_writing(self):
        data = np.frombuffer(cv2.imencode(".png", _picture())[1].tobytes(), np.uint8)
        targets = [(self.tmp / f"{i}.png", box) for i, box in enumerate(BOXES)]
        seen = []
        with self.assertRaises(ai_jpeg.Cancelled):
            batch.crop_each(data, "a.png", targets, "balanced", cancel=lambda: len(seen) == 2, written=seen.append)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["0.png", "1.png"])
        for dst in seen:
            dst.unlink()
        cancelled = []  # pressed while a crop is cleaned up: that one isn't written any more
        with mock.patch.object(batch, "process_crop", side_effect=lambda img, *_, **__: cancelled.append(1) or img):
            with self.assertRaises(ai_jpeg.Cancelled):
                batch.crop_each(data, "a.png", targets, "balanced", {"detail": 5}, cancel=lambda: bool(cancelled))
        self.assertEqual(len(cancelled), 1)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_cancel_reaches_best_quality(self):
        data = np.frombuffer(cv2.imencode(".png", _picture())[1].tobytes(), np.uint8)
        stop = lambda: False  # noqa: E731
        for cleanup in ({"jpeg": 5}, {"jpeg": 5, "color": 5}):
            with mock.patch.object(batch, "process_crop", side_effect=batch.process_crop) as run:
                with mock.patch("rulz.filters._jpeg_best", side_effect=ai_jpeg.Cancelled()) as best:
                    with self.assertRaises(ai_jpeg.Cancelled):
                        batch.crop_each(data, "a.png", [(self.tmp / "a.png", BOXES[0])], "best", cleanup, cancel=stop)
            self.assertIs(run.call_args.kwargs["cancel"], stop)
            self.assertTrue(any(a is stop for a in best.call_args.args))

    def test_nothing_to_write_and_unreadable(self):
        broken = np.frombuffer(b"\xff\xd8\xff not a picture " * 9, np.uint8)
        self.assertEqual(batch.crop_each(broken, "b.jpg", [], "balanced"), 0)
        with self.assertRaisesRegex(ValueError, "Can't read b.jpg"):
            batch.crop_each(broken, "b.jpg", [(self.tmp / "b.jpg", BOXES[0])], "balanced")

    def test_memory_is_about_crop_ones(self):
        """In planes: one float32 for each pixel. numpy's own arrays, which tracemalloc sees."""
        h, w = 1200, 1600
        data = cv2.imencode(".bmp", _picture(h, w))[1].reshape(-1)
        box = (0, 0, w - 8, h - 8)
        mask = np.zeros((h, w), bool)
        mask[:h - 8, :w - 8] = True
        found = batch.Found.of(mask, [0.9], (h, w))
        crop = CropSettings(padding_percent=0, aspect_limit="off")

        def peak(work):
            tracemalloc.start()
            try:
                work()
                return tracemalloc.get_traced_memory()[1] / (4 * h * w)
            finally:
                tracemalloc.stop()

        # an encoder's memory is not what is compared, and how many threads happen to work at once isn't either
        with ThreadPoolExecutor(1) as pool, mock.patch.object(filters, "_pool", pool), \
                mock.patch.object(imageio, "save", lambda *_: None):  # a Mock would keep every crop
            for cleanup in (None, {"detail": 40}, {"color": 40, "detail": 40}):
                one = peak(lambda: batch.crop_each(data, "a.bmp", [(Path("a.png"), box)], "balanced", cleanup))
                many = peak(lambda: batch.crop_each(data, "a.bmp", [(Path(f"{i}.png"), box) for i in range(6)],
                                                    "balanced", cleanup))
                known = peak(lambda: batch.crop_one(data, "a.bmp", Path("a.png"), None, crop, "balanced", cleanup,
                                                    None, found))
                with self.subTest(cleanup):
                    self.assertLess(one, known + 0.3)
                    self.assertLess(many, known + 1.0)  # the 8-bit picture stays for the next box: 0.75


class _Inputs(dict):
    def to(self, *_):
        return self


@unittest.skipUnless(HAVE_SAM_LIBS, "needs PyTorch, Transformers and Pillow")
class FindEachTests(unittest.TestCase):
    """Made-up network answers and the real post-processing."""

    def setUp(self):
        import torch
        from transformers import Sam3ImageProcessor

        self.saved, self.runs, self.at_once = ai_mask._model, 0, []
        self.post = Sam3ImageProcessor().post_process_instance_segmentation

        def post(out, **settings):
            self.at_once.append(out.pred_logits.shape[1])
            return self.post(out, **settings)

        g = torch.Generator().manual_seed(7)
        logits = (torch.arange(30) // 2 * 0.2 - 1.0)[torch.randperm(30, generator=g)][None]  # in pairs: ties
        masks = torch.full((1, 30, 36, 36), -8.0)
        for i in range(30):
            y, x = torch.randint(0, 30, (2,), generator=g)
            masks[0, i, y:y + 6, x:x + 6] = 8.0
        masks[0, logits[0] == logits.max()] = -8.0  # the two best have no pixel over the threshold
        self.out = SimpleNamespace(pred_logits=logits, pred_boxes=torch.rand(1, 30, 4), pred_masks=masks,
                                   presence_logits=torch.tensor([[2.0]]))

        def net(**_):
            self.runs += 1
            return self.out

        class Proc:
            post_process_instance_segmentation = staticmethod(post)

            def __call__(self, **_):
                return _Inputs()

        ai_mask._answers.clear()
        ai_mask._model = (net, Proc(), torch.device("cpu"), torch.float32)
        self.img = np.zeros((90, 130, 3), np.uint8)

    def tearDown(self):
        ai_mask._answers.clear()
        ai_mask._model, ai_mask._release_pending = self.saved, False

    def test_the_union_and_scores_of_find_and_each_masks_own_box(self):
        for confidence, threshold in itertools.product((0.05, 0.4, 0.6, 0.99), (0.05, 0.5, 0.95)):
            with self.subTest(confidence=confidence, threshold=threshold):
                mask, found = ai_mask.find_each(self.img, "x", confidence, threshold)
                union, scores = ai_mask.find(self.img, "x", confidence, threshold)
                self.assertEqual((mask.dtype, mask.shape), (bool, (90, 130)))
                np.testing.assert_array_equal(mask, union)
                self.assertEqual([m.score for m in found], scores)
                res = self.post(self.out, threshold=confidence, mask_threshold=threshold, target_sizes=[(90, 130)])[0]
                want = []
                for m in res["masks"].bool().numpy():
                    ys, xs = np.nonzero(m)
                    if len(ys):
                        want.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
                self.assertEqual([m.box for m in found], want)
                self.assertTrue(all(type(n) is int for m in found for n in m.box))
        self.assertGreater(len(ai_mask.find_each(self.img, "x", 0.05)[1]), 2 * ai_mask.MATCHES_AT_ONCE)

    def test_one_run_for_every_way_of_using_the_matches(self):
        ai_mask.find_each(self.img, "x")
        ai_mask.find(self.img, "x", best_only=True)
        ai_mask.find(self.img, "x", 0.3)
        ai_mask.find_each(self.img, " x ", 0.2, 0.7)
        self.assertEqual(self.runs, 1)
        ai_mask._answers.clear()
        ai_mask.find(self.img, "x")
        ai_mask.find_each(self.img, "x")
        self.assertEqual(self.runs, 2)

    def test_no_more_masks_at_once_than_for_the_union(self):
        ai_mask.find(self.img, "x", 0.05)
        union, self.at_once = self.at_once, []
        ai_mask.find_each(self.img, "x", 0.05)
        self.assertEqual(self.at_once, union)
        self.assertLessEqual(max(union), ai_mask.MATCHES_AT_ONCE)

    def test_nothing_found_and_released(self):
        mask, found = ai_mask.find_each(self.img, "x", 1.0)
        self.assertEqual((mask.shape, mask.any(), found), ((90, 130), False, []))
        runs = self.runs
        mask, found = ai_mask.find_each(self.img, "y", _released=ai_mask._releases - 1)
        self.assertEqual((mask.shape, mask.any(), found, self.runs), ((90, 130), False, [], runs))

    def test_to_the_crops(self):
        """From SAM's matches to boxes in the picture: each box has its match in it and lies in the picture."""
        big = cv2.resize(self.img, (2600, 1800))
        mask, found = ai_mask.find_each(big, "x", 0.05)
        self.assertEqual(max(mask.shape), ai_mask.MASK_MAX_SIDE)
        scale = 2600 / mask.shape[1]
        kept, out = matches.distinct(found, limit=5, smallest=100, scale=scale)
        self.assertEqual((len(kept), len(kept) + out.same + out.small + out.limit), (5, len(found)))
        for m, (x0, y0, x1, y1) in zip(kept, matches.boxes(kept, mask.shape, (1800, 2600), CropSettings())):
            self.assertTrue(0 <= x0 <= m.box[0] * scale and m.box[2] * scale <= x1 + 1e-6 and x1 <= 2600)
            self.assertTrue(0 <= y0 <= m.box[1] * scale and m.box[3] * scale <= y1 + 1e-6 and y1 <= 1800)


if __name__ == "__main__":
    unittest.main()
