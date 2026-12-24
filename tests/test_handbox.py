"""rulz/handbox.py, the crop box set by hand, and crop_one cropping to it. No model and no window."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from rulz import ai_jpeg, ai_mask, batch, imageio
from rulz.batch import FindSettings
from rulz.crop import CropSettings
from rulz.handbox import MIN_SIDE, HandBox, drag, draw, hit, nudge, outside_shape, snapped, still_whole, whole_axes

HANDLES = ("n", "s", "e", "w", "ne", "nw", "se", "sw", "move")
CLEAN = {"color": 40, "jpeg": 30, "detail": 20}


class DictTests(unittest.TestCase):
    def test_round_trip_through_json(self):
        b = HandBox((np.int64(1), 2, 30, 40), (np.int32(50), 60))
        d = json.loads(json.dumps(b.to_dict()))
        self.assertEqual(HandBox.from_dict(d), b)

    def test_damaged_gives_none(self):
        good = {"box": [0, 0, 10, 10], "size": [10, 10]}
        self.assertIsNotNone(HandBox.from_dict(good))
        bad = [None, 1, "x", [], {}, {"box": good["box"]}, {"size": good["size"]}]
        for box in (None, "0000", [0, 0, 10], [0, 0, 10, 10, 1], [0, 0, 10.0, 10], [False, 0, 10, 10],
                    [0, 0, True, 10], [-1, 0, 10, 10], [0, 0, 11, 10], [0, 0, 10, 11], [5, 0, 5, 10],
                    [0, 6, 10, 5], [0, 0, "10", 10], [0, 0, float("nan"), 10], {0: 1, 1: 2, 2: 3, 3: 4}):
            bad.append({**good, "box": box})
        for size in (None, [10], [10, 10, 3], [0, 10], [-10, 10], [10.0, 10], [True, 10], [10, 10 ** 30]):
            bad.append({**good, "size": size})
        for d in bad:
            with self.subTest(d=d):
                self.assertIsNone(HandBox.from_dict(d))

    def test_fits(self):
        b = HandBox((0, 0, 5, 5), (20, 30))
        self.assertTrue(b.fits((20, 30)))
        self.assertTrue(b.fits((20, 30, 3)))
        self.assertFalse(b.fits((30, 20)))


class GestureTests(unittest.TestCase):
    SIZE = (200, 300)  # height, width

    def test_snapped(self):
        self.assertEqual(snapped((10, 10, 110, 75), self.SIZE, 1), (10, 10, 110, 75))
        self.assertEqual(snapped((10, 10, 110, 75), self.SIZE, 64), (0, 10, 128, 74))  # nearest, about the centre
        self.assertEqual(snapped((0, 0, 3, 3), self.SIZE, 64), (0, 0, 64, 64))  # at least one multiple
        self.assertEqual(snapped((5, 5, 20, 20), (40, 300), 64)[1::2], (0, 40))  # smaller than one: the whole axis

    def test_hit(self):
        box = (100, 50, 200, 150)
        for point, want in (((100, 50), "nw"), ((204, 46), "ne"), ((96, 154), "sw"), ((199, 149), "se"),
                            ((150, 48), "n"), ((150, 153), "s"), ((97, 100), "w"), ((203, 100), "e"),
                            ((150, 100), "move"), ((150, 30), None), ((250, 100), None)):
            with self.subTest(point=point):
                self.assertEqual(hit(box, *point, 5), want)

    def test_a_box_smaller_than_the_reach_moves_and_resizes(self):
        box = (100, 100, 104, 104)
        self.assertEqual(hit(box, 102, 102, 20), "move")
        self.assertEqual(hit(box, 90, 90, 20), "nw")
        self.assertEqual(hit(box, 115, 102, 20), "e")
        self.assertEqual(hit(box, 102, 115, 20), "s")

    def test_drag(self):
        box = (100, 50, 164, 114)
        self.assertEqual(drag(box, "e", 10, 99, self.SIZE, 1), (100, 50, 174, 114))
        self.assertEqual(drag(box, "nw", -16, -16, self.SIZE, 16), (84, 34, 164, 114))
        self.assertEqual(drag(box, "e", -500, 0, self.SIZE, 1), (100, 50, 100 + MIN_SIDE, 114))  # no flip
        self.assertEqual(drag(box, "w", 500, 0, self.SIZE, 64), (100, 50, 164, 114))
        self.assertEqual(drag(box, "se", 999, 999, self.SIZE, 64), (100, 50, 292, 178))
        self.assertEqual(drag(box, "move", 999, -999, self.SIZE, 1), (236, 0, 300, 64))
        self.assertEqual(drag(box, None, 5, 5, self.SIZE, 1), box)

    def test_a_press_alone_does_not_grow_a_tiny_box(self):
        self.assertEqual(drag((10, 10, 14, 14), "se", 0, 0, self.SIZE, 1), (10, 10, 14, 14))

    def test_a_side_without_room_for_the_smallest_size_stays(self):
        self.assertEqual(drag((0, 50, 8, 100), "w", 3, 0, self.SIZE, 1), (0, 50, 8, 100))

    def test_draw(self):
        self.assertIsNone(draw(10, 10, 25, 25, self.SIZE, 1))
        self.assertEqual(draw(10, 10, 100, 12, self.SIZE, 1), (10, 10, 100, 26))  # long enough one way
        self.assertEqual(draw(100, 100, 36, 36, self.SIZE, 64), (36, 36, 100, 100))
        self.assertEqual(draw(-50, -50, 999, 999, self.SIZE, 1), (0, 0, 300, 200))
        self.assertEqual(draw(295, 100, 299, 150, self.SIZE, 1), (284, 100, 300, 150))
        self.assertIsNone(draw(0, 0, 500, 500, (10, 10), 1))

    def test_nudge(self):
        box = (100, 50, 164, 114)
        self.assertEqual(nudge(box, "move", 1, 0, self.SIZE, 64), (101, 50, 165, 114))
        self.assertEqual(nudge(box, "move", 0, -10, self.SIZE, 1), (100, 40, 164, 104))
        self.assertEqual(nudge(box, "e", 1, 0, self.SIZE, 64), (100, 50, 228, 114))
        self.assertEqual(nudge(box, "s", 0, -1, self.SIZE, 8), (100, 50, 164, 106))

    def test_outside_shape(self):
        self.assertFalse(outside_shape((0, 0, 10, 1000), None))
        self.assertFalse(outside_shape((0, 0, 100, 101), 1.0))  # one pixel is rounding
        self.assertTrue(outside_shape((0, 0, 100, 102), 1.0))
        self.assertFalse(outside_shape((0, 0, 67, 100), 1.5))
        self.assertTrue(outside_shape((0, 0, 200, 100), 1.5))


class RandomTests(unittest.TestCase):
    def check(self, box, size, multiple):
        x0, y0, x1, y1 = box
        self.assertTrue(all(type(v) is int for v in box), box)
        self.assertTrue(0 <= x0 < x1 <= size[1] and 0 <= y0 < y1 <= size[0], (box, size, multiple))
        for length, limit in ((x1 - x0, size[1]), (y1 - y0, size[0])):
            if multiple > 1:
                self.assertTrue(length % multiple == 0 or (length == limit < multiple), (box, size, multiple))

    def test_the_promises(self):
        rng = random.Random(17)
        for n in range(20000):
            top = 40 if n % 2 else 3000  # half of them tiny pictures
            height, width = size = (rng.randint(1, top), rng.randint(1, top))
            multiple = rng.choice((1, 2, 3, 8, 16, 64, 100, 5000))
            x0, y0 = rng.randrange(width), rng.randrange(height)
            raw = (x0, y0, rng.randint(x0 + 1, width), rng.randint(y0 + 1, height))
            start = snapped(raw, size, multiple)
            self.check(start, size, multiple)
            self.assertEqual(snapped(start, size, multiple), start)

            handle = rng.choice(HANDLES)
            dx, dy = (rng.choice((0, rng.uniform(-50, 50), rng.uniform(-4000, 4000))) for _ in range(2))
            got = drag(raw, handle, dx, dy, size, multiple)
            self.check(got, size, multiple)
            self.assertEqual(drag(raw, handle, dx, dy, size, multiple), got)
            self.assertEqual(drag(raw, handle, 0, 0, size, multiple), start)  # back where it began: no drift
            if handle == "move":
                self.assertEqual((got[2] - got[0], got[3] - got[1]), (start[2] - start[0], start[3] - start[1]))
            else:
                for axis, low, high, d in ((0, "w", "e", round(dx)), (1, "n", "s", round(dy))):
                    before, after = (start[axis], start[axis + 2]), (got[axis], got[axis + 2])
                    if low in handle:
                        self.assertEqual(after[1], before[1])
                    elif high in handle:
                        self.assertEqual(after[0], before[0])
                    else:
                        self.assertEqual(after, before)
                    if after != before:
                        self.assertGreaterEqual(after[1] - after[0], min(max(multiple, MIN_SIDE), before[1] - before[0]))

            points = [rng.uniform(-20, side + 20) for side in (width, height, width, height)]
            drawn = draw(*points, size, multiple)
            if drawn is not None:
                self.check(drawn, size, multiple)
                for length, limit in ((drawn[2] - drawn[0], width), (drawn[3] - drawn[1], height)):
                    if limit // multiple * multiple >= max(multiple, MIN_SIDE):
                        self.assertGreaterEqual(length, max(multiple, MIN_SIDE))
            self.check(nudge(raw, handle, rng.choice((-10, -1, 1, 10)), rng.choice((-1, 0, 1)), size, multiple),
                       size, multiple)


class WholeAxisTests(unittest.TestCase):
    """A found box takes a whole axis that is no multiple when a smaller one would cut into what was found."""

    SIZE = (100, 400)
    FOUND = (64, 0, 192, 100)

    def test_which_axes(self):
        self.assertEqual(whole_axes(self.FOUND, self.SIZE, 64), "y")
        self.assertEqual(whole_axes(self.FOUND, self.SIZE, 50), "")  # a multiple anyway
        self.assertEqual(whole_axes((0, 0, 400, 100), self.SIZE, 64), "xy")
        self.assertEqual(whole_axes(self.FOUND, self.SIZE, 1), "")

    def test_it_stays_until_it_is_touched(self):
        for handle, dx, dy, want in (("e", 64, 0, (64, 0, 256, 100)), ("move", 10, 10, (74, 0, 202, 100)),
                                     ("ne", 64, 0, (64, 0, 256, 100)), ("s", 0, 9, self.FOUND),
                                     ("s", 0, -20, (64, 0, 192, 64)), ("n", 0, 20, (64, 36, 192, 100))):
            with self.subTest(handle=handle, dy=dy):
                got = drag(self.FOUND, handle, dx, dy, self.SIZE, 64, "y")
                self.assertEqual(got, want)
                self.assertEqual(still_whole(got, self.SIZE, "y"), "y" if want[3] - want[1] == 100 else "")
        self.assertEqual(nudge(self.FOUND, "e", 1, 0, self.SIZE, 64, "y"), (64, 0, 256, 100))

    def test_kept_with_the_box(self):
        b = HandBox(self.FOUND, self.SIZE, "y")
        self.assertEqual(HandBox.from_dict(json.loads(json.dumps(b.to_dict()))), b)
        self.assertEqual(b.area(64), self.FOUND)
        self.assertEqual(HandBox(self.FOUND, self.SIZE).area(64), (64, 18, 192, 82))
        self.assertNotIn("whole", HandBox(self.FOUND, self.SIZE).to_dict())
        for bad in ("x", "yx", 1, None, ["y"]):  # the box doesn't take the whole width
            self.assertIsNone(HandBox.from_dict({**b.to_dict(), "whole": bad}), bad)


class CropOneTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.dir.name)
        self.img = np.random.default_rng(3).integers(0, 256, (80, 120, 3), dtype=np.uint8)
        self.src = self.tmp / "a.png"
        self.src.write_bytes(cv2.imencode(".png", self.img)[1].tobytes())
        self.find = FindSettings("")
        self.crop = CropSettings(divisible_by=16)

    def tearDown(self):
        self.dir.cleanup()

    def run_one(self, dst, box, **more):
        # torch: None in sys.modules makes any import of it fail
        with mock.patch.object(ai_mask, "find", side_effect=AssertionError("searched")), \
                mock.patch.dict(sys.modules, {"torch": None}):
            return batch.crop_one(imageio.read(self.src), self.src.name, dst, self.find, self.crop, "balanced",
                                  box=box, **more)

    def test_the_given_box_is_cropped(self):
        dst = self.tmp / "out.png"
        kept = []
        self.assertTrue(self.run_one(dst, HandBox((10, 5, 60, 40), (80, 120)), keep=kept.append))
        x0, y0, x1, y1 = snapped((10, 5, 60, 40), (80, 120), 16)
        np.testing.assert_array_equal(cv2.imread(str(dst)), self.img[y0:y1, x0:x1])
        self.assertEqual(kept, [])

    def test_cleaned_up_as_the_same_box_found(self):
        x0, y0, x1, y1 = 16, 16, 64, 48
        mask = np.zeros((80, 120), dtype=bool)
        mask[y0:y1, x0:x1] = True
        self.crop = CropSettings(divisible_by=16, padding_percent=0, aspect_limit="off")
        by_hand, found = self.tmp / "hand.png", self.tmp / "found.png"
        self.assertTrue(self.run_one(by_hand, HandBox((x0, y0, x1, y1), (80, 120)), cleanup=CLEAN))
        self.assertTrue(batch.crop_one(imageio.read(self.src), self.src.name, found, self.find, self.crop, "balanced",
                                       cleanup=CLEAN, found=batch.Found.of(mask, [1.0], (80, 120))))
        self.assertEqual(by_hand.read_bytes(), found.read_bytes())

    def test_a_whole_axis_is_cropped_whole(self):
        self.crop = CropSettings(divisible_by=64)
        self.assertTrue(self.run_one(self.tmp / "out.png", HandBox((0, 0, 64, 80), (80, 120), "y")))
        self.assertEqual(cv2.imread(str(self.tmp / "out.png")).shape[:2], (80, 64))

    def test_another_size_is_refused_and_nothing_written(self):
        dst = self.tmp / "out.png"
        with self.assertRaisesRegex(batch.BoxMisfit, "another size"):
            self.run_one(dst, HandBox((0, 0, 20, 20), (120, 80)))
        self.assertEqual(list(self.tmp.iterdir()), [self.src])

    def test_cancel_writes_nothing(self):
        with self.assertRaises(ai_jpeg.Cancelled):
            self.run_one(self.tmp / "out.png", HandBox((0, 0, 20, 20), (80, 120)), cancel=lambda: True)
        self.assertEqual(list(self.tmp.iterdir()), [self.src])


class SmallBoxes(unittest.TestCase):
    """Boxes under the smallest size a gesture makes: found ones, or snapped with a smaller Divisible by."""

    def test_dragging_inwards_never_widens(self):
        self.assertEqual(nudge((0, 0, 8, 8), "e", -1, 0, (40, 40), 8), (0, 0, 8, 8))
        self.assertEqual(drag((10, 10, 15, 60), "w", 3, 0, (100, 100), 1), (10, 10, 15, 60))

    def test_a_side_reaches_a_border_close_by(self):
        self.assertEqual(drag((290, 0, 295, 50), "e", 5, 0, (200, 300), 1), (290, 0, 300, 50))


if __name__ == "__main__":
    unittest.main()
