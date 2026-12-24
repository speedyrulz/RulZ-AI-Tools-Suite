"""What the user made of a picture's matches (rulz/matchset.py), and the parts of matches.py and batch.py that came with
the window. No window, no PyTorch."""
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from rulz import batch, matches
from rulz.crop import CropSettings
from rulz.handbox import HandBox
from rulz.matches import LeftOut, Match
from rulz.matchset import Limits, MatchSet, changed_key, left_out_text, step

MASK, SIZE = (300, 400), (1200, 1600)  # of the mask and the picture: four picture pixels for each of the mask's
PLAIN = CropSettings(padding_percent=0, aspect_limit="off")
ANY = Limits(20, 0)


def match(x0, y0, x1, y1, score=0.9):
    mask = np.zeros((1, *MASK), bool)
    mask[0, y0:y1, x0:x1] = True
    return Match(score, (x0, y0, x1, y1), matches.shapes_of(mask)[0])


def four():
    """In the order SAM gives them, which is not the one from left to right: keys 0-3 are numbers 3, 1, 4, 2."""
    return MatchSet([match(200, 50, 260, 150, 0.9), match(10, 50, 60, 150, 0.8), match(300, 50, 310, 70, 0.7),
                     match(100, 50, 150, 150, 0.6)], MASK, SIZE)


def shown(found, limits=ANY, crop=PLAIN):
    return [(t.key, t.number) for t in found.tiles(limits, crop)]


class MatchSetTests(unittest.TestCase):
    def test_numbers_go_from_left_to_right_and_close_up(self):
        found = four()
        self.assertEqual(shown(found), [(1, 1), (3, 2), (0, 3), (2, 4)])
        found.toggle(3)
        self.assertEqual(shown(found), [(1, 1), (3, 0), (0, 2), (2, 3)])
        found.toggle(3)
        self.assertEqual(shown(found), [(1, 1), (3, 2), (0, 3), (2, 4)])

    def test_the_boxes_are_those_of_the_numbers(self):
        found = four()
        found.toggle(1)
        tiles = found.tiles(ANY, PLAIN)
        self.assertEqual(found.areas(ANY, PLAIN), [t.box for t in sorted(tiles, key=lambda t: t.number) if t.number])
        self.assertEqual(found.areas(ANY, PLAIN),
                         [(400, 200, 600, 600), (800, 200, 1040, 600), (1200, 200, 1240, 280)])

    def test_found_boxes_follow_the_crop_settings_and_say_which_axes_stay_whole(self):
        found = MatchSet([match(0, 50, 400, 150)], MASK, SIZE)
        crop = CropSettings(padding_percent=0, aspect_limit="off", divisible_by=1000)
        tile, = found.tiles(ANY, crop)
        self.assertEqual((tile.box, tile.whole, tile.by_hand), ((0, 0, 1600, 1000), "x", False))
        crop.divisible_by = 1  # the very same object, changed: not taken for the old settings
        self.assertEqual(found.tiles(ANY, crop)[0].box, (0, 200, 1600, 600))

    def test_a_box_by_hand_snaps_and_comes_back_as_it_was(self):
        found, hand = four(), HandBox((101, 203, 511, 799), SIZE)
        found.set_box(3, hand)
        self.assertEqual(found.areas(ANY, PLAIN)[1], hand.box)
        snapped = CropSettings(padding_percent=0, aspect_limit="off", divisible_by=64)
        self.assertEqual(found.areas(ANY, snapped)[1], hand.area(64))
        self.assertEqual([t.by_hand for t in found.tiles(ANY, PLAIN)], [False, True, False, False])
        self.assertEqual(found.areas(ANY, PLAIN)[1], hand.box)
        found.set_box(3, None)
        self.assertEqual(found.areas(ANY, PLAIN)[1], (400, 200, 600, 600))

    def test_limits_count_in_picture_pixels_and_keep_what_was_done(self):
        found = four()
        found.toggle(2)
        found.set_box(2, HandBox((0, 0, 99, 99), SIZE))
        self.assertEqual(shown(found, Limits(20, 40)), [(1, 1), (3, 2), (0, 3), (2, 0)])  # 10 mask pixels are 40
        self.assertEqual(shown(found, Limits(20, 41)), [(1, 1), (3, 2), (0, 3)])
        self.assertEqual(found.not_counted(Limits(20, 41), PLAIN), LeftOut(small=1))
        self.assertEqual(shown(found, Limits(2, 0)), [(1, 1), (0, 2)])  # the surest two
        self.assertEqual(found.not_counted(Limits(2, 0), PLAIN), LeftOut(limit=2))
        self.assertEqual((shown(found)[3], found.tiles(ANY, PLAIN)[3].box), ((2, 0), (0, 0, 99, 99)))

    def test_near_duplicates_can_be_kept(self):
        found = MatchSet([match(10, 10, 100, 100, 0.9), match(11, 10, 101, 100, 0.8), match(200, 10, 290, 100)],
                         MASK, SIZE)
        self.assertEqual((shown(found), found.not_counted(ANY, PLAIN)), ([(0, 1), (2, 2)], LeftOut(same=1)))
        before = found.set_near(True)
        self.assertEqual((shown(found), found.not_counted(ANY, PLAIN)), ([(0, 1), (1, 2), (2, 3)], LeftOut()))
        found.put(before)
        self.assertEqual(shown(found), [(0, 1), (2, 2)])

    def test_two_equal_matches_are_two(self):
        found = MatchSet([match(10, 10, 100, 100), match(10, 10, 100, 100)], MASK, SIZE)
        found.set_near(True)
        found.toggle(1)
        self.assertEqual(sorted(shown(found)), [(0, 1), (1, 0)])

    def test_each_change_gives_what_was_there_before(self):
        found = four()
        first = found.choices
        hand = HandBox((0, 0, 50, 50), SIZE)
        one, two = found.toggle(0), found.set_box(1, hand)
        self.assertIs(one, first)
        self.assertEqual((two.left_out, dict(two.boxes)), ({0}, {}))  # not touched by what came after
        self.assertEqual((changed_key(found.choices, two), changed_key(two, one)), (1, 0))
        self.assertIsNone(changed_key(found.choices, one))  # two matches
        self.assertIsNone(changed_key(one, first))
        found.put(two)
        found.put(one)
        self.assertEqual(shown(found), shown(four()))

    def test_a_match_without_a_box_does_not_count(self):
        found = four()
        real = matches.boxes
        with mock.patch.object(matches, "boxes", lambda *a: [None, *real(*a)[1:]]):
            self.assertEqual(shown(found), [(3, 1), (0, 2), (2, 3)])
            self.assertEqual(len(found.areas(ANY, PLAIN)), 3)

    def test_why_there_is_no_crop(self):
        self.assertEqual(MatchSet([], MASK, SIZE).why_none(ANY, PLAIN), "nothing found")
        found = MatchSet([match(10, 10, 20, 20)], MASK, SIZE)
        self.assertEqual(found.why_none(Limits(20, 100), PLAIN), "every match is too small")
        found.toggle(0)
        self.assertEqual((found.areas(ANY, PLAIN), found.why_none(ANY, PLAIN)), ([], "you left every match out"))

    def test_boxes_are_worked_out_once(self):
        found = four()
        with mock.patch.object(matches, "boxes", side_effect=matches.boxes) as boxes:
            found.tiles(ANY, PLAIN)
            found.toggle(0)
            found.set_box(1, HandBox((0, 0, 50, 50), SIZE))
            found.areas(ANY, CropSettings(padding_percent=0, aspect_limit="off"))
            found.not_counted(ANY, PLAIN)
            self.assertEqual(boxes.call_count, 1)
            found.tiles(ANY, CropSettings())
            found.tiles(Limits(3, 0), CropSettings())
            self.assertEqual(boxes.call_count, 3)

    def test_step(self):
        tiles = four().tiles(ANY, PLAIN)
        self.assertEqual([step(tiles, None, 1), step(tiles, None, -1), step(tiles, 99, 1)], [1, 2, 1])
        self.assertEqual([step(tiles, 1, 1), step(tiles, 3, -1), step(tiles, 1, -1), step(tiles, 2, 1)], [3, 1, 1, 2])
        self.assertIsNone(step([], None, 1))

    def test_the_words_for_what_does_not_count(self):
        self.assertEqual(left_out_text(LeftOut(same=1, small=2, limit=3)),
                         "2 too small, 1 found twice, 3 over the limit")
        self.assertEqual(left_out_text(LeftOut()), "")

    def test_it_holds_no_mask(self):
        found = four()
        found.tiles(ANY, PLAIN)
        self.assertLess(sum(m.shape.nbytes for m in found.matches), MASK[0] * MASK[1] / 8)
        self.assertLess(sys.getsizeof(found._last[1]), 500)


class NamesTests(unittest.TestCase):
    """number_names() with the pictures that are in the folder."""

    def test_the_very_same_name_is_replaced_and_another_type_is_in_the_way(self):
        names = lambda ext, there: matches.number_names([("Photo", ext, 2)], set(), there)[0]  # noqa: E731
        self.assertEqual(names(".JPG", {"photo_1": {"photo_1.jpg"}, "photo_2": {"photo_2.jpg"}}),
                         ["Photo_1.JPG", "Photo_2.JPG"])
        self.assertEqual(names(".jpg", {"photo_2": {"photo_2.png"}}),
                         ["Photo_prepared_1.jpg", "Photo_prepared_2.jpg"])
        self.assertEqual(names(".jpg", {"photo_1": {"photo_1.jpg", "photo_1.mp4"}})[0], "Photo_prepared_1.jpg")

    def test_two_types_of_one_name(self):
        there = {"photo_1": {"photo_1.png"}}
        self.assertEqual(matches.number_names([("photo", ".jpg", 1), ("photo", ".png", 1)], set(), there),
                         [["photo_prepared_1.jpg"], ["photo_1.png"]])

    def test_always_the_first_base_that_fits(self):
        rng = random.Random(5)
        stems, exts = ["a", "A", "a_1", "a_prepared"], (".jpg", ".png")
        for _ in range(400):
            wanted = [(rng.choice(stems), rng.choice(exts), rng.randint(0, 3)) for _ in range(6)]
            there = {f"{rng.choice(stems).lower()}_{rng.randint(1, 3)}": None for _ in range(3)}
            there = {k: {k + rng.choice(exts)} for k in there}
            used = set()
            for (stem, ext, count), names in zip(wanted, matches.number_names(wanted, set(), there)):
                n = 0
                while True:  # the rule, spelled out
                    base = stem + ("" if n == 0 else "_prepared" if n == 1 else f"_prepared_{n}")
                    want = [f"{base}_{i}" for i in range(1, count + 1)]
                    if not any(w.lower() in used or there.get(w.lower(), set()) - {(w + ext).lower()} for w in want):
                        break
                    n += 1
                self.assertEqual(names, [w + ext for w in want])
                used |= {w.lower() for w in want}

    def test_fast_when_all_are_in_the_way(self):
        there = {}
        for n in range(3000):
            base = "photo" if n == 0 else "photo_prepared" if n == 1 else f"photo_prepared_{n}"
            there[f"{base}_1"] = {f"{base}_1.png"}
        start = time.perf_counter()
        names = matches.number_names([("photo", ".jpg", 2)] * 3000, set(), there)
        self.assertLess(time.perf_counter() - start, 3)
        self.assertEqual(names[0], ["photo_prepared_3000_1.jpg", "photo_prepared_3000_2.jpg"])


class CropEachTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.data = np.frombuffer(cv2.imencode(".png", np.full((60, 80, 3), 9, np.uint8))[1].tobytes(), np.uint8)
        self.targets = [(self.tmp / f"{i}.png", (0, 0, 20, 20)) for i in range(2)]

    def test_another_size_writes_nothing(self):
        with self.assertRaisesRegex(batch.BoxMisfit, "a.png now has another size than when its matches were found"):
            batch.crop_each(self.data, "a.png", self.targets, "balanced", size=(80, 60))
        self.assertEqual(list(self.tmp.iterdir()), [])
        self.assertEqual(batch.crop_each(self.data, "a.png", self.targets, "balanced", size=(60, 80)), 2)

    def test_a_file_that_became_another_kind_writes_nothing(self):
        for as_png, now in ((True, False), (False, True)):
            with mock.patch.object(batch, "becomes_png", return_value=now), \
                    self.assertRaisesRegex(ValueError, "This file changed"):
                batch.crop_each(self.data, "a.png", self.targets, "balanced", as_png=as_png)
            self.assertEqual(list(self.tmp.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
