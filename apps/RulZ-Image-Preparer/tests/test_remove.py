"""The Remove brush (rulz/remove.py): only painted pixels change, nothing of the mark comes back, results are kept
safely, and what goes wrong is said plainly. Most of it runs with a stand-in for the model, without onnxruntime; the
last class uses the real one and is skipped where that isn't set up."""
import dataclasses
import errno
import hashlib
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

from rulz import config, imageio, remove, shadows
from rulz.ai_jpeg import Cancelled
from rulz.remove import NotReady, Patches, RemoveEdit
from rulz.shadows import Stroke

APP = Path(__file__).resolve().parents[1]
LINE = RemoveEdit((Stroke(((0.3, 0.5), (0.7, 0.5)), 0.03),))
READY = remove.ready()  # looked at before any test moves the data folder


class _MeanModel:
    """Stands in for the network: fills the hole with the mean color of the rest, moved by `off`."""

    def __init__(self, off=0.0, wait=None):
        self.off, self.wait = np.float32(off), wait
        self.seen = []
        self.started = threading.Event()

    def __call__(self, rgb, hole):
        assert rgb.dtype == np.float32 and hole.dtype == bool and rgb.shape == (*hole.shape, 3)
        assert 0 <= rgb.min() and rgb.max() <= 1
        self.seen.append((rgb.copy(), hole.copy()))
        self.started.set()
        if self.wait is not None:
            self.wait.wait(10)
        out = rgb.copy()
        out[hole] = np.clip(rgb[~hole].mean(axis=0) + self.off, 0, 1)
        return out


def _picture(h=200, w=300, channels=3, dtype=np.uint8, seed=0):
    rng = np.random.default_rng(seed)
    a = np.linspace(0.3, 0.6, w)[None, :, None] + rng.normal(0, 0.02, (h, w, max(1, channels)))
    a = np.clip(a, 0, 1)
    if channels == 4:
        a[..., 3] = 1
    a = a.astype(dtype) if np.dtype(dtype).kind == "f" else np.rint(a * np.iinfo(dtype).max).astype(dtype)
    return a[..., 0] if channels == 0 else a


class _WithModel(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        env = mock.patch.dict(os.environ, LOCALAPPDATA=str(self.dir / "data"))
        env.start()
        self.addCleanup(env.stop)
        self.use(_MeanModel())
        self.addCleanup(remove.release)

    def use(self, model):
        remove.release()
        remove._model = self.model = model

    @property
    def runs(self):
        return len(self.model.seen)


class EditTests(unittest.TestCase):
    def test_active(self):
        self.assertFalse(RemoveEdit().active)
        self.assertFalse(RemoveEdit((Stroke(((0.5, 0.5),), 0.1, True),)).active)
        self.assertTrue(LINE.active)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            LINE.strokes = ()

    def test_through_json_and_back(self):
        edit = RemoveEdit((Stroke(((0.1, 0.30000000000000004), (1 / 3, 1.0)), 0.05), Stroke(((0.0, 0.0),), 0.2, True)))
        self.assertEqual(RemoveEdit.from_dict(json.loads(json.dumps(edit.to_dict()))), edit)
        self.assertEqual(RemoveEdit.from_dict({}), RemoveEdit())
        # written like the shadow brush's strokes, so one check of a session file can read both
        self.assertEqual(edit.to_dict()["strokes"], shadows.ShadowEdit(edit.strokes).to_dict()["strokes"])

    def test_numbers_that_cannot_be_drawn_are_refused(self):
        """They raised OpenCV's own errors, or painted nothing while the picture counted as painted."""
        nan = float("nan")
        for points, radius in ((((0.5, 0.5),), 200.0), (((1e6, 1e6),), 0.02), (((nan, 0.5), (0.5, 0.5)), 0.02),
                               (((0.5, 0.5),), nan), (((0.5, 0.5),), 0.0), (((0.5, 0.5),), -1.0),
                               (((-1e8, 0.5), (0.5, 0.5)), 0.02), (((0.5, float("inf")),), 0.02)):
            with self.subTest(points=points, radius=radius):
                with self.assertRaisesRegex(ValueError, "can't be drawn"):
                    RemoveEdit((Stroke(points, radius),))
                with self.assertRaisesRegex(ValueError, "can't be drawn"):
                    RemoveEdit.from_dict({"strokes": [{"p": points, "r": radius}]})
        # the furthest that is taken can be drawn
        edit = RemoveEdit((Stroke(((-1.0, -1.0), (2.0, 2.0)), remove.MAX_RADIUS),))
        self.assertGreater(remove.painted_area(edit, 20, 30).mean(), 0.9)

    def test_the_painted_area_is_drawn_at_full_size(self):
        """The shadow brush draws at 2048 pixels at most and scales up; here every pixel counts."""
        edit = RemoveEdit((Stroke(((0.5, 0.5),), 0.01), Stroke(((0.5, 0.5),), 0.002, True)))
        mask = remove.painted_area(edit, 2400, 3600)
        self.assertEqual((mask.shape, mask.dtype), ((2400, 3600), np.dtype(bool)))
        yy, xx = np.mgrid[:2400, :3600]
        far = np.hypot(yy - 1200, xx - 1800)
        self.assertTrue(mask[(far > 9) & (far < 35)].all())
        self.assertFalse(mask[(far < 5) | (far > 38)].any())
        self.assertFalse(remove.painted_area(RemoveEdit(), 20, 30).any())


class FillTests(_WithModel):
    def test_nothing_outside_the_painted_area_changes(self):
        for dtype in (np.uint8, np.uint16, np.float32):
            for channels in (0, 1, 3, 4):
                with self.subTest(dtype=dtype.__name__, channels=channels):
                    img = _picture(channels=channels, dtype=dtype)
                    if channels == 4:
                        img[:40, :, 3] = 0
                    before = img.copy()
                    out = remove.fill(img, LINE)
                    mask = remove.painted_area(LINE, 200, 300)
                    self.assertEqual((out.shape, out.dtype), (img.shape, img.dtype))
                    np.testing.assert_array_equal(img, before)
                    np.testing.assert_array_equal(out[~mask], img[~mask])
                    self.assertTrue((out[mask] != img[mask]).any())
                    if channels == 4:
                        np.testing.assert_array_equal(out[..., 3], img[..., 3])

    def test_values_that_are_no_colors_stay_and_do_not_spread(self):
        img = _picture(dtype=np.float32)
        img[:10], img[10:20], img[20:30] = np.nan, np.inf, 9.0
        out = remove.fill(img, LINE)
        mask = remove.painted_area(LINE, 200, 300)
        np.testing.assert_array_equal(out[~mask], img[~mask])
        self.assertTrue(np.isfinite(out[mask]).all())

    def test_the_fill_has_nothing_of_what_was_painted_over(self):
        """The first recipe mixed up to two thirds of the old pixel into the edge of the fill: an outline."""
        mask = remove.painted_area(LINE, 200, 300)
        fills = []
        for mark in (0, 255):
            img = _picture()
            img[mask] = mark
            fills.append(remove.fill(img, LINE))
        np.testing.assert_array_equal(*fills)

    def test_the_model_never_sees_the_rim_of_the_painted_area(self):
        remove.fill(_picture(), LINE)
        (_, hole), = self.model.seen
        far = cv2.distanceTransform((~remove.painted_area(LINE, 200, 300)).astype(np.uint8), cv2.DIST_L2, 5)
        self.assertTrue(hole[far <= 2.5].all())
        self.assertFalse(hole[far > 4.5].any())

    def test_a_brush_that_leaves_the_marks_edge_unpainted(self):
        """The mark reaches 2 pixels further than the painted area: it must not be drawn into the fill again."""
        img = np.full((200, 300, 3), 100, np.uint8)
        mask = remove.painted_area(LINE, 200, 300)
        img[cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 255
        fill = remove.fill(img, LINE)[mask].astype(int)
        self.assertLess(abs(fill - 100).max(), 14)  # of the 155 the mark is brighter
        self.assertLess(abs(fill - 100).mean(), 3)

    def test_the_soft_edge_of_a_mark_does_not_pull_the_fill(self):
        """A tight brush on a smoothly drawn mark: what is left of it beside the paint made the fill up to 6 levels
        brighter, a ghost of the mark."""
        mask = remove.painted_area(LINE, 200, 300)
        far = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
        for left in (40, 90, 155):
            img = np.full((200, 300, 3), 100, np.uint8)
            img[mask], img[(far > 0) & (far < 1.2)] = 255, 100 + left
            fill = remove.fill(img, LINE)[mask].astype(int)
            self.assertLessEqual(np.abs(fill - 100).max(), 1)

    def test_nor_does_a_wide_soft_edge(self):
        """It reaches past the hidden pixels: 14 levels while it was taken for the picture's own detail."""
        mask = remove.painted_area(LINE, 200, 300)
        far = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
        noise = np.random.default_rng(1).normal(0, 2, (200, 300, 1))
        img = np.where(mask, 255, 100 + 155 * 0.6 * np.exp(-(far / 2.5) ** 2))[..., None] + noise
        img = np.clip(np.rint(np.repeat(img, 3, axis=2)), 0, 255).astype(np.uint8)
        self.assertLess(remove.fill(img, LINE)[mask].astype(int).mean() - 100, 3)

    def test_a_fill_of_the_wrong_tone_has_no_step_at_its_edge(self):
        """In 16 bits too, where 1 of 255 is 257 steps."""
        for dtype, one in ((np.uint8, 1), (np.uint16, 257)):
            self.use(_MeanModel(off=3 / 255))
            out = remove.fill(np.full((200, 300, 3), 100 * one, dtype), LINE).astype(float) / one
            column = out[:, 150, 0] - 100
            painted = remove.painted_area(LINE, 200, 300)[:, 150]
            self.assertLessEqual(np.abs(np.diff(column)).max(), 1)
            self.assertLess(abs(column[painted][0]), 0.8)
            self.assertGreater(column[painted].max(), 1)

    def test_16_bit_pictures_are_filled_in_16_bits(self):
        img = _picture(dtype=np.uint16)
        mask = remove.painted_area(LINE, 200, 300)
        out = remove.fill(img, LINE)
        self.assertGreater(len(np.unique(out[mask] % 257)), 50)  # in 8 bits scaled up, all would be 0
        small = remove.fill(imageio.to_8bit(img), LINE)
        self.assertLess(np.abs(out[mask] / 257 - small[mask]).max(), 1.5)

    def test_10_and_12_bits_in_a_16_bit_file(self):
        """The model saw them almost black, and drew a pattern."""
        full = _picture(dtype=np.uint16)
        mask = remove.painted_area(LINE, 200, 300)
        want = remove.fill(full, LINE)[mask] / 65535
        for bits, white in ((10, 1023), (12, 4095)):
            img = np.rint(full / 65535 * white).astype(np.uint16)
            img[0, 0] = white  # white is the most there can be
            img[mask] = 65535  # the mark isn't part of what is known
            out = remove.fill(img, LINE)
            np.testing.assert_array_equal(out[~mask], img[~mask])
            self.assertLess(np.abs(out[mask] / white - want).max(), 4 / white)
            self.assertAlmostEqual(self.model.seen[-1][0][0, 0, 0], 1.0, 5)
            img[0, 0] = white + 1  # not plainly a picture of fewer bits: nothing is made brighter
            remove.fill(img, LINE)
            self.assertLess(self.model.seen[-1][0][0, 0, 0], 0.26)

    def test_lights_over_1_in_a_float_picture(self):
        img = np.full((200, 300, 3), 2.0, np.float32)
        img[:, 150:] = 0.5
        out = remove.fill(img, LINE)
        self.assertGreater(out[100, 95, 0], 1.0)

    def test_gray_stays_gray(self):
        self.use(_MeanModel(off=(0.05, 0.0, -0.05)))  # a model that tints
        gray = _picture(channels=0)
        self.assertEqual(remove.fill(gray, LINE).ndim, 2)
        color = cv2.merge([gray] * 3)  # a black-and-white photo saved in color, with a red mark
        mask = remove.painted_area(LINE, 200, 300)
        color[mask] = (0, 0, 255)
        out = remove.fill(color, LINE)
        self.assertTrue((out == out[..., :1]).all())
        color[0, 0] = (10, 20, 30)  # one pixel of color: a color picture
        out = remove.fill(color, LINE)
        self.assertFalse((out[mask] == out[mask][..., :1]).all())

    def test_colors_nobody_sees_do_not_leak_into_the_fill(self):
        fills = []
        for hidden in (0, 255):
            img = _picture(channels=4)
            img[:, :60, 3], img[:, 60:70, 3] = 0, 15  # 15 of 255: as good as invisible
            img[:, :70, :3] = hidden
            fills.append(remove.fill(img, LINE))
            self.assertTrue(self.model.seen[-1][1][:, :70].all())
            self.assertFalse(self.model.seen[-1][1][:, 71:77].any())
        mask = remove.painted_area(LINE, 200, 300)
        np.testing.assert_array_equal(fills[0][mask], fills[1][mask])

    def test_see_through_pixels_that_are_painted_are_filled_too(self):
        """A picture saved without its transparency would show the mark again."""
        img = _picture(channels=4)
        mask = remove.painted_area(LINE, 200, 300)
        img[mask] = (255, 255, 255, 0)
        out = remove.fill(img, LINE)
        self.assertLess(out[mask][:, :3].max(), 200)
        self.assertEqual(out[mask][:, 3].max(), 0)

    def test_visible_surroundings_are_found_however_far(self):
        img = _picture(2000, 2000, 4)
        img[..., 3] = 0
        img[:, :300, 3] = 255
        img[:, 300:, :3] = 255
        edit = RemoveEdit((Stroke(((0.8, 0.5),), 0.01),))
        out = remove.fill(img, edit)
        self.assertLess(out[remove.painted_area(edit, 2000, 2000)][:, :3].max(), 120)

    def test_too_much_painted_or_nothing_to_fill_from(self):
        with self.assertRaisesRegex(ValueError, "60%"):
            remove.fill(_picture(), RemoveEdit((Stroke(((0.5, 0.5),), 0.5),)))
        img = _picture(channels=4)
        img[..., 3] = 0
        with self.assertRaisesRegex(ValueError, "nothing visible"):
            remove.fill(img, LINE)
        self.assertEqual(self.runs, 0)

    def test_tiny_pictures(self):
        for h, w in ((1, 1), (1, 40), (9, 13), (40, 1)):
            img = _picture(h, w)
            try:
                out = remove.fill(img, RemoveEdit((Stroke(((0.5, 0.5),), 0.05),)))
            except ValueError:
                continue
            self.assertEqual(out.shape, img.shape)

    def test_too_little_memory_anywhere_is_said_plainly(self):
        full = cv2.error("alloc.cpp:73: error: (-4:Insufficient memory) Failed to allocate 90739201 bytes")
        for where in ("painted_area", "_plan", "_is_gray", "_white_seen", "_joined", "_piece_key"):
            for error in (MemoryError("Unable to allocate 103. MiB"), full):
                with self.subTest(where=where, error=error), \
                        mock.patch.object(remove, where, side_effect=error), \
                        self.assertRaisesRegex(NotReady, "enough free memory"):
                    remove.fill(_picture(), LINE)
        self.assertFalse(remove._lock.locked())
        with mock.patch.object(remove, "_plan", side_effect=cv2.error("something else")), \
                self.assertRaises(cv2.error):  # a fault in here isn't hidden behind that sentence
            remove.fill(_picture(), LINE)

    def test_painted_and_erased_again(self):
        edit = RemoveEdit((*LINE.strokes, Stroke(LINE.strokes[0].points, 0.1, True)))
        self.assertTrue(edit.active)
        img = _picture()
        self.assertIs(remove.fill(img, edit), img)
        self.assertEqual(self.runs, 0)


class PlanTests(_WithModel):
    def plan(self, edit, h, w, hidden=None):
        mask = remove.painted_area(edit, h, w)
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0  # with its rim
        pieces = remove._plan(mask, mask if hidden is None else mask | hidden, hidden)
        own, reached = np.zeros((h, w), int), np.zeros((h, w), bool)
        for p in pieces:
            own[p.own] += mask[p.own]
            reached[p.core] |= p.paint
        self.assertTrue((own[mask] >= 1).all())  # every painted pixel is some piece's own
        np.testing.assert_array_equal(reached, mask)  # and no other is filled
        return pieces

    def test_close_marks_are_filled_together_and_far_ones_apart(self):
        dots = lambda gap: RemoveEdit(tuple(Stroke(((x, 0.5),), 0.01) for x in (0.4, 0.4 + 0.02 + gap)))
        self.assertEqual(len(self.plan(dots(0.02), 800, 1000)), 1)
        self.assertEqual(len(self.plan(dots(0.06), 800, 1000)), 2)

    def test_a_long_mark_in_pieces_that_see_those_before(self):
        edit = RemoveEdit((Stroke(((0.05, 0.5), (0.95, 0.5)), 0.01),))
        pieces = self.plan(edit, 1000, 2000)
        self.assertEqual(len(pieces), 4)
        img = np.full((1000, 2000, 3), 90, np.uint8)
        remove.fill(img, edit)
        ends = [hole[hole.shape[0] // 2, [0, -1]].tolist() for _, hole in self.model.seen]  # of each crop, on the mark
        self.assertEqual(ends[1], [False, True])  # on the left what the first filled, on the right still to do
        self.assertEqual(ends[2][0], False)

    def test_what_later_pieces_see_of_those_before(self):
        """No gap between the fill and the picture (the model drew a dark line in it and went on with that), and not
        what a tight brush left of the mark either."""
        edit = RemoveEdit((Stroke(((0.05, 0.5), (0.95, 0.5)), 0.01),))
        mask = remove.painted_area(edit, 1000, 2000)
        img = np.full((1000, 2000, 3), 90, np.uint8)
        img[cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 255
        out = remove.fill(img, edit)
        np.testing.assert_array_equal(out[~mask], img[~mask])  # that is still in the picture, as it isn't painted
        for rgb, hole in self.model.seen[1:]:
            self.assertFalse(hole[:, :30].any())
            self.assertLess(rgb[:, :30].max(), 95 / 255)

    def test_a_slanting_mark_is_cut_along_its_length(self):
        """Cut in a grid over its box it took 8 runs, and some cuts ran through the mark lengthwise."""
        pieces = self.plan(RemoveEdit((Stroke(((0.05, 0.3), (0.95, 0.7)), 0.008),)), 1500, 3000)
        self.assertEqual(len(pieces), 6)
        for a, b in zip(pieces, pieces[1:]):
            self.assertEqual(a.own[1].stop, b.own[1].start)
            self.assertGreaterEqual(a.core[1].stop - b.core[1].start, 2 * remove.OVERLAP - 1)

    def test_a_mark_is_cut_where_it_has_a_gap(self):
        dashes = RemoveEdit(tuple(Stroke(((x, 0.5), (x + 0.1, 0.5)), 0.01) for x in (0.1, 0.24, 0.38, 0.52)))
        a, b = self.plan(dashes, 1000, 1500)
        self.assertGreater(b.own[1].start - a.own[1].stop, 10)
        for painted, step in (([1] * 9, 5), ([1] * 10, 5), ([3, 3, 3, 1, 3, 3, 3, 3], 6), ([0] + [2] * 1100, 512)):
            at = remove._cut_place(np.array(painted), step)
            pieces = sum(-(-n // step) for n in (at, len(painted) - at))
            self.assertEqual(pieces, -(-len(painted) // step))

    def test_no_step_where_two_pieces_meet(self):
        """Each run of the model is off by a tone of its own: one piece must fade into the next."""
        class Moody(_MeanModel):
            def __call__(self, rgb, hole):
                self.off = np.float32(0.06 * (-1) ** len(self.seen))
                return super().__call__(rgb, hole)

        for radius in (0.008, 0.06):  # the second is thick: filled on a smaller copy
            self.use(Moody())
            edit = RemoveEdit((Stroke(((0.05, 0.5), (0.95, 0.5)), radius),))
            out = remove.fill(np.full((1000, 2400, 3), 120, np.uint8), edit).astype(int)
            self.assertGreater(self.runs, 1)
            row = out[500, 200:2200, 0]
            self.assertGreater(np.ptp(row), 8)
            self.assertLessEqual(np.abs(np.diff(row)).max(), 1)

    def test_a_thin_mark_that_runs_into_an_empty_area_is_filled_sharp(self):
        """How far into the empty area it reaches made it count as thick: a blur of an eighth of the size."""
        hidden = np.zeros((1600, 2000), bool)
        hidden[:, 1100:] = True
        pieces = self.plan(RemoveEdit((Stroke(((0.3, 0.5), (0.95, 0.5)), 0.004),)), 1600, 2000, hidden)
        seen = np.zeros(hidden.shape, bool)
        for p in pieces:  # the last over a pixel counts
            seen[p.own] = p.scale == 1
        self.assertTrue(seen[800, 600:1100].all())

    def test_a_thin_line_beside_a_thick_area_is_filled_sharp(self):
        edit = RemoveEdit((Stroke(((0.15, 0.5),), 0.125), Stroke(((0.15, 0.5), (0.95, 0.5)), 0.003)))
        pieces = self.plan(edit, 1600, 2000)
        self.assertEqual([p.scale == 1 for p in pieces], [False] + [True] * (len(pieces) - 1))  # the finer go over it
        self.assertLess(pieces[0].own[1].stop, 600)

    def test_what_the_model_gets(self):
        """At least 128 pixels around, 512 to 768 in all; for a thick area the same on a smaller copy."""
        for edit, scaled in ((RemoveEdit((Stroke(((0.2, 0.3), (0.8, 0.6)), 0.01),)), False),
                             (RemoveEdit((Stroke(((0.3, 0.5), (0.6, 0.5)), 0.15),)), True)):
            for p in self.plan(edit, 2000, 3000):
                self.assertEqual(p.scale < 1, scaled)
                for core, crop, limit in zip(p.own, p.crop, (2000, 3000)):
                    room = int(remove.CONTEXT / p.scale)
                    self.assertTrue(crop.start == 0 or core.start - crop.start >= room - 1)
                    self.assertTrue(crop.stop == limit or crop.stop - core.stop >= room - 1)
                    self.assertGreaterEqual(crop.stop - crop.start, min(limit, 512))
            self.use(_MeanModel())
            remove.fill(np.full((2000, 3000, 3), 90, np.uint8), edit)
            for _, hole in self.model.seen:
                self.assertLessEqual(max(hole.shape), 776)

    def test_a_thick_area_on_a_smaller_copy(self):
        """What comes back is laid exactly over the picture again."""
        class Copy(_MeanModel):  # gives a slope that depends on the place alone
            def __call__(self, rgb, hole):
                super().__call__(rgb, hole)
                h, w = hole.shape
                return np.repeat(((np.arange(w) + 0.5) / w)[None, :, None], h, 0).repeat(3, 2).astype(np.float32)

        self.use(Copy())
        w = 1200
        ramp = np.rint((np.arange(w) + 0.5) / w * 65535).astype(np.uint16)
        img = np.repeat(ramp[None, :, None], 1000, 0).repeat(3, 2)
        out = remove.fill(img, RemoveEdit((Stroke(((0.5, 0.5),), 0.2),)))
        self.assertLess(self.model.seen[0][1].shape[1], w / 2)
        self.assertLess(np.abs(out.astype(int) - img).max(), 65535 / 1000)


class RunTests(_WithModel):
    MARKS = RemoveEdit(tuple(Stroke(((x, 0.5),), 0.01) for x in (0.1, 0.5, 0.9)))

    def setUp(self):
        super().setUp()
        self.img = _picture(400, 2400)

    def test_progress(self):
        told = []
        remove.fill(self.img, self.MARKS, progress=lambda *a: told.append(a))
        self.assertEqual(told, [(0, 3), (1, 3), (2, 3), (3, 3)])

    def test_cancel_between_runs(self):
        with self.assertRaises(Cancelled):
            remove.fill(self.img, self.MARKS, cancel=lambda: self.runs == 2)
        self.assertEqual(self.runs, 2)
        self.assertTrue(remove._lock.acquire(blocking=False))
        remove._lock.release()

    def test_one_more_stroke_runs_only_what_is_new(self):
        first = RemoveEdit(self.MARKS.strokes[:2])
        remove.fill(self.img, first)
        self.assertEqual(self.runs, 2)
        out = remove.fill(self.img, self.MARKS)
        self.assertEqual(self.runs, 3)
        self.use(_MeanModel())
        np.testing.assert_array_equal(remove.fill(self.img, self.MARKS), out)  # as if all were done now
        self.assertEqual(self.runs, 3)

    def test_the_kept_pieces_stay_within_their_limit(self):
        with mock.patch.object(remove, "PIECES_MAX_BYTES", 1):
            remove.fill(self.img, self.MARKS)
        self.assertEqual(len(remove._pieces), 1)

    def test_the_same_whatever_opencvs_threads(self):
        before = cv2.getNumThreads()
        self.addCleanup(cv2.setNumThreads, before)
        outs = []
        for n in (1, 4):
            cv2.setNumThreads(n)
            self.use(_MeanModel(off=0.01))
            outs.append(remove.fill(self.img, self.MARKS))
        np.testing.assert_array_equal(*outs)

    def test_one_picture_at_a_time_and_cancel_while_waiting(self):
        go = threading.Event()
        self.use(_MeanModel(wait=go))
        first = threading.Thread(target=remove.fill, args=(self.img, self.MARKS))
        first.start()
        self.assertTrue(self.model.started.wait(10))
        start = time.monotonic()
        with self.assertRaises(Cancelled):
            remove.fill(_picture(), LINE, cancel=lambda: time.monotonic() - start > 0.2)
        self.assertEqual(self.runs, 1)
        go.set()
        first.join(10)
        self.assertEqual(self.runs, 3)

    def test_release_while_a_picture_is_filled(self):
        go = threading.Event()
        self.use(_MeanModel(wait=go))
        first = threading.Thread(target=remove.fill, args=(self.img, self.MARKS))
        first.start()
        self.assertTrue(self.model.started.wait(10))
        start = time.monotonic()
        remove.release()
        self.assertLess(time.monotonic() - start, 1)  # never waits
        self.assertIsNotNone(remove._model)
        go.set()
        first.join(10)
        self.assertEqual(self.runs, 3)  # the picture was finished first
        self.assertIsNone(remove._model)
        self.assertFalse(remove._pieces)


class PatchesTests(_WithModel):
    def setUp(self):
        super().setUp()
        self.data = np.frombuffer(b"the bytes of a picture file", np.uint8)
        self.img = _picture()
        self.store = Patches(self.dir / "removed")

    def filled(self, img=None, edit=LINE, store=None, **more):
        return remove.filled(self.data, self.img if img is None else img, edit, store=store or self.store, **more)

    def files(self):
        return sorted((self.dir / "removed").glob("*"))

    def test_every_type_comes_back_as_it_was(self):
        for dtype in (np.uint8, np.uint16, np.float32, np.float64):
            for channels in (0, 1, 3, 4):
                with self.subTest(dtype=dtype.__name__, channels=channels):
                    img = _picture(channels=channels, dtype=dtype)
                    self.use(_MeanModel(off=0.01))
                    first = self.filled(img)
                    self.assertEqual(self.runs, 1)
                    np.testing.assert_array_equal(first, remove.fill(img, LINE))
                    np.testing.assert_array_equal(self.filled(img), first)  # from memory
                    again = self.filled(img, store=Patches(self.store.folder))  # from the disk
                    np.testing.assert_array_equal(again, first)
                    self.assertEqual((again.dtype, again.shape), (img.dtype, img.shape))
                    self.assertEqual(self.runs, 1)
        self.assertEqual(len(self.files()), 16)

    def test_a_result_that_is_known_needs_no_model(self):
        out = self.filled()
        remove.release()
        np.testing.assert_array_equal(self.filled(store=Patches(self.store.folder)), out)
        self.assertIsNone(remove._model)

    def test_without_the_model_there_is_no_picture(self):
        remove.release()
        with self.assertRaisesRegex(NotReady, "isn't set up"):
            self.filled()
        self.assertEqual(self.files(), [])
        self.assertFalse(remove._jobs)

    def test_nothing_painted(self):
        remove.release()
        erased = RemoveEdit((*LINE.strokes, Stroke(LINE.strokes[0].points, 0.1, True)))
        for edit in (None, RemoveEdit(), erased):
            self.assertIs(self.filled(edit=edit), self.img)
        self.assertEqual(self.files(), [])

    def test_a_mask_saved_with_a_tiff_is_no_transparency(self):
        """Photoshop saves a mask as a fourth channel: where it is black, the picture is as visible as elsewhere."""
        img = _picture(channels=4)
        img[..., 3] = 0
        with mock.patch.object(imageio, "has_plain_extra", lambda data: True):
            out = self.filled(img)
        np.testing.assert_array_equal(out[..., :3], remove.fill(img[..., :3], LINE))
        with self.assertRaisesRegex(ValueError, "nothing visible"):
            self.filled(img, store=Patches(self.dir / "other"))

    def test_what_the_key_is_made_of(self):
        key = remove.patch_key(self.data, self.img, LINE)
        others = [remove.patch_key(self.data[1:], self.img, LINE), remove.patch_key(self.data, self.img[1:], LINE),
                  remove.patch_key(self.data, self.img.astype(np.uint16), LINE),
                  remove.patch_key(self.data, self.img, RemoveEdit(LINE.strokes * 2))]
        for name, value in (("RECIPE", 0), ("MODEL_SHA256", "0")):
            with mock.patch.object(remove, name, value):
                others.append(remove.patch_key(self.data, self.img, LINE))
        self.assertEqual(len({key, *others}), 7)
        whole = RemoveEdit((Stroke(((0, 1),), 0.1),))  # whole numbers, as a damaged session file might give them
        self.assertEqual(remove.patch_key(self.data, self.img, whole),
                         remove.patch_key(self.data, self.img, RemoveEdit((Stroke(((0.0, 1.0),), 0.1),))))

    def test_damaged_and_foreign_files_are_worked_out_again(self):
        out = self.filled()
        path, = self.files()
        good = path.read_bytes()
        other = remove._packed("0" * 64, self.img, [])
        damaged = [b"", b"x", good[:-1], good + b"x", good[:60], other, os.urandom(500)]
        for at in range(0, len(good), max(1, len(good) // 40)):
            damaged.append(good[:at] + bytes([good[at] ^ 1]) + good[at + 1:])
        for n, bad in enumerate(damaged, 2):
            path.write_bytes(bad)
            np.testing.assert_array_equal(self.filled(store=Patches(self.store.folder)), out)
            self.assertEqual(path.read_bytes(), good)  # and put right
            remove._pieces.clear()

    def test_a_file_with_a_right_checksum_that_makes_no_sense(self):
        out = self.filled()
        path, = self.files()
        for junk in (b"", b"\x05\0\0\0{}", b"\xff\xff\xff\xffx", b"\x02\0\0\0{}", b"\x04\0\0\0null"):
            body = bytes.fromhex(path.stem) + junk
            path.write_bytes(remove._MAGIC + hashlib.sha256(body).digest() + body)
            np.testing.assert_array_equal(self.filled(store=Patches(self.store.folder)), out)

    def unreadable(self):
        """Put a file there that is whole, and that nothing can be read from."""
        key = remove.patch_key(self.data, self.img, LINE)
        body = bytes.fromhex(key) + b"\x02\0\0\0{}"
        path = self.store.folder / f"{key}.patch"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(remove._MAGIC + hashlib.sha256(body).digest() + body)
        return path

    def test_a_file_that_makes_no_sense_is_replaced(self):
        path = self.unreadable()
        bad = path.read_bytes()
        out = self.filled()
        self.assertNotEqual(path.read_bytes(), bad)
        remove.release()  # known from now on, without the model
        np.testing.assert_array_equal(self.filled(), out)
        np.testing.assert_array_equal(self.filled(store=Patches(self.store.folder)), out)

    def test_two_who_find_it_fill_it_once(self):
        self.unreadable()
        go = threading.Event()
        self.use(_MeanModel(wait=go))
        outs = []
        threads = [threading.Thread(target=lambda: outs.append(self.filled())) for _ in range(2)]
        with mock.patch.object(remove, "_fill", wraps=remove._fill) as fill:
            for t in threads:
                t.start()
            self.assertTrue(self.model.started.wait(10))
            time.sleep(0.3)
            go.set()
            for t in threads:
                t.join(10)
        self.assertEqual((len(outs), fill.call_count), (2, 1))
        np.testing.assert_array_equal(*outs)

    def test_too_little_memory_to_read_one_is_no_damage(self):
        self.filled()
        path, = self.files()
        before = path.read_bytes()
        for error in (MemoryError(), cv2.error("Failed to allocate 5 bytes")):
            with mock.patch.object(remove, "_pasted", side_effect=error), \
                    self.assertRaisesRegex(NotReady, "enough free memory"):
                self.filled()
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.runs, 1)

    def test_a_folder_that_cannot_be_used(self):
        blocked = self.dir / "a file"
        blocked.write_text("")
        store = Patches(blocked)
        out = self.filled(store=store)
        np.testing.assert_array_equal(self.filled(store=store), out)  # kept in memory
        self.assertEqual(self.runs, 1)
        path = self.store.folder / f"{remove.patch_key(self.data, self.img, LINE)}.patch"
        path.mkdir(parents=True)  # a folder where the file should go
        np.testing.assert_array_equal(self.filled(), out)

    def test_the_folder_can_be_deleted_at_any_time(self):
        out = self.filled()
        for f in self.files():
            f.unlink()
        self.store.folder.rmdir()
        np.testing.assert_array_equal(self.filled(store=Patches(self.store.folder)), out)
        self.assertEqual(len(self.files()), 1)

    def test_the_app_keeps_them_in_its_data_folder(self):
        remove.filled(self.data, self.img, LINE, store=Patches())
        self.assertEqual(len(list((config.data_path() / "removed").iterdir())), 1)
        self.assertTrue(str(config.data_path()).startswith(str(self.dir)))

    def test_the_oldest_used_go_first(self):
        keys = [f"{i:064x}" for i in range(4)]
        packed = [remove._packed(k, self.img, []) for k in keys]
        size = len(packed[0])
        store = Patches(self.dir / "removed", disk_max=3 * size)
        mine = self.dir / "removed" / "notes.txt"
        for i in range(3):
            store.put(keys[i], packed[i])
            os.utime(store.folder / f"{keys[i]}.patch", (1000 + i, 1000 + i))
        mine.write_bytes(b"x" * 10 * size)  # not ours: neither counted nor deleted
        os.utime(mine, (1, 1))
        self.assertIsNotNone(Patches(store.folder, 3 * size).get(keys[0]))  # used now, so 1 is the oldest
        store.put(keys[3], packed[3])
        self.assertEqual({f.stem for f in self.files()}, {keys[0], keys[2], keys[3], "notes"})

    def test_a_use_from_memory_counts_too(self):
        keys = [f"{i:064x}" for i in range(3)]
        packed = [remove._packed(k, self.img, []) for k in keys]
        store = Patches(self.dir / "removed", disk_max=2 * len(packed[0]))
        for i in range(2):
            store.put(keys[i], packed[i])
            os.utime(store.folder / f"{keys[i]}.patch", (1000 + i, 1000 + i))
        self.assertIsNotNone(store.get(keys[0]))  # the older one, in memory as well
        store.put(keys[2], packed[2])
        self.assertEqual({f.stem for f in self.files()}, {keys[0], keys[2]})

    def test_the_oldest_make_room_on_a_full_disk(self):
        keys = [f"{i:064x}" for i in range(5)]
        packed = [remove._packed(k, self.img, []) for k in keys]
        store = Patches(self.dir / "removed")
        write = imageio.write_atomic

        def full(path, data):
            if sum(f.stat().st_size for f in self.files()) + len(data) > 4 * len(packed[0]):
                raise OSError(errno.ENOSPC, "No space left on device")
            write(path, data)

        with mock.patch.object(imageio, "write_atomic", full):
            for i in range(5):
                store.put(keys[i], packed[i])
                if i < 4:
                    os.utime(store.folder / f"{keys[i]}.patch", (1000 + i, 1000 + i))
            self.assertEqual({f.stem for f in self.files()}, set(keys[2:]))
        with mock.patch.object(imageio, "write_atomic", side_effect=PermissionError(errno.EACCES, "denied")):
            store.put(keys[0], packed[0])  # nothing that room would help against
        self.assertEqual({f.stem for f in self.files()}, set(keys[2:]))

    def test_what_a_killed_run_left_goes_after_a_while(self):
        self.store.folder.mkdir()
        old = self.store.folder / f".{'0' * 40}.{'a' * 32}.part"
        old.write_bytes(b"half")
        os.utime(old, (1000, 1000))
        self.filled()
        self.assertFalse(old.exists())

    def test_memory_has_a_limit(self):
        store = Patches(self.store.folder, memory_max=1)
        for i in range(3):
            store.put(f"{i:064x}", remove._packed(f"{i:064x}", self.img, []))
        self.assertEqual(list(store._memory), [f"{2:064x}"])

    def test_two_at_once_work_it_out_once(self):
        go = threading.Event()
        self.use(_MeanModel(wait=go))
        outs, told = [], [[], []]
        threads = [threading.Thread(target=lambda i=i: outs.append(
            self.filled(progress=lambda *a: told[i].append(a)))) for i in range(2)]
        for t in threads:
            t.start()
        self.assertTrue(self.model.started.wait(10))
        time.sleep(0.3)
        go.set()
        for t in threads:
            t.join(10)
        self.assertEqual(self.runs, 1)
        self.assertEqual(len(outs), 2)
        np.testing.assert_array_equal(*outs)
        self.assertTrue(all((0, 1) in t for t in told), told)  # the one who waits hears about it too
        self.assertFalse(remove._jobs)

    def test_when_the_first_is_cancelled_the_other_takes_over(self):
        go, stop = threading.Event(), threading.Event()
        self.use(_MeanModel(wait=go))
        self.img = _picture(400, 2400)
        ends = {}

        def run(name, **more):
            try:
                ends[name] = self.filled(edit=RunTests.MARKS, **more)
            except Cancelled:
                ends[name] = "cancelled"

        first = threading.Thread(target=run, args=("first",), kwargs={"cancel": stop.is_set})
        first.start()
        self.assertTrue(self.model.started.wait(10))
        second = threading.Thread(target=run, args=("second",))
        second.start()
        time.sleep(0.2)
        stop.set()
        go.set()
        first.join(10)
        second.join(10)
        self.assertEqual(ends["first"], "cancelled")
        np.testing.assert_array_equal(ends["second"], remove.fill(self.img, RunTests.MARKS))
        self.assertEqual(self.runs, 3)  # what the first had done wasn't lost

    def test_cancel_while_waiting_for_the_other(self):
        go = threading.Event()
        self.use(_MeanModel(wait=go))
        first = threading.Thread(target=self.filled)
        first.start()
        self.assertTrue(self.model.started.wait(10))
        with self.assertRaises(Cancelled):
            self.filled(cancel=lambda: True)
        go.set()
        first.join(10)
        self.assertEqual(self.runs, 1)

    def test_two_windows_at_once(self):
        """Two programs that write, read and clear out the same small folder: no error, no wrong bytes."""
        code = ("import sys, numpy as np\n"
                "from rulz import remove\n"
                "img = np.arange(30000, dtype=np.uint16).reshape(100, 100, 3)\n"
                "part = [((slice(10, 90), slice(5, 95)), np.ones((80, 90), bool))]\n"
                "packed = {f'{i:064x}': remove._packed(f'{i:064x}', img + i, part) for i in range(6)}\n"
                "size = max(map(len, packed.values()))\n"
                "for n in range(60):\n"
                "    store = remove.Patches(__import__('pathlib').Path(sys.argv[1]), 3 * size)\n"
                "    key = f'{n * 7 % 6:064x}'\n"
                "    got = store.get(key)\n"
                "    assert got in (None, packed[key])\n"
                "    store.put(key, packed[key])\n")
        runs = [subprocess.Popen([sys.executable, "-c", code, str(self.dir / "shared")], cwd=APP,
                                 stderr=subprocess.PIPE) for _ in range(2)]
        for r in runs:
            _, err = r.communicate(timeout=60)
            self.assertEqual(r.returncode, 0, err.decode())
        self.assertLessEqual(len(list((self.dir / "shared").iterdir())), 4)


class ModelTests(_WithModel):
    """The file and onnxruntime, without either."""
    BODY = b"not a network" * 100

    def setUp(self):
        super().setUp()
        remove.release()
        for name, value in (("MODEL_SIZE", len(self.BODY)), ("MODEL_SHA256", hashlib.sha256(self.BODY).hexdigest())):
            p = mock.patch.object(remove, name, value)
            p.start()
            self.addCleanup(p.stop)

    def install(self, body=BODY, runtime=True):
        path = remove.model_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        p = mock.patch.object(remove, "package_installed", lambda name: runtime)
        p.start()
        self.addCleanup(p.stop)

    def test_status(self):
        self.install(runtime=False)
        self.assertEqual(remove.status(), remove.NO_PACKAGE)
        self.install()
        self.assertTrue(remove.ready())
        self.assertEqual(remove.downloads(), [])
        remove.model_path().unlink()
        self.assertEqual(remove.status(), remove.NO_MODEL)
        self.assertFalse(remove.ready())
        (url, dest, size, check), = remove.downloads()
        self.assertIn(remove.REVISION, url)
        self.assertEqual((dest, size), (config.data_path() / "models" / "big-lama.onnx", len(self.BODY)))
        self.assertFalse(check(dest))

    def test_a_damaged_file_of_the_right_size(self):
        self.install(self.BODY[:-1] + b"?")
        self.assertTrue(remove.ready())  # cheap: the size alone
        with self.assertRaisesRegex(NotReady, "damaged"):
            remove.fill(_picture(), LINE)
        self.assertFalse(remove.ready())  # so that the setup is offered again
        with self.assertRaisesRegex(NotReady, "isn't set up"):
            remove.fill(_picture(), LINE)

    def test_a_damaged_file_that_cannot_be_deleted(self):
        """Another program has it open: the setup must be offered all the same."""
        self.install(self.BODY[:-1] + b"?")
        with mock.patch.object(Path, "unlink", side_effect=PermissionError(13, "in use")):
            with self.assertRaisesRegex(NotReady, "damaged") as caught:
                remove.fill(_picture(), LINE)
        self.assertNotIn("deleted", str(caught.exception))
        self.assertTrue(remove.model_path().exists())
        self.assertFalse(remove.ready())
        self.assertEqual(len(remove.downloads()), 1)
        good = self.dir / "new"
        good.write_bytes(self.BODY)
        os.utime(good, (1000, 1000))
        os.replace(good, remove.model_path())  # as the downloader does
        self.assertTrue(remove.ready())

    def test_a_model_file_that_cannot_be_read_now(self):
        """A virus scanner has it open, or access is denied: that is no damage."""
        self.install()
        with mock.patch.object(remove, "sha256_of", side_effect=PermissionError(13, "Permission denied")):
            with self.assertRaisesRegex(NotReady, "can't be read right now"):
                remove.fill(_picture(), LINE)
        self.assertTrue(remove.ready())
        self.assertTrue(remove.model_path().exists())

    def test_loaded_once_and_only_when_needed(self):
        self.install()
        made = []
        with mock.patch.object(remove, "_Lama", lambda path: made.append(path) or _MeanModel()):
            remove.fill(_picture(), LINE)
            remove.fill(_picture(), LINE)
            self.assertEqual(made, [remove.model_path()])
            remove.release()
            remove.fill(_picture(), LINE)
        self.assertEqual(len(made), 2)

    def test_errors_in_plain_words(self):
        self.install()
        with mock.patch.dict(sys.modules, onnxruntime=None), self.assertRaisesRegex(NotReady, "Visual C\\+\\+"):
            remove.fill(_picture(), LINE)

        class RuntimeException(Exception):  # onnxruntime's own, no RuntimeError
            pass

        for error, words in ((RuntimeException("[ONNXRuntimeError] : 6 : running Conv: std::bad_alloc"), "memory"),
                             (RuntimeException("bad allocation"), "memory"), (MemoryError(), "memory"),
                             (RuntimeException("no such operator\nand more"), "could not run: no such operator$")):
            with self.assertRaisesRegex(NotReady, words):
                remove._in_words(mock.Mock(side_effect=error))

    def test_threads(self):
        for cores, threads in ((None, 1), (1, 1), (2, 1), (4, 2), (7, 3), (8, 4), (64, 4)):
            with mock.patch.object(os, "cpu_count", lambda: cores):
                self.assertEqual(remove.thread_count(), threads)

    def test_the_apps_downloader_puts_it_in_place(self):
        """Progress, cancel, going on where it stopped and the check are in ui.ai_setup, which takes downloads()."""
        from rulz.ui import ai_setup

        body = self.BODY

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
                self.send_response(206 if start else 200)
                self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
                self.send_header("Content-Length", str(len(body) - start))
                self.end_headers()
                self.wfile.write(body[start:])

            def log_message(self, *a):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        dest = remove.model_path()
        dest.parent.mkdir(parents=True)
        part = dest.with_name(dest.name + ".part")
        for begun, works in ((self.BODY[:500], True), (b"?" * 500, False)):  # the second: bad bytes from before
            part.write_bytes(begun)
            with mock.patch.dict(os.environ, no_proxy="*"), \
                    mock.patch.object(remove, "MODEL_URL", f"http://127.0.0.1:{server.server_port}/x"):
                job = ai_setup._Download(remove.downloads())
            told, failed = [], []
            job.progress.connect(lambda *a: told.append(a))
            job.failed.connect(failed.append)
            with mock.patch.dict(os.environ, no_proxy="*"):
                job.run()  # here, not on its thread
            self.assertEqual((dest.exists(), part.exists(), bool(failed)), (works, False, not works), failed)
            self.assertEqual(told[-1], (len(self.BODY),) * 2)
            dest.unlink(missing_ok=True)


@unittest.skipUnless(READY, "needs onnxruntime and the big-LaMa file")
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        yy, xx = np.mgrid[:256, :320].astype(np.float32)
        waves = 0.5 + 0.2 * np.sin(yy / 6) + 0.1 * np.sin(xx / 15)
        cls.true = np.rint(np.dstack([waves, waves * 0.8, waves * 0.6]) * 65535).astype(np.uint16)
        cls.mask = remove.painted_area(LINE, 256, 320)
        cls.img = cls.true.copy()
        # the mark goes 2 pixels over the painted area, as with a brush that follows it closely
        cls.mark = cv2.dilate(cls.mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        cls.img[cls.mark] = 65535

    def tearDown(self):
        remove.release()

    def test_the_mark_is_gone_and_the_rest_untouched(self):
        for bits, img, true in ((16, self.img, self.true),
                                (8, imageio.to_8bit(self.img), imageio.to_8bit(self.true))):
            out = remove.fill(img, LINE)
            np.testing.assert_array_equal(out[~self.mask], img[~self.mask])
            off = (out.astype(float) - true)[self.mask] / (2 ** bits - 1)
            left = (img.astype(float) - true)[self.mask] / (2 ** bits - 1)
            self.assertLess(np.abs(off).mean(), 0.05)
            self.assertLess((off * left).sum() / (left * left).sum(), 0.08)  # how much of the mark came back

    def test_the_same_pixels_whatever_the_threads(self):
        outs = []
        for threads in (1, 2):
            with mock.patch.object(remove, "thread_count", lambda: threads):
                outs.append(remove.fill(self.img, LINE))
            remove.release()
        np.testing.assert_array_equal(*outs)

    def test_the_file_is_the_right_one(self):
        self.assertTrue(remove.verify_download(remove.model_path()))


if __name__ == "__main__":
    unittest.main()
