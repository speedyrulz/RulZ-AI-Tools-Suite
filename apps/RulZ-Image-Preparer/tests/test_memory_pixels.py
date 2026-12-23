"""Guards on the memory the pixel work takes (filters.py, shadows.py). numpy and OpenCV both get their arrays from
numpy's allocator, which tracemalloc sees; the sizes are in planes: one number (float32) for each pixel."""
import gc
import sys
import tracemalloc
import unittest
import weakref
from unittest import mock

import cv2
import numpy as np

from rulz import ai_jpeg, filters, shadows

H, W = 1000, 1500
PLANE = H * W * 4
COLOR, JPEG, DETAIL = {"color": 50}, {"jpeg": 50}, {"detail": 50}
ALL = {**COLOR, **JPEG, **DETAIL}
SMALL = shadows.ShadowEdit((shadows.Stroke(((0.3, 0.3), (0.5, 0.4)), 0.08),))
WIDE = shadows.ShadowEdit((shadows.Stroke(((0.1, 0.1), (0.9, 0.9)), 0.3),))


def picture():
    small = np.random.default_rng(1).integers(60, 256, (H // 40, W // 40, 3), np.uint8)
    img = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    img[250:500, 400:800] //= 3  # something to lift
    return img


def fake_model(rgb, strength, *, cancel=None):
    out = np.empty(rgb.shape, np.float32)
    for y in range(0, len(rgb), 100):  # as the model does it, a piece at a time
        out[y:y + 100] = rgb[y:y + 100].astype(np.float32) / np.float32(255)
    return out


def planes(work):
    """(peak, kept) of work() over what was there before, in planes; what it returns counts as kept."""
    gc.collect()
    tracemalloc.start()
    try:
        out = work()
        now, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del out
    return peak / PLANE, now / PLANE


HANDS_OVER = unittest.skipIf(sys.version_info < (3, 11), "Python 3.10 keeps a call's arguments until it returns")
PEAKS = (  # most planes at once (between what is needed now and what 0.12.2 took), settings, mode, shadow
    (6.9, COLOR, "balanced", None),  # 6.4, was 7.3
    (4.2, DETAIL, "balanced", None),  # 3.1, was 5.3
    (6.9, JPEG, "best", None),  # 4.9, was 9.0
    (7.7, ALL, "best", None),  # 6.4, was 9.0
    (11.0, {}, "balanced", SMALL),  # 7.9, was 15.1
    (11.0, {}, "balanced", WIDE),  # 7.9, was 18.9
    (11.0, ALL, "balanced", WIDE),
    (11.0, ALL, "best", WIDE),
)


class Base(unittest.TestCase):
    def setUp(self):
        for patch in (mock.patch.object(ai_jpeg, "remove_artifacts", fake_model),
                      mock.patch.object(ai_jpeg, "status", lambda: ai_jpeg.READY)):
            patch.start()
            self.addCleanup(patch.stop)
        # A band's arrays are the same size whatever the picture's, so on a small picture they'd count for a lot.
        for patch in (mock.patch.object(filters, "BAND", 32),
                      mock.patch.object(shadows, "STRIP_PIXELS", 1 << 13)):
            patch.start()
            self.addCleanup(patch.stop)
        self.img = picture()
        filters.process(self.img[:200, :200], ALL)  # the threads are started


class PeakTests(Base):
    def test_one_shot_peaks(self):
        for limit, settings, mode, shadow in PEAKS:
            with self.subTest(settings=settings, mode=mode, shadow=shadow):
                peak, kept = planes(lambda: filters.process(self.img, settings, mode, shadow=shadow))
                self.assertLess(peak, limit)
                self.assertLess(kept, 0.8)  # just the result: 3 bytes a pixel

    def test_measuring_the_lighting(self):
        f = filters._float_bgr(self.img, False)
        self.assertLess(planes(lambda: shadows.measure(f))[0], 4.5)  # 2.9, was 8.1

    def test_the_lightness_filter_does_not_run_beside_a_lab_picture(self):
        real, seen = cv2.bilateralFilter, []

        def look(*args):
            seen.append(tracemalloc.get_traced_memory()[0] / PLANE)
            return real(*args)

        with mock.patch.object(cv2, "bilateralFilter", look):
            planes(lambda: filters.process(self.img, JPEG))
        self.assertEqual(len(seen), 1)
        self.assertLess(seen[0], 2.5)  # 1.4, was 4.0

    @HANDS_OVER
    def test_a_picture_handed_over_is_let_go_before_the_filters(self):
        gone = []
        for name, settings in (("_color_noise", COLOR), ("_jpeg_balanced", JPEG)):
            for run in (lambda p, s: filters.process(p.pop(), s),
                        lambda p, s: filters.process_crop(p.pop(), (100, 100, 200, 200), {**s, "color": 50})):
                held = [self.img.copy()]
                ref, real = weakref.ref(held[0]), getattr(filters, name)
                with mock.patch.object(filters, name, lambda *a: (gone.append(ref() is None), real(*a))):
                    run(held, settings)
        self.assertEqual(gone, [True] * 4)


class EditorCacheTests(Base):
    def test_no_lab_picture_is_kept_without_need(self):
        for settings in (COLOR, DETAIL, {**COLOR, **DETAIL}):
            _, kept = planes(lambda: filters.process_cached(self.img, settings))
            self.assertLess(kept, 0.8)
            stage = filters.process_cached(self.img, settings)[1][1]
            self.assertIsNone(stage.lab)
            self.assertIs(stage.source, self.img)
        cache = filters.process_cached(self.img, ALL, filters.BEST)[1]
        self.assertIsNone(cache[1].lab)
        self.assertIs(cache[1].source, cache[2])  # the picture after the model, once

    @HANDS_OVER
    def test_the_old_stage_goes_before_the_new_one_is_made(self):
        steps = ((ALL, "balanced", None), (ALL, "balanced", SMALL), (ALL, "balanced", WIDE),
                 ({**ALL, "jpeg": 60}, "balanced", WIDE), (ALL, "best", WIDE), (ALL, "best", None),
                 (COLOR, "balanced", None))
        real, seen, watched = filters._prepare, [], []

        def prepare(*args, **kwargs):
            seen.append([ref() is None for ref in watched])
            return real(*args, **kwargs)

        held = [None]
        for i, (settings, mode, shadow) in enumerate(steps):
            with mock.patch.object(filters, "_prepare", prepare):
                held.append(filters.process_cached(self.img, settings, mode, shadow, held.pop())[1])
            _, stage, cleaned, lighting = held[0]
            watched[:] = [weakref.ref(x) for x in (stage, cleaned, lighting) if x is not None]
            del stage, cleaned, lighting
        self.assertEqual(seen, [[],
                                [True],
                                [True, False, False],  # another stroke: the cleaned picture and lighting stay
                                [True, True, True],  # JPEG changed: nothing does
                                [True, True, True],
                                [True, False, False],  # Clear
                                [True, True, True]])

    def test_undo_takes_what_was_kept(self):
        for mode in ("balanced", "best"):
            first = filters.process_cached(self.img, ALL, mode, SMALL)[1]
            cleared = filters.process_cached(self.img, ALL, mode, None, first)[1]
            with mock.patch.object(shadows, "measure", side_effect=AssertionError("measured again")), \
                    mock.patch.object(ai_jpeg, "remove_artifacts", side_effect=AssertionError("cleaned again")):
                again = filters.process_cached(self.img, ALL, mode, SMALL, cleared)[1]
            self.assertIs(again[2], first[2])
            self.assertIs(again[3], first[3])


class ColumnStripTests(unittest.TestCase):
    """A plane enlarged some columns at a time, whatever OpenCV is installed (4.10 and 4.11 round the whole
    differently)."""

    def test_the_same_as_the_whole(self):
        rng = np.random.default_rng(3)
        for sw, sh, w, h in ((304, 190, 1219, 760), (375, 250, 1500, 1001), (1, 40, 3, 160), (40, 1, 257, 2)):
            small = rng.random((sh, sw), np.float32)
            full = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            columns = filters._upscaled(small, w, h)
            got = np.hstack([columns(x0, min(w, x0 + 128)) for x0 in range(0, w, 128)])
            np.testing.assert_array_equal(got, full, f"{sw}x{sh} to {w}x{h}")

    def test_the_whole_is_used_where_strips_would_differ(self):
        small = np.random.default_rng(4).random((20, 30), np.float32)
        full = cv2.resize(small, (300, 200), interpolation=cv2.INTER_LINEAR)
        with mock.patch.object(filters, "_strips_match", lambda: False):
            np.testing.assert_array_equal(filters._upscaled(small, 300, 200)(128, 256), full[:, 128:256])


class UntouchedTests(Base):
    def test_the_picture_and_the_cleaned_one_are_never_changed(self):
        pictures = [self.img, self.img.astype(np.float32) / 200 - 0.1]  # out of 0..1 too
        nothing = shadows.ShadowEdit((shadows.Stroke(((0.9, 0.9),), 0.02),))  # no shadow there
        for img in pictures:
            img = img[100:400, 200:700].copy()
            before = img.copy()
            for mode in ("balanced", "best"):
                for settings in (ALL, {}):
                    more = {**settings, "color": 80}
                    want = {other: filters.process(img, more, mode, shadow=other) for other in (SMALL, nothing, None)}
                    for shadow in (SMALL, nothing):
                        filters.process_crop(img, (100, 100, 200, 200), settings, mode, shadow)
                        cache = filters.process_cached(img, settings, mode, shadow)[1]
                        cleaned = cache[2].copy() if cache and cache[2] is not None else None
                        for other in want:
                            out, cache = filters.process_cached(img, more, mode, other, cache)
                            np.testing.assert_array_equal(out, want[other])
                            if cleaned is not None:
                                np.testing.assert_array_equal(cache[2], cleaned)
            np.testing.assert_array_equal(img, before)

    def test_a_lift_overwrites_its_picture_only_when_asked(self):
        f = filters._float_bgr(self.img, False)
        f[0, 0], f[1, 1] = 1.2, -0.1
        before = f.copy()
        want = shadows.lift_shadows(f, SMALL)
        np.testing.assert_array_equal(f, before)
        self.assertFalse(np.array_equal(want, before))
        nothing = shadows.ShadowEdit((shadows.Stroke(((0.9, 0.9),), 0.02),))
        self.assertIs(shadows.lift_shadows(f, nothing, overwrite=True), f)
        np.testing.assert_array_equal(f, before)  # nothing to lift: not even clipped
        self.assertIs(shadows.lift_shadows(f, SMALL, overwrite=True), f)
        np.testing.assert_array_equal(f, want)


if __name__ == "__main__":
    unittest.main()
