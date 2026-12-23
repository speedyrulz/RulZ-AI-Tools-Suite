"""Image clean-up filters and the pipeline that runs them.

Everything works in CIE Lab: L is lightness (detail, sharpness), a/b are color. Order:
1. JPEG artifact removal - blocking, ringing and blocky color. "Balanced" is a fast classic
   filter; "Best quality" is an AI model run on the GPU (ai_jpeg.py).
1b. Shadow lift in painted areas (shadows.py), before the noise steps so they clean what it reveals.
2. Color noise removal - smooths a/b only (see remove-color-noise notes below).
3. Detail recovery - thresholded sharpening of L to win back crispness lost in step 1.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

BALANCED, BEST = "balanced", "best"

# name: (label, default)
ADJUSTMENTS = {
    "color": ("Color noise removal", 0),
    "jpeg": ("JPEG artifact removal", 0),
    "detail": ("Detail recovery", 0),
}


# ---- helpers -----------------------------------------------------------------
# A big picture is worked through in bands of rows, a few at once: most of these OpenCV and numpy steps use one
# core by themselves, and a band's temporaries can be used again for the next band, where a full-size one is new
# memory every time (about as slow as the work itself). The threads are shared by every picture being cleaned,
# so two at once don't take twice as many. BAND doesn't change the result.
BAND = 128
_pool = ThreadPoolExecutor(min(4, os.cpu_count() or 1), "filters")


def _in_bands(h: int, work) -> None:
    """work(y0, y1) for every band of a picture h rows high. `work` must not call this itself."""
    if h <= BAND:
        work(0, h)
        return
    jobs = [_pool.submit(work, y, min(h, y + BAND)) for y in range(0, h, BAND)]
    try:
        for job in jobs:
            job.result()
    finally:  # after an error, nothing may go on writing into the caller's picture
        for job in jobs:
            job.cancel()
        wait(jobs)


class _Scratch(threading.local):
    """Temporary float32 arrays, one set per thread, used again from band to band."""

    def __init__(self):
        self.arrays = {}

    def __call__(self, key, *shape) -> np.ndarray:
        size = int(np.prod(shape))
        flat = self.arrays.get(key)
        if flat is None or flat.size < size:
            flat = self.arrays[key] = np.empty(size, np.float32)
        return flat[:size].reshape(shape)


def _with_neighbours(lab: np.ndarray, reach: int):
    """A function that gives a band's rows of `lab` with up to `reach` more above and below, as (list of parts, rows
    above), also when the bands next to it were changed in place already: those rows are copied here."""
    h = lab.shape[0]
    above = {y: lab[max(0, y - reach):y].copy() for y in range(BAND, h, BAND)}
    below = {y: lab[y:y + reach].copy() for y in range(BAND, h, BAND)}

    def parts(y0, y1):
        out = [above[y0]] if y0 else []
        out.append(lab[y0:y1])
        if y1 < h:
            out.append(below[y1])
        return out, len(above[y0]) if y0 else 0

    return parts


@lru_cache(maxsize=1)
def _strips_match() -> bool:
    """Whether this OpenCV enlarges a few columns exactly as it does the whole: 4.10 and 4.11 (with Intel's IPP)
    round the whole differently. Tried once, on a few sizes that differ there (0.02 s)."""
    rng = np.random.default_rng(0)
    for sw, sh, w, h in ((304, 190, 1219, 760), (375, 250, 1500, 1000), (129, 200, 513, 797)):
        small = rng.random((sh, sw), np.float32)
        full = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        wide = cv2.resize(small, (w, sh), interpolation=cv2.INTER_LINEAR)
        for x0 in range(0, w, 128):
            part = wide[:, x0:min(w, x0 + 128)]
            if part.shape[1] > 1 and not np.array_equal(
                    cv2.resize(part, (part.shape[1], h), interpolation=cv2.INTER_LINEAR), full[:, x0:x0 + 128]):
                return False
    return True


def _upscaled(small: np.ndarray, w: int, h: int):
    """columns(x0, x1, out=None): those columns of cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), to the
    last bit, so that a big plane needn't exist all at once. `out`: a (h, x1 - x0) array that may be used for them.
    By columns, as OpenCV rounds the weights of a band of rows differently."""
    # OpenCV has a way of its own for one column: only the whole is the same
    if small.shape[1] == 1 or not _strips_match():
        full = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).reshape(h, w)
        return lambda x0, x1, out=None: full[:, x0:x1].copy()
    wide = cv2.resize(small, (w, small.shape[0]), interpolation=cv2.INTER_LINEAR)

    def columns(x0, x1, out=None):
        if x1 - x0 == 1:  # the same: made as two
            x0 = max(0, min(x0, w - 2))
            return cv2.resize(wide[:, x0:x0 + 2], (2, h), interpolation=cv2.INTER_LINEAR)[:, x1 - 1 - x0:x1 - x0]
        return cv2.resize(wide[:, x0:x1], (x1 - x0, h), out, interpolation=cv2.INTER_LINEAR)

    return columns


def _plane(parts: list, channel: int, out: np.ndarray) -> np.ndarray:
    y = 0
    for part in parts:
        cv2.extractChannel(part, channel, out[y:y + len(part)])
        y += len(part)
    return out


def _box(x: np.ndarray, r: int, out: np.ndarray | None = None) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), out, borderType=cv2.BORDER_REFLECT)


def _guided_coeffs(guide: np.ndarray, src: np.ndarray, r: int, eps: float):
    """Linear coefficients (a, b) of a guided filter: output = a * guide + b."""
    mean_i = _box(guide, r)
    mean_p = _box(src, r)
    var_i = _box(guide * guide, r) - mean_i * mean_i
    cov_ip = _box(guide * src, r) - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return _box(a, r), _box(b, r)


def _guided_chroma(lum: np.ndarray, chroma, r: int, eps: float, tmp: _Scratch):
    """_guided_coeffs(lum, src) for each src in `chroma`, in turn. The two results are temporaries: they are
    used again for the next one."""
    shape = lum.shape
    x, y = tmp("x", *shape), tmp("y", *shape)
    mean_i = _box(lum, r, tmp("mean_i", *shape))  # the guide's own statistics, worked out once for both
    denom = _box(np.multiply(lum, lum, out=x), r, tmp("denom", *shape))
    denom -= np.multiply(mean_i, mean_i, out=x)
    denom += np.float32(eps)
    for src in chroma:
        mean_p = _box(src, r, y)
        a = _box(np.multiply(lum, src, out=x), r, tmp("a", *shape))
        a -= np.multiply(mean_i, mean_p, out=x)
        a /= denom
        mean_p -= np.multiply(a, mean_i, out=x)
        yield _box(a, r, x), _box(mean_p, r, a)


def _smooth_chroma(lab: np.ndarray, radius: int, eps: float, mix: float) -> None:
    """Edge-aware smoothing of a/b guided by L, in place (fast guided filter)."""
    h, w = lab.shape[:2]
    step = max(1, radius // 4)
    r = max(1, radius // step)
    mix, tmp = np.float32(mix), _Scratch()

    def blend(a, b, lum, old, part, channel):
        """a/b of `part` (a piece of lab): moved towards a * lum + b; changes a."""
        a *= lum
        a += b
        a -= old
        a *= mix
        a += old
        cv2.insertChannel(a, part, channel)

    if step == 1:
        rows = _with_neighbours(lab, 2 * r)

        def band(y0, y1):
            parts, top = rows(y0, y1)
            shape = (sum(map(len, parts)), w)
            lum = _plane(parts, 0, tmp("lum", *shape))
            lum /= np.float32(100.0)
            chroma = [_plane(parts, c, tmp(c, *shape)) for c in (1, 2)]
            own = slice(top, top + y1 - y0)
            for c, (a, b) in enumerate(_guided_chroma(lum, chroma, r, eps, tmp)):
                blend(a[own], b[own], lum[own], chroma[c][own], lab[y0:y1], 1 + c)

        _in_bands(h, band)
        return

    size = (max(1, w // step), max(1, h // step))
    lum = cv2.extractChannel(lab, 0)
    lum /= np.float32(100.0)
    lum_s = cv2.resize(lum, size, interpolation=cv2.INTER_AREA)
    del lum
    chroma_s = cv2.split(cv2.resize(lab, size, interpolation=cv2.INTER_AREA))[1:]
    for c, (a_s, b_s) in enumerate(_guided_chroma(lum_s, chroma_s, r, eps, _Scratch()), 1):
        a, b = _upscaled(a_s, w, h), _upscaled(b_s, w, h)

        def strip(x0, x1):  # some columns: a and b at full size are two thirds of lab
            own, shape = lab[:, x0:x1], (h, x1 - x0)
            lum = cv2.extractChannel(own, 0, tmp("lum", *shape))
            lum /= np.float32(100.0)
            blend(a(x0, x1, tmp("a", *shape)), b(x0, x1, tmp("b", *shape)), lum,
                  cv2.extractChannel(own, c, tmp("old", *shape)), own, c)

        _in_bands(w, strip)
        del a, b, strip  # not beside the next channel's


def _median_chroma(lab: np.ndarray, size: int) -> None:
    """Median filter of a/b, in place."""
    rows, tmp, w = _with_neighbours(lab, size // 2), _Scratch(), lab.shape[1]

    def band(y0, y1):
        parts, top = rows(y0, y1)
        n = sum(map(len, parts))
        ab, y = tmp("ab", n, w, 2), 0
        for part in parts:
            cv2.mixChannels([part], [ab[y:y + len(part)]], [1, 0, 2, 1])
            y += len(part)
        out = cv2.medianBlur(ab, size, tmp("out", n, w, 2))
        cv2.mixChannels([out[top:top + y1 - y0]], [lab[y0:y1]], [0, 1, 1, 2])

    _in_bands(lab.shape[0], band)


# ---- the three adjustments (all in place on a float32 Lab image) ------------------
def _color_noise(lab: np.ndarray, strength: float) -> None:
    s = strength / 100.0
    if s > 0.15:  # knocks out isolated colored specks before smoothing
        _median_chroma(lab, 5 if s > 0.6 else 3)
    h, w = lab.shape[:2]
    # The filter size scales with the image, so a small preview and the full image look alike.
    radius = max(1, round(max(h, w) * (0.002 + 0.010 * s)))
    _smooth_chroma(lab, radius, 0.0002 + 0.004 * s * s, min(1.0, 0.3 + s))


def _balanced_light(img: np.ndarray, gray: bool, strength: float) -> np.ndarray:
    """The lightness of _to_lab(img, gray) after the lightness half of _jpeg_balanced."""
    s = strength / 100.0
    (h, w), tmp = img.shape[:2], _Scratch()
    lum = np.empty((h, w), np.float32)

    def band(y0, y1):
        cv2.extractChannel(_lab_rows(img, gray, y0, y1, tmp("lab", y1 - y0, w, 3)), 0, lum[y0:y1])
        lum[y0:y1] *= np.float32(2.55)

    _in_bands(h, band)
    # Not in bands: its table of weights is made for the range of values in the picture it's given.
    # JPEG artifacts live on a fixed 8-pixel grid, so these sizes are in pixels, not relative.
    lum = cv2.bilateralFilter(lum, 7, 3.0 + 22.0 * s, 2.0 + 2.0 * s)
    lum /= np.float32(2.55)
    return lum


def _jpeg_balanced(lab: np.ndarray, strength: float, gray: bool = False) -> None:
    """Fast: edge-preserving smoothing of lightness, plus color smoothing guided by lightness
    (JPEG stores color at half resolution, which leaves blocky color edges). The lightness of `lab` is
    _balanced_light's already: that filter needs three planes, which would come on top of lab in here."""
    s = strength / 100.0
    if gray:  # there's no color to smooth, only the conversion's rounding: more than half the time for nothing
        lab[:, :, 1:] = 0.0
    else:
        _smooth_chroma(lab, round(3 + 5 * s), 5e-5 + 9.5e-4 * s * s, 1.0)


def _jpeg_best(img: np.ndarray, gray: bool, strength: float, cancel=None) -> np.ndarray:
    """AI model (see ai_jpeg.py): a new float32 BGR picture, 0..1. cancel: see ai_jpeg.remove_artifacts."""
    from . import ai_jpeg

    if ai_jpeg.status() != ai_jpeg.READY:
        raise RuntimeError("The AI JPEG model isn't set up yet (Best quality mode)")
    # In the picture's own depth: the model turns one tile at a time into floats. Gray needs no copy either.
    rgb = np.broadcast_to(img.reshape(img.shape[:2] + (1,)), img.shape[:2] + (3,)) if gray else img[:, :, 2::-1]
    if _scale(img.dtype) == 1.0 and img.dtype != np.float32:
        rgb = _to_float(rgb)
    out = ai_jpeg.remove_artifacts(rgb, strength, cancel=cancel)
    if out.dtype != np.float32 or not (out.flags.c_contiguous and out.flags.writeable) or np.may_share_memory(out, img):
        out = np.ascontiguousarray(_to_float(out))
    tmp = _Scratch()

    def band(y0, y1):  # RGB to BGR in place: the picture is changed further, which a reversed view would copy
        out[y0:y1] = cv2.cvtColor(out[y0:y1], cv2.COLOR_RGB2BGR, tmp("bgr", y1 - y0, out.shape[1], 3))

    _in_bands(out.shape[0], band)
    return out


DETAIL_REACH = 8  # rows around a pixel that _detail looks at: half the wider blur's 17


def _detail(lum: np.ndarray, strength: float, tmp: _Scratch) -> np.ndarray:
    """Two-scale unsharp mask on lightness; small differences (leftover noise) are not boosted."""
    d = strength / 100.0
    out, hp, low = (tmp(k, *lum.shape) for k in ("sharp", "hp", "low"))
    np.copyto(out, lum)
    for sigma, amount, thresh in ((0.8, 1.6, 0.6), (2.0, 0.7, 0.8)):
        cv2.GaussianBlur(lum, (0, 0), sigma, hp)
        np.subtract(lum, hp, out=hp)
        hp -= np.clip(hp, -thresh, thresh, out=low)  # = sign(hp) * max(|hp| - thresh, 0), with fewer passes
        hp *= np.float32(d * amount)
        out += hp
    return np.clip(out, 0.0, 100.0, out=out)


# ---- pipeline -------------------------------------------------------------------
def _scale(dtype) -> float:
    return 255.0 if dtype == np.uint8 else 65535.0 if dtype == np.uint16 else 1.0


def _to_float(img: np.ndarray) -> np.ndarray:
    f, scale = img.astype(np.float32), _scale(img.dtype)
    if scale != 1.0:
        f /= np.float32(scale)  # in place, here and in _finish: a 24 MP picture is 288 MB at this depth
    return f


def _lab_rows(img: np.ndarray, gray: bool, y0: int, y1: int, out: np.ndarray | None = None) -> np.ndarray:
    """Rows y0 to y1 of _to_lab(img, gray)."""
    return cv2.cvtColor(_float_bgr(img[y0:y1], gray), cv2.COLOR_BGR2Lab, out)


def _to_lab(img: np.ndarray, gray: bool, light: np.ndarray | None = None) -> np.ndarray:
    """cv2.cvtColor(_float_bgr(img, gray), cv2.COLOR_BGR2Lab), without the full-size picture in between.
    light: lightness to put in its place, or None."""
    h, w = img.shape[:2]
    lab = np.empty((h, w, 3), np.float32)

    def band(y0, y1):
        _lab_rows(img, gray, y0, y1, lab[y0:y1])
        if light is not None:
            cv2.insertChannel(light[y0:y1], lab[y0:y1], 0)

    _in_bands(h, band)
    return lab


def _convert(pic: np.ndarray, code: int) -> np.ndarray:
    """cv2.cvtColor(pic, code) written over pic, which is returned."""
    def band(y0, y1):  # OpenCV makes the copy that working in place needs: of a band here
        cv2.cvtColor(pic[y0:y1], code, pic[y0:y1])

    _in_bands(len(pic), band)
    return pic


def is_noop(settings: dict) -> bool:
    return not any(settings.get(k, 0) > 0 for k in ADJUSTMENTS)


def is_gray(img: np.ndarray) -> bool:
    return img.ndim == 2 or img.shape[2] == 1


def _color_setting(img: np.ndarray, settings: dict) -> int:
    """Color noise strength; 0 for a grayscale picture, which has none to remove. Otherwise a grayscale
    picture with only that slider up still went through the whole gray-BGR-Lab-BGR-gray round trip (and came
    out changed by rounding)."""
    return 0 if is_gray(img) else settings.get("color", 0)


def process(img: np.ndarray, settings: dict, mode: str = BALANCED, full_size: bool = True,
            shadow=None, cancel=None) -> np.ndarray:
    """Return a cleaned copy of a BGR/BGRA/gray image (8-bit, 16-bit or float).

    settings maps adjustment name -> strength 0..100. full_size=False marks a shrunken preview:
    JPEG blocks and fine detail don't survive shrinking, so those two steps are skipped there.
    shadow is the picture's shadows.ShadowEdit (painted areas to lift), or None.
    cancel: a callable that returns True once Cancel was pressed, or None. Best quality checks it between
    tiles and raises ai_jpeg.Cancelled.
    """
    shadow = shadow if shadow is not None and shadow.active else None
    if img is None or (is_noop(settings) and shadow is None):
        return img
    color = _color_setting(img, settings)
    jpeg = settings.get("jpeg", 0) if full_size else 0
    detail = settings.get("detail", 0) if full_size else 0
    if not (color or jpeg or detail or shadow):
        return img
    pic = [img]
    del img  # see _prepare
    return _finish(_prepare(pic, jpeg, mode, shadow, cancel=cancel)[0], color, detail)


@dataclass
class Stage:
    """A picture after JPEG clean-up and shadow lift (the slow part), ready for the rest. In Lab (4 times the size
    of an 8-bit picture), or, when nothing was done in Lab yet, just the picture it is made from."""

    lab: np.ndarray | None
    source: np.ndarray | None  # when lab is None: the picture itself, or it after Best quality (float BGR)
    own: bool  # source is this Stage's alone, so it may be overwritten
    gray: bool
    alpha: np.ndarray | None
    scale: float
    dtype: np.dtype
    shape: tuple

    def take_lab(self, keep: bool) -> np.ndarray:
        """The whole picture in Lab, to be changed by the caller. keep=True leaves the Stage as it is, to be used
        again; else it is used up."""
        if keep:
            return _to_lab(self.source, is_gray(self.source)) if self.lab is None else self.lab.copy()
        lab, source = self.lab, self.source
        self.lab = self.source = None  # so that the picture can go while the filters run
        if lab is None:
            lab = _convert(source, cv2.COLOR_BGR2Lab) if self.own else _to_lab(source, is_gray(source))
        return lab


def _float_bgr(img: np.ndarray, gray: bool) -> np.ndarray:
    f = _to_float(img if gray else img[:, :, :3])
    return cv2.cvtColor(f.reshape(f.shape[:2]), cv2.COLOR_GRAY2BGR) if gray else f


def _prepare(pic: list, jpeg: int, mode: str, shadow, cleaned: np.ndarray | None = None,
             lighting=None, keep: bool = False, cancel=None):
    """(Stage, cleaned, lighting): the picture after JPEG clean-up and shadow lift, and what can be used again for
    the same picture (keep=True), else None twice.

    pic: a list holding just the picture. It is emptied, and the picture let go of as soon as it isn't needed, so
    that its memory is free during the filters when the caller didn't keep it.
    cleaned: the picture after JPEG clean-up alone, given back when it was made in BGR on the way (Best quality, or
    Balanced before a shadow lift). Pass it again for the same picture, jpeg and mode to skip the JPEG step.
    lighting: the shadows.Lighting of the picture going into the shadow lift (the slow part of a lift, which
    doesn't depend on the painting), measured the first time a lift needs it. Pass it back like `cleaned`.
    A one-shot save (keep=False) keeps neither: the lift measures by itself, or not when nothing is painted."""
    img = pic.pop()
    gray = is_gray(img)
    alpha = img[:, :, 3:] if not gray and img.shape[2] == 4 else None
    about = (gray, alpha, _scale(img.dtype), img.dtype, img.shape)
    source, lab, own = img, None, False
    if not (jpeg and (mode == BEST or shadow)):
        cleaned = None
    if cleaned is not None:
        source = cleaned
    elif jpeg and mode == BEST:
        source, own = _jpeg_best(img, gray, jpeg, cancel), True
    elif jpeg:
        light = _balanced_light(img, gray, jpeg)
        lab = _to_lab(img, gray, light)
        del light, img
        source = None
        # Before a lift not as `gray`: the lift would turn that rounding into up to 2 levels
        _jpeg_balanced(lab, jpeg, gray and not shadow)
        if shadow:  # lift the cleaned picture, not its JPEG blocks
            source, lab, own = _convert(lab, cv2.COLOR_Lab2BGR), None, True
    img = None
    if own and keep:
        cleaned, own = source, False
    if shadow:
        from .shadows import lift_shadows, measure

        if not own and cleaned is None:
            source, own = _float_bgr(source, gray), True
        if keep and lighting is None:
            lighting = measure(source)
        lifted = lift_shadows(source, shadow, lighting, overwrite=own)
        own = own or lifted is not source  # `cleaned` is never changed: with nothing to lift, it comes back itself
        source = None
        lab = _convert(lifted, cv2.COLOR_BGR2Lab) if own else _to_lab(lifted, False)
        own = False
    return Stage(lab, source, own, *about), cleaned, lighting


def _finish(stage: Stage, color: int, detail: int, keep: bool = False) -> np.ndarray:
    """The rest of the pipeline; keep=True leaves the stage untouched so it can be used again."""
    lab, source = stage.lab, stage.source
    if color and not stage.gray:  # grayscale has no color noise
        source = None
        lab = stage.take_lab(keep)
        _color_noise(lab, color)
    h, w = stage.shape[:2]
    result, tmp = np.empty(stage.shape, stage.dtype), _Scratch()

    def band(y0, y1):
        reach = DETAIL_REACH if detail else 0
        top, end = max(0, y0 - reach), min(h, y1 + reach)
        if lab is None:  # only a few rows of it are made at a time
            rows = _lab_rows(source, is_gray(source), top, end, tmp("rows", end - top, w, 3))
        else:
            rows = lab[top:end]
        part = rows[y0 - top:y1 - top]
        if detail:
            lum = cv2.extractChannel(rows, 0, tmp("lum", end - top, w))
            sharp = _detail(lum, detail, tmp)[y0 - top:y1 - top]
            if lab is not None:
                part = tmp("lab", y1 - y0, w, 3)
                np.copyto(part, lab[y0:y1])
            cv2.insertChannel(sharp, part, 0)
        out = cv2.cvtColor(part, cv2.COLOR_Lab2BGR, tmp("bgr", y1 - y0, w, 3))
        np.clip(out, 0.0, 1.0, out=out)
        if stage.gray:
            out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).reshape((y1 - y0,) + stage.shape[1:])
        if stage.scale != 1.0:
            out *= np.float32(stage.scale)
            np.rint(out, out=out)
        if stage.alpha is None:
            result[y0:y1] = out
        else:
            result[y0:y1, :, :3] = out
            result[y0:y1, :, 3:] = stage.alpha[y0:y1]

    _in_bands(h, band)
    return result


def process_cached(img: np.ndarray, settings: dict, mode: str = BALANCED, shadow=None, cache=None):
    """process() for one picture edited again and again, reusing `cache` (what the last call returned):
    when only color noise or detail changed, the JPEG clean-up and shadow lift are reused; when only the
    shadow areas changed, the JPEG clean-up and the shadow lift's measurement of the picture are, so a brush
    stroke doesn't wait for them again.
    The parts of `cache` that no longer fit are let go of before new ones are made: hand it over rather than
    keeping a reference to it, or both are in memory at once.
    Returns (result, cache); the cache is (key, Stage, picture after JPEG clean-up or None, shadows.Lighting
    of the picture going into the shadow lift or None)."""
    shadow = shadow if shadow is not None and shadow.active else None
    if img is None or (is_noop(settings) and shadow is None):
        return img, cache
    jpeg = settings.get("jpeg", 0)
    if not (jpeg or settings.get("detail", 0) or _color_setting(img, settings) or shadow):
        return img, cache  # only color noise on a grayscale picture: nothing to do
    key = (jpeg, mode if jpeg else BALANCED, shadow)
    if cache is not None and cache[0] == key:
        _, stage, cleaned, lighting = cache
    else:
        # Same JPEG step: the same picture goes into the shadow lift (the cleaned one, or the picture itself).
        reuse, lighting = cache[2:] if cache is not None and cache[0][:2] == key[:2] else (None, None)
        cache = None  # the old Stage goes now, not after the new one is made
        stage, cleaned, lighting = _prepare([img], jpeg, mode, shadow, reuse, lighting, keep=True)
        cleaned = reuse if cleaned is None else cleaned  # kept for when shadow areas come back (Undo)
    return (_finish(stage, settings.get("color", 0), settings.get("detail", 0), keep=True),
            (key, stage, cleaned, lighting))


# Pixels kept around a crop when only it is cleaned up: more than every filter's reach that doesn't scale
# with the picture (and than ai_jpeg's tile overlap), so the crop comes out as if the whole picture was done.
REGION_MARGIN = 64


def process_crop(img: np.ndarray, box: tuple[int, int, int, int], settings: dict, mode: str = BALANCED,
                 shadow=None, cancel=None) -> np.ndarray:
    """process(img)[box], but when it gives the same picture only the box plus a margin is cleaned up.

    Color noise removal (its filter size follows the picture size) and shadow areas (measured over the
    whole picture) need the whole picture; only the steps after them are done on the box. cancel: see process().
    """
    x0, y0, x1, y1 = box
    shadow = shadow if shadow is not None and shadow.active else None
    color = _color_setting(img, settings)
    h, w = img.shape[:2]
    # snapped to the 8-px grid so JPEG blocks stay where the filters expect them
    mx0, my0 = max(0, x0 - REGION_MARGIN) // 8 * 8, max(0, y0 - REGION_MARGIN) // 8 * 8
    mx1, my1 = min(w, x1 + REGION_MARGIN), min(h, y1 + REGION_MARGIN)
    if shadow is not None or color > 0:
        pic = [img]
        del img  # see _prepare
        stage = _prepare(pic, settings.get("jpeg", 0), mode, shadow, cancel=cancel)[0]
        lab = stage.take_lab(keep=False)
        if color:
            _color_noise(lab, color)
        stage.lab = lab[my0:my1, mx0:mx1].copy()  # a copy, so the whole picture's can go
        del lab
        if stage.alpha is not None:
            stage.alpha = stage.alpha[my0:my1, mx0:mx1]
        stage.shape = stage.lab.shape[:2] + stage.shape[2:]
        out = _finish(stage, 0, settings.get("detail", 0))
    else:
        out = process(np.ascontiguousarray(img[my0:my1, mx0:mx1]), settings, mode, cancel=cancel)
    return np.ascontiguousarray(out[y0 - my0:y1 - my0, x0 - mx0:x1 - mx0])
