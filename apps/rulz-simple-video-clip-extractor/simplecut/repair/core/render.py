"""Rendering of a corrected image at preview or full resolution.

From RulZ Image Distortion Repair. Changes: the image is a plain StillImage (a video frame)
instead of a file loaded with its EXIF data, and the validity mask / automatic crop are
module functions, so the export pipeline computes exactly the crop the window showed.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from .autodetect import aspect_value, auto_crop_rect
from .geometry import Frame, build_stages, chain_inverse, focal_from_35mm
from .params import Corrections, Orientation
from .tiltshift import TiltShiftPlan, apply_tiltshift

PREVIEW_MAX = 1800
OFF_FRAME = -16.0  # remap coordinate whose whole interpolation window (cubic: 4x4) is outside


@dataclass
class StillImage:
    """The picture being corrected: RGB(A) uint8/uint16 pixels plus what the maths needs."""
    pixels: np.ndarray
    has_alpha: bool = False
    focal_35mm: float | None = None     # video has no EXIF: the 24 mm default is used
    path: str = ""


def validity_mask_for(c: Corrections, frame: Frame, focal: float, cells: int = 220,
                      upto: str | None = None, border: bool = False) -> np.ndarray:
    """Cells of the corrected frame that sample inside the source (False = empty area).

    border: add a ring around the cells (two more rows and columns) that is sampled on the
    frame's very edge.
    """
    stages = build_stages(c, frame, focal)
    if frame.width >= frame.height:
        w, h = cells, max(2, round(cells / frame.aspect))
    else:
        h, w = cells, max(2, round(cells * frame.aspect))
    us, vs = (np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h
    if border:
        us, vs = np.r_[0.0, us, 1.0], np.r_[0.0, vs, 1.0]
    u, v = np.meshgrid(us, vs)
    su, sv = chain_inverse(stages, u, v, upto)
    eps = 0.5 / max(frame.width, frame.height)
    return (su >= -eps) & (su <= 1 + eps) & (sv >= -eps) & (sv <= 1 + eps)


def crop_rect_for(c: Corrections, frame: Frame, focal: float) -> list:
    """Normalised [x, y, w, h] the Crop module keeps (the whole frame when it is off)."""
    cp = c.crop
    if not cp.enabled:
        return [0.0, 0.0, 1.0, 1.0]
    if not cp.auto and cp.rect:
        return list(cp.rect)
    # The mask is sampled at cell centres; erode one cell so edges never show empty slivers. The
    # ring on the frame's edge takes part, so a correction that moves the edge by less than half
    # a cell (every centre still inside the picture) loses that cell too.
    valid = validity_mask_for(c, frame, focal, border=True)
    if valid.all() and cp.aspect in ("preserve", "unconstrained"):
        return [0.0, 0.0, 1.0, 1.0]
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE) > 0
    # a custom ratio is meant as typed (9/16 = upright); the presets turn with the frame
    return auto_crop_rect(valid[1:-1, 1:-1], aspect_value(cp.aspect, cp.custom_ratio, frame), frame,
                          flip=cp.aspect != "custom")


def orient(px: np.ndarray, o: Orientation) -> np.ndarray:
    if o.rot90 % 4:
        px = np.rot90(px, o.rot90 % 4)
    if o.flip_h:
        px = px[:, ::-1]
    if o.flip_v:
        px = px[::-1]
    return np.ascontiguousarray(px)


@dataclass
class RenderResult:
    rgba: np.ndarray            # uint8 (preview) or uint8/uint16 (full) RGBA, alpha = valid
    crop: list                  # normalised crop rect inside the stage frame
    frame_size: tuple[int, int]  # full-resolution frame (oriented) size
    upto: str | None


class Renderer:
    """Holds one image and renders it through the correction pipeline."""

    def __init__(self, image: StillImage):
        self.image = image
        self.focal = focal_from_35mm(image.focal_35mm)
        self._orient_key = None
        self._full = None
        self._preview = None
        self._cached = None                     # (key, full, preview), replaced as one piece
        self._sources_lock = threading.Lock()   # the window renders from two pool threads

    # -- sources -----------------------------------------------------------------------
    def sources(self, o: Orientation):
        key = (o.rot90 % 4, o.flip_h, o.flip_v)
        cached = self._cached
        if cached is not None and cached[0] == key:     # fast path: no lock
            return cached[1], cached[2]
        with self._sources_lock:
            cached = self._cached
            if cached is None or cached[0] != key:
                full = orient(self.image.pixels, o)
                h, w = full.shape[:2]
                s = min(1.0, PREVIEW_MAX / max(w, h))
                prev = full
                if prev.dtype == np.uint16:
                    prev = (prev >> 8).astype(np.uint8)
                if s < 1.0:
                    prev = cv2.resize(prev, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
                cached = (key, full, np.ascontiguousarray(prev))
                self._cached = cached       # one tuple: readers never see a half-updated pair
                self._orient_key, self._full, self._preview = cached
        return cached[1], cached[2]

    def frame(self, o: Orientation) -> Frame:
        full, _ = self.sources(o)
        return Frame(full.shape[1], full.shape[0])

    # -- crop ---------------------------------------------------------------------------
    def validity_mask(self, c: Corrections, cells: int = 220, upto: str | None = None) -> np.ndarray:
        return validity_mask_for(c, self.frame(c.orientation), self.focal, cells, upto)

    def crop_rect(self, c: Corrections) -> list:
        return crop_rect_for(c, self.frame(c.orientation), self.focal)

    # -- render -------------------------------------------------------------------------
    def render(self, c: Corrections, upto: str | None = None, full: bool = False,
               max_side: int | None = None, apply_crop: bool = True, apply_effects: bool = True) -> RenderResult:
        """Render the image.

        ``upto`` names the first stage *not* applied (a geometry stage name, "crop" or
        "tiltshift"); None renders everything.
        """
        full_px, prev_px = self.sources(c.orientation)
        src = full_px if full else prev_px
        frame = Frame(full_px.shape[1], full_px.shape[0])
        stages = build_stages(c, frame, self.focal)
        geo_upto = upto if upto in ("distortion", "volume", "perspective", "horizon", "warp") else None
        do_crop = apply_crop and upto not in ("distortion", "volume", "perspective", "horizon", "warp", "crop")
        crop = self.crop_rect(c) if do_crop else [0.0, 0.0, 1.0, 1.0]

        sh, sw = src.shape[:2]
        out_w = max(1, round(sw * crop[2]))
        out_h = max(1, round(sh * crop[3]))
        if max_side and max(out_w, out_h) > max_side:
            s = max_side / max(out_w, out_h)
            out_w, out_h = max(1, round(out_w * s)), max(1, round(out_h * s))

        interp = cv2.INTER_CUBIC if full else cv2.INTER_LINEAR
        out = np.zeros((out_h, out_w, 4), dtype=src.dtype)
        maxval = 65535 if src.dtype == np.uint16 else 255
        strip = 512
        xs = crop[0] + (np.arange(out_w) + 0.5) / out_w * crop[2]
        for y0 in range(0, out_h, strip):
            y1 = min(out_h, y0 + strip)
            ys = crop[1] + (np.arange(y0, y1) + 0.5) / out_h * crop[3]
            u, v = np.meshgrid(xs, ys)
            su, sv = chain_inverse(stages, u, v, geo_upto)
            mx = (su * sw - 0.5).astype(np.float32)
            my = (sv * sh - 0.5).astype(np.float32)
            px = cv2.remap(src, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid = (mx >= -0.5) & (mx <= sw - 0.5) & (my >= -0.5) & (my <= sh - 0.5)
            out[y0:y1, :, :3] = px[..., :3]
            src_alpha = px[..., 3] if src.shape[2] == 4 else maxval
            out[y0:y1, :, 3] = np.where(valid, src_alpha, 0)

        if apply_effects and upto is None and c.tiltshift.enabled:
            f = out.astype(np.float32) / maxval
            f = apply_tiltshift(f, c.tiltshift)
            out = np.clip(f * maxval + 0.5, 0, maxval).astype(src.dtype)
        return RenderResult(out, crop, (frame.width, frame.height), upto)

    def render_full(self, c: Corrections) -> np.ndarray:
        """Full-resolution output: RGBA when the source has transparency, RGB otherwise."""
        res = self.render(c, full=True)
        return np.ascontiguousarray(res.rgba if self.image.has_alpha else res.rgba[..., :3])

    def render_full_rgb(self, c: Corrections) -> np.ndarray:
        res = self.render(c, full=True)
        return np.ascontiguousarray(res.rgba[..., :3])

    def set_pixels(self, pixels: np.ndarray):
        """Swap in a new source picture of the same kind (e.g. the current video frame)."""
        with self._sources_lock:   # a sources() call building from the old pixels finishes first
            self.image.pixels = pixels
            self._orient_key = None
            self._cached = None

    def mapper(self, c: Corrections, src_size: tuple[int, int], max_side: int | None = None,
               full: bool = False) -> "FrameMapper":
        """Cached remap tables for applying ``c`` to many frames of ``src_size`` (oriented-before) pixels."""
        frame = self.frame(c.orientation)
        return FrameMapper(c, frame, self.focal, self.crop_rect(c), src_size, max_side,
                           cv2.INTER_CUBIC if full else cv2.INTER_LINEAR)


class FrameMapper:
    """Applies one fixed set of corrections to a stream of same-sized RGB frames.

    The geometric chain is evaluated once into remap tables, so each frame costs one
    ``cv2.remap`` (plus the tilt-shift blur when that effect is on).
    """

    def __init__(self, c: Corrections, frame: Frame, focal: float, crop: list, src_size: tuple[int, int],
                 max_side: int | None = None, interp: int = cv2.INTER_LINEAR):
        self.orientation = c.orientation
        self.crop = list(crop)
        self.tiltshift = c.tiltshift if c.tiltshift.enabled else None
        self.interp = interp
        w, h = src_size
        if self.orientation.rot90 % 2:
            w, h = h, w                       # oriented frame size
        self.src_size = (w, h)
        out_w = max(1, round(w * crop[2]))
        out_h = max(1, round(h * crop[3]))
        if max_side and max(out_w, out_h) > max_side:
            s = max_side / max(out_w, out_h)
            out_w, out_h = max(1, round(out_w * s)), max(1, round(out_h * s))
        self.out_size = (out_w, out_h)
        # Clip Extractor change: the effect's per-frame-size data is worked out once (TiltShiftPlan)
        self.tiltshift_plan = TiltShiftPlan((out_h, out_w), self.tiltshift) if self.tiltshift is not None else None
        stages = build_stages(c, frame, focal)
        self._stages = stages
        # pure resize (no geometry, no crop): skip the remap entirely
        self.plain = all(type(s).__name__ == "IdentityStage" for s in stages.values()) and crop == [0.0, 0.0, 1.0, 1.0]
        self.mx = self.my = None
        if self.plain:
            return
        self.mx, self.my = self._tables(out_w, out_h, 0.5, 0.5, 1.0, 0.5, 0.5)

    def _tables(self, n_x: int, n_y: int, ox: float, oy: float, step: float, sx: float, sy: float):
        """Remap tables for a grid of n_x by n_y output samples. Output sample i sits at
        (i * step + ox) output pixels across the cropped frame and its source position is given
        in samples of a source grid `step` times coarser whose sample j sits at (j * step + sx)
        source pixels; step 1 with offsets 0.5 is the full-resolution picture."""
        w, h = self.src_size
        ow, oh = self.out_size
        crop = self.crop
        # Clip Extractor change: the tables are built in strips of rows, so a 4K frame needs
        # tens of MB of temporaries instead of most of a GB.
        xs = crop[0] + (np.arange(n_x) * step + ox) / ow * crop[2]
        ys = crop[1] + (np.arange(n_y) * step + oy) / oh * crop[3]
        mx = np.empty((n_y, n_x), np.float32)
        my = np.empty((n_y, n_x), np.float32)
        valid = np.empty((n_y, n_x), bool)
        for y0 in range(0, n_y, 256):
            u, v = np.meshgrid(xs, ys[y0:y0 + 256])
            su, sv = chain_inverse(self._stages, u, v)
            px, py = su * w, sv * h
            valid[y0:y0 + 256] = (px >= 0) & (px <= w) & (py >= 0) & (py <= h)
            mx[y0:y0 + 256] = (px - sx) / step
            my[y0:y0 + 256] = (py - sy) / step
        # Clip Extractor change: output pixels that sample outside the source (the empty area) point
        # far off the frame instead, where remap's constant border gives exactly the border value,
        # so no per-frame mask is needed (same pixels; at 4K the mask cost as much as the remap).
        if not valid.all():
            mx[~valid] = OFF_FRAME
            my[~valid] = OFF_FRAME
        return mx, my

    def chroma_tables(self, size: tuple[int, int]):
        """Remap tables for the half-size chroma planes of 4:2:0 video, `size` = the chroma
        plane's (width, height). Each chroma sample is taken to sit in the middle of its 2x2
        block of pixels, in the source and in the result: swscale reads and writes 4:2:0 that
        way whatever the file's chroma-location tag says (measured), and the preview and every
        other export go through swscale. (The middle also stays the middle when the frame is
        turned, which a "left" site would not.)"""
        return self._tables(size[0], size[1], 1.0, 1.0, 2.0, 1.0, 1.0)

    def apply(self, rgb: np.ndarray, effects: bool = True) -> np.ndarray:
        """RGB uint8 frame (not yet oriented) → corrected RGB uint8 frame."""
        px = orient(rgb, self.orientation)
        if px.shape[1] != self.src_size[0] or px.shape[0] != self.src_size[1]:
            raise ValueError(f"frame size {px.shape[1]}x{px.shape[0]} does not match mapper {self.src_size}")
        if self.plain:
            out = px if (px.shape[1], px.shape[0]) == self.out_size else \
                cv2.resize(px, self.out_size, interpolation=cv2.INTER_AREA)
        else:
            out = cv2.remap(px, self.mx, self.my, self.interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if effects and self.tiltshift_plan is not None:
            out = self.tiltshift_plan.apply(out)
        return np.ascontiguousarray(out)
