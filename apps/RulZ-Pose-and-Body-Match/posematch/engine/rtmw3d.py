"""RTMW3D-x pose engine adapter (rtmlib's ONNX runner with our own decoding), CPU only.

The adapter turns the raw output of the RTMW3D-x model and a YOLOX person detector into the
project's `Person` record. Why it decodes the raw tables itself, and the measured facts behind
every number below, are in docs/engine-notes.md, section "RTMW3D-x through rtmlib".

Neither rtmlib nor onnxruntime is imported at module level: `load()` imports them, so this module
imports cleanly on a Python that does not have them.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from posematch.contract import (
    CONF_THRESHOLD,
    JOINT_INDEX,
    SWAP_INDEX,
    Box,
    Person,
    validate_person,
)

# --------------------------------------------------------------------------------------------
# Constants. Every one of them is part of the mapping version in `engine_id`.
# --------------------------------------------------------------------------------------------

DECODE_VERSION = 1  # bump by hand when the decoding code changes

POSE_INPUT = (288, 384)  # crop width, height in pixels
DEPTH_UNITS = 288  # the depth table has 288 units (two bins each); half of it is 144
Z_RANGE = 2.1744869  # metres from the table's lowest unit to its middle (the hips)
SIMCC_SPLIT = 2.0  # bins per crop pixel / per depth unit

DET_INPUT = (640, 640)
DET_SCORE_THRESHOLD = 0.3

# The engine score that maps to the contract's CONF_THRESHOLD.
VISIBLE_SCORE = 0.4

# name -> (joint_a, joint_b, typical length in metres). Starting values, to be calibrated.
SCALE_BONES: dict[str, tuple[str, str, float]] = {
    "shoulder_width": ("left_shoulder", "right_shoulder", 0.36),
    "hip_width": ("left_hip", "right_hip", 0.26),
    "left_torso": ("left_shoulder", "left_hip", 0.50),
    "right_torso": ("right_shoulder", "right_hip", 0.50),
    "left_upper_arm": ("left_shoulder", "left_elbow", 0.28),
    "right_upper_arm": ("right_shoulder", "right_elbow", 0.28),
    "left_forearm": ("left_elbow", "left_wrist", 0.25),
    "right_forearm": ("right_elbow", "right_wrist", 0.25),
    "left_thigh": ("left_hip", "left_knee", 0.44),
    "right_thigh": ("right_hip", "right_knee", 0.44),
    "left_shin": ("left_knee", "left_ankle", 0.43),
    "right_shin": ("right_knee", "right_ankle", 0.43),
}
MIN_BONE_PX_SHARE = 0.03  # a bone shorter than this share of the box's longer side is ignored
MAX_DEPTH_SHARE = 0.8  # a bone whose depth difference exceeds this share of its length is "bad"
FLOOR_SHARE = 0.6  # when every bone is bad: assume it is at least this share of its length
FALLBACK_BODY_HEIGHT_M = 1.7

POSE_MODEL_SIZE = 369_330_857
DET_MODEL_SIZE = 101_400_344
POSE_MODEL_SHA256 = "4a289c0e99d47eb595e99679d9d4a2d1def1b4241f9adcbafba44b9ff585ebcd"
DET_MODEL_SHA256 = "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23"
POSE_MODEL_REL = "rtmw3d-x/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx"
DET_MODEL_REL = (
    "yolox-m-humanart/extracted/20230928/yolox_onnx/"
    "yolox_m_8xb8-300e_humanart-c2c7a14a/end2end.onnx"
)

_NUM_BODY = 17
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _mapping_text() -> str:
    """A stable text form of all the constants above (read at call time)."""
    lines = [
        f"DECODE_VERSION={DECODE_VERSION!r}",
        f"POSE_INPUT={tuple(POSE_INPUT)!r}",
        f"DEPTH_UNITS={DEPTH_UNITS!r}",
        f"Z_RANGE={Z_RANGE!r}",
        f"SIMCC_SPLIT={SIMCC_SPLIT!r}",
        f"DET_INPUT={tuple(DET_INPUT)!r}",
        f"DET_SCORE_THRESHOLD={DET_SCORE_THRESHOLD!r}",
        f"VISIBLE_SCORE={VISIBLE_SCORE!r}",
        f"CONF_THRESHOLD={CONF_THRESHOLD!r}",
        f"MIN_BONE_PX_SHARE={MIN_BONE_PX_SHARE!r}",
        f"MAX_DEPTH_SHARE={MAX_DEPTH_SHARE!r}",
        f"FLOOR_SHARE={FLOOR_SHARE!r}",
        f"FALLBACK_BODY_HEIGHT_M={FALLBACK_BODY_HEIGHT_M!r}",
        f"POSE_MODEL_SIZE={POSE_MODEL_SIZE!r}",
        f"DET_MODEL_SIZE={DET_MODEL_SIZE!r}",
        f"POSE_MODEL_SHA256={POSE_MODEL_SHA256!r}",
        f"DET_MODEL_SHA256={DET_MODEL_SHA256!r}",
        f"POSE_MODEL_REL={POSE_MODEL_REL!r}",
        f"DET_MODEL_REL={DET_MODEL_REL!r}",
    ]
    for name, (a, b, length) in SCALE_BONES.items():
        lines.append(f"BONE {name}={a!r},{b!r},{length!r}")
    return "\n".join(lines)


def mapping_version() -> str:
    """First 8 hex characters of the SHA-256 of the constants."""
    return hashlib.sha256(_mapping_text().encode("utf-8")).hexdigest()[:8]


# --------------------------------------------------------------------------------------------
# Pure functions
# --------------------------------------------------------------------------------------------


def decode_simcc(
    simcc_x: np.ndarray, simcc_y: np.ndarray, simcc_z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode the three score tables of the first 17 keypoints.

    Each table is (K, bins) with K >= 17. Returns (xy_crop (17, 2) in crop pixels, z_m (17,) in
    metres relative to the middle of the hips, larger = farther from the camera, score (17,)).
    The score is the lower of the x and y peak values; it can be slightly above 1 or below 0.
    """
    sx = np.asarray(simcc_x, dtype=np.float64)[:_NUM_BODY]
    sy = np.asarray(simcc_y, dtype=np.float64)[:_NUM_BODY]
    sz = np.asarray(simcc_z, dtype=np.float64)[:_NUM_BODY]
    if sx.shape[0] < _NUM_BODY or sy.shape[0] < _NUM_BODY or sz.shape[0] < _NUM_BODY:
        raise ValueError("the tables need at least 17 keypoints")
    bx, by, bz = sx.argmax(axis=1), sy.argmax(axis=1), sz.argmax(axis=1)
    xy = np.stack([bx, by], axis=1).astype(np.float64) / SIMCC_SPLIT
    z_units = bz.astype(np.float64) / SIMCC_SPLIT
    z_m = (z_units / (DEPTH_UNITS / 2.0) - 1.0) * Z_RANGE
    score = np.minimum(sx.max(axis=1), sy.max(axis=1))
    return xy, z_m, score


def merge_flipped(
    tables: Sequence[np.ndarray], tables_of_mirrored_crop: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average the tables of a crop with those of its left-right mirror image.

    For the mirrored crop's tables: the x table is reversed along the bin axis (a half-pixel
    offset is accepted, as upstream does), left and right joints are swapped in all three
    tables, then the result is averaged with the plain tables. Only the first 17 keypoints.
    """
    px, py, pz = (np.asarray(t, dtype=np.float64)[:_NUM_BODY] for t in tables)
    fx, fy, fz = (np.asarray(t, dtype=np.float64)[:_NUM_BODY] for t in tables_of_mirrored_crop)
    fx = fx[:, ::-1][SWAP_INDEX]
    fy = fy[SWAP_INDEX]
    fz = fz[SWAP_INDEX]
    return (px + fx) / 2.0, (py + fy) / 2.0, (pz + fz) / 2.0


def map_confidence(score: Any, visible_score: float | None = None) -> np.ndarray:
    """Engine score -> contract confidence. `visible_score` maps to exactly CONF_THRESHOLD."""
    t = VISIBLE_SCORE if visible_score is None else visible_score
    s = np.asarray(score, dtype=np.float64)
    low = CONF_THRESHOLD * s / t
    high = CONF_THRESHOLD + (1.0 - CONF_THRESHOLD) * (s - t) / (1.0 - t)
    return np.clip(np.where(s <= t, low, high), 0.0, 1.0)


def _weighted_median(values: list[float], weights: list[float]) -> float:
    order = sorted(range(len(values)), key=lambda i: values[i])
    half = sum(weights) / 2.0
    running = 0.0
    for i in order:
        running += weights[i]
        if running >= half:
            return values[i]
    return values[order[-1]]


def estimate_scale(
    joints2d: np.ndarray, z_m: np.ndarray, visible: np.ndarray, bbox: Box
) -> tuple[float, int]:
    """Metres per image pixel for one person, from the bone-length table, and bones used.

    Depth is in metres but x and y are in pixels, and an arbitrary photo has no known focal
    length, so the scale comes from known bone lengths. A bone of length L with image length p
    and depth difference dz has a pixel size of sqrt(L^2 - dz^2) / p metres per pixel.
    """
    bw, bh = float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1])
    min_px = max(2.0, MIN_BONE_PX_SHARE * max(bw, bh))
    good_v: list[float] = []
    good_w: list[float] = []
    floor_v: list[float] = []
    floor_w: list[float] = []
    for a, b, length in SCALE_BONES.values():
        ia, ib = JOINT_INDEX[a], JOINT_INDEX[b]
        if not (visible[ia] and visible[ib]):
            continue
        p = float(np.hypot(*(np.asarray(joints2d[ia], dtype=np.float64) - joints2d[ib])))
        if not math.isfinite(p) or p < min_px:
            continue
        dz = float(z_m[ia] - z_m[ib])
        floor_v.append(FLOOR_SHARE * length / p)
        floor_w.append(p)
        if math.isfinite(dz) and abs(dz) <= MAX_DEPTH_SHARE * length:
            good_v.append(math.sqrt(length * length - dz * dz) / p)
            good_w.append(p)
    if good_v:
        return _weighted_median(good_v, good_w), len(good_v)
    if floor_v:
        return _weighted_median(floor_v, floor_w), len(floor_v)
    return FALLBACK_BODY_HEIGHT_M / max(bh, 1.0), 0


# --------------------------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _default_models_root() -> Path:
    env = os.environ.get("POSEMATCH_MODELS_DIR")
    if env:
        return Path(env)
    if getattr(sys, "frozen", False):  # the packaged app: the models folder next to the exes
        return Path(sys.executable).resolve().parent / "models"
    return _REPO_ROOT / "models"


class Rtmw3dEngine:
    """RTMW3D-x through rtmlib's ONNX runner, with a YOLOX-m (HumanArt) person detector."""

    has_joint_conf = True
    read_ahead = False  # it works on every processor core, so reading at the same time gains nothing

    def __init__(
        self,
        flip: bool = False,
        pose_model: str | Path | None = None,
        det_model: str | Path | None = None,
    ) -> None:
        root = _default_models_root()
        self.flip = bool(flip)
        self.pose_path = Path(pose_model) if pose_model is not None else root / POSE_MODEL_REL
        self.det_path = Path(det_model) if det_model is not None else root / DET_MODEL_REL
        self.bone_table = SCALE_BONES
        self.engine_id = (
            "rtmw3d-x-b0a0eab7"
            + ("-flip" if self.flip else "")
            + "/yolox-m-humanart-c2c7a14a/map-"
            + mapping_version()
        )
        self._det: Any = None
        self._pose: Any = None

    # -- lifecycle -------------------------------------------------------------------------

    def load(self, device: str) -> None:
        if device != "cpu":
            raise ValueError(
                f"device {device!r} is not supported: only 'cpu' until a GPU run is approved"
            )
        # Check the files BEFORE rtmlib sees the paths: it starts a download for a missing path.
        for path, size in ((self.pose_path, POSE_MODEL_SIZE), (self.det_path, DET_MODEL_SIZE)):
            if not path.is_file():
                raise FileNotFoundError(f"model file not found: {path}")
            actual = path.stat().st_size
            if actual != size:
                raise ValueError(f"model file {path} has {actual} bytes, expected {size}")
        # The adapter is for these two exact files, so a replaced file is refused.
        for path, digest in (
            (self.pose_path, POSE_MODEL_SHA256), (self.det_path, DET_MODEL_SHA256),
        ):
            actual_hash = _sha256_file(path)
            if actual_hash != digest:
                raise ValueError(
                    f"model file {path} has SHA-256 {actual_hash}, expected {digest}"
                )
        self.unload()
        import rtmlib  # noqa: PLC0415

        with contextlib.redirect_stdout(io.StringIO()):
            det = rtmlib.YOLOX(
                str(self.det_path), model_input_size=DET_INPUT, backend="onnxruntime",
                device="cpu",
            )
            pose = rtmlib.RTMPose3d(
                str(self.pose_path), model_input_size=POSE_INPUT, backend="onnxruntime",
                device="cpu",
            )
        for name, tool in (("detector", det), ("pose model", pose)):
            providers = list(tool.session.get_providers())
            if providers != ["CPUExecutionProvider"]:
                raise RuntimeError(f"{name} session uses {providers}, expected CPU only")
        self._det, self._pose = det, pose

    def unload(self) -> None:
        self._det = None
        self._pose = None

    # -- analysis --------------------------------------------------------------------------

    def analyse(self, image_rgb: np.ndarray, boxes: Sequence[Box] | None = None) -> list[Person]:
        if self._det is None or self._pose is None:
            raise RuntimeError("Rtmw3dEngine.analyse called before load()")
        img = np.ascontiguousarray(image_rgb)
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError("image_rgb must be a uint8 array of shape (H, W, 3)")
        height, width = img.shape[:2]
        if boxes is None:
            found = self._detect(img)
        else:
            found = [((float(b[0]), float(b[1]), float(b[2]), float(b[3])), 1.0) for b in boxes]
        people = []
        for box, det_score in found:
            person = self._person(img, box, det_score, width, height)
            validate_person(person)
            people.append(person)
        return people

    def _detect(self, img_rgb: np.ndarray) -> list[tuple[Box, float]]:
        height, width = img_rgb.shape[:2]
        fit = min(DET_INPUT[0] / height, DET_INPUT[1] / width)
        if int(width * fit) == 0 or int(height * fit) == 0:
            return []  # so thin that nothing is left of it at the detector's size
        # The detector takes BGR. The channels are turned round after the resize (which treats each
        # one alike), so no full-size copy of a large photo is made.
        padded, ratio = self._det.preprocess(img_rgb)
        outputs = self._det.inference(np.ascontiguousarray(padded[:, :, ::-1]))
        dets = np.asarray(outputs[0])[0]  # (N, 5): x0, y0, x1, y1, score in the 640 frame
        labels = np.asarray(outputs[1])[0]
        out: list[tuple[Box, float]] = []
        for row, label in zip(dets, labels):
            score = float(row[4])
            if int(label) != 0 or score < DET_SCORE_THRESHOLD:
                continue
            x0, y0, x1, y1 = (float(v) / ratio for v in row[:4])
            x0, x1 = min(max(x0, 0.0), width), min(max(x1, 0.0), width)
            y0, y1 = min(max(y0, 0.0), height), min(max(y1, 0.0), height)
            if x1 - x0 < 2.0 or y1 - y0 < 2.0:
                continue
            out.append(((x0, y0, x1, y1), min(max(score, 0.0), 1.0)))
        return out

    def _person(
        self, img_rgb: np.ndarray, box: Box, det_score: float, width: int, height: int
    ) -> Person:
        crop, center, scale = self._pose.preprocess(img_rgb, list(box))  # pose model takes RGB
        tables = tuple(np.asarray(t)[0] for t in self._pose.inference(crop))
        if self.flip:
            mirrored = np.ascontiguousarray(crop[:, ::-1])
            m_tables = tuple(np.asarray(t)[0] for t in self._pose.inference(mirrored))
            tables = merge_flipped(tables, m_tables)
        xy_crop, z_m, score = decode_simcc(*tables)
        center = np.asarray(center, dtype=np.float64).reshape(2)
        scale = np.asarray(scale, dtype=np.float64).reshape(2)
        xy = xy_crop / np.array(POSE_INPUT, dtype=np.float64) * scale + center - 0.5 * scale
        conf = map_confidence(score)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
        conf = np.where(inside, conf, 0.0)
        visible = conf >= CONF_THRESHOLD
        s, _ = estimate_scale(xy, z_m, visible, box)
        u0, v0 = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        # No view alignment: an arbitrary photo has no known focal length, so the joints stay in
        # the crop's own frame (x right, y down, z away from the camera) scaled by `s`.
        joints3d = np.stack([s * (xy[:, 0] - u0), s * (xy[:, 1] - v0), z_m], axis=1)
        return Person(
            joints3d=joints3d.astype(np.float32),
            conf=conf.astype(np.float32),
            joints2d=xy.astype(np.float32),
            bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            det_score=float(det_score),
        )
