"""NLF (Neural Localizer Fields) pose engine adapter, CUDA only.

The adapter turns the output of the NLF-L TorchScript model (3D joints in millimetres in the
camera's frame, 2D joints in pixels, and one uncertainty per joint) into the project's `Person`
record. The measured facts behind every number below (the call sequence, the speeds, the memory,
why the process must see exactly one card) are in docs/engine-notes.md, section "NLF (Neural
Localizer Fields)".

`torch` is imported only in `load()` and in the code that runs the model, so this module imports
on a Python without torch.
"""

from __future__ import annotations

import gc
import hashlib
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from posematch import gpu
from posematch.contract import (
    JOINT_NAMES,
    Box,
    Person,
    validate_person,
    view_align,
)
from posematch.engine.rtmw3d import _default_models_root, _sha256_file

# --------------------------------------------------------------------------------------------
# Constants. Every one of this first block is part of the mapping version in `engine_id`.
# --------------------------------------------------------------------------------------------

ADAPTER_VERSION = 1  # bump by hand when the conversion code changes
MODEL_REL = "nlf/nlf_l_multi_0.3.2.patch6.torchscript"
MODEL_SIZE = 549_527_206
MODEL_SHA256 = "2f9e377817acdd47e35224aeb70299b3f53ab574e0829372a094920515352a65"
SKELETON = "coco_19"
COCO19_NAMES = (
    "neck", "nose", "pelv", "lsho", "lelb", "lwri", "lhip", "lkne", "lank",
    "rsho", "relb", "rwri", "rhip", "rkne", "rank", "leye", "lear", "reye", "rear",
)
FOV_DEGREES = 55.0  # the model's own default; passed explicitly
DET_SCORE_THRESHOLD = 0.3  # the model's own default; passed explicitly
MIN_BOX_PX = 2.0  # a detected box smaller than this after clipping is dropped

# Shared-format joint name -> NLF short name. `neck` and `pelv` are not in the shared format;
# `pelv` is the centre of the view alignment.
NLF_NAME_OF: dict[str, str] = {
    "nose": "nose",
    "left_eye": "leye",
    "right_eye": "reye",
    "left_ear": "lear",
    "right_ear": "rear",
    "left_shoulder": "lsho",
    "right_shoulder": "rsho",
    "left_elbow": "lelb",
    "right_elbow": "relb",
    "left_wrist": "lwri",
    "right_wrist": "rwri",
    "left_hip": "lhip",
    "right_hip": "rhip",
    "left_knee": "lkne",
    "right_knee": "rkne",
    "left_ankle": "lank",
    "right_ankle": "rank",
}
CENTRE_NAME = "pelv"

# Not part of the mapping version (they do not change the joints):
MIN_FREE_MIB = 3072  # refuse to load when the card has less free memory than this
WARMUP_CALLS = 2

_NUM_NLF = len(COCO19_NAMES)


def _mapping_text() -> str:
    """A stable text form of the constants of the first block and the joint mapping."""
    lines = [
        f"ADAPTER_VERSION={ADAPTER_VERSION!r}",
        f"MODEL_REL={MODEL_REL!r}",
        f"MODEL_SIZE={MODEL_SIZE!r}",
        f"MODEL_SHA256={MODEL_SHA256!r}",
        f"SKELETON={SKELETON!r}",
        f"COCO19_NAMES={tuple(COCO19_NAMES)!r}",
        f"FOV_DEGREES={FOV_DEGREES!r}",
        f"DET_SCORE_THRESHOLD={DET_SCORE_THRESHOLD!r}",
        f"MIN_BOX_PX={MIN_BOX_PX!r}",
        f"CENTRE_NAME={CENTRE_NAME!r}",
    ]
    for name in JOINT_NAMES:
        lines.append(f"JOINT {name}={NLF_NAME_OF[name]!r}")
    return "\n".join(lines)


def mapping_version() -> str:
    """First 8 hex characters of the SHA-256 of the constants."""
    return hashlib.sha256(_mapping_text().encode("utf-8")).hexdigest()[:8]


# --------------------------------------------------------------------------------------------
# Pure function
# --------------------------------------------------------------------------------------------


def person_from_nlf(
    poses3d_mm: Any, poses2d_px: Any, bbox: Box, det_score: float, width: int, height: int
) -> Person:
    """One NLF person: arrays (19, 3) in millimetres and (19, 2) in pixels, COCO19_NAMES order.

    The 3D joints are turned into metres and view-aligned around the pelvis, so a person at the
    edge of the photo is judged against the line of sight to them. The model has no confidence:
    a joint gets 1.0 when its 2D position is inside the image and all its values are finite,
    else 0.0 (rule 3 of docs/joint-format.md).
    """
    p3 = np.asarray(poses3d_mm, dtype=np.float64)
    p2 = np.asarray(poses2d_px, dtype=np.float64)
    if p3.shape != (_NUM_NLF, 3) or p2.shape != (_NUM_NLF, 2):
        raise ValueError(f"expected arrays of shape (19, 3) and (19, 2), got {p3.shape}, {p2.shape}")
    metres = p3 / 1000.0
    centre = metres[COCO19_NAMES.index(CENTRE_NAME)]
    if not np.all(np.isfinite(centre)):
        raise ValueError("the pelvis is not finite")
    aligned = view_align(metres, centre)  # raises ValueError when the pelvis is not in front
    pick = [COCO19_NAMES.index(NLF_NAME_OF[name]) for name in JOINT_NAMES]
    j3 = aligned[pick].astype(np.float32)
    j2 = p2[pick]
    inside = (j2[:, 0] >= 0) & (j2[:, 0] < width) & (j2[:, 1] >= 0) & (j2[:, 1] < height)
    finite = np.isfinite(p3[pick]).all(axis=1) & np.isfinite(j2).all(axis=1)
    conf = np.where(inside & finite, 1.0, 0.0).astype(np.float32)
    person = Person(
        joints3d=j3,
        conf=conf,
        joints2d=j2.astype(np.float32),
        bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
        det_score=float(det_score),
    )
    validate_person(person)
    return person


# --------------------------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------------------------


# The parts of the model file that `estimate_poses_batched` and `detect_poses_batched` never read
# once the weights for our joints are made: the SMPL body models, their fitters and flipped weights
# (for `*_parametric_*` and `*_smpl_*` calls only), and the network that made the weights.
_UNUSED_PARTS = ("body_models.", "fitters.", "parametric_", "crop_model.heatmap_head.weight_field.")


def _free_unused(model: Any) -> int:
    """Let go of the card memory of the parts this adapter never uses. Returns the bytes freed."""
    freed = 0
    for tensors in (model.named_parameters(), model.named_buffers()):
        for name, tensor in list(tensors):
            if name.startswith(_UNUSED_PARTS):
                freed += tensor.numel() * tensor.element_size()
                tensor.data = tensor.data.new_empty(0)
    return freed


class NlfEngine:
    """NLF-L (TorchScript) with its own person detector, on one CUDA card."""

    has_joint_conf = False

    def __init__(self, num_aug: int = 1, model: str | Path | None = None) -> None:
        if isinstance(num_aug, bool) or not isinstance(num_aug, int) or num_aug < 1:
            raise ValueError(f"num_aug must be an int of at least 1, got {num_aug!r}")
        self.num_aug = num_aug
        self.model_path = Path(model) if model is not None else _default_models_root() / MODEL_REL
        self.engine_id = (
            "nlf-l-2f9e3778"
            + ("" if num_aug == 1 else f"-aug{num_aug}")
            + "/builtin-detector/map-"
            + mapping_version()
        )
        # For a later calibration of the uncertainty; nothing in the app reads it yet. After each
        # analyse(): one float32 (17,) array per returned person, the model's raw uncertainty of
        # the 17 shared-format joints, in the same order as the returned people.
        self.last_uncertainties: list[np.ndarray] = []
        self._model: Any = None
        self._weights: Any = None
        self._device: Any = None

    # -- lifecycle -------------------------------------------------------------------------

    def load(self, device: str) -> None:
        """Load the model onto the card `device` names. After any failed load the engine is unloaded."""
        self.unload()
        path = self.model_path
        if not path.is_file():
            raise FileNotFoundError(f"model file not found: {path}")
        actual = path.stat().st_size
        if actual != MODEL_SIZE:
            raise ValueError(f"model file {path} has {actual} bytes, expected {MODEL_SIZE}")
        card = gpu.handed_card(device)
        if card is None or card.free_mib < MIN_FREE_MIB:  # too little a moment ago: look again
            card = gpu.find_card(device)  # "cpu" raises GpuError: this model runs only on CUDA
        if card.free_mib < MIN_FREE_MIB:
            raise gpu.NotEnoughVram(
                f"{card.name!r} has {card.free_mib} MiB free, but the NLF model needs at least "
                f"{MIN_FREE_MIB} MiB",
                card_name=card.name, free_mib=card.free_mib, need_mib=MIN_FREE_MIB,
            )
        digest = _sha256_file(path)
        if digest != MODEL_SHA256:
            raise ValueError(f"model file {path} has SHA-256 {digest}, expected {MODEL_SHA256}")
        gpu.use_only(card)
        model = weights = canon = idx = None
        try:
            import torch  # noqa: PLC0415
            import torchvision  # noqa: F401, PLC0415  (must come before torch.jit.load)

            model = torch.jit.load(str(path), map_location="cuda:0").eval()
            names = list(model.per_skeleton_joint_names[SKELETON])
            if names != list(COCO19_NAMES):
                raise RuntimeError(
                    f"the model's {SKELETON} joints are {names}, expected {list(COCO19_NAMES)}: "
                    "this is not the file the adapter was written for"
                )
            with torch.inference_mode(), torch.device("cuda"):
                canon = model.crop_model.canonical_locs()
                idx = torch.as_tensor(model.per_skeleton_indices[SKELETON]).long().to(canon.device)
                weights = model.get_weights_for_canonical_points(canon[idx])
            _free_unused(model)
            gc.collect()
            torch.cuda.empty_cache()
            self._attach(model, weights, torch.device("cuda:0"))
            noise = np.random.default_rng(0).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
            warm_box: Box = (160.0, 120.0, 480.0, 360.0)
            for _ in range(WARMUP_CALLS):
                self._estimate_raw(noise, [warm_box])  # results are thrown away
            self._give_back()
        except BaseException:
            model = weights = canon = idx = None  # so the cache can really be emptied
            self.unload()
            raise

    def _attach(self, model: Any, weights: Any, device: Any) -> None:
        """Store the model, its weights and its device. Tests attach a stand-in on the CPU."""
        self._model = model
        self._weights = weights
        self._device = device

    def unload(self) -> None:
        self._model = None
        self._weights = None
        self._device = None
        torch = sys.modules.get("torch")  # never imports torch itself
        if torch is not None and torch.cuda.is_initialized():
            gc.collect()
            torch.cuda.empty_cache()

    # -- model calls -----------------------------------------------------------------------

    def _frame(self, img: np.ndarray) -> Any:
        import torch  # noqa: PLC0415

        if not img.flags.writeable:
            img = img.copy()  # torch.from_numpy warns about read-only arrays
        return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self._device)

    def _estimate_raw(self, img: np.ndarray, boxes: Sequence[Box]) -> Any:
        import torch  # noqa: PLC0415

        rows = [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]
        frame = self._frame(img)
        box_t = torch.tensor(rows, dtype=torch.float32, device=self._device)
        with torch.inference_mode(), torch.device(self._device.type):
            return self._model.estimate_poses_batched(
                frame, [box_t], self._weights,
                default_fov_degrees=FOV_DEGREES, num_aug=self.num_aug,
            )

    def _detect_raw(self, img: np.ndarray) -> Any:
        import torch  # noqa: PLC0415

        frame = self._frame(img)
        with torch.inference_mode(), torch.device(self._device.type):
            return self._model.detect_poses_batched(
                frame, self._weights,
                default_fov_degrees=FOV_DEGREES, num_aug=self.num_aug,
                detector_threshold=DET_SCORE_THRESHOLD,
            )

    @staticmethod
    def _numpy(value: Any) -> np.ndarray:
        import torch  # noqa: PLC0415

        return torch.as_tensor(value).detach().cpu().numpy().astype(np.float64)

    # -- analysis --------------------------------------------------------------------------

    def analyse(self, image_rgb: np.ndarray, boxes: Sequence[Box] | None = None) -> list[Person]:
        people = self._analyse(image_rgb, boxes)
        self._give_back()
        return people

    def _give_back(self) -> None:
        """Hand the card memory that PyTorch keeps for the next call back to the other programs: about
        half a gigabyte, for as long as the model waits. It costs the next call under a millisecond."""
        if self._device.type == "cuda":
            import torch  # noqa: PLC0415

            torch.cuda.empty_cache()

    def _analyse(self, image_rgb: np.ndarray, boxes: Sequence[Box] | None) -> list[Person]:
        if self._model is None or self._weights is None:
            raise RuntimeError("NlfEngine.analyse called before load()")
        img = np.ascontiguousarray(image_rgb)
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError("image_rgb must be a uint8 array of shape (H, W, 3)")
        height, width = img.shape[:2]
        self.last_uncertainties = []
        if boxes is not None and len(boxes) == 0:
            return []
        if boxes is not None:
            given = [_checked_box(b) for b in boxes]
            out = self._estimate_raw(img, given)
            found: list[Any] = [(b, 1.0) for b in given]
        else:
            out = self._detect_raw(img)
            rows = self._numpy(out["boxes"][0]).reshape(-1, 5)
            if len(rows) == 0:
                return []  # nobody found; the shapes of the empty pose arrays are not relied on
            found = []
            for row in rows:
                x, y, w, h, score = (float(v) for v in row)
                x0, x1 = min(max(x, 0.0), width), min(max(x + w, 0.0), width)
                y0, y1 = min(max(y, 0.0), height), min(max(y + h, 0.0), height)
                ok = all(math.isfinite(v) for v in (x0, y0, x1, y1, score))
                if ok and x1 - x0 >= MIN_BOX_PX and y1 - y0 >= MIN_BOX_PX:
                    found.append(((x0, y0, x1, y1), min(max(score, 0.0), 1.0)))
                else:
                    found.append(None)
        p3 = self._numpy(out["poses3d"][0])
        p2 = self._numpy(out["poses2d"][0])
        unc = self._numpy(out["uncertainties"][0])
        count = len(found)
        if p3.shape != (count, _NUM_NLF, 3) or p2.shape != (count, _NUM_NLF, 2) or (
            unc.shape != (count, _NUM_NLF)
        ):
            raise RuntimeError(
                f"the model returned arrays of shape {p3.shape}, {p2.shape}, {unc.shape} for "
                f"{count} people; expected ({count}, 19, 3), ({count}, 19, 2), ({count}, 19)"
            )
        pick = [COCO19_NAMES.index(NLF_NAME_OF[name]) for name in JOINT_NAMES]
        people: list[Person] = []
        uncertainties: list[np.ndarray] = []
        for i, item in enumerate(found):
            if item is None:  # the model's own detector found a box that is too small
                continue
            box, det_score = item
            people.append(person_from_nlf(p3[i], p2[i], box, det_score, width, height))
            uncertainties.append(unc[i][pick].astype(np.float32))
        self.last_uncertainties = uncertainties
        return people


def _checked_box(b: Sequence[float]) -> Box:
    values = tuple(float(v) for v in b)
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"a box must be four finite numbers, got {b!r}")
    x0, y0, x1, y1 = values
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"a box must have x1 > x0 and y1 > y0, got {b!r}")
    return (x0, y0, x1, y1)
