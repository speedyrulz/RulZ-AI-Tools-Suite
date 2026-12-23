"""NLF adapter on a real GPU. Skipped unless it is switched on; run it by hand, with -s:

    POSEMATCH_GPU_TESTS=1 POSEMATCH_GPU_DEVICE="RTX 4060 Ti" python -m pytest tests/test_nlf_gpu.py -s

The whole file makes exactly one call of the model's own detector (test 1) and about eight
box-fed calls; the first call of each kind takes 5 to 15 seconds.
"""

import json
import os
import time
from pathlib import Path

import pytest

# Before torch or posematch.engine.nlf is imported: nothing here may touch a card by accident.
if os.environ.get("POSEMATCH_GPU_TESTS") != "1":
    pytest.skip("set POSEMATCH_GPU_TESTS=1 to run the GPU tests", allow_module_level=True)
if not os.environ.get("POSEMATCH_GPU_DEVICE"):
    pytest.skip("set POSEMATCH_GPU_DEVICE to a card name", allow_module_level=True)

_REPO = Path(__file__).resolve().parent.parent
_MODELS = Path(os.environ.get("POSEMATCH_MODELS_DIR") or _REPO / "models")
if not (_MODELS / "nlf" / "nlf_l_multi_0.3.2.patch6.torchscript").is_file():
    pytest.skip("the NLF model file is missing", allow_module_level=True)

import numpy as np  # noqa: E402

from posematch.contract import JOINT_INDEX, check_handedness, validate_person  # noqa: E402
from posematch.engine.nlf import NlfEngine  # noqa: E402
from posematch.engine.prominence import sort_by_prominence  # noqa: E402
from posematch.imageio import load_image  # noqa: E402
from posematch.scoring import facing_of, score_pair  # noqa: E402

pytestmark = [pytest.mark.engine, pytest.mark.gpu]

PHOTOS = _REPO / "testdata" / "public"
RUN1 = _REPO / "_local" / "nlf-gpu" / "run1.json"
FIT = "a-day-of-staying-fit.jpg"


def _photo(name: str) -> np.ndarray:
    path = PHOTOS / name
    if not path.is_file():
        pytest.skip(f"photo {name} is missing")
    return np.ascontiguousarray(load_image(path))


def _timed(label: str, engine, img, boxes):
    t0 = time.perf_counter()
    people = engine.analyse(img, boxes)
    print(f"\n[nlf-gpu] {label}: {time.perf_counter() - t0:.3f} s, {len(people)} people")
    return people


@pytest.fixture(scope="module")
def engine():
    import torch

    t_all = time.perf_counter()
    e = NlfEngine()
    t_load = time.perf_counter()
    e.load(os.environ["POSEMATCH_GPU_DEVICE"])
    load_s = time.perf_counter() - t_load
    yield e
    e.unload()
    print(
        f"\n[nlf-gpu] load() took {load_s:.1f} s; load to unload took "
        f"{time.perf_counter() - t_all:.1f} s"
    )
    held = torch.cuda.memory_allocated() / (1 << 20)
    assert held < 50, f"{held:.1f} MiB still allocated after unload()"


@pytest.fixture(scope="module")
def photo():
    return _photo(FIT)


@pytest.fixture(scope="module")
def detected(engine, photo):
    """The one own-detector call of this file."""
    return _timed("own detector", engine, photo, None)


@pytest.fixture(scope="module")
def top(detected, photo):
    assert detected, "the own detector found nobody"
    return sort_by_prominence(detected, photo.shape[1], photo.shape[0])[0]


@pytest.fixture(scope="module")
def boxed(engine, photo, top):
    """The same photo with the detected person's box; also keeps the uncertainties."""
    people = _timed("box-fed", engine, photo, [top.bbox])
    return people, [u.copy() for u in engine.last_uncertainties]


def test_1_own_detector(detected, top):
    assert len(detected) >= 1
    validate_person(top)
    assert check_handedness(top)
    assert top.det_score > 0.5
    assert -15.0 <= facing_of(top).yaw_deg <= 15.0
    knee = top.joints3d[JOINT_INDEX["left_knee"], 2]
    hip = top.joints3d[JOINT_INDEX["left_hip"], 2]
    assert -0.55 <= float(knee - hip) <= -0.25


def test_2_given_box_matches_own_detector(boxed, top):
    people, _ = boxed
    assert len(people) == 1
    p = people[0]
    assert p.bbox == top.bbox and p.det_score == 1.0
    height = top.bbox[3] - top.bbox[1]
    dist = np.linalg.norm(p.joints2d.astype(np.float64) - top.joints2d, axis=1)
    assert float(dist.max()) <= 0.05 * height


def test_3_empty_boxes(engine, photo):
    assert engine.analyse(photo, []) == []


def test_4_flipped_photo_is_the_mirror(engine, photo, boxed):
    p = boxed[0][0]
    h, w = photo.shape[:2]
    x0, y0, x1, y1 = p.bbox
    flipped = np.ascontiguousarray(photo[:, ::-1])
    (q,) = _timed("box-fed flipped", engine, flipped, [(w - x1, y0, w - x0, y1)])
    assert abs(facing_of(p).yaw_deg + facing_of(q).yaw_deg) < 5.0
    result = score_pair(p, q)
    assert result.total >= 90 and result.mirrored is True


def test_5_in_flight_photo(engine):
    name = "dawn-burrell-in-flight.jpg"
    if not RUN1.is_file():
        pytest.skip("_local/nlf-gpu/run1.json is missing")
    box = json.loads(RUN1.read_text(encoding="utf-8"))["images"][name]["box_xyxy"]
    img = _photo(name)
    (p,) = _timed("box-fed in flight", engine, img, [tuple(box)])
    yaw = facing_of(p).yaw_deg
    print(f"[nlf-gpu] {name}: yaw {yaw:.1f} degrees")
    assert 60.0 <= yaw <= 110.0


def test_6_box_fed_calls_are_fast(engine, photo, top):
    for i in range(3):
        t0 = time.perf_counter()
        engine.analyse(photo, [top.bbox])
        seconds = time.perf_counter() - t0
        print(f"\n[nlf-gpu] repeat {i + 1}: {seconds:.3f} s")
        assert seconds < 1.0


def test_7_last_uncertainties(boxed):
    _, unc = boxed
    assert len(unc) == 1 and unc[0].shape == (17,) and unc[0].dtype == np.float32


def test_the_card_memory_kept_between_images_is_the_model_and_little_more(engine):
    import torch

    big = np.random.default_rng(0).integers(0, 256, (6720, 4480, 3), dtype=np.uint8)
    assert len(engine.analyse(big, [(400.0, 300.0, 4000.0, 6500.0)])) == 1
    held, kept = torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20
    print(f"\n[nlf-gpu] between images: {held:.0f} MiB in use, {kept:.0f} MiB kept")
    assert kept - held < 150


def test_freeing_the_unused_parts_saves_memory_and_changes_no_number(monkeypatch):
    """The model loaded as it is and with its unused parts freed (0.3.7), on the same pictures. Loads
    it twice: about a minute. Runs last: the engine of the tests above is loaded beside it."""
    import torch

    from posematch.engine import nlf

    rng = np.random.default_rng(0)
    big = rng.integers(0, 256, (6720, 4480, 3), dtype=np.uint8)  # the size of the largest photo in the notes
    photo = PHOTOS / FIT
    pictures = [(big, [(400.0, 300.0, 4000.0, 6500.0)]), (big[:1200, :1600], None)]
    if photo.is_file():
        pictures.append((_photo(FIT), None))

    def result(engine, img, boxes):
        people = engine.analyse(img, boxes)
        return [(p.joints3d.tobytes(), p.joints2d.tobytes(), p.bbox, p.det_score) for p in people], [
            u.tobytes() for u in engine.last_uncertainties
        ]

    def measure(free):
        with monkeypatch.context() as patch:
            if not free:
                patch.setattr(nlf, "_free_unused", lambda _model: 0)
            before = torch.cuda.memory_allocated()
            engine = NlfEngine()
            engine.load(os.environ["POSEMATCH_GPU_DEVICE"])
            try:
                held = torch.cuda.memory_allocated() - before
                found = [result(engine, img, boxes) for img, boxes in pictures * 2]  # twice: warm as well
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                found += [result(engine, img, boxes) for img, boxes in pictures]
                peak = torch.cuda.max_memory_allocated() - before, torch.cuda.max_memory_reserved()
            finally:
                engine.unload()
        return held, *peak, found

    was, now = measure(False), measure(True)
    for label, a, b in zip(("held after load", "peak in use", "peak reserved (whole process)"), was, now):
        print(f"\n[nlf-gpu] {label}: {a / 2**20:.0f} MiB -> {b / 2**20:.0f} MiB")
    assert was[0] - now[0] > 150 * 2**20
    assert now[1] < was[1]
    assert now[3] == was[3]
