"""RTMW3D-x adapter with the real model files, on CPU only. Skipped when anything is missing."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rtmlib")
skdata = pytest.importorskip("skimage.data")

from posematch.contract import (  # noqa: E402
    CONF_THRESHOLD,
    JOINT_INDEX,
    SWAP_INDEX,
    check_handedness,
    validate_person,
)
from posematch.engine import rtmw3d as R  # noqa: E402
from posematch.engine.prominence import sort_by_prominence  # noqa: E402
from posematch.scoring import facing_of, score_pair  # noqa: E402

pytestmark = pytest.mark.engine

_probe = R.Rtmw3dEngine()
if not (_probe.pose_path.is_file() and _probe.det_path.is_file()):
    pytest.skip("RTMW3D-x model files are missing", allow_module_level=True)

J = JOINT_INDEX


@pytest.fixture(scope="module")
def plain():
    e = R.Rtmw3dEngine(flip=False)
    e.load("cpu")
    yield e
    e.unload()


@pytest.fixture(scope="module")
def flip():
    e = R.Rtmw3dEngine(flip=True)
    e.load("cpu")
    yield e
    e.unload()


@pytest.fixture(scope="module")
def astronaut():
    return np.ascontiguousarray(skdata.astronaut())


@pytest.fixture(scope="module")
def camera():
    return np.ascontiguousarray(np.stack([skdata.camera()] * 3, axis=-1))


def _main(people, img):
    return sort_by_prominence(people, img.shape[1], img.shape[0])[0]


@pytest.fixture(scope="module")
def astro_plain(plain, astronaut):
    return plain.analyse(astronaut)


@pytest.fixture(scope="module")
def astro_flip(flip, astronaut):
    return flip.analyse(astronaut)


def test_astronaut_main_person(astro_plain, astronaut):
    assert len(astro_plain) >= 1
    p = _main(astro_plain, astronaut)
    validate_person(p)
    assert check_handedness(p)
    assert p.joints2d[J["left_shoulder"], 0] > p.joints2d[J["right_shoulder"], 0]
    assert p.joints3d[J["left_shoulder"], 0] > p.joints3d[J["right_shoulder"], 0]
    ears = (p.joints3d[J["left_ear"], 2] + p.joints3d[J["right_ear"], 2]) / 2
    assert p.joints3d[J["nose"], 2] < ears
    vis = p.visible()
    for name in ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
                 "right_shoulder", "left_elbow", "right_elbow"):
        assert vis[J[name]], name
    assert not vis[J["left_ankle"]] and not vis[J["right_ankle"]]


def test_empty_boxes_return_nothing(plain, astronaut):
    assert plain.analyse(astronaut, boxes=[]) == []


def test_uniform_grey_has_no_person(plain):
    grey = np.full((512, 512, 3), 128, np.uint8)
    assert plain.analyse(grey) == []


def test_given_boxes_are_used_in_order(plain, astronaut):
    boxes = [(16.0, 10.0, 371.0, 507.0), (100.0, 50.0, 300.0, 400.0)]
    people = plain.analyse(astronaut, boxes=boxes)
    assert len(people) == 2
    for p, b in zip(people, boxes):
        assert tuple(p.bbox) == b and p.det_score == 1.0
        validate_person(p)


def test_flip_agrees_with_plain(astro_plain, astro_flip, astronaut):
    a, b = _main(astro_plain, astronaut), _main(astro_flip, astronaut)
    m = a.visible() & b.visible()
    assert m.sum() >= 8
    diff = np.abs(a.joints2d - b.joints2d)[m].max()
    print("plain vs flip: largest 2D difference", diff, "px")
    # two independent estimates of the same joints; the plain one itself moves by up to 13 px
    # on a mirrored photo, so the tolerance is a little looser than a pure rounding error
    assert diff < 8.0


def test_flip_engine_on_mirrored_photo(flip, astro_flip, astronaut):
    mirrored = np.ascontiguousarray(astronaut[:, ::-1])
    a = _main(astro_flip, astronaut)
    b = _main(flip.analyse(mirrored), mirrored)
    j2 = b.joints2d[SWAP_INDEX].copy()
    j2[:, 0] = (astronaut.shape[1] - 1) - j2[:, 0]
    conf = b.conf[SWAP_INDEX]
    m = a.visible() & (conf >= CONF_THRESHOLD)
    assert m.sum() >= 8
    assert np.abs(a.joints2d - j2)[m].max() < 6.0
    z = b.joints3d[SWAP_INDEX, 2]
    depth_diff = float(np.abs(a.joints3d[:, 2] - z)[m].max())
    print("flip engine, photo vs mirror: largest depth difference", depth_diff, "m")
    # loose bound (measured 0.083 m); catches a wrong depth merge. Not asserted for the plain
    # engine, whose depth is known to be noisy (0.287 m).
    assert depth_diff < 0.25


def test_scoring_integration(astro_plain, astronaut):
    p = _main(astro_plain, astronaut)
    result = score_pair(p, p)
    assert result.status == "ok"
    assert result.total == pytest.approx(100.0, abs=1e-3)
    facing = facing_of(p)
    assert facing is not None
    print("facing", facing)


def test_grey_camera_photo(plain, camera):
    people = plain.analyse(camera)
    assert len(people) >= 1
    for p in people:
        validate_person(p)
