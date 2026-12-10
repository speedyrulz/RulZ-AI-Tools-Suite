"""RTMW3D-x adapter: the parts that need no model file (decoding, scale, ids, load checks)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from posematch.contract import CONF_THRESHOLD, JOINT_INDEX, JOINT_NAMES, NUM_JOINTS, SWAP_INDEX
from posematch.engine import rtmw3d as R
from posematch.engine.registry import create_engine


# --------------------------------------------------------------------------------------------
# decode_simcc
# --------------------------------------------------------------------------------------------


def _tables(k: int = 17, peaks_x=None, peaks_y=None, peaks_z=None, vx=0.9, vy=0.8):
    sx = np.zeros((k, 576))
    sy = np.zeros((k, 768))
    sz = np.zeros((k, 576))
    for i in range(k):
        sx[i, (peaks_x or [0] * k)[i]] = vx
        sy[i, (peaks_y or [0] * k)[i]] = vy
        sz[i, (peaks_z or [0] * k)[i]] = 1.0
    return sx, sy, sz


def test_decode_z_range_and_halving():
    bx = list(range(10, 10 + 17))
    by = list(range(100, 100 + 17))
    bz = [288] * 17
    bz[0] = 0
    bz[1] = 576 - 1
    sx, sy, sz = _tables(peaks_x=bx, peaks_y=by, peaks_z=bz)
    xy, z, score = R.decode_simcc(sx, sy, sz)
    assert xy.shape == (17, 2) and z.shape == (17,) and score.shape == (17,)
    assert xy[3, 0] == pytest.approx(bx[3] / 2) and xy[3, 1] == pytest.approx(by[3] / 2)
    assert z[5] == pytest.approx(0.0)  # bin 288 = 144 units = the middle of the hips
    assert z[0] == pytest.approx(-2.1744869)
    assert z[1] == pytest.approx((287.5 / 144 - 1) * 2.1744869)
    assert np.allclose(score, 0.8)  # the lower of the x peak (0.9) and the y peak (0.8)


def test_decode_score_is_lower_peak_and_uses_first_17():
    sx, sy, sz = _tables(k=133, vx=0.5, vy=0.95)
    xy, z, score = R.decode_simcc(sx, sy, sz)
    assert xy.shape == (17, 2)
    assert np.allclose(score, 0.5)
    with pytest.raises(ValueError):
        R.decode_simcc(*_tables(k=10))


# --------------------------------------------------------------------------------------------
# merge_flipped
# --------------------------------------------------------------------------------------------


def test_merge_flipped_matches_plain_decode():
    rng = np.random.default_rng(3)
    bx = rng.integers(20, 550, 17).tolist()
    by = rng.integers(20, 740, 17).tolist()
    bz = rng.integers(20, 550, 17).tolist()
    sx, sy, sz = _tables(peaks_x=bx, peaks_y=by, peaks_z=bz)
    # the tables the model gives for the mirrored crop: x reversed, left and right swapped
    mx = sx[SWAP_INDEX][:, ::-1]
    my = sy[SWAP_INDEX]
    mz = sz[SWAP_INDEX]
    merged = R.merge_flipped((sx, sy, sz), (mx, my, mz))
    xy0, z0, s0 = R.decode_simcc(sx, sy, sz)
    xy1, z1, s1 = R.decode_simcc(*merged)
    assert np.abs(xy1 - xy0).max() <= 0.5 + 1e-9  # within one bin
    assert np.abs(z1 - z0).max() <= 0.5 / 144 * 2.1744869 + 1e-9
    # without the swap the merge would be wrong, so the test really exercises it
    wrong = R.merge_flipped((sx, sy, sz), (sx[:, ::-1], sy, sz))
    xyw, _, _ = R.decode_simcc(*wrong)
    assert np.abs(xyw - xy0).max() > 1.0


# --------------------------------------------------------------------------------------------
# map_confidence
# --------------------------------------------------------------------------------------------


def test_map_confidence():
    assert R.map_confidence(0.0) == 0.0
    assert R.map_confidence(R.VISIBLE_SCORE) == pytest.approx(CONF_THRESHOLD, abs=1e-12)
    assert R.map_confidence(1.0) == pytest.approx(1.0)
    assert R.map_confidence(1.2) == 1.0
    assert R.map_confidence(-0.3) == 0.0
    s = np.linspace(-0.5, 1.5, 201)
    c = R.map_confidence(s)
    assert np.all(np.diff(c) >= 0) and c.min() >= 0 and c.max() <= 1
    assert R.map_confidence(0.2) == pytest.approx(CONF_THRESHOLD / 2)


# --------------------------------------------------------------------------------------------
# estimate_scale
# --------------------------------------------------------------------------------------------


def _skeleton() -> np.ndarray:
    """A 3D skeleton in metres whose bone lengths equal the table."""
    j = np.zeros((NUM_JOINTS, 3))

    def put(name, xyz):
        j[JOINT_INDEX[name]] = xyz

    torso_dy = math.sqrt(0.50**2 - 0.05**2)  # shoulder x +-0.18, hip x +-0.13
    for side, sx in (("left", 1.0), ("right", -1.0)):
        sh = np.array([0.18 * sx, -torso_dy, 0.0])
        hip = np.array([0.13 * sx, 0.0, 0.0])
        d_arm = np.array([0.5 * sx, math.cos(math.radians(30)), 0.0])
        d_arm /= np.linalg.norm(d_arm)
        elbow = sh + 0.28 * d_arm
        wrist = elbow + 0.25 * np.array([0.0, 1.0, 0.0])
        knee = hip + np.array([0.0, 0.44, 0.0])
        ankle = knee + np.array([0.0, 0.43, 0.0])
        for part, p in (("shoulder", sh), ("hip", hip), ("elbow", elbow), ("wrist", wrist),
                        ("knee", knee), ("ankle", ankle)):
            put(f"{side}_{part}", p)
    put("nose", (0.0, -torso_dy - 0.2, -0.08))
    return j


def _project(j3: np.ndarray, mpp: float, yaw_deg: float = 0.0):
    th = math.radians(yaw_deg)
    c, s = math.cos(th), math.sin(th)
    x = j3[:, 0] * c + j3[:, 2] * s
    z = -j3[:, 0] * s + j3[:, 2] * c
    j2 = np.stack([x / mpp + 300.0, j3[:, 1] / mpp + 400.0], axis=1)
    return j2, z


def _bbox(j2):
    return (float(j2[:, 0].min()), float(j2[:, 1].min()), float(j2[:, 0].max()), float(j2[:, 1].max()))


@pytest.mark.parametrize("yaw", [0.0, 40.0])
def test_estimate_scale_recovers_known_scale(yaw):
    mpp = 0.0021
    j2, z = _project(_skeleton(), mpp, yaw)
    vis = np.ones(NUM_JOINTS, dtype=bool)
    s, n = R.estimate_scale(j2, z, vis, _bbox(j2))
    assert s == pytest.approx(mpp, rel=0.01)
    assert n >= 8


def test_estimate_scale_survives_one_bad_depth():
    mpp = 0.0021
    j2, z = _project(_skeleton(), mpp, 20.0)
    z = z.copy()
    z[JOINT_INDEX["left_wrist"]] += 0.9  # larger than the forearm's table length
    vis = np.ones(NUM_JOINTS, dtype=bool)
    s, n = R.estimate_scale(j2, z, vis, _bbox(j2))
    assert s == pytest.approx(mpp, rel=0.01)
    assert n == len(R.SCALE_BONES) - 1


def test_estimate_scale_fallback_and_floor():
    j2 = np.zeros((NUM_JOINTS, 2))
    z = np.zeros(NUM_JOINTS)
    none = np.zeros(NUM_JOINTS, dtype=bool)
    s, n = R.estimate_scale(j2, z, none, (0.0, 0.0, 100.0, 300.0))
    assert n == 0 and math.isfinite(s) and s > 0
    assert s == pytest.approx(R.FALLBACK_BODY_HEIGHT_M / 300.0)
    # a degenerate box still gives a finite positive number
    s, _ = R.estimate_scale(j2, z, none, (0.0, 0.0, 0.0, 0.0))
    assert math.isfinite(s) and s > 0

    # only the shoulders, and their depth difference is larger than the bone: the floor rule
    vis = np.zeros(NUM_JOINTS, dtype=bool)
    vis[[JOINT_INDEX["left_shoulder"], JOINT_INDEX["right_shoulder"]]] = True
    j2 = np.zeros((NUM_JOINTS, 2))
    j2[JOINT_INDEX["left_shoulder"]] = (0.0, 0.0)
    j2[JOINT_INDEX["right_shoulder"]] = (100.0, 0.0)
    z = np.zeros(NUM_JOINTS)
    z[JOINT_INDEX["left_shoulder"]] = 1.0
    s, n = R.estimate_scale(j2, z, vis, (0.0, 0.0, 200.0, 400.0))
    assert n == 1
    assert s == pytest.approx(R.FLOOR_SHARE * 0.36 / 100.0)


def test_estimate_scale_ignores_short_bones():
    vis = np.zeros(NUM_JOINTS, dtype=bool)
    for name in ("left_shoulder", "right_shoulder", "left_hip"):
        vis[JOINT_INDEX[name]] = True
    j2 = np.zeros((NUM_JOINTS, 2))
    j2[JOINT_INDEX["left_shoulder"]] = (0.0, 0.0)
    j2[JOINT_INDEX["right_shoulder"]] = (10.0, 0.0)  # shoulder width 10 px < 0.03 * 1000
    j2[JOINT_INDEX["left_hip"]] = (0.0, 100.0)
    s, n = R.estimate_scale(j2, np.zeros(NUM_JOINTS), vis, (0.0, 0.0, 300.0, 1000.0))
    assert n == 1
    assert s == pytest.approx(0.50 / 100.0)


# --------------------------------------------------------------------------------------------
# engine_id, load checks, registry
# --------------------------------------------------------------------------------------------


def test_engine_id_before_load_and_sensitive_to_constants(monkeypatch):
    plain, flip = R.Rtmw3dEngine(), R.Rtmw3dEngine(flip=True)
    assert plain.engine_id != flip.engine_id
    assert plain.engine_id.startswith("rtmw3d-x-b0a0eab7/yolox-m-humanart-c2c7a14a/map-")
    assert flip.engine_id.startswith("rtmw3d-x-b0a0eab7-flip/")
    assert len(plain.engine_id.rsplit("map-", 1)[1]) == 8
    assert plain.bone_table is R.SCALE_BONES and plain.has_joint_conf is True
    assert R.Rtmw3dEngine().engine_id == plain.engine_id  # stable
    monkeypatch.setattr(R, "DECODE_VERSION", R.DECODE_VERSION + 1)
    assert R.Rtmw3dEngine().engine_id != plain.engine_id
    monkeypatch.undo()
    monkeypatch.setattr(R, "Z_RANGE", 2.0)
    assert R.Rtmw3dEngine().engine_id != plain.engine_id
    monkeypatch.undo()
    changed = dict(R.SCALE_BONES)
    changed["hip_width"] = ("left_hip", "right_hip", 0.27)
    monkeypatch.setattr(R, "SCALE_BONES", changed)
    assert R.Rtmw3dEngine().engine_id != plain.engine_id


def test_load_rejects_non_cpu():
    with pytest.raises(ValueError, match="cpu"):
        R.Rtmw3dEngine().load("cuda:0")


def test_load_missing_file_never_downloads(tmp_path, monkeypatch):
    try:
        import rtmlib.tools.base as base
    except ImportError:
        base = None
    if base is not None:
        def boom(*a, **k):
            raise AssertionError("rtmlib tried to download a model")

        monkeypatch.setattr(base, "download_checkpoint", boom)
    missing = tmp_path / "nope.onnx"
    with pytest.raises(FileNotFoundError, match="nope.onnx"):
        R.Rtmw3dEngine(pose_model=missing, det_model=missing).load("cpu")
    # a file of the wrong size is refused as well
    pose = tmp_path / "pose.onnx"
    pose.write_bytes(b"short")
    with pytest.raises(ValueError):  # wrong size
        R.Rtmw3dEngine(pose_model=pose, det_model=pose).load("cpu")


def test_load_checks_sha256(tmp_path, monkeypatch):
    import hashlib

    try:
        import rtmlib.tools.base as base
    except ImportError:
        base = None
    if base is not None:
        def boom(*a, **k):
            raise AssertionError("rtmlib tried to download a model")

        monkeypatch.setattr(base, "download_checkpoint", boom)
    a = tmp_path / "a.onnx"
    b = tmp_path / "b.onnx"
    a.write_bytes(b"aaaa")
    b.write_bytes(b"bbbb")
    monkeypatch.setattr(R, "POSE_MODEL_SIZE", 4)
    monkeypatch.setattr(R, "DET_MODEL_SIZE", 4)
    monkeypatch.setattr(R, "POSE_MODEL_SHA256", hashlib.sha256(b"aaaa").hexdigest())
    # first file matches, second has the right size but other content: the error names it
    monkeypatch.setattr(R, "DET_MODEL_SHA256", hashlib.sha256(b"zzzz").hexdigest())
    with pytest.raises(ValueError, match="b.onnx"):
        R.Rtmw3dEngine(pose_model=a, det_model=b).load("cpu")
    # right size, different content in the first file
    with pytest.raises(ValueError, match="b.onnx"):
        R.Rtmw3dEngine(pose_model=b, det_model=a).load("cpu")


def test_engine_id_changes_with_hash_constants(monkeypatch):
    base_id = R.Rtmw3dEngine().engine_id
    monkeypatch.setattr(R, "POSE_MODEL_SHA256", "0" * 64)
    assert R.Rtmw3dEngine().engine_id != base_id
    monkeypatch.undo()
    monkeypatch.setattr(R, "DET_MODEL_SHA256", "0" * 64)
    assert R.Rtmw3dEngine().engine_id != base_id


def test_analyse_before_load_and_unload_twice():
    e = R.Rtmw3dEngine()
    with pytest.raises(RuntimeError):
        e.analyse(np.zeros((32, 32, 3), np.uint8))
    e.unload()
    e.unload()
    with pytest.raises(RuntimeError):
        e.analyse(np.zeros((32, 32, 3), np.uint8), boxes=[])


def test_registry_creates_both_engines_unloaded():
    plain = create_engine("rtmw3d-x")
    flip = create_engine("rtmw3d-x-flip")
    assert isinstance(plain, R.Rtmw3dEngine) and not plain.flip
    assert isinstance(flip, R.Rtmw3dEngine) and flip.flip
    assert plain.engine_id != flip.engine_id
    assert tuple(JOINT_NAMES)  # the contract is importable here
