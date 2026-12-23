"""NLF adapter on the CPU: conversion, ids, box handling and load checks, with a stand-in model."""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from posematch import gpu  # noqa: E402
from posematch.contract import (  # noqa: E402
    JOINT_INDEX,
    JOINT_NAMES,
    check_handedness,
    facing_camera_person,
    validate_person,
)
from posematch.engine import nlf as N  # noqa: E402
from posematch.engine.registry import create_engine  # noqa: E402
from posematch.gpu import Card, GpuError  # noqa: E402
from posematch.scoring import facing_of  # noqa: E402

UUID_A = "GPU-00000000-0000-0000-0000-00000000000a"
UUID_B = "GPU-00000000-0000-0000-0000-00000000000b"
WIDTH, HEIGHT = 640, 480
F_PX = 500.0  # focal length of the made-up camera used for the 2D joints


# -- data helpers -------------------------------------------------------------------------


def skeleton_mm(shift_x: float = 0.0, z: float = 3.0) -> np.ndarray:
    """The facing-camera skeleton as 19 NLF joints in millimetres, pelvis at (shift_x, 0, z)."""
    j = facing_camera_person().joints3d.astype(np.float64)
    full = np.zeros((19, 3))
    for k, name in enumerate(JOINT_NAMES):
        full[N.COCO19_NAMES.index(N.NLF_NAME_OF[name])] = j[k]
    full[N.COCO19_NAMES.index("neck")] = (j[JOINT_INDEX["left_shoulder"]]
                                          + j[JOINT_INDEX["right_shoulder"]]) / 2
    full[N.COCO19_NAMES.index("pelv")] = (j[JOINT_INDEX["left_hip"]]
                                          + j[JOINT_INDEX["right_hip"]]) / 2
    full += np.array([shift_x, 0.0, z])
    return full * 1000.0


def project(mm: np.ndarray) -> np.ndarray:
    m = mm / 1000.0
    return np.stack([WIDTH / 2 + F_PX * m[:, 0] / m[:, 2], HEIGHT / 2 + F_PX * m[:, 1] / m[:, 2]],
                    axis=1)


class Stub:
    """A stand-in for the TorchScript model: records every call, returns what it was given."""

    def __init__(self, p3, p2, unc, boxes=None):
        self.out = {
            "poses3d": [torch.as_tensor(np.asarray(p3), dtype=torch.float32)],
            "poses2d": [torch.as_tensor(np.asarray(p2), dtype=torch.float32)],
            "uncertainties": [torch.as_tensor(np.asarray(unc), dtype=torch.float32)],
        }
        if boxes is not None:
            self.out["boxes"] = [torch.as_tensor(np.asarray(boxes), dtype=torch.float32)]
        self.calls: list[dict] = []

    def estimate_poses_batched(self, images, boxes, weights, default_fov_degrees=55.0, num_aug=5):
        self.calls.append({
            "kind": "estimate", "dtype": images.dtype, "shape": tuple(images.shape),
            "pixels": images.clone(), "boxes": [b.clone() for b in boxes],
            "fov": default_fov_degrees, "num_aug": num_aug,
        })
        return self.out

    def detect_poses_batched(self, images, weights, default_fov_degrees=55.0, num_aug=1,
                             detector_threshold=0.3):
        self.calls.append({
            "kind": "detect", "dtype": images.dtype, "shape": tuple(images.shape),
            "fov": default_fov_degrees, "num_aug": num_aug, "threshold": detector_threshold,
        })
        return self.out


def people_arrays(n: int):
    mm = skeleton_mm()
    p3 = np.stack([mm] * n)
    p2 = np.stack([project(mm)] * n)
    unc = np.stack([np.arange(19, dtype=np.float64) + 100.0 * i for i in range(n)])
    return p3, p2, unc


def engine_with(stub, num_aug: int = 1) -> N.NlfEngine:
    e = N.NlfEngine(num_aug=num_aug)
    e._attach(stub, {}, torch.device("cpu"))
    return e


def image() -> np.ndarray:
    return np.random.default_rng(1).integers(0, 256, size=(HEIGHT, WIDTH, 3), dtype=np.uint8)


# -- person_from_nlf ----------------------------------------------------------------------


def test_on_the_camera_axis_the_joints_are_unchanged_and_face_forward():
    mm = skeleton_mm()
    p = N.person_from_nlf(mm, project(mm), (0, 0, WIDTH, HEIGHT), 1.0, WIDTH, HEIGHT)
    expected = facing_camera_person().joints3d.astype(np.float64)
    assert p.joints3d.dtype == np.float32 and p.conf.dtype == np.float32
    assert p.joints3d.shape == (17, 3) and p.joints2d.shape == (17, 2)
    # compare joint-to-joint differences, so the common offset drops out
    got = p.joints3d.astype(np.float64)
    assert np.abs((got - got[0]) - (expected - expected[0])).max() < 1e-4
    assert check_handedness(p)
    assert abs(facing_of(p).yaw_deg) < 0.5
    assert np.all(p.conf == 1.0)


def test_a_person_one_metre_to_the_right_is_view_aligned():
    mm = skeleton_mm(shift_x=1.0)
    p = N.person_from_nlf(mm, project(mm), (0, 0, WIDTH, HEIGHT), 1.0, WIDTH, HEIGHT)
    assert facing_of(p).yaw_deg == pytest.approx(math.degrees(math.atan(1 / 3)), abs=0.5)
    assert check_handedness(p)
    # the view alignment is a rotation: bone lengths stay the same
    j = facing_camera_person().joints3d.astype(np.float64)
    a, b = JOINT_INDEX["left_shoulder"], JOINT_INDEX["right_shoulder"]
    assert np.linalg.norm(p.joints3d[a] - p.joints3d[b]) == pytest.approx(
        np.linalg.norm(j[a] - j[b]), abs=1e-4
    )


def test_every_joint_lands_at_its_own_index():
    mm = np.zeros((19, 3))
    for k in range(19):
        mm[k] = [10.0 * (k + 1), -7.0 * (k + 1), 3000.0 + 5.0 * k]
    pelv = N.COCO19_NAMES.index("pelv")
    mm[pelv] = [0.0, 0.0, 3000.0]  # on the axis: the alignment is the identity
    p2 = np.stack([np.arange(19) * 3.0 + 1, np.arange(19) * 2.0 + 1], axis=1)
    p = N.person_from_nlf(mm, p2, (0, 0, 100, 100), 0.5, WIDTH, HEIGHT)
    for name in JOINT_NAMES:
        k = N.COCO19_NAMES.index(N.NLF_NAME_OF[name])
        i = JOINT_INDEX[name]
        assert np.allclose(p.joints3d[i], mm[k] / 1000.0, atol=1e-5), name
        assert np.allclose(p.joints2d[i], p2[k]), name
    assert p.det_score == 0.5 and p.bbox == (0.0, 0.0, 100.0, 100.0)


def test_confidence_rules_and_non_finite_values():
    mm = skeleton_mm()
    p2 = project(mm)
    k_out, k_nan3, k_nan2 = (N.COCO19_NAMES.index(n) for n in ("lwri", "lkne", "rank"))
    p2[k_out] = [WIDTH + 5.0, 100.0]  # outside the image
    mm[k_nan3, 1] = np.nan
    p2[k_nan2, 0] = np.inf
    p = N.person_from_nlf(mm, p2, (0, 0, WIDTH, HEIGHT), 1.0, WIDTH, HEIGHT)
    validate_person(p)
    bad = {JOINT_INDEX["left_wrist"], JOINT_INDEX["left_knee"], JOINT_INDEX["right_ankle"]}
    for i in range(17):
        assert p.conf[i] == (0.0 if i in bad else 1.0)
    assert np.isnan(p.joints3d[JOINT_INDEX["left_knee"], 1])  # stored as it is
    assert np.isinf(p.joints2d[JOINT_INDEX["right_ankle"], 0])
    assert p.joints3d.dtype == np.float32 and p.joints2d.dtype == np.float32


def test_pixel_at_the_image_edge_rules():
    mm = skeleton_mm()
    p2 = project(mm)
    k = N.COCO19_NAMES.index("nose")
    p2[k] = [0.0, 0.0]
    assert N.person_from_nlf(mm, p2, (0, 0, 9, 9), 1.0, WIDTH, HEIGHT).conf[0] == 1.0
    p2[k] = [float(WIDTH), 5.0]  # x == width is outside
    assert N.person_from_nlf(mm, p2, (0, 0, 9, 9), 1.0, WIDTH, HEIGHT).conf[0] == 0.0


@pytest.mark.parametrize("pelvis", [[0.0, 0.0, 0.0], [0.0, 0.0, -2000.0],
                                    [np.nan, 0.0, 3000.0], [0.0, np.inf, 3000.0]])
def test_bad_pelvis_raises(pelvis):
    mm = skeleton_mm()
    mm[N.COCO19_NAMES.index("pelv")] = pelvis
    with pytest.raises(ValueError):
        N.person_from_nlf(mm, project(skeleton_mm()), (0, 0, 9, 9), 1.0, WIDTH, HEIGHT)


# -- mapping version and ids --------------------------------------------------------------


def test_mapping_version(monkeypatch):
    v = N.mapping_version()
    assert len(v) == 8 and int(v, 16) >= 0
    monkeypatch.setattr(N, "MIN_FREE_MIB", 1)
    monkeypatch.setattr(N, "WARMUP_CALLS", 9)
    assert N.mapping_version() == v
    monkeypatch.setattr(N, "FOV_DEGREES", 60.0)
    assert N.mapping_version() != v


def test_engine_id_before_load():
    v = N.mapping_version()
    assert N.NlfEngine().engine_id == f"nlf-l-2f9e3778/builtin-detector/map-{v}"
    assert N.NlfEngine(num_aug=5).engine_id == f"nlf-l-2f9e3778-aug5/builtin-detector/map-{v}"
    assert N.NlfEngine.has_joint_conf is False


@pytest.mark.parametrize("bad", [0, -1, 1.5, "5", True, None])
def test_num_aug_must_be_a_positive_int(bad):
    with pytest.raises(ValueError):
        N.NlfEngine(num_aug=bad)


def test_registry_engines_are_not_loaded_and_touch_nothing(monkeypatch):
    def no_hash(path):
        raise AssertionError("the model file must not be read")

    monkeypatch.setattr(N, "_sha256_file", no_hash)
    a, b = create_engine("nlf-l"), create_engine("nlf-l-aug5")
    assert a.engine_id.startswith("nlf-l-2f9e3778/") and b.engine_id.startswith("nlf-l-2f9e3778-aug5/")
    assert a._model is None and not torch.cuda.is_initialized()
    a.unload()  # before load(): fine


# -- analyse with the stand-in ------------------------------------------------------------


def test_analyse_before_load_raises():
    with pytest.raises(RuntimeError, match="before load"):
        N.NlfEngine().analyse(image())


@pytest.mark.parametrize("num_aug", [1, 5])
def test_given_boxes(num_aug):
    stub = Stub(*people_arrays(2))
    e = engine_with(stub, num_aug)
    img = image()
    boxes = [(10, 20, 110, 220), (200.5, 50, 300, 250.25)]
    people = e.analyse(img, boxes)
    assert len(people) == 2
    for person, box in zip(people, boxes):
        assert person.bbox == tuple(float(v) for v in box) and person.det_score == 1.0
        validate_person(person)
        assert check_handedness(person)
    (call,) = stub.calls
    assert call["kind"] == "estimate" and call["num_aug"] == num_aug and call["fov"] == 55.0
    assert call["dtype"] == torch.uint8 and call["shape"] == (1, 3, HEIGHT, WIDTH)
    assert np.array_equal(call["pixels"][0].permute(1, 2, 0).numpy(), img)
    (box_t,) = call["boxes"]
    assert box_t.dtype == torch.float32 and tuple(box_t.shape) == (2, 4)
    assert box_t.tolist() == [[10.0, 20.0, 100.0, 200.0], [200.5, 50.0, 99.5, 200.25]]


def test_empty_boxes_do_not_call_the_model():
    stub = Stub(*people_arrays(1))
    e = engine_with(stub)
    e.analyse(image(), [(10, 20, 110, 220)])
    assert len(e.last_uncertainties) == 1
    assert e.analyse(image(), []) == []
    assert stub.calls and len(stub.calls) == 1 and e.last_uncertainties == []


@pytest.mark.parametrize("box", [(10, 10, 10, 50), (10, 50, 40, 20), (0, 0, float("nan"), 5),
                                 (0, 0, 5, float("inf")), (1, 2, 3)])
def test_bad_boxes_raise(box):
    stub = Stub(*people_arrays(1))
    with pytest.raises(ValueError):
        engine_with(stub).analyse(image(), [box])
    assert stub.calls == []


def test_wrong_number_of_people_raises():
    stub = Stub(*people_arrays(1))
    with pytest.raises(RuntimeError, match="expected"):
        engine_with(stub).analyse(image(), [(1, 1, 50, 50), (60, 60, 100, 100)])


def test_image_must_be_uint8_hwc():
    e = engine_with(Stub(*people_arrays(1)))
    with pytest.raises(ValueError):
        e.analyse(np.zeros((10, 10, 3), np.float32), [(1, 1, 5, 5)])
    with pytest.raises(ValueError):
        e.analyse(np.zeros((10, 10), np.uint8), [(1, 1, 5, 5)])


def test_own_detector_rows_are_clipped_filtered_and_scored():
    rows = [
        [10, 20, 100, 200, 0.9],
        [-50, -50, 51.5, 51.5, 0.8],  # 1.5 px wide after clipping: dropped with its pose
        [600, 400, 100, 100, 1.7],  # clipped to the image, score clipped to 1
    ]
    stub = Stub(*people_arrays(3), boxes=rows)
    e = engine_with(stub, 5)
    people = e.analyse(image())
    (call,) = stub.calls
    assert call["kind"] == "detect" and call["threshold"] == 0.3 and call["num_aug"] == 5
    assert call["fov"] == 55.0 and call["shape"] == (1, 3, HEIGHT, WIDTH)
    assert [p.bbox for p in people] == [(10.0, 20.0, 110.0, 220.0), (600.0, 400.0, 640.0, 480.0)]
    assert [p.det_score for p in people] == [pytest.approx(0.9), 1.0]
    # the dropped person's uncertainty goes too: rows 0 and 2 stay
    assert len(e.last_uncertainties) == 2
    assert e.last_uncertainties[1][JOINT_INDEX["nose"]] == 200.0 + N.COCO19_NAMES.index("nose")


def test_own_detector_without_people():
    stub = Stub(np.zeros((0, 19, 3)), np.zeros((0, 19, 2)), np.zeros((0, 19)), boxes=np.zeros((0, 5)))
    e = engine_with(stub)
    assert e.analyse(image()) == [] and e.last_uncertainties == []


def test_last_uncertainties_are_in_the_shared_joint_order():
    stub = Stub(*people_arrays(2))
    e = engine_with(stub)
    e.analyse(image(), [(1, 1, 50, 50), (60, 60, 100, 100)])
    assert len(e.last_uncertainties) == 2
    for i, u in enumerate(e.last_uncertainties):
        assert u.dtype == np.float32 and u.shape == (17,)
        for name in JOINT_NAMES:
            assert u[JOINT_INDEX[name]] == 100.0 * i + N.COCO19_NAMES.index(N.NLF_NAME_OF[name])


def test_a_read_only_image_works_without_warnings():
    stub = Stub(*people_arrays(1))
    e = engine_with(stub)
    img = image()
    img.flags.writeable = False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(e.analyse(img, [(1, 1, 50, 50)])) == 1
        assert len(e.analyse(img[:, ::-1], [(1, 1, 50, 50)])) == 1


def test_unload_twice_then_analyse_raises():
    e = engine_with(Stub(*people_arrays(1)))
    e.unload()
    e.unload()
    with pytest.raises(RuntimeError):
        e.analyse(image(), [(1, 1, 50, 50)])


# -- load() without a GPU -----------------------------------------------------------------


def _smi(monkeypatch, free_mib: int = 13000):
    text = (
        f"0, NVIDIA GeForce RTX 5060 Ti, {UUID_A}, 7477, 16311\n"
        f"1, NVIDIA GeForce RTX 4060 Ti, {UUID_B}, {free_mib}, 16380\n"
    )
    monkeypatch.setattr(gpu, "_nvidia_smi_csv", lambda: text)


@pytest.fixture
def small_model(tmp_path, monkeypatch):
    """A 4-byte stand-in file whose size and hash match the patched constants."""
    path = tmp_path / "model.torchscript"
    path.write_bytes(b"aaaa")
    monkeypatch.setattr(N, "MODEL_SIZE", 4)
    monkeypatch.setattr(N, "MODEL_SHA256", hashlib.sha256(b"aaaa").hexdigest())
    jit = []

    def no_jit(*a, **k):
        jit.append(1)
        raise AssertionError("torch.jit.load must not be called")

    monkeypatch.setattr(torch.jit, "load", no_jit)
    return path, jit


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        N.NlfEngine(model=tmp_path / "nope.torchscript").load("RTX 4060 Ti")


def test_load_wrong_size(tmp_path):
    path = tmp_path / "m"
    path.write_bytes(b"12345")
    with pytest.raises(ValueError, match="bytes"):
        N.NlfEngine(model=path).load("RTX 4060 Ti")


def test_load_wrong_hash(small_model, monkeypatch):
    path, jit = small_model
    _smi(monkeypatch)
    monkeypatch.setattr(N, "MODEL_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        N.NlfEngine(model=path).load("RTX 4060 Ti")
    assert jit == []


def test_load_cpu_and_unknown_card(small_model, monkeypatch):
    path, jit = small_model
    _smi(monkeypatch)
    with pytest.raises(GpuError, match="not an NVIDIA card"):
        N.NlfEngine(model=path).load("cpu")
    with pytest.raises(GpuError, match="RTX 4060 Ti"):
        N.NlfEngine(model=path).load("RTX 3090")
    assert jit == []


def test_load_with_too_little_free_memory(small_model, monkeypatch):
    path, jit = small_model
    _smi(monkeypatch, free_mib=N.MIN_FREE_MIB - 1)
    called = []
    monkeypatch.setattr(gpu, "use_only", lambda card: called.append(card))
    with pytest.raises(GpuError, match=str(N.MIN_FREE_MIB - 1)):
        N.NlfEngine(model=path).load("RTX 4060 Ti")
    assert called == [] and jit == []


def test_load_when_the_process_sees_no_card(small_model, monkeypatch):
    path, jit = small_model
    _smi(monkeypatch)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setattr(gpu, "_driver_card_uuids", lambda: [])
    with pytest.raises(GpuError, match="0 card"):
        N.NlfEngine(model=path).load("RTX 4060 Ti")
    assert jit == []
    assert "CUDA_VISIBLE_DEVICES" not in os.environ and "CUDA_DEVICE_ORDER" not in os.environ


def test_load_with_the_variable_hiding_every_card(small_model, monkeypatch):
    path, jit = small_model
    _smi(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    # the conftest stand-in of _driver_card_uuids raises AssertionError if it is called
    with pytest.raises(GpuError, match="-1"):
        N.NlfEngine(model=path).load("RTX 4060 Ti")
    assert jit == [] and os.environ["CUDA_VISIBLE_DEVICES"] == "-1"


def test_a_failed_load_leaves_the_engine_unloaded(small_model):
    e = engine_with(Stub(*people_arrays(1)))
    e.model_path = small_model[0]  # the model file of the app folder is not needed for this
    with pytest.raises(GpuError):
        e.load("cpu")
    with pytest.raises(RuntimeError, match="before load"):
        e.analyse(image(), [(1, 1, 50, 50)])


def test_a_failure_after_the_model_was_loaded_unloads(small_model, monkeypatch):
    path, _ = small_model
    _smi(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", UUID_B)
    monkeypatch.setattr(gpu, "_driver_card_uuids", lambda: [UUID_B])

    class WrongModel:
        per_skeleton_joint_names = {"coco_19": ["a", "b", "c"]}

        def eval(self):
            return self

    monkeypatch.setattr(torch.jit, "load", lambda *a, **k: WrongModel())
    e = N.NlfEngine(model=path)
    e._attach(Stub(*people_arrays(1)), {}, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="not the file"):
        e.load("RTX 4060 Ti")
    assert e._model is None and e._weights is None
    with pytest.raises(RuntimeError, match="before load"):
        e.analyse(image(), [(1, 1, 50, 50)])


def test_the_cache_is_given_back_after_an_image_on_a_card_only(monkeypatch):
    emptied = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    e = engine_with(Stub(*people_arrays(1)))
    e.analyse(image(), [(1, 1, 50, 50)])
    assert emptied == []
    e._frame = lambda img: torch.zeros(1)
    e._estimate_raw = lambda img, boxes: e._model.out  # no card here
    e._device = torch.device("cuda:0")
    assert len(e.analyse(image(), [(1, 1, 50, 50)])) == 1
    assert emptied == [1]


def test_only_the_parts_the_adapter_never_uses_are_freed():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("parametric_w_tensor_smpl", torch.ones(8))
            self.register_buffer("crop_grid_homog", torch.ones(3))
            self.body_models = torch.nn.ModuleDict({"smpl": torch.nn.Linear(4, 4, bias=False)})
            self.crop_model = torch.nn.Module()
            self.crop_model.heatmap_head = torch.nn.Module()
            self.crop_model.heatmap_head.weight_field = torch.nn.Linear(2, 2, bias=False)
            self.crop_model.heatmap_head.layer = torch.nn.Linear(2, 2, bias=False)

    model = torch.jit.script(Model())
    assert N._free_unused(model) == (8 + 16 + 4) * 4
    left = {n: t.numel() for n, t in (*model.named_parameters(), *model.named_buffers())}
    assert left == {
        "parametric_w_tensor_smpl": 0, "body_models.smpl.weight": 0,
        "crop_model.heatmap_head.weight_field.weight": 0,
        "crop_grid_homog": 3, "crop_model.heatmap_head.layer.weight": 4,
    }
    assert N._free_unused(model) == 0


# -- left and right, written out by hand (does not use COCO19_NAMES or NLF_NAME_OF) --------

HAND_NAMES = ("neck", "nose", "pelv", "lsho", "lelb", "lwri", "lhip", "lkne", "lank",
              "rsho", "relb", "rwri", "rhip", "rkne", "rank", "leye", "lear", "reye", "rear")
# metres, camera frame (+x image right, +y down, +z away), before the 3 m shift in z.
# The person faces the camera, so their own left side is at +x.
HAND_POS = {
    "lsho": (+0.20, -0.45, 0.0), "rsho": (-0.20, -0.45, 0.0),
    "lelb": (+0.25, -0.20, 0.0), "relb": (-0.25, -0.20, 0.0),
    "lwri": (+0.27, 0.02, 0.0), "rwri": (-0.27, 0.02, 0.0),
    "lhip": (+0.12, 0.0, 0.0), "rhip": (-0.12, 0.0, 0.0),
    "lkne": (+0.12, 0.45, 0.0), "rkne": (-0.12, 0.45, 0.0),
    "lank": (+0.12, 0.88, 0.0), "rank": (-0.12, 0.88, 0.0),
    "nose": (0.0, -0.62, -0.10), "leye": (+0.03, -0.65, -0.08), "reye": (-0.03, -0.65, -0.08),
    "lear": (+0.07, -0.64, 0.0), "rear": (-0.07, -0.64, 0.0),
    "neck": (0.0, -0.45, 0.0), "pelv": (0.0, 0.0, 0.0),
}


def test_left_and_right_by_hand_written_data():
    mm = np.array([[c * 1000.0 for c in (HAND_POS[n][0], HAND_POS[n][1], HAND_POS[n][2] + 3.0)]
                   for n in HAND_NAMES])
    px = np.stack([320.0 + 500.0 * mm[:, 0] / mm[:, 2], 240.0 + 500.0 * mm[:, 1] / mm[:, 2]],
                  axis=1)
    p = N.person_from_nlf(mm, px, (0, 0, 640, 480), 1.0, 640, 480)
    assert np.all(p.conf == 1.0)
    J = JOINT_INDEX
    pairs = [("shoulder", "lsho", "rsho"), ("elbow", "lelb", "relb"), ("wrist", "lwri", "rwri"),
             ("hip", "lhip", "rhip"), ("knee", "lkne", "rkne"), ("ankle", "lank", "rank"),
             ("eye", "leye", "reye"), ("ear", "lear", "rear")]
    for part, left, right in pairs:
        dx = p.joints3d[J["left_" + part], 0] - p.joints3d[J["right_" + part], 0]
        assert dx == pytest.approx(HAND_POS[left][0] - HAND_POS[right][0], abs=1e-4), part
        assert p.joints3d[J["left_" + part], 1] == pytest.approx(HAND_POS[left][1], abs=1e-4)
    # Every joint, through a second hand-written table (shared name -> model name): its whole
    # 3D position relative to the left hip, and its 2D position. On the camera axis the view
    # alignment turns nothing, so the relative positions must come out unchanged. This also
    # fails when two entries of COCO19_NAMES change places.
    hand_map = {
        "nose": "nose", "left_eye": "leye", "right_eye": "reye", "left_ear": "lear",
        "right_ear": "rear", "left_shoulder": "lsho", "right_shoulder": "rsho",
        "left_elbow": "lelb", "right_elbow": "relb", "left_wrist": "lwri", "right_wrist": "rwri",
        "left_hip": "lhip", "right_hip": "rhip", "left_knee": "lkne", "right_knee": "rkne",
        "left_ankle": "lank", "right_ankle": "rank",
    }
    assert set(hand_map) == set(J)
    base = p.joints3d[J["left_hip"]].astype(np.float64)
    for shared, model in hand_map.items():
        want = np.subtract(HAND_POS[model], HAND_POS["lhip"])
        got = p.joints3d[J[shared]].astype(np.float64) - base
        assert got == pytest.approx(want, abs=1e-4), shared
        assert p.joints2d[J[shared]] == pytest.approx(px[HAND_NAMES.index(model)], abs=1e-3), shared
    assert int(np.argmin(p.joints3d[:, 2])) == J["nose"]
    assert abs(facing_of(p).yaw_deg) < 1.0
    assert p.joints2d[J["left_shoulder"], 0] > p.joints2d[J["right_shoulder"], 0]
    assert check_handedness(p)


# -- replay of the recorded GPU run -------------------------------------------------------

RUN = Path(__file__).resolve().parent.parent / "_local" / "nlf-gpu" / "run1.json"

EXPECTED_YAW = {
    "airman-murph-812432.jpg": 21.6,
    "ref-airman-murph-812432-mirrored.jpg": -21.1,
    "airman-performing-lunge.jpg": 37.4,
    "ref-airman-performing-lunge-mirrored.jpg": -37.0,
    "dawn-burrell-before-the-jump.jpg": -1.6,
    "ref-dawn-burrell-before-the-jump-mirrored.jpg": 1.7,
    "dawn-burrell-in-flight.jpg": 84.0,
    "ref-dawn-burrell-in-flight-mirrored.jpg": -81.3,
    "a-day-of-staying-fit.jpg": -3.4,
    "ref-a-day-of-staying-fit-mirrored.jpg": 4.0,
    "2cr-dragoon-week-8426788.jpg": -11.4,
    "ref-2cr-dragoon-week-8426788-mirrored.jpg": 12.0,
}


def _replay(name: str):
    run = json.loads(RUN.read_text(encoding="utf-8"))
    rec = run["images"][name]
    call = rec["calls"]["coco_boxes_aug1"]
    stub = Stub(call["poses3d"], call["poses2d"], call["uncertainties"])
    e = engine_with(stub)
    img = np.zeros((rec["height"], rec["width"], 3), np.uint8)
    people = e.analyse(img, [tuple(rec["box_xyxy"])])
    assert len(people) == 1
    return people[0]


@pytest.mark.skipif(not RUN.is_file(), reason="_local/nlf-gpu/run1.json is not here")
@pytest.mark.parametrize("name, yaw", sorted(EXPECTED_YAW.items()))
def test_replay_recorded_gpu_run(name, yaw):
    person = _replay(name)
    validate_person(person)
    assert check_handedness(person)
    assert facing_of(person).yaw_deg == pytest.approx(yaw, abs=0.2)


@pytest.mark.skipif(not RUN.is_file(), reason="_local/nlf-gpu/run1.json is not here")
def test_replay_thigh_length_and_depth():
    p = _replay("a-day-of-staying-fit.jpg")
    hip, knee = p.joints3d[JOINT_INDEX["left_hip"]], p.joints3d[JOINT_INDEX["left_knee"]]
    assert 0.38 <= float(np.linalg.norm(knee - hip)) <= 0.46
    assert -0.45 <= float(knee[2] - hip[2]) <= -0.35
