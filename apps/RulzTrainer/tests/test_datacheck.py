"""The dataset check: grouping, caches, pose classes, warnings, the saved report's staleness and the resolution check,
with the heavy detectors (SSCD, InsightFace, the pose model) replaced by fakes."""
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import datacheck as DC  # noqa: E402


# ---------------------------------------------------------------- pure parts


def test_group_pairs_joins_with_union_find():
    pairs = [("a", "b", 0.9), ("c", "d", 0.6), ("b", "e", 0.7)]  # a-b and b-e share b: one group of three
    groups = DC.group_pairs(pairs)
    assert [g["files"] for g in groups] == [["a", "b", "e"], ["c", "d"]]
    assert groups[0]["pairs"][0] == ["a", "b", 0.9]  # closest pair first
    assert DC.group_pairs([]) == []
    # a chain a-b, c-d, b-c collapses into one group whatever the order
    assert len(DC.group_pairs([("a", "b", 0.6), ("c", "d", 0.6), ("b", "c", 0.6)])) == 1


def _norm(m):
    return (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)


def _copies_set(seed=0):
    """60 photos of one person (a shared direction), 45 of them with a copy from very close to loose: the shape of a
    scraped set, where the old single pass found 3 groups and it took 9 rounds by hand."""
    rng = np.random.default_rng(seed)
    base = 0.8 * rng.normal(size=64) + rng.normal(size=(60, 64))
    rows, names = [*base], [f"o{i:02d}" for i in range(60)]
    for i, noise in enumerate(np.linspace(0.2, 1.0, 45)):
        rows.append(base[i] + noise * rng.normal(size=64))
        names.append(f"c{i:02d}")
    return names, _norm(np.asarray(rows))


def _manual_rounds(names, mat):
    """What the owner did by hand: Check, Move the others out (keep the first), Check again, until none is found."""
    from rulztrainer.copycheck import copy_limit
    from rulztrainer.likeness import reference_ceiling
    left, rounds, first = list(range(len(names))), 0, None
    while True:
        sub = mat[left]
        limit = copy_limit(DC.COPY_MAX, reference_ceiling(sub))
        sims = sub @ sub.T
        ii, jj = np.triu_indices(len(left), k=1)
        pairs = [(names[left[a]], names[left[b]], float(sims[a, b])) for a, b in zip(ii, jj) if sims[a, b] > limit]
        groups = DC.group_pairs(pairs)
        if first is None:
            first = groups
        if not groups:
            return rounds, first, [names[k] for k in left]
        rounds += 1
        gone = {n for g in groups for n in g["files"][1:]}
        left = [k for k in left if names[k] not in gone]


def test_one_check_finds_what_repeated_checks_found():
    names, mat = _copies_set()
    rounds, first, left_by_hand = _manual_rounds(names, mat)
    assert rounds >= 5 and len(first) <= 10  # the old single pass missed most copies: the bug this guards
    limit, baseline, groups = DC.settle_duplicates(names, mat)
    assert baseline is not None and limit >= DC.COPY_MAX
    found = {n for g in groups for n in g["files"]}
    assert len(groups) >= 40  # nearly every copy, in one pass
    # moving the others out (keep the first of each group), then checking again, finds nothing more
    kept = [k for k, n in enumerate(names) if n not in {f for g in groups for f in g["files"][1:]}]
    again = DC.settle_duplicates([names[k] for k in kept], mat[kept])
    assert again[2] == [] and again[0] == pytest.approx(limit)
    assert found <= set(names)
    assert len(kept) == len(left_by_hand)  # where the rounds by hand ended, not further: no walk down to 0.50


def test_a_clean_one_shoot_set_keeps_its_raised_limit():
    """No copies, but photos that all look alike (one room, one outfit): the limit stays well above 0.50 and nothing
    is flagged; setting photos aside must not walk the limit down toward 0.50."""
    rng = np.random.default_rng(1)
    common = rng.normal(size=64)
    mat = _norm(common + 0.6 * rng.normal(size=(60, 64)))
    names = [f"s{i:02d}" for i in range(60)]
    limit, baseline, groups = DC.settle_duplicates(names, mat)
    from rulztrainer.copycheck import copy_limit
    from rulztrainer.likeness import reference_ceiling
    first = copy_limit(DC.COPY_MAX, reference_ceiling(mat))
    assert first > 0.6 and limit == pytest.approx(first)
    assert groups == []


def _kps(nose_offset, eye=100.0):
    """Keypoints with the eyes `eye` apart and the nose `nose_offset` eye-distances right of their midpoint."""
    return [[0, 0], [eye, 0], [eye / 2 + nose_offset * eye, 40], [10, 80], [90, 80]]


def test_pose_classes_from_keypoints():
    assert DC.pose_class(DC.yaw_degrees(_kps(0.0))) == "frontal"
    assert DC.pose_class(DC.yaw_degrees(_kps(0.1))) == "frontal"  # atan(0.1 / 0.44) = 12.8 degrees
    assert DC.pose_class(DC.yaw_degrees(_kps(0.3))) == "three_quarter"  # 34 degrees
    assert DC.pose_class(DC.yaw_degrees(_kps(-0.3))) == "three_quarter"  # the other way
    assert DC.pose_class(DC.yaw_degrees(_kps(1.0))) == "profile"  # 66 degrees
    assert DC.yaw_degrees(_kps(0.44)) == pytest.approx(45.0)
    assert DC.yaw_degrees([[5, 5], [5, 5], [5, 9]]) is None  # eyes on one point
    assert DC.yaw_degrees(None) is None and DC.pose_class(None) is None


def test_yaw_ignores_head_tilt():
    base = np.array(_kps(0.3), dtype=float)
    for deg in (-35, 20, 30):  # the same face, the head tilted: the eyes are no longer level
        a = math.radians(deg)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        assert DC.yaw_degrees(base @ rot.T) == pytest.approx(DC.yaw_degrees(base), abs=0.01)
    frontal = np.array(_kps(0.0), dtype=float)
    a = math.radians(30)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    assert DC.pose_class(DC.yaw_degrees(frontal @ rot.T)) == "frontal"  # a tilted frontal face stays frontal


def test_size_share_bins():
    out = DC.size_share_bins([0.05, 0.2, 0.3, 0.4, 0.9, 1.2])
    assert out["bins"] == DC.SIZE_EDGES
    assert out["counts"] == [1, 0, 1, 1, 1, 2]  # 1.2 (a face taller than the picture) lands in the last bin
    assert sum(out["counts"]) == 6


def _report(**kw):
    base = {"count": 40, "duplicates": {"groups": []},
            "faces": {"available": True, "no_face": [], "ambiguous": [], "too_small": [], "cut_off": [],
                      "pose": {"frontal": 10, "three_quarter": 20, "profile": 10}},
            "framing": {"headshot": 10, "upper": 20, "full": 10, "unknown": 0},
            "resolution": {"target_mp": 1.0, "upscaled": [], "buckets": 3}, "unavailable": []}
    base.update(kw)
    return base


def test_warnings_text():
    assert DC.build_warnings(_report()) == []
    r = _report(duplicates={"groups": [{"files": ["a", "b"], "pairs": []}, {"files": ["c", "d"], "pairs": []}]},
                faces={"available": True, "no_face": ["x"], "ambiguous": ["y", "z"], "too_small": [], "cut_off": [],
                       "pose": {"frontal": 38, "three_quarter": 2, "profile": 0}},
                framing={"headshot": 20, "upper": 19, "full": 1, "unknown": 0},
                resolution={"target_mp": 1.0, "upscaled": [["p.png", 2.0]] * 5, "buckets": 2})
    w = DC.build_warnings(r)
    assert w[0] == ("2 groups of near-identical photos: a LoRA tends to copy such photos; keep one of each")
    assert "1 of 40 photos shows no face the check can find: they add little to the likeness" in w
    assert "2 of 40 photos show several faces of similar size: the LoRA may learn the wrong person" in w
    assert "38 of 40 photos are frontal: add three-quarter and profile views" in w
    assert "Only 1 of 40 photos shows the full body; full-body probes will drift" in w
    assert "5 photos would be upscaled more than 1.25x in area at 1 MP: small photos train soft" in w
    assert not any("close face shots" in x for x in w)  # 20 headshots are plenty
    head_one = DC.build_warnings(_report(framing={"headshot": 1, "upper": 30, "full": 9, "unknown": 0}))
    assert head_one == ["Only 1 of 40 photos is a close face shot; headshot probes will drift"]
    bad = DC.build_warnings(_report(unreadable=["a.png"]))
    assert bad == ["1 picture could not be read and was left out of the check: a.png"]
    one = DC.build_warnings(_report(duplicates={"groups": [{"files": ["a", "b"], "pairs": []}]}))
    assert one == ["1 group of near-identical photos: a LoRA tends to copy such photos; keep one of each"]


def test_warnings_leave_small_sets_alone_and_say_what_was_skipped():
    small = _report(count=5, framing={"headshot": 5, "upper": 0, "full": 0, "unknown": 0},
                    faces={"available": True, "no_face": [], "ambiguous": [], "too_small": [], "cut_off": [],
                           "pose": {"frontal": 5, "three_quarter": 0, "profile": 0}})
    assert DC.build_warnings(small) == []  # too few photos to judge the spread
    skipped = _report(faces={"available": False}, unavailable=["The face check was skipped: no model."])
    assert DC.build_warnings(skipped) == ["The face check was skipped: no model."]


# ---------------------------------------------------------------- resolution


def test_resolution_check_upscaled_and_buckets():
    sizes = {"big.png": (2000, 2000), "small.png": (400, 400), "wide.png": (1920, 1080), "edge.png": (950, 950)}
    out = DC.resolution_check(sizes, [1.0])  # 1 MP = 1024 x 1024 = 1,048,576 px
    names = {n for n, _ in out["upscaled"]}
    assert names == {"small.png"}  # 950 x 950 is 1.16x in area: under the 1.25 limit
    assert out["upscaled"][0][1] == pytest.approx(1048576 / 160000, abs=0.01)
    assert out["target_mp"] == 1.0
    assert out["buckets"] == 2  # 1:1 (three photos) and 16:9
    assert sum(out["bucket_sizes"].values()) == 4


def test_resolution_check_uses_the_largest_resolution_and_none_means_one_mp():
    sizes = {"a.png": (1024, 1024)}
    assert DC.resolution_check(sizes, None)["upscaled"] == []
    out = DC.resolution_check(sizes, [0.5, 2.0])
    assert out["target_mp"] == 2.0 and out["upscaled"] == [["a.png", 2.0]]
    assert out["buckets"] == 2  # one bucket per resolution


# ---------------------------------------------------------------- the run, with fakes


class FakeChecker:
    calls = []

    def __init__(self, models_dir="models", device="cpu"):
        pass

    def embed(self, path):
        FakeChecker.calls.append(Path(path).name)
        return np.asarray(VECTORS[Path(path).stem], dtype=np.float32)


class FakeFaces:
    calls = []

    def faces(self, path):
        FakeFaces.calls.append(Path(path).name)
        return FACES.get(Path(path).stem, [])


class FakeBody:
    calls = []

    def landmarks(self, path):
        FakeBody.calls.append(Path(path).name)
        return POSES.get(Path(path).stem)


def _unit(i, dim=16, wobble=0.0):
    v = np.zeros(dim)
    v[i] = 1.0
    v[(i + 1) % dim] = wobble
    return v / np.linalg.norm(v)


def _face(x0, y0, x1, y1, nose=0.0):
    w = x1 - x0
    cx = (x0 + x1) / 2
    eyes_y = y0 + 0.35 * (y1 - y0)
    kps = np.array([[cx - 0.2 * w, eyes_y], [cx + 0.2 * w, eyes_y], [cx + nose * 0.4 * w, eyes_y + 0.2 * w],
                    [cx - 0.15 * w, y1 - 0.2 * w], [cx + 0.15 * w, y1 - 0.2 * w]], dtype=np.float32)
    return SimpleNamespace(bbox=np.array([x0, y0, x1, y1], dtype=np.float32), kps=kps, det_score=0.9)


VECTORS: dict = {}
FACES: dict = {}
POSES: dict = {}


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    VECTORS.clear(), FACES.clear(), POSES.clear()
    FakeChecker.calls, FakeFaces.calls, FakeBody.calls = [], [], []
    monkeypatch.setattr(DC, "_make_checker", lambda models_dir, device: FakeChecker())
    monkeypatch.setattr(DC, "_make_face_scorer", lambda device: FakeFaces())
    monkeypatch.setattr(DC, "_make_body_scorer", lambda models_dir: FakeBody())
    root = tmp_path / "ds"
    root.mkdir()
    # twelve 800 x 800 photos with distinct descriptors, plus one small one; a1 / a2 and b1 / b2 are near-duplicates
    for i in range(12):
        Image.new("RGB", (800, 800), (i * 10, 50, 50)).save(root / f"p{i:02d}.png")
        VECTORS[f"p{i:02d}"] = _unit(i)
        FACES[f"p{i:02d}"] = [_face(300, 100, 500, 330, nose=0.0 if i % 2 else 1.0)]
    Image.new("RGB", (400, 400)).save(root / "small.png")
    VECTORS["small"] = _unit(12)
    FACES["small"] = []  # no face
    VECTORS["p01"] = _unit(1, wobble=0.1)  # p00 and p01 are not close: only the pairs below are
    VECTORS["p03"] = _unit(2, wobble=0.1)  # p02 / p03 share most of their direction
    return root


def test_run_check_finds_groups_faces_framing_and_resolution(dataset):
    report = DC.run_check(dataset, resolutions=[0.5])  # 0.5 MP: the 800 px photos are not upscaled
    assert report["count"] == 13 and report["version"] == 1 and report["repetition"] is None
    groups = report["duplicates"]["groups"]
    assert [g["files"] for g in groups] == [["p02.png", "p03.png"]]
    assert groups[0]["pairs"][0][2] > report["duplicates"]["limit"]
    assert report["faces"]["no_face"] == ["small.png"]
    assert report["faces"]["pose"]["frontal"] == 6 and report["faces"]["pose"]["profile"] == 6
    assert report["faces"]["size_share"]["counts"] == [0, 0, 0, 12, 0, 0]
    assert report["framing"]["headshot"] + report["framing"]["upper"] + report["framing"]["full"] + \
        report["framing"]["unknown"] == 13
    assert set(report["framing"]["files"]) == {p.name for p in dataset.glob("*.png")}
    assert [r[0] for r in report["resolution"]["upscaled"]] == ["small.png"]
    assert report["warnings"][0].startswith("1 group of near-identical photos")
    saved = json.loads((dataset / ".rulz_cache" / "check.json").read_text(encoding="utf-8"))
    assert saved["count"] == 13
    assert not list((dataset / ".rulz_cache").glob("*.tmp"))  # written whole, no temporary file left


def test_pictures_that_share_a_caption_file_are_named(dataset):
    """p04.jpg beside p04.png reads the same p04.txt: if they are two photos, one has the wrong caption."""
    Image.new("RGB", (800, 800), (9, 9, 90)).save(dataset / "p04.jpg")
    report = DC.run_check(dataset)
    assert report["shared_captions"] == "" and not any("same name" in w for w in report["warnings"])  # no captions
    (dataset / "p04.txt").write_text("a woman", encoding="utf-8")
    (dataset / "p05.txt").write_text("a woman", encoding="utf-8")
    report = DC.run_check(dataset)
    line, = [w for w in report["warnings"] if "same name" in w]
    assert "1 caption file is shared" in line and "p04.txt (p04.jpg, p04.png)" in line and "p05" not in line
    assert DC.load_report(dataset)["warnings"] == report["warnings"]


def test_caches_make_a_rerun_read_only_changed_files(dataset):
    DC.run_check(dataset)
    assert len(FakeChecker.calls) == 13 and len(FakeFaces.calls) == 13 and len(FakeBody.calls) == 13
    for c in (FakeChecker.calls, FakeFaces.calls, FakeBody.calls):
        c.clear()
    second = DC.run_check(dataset)
    assert FakeChecker.calls == [] and FakeFaces.calls == [] and FakeBody.calls == []
    assert [g["files"] for g in second["duplicates"]["groups"]] == [["p02.png", "p03.png"]]  # same answer from cache
    # one file replaced (new size and time): only it is read again
    target = dataset / "p05.png"
    Image.new("RGB", (900, 700)).save(target)
    os.utime(target, ns=(1, 1))
    third = DC.run_check(dataset)
    assert FakeChecker.calls == ["p05.png"] and FakeFaces.calls == ["p05.png"] and FakeBody.calls == ["p05.png"]
    assert third["count"] == 13


def test_cache_keys_stamps_and_unreadable_files(dataset):
    DC.run_check(dataset)
    descs = DC.load_descriptors(dataset)
    assert set(descs) == {p.name for p in dataset.glob("*.png")}  # keyed by the path inside the dataset
    stamp, vec = descs["p00.png"]
    assert stamp == DC.stamp_of(dataset / "p00.png") and vec.shape == (16,)
    items = DC.load_items(dataset)
    assert items["p00.png"]["stamp"] == stamp and items["p00.png"]["size"] == [800, 800]
    assert DC.fresh_item(items["p00.png"], stamp) is items["p00.png"]
    assert DC.fresh_item(items["p00.png"], [stamp[0] + 1, stamp[1]]) is None
    assert DC.fresh_item(None, stamp) is None
    (dataset / ".rulz_cache" / "sscd.npz").write_bytes(b"not an npz")
    assert DC.load_descriptors(dataset) == {}  # a torn file is described again, not a crash
    (dataset / ".rulz_cache" / "datacheck_items.json").write_text("{", encoding="utf-8")
    assert DC.load_items(dataset) == {}
    assert DC.run_check(dataset)["count"] == 13


def test_sub_folders_are_keyed_by_relative_path_and_skipped_folders_ignored(dataset):
    sub = dataset / "sub"
    sub.mkdir()
    Image.new("RGB", (800, 800)).save(sub / "p00.png")  # same file name in another folder
    VECTORS["p00"] = _unit(0)
    (dataset / "excluded_by_look").mkdir()
    Image.new("RGB", (800, 800)).save(dataset / "excluded_by_look" / "gone.png")
    names = [DC.rel_of(dataset, p) for p in DC.list_images(dataset)]
    assert "sub/p00.png" in names and "p00.png" in names and not any("excluded" in n for n in names)
    report = DC.run_check(dataset)
    assert report["count"] == 14
    assert "sub/p00.png" in report["framing"]["files"]


def test_cancel_stops_between_files_and_keeps_what_was_done(dataset):
    seen = []
    with pytest.raises(DC.CheckCancelled):
        DC.run_check(dataset, cancel=lambda: len(FakeChecker.calls) >= 3)
    assert len(FakeChecker.calls) == 3
    assert not (dataset / ".rulz_cache" / "check.json").exists()
    assert len(DC.load_descriptors(dataset)) == 3  # the three photos described stay cached
    FakeChecker.calls.clear()
    DC.run_check(dataset, progress=lambda f, t: seen.append((f, t)))
    assert len(FakeChecker.calls) == 10  # only the rest
    assert seen[-1][0] == 1.0 and all(0.0 <= f <= 1.0 for f, _ in seen)


def test_a_missing_face_model_is_skipped_and_said(dataset, monkeypatch):
    def broken(device):
        raise RuntimeError("no insightface")

    monkeypatch.setattr(DC, "_make_face_scorer", broken)
    report = DC.run_check(dataset)
    assert report["faces"]["available"] is False
    assert any("face check was skipped" in w for w in report["warnings"])
    assert report["duplicates"]["groups"]  # the rest still ran


def test_full_body_and_headshot_framing_from_faces_and_pose(dataset):
    FACES["p00"] = [_face(100, 100, 700, 700)]  # a face 75% of the picture's height: headshot
    FACES["p01"] = [_face(380, 100, 420, 140)]  # 5%: small face; with the hips in the picture, full body
    pts = np.zeros((33, 2), dtype=np.float32)
    vis = np.ones(33, dtype=np.float32)
    pts[23], pts[24] = (350, 600), (450, 600)  # hips inside the 800 x 800 picture
    pts[11], pts[12] = (340, 300), (460, 300)
    POSES["p01"] = (pts, vis)
    report = DC.run_check(dataset)
    assert report["framing"]["files"]["p00.png"] == "headshot"
    assert report["framing"]["files"]["p01.png"] == "full"
    assert report["framing"]["files"]["p02.png"] == "upper"  # face height 29% of the picture, no pose found


def test_load_report_and_staleness(dataset):
    assert DC.load_report(dataset) is None
    DC.run_check(dataset)
    rep = DC.load_report(dataset)
    assert rep["stale"] is False and rep["count"] == 13
    Image.new("RGB", (800, 800)).save(dataset / "new.png")  # an image added
    assert DC.load_report(dataset)["stale"] is True
    (dataset / "new.png").unlink()
    assert DC.load_report(dataset)["stale"] is False
    os.utime(dataset / "p04.png", ns=(5, 5))  # a file changed
    assert DC.load_report(dataset)["stale"] is True
    DC.run_check(dataset)
    (dataset / "p04.png").unlink()  # one removed
    assert DC.load_report(dataset)["stale"] is True
    (dataset / ".rulz_cache" / "check.json").write_text("not json", encoding="utf-8")
    assert DC.load_report(dataset) is None


def test_empty_and_tiny_datasets(tmp_path, monkeypatch):
    monkeypatch.setattr(DC, "_make_checker", lambda models_dir, device: FakeChecker())
    monkeypatch.setattr(DC, "_make_face_scorer", lambda device: FakeFaces())
    monkeypatch.setattr(DC, "_make_body_scorer", lambda models_dir: FakeBody())
    VECTORS.clear(), FACES.clear(), POSES.clear()
    empty = tmp_path / "empty"
    empty.mkdir()
    rep = DC.run_check(empty)
    assert rep["count"] == 0 and rep["duplicates"]["groups"] == [] and rep["warnings"] == []
    one = tmp_path / "one"
    one.mkdir()
    Image.new("RGB", (800, 800)).save(one / "a.png")
    VECTORS["a"] = _unit(0)
    FACES["a"] = [_face(300, 100, 500, 330)]
    rep = DC.run_check(one)
    assert rep["count"] == 1 and rep["duplicates"]["groups"] == []
    assert math.isclose(sum(rep["faces"]["pose"].values()), 1)


def test_a_corrupt_picture_costs_only_itself(dataset):
    (dataset / "bad.png").write_bytes(b"not an image")  # sorts before the p00..p11 files
    report = DC.run_check(dataset)
    assert report["unreadable"] == ["bad.png"]
    assert report["faces"]["available"] is True and report["duplicates"]["available"] is True
    assert [g["files"] for g in report["duplicates"]["groups"]] == [["p02.png", "p03.png"]]
    assert report["faces"]["pose"]["frontal"] == 6  # the other pictures were all read
    assert any("1 picture could not be read" in w and "bad.png" in w for w in report["warnings"])
    assert report["framing"]["files"]["bad.png"] == "unknown"


def test_one_failing_face_detection_does_not_hide_the_rest(dataset, monkeypatch):
    class Flaky(FakeFaces):
        def faces(self, path):
            if Path(path).name == "p04.png":
                raise RuntimeError("detector crashed")
            return super().faces(path)

    monkeypatch.setattr(DC, "_make_face_scorer", lambda device: Flaky())
    report = DC.run_check(dataset)
    assert report["faces"]["available"] is True and report["unreadable"] == ["p04.png"]
    assert report["faces"]["pose"]["frontal"] + report["faces"]["pose"]["profile"] == 11
    assert report["unavailable"] == []


def test_a_missing_copy_detector_is_said_not_silent(dataset, monkeypatch):
    def broken(models_dir, device):
        raise RuntimeError("no sscd")

    monkeypatch.setattr(DC, "_make_checker", broken)
    report = DC.run_check(dataset)
    assert report["duplicates"]["available"] is False and report["duplicates"]["groups"] == []
    assert any("near-identical photo check was skipped" in w for w in report["warnings"])
    assert report["faces"]["pose"]["frontal"] == 6  # faces still ran


def test_a_report_naming_files_outside_the_dataset_is_ignored(tmp_path):
    import json
    from rulztrainer import datacheck as dc
    cache = tmp_path / dc.CACHE_DIR
    cache.mkdir()
    for bad in (r"..\secret.png", r"C:\Windows\win.ini", r"\\server\share\x.png", "../up.png", "/etc/passwd"):
        report = {"version": dc.VERSION, "stamps": {}, "duplicates": {"groups": [{"files": ["a.png", bad]}]}}
        (cache / dc.REPORT_FILE).write_text(json.dumps(report), encoding="utf-8")
        assert dc.load_report(tmp_path) is None, bad
    ok = {"version": dc.VERSION, "stamps": {}, "duplicates": {"groups": [{"files": ["a.png", "sub/b.png"]}]}}
    (cache / dc.REPORT_FILE).write_text(json.dumps(ok), encoding="utf-8")
    assert dc.load_report(tmp_path) is not None


def test_reading_a_saved_report_does_not_load_torch(tmp_path):
    """RulZ AI Trainer Optimizer reads the report in a process of its own: PyTorch would add seconds to it."""
    import subprocess

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    (tmp_path / DC.CACHE_DIR).mkdir()
    (tmp_path / DC.CACHE_DIR / DC.REPORT_FILE).write_text(
        json.dumps({"version": DC.VERSION, "stamps": {"a.png": DC.stamp_of(tmp_path / "a.png")}}), encoding="utf-8")
    code = ("import sys; from rulztrainer import datacheck as d; r = d.load_report(sys.argv[1]); "
            "print(r['stale'], 'torch' in sys.modules)")
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=Path(__file__).resolve().parents[1],
                          capture_output=True, text=True, timeout=60)
    assert done.stdout.split() == ["False", "False"], done.stderr
