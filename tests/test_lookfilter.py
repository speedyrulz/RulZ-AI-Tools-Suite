"""The look consistency filter: scores against baselines, the outlier fence, saved scans (ours and Fizgig's), moving
pictures out and back with their captions, training skipping excluded_by_look, and the look warm-up loss weights."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import dataset as D  # noqa: E402
from rulztrainer import lookfilter as LF  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.trainer import Trainer  # noqa: E402


def _unit(angle):
    return np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)


def test_scores_fence_and_suggestions():
    vecs = {"b1": _unit(0.0), "b2": _unit(0.1), "x1": _unit(0.05), "x2": _unit(0.3), "x3": _unit(0.4),
            "x4": _unit(0.5), "far": _unit(1.4), "none": None}
    scores = LF.score_images(list(vecs), ["b1", "b2"], vecs.get)
    assert scores["none"] is None
    assert scores["x1"] == pytest.approx((np.cos(0.05) + np.cos(0.05)) / 2, abs=1e-6)  # mean over the baselines
    med, cut = LF.fence(scores)
    vals = sorted(v for v in scores.values() if v is not None)
    q1, q2, q3 = np.percentile(vals, [25, 50, 75])
    assert med == pytest.approx(q2) and cut == pytest.approx(max(q2 - 1.5 * (q3 - q1), 0.25))
    assert LF.suggest(scores, ["b1", "b2"]) == {"far"}  # never a baseline, never no face
    assert LF.fence({"a": 0.9, "b": 0.8, "c": None}) == (None, None) and LF.suggest({"a": 0.1}) == set()
    assert LF.fence({k: 0.9 for k in "abcd"})[1] == pytest.approx(0.9)  # no spread: the fence is the median
    assert LF.fence({"a": 0.3, "b": 0.3, "c": 0.3, "d": 0.3})[1] == pytest.approx(0.3)
    assert LF.fence({"a": 0.26, "b": 0.27, "c": 0.9, "d": 0.95})[1] == 0.25  # never under the floor
    assert [LF.verdict(v) for v in (0.5, 0.35, 0.1, None)] == ["match", "borderline", "drift", "no face"]
    with pytest.raises(ValueError, match="No face found in baseline none"):
        LF.score_images(["b1"], ["b1", "none"], vecs.get)


def _dataset(tmp_path):
    root = tmp_path / "ds"
    (root / "sub").mkdir(parents=True)
    for rel in ("a.png", "b.png", "c.png", "d.png", "e.png", "sub/f.png"):
        Image.new("RGB", (64, 64), (90, 90, 90)).save(root / rel)
        (root / rel).with_suffix(".txt").write_text(f"caption of {rel}", encoding="utf-8")
    return root


def test_save_load_and_outliers(tmp_path):
    root = _dataset(tmp_path)
    scores = {str(root / "a.png"): 0.7, str(root / "b.png"): 0.68, str(root / "c.png"): 0.66,
              str(root / "d.png"): 0.69, str(root / "e.png"): None, str(root / "sub" / "f.png"): 0.2}
    LF.save_scores(root, [root / "a.png"], scores)
    saved = json.loads((root / LF.SCORES_FILE).read_text(encoding="utf-8"))
    assert saved["baselines"] == ["a.png"] and "sub/f.png" in saved["scores"]  # paths inside the dataset
    data = LF.load_scores(root)
    assert data["scores"] == {str(root / k): v for k, v in saved["scores"].items()}
    assert data["cutoff"] == pytest.approx(LF.fence(scores)[1])
    assert LF.outliers(root) == {str((root / "sub" / "f.png").resolve())}
    # an image replaced under the same name since the scan is not the one that scored low
    f = root / "sub" / "f.png"
    f.write_bytes(f.read_bytes() + b"\0")
    assert LF.outliers(root) == set()
    # Fizgig's file (scores by stem) is read when there is none of ours
    (root / LF.SCORES_FILE).unlink()
    (root / LF.FIZGIG_FILE).write_text(json.dumps({"baselines": ["a.png"], "cutoff": 0.5,
                                                   "scores": {"a": 0.8, "b": 0.3, "gone": 0.1}}), encoding="utf-8")
    fz = LF.load_scores(root)
    assert fz["scores"] == {str(root / "a.png"): 0.8, str(root / "b.png"): 0.3} and fz["cutoff"] == 0.5
    assert LF.outliers(root) == {str((root / "b.png").resolve())}
    assert LF.load_scores(tmp_path) is None and LF.outliers(tmp_path) == set()


def test_move_out_and_back_with_captions(tmp_path):
    root = _dataset(tmp_path)
    moved, errors = LF.move_out(root, [root / "b.png", root / "sub" / "f.png", tmp_path / "elsewhere.png"])
    assert errors == [] and len(moved) == 2
    ex = root / LF.EXCLUDED_DIR
    assert (ex / "b.png").is_file() and (ex / "b.txt").read_text(encoding="utf-8") == "caption of b.png"
    assert (ex / "sub" / "f.png").is_file() and (ex / "sub" / "f.txt").is_file()
    assert not (root / "b.png").exists() and not (root / "b.txt").exists()
    # training and the WebUI's listing skip the folder
    cfg = TrainConfig(dataset_dir=str(root), cache_dir=str(tmp_path / "cache"))
    names = sorted({it.image.name for it in D.scan_dataset(cfg)})
    assert names == ["a.png", "c.png", "d.png", "e.png"]
    assert D.skipped(ex / "b.png", root) and not D.skipped(root / "a.png", root)
    # a picture with the same name added since is not overwritten when the moved one comes back
    Image.new("RGB", (8, 8)).save(root / "b.png")
    back, errors = LF.move_back(root)
    assert errors == [] and len(back) == 2 and not ex.exists()
    assert (root / "b_2.png").is_file() and (root / "b_2.txt").read_text(encoding="utf-8") == "caption of b.png"
    assert (root / "sub" / "f.png").is_file() and (root / "sub" / "f.txt").is_file()


def test_moving_pictures_out_does_not_ask_the_disk_about_every_other_file(tmp_path, monkeypatch):
    """Whether another picture shares the caption is read off the folder's names: a look at each file of a folder of
    20,000 pictures took 0.3 s for every picture moved."""
    root = tmp_path / "set"
    root.mkdir()
    for i in range(120):
        (root / f"other_{i}.png").write_bytes(b"x")
        (root / f"other_{i}.txt").write_text("other")
    for n in ("a.png", "a.jpg", "b.png"):
        (root / n).write_bytes(b"x")
    for n in ("a.txt", "b.txt"):
        (root / n).write_text(n)
    asked, real = [], Path.is_file

    def is_file(self, *a, **k):
        asked.append(self.name)
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "is_file", is_file)
    moved, errors = LF.move_out(root, [root / "a.png", root / "b.png"])
    assert errors == [] and len(moved) == 2
    assert not [n for n in asked if n.startswith("other_")] and len(asked) < 40, len(asked)
    monkeypatch.undo()
    ex = root / LF.EXCLUDED_DIR
    assert (ex / "a.txt").read_text() == "a.txt" and (root / "a.txt").exists()  # (a.jpg still needs it)
    assert (ex / "b.txt").read_text() == "b.txt" and not (root / "b.txt").exists()


def test_a_shared_caption_is_found_exactly_as_before(tmp_path):
    """_stem_shared against the plain rule, on names that are easy to get wrong."""
    import os

    names = ["a.png", "A.PNG", "a.jpg", "a.txt", "a.b.png", "a.b.JPG", "ab.png", ".a.png", "c.png", "c.mp4", "c",
             "d.png", "d.jpg.png", "e.png", "e_2.png", "\u00e4.png", "\u00e4.webp", "[x].png", "[x].jpg"]
    for n in names:
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "d.jpg").mkdir()  # a folder is no picture

    def plain(p, media):
        key = os.path.normcase(p.stem)
        return any(q.is_file() and os.path.normcase(q.stem) == key and q != p and q.suffix.lower() in media
                   for q in p.parent.iterdir())

    seen = set()
    for n in [*names, "gone.png", "A.jpeg", "d.webp"]:
        for media in (D.IMAGE_EXTS, {*D.IMAGE_EXTS, ".mp4"}):
            want = plain(tmp_path / n, media)
            assert LF._stem_shared(tmp_path / n, media) is want, (n, media)
            seen.add(want)
    assert seen == {True, False} and LF._stem_shared(tmp_path / "none" / "a.png") is False


def test_warmup_weights(tmp_path):
    assert LF.warmup_factor(0, 0.4, 4) == pytest.approx(0.4)
    assert LF.warmup_factor(2, 0.4, 4) == pytest.approx(0.7)
    assert LF.warmup_factor(9, 0.4, 4) == 1.0 and LF.warmup_factor(0, 0.4, 0) == 1.0
    tr = Trainer.__new__(Trainer)
    tr.look_outliers = {str(Path("ds/odd.png"))}
    items = [SimpleNamespace(image=Path("ds/odd.png"), repeats=1), SimpleNamespace(image=Path("ds/ok.png"), repeats=3)]
    batcher = SimpleNamespace(items=items)  # 4 images per epoch (repeats counted)
    cfg = TrainConfig(look_warmup=True, look_warmup_start=0.4, look_warmup_epochs=4)
    assert tr._look_factors(items, 1, cfg, batcher, 2) == [pytest.approx(0.4), 1.0]  # step 1: epoch 0
    assert tr._look_factors(items, 5, cfg, batcher, 2) == [pytest.approx(0.7), 1.0]  # 8 images in: epoch 2
    assert tr._look_factors(items, 9, cfg, batcher, 2) is None  # epoch 4: full weight
    assert tr._look_factors(items, 1, TrainConfig(), batcher, 2) is None  # off


def test_trainer_finds_the_outliers(tmp_path, caplog):
    root = _dataset(tmp_path)
    cfg = TrainConfig(dataset_dir=str(root), cache_dir=str(tmp_path / "cache"), look_warmup=True)
    items = D.scan_dataset(cfg)
    tr = Trainer.__new__(Trainer)
    tr.race_rows = None
    assert tr._look_outlier_images(cfg, items) == set()  # no scan yet: off, with a warning
    assert "no look consistency scan" in caplog.text
    LF.save_scores(root, [root / "a.png"], {str(root / n): s for n, s in (
        ("a.png", 0.7), ("b.png", 0.69), ("c.png", 0.68), ("d.png", 0.67), ("e.png", 0.1))})
    assert tr._look_outlier_images(cfg, items) == {str(it.image) for it in items if it.image.name == "e.png"}
    assert tr._look_outlier_images(TrainConfig(dataset_dir=str(root)), items) == set()  # look_warmup off


def test_body_outliers_have_their_own_scan_and_no_face_floor(tmp_path):
    root = _dataset(tmp_path)
    near = {n: 0.90 - 0.005 * i for i, n in enumerate(("a.png", "b.png", "c.png", "d.png"))}
    scores = {str(root / n): v for n, v in near.items()}
    scores[str(root / "e.png")] = None  # no body in the frame
    scores[str(root / "sub" / "f.png")] = 0.55  # a very different body
    # DINOv2 cosines sit high and close: the fence is the median less 1.5 spreads, with no 0.25 face floor
    med, cut = LF.fence(scores, "body")
    assert 0.8 < cut < 0.9 and med > cut
    assert LF.fence({k: 0.2 for k in "abcd"}, "face")[1] == 0.25 and LF.fence({k: 0.2 for k in "abcd"}, "body")[1] == 0.2
    assert LF.suggest(scores, [str(root / "a.png")], "body") == {str(root / "sub" / "f.png")}
    assert [LF.verdict(v, "body", med, cut) for v in (0.9, 0.55, None)] == ["match", "drift", "no body"]
    assert LF.verdict(med - 0.2 * (med - cut), "body", med, cut) == "match"
    assert LF.verdict(cut + 0.2 * (med - cut), "body", med, cut) == "borderline"
    LF.save_scores(root, [root / "a.png"], scores, "body")
    assert (root / LF.BODY_SCORES_FILE).is_file() and not (root / LF.SCORES_FILE).exists()
    data = LF.load_scores(root, "body")
    assert data["cutoff"] == pytest.approx(cut) and data["scores"][str(root / "sub" / "f.png")] == 0.55
    assert LF.load_scores(root, "face") is None  # the face scan is separate
    assert LF.outliers(root, ("body",)) == {str((root / "sub" / "f.png").resolve())}
    # the warm-up's outliers are both scans together
    face = {str(root / n): v for n, v in (("a.png", .7), ("b.png", .69), ("c.png", .68), ("d.png", .67), ("e.png", .1))}
    LF.save_scores(root, [root / "a.png"], face)
    assert LF.outliers(root) == {str((root / "e.png").resolve()), str((root / "sub" / "f.png").resolve())}


def test_body_embedder_needs_the_window_in_the_frame(monkeypatch):
    import numpy as np
    from rulztrainer import bodysim

    class FakeScorer:
        def __init__(self, *a, **k):
            pass

        def window(self, path):
            return {"in": ("img", 1.0), "low": ("img", 0.4), "none": None}[Path(path).name]

        def _embed(self, image):
            return np.ones(3, dtype=np.float32)

    monkeypatch.setattr(bodysim, "AppearanceScorer", FakeScorer)
    LF._BODY.clear()
    embed = LF.body_embedder("models", "cpu")
    assert embed("in") is not None and embed("low") is None and embed("none") is None
    LF._BODY.clear()


def test_keep_checkpoints_prunes_the_oldest(tmp_path):
    from rulztrainer.trainer import prune_checkpoints

    for step in (100, 200, 300, 400, 500):
        (tmp_path / f"job_{step:06d}.safetensors").write_text("x")
        (tmp_path / f"job_{step:06d}_r128.safetensors").write_text("x")  # a fine-tune's second rank goes with it
    for name in ("job.safetensors", "job_best.safetensors", "job_winner.yaml", "job_lora16_000100.safetensors",
                 "job_finetune.safetensors", "other_000100.safetensors"):
        (tmp_path / name).write_text("x")
    assert prune_checkpoints(tmp_path, "job", 0) == []  # 0 keeps all
    gone = prune_checkpoints(tmp_path, "job", 2)
    assert sorted(p.name for p in gone) == [f"job_{s:06d}{x}.safetensors" for s in (100, 200, 300) for x in ("", "_r128")]
    left = sorted(p.name for p in tmp_path.iterdir())
    assert "job_000400.safetensors" in left and "job_000500_r128.safetensors" in left and "job_000300.safetensors" not in left
    for kept in ("job.safetensors", "job_best.safetensors", "job_lora16_000100.safetensors", "other_000100.safetensors",
                 "job_finetune.safetensors", "job_winner.yaml"):
        assert kept in left  # the final, best, other contenders' and other jobs' files stay
    assert prune_checkpoints(tmp_path, "job_lora16", 1) == []  # a race configuration's own set
    with pytest.raises(ValueError, match="keep_checkpoints"):
        TrainConfig(keep_checkpoints=-1).validate()


def test_a_job_name_used_again_does_not_prune_the_new_runs_checkpoints(tmp_path):
    """An earlier run's checkpoints up to step 2000 sit in the folder; the new run is at step 250."""
    from rulztrainer.trainer import prune_checkpoints

    for step in (1000, 1500, 2000):
        (tmp_path / f"job_{step:06d}.safetensors").write_text("old")
    (tmp_path / "job_000250.safetensors").write_text("new")
    assert prune_checkpoints(tmp_path, "job", 1, up_to=250) == []
    (tmp_path / "job_000500.safetensors").write_text("new")
    assert [p.name for p in prune_checkpoints(tmp_path, "job", 1, up_to=500)] == ["job_000250.safetensors"]
    assert {p.name for p in tmp_path.iterdir()} == {f"job_{s:06d}.safetensors" for s in (500, 1000, 1500, 2000)}


def test_a_fresh_run_prunes_only_its_own_checkpoints(tmp_path):
    """An earlier run's job_000200 sits between this run's 100 and 300: it is not this run's to count or delete."""
    from rulztrainer.trainer import prune_checkpoints

    (tmp_path / "job_000200.safetensors").write_text("old")
    own = set()
    for step in (100, 300, 500):
        p = tmp_path / f"job_{step:06d}.safetensors"
        p.write_text("new")
        own.add(str(p))
        prune_checkpoints(tmp_path, "job", 2, up_to=step, own=own)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["job_000200.safetensors", "job_000300.safetensors",
                                                          "job_000500.safetensors"]
    # a run resumed at step 300 carries on the one before: its files up to 300 take part (500 is rewritten by the
    # resumed run when it gets there, and is its own then)
    p = tmp_path / "job_000700.safetensors"
    p.write_text("new")
    gone = prune_checkpoints(tmp_path, "job", 2, up_to=700, own={str(p)}, lineage=300)
    assert [g.name for g in gone] == ["job_000200.safetensors"]


def test_trainer_save_prunes_and_forgets_deleted_files(tmp_path):
    cfg = TrainConfig(job_name="job", keep_checkpoints=2)
    tr = Trainer.__new__(Trainer)
    tr.cfg, tr.job_dir = cfg, tmp_path
    tr.status = SimpleNamespace(data={"saved": []})
    for step in (100, 200, 300):
        p = tmp_path / f"job_{step:06d}.safetensors"
        p.write_text("x")
        tr.status.data["saved"].append(str(p))
        tr._prune_saved("job")
    assert not (tmp_path / "job_000100.safetensors").exists()
    assert tr.status.data["saved"] == [str(tmp_path / "job_000200.safetensors"), str(tmp_path / "job_000300.safetensors")]
