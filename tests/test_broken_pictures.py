"""Pictures cut off halfway (an interrupted copy or upload): found before a run loads anything, all of them named at
once, and left out with skip_unreadable_images. A cached picture is not read again. The end-to-end tests drive the real
training loop on test_run_safety's tiny model."""
import dataclasses
import logging
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from rulztrainer import dataset as D
from rulztrainer import facesim
from rulztrainer import trainer as T
from rulztrainer.config import TrainConfig
from test_run_safety import _prepare, _status, rig  # noqa: F401


def _noise(path, side=64, seed=0):
    """A picture whose file is far larger than its header, so half of it is half of the pixels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 255, (side, side, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    path.with_suffix(".txt").write_text("a photo", encoding="utf-8")
    return path


def _cut(path, side=64):
    data = _noise(path, side).read_bytes()
    path.write_bytes(data[: len(data) // 2])
    assert D.upright_size(path) == (side, side)  # the header is whole: the scan takes it
    return path


def _bad_exif(path, late=False):
    """A PNG with whole pixels and an EXIF block that is none (before the pixel data, or after it): training turns every
    picture by its EXIF, so it cannot use this one."""
    data = _noise(path).read_bytes()
    body = b"eXIf" + b"garbage!"
    chunk = (8).to_bytes(4, "big") + body + zlib.crc32(body).to_bytes(4, "big")
    at = len(data) - 12 if late else 8 + 25  # (before IEND, or after the signature and IHDR)
    path.write_bytes(data[:at] + chunk + data[at:])
    with Image.open(path) as im:
        im.load()  # the pixels alone are fine
    return path


def _names(items):
    return sorted({it.image.name for it in items})


@pytest.fixture
def reads(monkeypatch):
    """The names of the files the check decodes."""
    seen = []
    real = D._why_unreadable
    monkeypatch.setattr(D, "_why_unreadable", lambda p: (seen.append(Path(p).name), real(p))[1])
    return seen


# ---------------------------------------------------------------- a whole run


def test_every_cut_off_picture_is_named_in_one_error(rig):  # noqa: F811
    cfg, _, _ = rig
    _prepare(cfg)
    root = Path(cfg.dataset_dir)
    _cut(root / "cut.jpg")
    _cut(root / "half.png")
    with pytest.raises(OSError) as e:
        T.Trainer(cfg).run()
    assert "cut.jpg" in str(e.value) and "half.png" in str(e.value) and "remove or replace" in str(e.value)
    assert "0.png" not in str(e.value) and "skip_unreadable_images" in str(e.value)
    assert _status(cfg)["stage"] == "error"


def test_a_run_that_skips_them_trains_on_the_rest(rig, caplog):  # noqa: F811
    """The regularisation set's too. Everything made from the pictures counts only those that are left."""
    cfg, _, _ = rig
    root = Path(cfg.dataset_dir)
    reg = root.parent / "reg"
    _noise(reg / "good.png")
    cfg.reg_dir, cfg.loss_watch, cfg.skip_unreadable_images = str(reg), True, True
    _prepare(cfg)
    for it in D.scan_reg(cfg):
        it.latent_path.parent.mkdir(parents=True, exist_ok=True)
        D.save_safetensors({"latent": torch.randn(128, 4, 4)}, it.latent_path)
        D.save_safetensors({"embeds": torch.randn(5, 32).to(torch.bfloat16)}, it.text_path)
    _cut(root / "cut.jpg")
    _cut(reg / "half.png")
    tr = T.Trainer(cfg)
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        tr.run()
    assert _status(cfg)["stage"] == "finished"
    assert _names(tr.batcher.items) == ["0.png", "1.png", "2.png"] and _names(tr.reg_items) == ["good.png"]
    assert sorted(Path(k).name for k in tr.loss_watch.stats) == ["0.png", "1.png", "2.png"]
    lines = [r.getMessage() for r in caplog.records]
    assert any("cut.jpg" in x for x in lines) and any("half.png" in x for x in lines)
    assert any(x.startswith("Dataset: 3 images") for x in lines)
    assert any("2 pictures cannot be read and are left out of this run" in x for x in lines)


# ---------------------------------------------------------------- the check


def _cfg(root, **kw):
    return TrainConfig(dataset_dir=str(root), resolution=64, min_bucket_side=32, **kw)


def test_only_pictures_without_latents_are_decoded(tmp_path, reads):
    root = tmp_path / "set"
    for i in range(3):
        _noise(root / f"{i}.png", seed=i)
    cfg = _cfg(root, resolutions=[0.25, 1.0])
    items = D.scan_dataset(cfg)
    assert D.drop_unreadable(items, cfg) is items and sorted(reads) == ["0.png", "1.png", "2.png"]  # once per file
    reads.clear()
    one = next(it for it in items if it.image.name == "1.png")  # at one of its two sizes: it was decoded for that
    one.latent_path.parent.mkdir(parents=True, exist_ok=True)
    one.latent_path.write_bytes(b"x")
    D.drop_unreadable(items, cfg)
    assert sorted(reads) == ["0.png", "2.png"]
    reads.clear()
    for it in items:
        it.latent_path.write_bytes(b"x")
    D.drop_unreadable(items, cfg)
    assert reads == []  # a later start costs nothing
    D.drop_unreadable(items, dataclasses.replace(cfg, recache=True))
    assert len(reads) == 3


def _encode(items, cfg, monkeypatch):
    """The latent caching, with a stand-in for the VAE."""
    with monkeypatch.context() as m:
        m.setattr(D, "get_arch", lambda c: SimpleNamespace(encode_images=lambda v, t: torch.zeros(1, 4, 2, 2),
                                                           video_fps=24.0))
        D.cache_latents(items, cfg, SimpleNamespace(device="cpu"))


@pytest.mark.parametrize("late", [False, True])
def test_a_picture_only_its_exif_block_breaks_is_found_too(tmp_path, monkeypatch, late):
    """The check used to decode the pixels alone, while the caching also turns the picture by its EXIF: such a file
    passed the check and ended the run in the caching, with skip_unreadable_images too."""
    root = tmp_path / "set"
    _noise(root / "a.png")
    _bad_exif(root / "bad.png", late)
    cfg = _cfg(root)
    items = D.scan_dataset(cfg)
    assert _names(items) == ["a.png", "bad.png"]  # the scan takes it
    with pytest.raises(OSError, match="bad.png"):
        D.drop_unreadable(items, cfg)
    kept = D.drop_unreadable(items, dataclasses.replace(cfg, skip_unreadable_images=True))
    assert _names(kept) == ["a.png"]
    _encode(kept, cfg, monkeypatch)


def test_the_caching_names_the_picture_whatever_pillow_raises(tmp_path, monkeypatch):
    root = tmp_path / "set"
    _bad_exif(root / "bad.png")  # (Pillow raises SyntaxError here, no OSError)
    cfg = _cfg(root)
    with pytest.raises(OSError, match="bad.png cannot be read"):
        _encode(D.scan_dataset(cfg), cfg, monkeypatch)
    monkeypatch.setattr(D, "upright_picture", lambda p: (_ for _ in ()).throw(MemoryError()))
    with pytest.raises(MemoryError):  # says nothing about the file
        D.load_named_fit(root / "bad.png", 32, 32)


def test_the_check_reports_how_far_it_is(tmp_path):
    root = tmp_path / "set"
    for i in range(3):
        _noise(root / f"{i}.png", seed=i)
    cfg = _cfg(root)
    seen = []
    D.drop_unreadable(D.scan_dataset(cfg), cfg, progress=lambda i, n: seen.append((i, n)))
    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_a_long_list_is_cut_in_the_error_but_not_in_the_log(tmp_path, caplog):
    root = tmp_path / "set"
    for i in range(D.UNREADABLE_NAMED + 3):
        _cut(root / f"p{i:02d}.jpg")
    cfg = _cfg(root)
    with caplog.at_level(logging.WARNING, logger="rulztrainer"), pytest.raises(OSError) as e:
        D.drop_unreadable(D.scan_dataset(cfg), cfg)
    assert "p09.jpg" in str(e.value) and "p10.jpg" not in str(e.value) and "and 3 more" in str(e.value)
    assert sum("Unreadable picture" in r.getMessage() for r in caplog.records) == D.UNREADABLE_NAMED + 3


def test_running_out_of_memory_is_no_broken_picture(tmp_path, monkeypatch):
    path = _noise(tmp_path / "a.png")
    monkeypatch.setattr(Image.Image, "load", lambda self: (_ for _ in ()).throw(MemoryError()))
    monkeypatch.setattr("PIL.ImageFile.ImageFile.load", lambda self: (_ for _ in ()).throw(MemoryError()))
    assert D._why_unreadable(path) is None


@pytest.mark.parametrize("where", ["dataset", "reg"])
def test_a_folder_with_nothing_left_stops_the_run(tmp_path, where):
    root, reg = tmp_path / "set", tmp_path / "reg"
    (_cut if where == "dataset" else _noise)(root / "a.png")
    (_cut if where == "reg" else _noise)(reg / "b.png")
    cfg = _cfg(root, reg_dir=str(reg), skip_unreadable_images=True)
    with pytest.raises(ValueError, match="nothing to train on") as e:
        D.drop_unreadable(D.scan_dataset(cfg) + D.scan_reg(cfg), cfg)
    assert str(root if where == "dataset" else reg) in str(e.value)


# ---------------------------------------------------------------- control pictures (edit pairs)


def _pairs(tmp_path):
    root = tmp_path / "set"
    for i, name in enumerate(("good", "cut", "gone")):
        _noise(root / f"{name}.png", seed=i)
        _noise(root / "control" / f"{name}.png", seed=10 + i)
    _cut(root / "control" / "cut.png")
    (root / "control" / "gone.png").write_bytes(b"\x89PNG\r\n")  # no header either
    return TrainConfig(model_arch="fibo2", datasets=[{"path": str(root), "control_dir": "control"}], resolution=64,
                       min_bucket_side=32)


def test_broken_control_pictures_are_named_together_and_their_pairs_skipped(tmp_path):
    cfg = _pairs(tmp_path)
    broken = {}
    items = D.scan_dataset(cfg, broken)
    assert _names(items) == ["cut.png", "good.png"] and [p.name for p in broken] == ["gone.png"]
    with pytest.raises(OSError) as e:
        D.drop_unreadable(items, cfg, broken)
    for name in ("cut.png", "gone.png"):
        assert str(Path("control") / name) in str(e.value)
    skip = dataclasses.replace(cfg, skip_unreadable_images=True)
    assert _names(D.drop_unreadable(items, skip, broken)) == ["good.png"]


def test_a_control_picture_that_breaks_later_is_named_by_the_caching(tmp_path, monkeypatch):
    """The latent and the text caching (an edit model's text encoder looks at the control picture) read it too."""
    cfg = _pairs(tmp_path)
    it = next(it for it in D.scan_dataset(cfg, {}) if it.image.name == "cut.png")
    with monkeypatch.context() as m, pytest.raises(OSError, match="cut.png cannot be read") as e:
        m.setattr(D, "get_arch", lambda c: SimpleNamespace(
            encode_images=lambda v, t: torch.zeros(1, 4, 2, 2), video_fps=24.0))
        D.cache_latents([it], cfg, SimpleNamespace(device="cpu"))
    assert "control" in str(e.value)
    with pytest.raises(OSError, match="cut.png cannot be read"):
        D.cache_text([it], cfg, None, None, encode_batch_fn=lambda *a, **k: [])


# ---------------------------------------------------------------- likeness references


def test_likeness_references_that_cannot_be_read_are_left_out(tmp_path, monkeypatch):
    """They are often the dataset's own photos, and one that cannot be opened turned the whole face score off."""
    root = tmp_path / "set"
    good, bad = _noise(root / "a.png"), _cut(root / "b.png")
    cfg = _cfg(root, face_refs=[str(root)])
    assert D.readable_refs(cfg.face_refs, cfg) is cfg.face_refs  # off: as before
    cfg.skip_unreadable_images = True
    assert D.readable_refs(cfg.face_refs, cfg) == [str(good)]
    assert D.readable_refs([str(good)], cfg) == [str(good)] and D.readable_refs([], cfg) == []
    assert D.readable_refs([str(bad)], cfg) == []

    class Scorer:
        refs, ref_self_similarity = [("a", 1)], None

        def __init__(self, *a, **k):
            pass

        def set_references(self, paths):
            for p in facesim.expand_refs(paths):
                Image.open(p).load()

    monkeypatch.setattr(facesim, "available", lambda: (True, ""))
    monkeypatch.setattr(facesim, "FaceScorer", Scorer)
    off = []
    fake = SimpleNamespace(cfg=cfg, face_detector=None, status=SimpleNamespace(update=lambda **k: None),
                           _stage_progress=None, _setup_gold=lambda s: None, _scoring_off=lambda *a, **k: off.append(a),
                           _notice_why=lambda e: (str(e), False))
    assert T.Trainer._make_face_scorer(fake) is not None and not off
    cfg.skip_unreadable_images = False
    assert T.Trainer._make_face_scorer(fake) is None and len(off) == 1


def test_references_from_the_dataset_are_not_decoded_again(tmp_path, reads):
    """The dataset check has judged them (or their cached latents have), and both likeness scores ask for the same
    ones: with the switch on every start used to decode the whole folder twice, one picture at a time."""
    root = tmp_path / "set"
    for i in range(3):
        _noise(root / f"{i}.png", seed=i)
    _cut(root / "cut.png")
    cfg = _cfg(root, face_refs=[str(root)], body_refs=[str(root / "0.png"), str(root / "cut.png")],
               skip_unreadable_images=True)
    kept = D.drop_unreadable(D.scan_dataset(cfg), cfg)
    assert sorted(reads) == ["0.png", "1.png", "2.png", "cut.png"]  # the check itself
    reads.clear()
    good = [str(root / f"{i}.png") for i in range(3)]
    assert D.readable_refs(cfg.face_refs, cfg) == good and D.readable_refs(cfg.body_refs, cfg) == good[:1]
    assert reads == []
    for it in kept:  # a later start, everything cached (a new process: it remembers nothing)
        it.latent_path.write_bytes(b"x")
    D._judged.clear()
    (root / "cut.png").unlink()
    D.drop_unreadable(D.scan_dataset(cfg), cfg)
    assert D.readable_refs(cfg.face_refs, cfg) == cfg.face_refs and reads == []
    other = _noise(tmp_path / "refs" / "c.png", seed=9)  # not of the dataset: decoded once, for both scores
    assert D.readable_refs([str(other)], cfg) == D.readable_refs([str(other)], cfg) == [str(other)]
    assert reads == ["c.png"]
    other.write_bytes(other.read_bytes()[:3000])  # another file under that name is judged again
    assert D.readable_refs([str(other)], cfg) == [] and reads == ["c.png"] * 2


def test_without_the_switch_nothing_is_kept_about_the_pictures(tmp_path, reads):
    root = tmp_path / "set"
    _noise(root / "a.png")
    cfg = _cfg(root, face_refs=[str(root)])
    D._judged.clear()
    D.drop_unreadable(D.scan_dataset(cfg), cfg)
    assert D.readable_refs(cfg.face_refs, cfg) is cfg.face_refs and reads == ["a.png"] and not D._judged


# ---------------------------------------------------------------- held-out photos over a resume


def test_a_resumed_run_keeps_its_held_out_photos_when_a_picture_comes_back(rig, monkeypatch, caplog):  # noqa: F811
    """They are picked by their place in the sorted list, so one more picture moved the pick, and the run then scored a
    photo it had trained on."""
    cfg, _, _ = rig
    root = Path(cfg.dataset_dir)
    for path in list(root.iterdir()):
        if path.is_file():
            path.unlink()
    for i in range(12):
        _noise(root / f"p{i:02d}.png", seed=i)
    cfg.holdout_images, cfg.skip_unreadable_images = 2, True
    cfg.save_state, cfg.save_state_every, cfg.keep_states = True, 3, 0
    monkeypatch.setattr(T.Trainer, "analyze_dataset", lambda self, items: items)  # (no picture parser here)
    monkeypatch.setattr(T.Trainer, "_setup_sweep", lambda self, c, step: setattr(self, "sweep", None))
    _prepare(cfg)
    _cut(root / "p05.png")
    first = T.Trainer(cfg)
    first.run()
    assert _names(first.holdout_items) == ["p02.png", "p09.png"]
    _noise(root / "p05.png", seed=5)  # replaced with a good copy, as the log says
    _prepare(cfg)
    again = T.Trainer(dataclasses.replace(cfg, resume_state=str(first.job_dir / "state_000003")))
    with caplog.at_level(logging.INFO, logger="rulztrainer"):
        again.run()
    assert _names(again.holdout_items) == ["p02.png", "p09.png"]
    assert "p05.png" in _names(again.batcher.items) and len(_names(again.batcher.items)) == 10
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING and "held out" in r.getMessage().lower()]
