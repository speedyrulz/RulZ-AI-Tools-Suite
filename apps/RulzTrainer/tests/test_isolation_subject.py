"""LoRA Isolation's boxes for one dataset ("Subject is a", "Kind"), through the settings the page really makes: the form
writes a `datasets` list even for one folder, so the boxes have to count there too. And a resumed run keeps the word it
was trained on. CPU only."""
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import webui  # noqa: E402
from rulztrainer import dataset as D  # noqa: E402
from rulztrainer import isolation as ISO  # noqa: E402
from rulztrainer import lora as L  # noqa: E402
from rulztrainer import promptcheck  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.app import draft  # noqa: E402
from rulztrainer.config import DatasetSpec, TrainConfig  # noqa: E402


def _folder(tmp_path, name: str, caption: str) -> Path:
    from PIL import Image

    root = tmp_path / name
    root.mkdir()
    for i in range(2):
        Image.new("RGB", (96, 128), (10 * i, 90, 140)).save(root / f"{i}.png")
        (root / f"{i}.txt").write_text(caption, encoding="utf-8")
    return root


def _drafted(folders: dict, **values) -> TrainConfig:
    """The config the page's Start makes of these settings (Draft: the new UI's form, and the classic one's rules)."""
    d = draft.Draft(webui.headless_form, None, log=lambda _line: None, gpus=lambda: ["cuda:0"])
    rows = [{"path": str(p), "resolutions": [], "repeats": 1, **row} for p, row in folders.items()]
    status, out = d.patch({"id": d.id, "rev": d.rev, "set": {"datasets": rows, "isolation": True, **values}})
    assert status == 200 and not out.get("skipped"), out
    status, cfg = d.config_checked(d.id, d.rev)
    assert status == 200 and len(cfg.datasets) == len(folders)
    return cfg


def _prepared(cfg: TrainConfig, tmp_path, monkeypatch, state=None):
    cfg.isolation_pairs, cfg.cache_dir, cfg.model_arch = 0, str(tmp_path / "cache"), "krea2"
    monkeypatch.setattr(ISO, "strangers", lambda models_dir: [])
    tr = T.Trainer.__new__(T.Trainer)
    tr.cfg, tr.face_analysis, tr.isolation = cfg, {}, None
    if state is not None:
        cfg.resume_state = str(tmp_path / "state_000100")
        tr._resume_state_cache = ("key", state)
    items = tr._isolation_prepare(cfg, D.scan_dataset(cfg))
    return tr, items


def test_the_box_counts_for_the_one_dataset_the_page_writes(tmp_path, monkeypatch):
    """The captions say nothing about what mark2 is: without the box the run is refused, asking for the class."""
    root = _folder(tmp_path, "mark", "mark2 in a park")
    cfg = _drafted({root: {}}, trigger_word="mark2", isolation_class="man", isolation_kind="person")
    tr, items = _prepared(cfg, tmp_path, monkeypatch)
    assert [(s.fused, s.phrase, s.kind) for s in tr.isolation] == [("mark2man", "a man", "person")]
    assert all("mark2man" in it.caption for it in items)


def test_the_box_wins_over_the_class_in_the_captions(tmp_path, monkeypatch):
    root = _folder(tmp_path, "mark", "a boy in a park")
    tr, _ = _prepared(_drafted({root: {}}, trigger_word="mark2", isolation_class="man"), tmp_path, monkeypatch)
    assert [s.fused for s in tr.isolation] == ["mark2man"]
    tr, _ = _prepared(_drafted({root: {}}, trigger_word="mark2", isolation_kind="style"), tmp_path, monkeypatch)
    assert [(s.fused, s.kind) for s in tr.isolation] == [("mark2", "style")]


def test_a_trigger_that_ends_in_the_boxs_class_is_used_as_written(tmp_path, monkeypatch):
    """The box did nothing in the page's runs so far: "gweltman" with "man" in it must not become "gweltmanman"."""
    root = _folder(tmp_path, "mark", "gweltman in a park")
    tr, _ = _prepared(_drafted({root: {}}, trigger_word="gweltman", isolation_class="a man"), tmp_path, monkeypatch)
    assert [(s.fused, s.phrase) for s in tr.isolation] == [("gweltman", "a man")]


def test_a_rows_own_class_comes_before_the_box_and_several_datasets_read_their_rows_only(tmp_path, monkeypatch):
    mark, anna = _folder(tmp_path, "mark", "a boy in a park"), _folder(tmp_path, "anna", "a girl in a park")
    cfg = _drafted({mark: {"class": "guy", "kind": "thing"}}, trigger_word="mark2", isolation_class="man",
                   isolation_kind="person")
    tr, _ = _prepared(cfg, tmp_path, monkeypatch)
    assert [(s.fused, s.kind) for s in tr.isolation] == [("mark2guy", "thing")]
    cfg = _drafted({mark: {"trigger": "mark2"}, anna: {"trigger": "anna1", "class": "woman"}}, isolation_class="man",
                   isolation_kind="style")
    tr, _ = _prepared(cfg, tmp_path, monkeypatch)
    assert [(s.fused, s.kind) for s in tr.isolation] == [("mark2boy", "person"), ("anna1woman", "person")]


def test_the_box_names_the_subject_of_the_preset_prompts(tmp_path):
    root = _folder(tmp_path, "mark", "mark2 in a park")
    cfg = _drafted({root: {}}, trigger_word="mark2", isolation_class="man")
    assert promptcheck.subject_of(cfg) == "man"
    cfg.isolation = False  # (the box is hidden then: what it still holds is not read)
    assert promptcheck.subject_of(cfg) == "a person"


def test_the_kind_box_is_checked_where_it_counts(tmp_path):
    base = {"isolation": True, "trigger_word": "mark2", "isolation_kind": "robot"}
    with pytest.raises(ValueError, match="subject kind"):
        TrainConfig(datasets=[{"path": "a"}], **base).validate()
    TrainConfig(datasets=[{"path": "a"}, {"path": "b"}], **base).validate()  # (the rows alone count)


# ---------------------------------------------------------------- a resumed run


def test_a_run_from_before_the_box_counted_keeps_its_word(tmp_path, monkeypatch, caplog):
    """Its state was saved while the box did nothing: the captions' class was joined, and the LoRA knows that word."""
    root = _folder(tmp_path, "mark", "a boy in a park")
    cfg = _drafted({root: {}}, trigger_word="mark2", isolation_class="man")
    state = {"step": 100, "config": cfg.to_dict()}
    with caplog.at_level("INFO", logger="rulztrainer"):
        tr, items = _prepared(cfg, tmp_path, monkeypatch, state=state)
    assert [(s.fused, s.phrase) for s in tr.isolation] == [("mark2boy", "a boy")]
    assert all(it.caption.startswith("mark2boy") for it in items)
    assert "mark2boy" in caplog.text and "mark2man" in caplog.text  # what is kept, and what a new run would use


def test_a_resumed_run_keeps_the_word_its_state_was_saved_with(tmp_path, monkeypatch):
    root = _folder(tmp_path, "mark", "a boy in a park")
    cfg = _drafted({root: {}}, trigger_word="mark2", isolation_class="man")
    tr, _ = _prepared(cfg, tmp_path, monkeypatch)
    state = {"step": 100, "config": cfg.to_dict(), "isolation_subjects": ISO.saved_subjects(tr.isolation)}
    for changed in ({"isolation_class": "guy"}, {"isolation_kind": "style"}):  # the box edited between stop and resume
        again = _drafted({root: {}}, trigger_word="mark2", **{"isolation_class": "man", **changed})
        tr, _ = _prepared(again, tmp_path, monkeypatch, state=state)
        assert [s.fused for s in tr.isolation] == ["mark2man"]
    # a kind that leaves the word alone is the user's to change
    again = _drafted({root: {}}, trigger_word="mark2", isolation_class="man", isolation_kind="thing")
    tr, _ = _prepared(again, tmp_path, monkeypatch, state=state)
    assert [(s.fused, s.kind) for s in tr.isolation] == [("mark2man", "thing")]
    # another trigger word is another subject: read from the settings, as before
    again = _drafted({root: {}}, trigger_word="tom", isolation_class="guy")
    tr, _ = _prepared(again, tmp_path, monkeypatch, state=state)
    assert [s.fused for s in tr.isolation] == ["tomguy"]


def test_a_state_of_a_run_without_isolation_decides_nothing(tmp_path, monkeypatch):
    root = _folder(tmp_path, "mark", "a boy in a park")
    cfg = _drafted({root: {}}, trigger_word="mark2", isolation_class="man")
    state = {"step": 100, "config": {**cfg.to_dict(), "isolation": False}, "isolation_subjects": None}
    tr, _ = _prepared(cfg, tmp_path, monkeypatch, state=state)
    assert [s.fused for s in tr.isolation] == ["mark2man"]


def test_a_training_state_holds_the_joined_word(tmp_path):
    """Written by the real save_state and read by the reader a resume uses."""
    from test_ema import _trainer, lora  # (a small LoRA)

    model, injected = lora()
    tr = _trainer(tmp_path, injected, model)
    tr.isolation = [ISO.resolve_subject("data/mark", "mark2", [], "man")]
    opt = T.build_optimizer(tr.cfg, list(L.lora_parameters(injected)))
    folder = tr.save_state(4, injected, opt, T.build_scheduler(tr.cfg, opt), torch.Generator(), random.Random())
    state = T.load_train_state(folder)
    spec = DatasetSpec(path="elsewhere/mark", trigger="mark2")  # (the folder moved: the trigger word says who it is)
    was = ISO.resumed_subject(state, spec, "mark2", ["mark2, a boy"])
    assert (was.dataset, was.phrase, was.fused, was.kind) == ("elsewhere/mark", "a man", "mark2man", "person")
    assert ISO.fuse("mark2, a man in a park", was.rules) == "mark2man in a park"
    assert ISO.resumed_subject(state, spec, "tom", ["tom, a boy"]) is None
