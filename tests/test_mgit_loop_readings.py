"""Ostris MGIT's training maps, region sweeps and held-out photos through the real training loop (Trainer.run) on the
tiny checkpoint, CPU, with the rig of test_mgit_step.py. The picture parser is stood in for by a class per pixel
(stripes), the face finder by a fixed box. The numbers themselves are tested in test_mgit_readings.py."""
# ruff: noqa: F811  (the fixtures are imported from test_mgit_step.py)
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rulztrainer import regions as R  # noqa: E402
from rulztrainer import regionsweep as RS  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer import trainmaps as TM  # noqa: E402
from rulztrainer.mgit import loading as M  # noqa: E402
import test_mgit_step as S  # noqa: E402
from test_mgit_step import (checkpoint, equal_files, go, items, job, one_thread, picture, race, rig,  # noqa: E402,F401
                            same_steps, snapshot, status)

LABELS = {"0.25": "25% of the codes hidden (detail)", "0.5": "50% of the codes hidden",
          "0.75": "75% of the codes hidden (layout)"}


@pytest.fixture
def parsed(monkeypatch):
    """Parts maps without MediaPipe: background on the left, a face in the middle, clothes on the right."""

    class Stripes:
        def __init__(self, *a, **k):
            pass

        def __call__(self, img):
            h, w = np.asarray(img).shape[:2]
            out = np.zeros((h, w), np.int64)
            out[:, w // 3: 2 * w // 3] = 3
            out[:, 2 * w // 3:] = 4
            return out

    monkeypatch.setattr(R, "PartsParser", Stripes)
    monkeypatch.setattr(T.Trainer, "_ensure_face_detector", lambda self: object())
    monkeypatch.setattr(R, "analyze_faces", lambda its, *a, **k: {
        str(it.image.resolve()): {"W": 96, "H": 64, "bbox": [8, 8, 40, 40], "det": 0.9} for it in its})
    monkeypatch.setattr("rulztrainer.bodysim.available", lambda *a, **k: (False, "not here"))


@pytest.fixture
def one_unit_boi(monkeypatch):
    """The rig's prompt tokenizer cuts every character, the picture-start marker too; its offsets must count that marker
    as the one token it is, as the cached text does, or no trigger word is found in the cache."""

    def offsets(self, text, return_offsets_mapping=True, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            n = len(M.BOI_TOKEN) if text.startswith(M.BOI_TOKEN, i) else 1
            out.append((i, i + n))
            i += n
        return {"offset_mapping": out}

    monkeypatch.setattr(S.Words, "__call__", offsets)


def more_photos(cfg, n=12):
    root = Path(cfg.dataset_dir)
    for i in range(3, n):
        picture(root / f"{i}.png", i)
        (root / f"{i}.txt").write_text(f"photo {i}", encoding="utf-8")


def sweep_rows(cfg, name="region_sweep.jsonl"):
    path = job(cfg) / name
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def log_of(cfg) -> str:
    return (job(cfg) / "train.log").read_text(encoding="utf-8")


def test_a_run_with_training_maps_writes_them_named_for_hidden_codes(rig, parsed, one_unit_boi):
    cfg, _ = rig
    (Path(cfg.dataset_dir) / "0.txt").write_text("photo sks 0", encoding="utf-8")
    cfg.steps, cfg.training_maps, cfg.training_maps_images, cfg.training_maps_every = 6, True, 2, 3
    cfg.trigger_word, cfg.training_maps_trigger_off = "sks", True
    go(cfg)
    data = TM.read(job(cfg))
    assert data is not None and data["sigma_labels"] == LABELS and [c["step"] for c in data["captures"]] == [0, 3, 6]
    assert len(data["probes"]) == 2 and "hidden share(s)" in log_of(cfg)
    first, last = data["captures"][0]["maps"], data["captures"][-1]["maps"]
    for pid in ("0", "1"):
        for level in ("0.25", "0.5", "0.75"):
            m = last[pid][level]
            assert {"loss", "effect"} <= set(m) and (m["loss"]["h"], m["loss"]["w"]) == (2, 3)  # one value per token
            assert all(v > 0 for v in m["loss"]["v"]) and any(m["effect"]["v"])
            assert not any(first[pid][level].get("effect", {"v": []})["v"])  # an untouched LoRA changes no guess
    triggered = [p for p in data["probes"] if "0.png" in p["source"]]
    assert triggered and "attn" in last[triggered[0]["id"]]["0.5"]
    assert "effect_off" in last[triggered[0]["id"]]["0.5"]
    assert TM.sigma_label("0.5", data["sigma_labels"]) == "50% of the codes hidden"


def test_a_run_with_sweeps_and_held_out_photos(rig, parsed):
    cfg, seen = rig
    more_photos(cfg)
    cfg.steps, cfg.region_sweep_every, cfg.holdout_images = 24, 1, 2
    go(cfg)
    rows = sweep_rows(cfg)
    assert len(rows) >= 2 and rows[0]["step"] == 0
    for row in rows:
        assert row["held_pictures"] == 2 and row["pictures"] == 10 and row["train"] and row["held"]
    held = RS.pick_holdout(list(items(cfg).values()), 2)
    trained = {n for b in seen.batches for n in b}
    assert held and not trained & {Path(h).name for h in held}  # the held-out photos were never trained on
    log = log_of(cfg)
    assert "Region sweep on: 10 training pictures and 2 held-out" in log and "fixed hidden shares" in log
    assert "no saved state" not in log
    state = json.loads((job(cfg) / "region_sweep.json").read_text(encoding="utf-8"))
    assert state["base"] and len(state["held"]) == 2
    for base in state["base"].values():  # a reading per level: [per-region readings, the regions' cells]
        assert len(base) == 3 and all(len(r[0]) == 6 and len(r[1]) == 6 for r in base)
        assert all(0.0 <= v for r in base for v in r[0])


def test_a_run_with_maps_and_sweeps_trains_exactly_the_same_steps_and_lora(rig, parsed):
    cfg, seen = rig
    cfg.steps = 6
    go(cfg)
    plain = snapshot(seen)
    watched = dataclasses.replace(cfg, job_name="watched", training_maps=True, training_maps_every=2,
                                  region_sweep_every=1, training_maps_trigger_off=True)
    go(watched)
    got = snapshot(seen)
    same_steps(plain, got)
    assert got.batches == plain.batches
    assert status(watched)["losses"] == status(cfg)["losses"]
    assert equal_files(job(cfg) / "job.safetensors", job(watched) / "watched.safetensors")
    assert TM.read(job(watched)) and sweep_rows(watched, "region_sweep.jsonl")


def test_a_resumed_run_reads_its_first_sweep_back(rig, parsed):
    cfg, _ = rig
    cfg.steps, cfg.save_state, cfg.save_state_every, cfg.keep_states = 4, True, 4, 0
    cfg.region_sweep_every = 1
    go(cfg)
    before = json.loads((job(cfg) / "region_sweep.json").read_text(encoding="utf-8"))
    assert before["base"] and sweep_rows(cfg)[0]["step"] == 0
    again = dataclasses.replace(cfg, steps=8, resume_state=str(job(cfg) / "state_000004"))
    go(again)
    after = json.loads((job(cfg) / "region_sweep.json").read_text(encoding="utf-8"))
    assert after["base"] == before["base"]  # every picture is still read against its own first sweep
    log = log_of(cfg)
    assert "no saved state for this resume" not in log
    assert max(r["step"] for r in sweep_rows(cfg)) > 4 and not after["late"]


def test_a_race_one_after_another_runs_its_sweeps(rig, parsed, monkeypatch):
    cfg, _ = rig
    cfg.region_sweep_every = 1
    race(cfg, monkeypatch, [{"name": "a", "learning_rate": 2e-3}, {"name": "b", "caption_dropout": 0.5}])
    for i in (0, 1):
        rows = sweep_rows(cfg, f"region_sweep.race{i}.jsonl")
        assert rows and rows[0]["step"] == 0 and rows[0]["config"] == "ab"[i]
    log = log_of(cfg)
    assert "Region sweeps in the race" in log and "could not start" not in log
    assert "fixed hidden shares" in log
    assert not TM.read(job(cfg))  # (the training maps stay off in a race, for everybody)
