"""A step whose loss is not finite leaves the charts' other loss lines readable: the identity loss skips it, the sound's
and Ostris MGIT's feature loss repeat their last value (one value per step, as the main loss does), and the classic
Monitor's smoothing reads past such a point in an older run's status. The real loop on the tiny models."""
import dataclasses
import json
import math
import random
from pathlib import Path

import pytest
import torch

from rulztrainer import dataset as D
from rulztrainer import trainer as T
from rulztrainer.regions import RegionMap
from test_ltx2_training import rig as sound_rig  # noqa: F401
from test_mgit_step import MGIT, checkpoint, go, one_thread, rig as mgit_rig, status  # noqa: F401
from test_run_safety import _go, _status, rig  # noqa: F401


def _broken_at(monkeypatch, owner, name, call, breaks):
    """owner.name with its result number `call` put through `breaks`."""
    real, calls = getattr(owner, name), [0]

    def fn(*a, **k):
        out = real(*a, **k)
        calls[0] += 1
        return breaks(out) if calls[0] == call else out

    monkeypatch.setattr(owner, name, fn)


class IdLoss:
    """An identity loss that reads 1, 2, ... and is broken on its third step."""

    def __init__(self):
        self.rng, self.n_eligible, self.calls = random.Random(0), 0, 0

    def pick_ref(self):
        return None

    def __call__(self, noised, pred, sigma, meta, ref):
        self.calls += 1
        return pred.float().mean() * (float("nan") if self.calls == 3 else 0.0) + float(self.calls), len(meta)


def test_a_broken_step_is_left_out_of_the_identity_loss_line(rig, monkeypatch, caplog):
    cfg, _, _ = rig
    real = T.load_batch

    def load(batch, c, rng, **k):
        got = real(batch, c, rng, **k)
        h, w = got[0].shape[-2:]
        flat = torch.ones(len(batch), 1, h, w)
        meta = [RegionMap(flat[0], flat[0] < 0, None, None, True) for _ in batch]
        return D.LoadedBatch((*got[:3], D.RegionBatch(flat, flat < 0, meta, [str(it.text_path) for it in batch])))

    monkeypatch.setattr(T, "load_batch", load)
    monkeypatch.setattr(T.Trainer, "_make_id_loss", lambda self: IdLoss())
    monkeypatch.setattr(T, "idloss_weight", lambda w: 0.1)
    with caplog.at_level("INFO", logger="rulztrainer"):
        tr = _go(cfg)
    st = _status(cfg)
    assert st["step"] == 6 and st["skipped_steps"] == 1  # the step itself was left out, as before
    assert st["id_losses"] == [[1, 1.0], [2, 2.0], [4, 4.0], [5, 5.0], [6, 6.0]] and st["id_loss"] == 6.0
    assert tr.id_count == 6  # (it was measured: its time counts for the log's average)
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("step 5/"))
    assert "id loss 3.0000" in line and "nan" not in line  # the mean of 1, 2, 4 and 5


def test_a_broken_step_repeats_the_sound_losss_last_value(sound_rig, monkeypatch):
    cfg = sound_rig(["a.mp4"])
    _broken_at(monkeypatch, T, "noise_audio", 3, lambda out: (out[0], out[1] * float("nan")))
    T.Trainer(cfg).run()
    st = json.loads((Path(cfg.output_dir) / "job" / "status.json").read_text(encoding="utf-8"))
    sound = st["audio_losses"]
    assert st["step"] == 4 and st["skipped_steps"] == 1 and len(sound) == 4
    assert all(math.isfinite(v) and v > 0 for v in sound) and sound[2] == sound[1] != sound[3]
    assert st["audio_loss"] == sound[-1]


def test_a_broken_step_repeats_the_feature_losss_last_value(mgit_rig, monkeypatch):
    cfg, _ = mgit_rig
    cfg.steps = 5
    _broken_at(monkeypatch, type(MGIT), "loss_map", 3, lambda out: (out[0], out[1] * float("nan")))
    T.Trainer(dataclasses.replace(cfg)).run()
    st = status(cfg)
    feature = st["feature_losses"]
    assert st["step"] == 5 and st["skipped_steps"] == 1 and len(feature) == 5
    assert all(math.isfinite(v) for v in feature) and feature[2] == feature[1]


def test_the_classic_charts_smoothing_reads_past_a_broken_point():
    import webui

    nan = float("nan")
    pts = [[1, 0.5], [2, 0.4], [3, nan], [4, None], [5, 0.4], [6, float("inf")], [7, 0.3]]
    out = webui.smoothed(pts, 0.9)
    assert [x for x, _ in out] == [1, 2, 5, 7]
    assert [y for _, y in out] == pytest.approx([0.5, 0.49, 0.481, 0.4629])
    assert webui.smoothed(pts, 0.0) == [[1, 0.5], [2, 0.4], [5, 0.4], [7, 0.3]]
    assert webui.smoothed([[1, nan]], 0.9) == [] == webui.smoothed([], 0.9)
