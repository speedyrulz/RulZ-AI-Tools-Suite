"""The trainer's first checks (Trainer._run before it reads any model): the model link's download first, then the edit
run's settings and refusals, Wan 2.2 A14B's settings and refusals, TrainConfig.validate(), then the Merge LoRAs files and
the training state. Pinned before release 2 of phase 3, server stage 3b moved the middle four into
rulztrainer.runplan.first_checks (which the new UI's blocking() runs on a copy of the config), unchanged after it. No
model is read: every step is a stand-in that records its turn."""
import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import lora_merge, runplan  # noqa: E402
from rulztrainer import trainer as T  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


class Stop(Exception):
    pass


@pytest.fixture
def steps(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(runplan, "edit_run_settings", lambda cfg: calls.append("edit settings") or ["edit note"])
    monkeypatch.setattr(runplan, "check_edit_settings", lambda cfg: calls.append("edit refusals"))
    monkeypatch.setattr(runplan, "expert_pair_settings", lambda cfg, arch=None: calls.append("expert pair") or [
        "pair note"])
    monkeypatch.setattr(TrainConfig, "validate", lambda self: calls.append("validate"))
    monkeypatch.setattr(lora_merge, "rows", lambda cfg: calls.append("merge rows") or [])

    def state(cfg, must_exist=True):
        calls.append("state paths")
        raise Stop

    monkeypatch.setattr(runplan, "check_state_paths", state)
    return calls


def trainer(cfg: TrainConfig, calls: list):
    t = object.__new__(T.Trainer)  # (no __init__: nothing is loaded)
    t.cfg = cfg
    t._materialize_link = lambda c: calls.append("model link")
    return t


def test_run_checks_in_this_order(steps, caplog):
    cfg = TrainConfig(transformer_link="https://civitai.com/models/1?modelVersionId=2", model_arch="krea2",
                      model_source="files")
    with caplog.at_level(logging.INFO, logger="rulztrainer"), pytest.raises(Stop):
        trainer(cfg, steps)._run()
    assert steps == ["model link", "edit settings", "edit refusals", "expert pair", "validate", "merge rows",
                     "state paths"]
    assert [r.getMessage() for r in caplog.records if r.getMessage() in ("edit note", "pair note")] == [
        "edit note", "pair note"]


def test_no_link_no_download(steps):
    with pytest.raises(Stop):
        trainer(TrainConfig(), steps)._run()
    assert steps[0] == "edit settings"


def test_a_refusal_stops_the_run_as_it_was_raised(steps, monkeypatch):
    def refuse(cfg):
        steps.append("edit refusals")
        raise ValueError("Edit training does not support finetune")

    monkeypatch.setattr(runplan, "check_edit_settings", refuse)
    with pytest.raises(ValueError, match="^Edit training does not support finetune$"):
        trainer(TrainConfig(), steps)._run()
    assert steps == ["edit settings", "edit refusals"]
