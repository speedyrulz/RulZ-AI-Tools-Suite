"""A run recorded, or a page saved, by an older version: every_unit (one unit for all intervals, until 4.145.0) and the
optimizers removed in 4.159.0 are carried over by Open in Train tab, Queue again and a page reload, as Load does."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer.config import EVERY_KEYS, TrainConfig  # noqa: E402


def _old_config() -> dict:
    data = TrainConfig(job_name="zz_audit_old_run", save_every=10, sample_every=5, probe_every=1).to_dict()
    for unit in EVERY_KEYS.values():
        del data[unit]
    return {**data, "every_unit": "epochs", "optimizer": "keel"}


def test_open_in_train_keeps_the_old_unit_and_optimizer():
    rec = {"id": "a", "job": "zz_audit_old_run", "config_all": _old_config(), "started": 1}
    plan = webui.run_again_config(rec, [rec], set())
    cfg = plan["config"]
    assert [getattr(cfg, unit) for unit in EVERY_KEYS.values()] == ["epochs"] * len(EVERY_KEYS)
    assert cfg.optimizer == "keel5"
    assert not any("no longer has" in n for n in plan["notes"])


def test_queue_again_keeps_the_old_unit_and_optimizer():
    rec = {"id": "a", "job": "zz_audit_old_run", "config_all": _old_config(), "started": 1}
    [(_, _, job, config)] = list(webui.again_runs([rec], [rec], "", ""))
    cfg = webui.again_variant(rec, job, config, set())[2]
    assert (cfg.save_every, cfg.save_every_unit, cfg.optimizer) == (10, "epochs", "keel5")


def test_a_page_saved_by_an_older_version_keeps_them(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "FORM_FILE", tmp_path / "form.json")
    webui.FORM_FILE.write_text(json.dumps({"form": {"every_unit": "epochs", "save_every": 10, "optimizer": "automagic4"}}),
                               encoding="utf-8")
    form = webui.load_form_state()["form"]
    assert form["save_every_unit"] == form["probe_every_unit"] == "epochs"
    assert form["optimizer"] == "automagic5"
