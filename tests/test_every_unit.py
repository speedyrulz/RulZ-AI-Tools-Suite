"""every_unit (steps | epochs): what save_every, save_state_every, sample_every and probe_every count. The config
holds the user's numbers; the trainer turns epochs into steps once, from its first batcher (Trainer._every_to_steps);
the estimates, the check run and the out-of-memory restart read the unit too. No GPU, no model."""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from rulztrainer import checkrun, oom_recovery  # noqa: E402
from rulztrainer.app import estimates as E  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.trainer import Trainer  # noqa: E402


def test_the_default_is_steps_and_the_helper_leaves_steps_alone():
    cfg = TrainConfig()
    assert cfg.every_unit == "steps"
    assert cfg.every_in_steps(250, 17) == 250 and cfg.every_in_steps(0, 17) == 0


def test_epochs_become_steps_with_at_least_one_and_zero_stays_off():
    cfg = TrainConfig(every_unit="epochs")
    assert cfg.every_in_steps(2, 170) == 340
    assert cfg.every_in_steps(1, 0) == 1  # (no epoch length known: one step)
    assert cfg.every_in_steps(0, 170) == 0


def test_the_unit_is_checked_and_a_race_counts_in_steps():
    with pytest.raises(ValueError, match="every_unit"):
        TrainConfig(every_unit="minutes").validate()
    with pytest.raises(ValueError, match="race"):
        TrainConfig(every_unit="epochs", race=True).validate()


def test_the_unit_round_trips_through_the_config_file(tmp_path):
    cfg = TrainConfig(every_unit="epochs", save_every=2)
    cfg.save(tmp_path / "config.yaml")
    back = TrainConfig.load(tmp_path / "config.yaml")
    assert back.every_unit == "epochs" and back.save_every == 2


def _trainer(cfg, steps_per_epoch, tmp_path):
    t = SimpleNamespace(cfg=cfg, status=SimpleNamespace(update=lambda **kw: t.updates.append(kw)), updates=[])
    t._maps_epoch_steps = lambda copies=None: (steps_per_epoch, 1)
    return t


def test_the_trainer_converts_once_on_the_live_config_and_logs_it(tmp_path, caplog):
    cfg = TrainConfig(every_unit="epochs", save_every=2, save_state_every=0, sample_every=1, probe_every=3)
    t = _trainer(cfg, 170, tmp_path)
    with caplog.at_level(logging.INFO):
        Trainer._every_to_steps(t, cfg)
    assert (cfg.save_every, cfg.save_state_every, cfg.sample_every, cfg.probe_every) == (340, 0, 170, 510)
    assert cfg.every_unit == "steps"
    assert "saves every 2 epochs = 340 steps" in caplog.text.lower() and t.updates == [{"steps_per_epoch": 170}]
    Trainer._every_to_steps(t, cfg)  # a later batcher (a resolution step-up) does not convert again
    assert cfg.save_every == 340


def test_the_trainer_leaves_steps_alone(tmp_path):
    cfg = TrainConfig(save_every=250)
    Trainer._every_to_steps(_trainer(cfg, 170, tmp_path), cfg)
    assert cfg.save_every == 250


def test_the_state_interval_of_a_restart_follows_the_unit():
    assert oom_recovery.state_interval({"save_every": 100}) == 100
    cfg = {"save_every": 2, "every_unit": "epochs"}
    assert oom_recovery.state_interval(cfg, {"steps_per_epoch": 30}) == 60
    assert oom_recovery.state_interval({**cfg, "save_state_every": 3}, {"steps_per_epoch": 30}) == 90
    assert oom_recovery.state_interval(cfg, {}) == 0


def test_the_check_run_always_counts_in_steps():
    plain = checkrun.plain_settings({"every_unit": "epochs"}, 20)
    assert plain["every_unit"] == "steps" and plain["save_every"] == 0


def test_the_disk_estimate_counts_epochs_from_the_dataset_folder(tmp_path):
    pictures = tmp_path / "photos"
    pictures.mkdir()
    for i in range(10):
        (pictures / f"p{i}.png").write_bytes(b"x")
    cfg = TrainConfig(job_name="est", steps=1000, device="cuda:0", output_dir=str(tmp_path), dataset_dir=str(pictures),
                      every_unit="epochs", save_every=5, keep_checkpoints=0, sample_every=0, save_state=False)
    assert E.approx_steps_per_epoch(cfg) == 10
    done = tmp_path / "old_run"
    done.mkdir()
    (done / "old_run_000050.safetensors").write_bytes(b"x" * 1000)
    rec = {"id": "old_run", "job": "old_run", "arch": cfg.arch_name(), "state": "done", "source": None,
           "config_all": {**cfg.to_dict(), "every_unit": "steps", "save_every": 250},
           "clock": {"rows": [[0, 0.0, 0.0], [400, 800.0, 880.0]]}}
    out = E.estimate(cfg, None, records=[rec], job_dir_of=lambda r, rs: done,
                     gpu_rows=[{"index": 0, "name": "T", "total": 24576}], free_bytes=lambda p: (10 * E.GIB, "T:"))
    assert "21 checkpoints" in out["disk"]["text"], out["disk"]  # 1000 steps / (5 epochs x 10 steps) + the final one
