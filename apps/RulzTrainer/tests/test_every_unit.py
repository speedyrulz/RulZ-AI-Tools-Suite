"""Each interval's own unit (steps | epochs): save_every_unit, save_state_every_unit, sample_every_unit and
probe_every_unit say what save_every, save_state_every, sample_every and probe_every count (until 4.145.0 one
every_unit said it for all four: a config that still has it gives each interval that unit). The config holds the
user's numbers; the trainer turns epochs into steps once, from its first batcher (Trainer._every_to_steps); the
estimates, the check run and the out-of-memory restart read the units too. No GPU, no model."""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from rulztrainer import checkrun, oom_recovery  # noqa: E402
from rulztrainer.app import estimates as E  # noqa: E402
from rulztrainer.config import EVERY_KEYS, TrainConfig  # noqa: E402
from rulztrainer.trainer import Trainer  # noqa: E402

UNITS = tuple(EVERY_KEYS.values())


def test_each_interval_has_its_own_unit_and_the_default_is_steps():
    assert EVERY_KEYS == {"save_every": "save_every_unit", "save_state_every": "save_state_every_unit",
                          "sample_every": "sample_every_unit", "probe_every": "probe_every_unit"}
    cfg = TrainConfig(save_every=250, probe_every=0)
    assert all(getattr(cfg, u) == "steps" for u in UNITS)
    assert not hasattr(cfg, "every_unit")
    assert cfg.every_in_steps("save_every", 17) == 250 and cfg.every_in_steps("probe_every", 17) == 0


def test_epochs_become_steps_with_at_least_one_and_zero_stays_off():
    cfg = TrainConfig(save_every=2, save_every_unit="epochs", sample_every=1, sample_every_unit="epochs",
                      probe_every=0, probe_every_unit="epochs")
    assert cfg.every_in_steps("save_every", 170) == 340
    assert cfg.every_in_steps("sample_every", 0) == 1  # (no epoch length known: one step)
    assert cfg.every_in_steps("probe_every", 170) == 0


def test_one_interval_in_epochs_leaves_the_others_in_steps():
    cfg = TrainConfig(save_every=2, save_every_unit="epochs", sample_every=250, probe_every=25)
    assert cfg.every_in_steps("save_every", 100) == 200
    assert cfg.every_in_steps("sample_every", 100) == 250 and cfg.every_in_steps("probe_every", 100) == 25
    assert cfg.every_text("save_every") == "2 epochs" and cfg.every_text("probe_every") == "25 steps"
    assert TrainConfig(save_every=1, save_every_unit="epochs").every_text("save_every") == "1 epoch"


def test_each_unit_is_checked_and_only_the_probes_must_be_steps_in_a_race():
    for unit in UNITS:
        with pytest.raises(ValueError, match=unit):
            TrainConfig(**{unit: "minutes"}).validate()
    with pytest.raises(ValueError, match="probe_every_unit"):
        TrainConfig(probe_every_unit="epochs", race=True).validate()
    # (the race's own checks come after: a save counted in epochs is not what they refuse)
    try:
        TrainConfig(save_every_unit="epochs", sample_every_unit="epochs", race=True).validate()
    except ValueError as e:
        assert "_every_unit" not in str(e)


def test_the_units_round_trip_through_the_config_file(tmp_path):
    cfg = TrainConfig(save_every=2, save_every_unit="epochs", probe_every=25)
    cfg.save(tmp_path / "config.yaml")
    back = TrainConfig.load(tmp_path / "config.yaml")
    assert back.save_every_unit == "epochs" and back.save_every == 2 and back.probe_every_unit == "steps"


@pytest.mark.parametrize("old", ["epochs", "steps"])
def test_a_config_with_the_one_unit_of_before_gives_it_to_each_interval(tmp_path, old):
    text = f"save_every: 2\nsample_every: 3\nevery_unit: {old}\n"
    (tmp_path / "old.yaml").write_text(text, encoding="utf-8")
    for cfg in (TrainConfig.load(tmp_path / "old.yaml"), TrainConfig.load_report(tmp_path / "old.yaml")[0],
                TrainConfig.parse_report(text)[0], TrainConfig.from_dict({"save_every": 2, "every_unit": old})):
        assert all(getattr(cfg, u) == old for u in UNITS), cfg
    # the old key is not reported as an unknown one, and a unit given in the file wins over it
    _, missing, unknown = TrainConfig.parse_report(text + "probe_every_unit: steps\n")
    assert unknown == [] and "every_unit" not in missing
    assert TrainConfig.parse_report(text + "probe_every_unit: steps\n")[0].probe_every_unit == "steps"
    assert TrainConfig.upgrade({"save_every": 2}) == {"save_every": 2}


def _trainer(cfg, steps_per_epoch, tmp_path):
    t = SimpleNamespace(cfg=cfg, status=SimpleNamespace(update=lambda **kw: t.updates.append(kw)), updates=[])
    t._maps_epoch_steps = lambda copies=None: (steps_per_epoch, 1)
    return t


def test_the_trainer_converts_once_on_the_live_config_and_logs_it(tmp_path, caplog):
    cfg = TrainConfig(save_every=2, save_state_every=0, sample_every=1, probe_every=3,
                      **{u: "epochs" for u in UNITS})
    t = _trainer(cfg, 170, tmp_path)
    with caplog.at_level(logging.INFO):
        Trainer._every_to_steps(t, cfg)
    assert (cfg.save_every, cfg.save_state_every, cfg.sample_every, cfg.probe_every) == (340, 0, 170, 510)
    assert all(getattr(cfg, u) == "steps" for u in UNITS)
    assert "saves every 2 epochs = 340 steps" in caplog.text.lower() and t.updates == [{"steps_per_epoch": 170}]
    Trainer._every_to_steps(t, cfg)  # a later batcher (a resolution step-up) does not convert again
    assert cfg.save_every == 340


def test_the_trainer_converts_only_the_intervals_counted_in_epochs(tmp_path, caplog):
    cfg = TrainConfig(save_every=2, save_every_unit="epochs", sample_every=250, probe_every=25)
    t = _trainer(cfg, 170, tmp_path)
    with caplog.at_level(logging.INFO):
        Trainer._every_to_steps(t, cfg)
    assert (cfg.save_every, cfg.sample_every, cfg.probe_every) == (340, 250, 25)
    assert "samples" not in caplog.text.lower() and "probes" not in caplog.text.lower()


def test_the_trainer_leaves_steps_alone(tmp_path):
    cfg = TrainConfig(save_every=250)
    t = _trainer(cfg, 170, tmp_path)
    Trainer._every_to_steps(t, cfg)
    assert cfg.save_every == 250 and t.updates == []


def test_the_state_interval_of_a_restart_follows_its_own_unit():
    assert oom_recovery.state_interval({"save_every": 100}) == 100
    cfg = {"save_every": 2, "save_every_unit": "epochs"}
    assert oom_recovery.state_interval(cfg, {"steps_per_epoch": 30}) == 60
    assert oom_recovery.state_interval({**cfg, "save_state_every": 3}, {"steps_per_epoch": 30}) == 3  # (in steps)
    assert oom_recovery.state_interval({**cfg, "save_state_every": 3, "save_state_every_unit": "epochs"},
                                       {"steps_per_epoch": 30}) == 90
    assert oom_recovery.state_interval(cfg, {}) == 0
    # a run started before 4.148.0: its config has the one unit
    assert oom_recovery.state_interval({"save_every": 2, "every_unit": "epochs"}, {"steps_per_epoch": 30}) == 60


def test_the_check_run_always_counts_in_steps():
    plain = checkrun.plain_settings({"every_unit": "epochs"}, 20)
    assert all(plain[u] == "steps" for u in UNITS) and plain["save_every"] == 0
    assert "every_unit" not in plain


def test_the_disk_estimate_counts_epochs_from_the_dataset_folder(tmp_path):
    pictures = tmp_path / "photos"
    pictures.mkdir()
    for i in range(10):
        (pictures / f"p{i}.png").write_bytes(b"x")
    cfg = TrainConfig(job_name="est", steps=1000, device="cuda:0", output_dir=str(tmp_path), dataset_dir=str(pictures),
                      save_every_unit="epochs", save_every=5, keep_checkpoints=0, sample_every=0, save_state=False)
    assert E.approx_steps_per_epoch(cfg) == 10
    done = tmp_path / "old_run"
    done.mkdir()
    (done / "old_run_000050.safetensors").write_bytes(b"x" * 1000)
    rec = {"id": "old_run", "job": "old_run", "arch": cfg.arch_name(), "state": "done", "source": None,
           "config_all": {**cfg.to_dict(), "save_every_unit": "steps", "save_every": 250},
           "clock": {"rows": [[0, 0.0, 0.0], [400, 800.0, 880.0]]}}
    out = E.estimate(cfg, None, records=[rec], job_dir_of=lambda r, rs: done,
                     gpu_rows=[{"index": 0, "name": "T", "total": 24576}], free_bytes=lambda p: (10 * E.GIB, "T:"))
    assert "21 checkpoints" in out["disk"]["text"], out["disk"]  # 1000 steps / (5 epochs x 10 steps) + the final one


def test_an_old_record_reads_its_one_unit_for_each_interval():
    assert E.value({"every_unit": "epochs"}, "probe_every_unit") == "epochs"
    assert E.value({"every_unit": "epochs", "probe_every_unit": "steps"}, "probe_every_unit") == "steps"
    assert E.value({}, "save_every_unit") == "steps"


def test_the_training_maps_interval_has_its_own_unit():
    """Training maps' Every N: steps, or epochs of the dataset; 0 is one epoch in either unit (since 4.148.0)."""
    assert TrainConfig().training_maps_every_unit == "steps"
    assert TrainConfig(training_maps_every=7).training_maps_steps(40) == 7
    assert TrainConfig(training_maps_every=2, training_maps_every_unit="epochs").training_maps_steps(40) == 80
    assert TrainConfig(training_maps_every=0, training_maps_every_unit="epochs").training_maps_steps(40) == 40
    assert TrainConfig(training_maps_every=0).training_maps_steps(0) == 1
    with pytest.raises(ValueError, match="training_maps_every_unit"):
        TrainConfig(training_maps_every_unit="days").validate()
    # (the old every_unit never counted the training maps: an old file keeps them in steps)
    assert TrainConfig.from_dict({"every_unit": "epochs", "training_maps_every": 5}).training_maps_every_unit == "steps"


def test_the_region_sweeps_count_epochs_or_steps():
    """Region sweep every N: epochs by default (as before 4.148.0), or steps; 0 with held-out photos is one epoch."""
    assert TrainConfig().region_sweep_every_unit == "epochs"
    cfg = TrainConfig(region_sweep_every=3)
    assert cfg.region_sweep_steps(40) == 120 and cfg.region_sweep_text() == "3 epochs"
    cfg = TrainConfig(region_sweep_every=300, region_sweep_every_unit="steps")
    assert cfg.region_sweep_steps(40) == 300 and cfg.region_sweep_text() == "300 steps"
    cfg = TrainConfig(region_sweep_every=0, region_sweep_every_unit="steps")
    assert cfg.region_sweep_steps(40) == 40 and cfg.region_sweep_text() == "1 epoch"
    with pytest.raises(ValueError, match="region_sweep_every_unit"):
        TrainConfig(region_sweep_every_unit="hours").validate()
    # (an old config, every_unit included, keeps its sweeps in epochs)
    assert TrainConfig.from_dict({"every_unit": "steps", "region_sweep_every": 2}).region_sweep_every_unit == "epochs"
