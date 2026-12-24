"""race_plan: the light, torch-free planning of a race (settings, values, run names, per-run configs, the spec the WebUI
and the Fleet pass around), and that race.py gives the same output through it. No GPU."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from rulzmusic import race, race_plan  # noqa: E402


def base(**over):
    cfg = {"family": "acestep15", "dataset": "ds", "output_dir": "output/my-race", "name": "my-race",
           "model": {"variant": "base", "rank": 8, "alpha": 16.0, "max_seconds": 30.0},
           "train": {"steps": 100, "lr": 1e-4, "timestep_mode": "reference"},
           "samples": {"every": 25}, "probes": {"seeds": 2, "held_out": [], "scores": ["clap"]}}
    cfg.update(over)
    return cfg


def test_a_fresh_import_loads_no_torch_and_no_family_stage():
    code = ("import sys; sys.path.insert(0, %r); import rulzmusic.race_plan as p; "
            "p.validate('rank', ['8', '16'], 'acestep15'); p.run_names(set(), 'r', 'lr', [0.1, 0.2]); "
            "bad = [m for m in sys.modules if m == 'torch' or m.startswith(('torch.', 'rulzmusic.families', "
            "'rulzmusic.train', 'rulzmusic.webui.runconfig'))]; print(json.dumps(bad) if False else bad)"
            % str(APP))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def test_the_acestep_adapter_table_equals_the_stages():
    from rulzmusic.families.acestep15.stage import ADAPTERS

    assert race_plan.family_adapters("acestep15") == ADAPTERS
    assert race.family_adapters("acestep15") == ADAPTERS  # race.py re-exports the same function


def test_validate_parses_and_says_what_is_wrong():
    assert race_plan.validate("rank", ["8", 16.0], "acestep15") == [8, 16]
    assert race_plan.validate("adapter", ["lora", "lokr@1e-3"], "acestep15") == [
        {"adapter": "lora", "lr": None}, {"adapter": "lokr", "lr": 0.001}]
    assert race_plan.validate("adapter", [{"adapter": "LoRA"}, "lokr"], "acestep15")[0] == {"adapter": "lora", "lr": None}
    for setting, values, needle in [("nope", ["1", "2"], "Unknown race setting"), ("rank", ["8"], "needs 2 to 4"),
                                    ("rank", ["1", "2", "3", "4", "5"], "needs 2 to 4"), ("rank", ["8", "8.0"], "twice"),
                                    ("rank", ["8", "x"], "not a number"), ("rank", ["8", "1.5"], "whole number"),
                                    ("lr", ["1e-4", "-1"], "above 0"), ("adapter", ["lora", "dora"], "not an adapter"),
                                    ("timestep_mode", ["reference", "x"], "timestep mode")]:
        with pytest.raises(ValueError, match=needle):
            race_plan.validate(setting, values, "acestep15")


def test_run_names_equal_race_pys_for_the_same_inputs(tmp_path):
    cases = [("lr", ["1e-4", "2e-4"]), ("rank", ["8", "16", "32"]), ("adapter", ["lora", "lokr@1e-3", "lokr@2e-3"]),
             ("timestep_mode", ["reference", "uniform"]), ("max_seconds", ["30", "45.5"])]
    long = "a-very-long-race-name-for-testing-the-truncation-rule-xyz"
    for setting, raw in cases:
        values = race.parse_values(setting, ",".join(raw))
        for name in ("my-race", long, "x"):
            assert race_plan.run_names(set(), name, setting, values) == race._run_names(tmp_path, name, setting, values)
    values = race.parse_values("adapter", "lora, lokr@1e-3, lokr@2e-3")
    names = race_plan.run_names(set(), long, "adapter", values)
    assert [n.rsplit("-adapter-", 1)[1] for n in names] == ["lora", "lokr-0p001", "lokr-0p002"]
    assert all(len(n) <= 64 for n in names)


def test_taken_names_are_refused_as_a_set_or_a_function(tmp_path):
    values = race.parse_values("lr", "1e-4, 2e-4")
    assert race_plan.run_names({"other"}, "r", "lr", values) == ["r-lr-0p0001", "r-lr-0p0002"]
    with pytest.raises(ValueError, match="already in use"):
        race_plan.run_names({"r-lr-0p0002"}, "r", "lr", values)
    with pytest.raises(ValueError, match="r-lr-0p0001 is already in use"):
        race_plan.run_names(lambda n: n.endswith("0001"), "r", "lr", values)
    (tmp_path / "r-lr-0p0001").mkdir()
    (tmp_path / "r-lr-0p0001" / "x").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="already in use"):
        race._run_names(tmp_path, "r", "lr", values)  # race.py's wrapper checks the disk
    assert race_plan.run_names(set(), "r", "lr", values) == race._run_names(tmp_path / "free", "r", "lr", values)


def test_run_configs_apply_the_setting_and_name_each_run():
    values = race_plan.validate("rank", ["8", "16"], "acestep15")
    names = race_plan.run_names(set(), "my-race", "rank", values)
    configs = race_plan.run_configs(base(), "rank", values, names)
    assert [c["name"] for c in configs] == names == ["my-race-rank-8", "my-race-rank-16"]
    assert [c["model"]["rank"] for c in configs] == [8, 16] and [c["model"]["alpha"] for c in configs] == [16, 32]
    assert [c["output_dir"] for c in configs] == names  # the bare name unless a function places it
    placed = race_plan.run_configs(base(), "rank", values, names, output_dir=lambda n: f"output/{n}")
    assert [c["output_dir"] for c in placed] == [f"output/{n}" for n in names]
    assert base()["model"]["rank"] == 8  # the base is untouched
    with pytest.raises(ValueError, match="one run name per value"):
        race_plan.run_configs(base(), "rank", values, names[:1])


def test_race_py_writes_what_run_configs_gives(tmp_path, monkeypatch):
    from rulzmusic import probes

    monkeypatch.setattr(probes, "held_out_songs", lambda dataset, config_value=None, exclude=None: list(config_value or []))
    folder = race.make_race(tmp_path, "my-race", "lr", race.parse_values("lr", "1e-4, 2e-4"), base())
    import yaml

    spec = race_plan.race_spec(base(), "my-race", "lr", ["1e-4", "2e-4"], set())
    on_disk = {r["name"]: yaml.safe_load((Path(r["job_dir"]) / "config.yaml").read_text(encoding="utf-8"))
               for r in race.read_race(folder)["runs"]}
    assert list(on_disk) == [r["name"] for r in spec["runs"]]
    for run in spec["runs"]:
        written = dict(on_disk[run["name"]])
        written.pop("output_dir")  # make_race places the folder; the spec leaves the bare name
        assert written.pop("exclude") == [] and written.pop("trim") == {}  # make_race fixes the songs, as it does held_out
        assert written == {k: v for k, v in run["config"].items() if k != "output_dir"}


def test_race_spec_is_plain_data_and_checks_what_make_race_checks():
    spec = race_plan.race_spec(base(), "my-race", "rank", ["8", "16"], {"unrelated"})
    assert set(spec) == {"name", "setting", "values", "runs"} and spec["values"] == [8, 16]
    assert [r["name"] for r in spec["runs"]] == ["my-race-rank-8", "my-race-rank-16"]
    json.dumps(spec)  # plain data: the Fleet stores and sends it
    with pytest.raises(ValueError, match="race folder"):
        race_plan.race_spec(base(), "my-race", "rank", ["8", "16"], {"my-race"})
    with pytest.raises(ValueError, match="already in use"):
        race_plan.race_spec(base(), "my-race", "rank", ["8", "16"], lambda n: n == "my-race-rank-16")
    with pytest.raises(ValueError, match="Probes and scores"):
        race_plan.race_spec(base(probes=None), "my-race", "rank", ["8", "16"], set())
    with pytest.raises(ValueError, match="letters, digits"):
        race_plan.race_spec(base(), "bad name", "rank", ["8", "16"], set())
    with pytest.raises(ValueError, match="needs 2 to 4"):
        race_plan.race_spec(base(), "my-race", "rank", ["8"], set())
    with pytest.raises(ValueError, match="variant"):  # a value the model refuses
        race_plan.race_spec(base(model={"variant": "turbo", "rank": 8}), "my-race", "rank", ["8", "16"], set())


def test_the_race_py_make_helper_checks_the_reserved_names_before_it_writes(tmp_path, monkeypatch):
    from rulzmusic import probes

    monkeypatch.setattr(probes, "held_out_songs", lambda dataset, config_value=None, exclude=None: list(config_value or []))
    root = tmp_path / "output"
    req = {"output_root": str(root), "name": "r1", "setting": "lr", "values": ["1e-4", "2e-4"], "config": base()}
    wrong = dict(req, runs=["r1-lr-0p0001", "other"])
    with pytest.raises(ValueError, match="nothing was started"):
        race.make_from_request(wrong)
    assert not root.exists()
    done = race.make_from_request(dict(req, runs=["r1-lr-0p0001", "r1-lr-0p0002"]))
    assert done == {"race": "r1", "runs": ["r1-lr-0p0001", "r1-lr-0p0002"]}
    with pytest.raises(ValueError, match="already in use"):
        race.make_from_request(dict(req, runs=done["runs"]))


def test_the_make_helper_drops_a_race_key_in_the_base_config_and_can_dry_run(tmp_path, monkeypatch):
    import yaml
    from rulzmusic import probes

    monkeypatch.setattr(probes, "held_out_songs", lambda dataset, config_value=None, exclude=None: list(config_value or []))
    root = tmp_path / "output"
    runs = ["r1-lr-0p0001", "r1-lr-0p0002"]
    req = {"output_root": str(root), "name": "r1", "setting": "lr", "values": ["1e-4", "2e-4"],
           "config": dict(base(), race={"name": "r1"}), "runs": runs}
    assert race.make_from_request(dict(req, dry_run=True)) == {"race": "r1", "runs": runs, "dry_run": True}
    assert not root.exists()  # nothing written
    with pytest.raises(ValueError, match="needs the reserved run names"):
        race.make_from_request({k: v for k, v in dict(req, dry_run=True).items() if k != "runs"})
    assert race.make_from_request(req)["runs"] == runs
    for name in runs:
        written = yaml.safe_load((root / name / "config.yaml").read_text(encoding="utf-8"))
        assert "race" not in written  # a trainer's RunConfig refuses the key
    assert "race" not in race.read_race(root / "r1")["base"]
