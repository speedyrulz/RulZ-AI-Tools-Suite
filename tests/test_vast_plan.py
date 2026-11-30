"""music_plan: the inventory and rewriting of a run config for a send to vast.ai (the shape of RulZ AI Trainer's
rulz_plan tests, for MT's RunConfig). No instance, no GPU."""
import json
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "scripts" / "vast"))
sys.path.insert(0, str(APP))
import music_plan  # noqa: E402
from music_plan import MODEL_KEYS, SendPlan, apply, plan_send, remote_ok  # noqa: E402
from rulzmusic import probes, train  # noqa: E402

REMOTE = "models/sent/0123456789ab/"


def make_dataset(root: Path, name="my_songs", songs=3) -> Path:
    d = root / name
    d.mkdir(parents=True)
    for i in range(songs):
        (d / f"song{i}.wav").write_bytes(b"w" * 10)
        (d / f"song{i}.caption.txt").write_text("a song", encoding="utf-8")
    (d / ".rulz_cache" / "x").mkdir(parents=True)
    (d / ".rulz_cache" / "x" / "a.pt").write_bytes(b"cache")
    (d / ".rulz_prep").mkdir()
    (d / ".rulz_prep" / "report.json").write_text("{}", encoding="utf-8")
    (d / ".hidden.txt").write_bytes(b"h")
    stems = d / ".rulz_stems" / "sub"
    stems.mkdir(parents=True)
    (stems / "song0.wav.vocals.flac").write_bytes(b"fl")
    (stems / "song0.wav.stems.json").write_text("{}", encoding="utf-8")
    (stems / "song0.wav.notes.txt").write_text("no", encoding="utf-8")
    return d


def base_config(dataset: Path, **kw) -> dict:
    cfg = {"family": "acestep15", "dataset": str(dataset), "output_dir": "D:\\runs\\my-style", "name": "my-style",
           "cache_dir": "D:\\cache\\x", "model": {"variant": "base", "hf_cache_dir": "D:\\hf"}, "train": {"steps": 10},
           "resume_from": None, "samples": None, "rights": None, "probes": None}
    cfg.update(kw)
    return cfg


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from strings(k)
            yield from strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from strings(v)


def test_the_plan_has_the_shape_of_rts_and_the_path_keys_match_the_trainers(tmp_path):
    assert {f for f in SendPlan.__dataclass_fields__} == {"datasets", "files", "changes", "blockers", "total_bytes",
                                                          "config", "_rewrites"}
    assert set(train.FILE_KEYS) <= set(MODEL_KEYS) | {"hf_cache_dir"}  # every path the trainer reads is handled
    assert remote_ok(REMOTE + "dit") and not remote_ok("models/sent/../x") and not remote_ok("models/sent/zz/x")


def test_dataset_folder_run_folder_and_pins_with_windows_paths(tmp_path):
    ds = make_dataset(tmp_path)
    (ds / ".rulz_dataset.json").write_text(json.dumps({"rights": {"source": "own", "note": "mine"}}), encoding="utf-8")
    cfg = base_config(ds)
    plan = plan_send(cfg, tmp_path)
    assert not plan.blockers, plan.blockers
    assert len(plan.datasets) == 1 and plan.datasets[0]["name"] == "my_songs" and plan.datasets[0]["kind"] == "folder"
    # 3 songs + 3 captions + the stems that travel (the flac and the .stems.json, not the .txt); no cache, no hidden file
    assert plan.datasets[0]["files"] == 8 and plan.datasets[0]["stems_files"] == 2
    assert plan.datasets[0]["bytes"] == 30 + 3 * len("a song") + 2 + 2
    assert plan.total_bytes == plan.datasets[0]["bytes"]
    out = apply(plan, {})
    assert out["dataset"] == "datasets/my_songs" and out["output_dir"] == "output/my-style"
    assert out["cache_dir"] is None and out["model"]["hf_cache_dir"] is None
    assert out["rights"] == {"source": "own", "note": "mine"}  # pinned: .rulz_dataset.json does not travel
    assert not any("\\" in s for s in strings(out)), [s for s in strings(out) if "\\" in s]  # POSIX strings only
    assert cfg["output_dir"] == "D:\\runs\\my-style" and cfg["cache_dir"] == "D:\\cache\\x"  # the input is untouched
    train.RunConfig.from_dict(out)  # the trainer accepts what the instance gets


def test_a_relative_dataset_is_read_from_the_root_and_unchanged_rights_are_not_a_change(tmp_path):
    make_dataset(tmp_path / "base", "ds")
    cfg = base_config("ds", rights={"source": "unknown", "note": ""})
    plan = plan_send(dict(cfg, dataset="ds"), tmp_path / "base")
    assert not plan.blockers
    assert not [c for c in plan.changes if c["key"] == "rights"]  # the pin equals what is there


def test_held_out_is_pinned_when_null_and_an_empty_list_means_none(tmp_path):
    ds = make_dataset(tmp_path)
    cfg = base_config(ds, samples={}, probes={})
    plan = plan_send(cfg, tmp_path)
    assert not plan.blockers
    out = apply(plan, {})
    assert out["probes"]["held_out"] == []  # 3 songs: none held out, pinned as an empty list
    big = make_dataset(tmp_path, "big", songs=10)
    out = apply(plan_send(base_config(big, samples={}, probes={"held_out": None}), tmp_path), {})
    assert out["probes"]["held_out"] == probes.held_out_songs(big, None) and out["probes"]["held_out"]
    (big / ".rulz_dataset.json").write_text(json.dumps({"held_out": ["song3.wav"]}), encoding="utf-8")
    out = apply(plan_send(base_config(big, samples={}, probes={}), tmp_path), {})
    assert out["probes"]["held_out"] == ["song3.wav"]  # the dataset file's list travels in the config
    explicit = apply(plan_send(base_config(big, samples={}, probes={"held_out": ["song1.wav"]}), tmp_path), {})
    assert explicit["probes"]["held_out"] == ["song1.wav"]
    nothing = apply(plan_send(base_config(big), tmp_path), {})
    assert nothing["probes"] is None  # no probes section: nothing to pin


def test_local_model_folders_upload_or_standard_and_a_checkpoint_must_upload(tmp_path):
    ds = make_dataset(tmp_path)
    dit, vae = tmp_path / "models" / "dit", tmp_path / "models" / "vae"
    for d in (dit, vae):
        d.mkdir(parents=True)
        (d / "model.safetensors").write_bytes(b"m" * 100)
    ckpt = tmp_path / "old" / "checkpoint-000010"
    ckpt.mkdir(parents=True)
    (ckpt / "state.json").write_text("{}", encoding="utf-8")
    cfg = base_config(ds, model={"variant": "base", "dit_dir": str(dit), "vae_dir": str(vae), "text_encoder_dir": ""},
                      resume_from=str(ckpt))
    plan = plan_send(cfg, tmp_path)
    assert not plan.blockers
    by_key = {k: f for f in plan.files for k in f["keys"]}
    assert set(by_key) == {"model.dit_dir", "model.vae_dir", "resume_from"}
    assert by_key["model.dit_dir"]["standard"] and by_key["resume_from"]["standard"] is None
    assert plan.total_bytes == plan.datasets[0]["bytes"] + 200 + 2
    with pytest.raises(ValueError):  # the checkpoint has no standard: it needs a choice
        apply(plan, {})
    out = apply(plan, {str(ckpt): {"how": "upload", "remote": REMOTE + "checkpoint-000010"},
                       str(dit): {"how": "upload", "remote": REMOTE + "dit"}})
    assert out["resume_from"] == REMOTE + "checkpoint-000010"
    assert out["model"]["dit_dir"] == REMOTE + "dit"
    assert out["model"]["vae_dir"] is None  # standard by default: the instance downloads it
    assert out["model"]["text_encoder_dir"] == ""  # not set here: left as it was
    with pytest.raises(ValueError):
        apply(plan, {str(ckpt): {"how": "upload", "remote": "models/sent/../../escape"}})
    with pytest.raises(ValueError):
        apply(plan, {str(ckpt): {"how": "standard"}})  # nothing to download for a checkpoint


def test_blockers_missing_things_licence_races_bad_settings_and_bad_names(tmp_path):
    ds = make_dataset(tmp_path)
    plan = plan_send(base_config(tmp_path / "missing"), tmp_path)
    assert [b["key"] for b in plan.blockers] == ["dataset"] and "missing" in plan.blockers[0]["reason"]
    with pytest.raises(ValueError):
        apply(plan, {})
    plan = plan_send(base_config(ds, model={"variant": "base", "dit_dir": str(tmp_path / "nope")}), tmp_path)
    assert [b["key"] for b in plan.blockers] == ["model.dit_dir"]
    plan = plan_send(base_config(ds, resume_from=str(tmp_path / "nope")), tmp_path)
    assert [b["key"] for b in plan.blockers] == ["resume_from"]
    sa3 = base_config(ds, family="stableaudio3", model={"variant": "small-music-base"})
    plan = plan_send(sa3, tmp_path)
    assert [b["key"] for b in plan.blockers] == ["model.license_accepted"]
    assert "accept the licence in the WebUI first" in plan.blockers[0]["reason"]
    sa3["model"]["license_accepted"] = False
    assert plan_send(sa3, tmp_path).blockers
    sa3["model"]["license_accepted"] = True
    assert not plan_send(sa3, tmp_path).blockers  # accepted on this PC: it travels in the config
    assert apply(plan_send(sa3, tmp_path), {})["model"]["license_accepted"] is True
    plan = plan_send(dict(base_config(ds), race_configs=[{"name": "a"}]), tmp_path)
    assert plan.blockers and plan.blockers[0]["key"] == "config"  # RT's race forms are not MT's: no special refusal
    plan = plan_send(dict(base_config(ds), bogus=1), tmp_path)  # a config the trainer would refuse
    assert plan.blockers and plan.blockers[0]["key"] == "config"
    for bad in ("D:\\runs\\a b", "D:\\runs\\.hidden", "output/.."):
        assert plan_send(base_config(ds, output_dir=bad), tmp_path).blockers, bad
    assert not plan_send(base_config(ds, output_dir="output/ok.name_2"), tmp_path).blockers


def test_gpu_indexes_are_cut_back_to_the_one_gpu_of_the_instance(tmp_path):
    ds = make_dataset(tmp_path)
    cfg = base_config(ds, model={"variant": "base", "device": "cuda:1"})
    out = apply(plan_send(cfg, tmp_path, gpus=1), {})
    assert out["model"]["device"] == "cuda:0"
    kept = apply(plan_send(cfg, tmp_path, gpus=2), {})
    assert kept["model"]["device"] == "cuda:1"


def test_a_plan_with_blockers_cannot_be_applied_and_the_dataset_name_is_made_safe(tmp_path):
    ds = make_dataset(tmp_path, "my songs, 1")
    plan = plan_send(base_config(ds), tmp_path)
    assert plan.datasets[0]["name"] == "my songs_ 1"
    assert apply(plan, {})["dataset"] == "datasets/my songs_ 1"


# ---------------------------------------------------------------- races (0.9.0) and plan_queue

RACE = {"name": "r1", "setting": "rank", "values": ["8", "16"]}


def race_base(ds, **kw):
    return base_config(ds, output_dir="output/r1", name="r1", samples={}, probes={"held_out": None}, **kw)


def test_a_race_is_planned_as_the_base_config_plus_the_race_spec(tmp_path):
    ds = make_dataset(tmp_path, songs=10)
    plan = plan_send(dict(race_base(ds), race=RACE), tmp_path)
    assert not plan.blockers
    line = [c for c in plan.changes if c["key"] == "race"]
    assert [c["new"] for c in line] == ["Race: rank = 8, 16 (2 runs, one after another on this instance)"]
    out = apply(plan, {})
    assert plan.race == {"name": "r1", "setting": "rank", "values": [8, 16]}  # parsed, kept beside the config
    assert "race" not in out and "race" not in plan.config  # what the trainer reads has no race key
    train.RunConfig.from_dict(out)
    assert out["probes"]["held_out"] == probes.held_out_songs(ds, None) and out["probes"]["held_out"]  # pinned once
    assert out["dataset"] == "datasets/my_songs" and out["output_dir"] == "output/r1"
    adapters = plan_send(dict(race_base(ds), race={"name": "r1", "setting": "adapter", "values": ["lora", "lokr@1e-3"]}),
                         tmp_path)
    assert [c["new"] for c in adapters.changes if c["key"] == "race"] == [
        "Race: adapter = lora, lokr@0.001 (2 runs, one after another on this instance)"]


@pytest.mark.parametrize("race, needle", [
    ({"name": "r1", "setting": "bogus", "values": ["1", "2"]}, "Unknown race setting"),
    ({"name": "r1", "setting": "rank", "values": ["8"]}, "needs 2 to 4"),
    ({"name": "r1", "setting": "rank", "values": ["8", "8"]}, "twice"),
    ({"name": "bad name!", "setting": "rank", "values": ["8", "16"]}, "race name"),
    ({"name": "r1", "setting": "timestep_mode", "values": ["reference", "nope"]}, "not a timestep mode"),
])
def test_a_bad_race_spec_is_a_blocker_with_a_sentence(tmp_path, race, needle):
    ds = make_dataset(tmp_path)
    plan = plan_send(dict(race_base(ds), race=race), tmp_path)
    assert [b["key"] for b in plan.blockers] == ["race"] and needle in plan.blockers[0]["reason"]


def test_a_race_needs_probes_and_a_non_dict_race_is_refused(tmp_path):
    ds = make_dataset(tmp_path)
    no_probes = dict(race_base(ds), probes=None, race=RACE)
    assert "Probes and scores" in plan_send(no_probes, tmp_path).blockers[0]["reason"]
    assert plan_send(dict(race_base(ds), race="r1"), tmp_path).blockers[0]["key"] == "race"


def test_plan_queue_gives_the_instance_config_the_push_list_and_the_changes(tmp_path):
    ds = make_dataset(tmp_path, songs=10)
    answer = music_plan.plan_queue(race_base(ds), tmp_path)
    assert answer["refused"] == "" and answer["licence_line"] == ""
    cfg = answer["config"]
    assert cfg["dataset"] == "datasets/my_songs" and cfg["output_dir"] == "output/r1"
    assert cfg["cache_dir"] is None and cfg["model"]["hf_cache_dir"] is None
    assert cfg["probes"]["held_out"] and "race" not in cfg and answer["race"] is None
    assert answer["push"] == [str(ds.resolve())]  # the folder travels; its stems with it, the cache never
    assert answer["stems_files"] == 2 and answer["datasets"][0]["stems_files"] == 2
    keys = {c["key"] for c in answer["changes"]}
    assert {"cache_dir", "model.hf_cache_dir", "probes.held_out"} <= keys
    assert all(set(c) == {"key", "old", "new", "reason"} for c in answer["changes"])
    assert "\\" not in cfg["dataset"] + cfg["output_dir"]


def test_plan_queue_with_a_race_keeps_the_normalized_race_and_says_so(tmp_path):
    ds = make_dataset(tmp_path, songs=10)
    answer = music_plan.plan_queue(race_base(ds), tmp_path, race=dict(RACE, runs=["ignored"], config={}))
    assert answer["refused"] == ""
    assert answer["race"] == {"name": "r1", "setting": "rank", "values": [8, 16]}
    assert "race" not in answer["config"]
    train.RunConfig.from_dict(answer["config"])  # the trainer accepts it as it is
    assert [c["new"] for c in answer["changes"] if c["key"] == "race"] == [
        "Race: rank = 8, 16 (2 runs, one after another on this instance)"]


def test_plan_queue_refuses_a_stable_audio_3_config_without_the_licence_and_shows_the_line_when_accepted(tmp_path):
    ds = make_dataset(tmp_path)
    sa3 = base_config(ds, family="stableaudio3", model={"variant": "small-music-base"})
    refused = music_plan.plan_queue(sa3, tmp_path)
    assert "accept the licence in the WebUI first" in refused["refused"] and refused["push"] == []
    assert refused["refused"].startswith("This run cannot be queued") and refused["refused"].endswith(".")
    sa3["model"]["license_accepted"] = True
    ok = music_plan.plan_queue(sa3, tmp_path)
    assert ok["refused"] == "" and "Stability AI Community License" in ok["licence_line"]
    assert ok["config"]["model"]["license_accepted"] is True


def test_plan_queue_refuses_what_only_an_upload_could_carry_and_a_missing_dataset(tmp_path):
    ds = make_dataset(tmp_path)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "w.bin").write_bytes(b"w")
    answer = music_plan.plan_queue(base_config(ds, resume_from=str(ckpt)), tmp_path)
    assert "only on this PC" in answer["refused"] and "Send to vast.ai" in answer["refused"]
    assert "missing dataset folder" in music_plan.plan_queue(base_config(tmp_path / "gone"), tmp_path)["refused"]
    model = tmp_path / "dit"
    model.mkdir()
    (model / "a.safetensors").write_bytes(b"m")
    ok = music_plan.plan_queue(base_config(ds, model={"variant": "base", "dit_dir": str(model)}), tmp_path)
    assert ok["refused"] == "" and ok["config"]["model"]["dit_dir"] is None  # the instance downloads it
    assert any(c["key"] == "model.dit_dir" and c["new"] is None for c in ok["changes"])


def test_plan_queue_points_a_folder_with_an_odd_name_at_the_name_the_fleet_sends_it_under(tmp_path):
    ds = make_dataset(tmp_path, "my songs, 1")
    answer = music_plan.plan_queue(base_config(ds), tmp_path)
    assert answer["config"]["dataset"] == "datasets/my songs, 1" and answer["push"] == [str(ds.resolve())]
    assert any(c["key"] == "dataset" for c in answer["changes"])
