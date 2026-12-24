"""Excluded and trimmed songs (0.29.0): one place decides which songs a run uses, songs without a trim keep their cache
keys, all four families cut the audio, races and vast.ai sends pin the lists, and the Dataset page."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from rulzmusic import comfy_workflow, probes, publish, race, resume, runreport
from rulzmusic import train as cli
from rulzmusic.families.acestep15.stage import load_audio_stereo, load_item_audio
from rulzmusic.prep import timing
from rulzmusic.runsettings import RunConfig, kept_seconds, run_songs, song_edits
from rulzmusic.webui import dataset, prep, runconfig, wizard_page
from test_cli import CliFakeStage, _factory, _job_cfg, _song

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "vast"))

import music_identity  # noqa: E402
import music_plan  # noqa: E402

RATE = 48000
LETTERS = "abcdefghijklmnop"  # enough songs for the automatic held-out pick


def edits(folder: Path, **keys) -> None:
    (folder / ".rulz_dataset.json").write_text(json.dumps(keys), encoding="utf-8")


def stored(folder: Path) -> dict:
    return json.loads((folder / ".rulz_dataset.json").read_text(encoding="utf-8"))


def songs(folder: Path, names="abc") -> Path:
    for n in names:
        _song(folder, n, caption=f"caption {n}")
    return folder


def encode(cfg, stage):
    family, stage = _factory(stage)(cfg)
    return cli.encode_dataset(cfg, family, stage)


@pytest.fixture
def item_keys(monkeypatch):
    """What the cache keys were made from: [(sidecar item, key)]."""
    seen, real = [], cli._item_key

    def spy(audio, item, settings):
        seen.append((dict(item), real(audio, item, settings)))
        return seen[-1][1]

    monkeypatch.setattr(cli, "_item_key", spy)
    return seen


# ---------------------------------------------------------------- the cache key

def test_a_song_without_a_trim_keeps_the_cache_key_it_had_before(tmp_path, item_keys):
    """The hash was made by 0.28.0 for the same file and item."""
    d = tmp_path / "data"
    audio = _song(d, "a", caption="dreamy pop", lyrics="[Verse]\nla la",
                  meta={"bpm": 120, "keyscale": "C major", "duration": 200, "custom_tag": "rz"})
    os.utime(audio, ns=(0, 1_700_000_000 * 10 ** 9))
    _song(d, "b", caption="b")
    _song(d, "c", caption="c")
    edits(d, exclude=["b.wav"], trim={"c.wav": [1, 9]})  # what other songs have changes nothing
    encode(_job_cfg(tmp_path), CliFakeStage())
    item = item_keys[0][0]
    assert item == {"audio_path": str(audio), "bpm": 120, "keyscale": "C major", "custom_tag": "rz", "duration": 200,
                    "caption": "dreamy pop", "lyrics": "[Verse]\nla la"}
    from rulzmusic.runsettings import _item_key

    assert _item_key(audio, {**item, "audio_path": "a.wav"}, {"rate": 48000}) == \
        "0961878ad12ec5fb774cba798ef9460c2228ad2bffa2bbfaddf5cae4e93d9fc6"


def test_only_the_trimmed_song_is_encoded_again_and_clearing_the_trim_restores_the_key(tmp_path, item_keys):
    d = songs(tmp_path / "data")
    first, second, third = CliFakeStage(), CliFakeStage(), CliFakeStage()
    encode(_job_cfg(tmp_path), first)
    before = [key for _, key in item_keys]
    edits(d, trim={"b.wav": [2, None]})
    encode(_job_cfg(tmp_path), second)
    assert first.built == ["a.wav", "b.wav", "c.wav"] and second.built == ["b.wav"]
    edits(d, trim={"b.wav": [0, None]})  # cuts nothing
    item_keys.clear()
    encode(_job_cfg(tmp_path), third)
    assert [key for _, key in item_keys] == before


def test_a_trim_moves_the_timings_and_drops_the_whole_songs_length(tmp_path, monkeypatch, item_keys):
    d = tmp_path / "data"
    _song(d, "a", caption="a", lyrics="one\ntwo", meta={"duration": 60, "bpm": 100})
    edits(d, trim={"a.wav": [10, 40]})
    monkeypatch.setattr(timing, "read_timing", lambda *a: [{"line": 0, "start": 4.0}, {"line": 1, "start": 12.5}])
    stage = CliFakeStage()
    stage.cache_settings = lambda: {"section_crops": True}
    encode(_job_cfg(tmp_path), stage)
    item = item_keys[0][0]
    assert item["trim"] == [10.0, 40.0] and "duration" not in item and item["bpm"] == 100
    assert item["timing"] == [{"line": 0, "start": -6.0}, {"line": 1, "start": 2.5}]
    assert item["lyrics"] == "one\ntwo"  # the text is never cut


# ---------------------------------------------------------------- which songs a run uses

def test_run_songs_applies_exclude_trim_and_held_out(tmp_path):
    d = songs(tmp_path / "data", "abcd")
    edits(d, exclude=["a.wav", "gone.wav"], trim={"a.wav": [1, 9], "b.wav": [1, 9]}, held_out=["a.wav", "c.wav"])
    with_probes = run_songs(_job_cfg(tmp_path, samples={}, probes={}))
    assert [p.name for p in with_probes.training] == ["b.wav", "d.wav"]
    assert (with_probes.held_out, with_probes.excluded) == (["c.wav"], ["a.wav"])
    assert with_probes.trim == {"b.wav": [1.0, 9.0]}
    assert [p.name for p in run_songs(_job_cfg(tmp_path)).training] == ["b.wav", "c.wav", "d.wav"]
    pinned = run_songs(_job_cfg(tmp_path, exclude=[], trim={}))  # the config wins, also when it is empty
    assert len(pinned.training) == 4 and not pinned.trim


def test_excluding_every_song_is_refused(tmp_path):
    d = songs(tmp_path / "data", "ab")
    edits(d, exclude=["a.wav", "b.wav"])
    with pytest.raises(ValueError, match="every song is excluded"):
        encode(_job_cfg(tmp_path), CliFakeStage())
    edits(d, exclude=["a.wav"], held_out=["b.wav"])
    with pytest.raises(ValueError, match="excluded or held out"):
        encode(_job_cfg(tmp_path, samples={}, probes={}), CliFakeStage())
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"family": "acestep15", "dataset": str(d), "output_dir": "output/t",
                                      "exclude": ["a.wav", "b.wav"]}), encoding="utf-8")
    assert "every song is excluded" in cli.check_run_config(config)["error"]


@pytest.mark.parametrize("text", ['{"exclude": ["a.wav"', '{"exclude": "a.wav"}', '{"trim": {"a.wav": [5, 6]}}'])
def test_a_dataset_file_whose_lists_cannot_be_used_stops_the_run(tmp_path, text):
    d = songs(tmp_path / "data")
    (d / ".rulz_dataset.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="rulz_dataset.json"):
        encode(_job_cfg(tmp_path), CliFakeStage())


@pytest.mark.parametrize("keys", [{"exclude": "a.wav"}, {"exclude": [1]}, {"trim": []}, {"trim": {"a.wav": [1]}},
                                  {"trim": {"a.wav": [True, 9]}}, {"trim": {"a.wav": [-1, 9]}},
                                  {"trim": {"a.wav": [1, float("nan")]}}, {"trim": {"a.wav": [3, 7]}}])
def test_the_config_keys_are_checked(keys):
    with pytest.raises(ValueError, match="exclude|trim"):
        RunConfig.from_dict({"family": "acestep15", "dataset": "d", "output_dir": "o", **keys})


def test_a_whole_run_leaves_the_excluded_song_out_and_writes_no_new_config_keys(tmp_path):
    d = songs(tmp_path / "data")
    stage = CliFakeStage()
    edits(d, exclude=["b.wav"])
    cli.run(_job_cfg(tmp_path, steps=2), family_factory=_factory(stage), job_dir=tmp_path / "job")
    assert stage.built == ["a.wav", "c.wav"]
    written = json.loads((tmp_path / "job" / "run_config.json").read_text(encoding="utf-8"))
    assert "exclude" not in written and "trim" not in written


def test_the_report_lists_the_songs_the_run_used_not_the_ticks_of_today(tmp_path):
    d = songs(tmp_path / "data")
    edits(d, exclude=["b.wav"], trim={"c.wav": [0, 9]})
    cli.run(_job_cfg(tmp_path, steps=2), family_factory=_factory(CliFakeStage()), job_dir=tmp_path / "job")
    status = json.loads((tmp_path / "job" / "status.json").read_text(encoding="utf-8"))
    assert status["excluded"] == ["b.wav"] and status["trim"] == {"c.wav": [0.0, 9.0]}
    edits(d, exclude=["a.wav"])  # ticked and unticked after the run
    assert runreport._excluded(d, {}, status) == {"b.wav"}
    assert runreport._excluded(d, {"exclude": ["c.wav", "gone.wav"]}, {}) == {"c.wav"}
    assert runreport._excluded(d, {}, {}) == set()  # a run from before 0.29.0 used every song


def test_other_readers_skip_excluded_songs(tmp_path):
    d = tmp_path / "data"
    _song(d, "a", caption="cap a", meta={"custom_tag": "old"})
    _song(d, "b", caption="cap b", meta={"custom_tag": "new"})
    edits(d, exclude=["a.wav"])
    cfg = _job_cfg(tmp_path)
    assert publish.custom_tag({"dataset": str(d)}) == "new"
    assert "cap b" in comfy_workflow._first_prompt(cfg)["caption"]
    assert "cap b" in cli.default_sample_prompts(cfg, CliFakeStage())[0]["caption"]


# ---------------------------------------------------------------- held-out songs

def test_the_automatic_pick_and_the_lists_leave_excluded_songs_out(tmp_path):
    d = songs(tmp_path, LETTERS)
    picked = probes.choose_held_out(d)
    assert picked
    edits(d, exclude=picked)
    again = probes.choose_held_out(d)
    assert again and not set(again) & set(picked)
    assert probes.choose_held_out(d, []) == picked
    edits(d, exclude=[f"{n}.wav" for n in LETTERS[:-5]])
    assert probes.choose_held_out(d) == []  # 5 songs are left: too few to hold one out
    assert probes.held_out_songs(d, ["a.wav", "p.wav"]) == ["p.wav"]


def test_continue_after_excluding_a_held_out_song(tmp_path):
    from test_resume import make_run

    run = make_run(tmp_path, probes={"held_out": ["s0.wav", "s1.wav"]}, samples={"every": 100},
                   steps=(500,))
    d = tmp_path / "songs"
    state = {"held_out": ["s0.wav", "s1.wav"], "prompts": [], "baseline": {}}
    assert probes.resume_held_out(d, ["s0.wav", "s1.wav"], state) == ["s0.wav", "s1.wav"]
    edits(d, exclude=["s0.wav"])
    assert probes.resume_held_out(d, ["s0.wav", "s1.wav"], state) == ["s1.wav"]
    cfg = resume.prepare(resume.find(run), run.with_name("style-2"))
    assert "exclude" not in cfg  # it reads the dataset's list, as the first run did
    assert [p.name for p in run_songs(RunConfig.from_dict(cfg)).training] == ["s2.wav"]
    edits(d, exclude=[f"s{i}.wav" for i in range(3)])
    with pytest.raises(ValueError, match="every song is excluded"):
        resume.find(run)


def test_a_continued_run_keeps_the_lists_its_config_has(tmp_path):
    from test_resume import make_run

    run = make_run(tmp_path, exclude=["s0.wav"], trim={"s1.wav": [1, 9]}, steps=(500,))
    cfg = resume.prepare(resume.find(run), run.with_name("style-2"))
    assert cfg["exclude"] == ["s0.wav"] and cfg["trim"] == {"s1.wav": [1, 9]}


# ---------------------------------------------------------------- the audio

@pytest.fixture
def wav(tmp_path) -> Path:
    path = tmp_path / "song.wav"
    noise = np.random.default_rng(0).normal(0, 0.1, (20 * RATE, 2)).astype("float32")
    sf.write(str(path), noise, RATE, subtype="FLOAT")
    return path


def test_load_item_audio_cuts_the_wave(wav):
    whole = load_audio_stereo(wav, RATE)
    item = {"audio_path": str(wav), "song_name": "sub/song.wav"}
    assert torch.equal(load_item_audio(item, RATE), whole)
    assert torch.equal(load_item_audio({**item, "trim": [4.5, 12]}, RATE), whole[:, int(4.5 * RATE):12 * RATE])
    assert torch.equal(load_item_audio({**item, "trim": [4.5, None]}, RATE), whole[:, int(4.5 * RATE):])
    # the longest part a stage encodes counts from the start of the trimmed part
    assert torch.equal(load_item_audio({**item, "trim": [4.0, None]}, RATE, 6.0), whole[:, 4 * RATE:10 * RATE])
    with pytest.raises(ValueError, match=r"The trim of sub/song.wav leaves only 2\.0 s"):
        load_item_audio({**item, "trim": [18, None]}, RATE)


def acestep():
    from test_acestep15_stage import cache_stage
    return cache_stage()[0], 48000


def heartmula():
    from test_heartmula import tiny_stage
    return tiny_stage(), 24000


def yue2():
    from test_yue2 import tiny_stage
    return tiny_stage(), 48000


def stableaudio3():
    from test_stableaudio3 import make_stage
    return make_stage()[0], 44100


@pytest.mark.parametrize("make", [acestep, heartmula, yue2, stableaudio3])
def test_every_family_encodes_only_the_part_that_is_kept(make, wav):
    text = {"caption": "dream pop", "lyrics": "[Verse]\nla la", "custom_tag": ""}
    torch.manual_seed(0)  # the same tiny weights in both stages
    stage, rate = make()
    trimmed = stage.build_cache({**text, "audio_path": str(wav), "trim": [4.0, 10.0]})
    torch.manual_seed(0)
    stage, _ = make()
    part = load_audio_stereo(wav, rate)[:, 4 * rate:10 * rate]
    extra = {"sample_rate": rate} if make is heartmula else {}
    expected = stage.build_cache({**text, "waveform": part, **extra})
    stage, _ = make()
    whole = stage.build_cache({**text, "audio_path": str(wav)})
    assert trimmed["song_length"] == expected["song_length"] < whole["song_length"]
    for key, value in expected.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(trimmed[key], value), key


# ---------------------------------------------------------------- races and vast.ai

def race_base(d: Path, tmp_path: Path) -> dict:
    return {"family": "acestep15", "dataset": str(d), "output_dir": str(tmp_path / "x"), "name": "x",
            "model": {"rank": 8, "alpha": 16}, "train": {"steps": 100}, "samples": {"every": 50}, "probes": {}}


@pytest.mark.parametrize("keys, exclude, trim", [
    ({}, [], {}), ({"exclude": ["a.wav"], "trim": {"b.wav": [1, 9]}}, ["a.wav"], {"b.wav": [1.0, 9.0]})])
def test_a_race_fixes_its_lists_at_the_start_also_when_they_are_empty(tmp_path, keys, exclude, trim):
    d = songs(tmp_path / "data", LETTERS)
    edits(d, **keys)
    folder = race.make_race(tmp_path / "out", "r", "rank", [4, 8], race_base(d, tmp_path))
    edits(d, exclude=["c.wav"], trim={"d.wav": [1, 9]})  # a tick made during the race
    for run in race.read_race(folder)["runs"]:
        cfg = RunConfig.from_yaml(Path(run["job_dir"]) / "config.yaml")
        used = run_songs(cfg)
        assert (cfg.exclude, cfg.trim, used.excluded, used.trim) == (exclude, trim, exclude, trim)
        assert cfg.probes["held_out"] and not set(cfg.probes["held_out"]) & set(exclude)


def test_a_send_pins_the_lists_only_when_there_are_any(tmp_path):
    d = songs(tmp_path / "data", LETTERS)
    cfg = {"family": "acestep15", "dataset": str(d), "output_dir": "D:\\runs\\s", "samples": {}, "probes": {}}

    def sent():
        plan = music_plan.plan_send(cfg, tmp_path)
        assert not plan.blockers, plan.blockers
        return music_plan.apply(plan, {})

    plain = sent()
    assert "exclude" not in plain and "trim" not in plain  # an older instance reads it as before
    edits(d, exclude=["b.wav"], trim={"b.wav": [1, 9], "c.wav": [1, 9]})
    out = sent()
    assert out["exclude"] == ["b.wav"] and out["trim"] == {"c.wav": [1.0, 9.0]}
    assert "b.wav" not in out["probes"]["held_out"]
    RunConfig.from_dict(out)
    assert music_plan.plan_queue(cfg, tmp_path)["config"]["exclude"] == ["b.wav"]
    cfg.update(exclude=[], trim={})  # a race's fixed empty lists win over the file, and are not sent
    out = sent()
    assert "exclude" not in out and "trim" not in out
    del cfg["exclude"], cfg["trim"]
    edits(d, exclude=[f"{n}.wav" for n in LETTERS])
    assert "every song is excluded" in music_plan.plan_send(cfg, tmp_path).blockers[0]["reason"]


def test_a_send_of_a_folder_without_songs_says_so(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "readme.txt").write_text("x", encoding="utf-8")
    plan = music_plan.plan_send({"family": "acestep15", "dataset": str(d), "output_dir": "output/s"}, tmp_path)
    assert "no audio files" in plan.blockers[0]["reason"] and "excluded" not in plan.blockers[0]["reason"]


@pytest.mark.parametrize("keys, version, old", [
    ({}, "0.1.0", False), ({"exclude": ["a.wav"]}, "0.28.0", True), ({"trim": {"a.wav": [1, 9]}}, "0.9.12", True),
    ({"exclude": ["a.wav"]}, "0.29.0", False), ({"exclude": ["a.wav"]}, "0.100.0", False),
    ({"exclude": ["a.wav"]}, None, False), ({"exclude": ["a.wav"]}, "main", False)])
def test_which_instance_is_too_old(keys, version, old):
    said = music_identity.songs_too_old({"family": "acestep15", **keys}, version)
    assert bool(said) is old and (not old or (version in said and "0.29.0" in said))


def test_a_send_to_an_instance_that_is_too_old_is_refused_before_anything_is_sent(tmp_path):
    from rulz_send import SendError
    from test_vast_send import World

    world = World(tmp_path)
    world.machines["1"].version = "0.28.0"
    world.fleet.add_instance(1)
    world.tick()  # the Fleet's look: the version is known
    cfg = world.config()
    edits(Path(cfg["dataset"]), exclude=["0.flac"])
    with pytest.raises(SendError, match="0.28.0. Update RulZ Music Trainer on the instance first"):
        world.create(config=cfg)
    assert world.mgr.sends() == [] and world.sent == [] and not (world.root / "output" / "t1").exists()
    edits(Path(cfg["dataset"]))
    assert world.run_to_end(world.create(config=cfg)["id"])["state"] == "done"  # without excludes it takes the run


def test_a_send_that_learns_the_version_late_uploads_nothing(tmp_path):
    from test_vast_send import World

    world = World(tmp_path)
    world.machines["1"].version = "0.28.0"
    cfg = world.config()
    edits(Path(cfg["dataset"]), exclude=["0.flac"])
    sid = world.create(config=cfg)["id"]  # the Fleet has not looked at it yet
    end = world.run_to_end(sid)
    assert end["state"] == "failed" and "Nothing was uploaded" in end["error"] and world.sent == []


def test_the_fleet_queue_does_not_send_to_an_instance_that_is_too_old(tmp_path):
    import rulz_fleet
    from test_vast_send import World

    world = World(tmp_path)
    world.machines["1"].version = "0.28.0"
    world.fleet.add_instance(1)
    world.tick()
    config = {"family": "acestep15", "output_dir": "output/q1", "exclude": ["a.wav"]}
    with pytest.raises(rulz_fleet.Refused, match="Update RulZ Music Trainer on the instance"):
        rulz_fleet.check_entries(world.fleet, world.fleet.plan("q1", config))
    world.fleet.enqueue("q1", config, push=[str(world.dataset())])
    for _ in range(3):
        world.tick()
    assert world.sent == [] and not world.machines["1"].configs
    assert "Not sent: the run leaves out or trims songs" in json.dumps(world.fleet.read()["queue"])


@pytest.fixture
def queue_cli(tmp_path, monkeypatch, capsys):
    """`rulz_fleet.py queue add` over a fake instance and a pushed folder with songs."""
    import rulz_fleet
    from test_vast_send import World

    world = World(tmp_path)
    world.fleet.add_instance(1)
    world.tick()
    monkeypatch.setattr(rulz_fleet, "Fleet", lambda **kw: world.fleet)
    folder = songs(tmp_path / "anna")
    config = tmp_path / "c.json"

    def add(job, *extra, dataset=str(folder), **keys):
        config.write_text(json.dumps({"family": "acestep15", "dataset": dataset, **keys}), encoding="utf-8")
        code = rulz_fleet.main(["queue", "add", "--job", job, "--config", str(config), "--push", str(folder), *extra])
        waiting = [e for e in world.fleet.read()["queue"]["waiting"] if e["job"] == job]
        return code, waiting[0]["config"] if waiting else None, capsys.readouterr().err

    return SimpleNamespace(world=world, folder=folder, add=add)


@pytest.mark.parametrize("by_name", [False, True])
def test_the_command_line_queue_takes_the_lists_along(queue_cli, by_name):
    q = queue_cli
    named = {"dataset": "datasets/anna"} if by_name else {}
    code, config, _ = q.add("plain", "--no-check", **named)
    assert code == 0 and "exclude" not in config and "trim" not in config
    edits(q.folder, exclude=["a.wav"], trim={"b.wav": [1, 9]})
    code, config, _ = q.add("q1", "--no-check", **named)
    assert code == 0 and config["dataset"] == "datasets/anna"
    assert config["exclude"] == ["a.wav"] and config["trim"] == {"b.wav": [1.0, 9.0]}
    _, config, _ = q.add("q2", "--no-check", exclude=["c.wav"], **named)  # the config's own list wins
    assert config["exclude"] == ["c.wav"]


def test_the_command_line_queue_refuses_what_cannot_train(queue_cli):
    q = queue_cli
    edits(q.folder, exclude=["a.wav", "b.wav", "c.wav"])
    code, config, err = q.add("q1", "--no-check")
    assert code == 1 and config is None and "every song is excluded" in err
    (q.folder / ".rulz_dataset.json").write_text('{"exclude": ["a.wav"', encoding="utf-8")
    code, config, err = q.add("q1", "--no-check")
    assert code == 1 and config is None and "not valid JSON" in err
    edits(q.folder, exclude=["a.wav"])
    q.world.machines["1"].version = "0.28.0"
    q.world.tick()
    code, config, err = q.add("q1")
    assert code == 1 and config is None and "Update RulZ Music Trainer on the instance first" in err


def test_the_command_line_queue_gives_every_run_of_a_split_race_the_lists(queue_cli, tmp_path):
    q = queue_cli
    edits(q.folder, exclude=["a.wav"])
    base = {"family": "acestep15", "dataset": str(q.folder)}
    race_file = tmp_path / "race.json"
    race_file.write_text(json.dumps({"name": "r", "setting": "rank", "values": [4, 8], "runs": [
        {"name": f"r-{n}", "config": {**base, "model": {"rank": n}}} for n in (4, 8)]}), encoding="utf-8")
    code, _, err = q.add("r", "--no-check", "--race", str(race_file), "--split", "--output-root", str(tmp_path / "out"))
    assert code == 0, err
    waiting = q.world.fleet.read()["queue"]["waiting"]
    assert [e["job"] for e in waiting] == ["r-4", "r-8"] and all(e["config"]["exclude"] == ["a.wav"] for e in waiting)


def test_pushing_a_folder_by_hand_says_that_its_lists_stay_here(tmp_path, monkeypatch, capsys):
    import rulz_remote

    d = songs(tmp_path / "anna")
    monkeypatch.setattr(rulz_remote, "send", lambda *a, **kw: None)
    args = SimpleNamespace(source=str(d), remote=None, target="datasets", with_cache=False)
    assert rulz_remote.cmd_push(args) == 0 and not capsys.readouterr().err
    edits(d, trim={"b.wav": [1, 9]})
    assert rulz_remote.cmd_push(args) == 0 and "write exclude and trim into it" in capsys.readouterr().err


# ---------------------------------------------------------------- the dataset file and the pages

def test_writes_keep_the_other_keys_and_take_empty_ones_out(tmp_path):
    d = songs(tmp_path)
    keep = {"rights": {"source": "own", "note": ""}, "held_out": ["c.wav"], "trigger": "rz", "lrclib": True}
    edits(d, **keep)
    before = {p.name: p.read_bytes() for p in d.glob("*.wav")}
    dataset.set_excluded(d, "b.wav", True)
    dataset.set_excluded(d, "a.wav", True)
    assert stored(d) == {**keep, "exclude": ["a.wav", "b.wav"]}
    with pytest.raises(ValueError, match="At least one song must stay"):
        dataset.set_excluded(d, "c.wav", True)
    assert dataset.save_trim(d, "c.wav", 1.5, 90) == [1.5, 90.0]
    assert stored(d)["trim"] == {"c.wav": [1.5, 90.0]} and song_edits(d) == (["a.wav", "b.wav"], {"c.wav": [1.5, 90.0]})
    for rel in ("a.wav", "b.wav"):
        dataset.set_excluded(d, rel, False)
    assert dataset.save_trim(d, "c.wav", None, None) is None
    assert stored(d) == keep and {p.name: p.read_bytes() for p in d.glob("*.wav")} == before


def test_a_trim_that_leaves_too_little_is_refused(wav):
    d = wav.parent
    with pytest.raises(ValueError, match=r"leaves 4\.0 s"):
        dataset.save_trim(d, "song.wav", 16, None)
    with pytest.raises(ValueError, match="leaves 0.0 s"):
        dataset.save_trim(d, "song.wav", 30, 60)
    with pytest.raises(ValueError):
        dataset.save_trim(d, "song.wav", 8, 7)
    assert not (d / ".rulz_dataset.json").exists()
    assert dataset.save_trim(d, "song.wav", 3, 20) == [3.0, None]  # the end of the song is no cut
    assert dataset.save_trim(d, "song.wav", 0, 25) is None


def test_times_and_silence():
    assert [dataset.parse_time(t) for t in ("", None, "83.5", "1:23.5", " 0:07 ", "83")] == [None, None, 83.5, 83.5, 7, 83]
    for bad in ("abc", "1:75", "-3", "1:2:3", "nan"):
        with pytest.raises(ValueError, match="1:23.5"):
            dataset.parse_time(bad)
    assert [dataset.fmt_time(t) for t in (None, 0, 60, 83.5, 600.25)] == ["", "0:00", "1:00", "1:23.5", "10:00.25"]
    facts = {"seconds": 100.0, "silence": {"head": 4.0, "tail": 6.0}}
    assert dataset.silence_trim(facts) == (3.8, 94.2)
    assert dataset.silence_trim({"seconds": 100.0, "silence": {"head": 0.1, "tail": 0.0}}) == (0.0, None)
    # what a trim set by hand cuts stays cut
    assert dataset.silence_trim(facts, [30.0, 80.0]) == (30.0, 80.0)
    assert dataset.silence_trim(facts, [30.0, None]) == (30.0, 94.2)
    assert dataset.silence_trim(facts, [1.0, 99.0]) == (3.8, 94.2)
    assert dataset.silence_trim({"seconds": 100.0, "silence": {"head": 4.0}}, [0.0, 50.0]) == (3.8, 50.0)
    with pytest.raises(ValueError, match="silent"):
        dataset.silence_trim({"seconds": 100.0, "silence": {"head": 100.0, "tail": 100.0}})
    assert (kept_seconds(100, None), kept_seconds(100, [10, None]), kept_seconds(100, [10, 50])) == (100, 90, 40)


def test_counts_and_the_queues_song_check_skip_excluded_songs(tmp_path):
    for n in "abc":
        sf.write(str(tmp_path / f"{n}.wav"), np.zeros(8000 * 60, "float32"), 8000)
    edits(tmp_path, exclude=["a.wav"], trim={"b.wav": [0, 30]})
    counted = wizard_page.count_songs(str(tmp_path))
    assert (counted["songs"], counted["excluded"], counted["minutes"]) == (2, 1, 1.5)
    names = [line.split()[0] for line in prep.unprepared(tmp_path, {"captions": True})]
    assert names == ["b.wav", "c.wav"]
    assert len(prep.unprepared(tmp_path, {"captions": True}, [])) == 3


def test_loading_a_runs_settings_says_that_its_lists_are_not_taken(tmp_path):
    base = {"family": "acestep15", "dataset": "d", "output_dir": "o"}
    _, plain = runconfig.form_from_config({**base, "exclude": [], "trim": {}})
    form, notes = runconfig.form_from_config({**base, "exclude": ["a.wav"]})
    assert not [n for n in plain if "excluded" in n] and [n for n in notes if "excluded and trimmed songs" in n]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def page(tmp_path, monkeypatch):
    from rulzmusic.webui import audio, state

    app = tmp_path / "app"
    app.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app))
    st = state.reset()
    audio.ROOTS.clear()
    d = tmp_path / "ds"
    d.mkdir()
    tone = (0.25 * np.sin(np.arange(8000 * 20) / 20)).astype("float32")
    for n in ("one", "two", "three"):
        sf.write(str(d / f"{n}.wav"), tone, 8000)
        (d / f"{n}.caption.txt").write_text(f"caption for {n}", encoding="utf-8")
    quiet = tone.copy()
    quiet[:8000 * 4] = 0
    sf.write(str(d / "two.wav"), quiet, 8000)
    (d / "two.lyrics.txt").write_text("la la", encoding="utf-8")
    st.dataset_dir = str(d)
    return SimpleNamespace(ds=d, state=st)


@pytest.mark.anyio
async def test_the_dataset_page_excludes_and_trims(page, monkeypatch):
    from nicegui import ui

    from test_webui_m4 import simulate, wait_until

    monkeypatch.setattr(prep, "duplicate_pairs", lambda path: (True, [{"a": "one.wav", "b": "two.wav", "score": 0.99}]))
    monkeypatch.setattr(prep, "duplicates_unchecked", lambda path: [])

    def one(user, marker):
        return next(iter(user.find(marker=marker).elements))

    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("3 songs, 1.0 minutes", retries=50)
        await user.should_see(marker="exclude-pair-one.wav", retries=50)
        # one tick, shown in the row and at the duplicate pair
        one(user, "exclude-pair-one.wav").set_value(True)
        await user.should_see("2 songs, 0.7 minutes, 1 with lyrics, 2 with captions, 1 excluded.", retries=50)
        assert one(user, "exclude-one.wav").value is True and not one(user, "held-out-one.wav").enabled
        assert stored(page.ds) == {"exclude": ["one.wav"]}
        await user.should_see("0 of 2 songs held out", retries=20)
        # the last song that is left cannot be excluded, and its box goes back
        one(user, "exclude-two.wav").set_value(True)
        assert await wait_until(lambda: stored(page.ds)["exclude"] == ["one.wav", "two.wav"])
        one(user, "exclude-three.wav").set_value(True)
        await user.should_see("At least one song must stay", retries=30)
        assert await wait_until(lambda: one(user, "exclude-three.wav").value is False)
        one(user, "exclude-two.wav").set_value(False)
        one(user, "exclude-one.wav").set_value(False)
        assert await wait_until(lambda: stored(page.ds) == {})
        # the health check offers to cut the silence
        user.find(marker="health-check").click()
        await user.should_see(marker="trim-health-two.wav", retries=100)
        user.find(marker="trim-health-two.wav").click()
        assert await wait_until(lambda: stored(page.ds) == {"trim": {"two.wav": [3.8, None]}})
        await user.should_see(marker="badge-trimmed", retries=20)
        # the open song has the times, warns about the lyrics and can clear them
        row = next(e for e in user.client.elements.values()
                   if isinstance(e, ui.expansion) and "rz-song" in e.classes
                   and any(getattr(c, "text", "") == "two.wav" for c in e.descendants()))
        row.set_value(True)
        await user.should_see(marker="trim-lyrics", retries=100)
        assert one(user, "trim-start").value == "0:03.8" and one(user, "trim-end").value == ""
        one(user, "trim-end").set_value("0:05")
        user.find(marker="trim-save").click()
        await user.should_see("at least 5 s is needed", retries=30)
        one(user, "trim-start").set_value("")
        user.find(marker="trim-silence").click()
        assert await wait_until(lambda: one(user, "trim-start").value == "0:03.8" and one(user, "trim-end").value == "")
        # the health check's button keeps a longer cut made by hand
        one(user, "trim-start").set_value("0:06")
        one(user, "trim-end").set_value("0:15")
        user.find(marker="trim-save").click()
        assert await wait_until(lambda: stored(page.ds) == {"trim": {"two.wav": [6.0, 15.0]}})
        await user.should_see("Trim saved for two.wav.", retries=20)
        user.find(marker="trim-health-two.wav").click()
        await user.should_see("The trim of two.wav already cuts this silence.", retries=20)
        assert stored(page.ds) == {"trim": {"two.wav": [6.0, 15.0]}}
        # times that are typed and not saved stay through a tick and a redraw of the rows
        one(user, "trim-start").set_value("0:07")
        one(user, "exclude-two.wav").set_value(True)
        assert await wait_until(lambda: stored(page.ds).get("exclude") == ["two.wav"])
        one(user, "exclude-two.wav").set_value(False)
        assert await wait_until(lambda: "exclude" not in stored(page.ds))
        assert (one(user, "trim-start").value, one(user, "trim-end").value) == ("0:07", "0:15")
        search = next(e for e in user.client.elements.values() if isinstance(e, ui.input)
                      and e.props.get("placeholder") == "Filter by file name or caption")
        search.set_value("one")
        await user.should_see("1 hidden song with unsaved edits.", retries=50)
        search.set_value("")
        await user.should_see(marker="trim-start", retries=100)
        assert (one(user, "trim-start").value, one(user, "trim-end").value) == ("0:07", "0:15")
        user.find(marker="trim-clear").click()
        assert await wait_until(lambda: stored(page.ds) == {})
        await user.should_not_see(marker="badge-trimmed", retries=20)
