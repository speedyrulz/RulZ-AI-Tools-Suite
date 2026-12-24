"""The time and cost estimate (0.33.0): which earlier runs count, what a run will do, and what the pages say about it.
All times are made up; nothing here says how well an estimate meets a real run."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from rulzmusic import estimate as est
from rulzmusic import race_plan
from rulzmusic.probes import loss_check_steps
from rulzmusic.runsettings import RunConfig

GPU = {"name": "NVIDIA GeForce RTX 5060 Ti", "gb": 15.9}
NOW = 1.79e9  # a real time stamp, as status.json holds it
TIMING = {"micro_batch": 1.0, "render_unit": 1.0, "encode_song": 5.0, "held_out_check": 8.0}


def dataset(root: Path, songs: int = 3) -> Path:
    for i in range(songs):
        (root / "ds").mkdir(parents=True, exist_ok=True)
        (root / "ds" / f"s{i}.wav").write_bytes(b"x")
    return root / "ds"


def config(root: Path, **changes) -> dict:
    """1080 steps with a plain set of two songs at step 0, 540 and 1080: 18 min of training, 3 x 2 x 100 s of sets."""
    cfg = {"family": "acestep15", "dataset": str(root / "ds"), "output_dir": str(root / "out" / "new"), "name": "new",
           "model": {"variant": "base", "rank": 8, "max_seconds": 30.0}, "train": {"steps": 1080},
           "samples": {"every": 540, "at_start": True, "seconds": 20.0, "steps": 5, "prompts": []}}
    for section, values in changes.items():
        cfg[section] = {**cfg.get(section, {}), **values} if isinstance(values, dict) else values
    return cfg


def earlier(root: Path, name: str, cfg: dict, *, gpu=GPU["name"], timing=TIMING, where="out", updated=NOW,
            gpu_gb=GPU["gb"], **status) -> Path:
    """A finished run's folder. `gpu_gb` None: from before 0.33.0, which did not write it down."""
    if gpu_gb is not None:
        status["gpu_gb"] = gpu_gb
    folder = root / where / name
    folder.mkdir(parents=True)
    (folder / "run_config.json").write_text(json.dumps({**cfg, "name": name}), encoding="utf-8")
    (folder / "status.json").write_text(json.dumps({"state": "done", "gpu": gpu, "timing": timing, "updated": updated,
                                                    **status}), encoding="utf-8")
    return folder


def ask(root: Path, *configs: dict, gpu=GPU) -> est.Estimate:
    return est.for_page(list(configs), gpu, [root / "out"])


# ---------------------------------------------------------------- the GPU

@pytest.mark.parametrize("torch_name, vast_name", [
    ("NVIDIA GeForce RTX 4090", "RTX 4090"), ("NVIDIA GeForce RTX 5060 Ti", "RTX 5060 Ti"),
    ("NVIDIA GeForce RTX 4070 SUPER", "RTX 4070S"), ("NVIDIA GeForce RTX 4070 Ti SUPER", "RTX 4070S Ti"),
    ("NVIDIA GeForce RTX 4090 D", "RTX 4090D"), ("NVIDIA RTX 6000 Ada Generation", "RTX 6000Ada"),
    ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "RTX PRO 6000 WS"), ("NVIDIA RTX A6000", "RTX A6000"),
    ("Quadro RTX 8000", "Q RTX 8000"), ("NVIDIA A100-SXM4-80GB", "A100 SXM4"), ("NVIDIA A100-PCIE-40GB", "A100 PCIE"),
    ("NVIDIA H100 80GB HBM3", "H100 SXM"), ("NVIDIA L40S", "L40S"), ("Tesla T4", "Tesla T4"),
    ("NVIDIA GeForce RTX 4090 Laptop GPU", "RTX 4090 laptop"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "RTX PRO 6000 S"),
    ("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", "RTX PRO 6000 Max-Q"),
    ("Tesla V100-SXM2-16GB", "Tesla V100"), ("Tesla V100-PCIE-16GB", "Tesla V100"), ("Tesla P100-PCIE-16GB", "Tesla P100"),
])
def test_torch_and_vast_ai_names_of_one_gpu_match(torch_name, vast_name):
    assert est.same_gpu(est.gpu_key(torch_name), est.gpu_key(vast_name))
    assert est.same_gpu(est.gpu_key(vast_name), est.gpu_key(torch_name))


def test_different_gpus_never_match():
    names = ["RTX 4070", "RTX 4070S", "RTX 4070 Ti", "RTX 4070S Ti", "RTX 4090", "RTX 4090D", "RTX 4090 Laptop GPU",
             "RTX 6000Ada", "RTX A6000", "Q RTX 6000", "RTX PRO 6000 WS", "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
             "RTX PRO 6000 S", "Tesla V100-SXM2-16GB", "Tesla V100-PCIE-16GB", "Tesla P100", "L40", "L40S", "A100 SXM4", "A100 PCIE", "A100X", "A10", "H100 SXM", "H100 NVL", "H100 PCIE", "H200"]
    keys = [est.gpu_key(n) for n in names]
    assert [(a, b) for i, a in enumerate(keys) for b in keys[:i] if est.same_gpu(a, b)] == []


def test_cards_of_one_name_with_other_memory_are_kept_apart(tmp_path):
    dataset(tmp_path)
    cfg = config(tmp_path)
    earlier(tmp_path, "small", cfg, gpu_gb=8.0)
    earlier(tmp_path, "too-much-used", cfg, gpu_gb=None, peak_vram_gb=11.0)  # an older run: not written down, but no 8 GB card
    eight, sixteen = {**GPU, "gb": 8.0}, GPU
    assert ask(tmp_path, cfg, gpu=eight).based_on == 1 and ask(tmp_path, cfg, gpu=sixteen).based_on == 1
    assert ask(tmp_path, cfg, gpu={"name": "RTX 5060 Ti", "gb": 15.99}).based_on == 1  # vast.ai's number
    earlier(tmp_path, "a", cfg, gpu="NVIDIA A100-SXM4-40GB", gpu_gb=None)
    assert ask(tmp_path, cfg, gpu={"name": "A100 SXM4", "gb": 80.0}).reason
    assert not ask(tmp_path, cfg, gpu={"name": "A100 SXM4", "gb": 40.0}).reason


# ---------------------------------------------------------------- which runs count

def test_the_median_of_the_newest_five_matching_runs(tmp_path):
    dataset(tmp_path)
    cfg = config(tmp_path)
    earlier(tmp_path, "old", cfg, timing={"micro_batch": 100.0}, updated=NOW)
    for i, step in enumerate((0.5, 1.0, 1.0, 1.0, 50.0)):  # the last: another program used the GPU
        earlier(tmp_path, f"r{i}", cfg, timing={**TIMING, "micro_batch": step}, updated=NOW + 10 + i)
    # when it ran counts, not when its file was written: an old run can be downloaded or copied today
    os.utime(tmp_path / "out" / "old" / "status.json", (NOW + 10 ** 6, NOW + 10 ** 6))
    for i in range(5):
        os.utime(tmp_path / "out" / f"r{i}" / "status.json", (NOW - i, NOW - i))
    found = ask(tmp_path, cfg)
    assert found.text() == ("About 28 min on RTX 5060 Ti: training 18 min, samples 10 min, encoding up to 1 min. "
                            "Based on 5 earlier runs.")


def test_encoding_comes_from_an_older_run_when_the_newest_took_every_song_from_the_cache(tmp_path):
    dataset(tmp_path)
    cfg = config(tmp_path)
    earlier(tmp_path, "first", cfg, updated=NOW)
    for i in range(5):
        earlier(tmp_path, f"r{i}", cfg, timing={"micro_batch": 1.0, "render_unit": 1.0}, updated=NOW + 10 + i)
    assert ask(tmp_path, cfg).parts["encoding"] == 15.0


def test_the_encoding_time_of_a_run_from_before_0_33_is_not_used(tmp_path):
    dataset(tmp_path)
    cfg = config(tmp_path)
    earlier(tmp_path, "a", cfg, gpu_gb=None, timing={**TIMING, "encode_song": 45.0})  # mostly loading the encoders
    found = ask(tmp_path, cfg)
    assert found.parts["training"] == 1080.0 and found.missing == {"encoding": 1} and not found.complete
    earlier(tmp_path, "b", cfg)
    assert ask(tmp_path, cfg).parts["encoding"] == 15.0


@pytest.mark.parametrize("changes", [
    {"model": {"max_seconds": 60.0}}, {"model": {"base_precision": "int8"}}, {"model": {"variant": "xl-base"}},
    {"model": {"dora": True}}, {"model": {"adapter": "lokr"}}, {"model": {"gradient_checkpointing": True}},
    {"model": {"section_crops": True}}, {"finetune": {"enabled": True}}, {"family": "heartmula", "model": {}}])
def test_a_run_with_another_speed_does_not_count(tmp_path, changes):
    dataset(tmp_path)
    other = config(tmp_path, **changes)
    if changes.get("family"):
        other["model"] = {}
    earlier(tmp_path, "other", other)
    found = ask(tmp_path, config(tmp_path))
    assert found.text() == ("Time unknown: no earlier run on RTX 5060 Ti (16 GB) with the same model, crop length, precision "
                            "and adapter has measured it. The first one will.")
    assert not found.parts and found.seconds == 0 and ask(tmp_path, other).based_on == 1


def test_settings_that_do_not_matter_and_defaults_left_out_still_match(tmp_path):
    dataset(tmp_path)
    earlier(tmp_path, "a", config(tmp_path, model={"rank": 32, "alpha": 64.0, "hf_cache_dir": "/x", "adapter": "lora",
                                                   "max_seconds": 30, "loudness_lufs": -14.0}, train={"lr": 1e-3}))
    assert ask(tmp_path, config(tmp_path)).based_on == 1


def test_downloaded_runs_count_and_old_damaged_or_foreign_folders_are_skipped(tmp_path):
    dataset(tmp_path)
    cfg = config(tmp_path)
    sent = {**cfg, "dataset": "datasets/ds", "output_dir": "output/b"}  # an instance's paths
    earlier(tmp_path, "b", sent, where="out/_vast/123")
    earlier(tmp_path, "cpu", cfg, gpu=None)
    earlier(tmp_path, "newer-app", {**cfg, "unheard_of": 1})
    for i, timing in enumerate(({}, [1], "x", {"micro_batch": "fast"}, {"micro_batch": -1}, {"micro_batch": True},
                                {"micro_batch": float("nan")}, {"micro_batch": 1e300})):
        earlier(tmp_path, f"bad{i}", cfg, timing=timing)
    folder = tmp_path / "out" / "old"
    folder.mkdir()
    for text in ("{", "[" * 100_000, "[]", "null", '{"state": "done"}'):
        (folder / "status.json").write_text(text, encoding="utf-8")
        assert len(est.history([tmp_path / "out"])) == 1
    (tmp_path / "out" / "no-config").mkdir()
    (tmp_path / "out" / "no-config" / "status.json").write_text(json.dumps({"gpu": "x", "timing": TIMING}))
    # the same folder given twice counts once, and one that is not there is no error
    assert len(est.history([tmp_path / "out", tmp_path / "ds" / ".." / "out", tmp_path / "none"])) == 1


def test_a_status_file_is_read_again_only_when_it_changed(tmp_path, monkeypatch):
    dataset(tmp_path)
    cfg = config(tmp_path)
    run = earlier(tmp_path, "a", cfg)
    for i in range(300):
        earlier(tmp_path, f"r{i}", cfg)
    assert len(est.history([tmp_path / "out"])) == 301
    reads = []
    real = est._read
    monkeypatch.setattr(est, "_read", lambda file, changed: reads.append(file) or real(file, changed))
    started = time.monotonic()
    assert len(est.history([tmp_path / "out"])) == 301 and reads == []
    assert time.monotonic() - started < 2.0
    (run / "status.json").write_text(json.dumps({"gpu": GPU["name"], "timing": {"micro_batch": 7.0}}), encoding="utf-8")
    os.utime(run / "status.json", ns=(1, 1))
    est.history([tmp_path / "out"])
    assert reads == [run / "status.json"]


def test_a_run_whose_settings_arrive_after_its_status_is_read_then(tmp_path):
    dataset(tmp_path)
    run = earlier(tmp_path, "a", config(tmp_path), where="out/_vast/1")
    settings = (run / "run_config.json").read_bytes()
    (run / "run_config.json").unlink()
    assert est.history([tmp_path / "out"]) == []
    (run / "run_config.json").write_bytes(settings)
    assert len(est.history([tmp_path / "out"])) == 1


# ---------------------------------------------------------------- what the run will do

def test_grad_accum_and_the_sample_sets_are_counted(tmp_path):
    dataset(tmp_path)
    earlier(tmp_path, "a", config(tmp_path))
    found = ask(tmp_path, config(tmp_path, train={"steps": 100, "grad_accum": 3},
                                 samples={"every": 30, "at_start": False, "prompts": [{"name": "x"}]}))
    assert found.parts["training"] == 300.0
    assert found.parts["samples"] == pytest.approx(4 * 1 * 20 * 5)  # at 30, 60, 90 and the last step
    none = ask(tmp_path, config(tmp_path, samples={"every": 0, "at_start": False}))
    assert none.parts["samples"] == pytest.approx(1 * 2 * 20 * 5)


def probe_config(root: Path, **changes) -> dict:
    return config(root, probes={"seeds": [1, 2], "held_out": ["s0.wav"]}, **changes)


def test_probes_held_out_excluded_songs_and_the_checks(tmp_path):
    dataset(tmp_path, songs=6)
    earlier(tmp_path, "a", probe_config(tmp_path), held_loss={"songs": ["x", "y"]})
    # every 54 steps, at the sets (540, 1080) and step 0: 21 checks of one song, measured as 8 s for two
    assert len(loss_check_steps(1080, (0, 540))[1]) == 21
    found = ask(tmp_path, probe_config(tmp_path))
    assert found.parts["held-out checks"] == pytest.approx(21 * 4.0)
    # in_style, instrumental, neutral and one held-out song, at two seeds, in three sets
    assert found.parts["samples"] == pytest.approx(3 * 8 * 20 * 5)
    assert found.parts["encoding"] == 6 * 5.0
    (tmp_path / "ds" / ".rulz_dataset.json").write_text(json.dumps({"exclude": ["s0.wav", "s5.wav"]}), encoding="utf-8")
    fewer = ask(tmp_path, probe_config(tmp_path))
    assert fewer.parts["encoding"] == 4 * 5.0 and "held-out checks" not in fewer.parts
    assert fewer.parts["samples"] == pytest.approx(3 * 6 * 20 * 5)
    (tmp_path / "ds" / ".rulz_dataset.json").write_text(json.dumps({"exclude": [f"s{i}.wav" for i in range(6)]}))
    assert "every song is excluded" in ask(tmp_path, probe_config(tmp_path)).text()


def test_the_checks_take_a_tenth_of_the_run_at_most(tmp_path):
    dataset(tmp_path, songs=6)
    earlier(tmp_path, "a", probe_config(tmp_path), timing={**TIMING, "held_out_check": 60.0}, held_loss={"songs": ["x"]})
    found = ask(tmp_path, probe_config(tmp_path))
    others = found.parts["training"] + found.parts["samples"]
    assert found.parts["held-out checks"] == pytest.approx(others / 9 + 60.0)  # and the one before the training
    assert found.parts["held-out checks"] < 21 * 60.0


def test_other_samples_or_scores_leave_only_that_part_unknown(tmp_path):
    dataset(tmp_path)
    earlier(tmp_path, "a", config(tmp_path))
    for changes in ({"steps": 50}, {"seconds": 60.0}, {"guidance": 1.0}):
        found = ask(tmp_path, config(tmp_path, samples=changes))
        assert found.text() == ("Time only partly known on RTX 5060 Ti: training 18 min, encoding up to 1 min. Not known yet: "
                                "samples. Based on 1 earlier run.")
        assert not found.complete and found.seconds == 1080.0  # the encoding may turn out to be nothing
    assert "samples" in ask(tmp_path, config(tmp_path, probes={"held_out": []})).missing


def test_known_parts_are_shown_when_the_training_time_is_not_known(tmp_path):
    dataset(tmp_path, songs=6)
    timing = {k: v for k, v in TIMING.items() if k != "micro_batch"}  # stopped before its 20th step
    earlier(tmp_path, "a", config(tmp_path), timing=timing)
    found = ask(tmp_path, config(tmp_path))
    assert found.text() == ("Time only partly known on RTX 5060 Ti: samples 10 min, encoding up to 1 min. Not known yet: "
                            "training. Based on 1 earlier run.")
    assert not found.complete and found.seconds == 600.0
    # the limit on the held-out checks is a share of the training time too
    earlier(tmp_path, "b", probe_config(tmp_path), timing={**timing, "held_out_check": 60.0}, held_loss={"songs": ["x"]})
    assert ask(tmp_path, probe_config(tmp_path)).missing == {"training": 1, "held-out checks": 1}


def test_a_continued_run_counts_its_remaining_steps(tmp_path):
    dataset(tmp_path, songs=6)
    earlier(tmp_path, "a", probe_config(tmp_path), held_loss={"songs": ["x"]})
    cfg = probe_config(tmp_path, resume_from=str(tmp_path / "out" / "a" / "checkpoints" / "checkpoint-000540"))
    found = ask(tmp_path, cfg)
    assert found.parts["training"] == 540.0
    assert found.parts["samples"] == pytest.approx(1 * 8 * 20 * 5)  # only the last set
    assert found.parts["held-out checks"] == 10 * 8.0  # every 54 steps after step 540


def test_a_race_is_the_sum_of_its_runs_and_encodes_once(tmp_path):
    dataset(tmp_path)
    base = config(tmp_path)
    earlier(tmp_path, "a", base)
    runs = [race_plan.apply_setting(base, "steps", n) for n in (540, 1080)]
    found = ask(tmp_path, *runs)
    assert found.parts["training"] == 1620.0 and found.parts["encoding"] == 15.0
    assert found.text().startswith("About 44 min for 2 runs one after another on RTX 5060 Ti: training 27 min")
    adapters = [race_plan.apply_setting(base, "adapter", a) for a in ("lora", "lokr")]
    partly = ask(tmp_path, *adapters)
    assert not partly.complete and partly.missing["training"] == 1
    assert "Not known yet: training of 1 of the 2 runs, samples of 1 of the 2 runs." in partly.text()
    # with section crops a cached song belongs to one crop length
    crops = config(tmp_path, model={"section_crops": True})
    for seconds in (30.0, 60.0):
        earlier(tmp_path, f"c{seconds:.0f}", race_plan.apply_setting(crops, "max_seconds", seconds))
    twice = ask(tmp_path, *(race_plan.apply_setting(crops, "max_seconds", s) for s in (30.0, 60.0)))
    assert twice.parts["encoding"] == 30.0 and twice.based_on == 2


def test_a_fine_tune_says_what_is_left_out_and_keeps_to_its_own_runs(tmp_path):
    dataset(tmp_path)
    cfg = config(tmp_path, finetune={"enabled": True})
    earlier(tmp_path, "a", cfg)
    assert "LoRA extractions" in ask(tmp_path, cfg).not_included()
    assert "LoRA extractions" not in ask(tmp_path, config(tmp_path)).not_included()
    assert ask(tmp_path, config(tmp_path, finetune={"enabled": True, "window_gb": 6.0})).reason
    assert ask(tmp_path, config(tmp_path, finetune={"enabled": True}, train={"grad_accum": 4})).reason


def test_unknown_says_why_and_nothing_raises(tmp_path, monkeypatch):
    dataset(tmp_path)
    cfg = config(tmp_path)
    assert ask(tmp_path, cfg, gpu=None).text() == "Time unknown: no CUDA GPU was found here."
    earlier(tmp_path, "a", cfg)
    assert "no earlier run on RTX 4090 (24 GB) has measured it" in ask(tmp_path, cfg, gpu={"name": "RTX 4090", "gb": 24}).text()
    assert "does not exist" in ask(tmp_path, {**cfg, "dataset": str(tmp_path / "gone")}).text()
    monkeypatch.setattr(est, "history", lambda roots: 1 / 0)
    assert ask(tmp_path, cfg).text() == "Time unknown: it could not be worked out (the log says why)."


def test_time_text():
    assert [est.time_text(s) for s in (3, 89, 25 * 60, 3600, 5700, 4 * 3600)] == [
        "1 min", "1 min", "25 min", "1 h", "1 h 35 min", "4 h"]


def test_the_families_without_lyrics_are_the_ones_the_trainer_knows(tmp_path):
    from rulzmusic.families.acestep15.stage import AceStepAcousticStage
    from rulzmusic.families.heartmula.stage import HeartMuLaStage
    from rulzmusic.families.stableaudio3.stage import StableAudio3Stage
    from rulzmusic.families.yue2.stage import YuE2Stage

    training = [dataset(tmp_path) / "s0.wav"]
    for family, stage in (("acestep15", AceStepAcousticStage), ("stableaudio3", StableAudio3Stage), ("yue2", YuE2Stage),
                          ("heartmula", HeartMuLaStage)):
        cfg = RunConfig.from_dict({**config(tmp_path), "family": family, "model": {}})
        lyrics = getattr(stage, "supports_lyrics", True)
        assert est._songs_per_set(cfg, training, []) == (2 if lyrics else 1)
        cfg.probes = {"seeds": [1]}
        assert est._songs_per_set(cfg, training, []) == (3 if lyrics else 2)
        assert est.speed_key(cfg)[0] == family


# ---------------------------------------------------------------- the cost row

def test_the_cost_row_for_a_new_a_running_and_a_partly_known_run():
    pytest.importorskip("nicegui")
    from rulzmusic.webui import vastui as v

    row = "Estimated run cost"
    assert dict(v.cost_lines(10, 0, 0.6, 1.5, 0.6))[row] == "about $0.90 for 1 h 30 min of GPU time"
    running = dict(v.cost_lines(10, 0.6, 0, 1.5, 0.6))
    assert running["Instance"] == "already billing"
    assert running[row] == "about $0.90 for 1 h 30 min of GPU time, part of what already bills"
    assert dict(v.cost_lines(10, 0, 0.6, 1.5, 0.6, "samples"))[row] == \
        "more than $0.90 for 1 h 30 min of GPU time; not known yet: samples"
    assert row not in dict(v.cost_lines(10, 0, 0.6, 0.0, 0.6)) and row not in dict(v.cost_lines(10, 0, 0, 1.5, None))


# ---------------------------------------------------------------- the pages (NiceGUI's user simulation)

@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def page(tmp_path, monkeypatch):
    pytest.importorskip("nicegui.testing.user_simulation")
    pytest.importorskip("psutil")
    from nicegui import core
    from nicegui.testing.user_simulation import user_simulation

    from rulzmusic.webui import runconfig, state
    from rulzmusic.webui import vastui as v

    for name in ("VAST_INSTANCE", "CONTAINER_ID"):
        monkeypatch.delenv(name, raising=False)
    app = tmp_path / "app"
    app.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app))
    st = state.reset()
    dataset(tmp_path)
    st.gpu_loaded, st.gpu = True, GPU
    st.form.update(dataset=str(tmp_path / "ds"), output_root=str(tmp_path / "out"), name="new", steps=1080)
    services = {k: getattr(v.SERVICES, k) for k in ("market", "manager", "key_override")}
    st.form.update(grad_accum=1)
    timing = {**TIMING, "render_unit": 0.01}
    earlier(tmp_path, "a", runconfig.to_config(st.form), timing=timing)
    earlier(tmp_path, "b", runconfig.to_config(st.form), timing=timing, gpu="NVIDIA GeForce RTX 4090", gpu_gb=24.0)

    def simulate():
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        return user_simulation(main_file=Path(__file__).with_name("webui_sim_main.py"))

    yield st, simulate, v
    for k, value in services.items():
        setattr(v.SERVICES, k, value)
    state.reset()


def label(user, marker: str) -> str:
    return next(iter(user.find(marker=marker).elements)).text


async def shown(user, marker: str, text: str) -> str:
    import asyncio

    for _ in range(100):
        if text in label(user, marker):
            break
        await asyncio.sleep(0.05)
    assert text in label(user, marker), label(user, marker)
    return label(user, marker)


async def blank(user, marker: str) -> None:
    import asyncio

    for _ in range(100):
        if not label(user, marker):
            return
        await asyncio.sleep(0.05)
    raise AssertionError(label(user, marker))


@pytest.mark.anyio
async def test_the_train_page_shows_the_time_by_start_and_for_a_race(page):
    st, simulate, _ = page
    async with simulate() as user:
        await user.open("/train")
        text = await shown(user, "time-estimate", "About ")
        assert "on RTX 5060 Ti: training 18 min, samples " in text and "Based on 1 earlier run." in text
        assert "Not included: model downloads, loading the models, saving and exporting." in text
        assert label(user, "race-time-estimate") == ""
        next(iter(user.find(marker="race-values").elements)).set_value("8, 16, 32")
        await shown(user, "race-time-estimate", "for 3 runs one after another on RTX 5060 Ti: training 54 min")
        next(iter(user.find(marker="race-values").elements)).set_value("8,")
        await blank(user, "race-time-estimate")
        next(iter(user.find(marker="max-seconds").elements)).set_value(77)
        await shown(user, "time-estimate", "Time unknown: no earlier run on RTX 5060 Ti (16 GB) with the same model")
        next(iter(user.find(marker="race-values").elements)).set_value("8, 16")
        await shown(user, "race-time-estimate", "Time unknown: ")
        user.find(marker="run-on-vast").click()
        await shown(user, "time-estimate", "The send dialog shows the time and the cost")
        await blank(user, "race-time-estimate")


@pytest.mark.anyio
async def test_a_failing_estimate_leaves_start_alone(page, monkeypatch):
    from nicegui import ui

    st, simulate, _ = page
    monkeypatch.setattr(type(st), "run_estimate", lambda *a: 1 / 0)
    async with simulate() as user:
        await user.open("/train")
        import asyncio

        await asyncio.sleep(0.8)
        assert label(user, "time-estimate") == ""
        assert next(iter(user.find(kind=ui.button, content="Start training").elements)).enabled


@pytest.mark.anyio
async def test_the_send_dialog_shows_time_and_cost_for_running_and_new_instances(page):
    from types import SimpleNamespace

    from nicegui import ui

    st, simulate, v = page

    def row(iid, gpu, ram, **kw):
        return {"id": iid, "status": "running", "gpu_name": gpu, "gpu_ram_mb": ram, "num_gpus": 1, "per_hour": 0.5,
                "dph_total": 0.5, "is_rulz": True, "ours": True, "selectable": True, "sends": [], **kw}

    class Manager:
        def preview(self, config, root, gpus=1):
            return SimpleNamespace(files=[], blockers=[], datasets=[], changes=[])

        def instances(self):
            return [row(1, "RTX 4090", 24564), row(2, "RTX 3090", 24576), row(3, "RTX 4090", 24564, num_gpus=2)]

        def sends(self):
            return []

    class Market:
        def prefs(self):
            return {}

    v.SERVICES.install(market=Market(), manager=Manager(), has_key=True)
    dialogs = []
    real = v.SendDialog.build
    v.SendDialog.build = lambda self: (dialogs.append(self), real(self))[1]
    try:
        async with simulate() as user:
            await user.open("/train")
            user.find(marker="run-on-vast").click()
            await user.should_see("Send to vast.ai", retries=40)
            user.find(kind=ui.button, content="Send to vast.ai").click()
            await user.should_see("#1", retries=40)
            await user.should_not_see("Estimated run cost")
            user.find(marker="vast-instance-1").click()
            await user.should_see("Estimated run cost", retries=40)
            await user.should_see("part of what already bills")
            await user.should_see("on RTX 4090: training 18 min")
            await user.should_see("setup, installs, the upload and model downloads on the instance")
            user.find(marker="vast-instance-2").click()
            await user.should_see("Time unknown: no earlier run on RTX 3090 (24 GB)", retries=40)
            await user.should_not_see("Estimated run cost")
            user.find(marker="vast-instance-3").click()
            await user.should_see("the run uses 1 of the 2; the price is for all of them", retries=40)
            offer = SimpleNamespace(gpu_name="RTX 4090", gpu_ram_mb=24564, num_gpus=1, dph_total=0.5, storage_dph=0.02,
                                    type="ask", id=9, inet_down=500)
            dialogs[0].target = {"kind": "rent", "pick": {"offer": offer, "disk": 100}}
            with dialogs[0].dlg:
                dialogs[0].refresh()
            await user.should_see("Estimated run cost", retries=40)
            await user.should_not_see("part of what already bills")
    finally:
        v.SendDialog.build = real
