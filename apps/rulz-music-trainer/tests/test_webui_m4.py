"""M4 part 1 WebUI tests: Dataset held-out ticks, Train probes and scores, Monitor scores card and drift chart.

Uses NiceGUI's user simulation (`nicegui.testing.user_simulation`) under anyio, like `test_webui_pages.py`.
`rulzmusic.probes` (`choose_held_out`) is faked in `sys.modules`; Monitor tests use hand-made `status.json` dicts with
the section 3 keys (`held_out`, `scores`, `probe_summary`)."""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
import types
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

from rulzmusic.webui import audio, dataset, jobs, monitor_page, state, theme  # noqa: E402
from rulzmusic.webui import runconfig as rc  # noqa: E402
from rulzmusic.webui.player import Player  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("fake_trainer.py"))

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds: float = 10.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


def make_wav(path: Path, seconds: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (0.25 * np.sin(np.arange(int(8000 * seconds)) / 20)).astype("float32")
    sf.write(str(path), data, 8000)
    return path


@pytest.fixture
def fake_probes(monkeypatch):
    """Install a minimal fake `rulzmusic.probes` module with `choose_held_out`."""
    mod = types.ModuleType("rulzmusic.probes")
    mod.calls = []
    mod.picks = ["two.wav"]

    def choose_held_out(dataset_dir):
        mod.calls.append(Path(dataset_dir))
        return list(mod.picks)

    mod.choose_held_out = choose_held_out
    monkeypatch.setitem(sys.modules, "rulzmusic.probes", mod)
    return mod


@pytest.fixture
def env(tmp_path, monkeypatch, caplog, fake_probes):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    st = state.reset()
    audio.ROOTS.clear()
    st.jobs = jobs.JobManager(folder=app_dir, cwd=tmp_path,
                              command=lambda cfg, job_dir: [sys.executable, FAKE, str(job_dir), "quick"])
    ds = tmp_path / "ds"
    ds.mkdir()
    for name in ("one", "two", "three"):
        make_wav(ds / f"{name}.wav", 1.5)
        (ds / f"{name}.caption.txt").write_text(f"caption for {name}", encoding="utf-8")
    caplog.set_level(logging.ERROR)
    yield {"state": st, "ds": ds, "app": app_dir, "probes": fake_probes}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


# ---- 1. dataset.py held-out helpers -----------------------------------------------------------------------------

def test_read_and_write_held_out_round_trip_and_automatic_fallback(env, monkeypatch):
    ds = env["ds"]
    probes = env["probes"]

    # Missing file / missing key uses rulzmusic.probes.choose_held_out and does not write .rulz_dataset.json.
    held, automatic = dataset.read_held_out(ds)
    assert held == ["two.wav"] and automatic is True
    assert probes.calls == [ds]
    assert not (ds / dataset.RIGHTS_FILE).exists()

    # Writing held_out keeps other keys in .rulz_dataset.json and switches automatic to False.
    dataset.save_rights(ds, "own", "studio recordings")
    dataset.save_lrclib(ds, True)
    dataset.write_held_out(ds, ["one.wav", "three.wav", "one.wav"])
    held, automatic = dataset.read_held_out(ds)
    assert held == ["one.wav", "three.wav"] and automatic is False
    saved = json.loads((ds / dataset.RIGHTS_FILE).read_text(encoding="utf-8"))
    assert saved["rights"] == {"source": "own", "note": "studio recordings"} and saved["lrclib"] is True
    assert saved["held_out"] == ["one.wav", "three.wav"]

    # Paths that no longer exist are ignored; an empty list means none is held out (not automatic).
    dataset.write_held_out(ds, ["one.wav", "vanished.wav"])
    assert dataset.read_held_out(ds) == (["one.wav"], False)
    dataset.write_held_out(ds, [])
    assert dataset.read_held_out(ds) == ([], False)

    # Malformed .rulz_dataset.json is refused on write and never replaced.
    for broken in ("{not json", "[1, 2]"):
        (ds / dataset.RIGHTS_FILE).write_text(broken, encoding="utf-8")
        with pytest.raises(ValueError, match="fix or delete it"):
            dataset.write_held_out(ds, ["one.wav"])
        assert (ds / dataset.RIGHTS_FILE).read_text(encoding="utf-8") == broken

    with pytest.raises(ValueError, match="held_out"):
        dataset.write_held_out(ds, "one.wav")  # type: ignore[arg-type]

    # If rulzmusic.probes cannot be imported at all, automatic fallback returns ([], True).
    (ds / dataset.RIGHTS_FILE).unlink()
    monkeypatch.setitem(sys.modules, "rulzmusic.probes", None)
    assert dataset.read_held_out(ds) == ([], True)


def test_rights_then_held_out_writes_keep_both_keys(tmp_path):
    ds = tmp_path / "ds"
    ds.mkdir()
    dataset.save_rights(ds, "licensed", "label deal")
    dataset.write_held_out(ds, ["a.wav"])
    dataset.save_lrclib(ds, True)
    saved = json.loads((ds / dataset.RIGHTS_FILE).read_text(encoding="utf-8"))
    assert saved["rights"] == {"source": "licensed", "note": "label deal"}
    assert saved["held_out"] == ["a.wav"] and saved["lrclib"] is True


def test_dataset_file_update_waits_for_the_dataset_lock(tmp_path):
    import threading

    from rulzmusic.prep.store import dataset_lock

    ds = tmp_path / "ds"
    ds.mkdir()
    holding = threading.Event()

    def hold_lock_briefly() -> None:
        with dataset_lock(ds):
            holding.set()
            time.sleep(0.3)

    worker = threading.Thread(target=hold_lock_briefly)
    worker.start()
    assert holding.wait(5)
    started = time.monotonic()
    dataset.save_rights(ds, "own", "")  # must wait for the other thread's hold to end
    waited = time.monotonic() - started
    worker.join()
    assert waited >= 0.2
    assert dataset.read_rights(ds)["source"] == "own"


# ---- 2. runconfig.py probes mapping and validation --------------------------------------------------------------

def make_form(tmp_path: Path, **over):
    ds = tmp_path / "ds"
    ds.mkdir(exist_ok=True)
    form = rc.form_defaults(str(tmp_path / "out"), str(ds))
    form.update(over)
    return form


def test_runconfig_probes_defaults_mapping_and_off_switch(tmp_path, fake_probes):
    form = make_form(tmp_path)
    assert form["probes_enabled"] is True and form["probes_seeds"] == 4
    assert form["probes_neutral"] == rc.DEFAULT_NEUTRAL_CAPTION
    assert form["probes_scores"] == ["clap", "memorization", "lyrics", "aesthetics"]
    assert form["probes_device"] == "auto"

    errors, cfg = rc.validate(form)
    assert errors == [] and cfg is not None
    assert cfg["probes"] == {
        "seeds": [42, 7, 1234, 99],
        "held_out": None,
        "neutral": "acoustic folk song with a solo singer and guitar",
        "scores": ["clap", "memorization", "lyrics", "aesthetics"],
        "device": "auto",
    }

    # Turning probes off omits the probes section completely.
    errors, cfg_off = rc.validate(make_form(tmp_path, probes_enabled=False))
    assert errors == [] and cfg_off is not None and "probes" not in cfg_off
    assert "probes" not in yaml.safe_load(rc.to_yaml(cfg_off))

    # The wizard recommendation leaves probes on.
    rec = rc.recommend(16, 8)
    assert rec["probes_enabled"] is True

    # Seed counts, explicit lists and comma-separated strings all map to distinct integer seed lists.
    assert rc.to_config(make_form(tmp_path, probes_seeds=2))["probes"]["seeds"] == [42, 7]
    assert len(rc.to_config(make_form(tmp_path, probes_seeds=6))["probes"]["seeds"]) == 6
    assert rc.to_config(make_form(tmp_path, probes_seeds=[11, 22, 33]))["probes"]["seeds"] == [11, 22, 33]
    assert rc.to_config(make_form(tmp_path, probes_seeds="11, 22, 33"))["probes"]["seeds"] == [11, 22, 33]


@pytest.mark.parametrize("over,needle", [
    ({"probes_seeds": 0}, "seeds"),
    ({"probes_seeds": -2}, "seeds"),
    ({"probes_seeds": 1.5}, "seeds"),
    ({"probes_seeds": "bad"}, "seeds"),
    ({"probes_seeds": [10, 10]}, "seeds"),
    ({"probes_seeds": []}, "seeds"),
    ({"probes_neutral": "   "}, "neutral"),
    ({"probes_device": "cuda"}, "device"),
    ({"probes_scores": ["clap", "bogus"]}, "scores"),
    ({"probes_held_out": "not-a-list"}, "held_out"),
])
def test_runconfig_validates_probes_fields(tmp_path, fake_probes, over, needle):
    errors, _ = rc.validate(make_form(tmp_path, **over))
    assert errors and any(needle in e for e in errors), errors


# ---- 3. Dataset page held-out UI --------------------------------------------------------------------------------

async def test_dataset_page_shows_automatic_held_out_and_ticks_save_to_dataset_json(env):
    env["state"].dataset_dir = str(env["ds"])
    ds = env["ds"]
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("one.wav", retries=50)
        await user.should_see("1 of 3 songs held out (automatic)", retries=50)
        assert not (ds / dataset.RIGHTS_FILE).exists()

        box_one = next(iter(user.find(marker="held-out-one.wav").elements))
        box_two = next(iter(user.find(marker="held-out-two.wav").elements))
        box_three = next(iter(user.find(marker="held-out-three.wav").elements))
        assert box_two.value is True and box_one.value is False and box_three.value is False

        # Tick one.wav as held out too: writes .rulz_dataset.json and drops "(automatic)".
        box_one.set_value(True)
        await user.should_see("2 of 3 songs held out", retries=50)
        await user.should_not_see("songs held out (automatic)")
        saved = json.loads((ds / dataset.RIGHTS_FILE).read_text(encoding="utf-8"))
        assert saved["held_out"] == ["one.wav", "two.wav"]

        # A malformed .rulz_dataset.json refuses the write and reverts the tick.
        (ds / dataset.RIGHTS_FILE).write_text("{broken", encoding="utf-8")
        box_three.set_value(True)
        await user.should_see("not valid JSON", retries=30)
        assert await wait_until(lambda: box_three.value is False)
        assert (ds / dataset.RIGHTS_FILE).read_text(encoding="utf-8") == "{broken"


# ---- 4. Train page probes and scores UI -------------------------------------------------------------------------

async def test_train_page_probes_and_scores_group_updates_config_and_validates(env):
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), output_root=str(env["app"] / "output"), name="probe-run")
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Probes and scores")
        await user.should_see("CLAP style")
        await user.should_see("Memorization")
        await user.should_see("Lyric accuracy (WER)")
        await user.should_see("Audiobox aesthetics")

        code = next(iter(user.find(kind=ui.code).elements))
        cfg = yaml.safe_load(code._props["content"])
        assert cfg["probes"]["seeds"] == [42, 7, 1234, 99]
        assert cfg["probes"]["scores"] == ["clap", "memorization", "lyrics", "aesthetics"]
        assert cfg["probes"]["device"] == "auto"

        # Untick Audiobox aesthetics and change device to cpu.
        aes_chk = next(iter(user.find(kind=ui.checkbox, content="Audiobox aesthetics").elements))
        aes_chk.set_value(False)
        dev_sel = next(el for el in user.find(kind=ui.select).elements if el._props.get("label") == "Score device")
        dev_sel.set_value("cpu")
        cfg = yaml.safe_load(code._props["content"])
        assert cfg["probes"]["scores"] == ["clap", "memorization", "lyrics"]
        assert cfg["probes"]["device"] == "cpu"

        # Switch probes off: probes block disappears from the YAML.
        probes_sw = next(iter(user.find(kind=ui.switch, content="Enable probes and scores").elements))
        probes_sw.set_value(False)
        cfg_off = yaml.safe_load(code._props["content"])
        assert "probes" not in cfg_off

        # Switch probes back on and clear the neutral caption: validation error blocks Start training.
        probes_sw.set_value(True)
        neutral_in = next(el for el in user.find(kind=ui.input).elements if el._props.get("label") == "Neutral caption")
        neutral_in.set_value("")
        await user.should_see("probes.neutral must be a caption")
        start_btn = next(iter(user.find(kind=ui.button, content="Start training").elements))
        assert not start_btn.enabled


# ---- 5. Monitor page scores card, chart and step renders --------------------------------------------------------

def sample_scored_status() -> dict:
    return {
        "state": "done", "step": 150, "steps": 150, "loss": 0.42, "avg_loss": 0.48, "lr": 1e-4,
        "losses": [[1, 0.9], [75, 0.6], [150, 0.42]],
        "held_out": ["two.wav"],
        "samples": [
            {"step": 0, "name": "neutral_s42", "path": "samples/step-000000/neutral_s42.wav", "seconds": 1.0},
            {"step": 75, "name": "neutral_s42", "path": "samples/step-000075/neutral_s42.wav", "seconds": 1.0},
            {"step": 150, "name": "in_style_s42", "path": "samples/step-000150/in_style_s42.wav", "seconds": 1.0},
        ],
        "scores": [
            {"step": 0, "probe": "neutral", "seed": 42, "path": "samples/step-000000/neutral_s42.wav",
             "style_train": 0.510, "style_held_out": 0.490, "prompt_match": 0.620, "from_start": None,
             "melody": 0.210, "melody_track": "one.wav", "lyrics": None, "lyrics_track": None,
             "flagged": False, "wer": None, "aesthetics": {"CE": 6.5, "CU": 6.8, "PC": 5.9, "PQ": 7.10}},
            {"step": 75, "probe": "neutral", "seed": 42, "path": "samples/step-000075/neutral_s42.wav",
             "style_train": 0.555, "style_held_out": 0.525, "prompt_match": 0.610, "from_start": 0.912,
             "melody": 0.240, "melody_track": "one.wav", "lyrics": None, "lyrics_track": None,
             "flagged": False, "wer": None, "aesthetics": {"CE": 6.7, "CU": 6.9, "PC": 6.0, "PQ": 7.25}},
            {"step": 150, "probe": "in_style", "seed": 42, "path": "samples/step-000150/in_style_s42.wav",
             "style_train": 0.680, "style_held_out": 0.540, "prompt_match": 0.640, "from_start": 0.845,
             "melody": 0.940, "melody_track": "one.wav", "lyrics": 0.350, "lyrics_track": "three.wav",
             "flagged": True, "wer": 0.220, "aesthetics": {"CE": 6.8, "CU": 7.0, "PC": 6.1, "PQ": 7.40}},
        ],
        "probe_summary": [
            {"step": 0, "drift": 0.0, "drift_spread": 0.0, "held_out": 0.490, "held_out_spread": 0.020,
             "wer_change": 0.0, "wer_change_spread": 0.0, "pq": 7.100, "pq_spread": 0.110, "flagged": []},
            {"step": 75, "drift": 0.045, "drift_spread": 0.015, "held_out": 0.525, "held_out_spread": 0.018,
             "wer_change": -0.035, "wer_change_spread": 0.012, "pq": 7.250, "pq_spread": 0.140, "flagged": []},
            {"step": 150, "drift": 0.062, "drift_spread": 0.019, "held_out": 0.540, "held_out_spread": 0.022,
             "wer_change": -0.048, "wer_change_spread": 0.016, "pq": 7.400, "pq_spread": 0.150,
             "flagged": [{"probe": "in_style", "seed": 42, "track": "one.wav"}]},
        ],
        "checkpoints": ["checkpoints/checkpoint-000150"], "exports": {"lora": "scored.safetensors"},
        "started": 1.0, "updated": 2.0,
    }


def test_drift_chart_options_use_theme_palette_and_spread_band():
    summary = sample_scored_status()["probe_summary"]
    dark = monitor_page.drift_chart_options(summary, theme.PALETTE["dark"])
    assert dark["series"][0]["data"] == [[0, 0.0], [75, 0.045], [150, 0.062]]
    assert dark["series"][0]["lineStyle"]["color"] == theme.PALETTE["dark"]["chart1"]  # charts in blue (design guide)
    assert dark["series"][1]["data"] == [[0, 0.0], [75, pytest.approx(0.030)], [150, pytest.approx(0.043)]]
    # the band: an invisible lower series plus a stacked height series whose area is filled
    band = next(s for s in dark["series"] if s.get("areaStyle"))
    assert band["areaStyle"]["color"] == theme.PALETTE["dark"]["border"]
    assert band["stack"] == dark["series"][1]["stack"]
    assert band["data"] == [[0, 0.0], [75, pytest.approx(0.030)], [150, pytest.approx(0.038)]]
    # step 75: drift 0.045 +/- spread 0.015 -> the band runs from 0.030 (lower series) up to 0.060 (lower + height)
    lower_75 = dark["series"][1]["data"][1][1]
    height_75 = band["data"][1][1]
    assert lower_75 == pytest.approx(0.030)
    assert lower_75 + height_75 == pytest.approx(0.060)


def test_drift_chart_stacks_the_band_on_a_lower_edge_below_zero():
    # ECharts' default stackStrategy ("samesign") does not add a positive height to a negative lower edge: a drift
    # smaller than its spread would get a band up to 2 * spread
    options = monitor_page.drift_chart_options([{"step": 5, "drift": 0.01, "drift_spread": 0.03}], theme.PALETTE["dark"])
    stacked = [s for s in options["series"] if s.get("stack") == "band"]
    assert stacked[0]["data"] == [[5, pytest.approx(-0.02)]]
    assert [s.get("stackStrategy") for s in stacked] == ["all", "all"]


async def test_monitor_hides_scores_card_when_scores_missing(env):
    run_dir = env["app"] / "output" / "plain-run"
    run_dir.mkdir(parents=True)
    (run_dir / "status.json").write_text(json.dumps({
        "state": "done", "step": 10, "steps": 10, "loss": 0.5, "losses": [[1, 1.0], [10, 0.5]],
        "started": 1.0, "updated": 2.0,
    }), encoding="utf-8")
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("plain-run")
        await user.should_not_see(monitor_page.SCORES_HINT)


async def test_monitor_shows_scores_table_flags_and_clicking_step_shows_renders(env):
    run_dir = env["app"] / "output" / "scored-run"
    for rel in ("samples/step-000000/neutral_s42.wav", "samples/step-000075/neutral_s42.wav",
                "samples/step-000150/in_style_s42.wav"):
        make_wav(run_dir / rel, 1.0)
    (run_dir / "status.json").write_text(json.dumps(sample_scored_status()), encoding="utf-8")

    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("scored-run")
        await user.should_see(monitor_page.SCORES_HINT)
        await user.should_see("Held-out songs: two.wav")
        await user.should_see("0.045 \u00b1 0.015")
        await user.should_see("0.525 \u00b1 0.018")
        await user.should_see("-0.035 \u00b1 0.012")
        await user.should_see("7.250 \u00b1 0.140")
        await user.should_see("Flagged: one.wav")

        # Clicking step 150 shows its renders (player) and per-render scores.
        user.find(marker="step-150").click()
        await user.should_see("Step 150 renders", retries=50)
        await user.should_see("in_style (seed 42)")
        await user.should_see("Style (train): 0.680")
        await user.should_see("Held-out: 0.540")
        await user.should_see("Prompt match: 0.640")
        await user.should_see("From start: 0.845")
        await user.should_see("WER: 0.220")
        await user.should_see("Melody copy: 0.940 (one.wav)")
        await user.should_see("Lyric overlap: 0.350 (three.wav)")
        assert await wait_until(lambda: len(list(user.find(kind=Player).elements)) >= 4)

        # Look rules: memorization flag uses warn tone with warning icon + word, never colour alone.
        flag_row = next(iter(user.find(marker="flagged-step-150").elements))
        assert "warn" in flag_row.classes and "rz-status" in flag_row.classes
        icons = [c for c in flag_row.default_slot.children if isinstance(c, ui.icon)]
        assert len(icons) == 1 and icons[0]._props.get("name") == "warning"

        # Switching look updates the drift chart palette too.
        charts = list(user.find(kind=ui.echart).elements)
        assert len(charts) == 2
        # the drift chart is the one with the spread band (three series); the two charts come in either order
        drift_echart = next(c for c in charts if len(c.options.get("series", [])) >= 3)

        def band_colour() -> str:
            return next(s for s in drift_echart.options["series"] if s.get("areaStyle"))["areaStyle"]["color"]

        assert band_colour() == theme.PALETTE["dark"]["border"]
        toggle_btn = next(el for el in user.find(kind=ui.button).elements
                          if el._props.get("icon") in ("light_mode", "dark_mode"))
        from nicegui.testing.user_interaction import UserInteraction
        UserInteraction(user, {toggle_btn}, "look").click()
        assert band_colour() == theme.PALETTE["light"]["border"]


async def test_wizard_leaves_probes_on_and_encode_config_omits_probes(env):
    from rulzmusic.webui import dataset_page

    st = env["state"]
    st.form["probes_enabled"] = False
    st.dataset_dir = str(env["ds"])
    async with simulate() as user:
        await user.open("/wizard")
        await user.should_see("3 songs", retries=50)
        user.find(kind=ui.button, content="Create run").click()
        assert st.form["probes_enabled"] is True

    text = dataset_page.encode_config_text(st.form, str(env["ds"]), str(env["app"] / "enc"))
    parsed = yaml.safe_load(text)
    assert "samples" not in parsed and "probes" not in parsed

