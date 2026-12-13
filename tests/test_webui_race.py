"""M4 part 2 section 4 WebUI tests: Train page Race group and Monitor page live race tracking and Race card.

Uses NiceGUI's user simulation (`nicegui.testing.user_simulation`) under anyio, with monkeypatched fakes for
`rulzmusic.race`, `st.race` and `state.active_run`."""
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

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

from rulzmusic.webui import audio, jobs, state  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("fake_trainer.py"))

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    from nicegui.app.app_config import AppConfig

    if not hasattr(AppConfig, "reconnect_timeout"):
        AppConfig.reconnect_timeout = 3.0  # type: ignore[attr-defined]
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


class FakeRaceJob:
    """Stand-in for `RaceJob` on `st.race`."""

    kind = "race"

    def __init__(self) -> None:
        self.running = False
        self.started_dirs: list[Path] = []
        self.stop_calls = 0
        self.job_dir: Path | None = None
        self.start_error: Exception | None = None

    def current_job_dir(self) -> Path | None:
        return self.job_dir

    def is_running(self) -> bool:
        return self.running

    def start(self, race_dir: str | Path) -> dict:
        if self.start_error is not None:
            raise self.start_error
        self.job_dir = Path(race_dir)
        self.started_dirs.append(self.job_dir)
        self.running = True
        return {"pid": 1234, "job_dir": str(self.job_dir)}

    def request_stop(self) -> bool:
        self.stop_calls += 1
        self.running = False
        return True


@pytest.fixture
def fake_race(monkeypatch):
    """Install a fake `rulzmusic.race` module in `sys.modules`."""
    mod = types.ModuleType("rulzmusic.race")
    mod.RACE_SETTINGS = {
        "rank": {
            "label": "Rank",
            "type": "int",
            "note": "Alpha keeps the base config's alpha / rank ratio so the LoRA scale does not change.",
        },
        "lr": {
            "label": "Learning rate",
            "type": "float",
            "note": "Training step size for the optimizer.",
        },
        "max_seconds": {
            "label": "Crop length (seconds)",
            "type": "float",
            "note": "Seconds of audio per step.",
        },
        "timestep_mode": {
            "label": "Timestep mode",
            "type": "str",
            "note": "Timestep sampling distribution.",
        },
        "steps": {
            "label": "Steps",
            "type": "int",
            "note": "Total training steps per run.",
        },
    }
    mod.make_calls = []
    mod.races: dict[str, dict] = {}
    mod.make_error: Exception | None = None

    def parse_values(setting: str, text: str) -> list:
        if setting not in mod.RACE_SETTINGS:
            raise ValueError(f"Unknown race setting: {setting}")
        parts = [p.strip() for p in (text or "").split(",") if p.strip()]
        if not 2 <= len(parts) <= 4:
            raise ValueError("Enter 2 to 4 values, comma separated.")
        kind = mod.RACE_SETTINGS[setting]["type"]
        out = []
        for p in parts:
            val = int(p) if kind == "int" else float(p) if kind == "float" else p
            if val in out:
                raise ValueError("Race values must be distinct.")
            out.append(val)
        return out

    def make_race(output_root: str | Path, name: str, setting: str, values: list, base_config: dict) -> Path:
        if mod.make_error is not None:
            raise mod.make_error
        if "probes" not in base_config:
            raise ValueError("a race compares runs by their probe scores: turn Probes and scores on")
        root = Path(output_root)
        race_dir = root / name
        race_dir.mkdir(parents=True, exist_ok=True)
        runs = []
        for v in values:
            val_tag = str(v).replace(".", "p")
            r_name = f"{name}-{setting}-{val_tag}"
            r_dir = root / r_name
            r_dir.mkdir(parents=True, exist_ok=True)
            runs.append({
                "name": r_name,
                "value": v,
                "job_dir": str(r_dir),
                "state": "pending",
                "pid": None,
                "create_time": None,
            })
        data = {
            "version": 1,
            "name": name,
            "setting": setting,
            "values": list(values),
            "base": base_config,
            "runs": runs,
            "state": "pending",
        }
        (race_dir / "race.json").write_text(json.dumps(data), encoding="utf-8")
        mod.races[str(race_dir.resolve())] = data
        mod.make_calls.append({
            "output_root": root,
            "name": name,
            "setting": setting,
            "values": list(values),
            "base": base_config,
            "race_dir": race_dir,
        })
        return race_dir

    def read_race(folder: str | Path) -> dict | None:
        path = Path(folder)
        key = str(path.resolve())
        if key in mod.races:
            return mod.races[key]
        try:
            data = json.loads((path / "race.json").read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    mod.parse_values = parse_values
    mod.make_race = make_race
    mod.read_race = read_race
    monkeypatch.setitem(sys.modules, "rulzmusic.race", mod)
    return mod


@pytest.fixture
def env(tmp_path, monkeypatch, caplog, fake_race):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    st = state.reset()
    audio.ROOTS.clear()
    st.jobs = jobs.JobManager(folder=app_dir, cwd=tmp_path,
                              command=lambda cfg, job_dir: [sys.executable, FAKE, str(job_dir), "quick"])
    st.race = FakeRaceJob()
    active_holder: dict[str, object] = {"dir": None, "running": False}

    def fake_active_run(_st) -> tuple[Path | None, bool]:
        if active_holder["dir"] is not None:
            return Path(str(active_holder["dir"])), bool(active_holder["running"])
        return _st.jobs.current_job_dir(), _st.jobs.is_running()

    monkeypatch.setattr(state, "active_run", fake_active_run, raising=False)
    ds = tmp_path / "ds"
    ds.mkdir()
    make_wav(ds / "song.wav", 1.5)
    (ds / "song.caption.txt").write_text("warm synth pad", encoding="utf-8")
    caplog.set_level(logging.ERROR)
    yield {"state": st, "ds": ds, "app": app_dir, "race": fake_race, "active": active_holder}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


async def test_train_page_race_group_collapsed_by_default_shows_notes_and_secondary_button(env):
    st = env["state"]
    race_mod = env["race"]
    st.form.update(dataset=str(env["ds"]), output_root=str(env["app"] / "output"), name="my-race")
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Race")
        await user.should_see("Each run trains for the full steps, so a race of 3 takes about 3 times as long.")
        await user.should_see("2 to 4 values, comma separated")
        await user.should_see(race_mod.RACE_SETTINGS["rank"]["note"])

        # Collapsed by default.
        race_group = next(iter(user.find(marker="race-group").elements))
        assert race_group.value is False

        # Start training is the one primary button; Start race is secondary.
        start_train_btn = next(iter(user.find(kind=ui.button, content="Start training").elements))
        start_race_btn = next(iter(user.find(kind=ui.button, content="Start race").elements))
        assert "rz-secondary" not in start_train_btn.classes
        assert "rz-secondary" in start_race_btn.classes
        assert start_race_btn.enabled

        # Changing the setting updates the displayed note.
        setting_sel = next(iter(user.find(marker="race-setting").elements))
        setting_sel.set_value("lr")
        await user.should_see(race_mod.RACE_SETTINGS["lr"]["note"])


async def test_train_page_disables_start_race_with_hint_when_probes_off(env):
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), output_root=str(env["app"] / "output"), name="my-race")
    async with simulate() as user:
        await user.open("/train")
        start_race_btn = next(iter(user.find(kind=ui.button, content="Start race").elements))
        assert start_race_btn.enabled
        await user.should_not_see("turn Probes and scores on")

        probes_sw = next(iter(user.find(kind=ui.switch, content="Enable probes and scores").elements))
        probes_sw.set_value(False)
        assert not start_race_btn.enabled
        await user.should_see("turn Probes and scores on")
        hint = next(iter(user.find(marker="race-probes-hint").elements))
        assert hint.visible

        probes_sw.set_value(True)
        assert start_race_btn.enabled
        assert not hint.visible


async def test_train_page_starts_race_and_shows_errors_like_a_run(env):
    st = env["state"]
    race_mod = env["race"]
    out_root = env["app"] / "output"
    st.form.update(dataset=str(env["ds"]), output_root=str(out_root), name="rank-race")
    async with simulate() as user:
        await user.open("/train")

        # Invalid values (fewer than 2) show an error and do not start the race.
        values_in = next(iter(user.find(marker="race-values").elements))
        values_in.set_value("8")
        user.find(kind=ui.button, content="Start race").click()
        await user.should_see("Enter 2 to 4 values, comma separated.")
        assert not race_mod.make_calls
        assert not st.race.started_dirs

        # Valid values build the base config, call make_race and st.race.start(race_dir).
        values_in.set_value("8, 16, 32")
        user.find(kind=ui.button, content="Start race").click()
        assert len(race_mod.make_calls) == 1
        call = race_mod.make_calls[0]
        assert call["output_root"] == out_root
        assert call["name"] == "rank-race"
        assert call["setting"] == "rank"
        assert call["values"] == [8, 16, 32]
        assert call["base"]["name"] == "rank-race"
        assert "probes" in call["base"]
        assert st.race.started_dirs == [out_root / "rank-race"]


async def test_train_page_shows_make_race_and_job_errors_and_disables_while_race_runs(env):
    st = env["state"]
    race_mod = env["race"]
    out_root = env["app"] / "output"
    st.form.update(dataset=str(env["ds"]), output_root=str(out_root), name="err-race", race_values="8, 16")
    race_mod.make_error = ValueError("Run folder err-race-rank-8 is already taken.")
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Start race").click()
        await user.should_see("Run folder err-race-rank-8 is already taken.")
        assert not st.race.started_dirs

        race_mod.make_error = None
        st.race.start_error = jobs.JobError("A training job is running. Wait for it to end or stop it first.")
        user.find(kind=ui.button, content="Start race").click()
        await user.should_see("A training job is running. Wait for it to end or stop it first.")

        # While a race runs, both Start training and Start race are disabled.
        st.race.start_error = None
        st.race.running = True
        await user.open("/train")
        await user.should_see("A race is running")
        assert not next(iter(user.find(kind=ui.button, content="Start training").elements)).enabled
        assert not next(iter(user.find(kind=ui.button, content="Start race").elements)).enabled


async def test_monitor_page_follows_active_run_shows_race_card_and_stops_race(env):
    st = env["state"]
    race_mod = env["race"]
    active = env["active"]
    out_root = env["app"] / "output"
    run1 = out_root / "my-race-rank-8"
    run2 = out_root / "my-race-rank-16"
    run1.mkdir(parents=True)
    run2.mkdir(parents=True)
    (run1 / "status.json").write_text(json.dumps({
        "state": "training", "step": 40, "steps": 100, "loss": 0.55, "avg_loss": 0.60, "lr": 1e-4,
        "losses": [[1, 0.9], [40, 0.55]], "started": 1.0, "updated": 2.0,
    }), encoding="utf-8")
    (run2 / "status.json").write_text(json.dumps({
        "state": "training", "step": 75, "steps": 100, "loss": 0.35, "avg_loss": 0.40, "lr": 1e-4,
        "losses": [[1, 0.8], [75, 0.35]], "started": 3.0, "updated": 4.0,
    }), encoding="utf-8")

    race_dir = out_root / "my-race"
    race_dir.mkdir(parents=True)
    race_data = {
        "version": 1,
        "name": "my-race",
        "setting": "rank",
        "values": [8, 16],
        "base": {},
        "runs": [
            {"name": "my-race-rank-8", "value": 8, "job_dir": str(run1), "state": "running",
             "pid": 111, "create_time": 1.0},
            {"name": "my-race-rank-16", "value": 16, "job_dir": str(run2), "state": "pending",
             "pid": None, "create_time": None},
        ],
        "state": "running",
    }
    race_mod.races[str(race_dir.resolve())] = race_data
    st.race.job_dir = race_dir
    st.race.running = True
    active["dir"] = run1
    active["running"] = True

    async with simulate() as user:
        await user.open("/monitor")
        # Shows the current run from state.active_run(st) and the Race card.
        await user.should_see("my-race-rank-8")
        await user.should_see("Step 40 of 100")
        await user.should_see("Race")
        await user.should_see("Setting: Rank")
        await user.should_see("Current run: my-race-rank-8")
        await user.should_see("my-race-rank-16")
        await user.should_see("Running")
        await user.should_see("Pending")
        await user.should_see("Compare the runs")

        # Status in the Race card always has both a word and an icon.
        row1 = next(iter(user.find(marker="race-run-my-race-rank-8").elements))
        status_rows = [c for c in row1.default_slot.children if "rz-status" in getattr(c, "classes", [])]
        assert status_rows
        for sr in status_rows:
            icons = [c for c in sr.default_slot.children if isinstance(c, ui.icon)]
            labels = [c for c in sr.default_slot.children if isinstance(c, ui.label)]
            assert len(icons) == 1 and len(labels) == 1 and labels[0].text

        # Link "Compare the runs" goes to /compare.
        compare_link = next(iter(user.find(marker="compare-runs-link").elements))
        assert compare_link._props.get("href") == "/compare"

        # Advance active_run to run 2: the Monitor follows the current run live.
        race_data["runs"][0]["state"] = "done"
        race_data["runs"][1]["state"] = "running"
        active["dir"] = run2
        await user.should_see("Step 75 of 100", retries=30)
        await user.should_see("Current run: my-race-rank-16")
        await user.should_see("Done")

        # Clicking Stop on a race asks first; confirming calls st.race.request_stop().
        user.find(kind=ui.button, content="Stop").click()
        await user.should_see("Stop the race?", retries=50)
        assert st.race.stop_calls == 0
        user.find(kind=ui.button, content="Stop the race").click()
        assert await wait_until(lambda: st.race.stop_calls == 1)


async def test_monitor_page_hides_race_card_for_single_run(env):
    active = env["active"]
    single = env["app"] / "output" / "single-run"
    single.mkdir(parents=True)
    (single / "status.json").write_text(json.dumps({
        "state": "done", "step": 20, "steps": 20, "loss": 0.4, "losses": [[1, 0.8], [20, 0.4]],
        "started": 1.0, "updated": 2.0,
    }), encoding="utf-8")
    active["dir"] = single
    active["running"] = False

    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("single-run")
        await user.should_see("Step 20 of 20")
        await user.should_not_see("Compare the runs")

