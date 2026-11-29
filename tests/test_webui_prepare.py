"""The Dataset page's Prepare card, the per-song badges and suggestions, and the prep job manager.

`rulzmusic.prepare` is built by another module; a small stand-in with the contract's names (`load_prep`,
`resolve_field`, `mark_reviewed`) is put into `sys.modules` here, so these tests do not depend on it. The job itself is
the fake trainer script (no model, no GPU). Page tests use NiceGUI's user simulation like test_webui_pages."""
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

from rulzmusic.webui import audio, dataset, jobs, prep, state  # noqa: E402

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


async def wait_until(fn, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


def field(value, source="acestep", flag=True, status="written", **extra):
    return {"value": value, "source": source, "flag": flag, "status": status, **extra}


def make_fake_prepare(records: dict):
    """A stand-in for rulzmusic.prepare: records are keyed by the audio file name."""
    mod = types.ModuleType("rulzmusic.prepare")
    mod.calls = []

    def load_prep(dataset_dir, audio_path):
        rec = records.get(Path(audio_path).name)
        return json.loads(json.dumps(rec)) if rec else None

    def resolve_field(dataset_dir, audio_path, name, action):
        mod.calls.append(("resolve", Path(audio_path).name, name, action))
        info = records[Path(audio_path).name]["fields"][name]
        if action == "accept":
            if name == "caption":
                Path(audio_path).with_suffix(".caption.txt").write_text(str(info["value"]), encoding="utf-8")
            info["status"], info["reviewed"] = "accepted", True
        else:
            info["status"] = "dismissed"

    def mark_reviewed(dataset_dir, audio_path, name):
        mod.calls.append(("reviewed", Path(audio_path).name, name))
        records[Path(audio_path).name]["fields"][name]["reviewed"] = True

    mod.load_prep, mod.resolve_field, mod.mark_reviewed = load_prep, resolve_field, mark_reviewed
    return mod


@pytest.fixture
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    st = state.reset()
    audio.ROOTS.clear()
    commands = []

    def prep_command(dataset_dir, job_dir, options):
        commands.append({"dataset": str(dataset_dir), "job_dir": str(job_dir), "options": list(options)})
        return [sys.executable, FAKE, str(job_dir), "wait"]

    st.jobs = jobs.JobManager(folder=app_dir, cwd=tmp_path,
                              command=lambda cfg, job_dir: [sys.executable, FAKE, str(job_dir), "wait"])
    st.prep = jobs.PrepJob(folder=app_dir, cwd=tmp_path, command=prep_command)
    st.link_jobs()
    ds = tmp_path / "ds"
    ds.mkdir()
    data = (0.3 * np.sin(np.arange(16000) / 20)).astype("float32")
    for name in ("one", "two"):
        sf.write(str(ds / f"{name}.wav"), data, 8000)
    (ds / "one.caption.txt").write_text("my own caption", encoding="utf-8")
    records = {
        "one.wav": {"version": 1, "audio": "one.wav", "fields": {
            "caption": field("A melancholic piano", "acestep-captioner", status="suggested"),
            "lyrics": field("[Verse 1]\nla la", status="written"),
            "bpm": field(82, "beat_this", flag=False, status="written"),
        }},
    }
    fake = make_fake_prepare(records)
    monkeypatch.setitem(sys.modules, "rulzmusic.prepare", fake)
    caplog.set_level(logging.ERROR)
    yield {"state": st, "ds": ds, "app": app_dir, "records": records, "fake": fake, "commands": commands}
    st.prep.request_stop() if st.prep.is_running() else None
    st.jobs.request_stop() if st.jobs.is_running() else None
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


# ---- pure helpers -----------------------------------------------------------------------------------------------

def test_badge_helpers_read_the_record():
    rec = {"fields": {"caption": field("x", status="suggested"), "lyrics": field("y"),
                      "bpm": field(80, flag=False), "keyscale": field("A minor", status="written", reviewed=True)}}
    assert prep.needs_read(rec) == ["lyrics"]  # flagged, written, not reviewed
    assert prep.suggestions(rec) == ["caption"]
    assert prep.needs_read(None) == [] and prep.suggestions(None) == []
    assert prep.needs_read({"fields": "broken"}) == []


def test_missing_backend_gives_no_records(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "rulzmusic.prepare", None)  # an import of it raises ImportError
    assert prep.safe_load(tmp_path, tmp_path / "a.wav") is None


def test_build_args():
    form = prep.default_form()
    assert prep.build_args(form) == ["--lyrics", "auto", "--captions", "acestep", "--analysis"]
    form.update(lyrics=False, analysis=False, lyrics_source="whisper")
    assert prep.build_args(form, only=["sub/-x.wav"], redo=True, hf_cache_dir=" D:/hf ") == [
        "--lyrics", "none", "--captions", "acestep", "--no-analysis", "--only=sub/-x.wav", "--redo",
        "--hf-cache-dir", "D:/hf"]
    form.update(captions=False)
    with pytest.raises(ValueError):
        prep.build_args(form)


# ---- dataset file helpers --------------------------------------------------------------------------------------

def test_lrclib_switch_keeps_other_keys_and_refuses_a_malformed_file(env):
    ds = env["ds"]
    assert dataset.read_lrclib(ds) is False
    (ds / dataset.RIGHTS_FILE).write_text(json.dumps({"rights": {"source": "own", "note": "n"}}))
    dataset.save_lrclib(ds, True)
    saved = json.loads((ds / dataset.RIGHTS_FILE).read_text())
    assert saved == {"rights": {"source": "own", "note": "n"}, "lrclib": True} and dataset.read_lrclib(ds) is True
    dataset.save_rights(ds, "licensed", "x")  # the rights save keeps the switch
    assert dataset.read_lrclib(ds) is True
    (ds / dataset.RIGHTS_FILE).write_text("{broken")
    with pytest.raises(ValueError, match="not valid JSON"):
        dataset.save_lrclib(ds, True)
    assert (ds / dataset.RIGHTS_FILE).read_text() == "{broken"


def test_save_meta_merges_into_the_json_and_never_touches_other_keys(env):
    ds = env["ds"]
    audio_path = ds / "one.wav"
    assert dataset.save_meta(audio_path, ds, "", "") == [] and not (ds / "one.json").exists()
    assert dataset.save_meta(audio_path, ds, "120.0", " A minor ") == ["bpm", "keyscale"]
    (ds / "one.json").write_text(json.dumps({"caption": "keep", "bpm": 120, "keyscale": "A minor", "x": [1]}))
    assert dataset.save_meta(audio_path, ds, "121.5", "A minor") == ["bpm"]
    assert json.loads((ds / "one.json").read_text()) == {"caption": "keep", "bpm": 121.5, "keyscale": "A minor", "x": [1]}
    assert dataset.save_meta(audio_path, ds, "", "A minor") == ["bpm"]  # empty removes the key
    assert "bpm" not in json.loads((ds / "one.json").read_text())
    for bad in ("fast", "5", "999"):
        with pytest.raises(ValueError):
            dataset.save_meta(audio_path, ds, bad, "")
    (ds / "one.json").write_text("[1]")
    with pytest.raises(ValueError, match="not a JSON object"):
        dataset.save_meta(audio_path, ds, "100", "")
    assert (ds / "one.json").read_text() == "[1]"


def test_song_rows_carry_the_prep_state(env):
    rows = {r["rel"]: r for r in dataset.load_songs(env["ds"])}
    assert rows["one.wav"]["read"] == ["lyrics"] and rows["one.wav"]["suggested"] == ["caption"]
    assert rows["two.wav"]["prep"] is None and rows["two.wav"]["read"] == []
    assert prep.missing_count(list(rows.values())) == 2  # a partial record counts, like no record


# ---- the job manager ---------------------------------------------------------------------------------------------

async def test_prep_job_runs_in_its_own_folder_and_excludes_training(env):
    st = env["state"]
    job_dir = jobs.prep_job_dir(st.output_root(), env["ds"], "20261129T101500Z")
    assert job_dir.parent.name == "_prepare" and job_dir.name == "ds-20261129T101500Z"
    st.prep.start(job_dir, env["ds"], ["--lyrics", "auto"])
    assert await wait_until(lambda: jobs.read_status(job_dir) is not None)
    assert st.prep.is_running() and st.prep.current_job_dir() == job_dir
    assert st.jobs.current_job_dir() is None  # the trainer's record is untouched
    assert sorted(p.name for p in job_dir.iterdir()) == ["prepare.log", "status.json"]  # no config.yaml
    assert env["commands"][0]["options"] == ["--lyrics", "auto"]
    with pytest.raises(jobs.JobError, match="dataset preparation job is already running"):
        st.prep.start(jobs.prep_job_dir(st.output_root(), env["ds"], "20261129T101501Z"), env["ds"])
    with pytest.raises(jobs.JobError, match="dataset preparation job is running"):
        st.jobs.start(st.output_root() / "run1", "x: 1\n")
    assert not (st.output_root() / "run1").exists()
    assert st.prep.request_stop()
    assert await wait_until(lambda: not st.prep.is_running())
    assert jobs.read_status(job_dir)["state"] == "stopped"


async def test_training_blocks_prep(env):
    st = env["state"]
    st.jobs.start(st.output_root() / "run1", "x: 1\n")
    with pytest.raises(jobs.JobError, match="training job is running"):
        st.prep.start(jobs.prep_job_dir(st.output_root(), env["ds"], "20261129T101500Z"), env["ds"])
    assert st.jobs.request_stop()
    assert await wait_until(lambda: not st.jobs.is_running())


def test_prep_states_and_job_dir_names():
    assert jobs.prep_display_state({"state": "transcribing"}, True) == "transcribing"
    assert jobs.prep_display_state({"state": "captioning"}, False) == "interrupted"
    assert jobs.prep_display_state(None, True) == "starting" and jobs.prep_display_state(None, False) == "none"
    name = jobs.prep_job_dir("out", "D:/music/My Songs (old)/", "20261129T101500Z").name
    assert name == "My-Songs-old-20261129T101500Z" and jobs.job_name_error(name) is None
    long = jobs.prep_job_dir("out", "x" * 200, "20261129T101500Z").name
    assert jobs.job_name_error(long) is None


# ---- the page ------------------------------------------------------------------------------------------------------

async def open_dataset(user, env):
    env["state"].dataset_dir = str(env["ds"])
    await user.open("/dataset")
    await user.should_see("one.wav", retries=50)


def button_of(user, text):
    return next(iter(user.find(kind=ui.button, content=text).elements))


async def test_rows_show_badges_and_the_card_is_there(env):
    async with simulate() as user:
        await open_dataset(user, env)
        await user.should_see("Prepare all")
        await user.should_see("Prepare missing only")
        await user.should_see("Look up lyrics on lrclib.net")
        await user.should_see("22 GB each")
        await user.should_see("Read through")
        await user.should_see("1 suggestion")
        await user.should_see("2 of 2 songs need preparing")  # one.wav has a partial record, two.wav none
        assert not next(iter(user.find(kind=ui.switch).elements)).value  # lrclib is off by default
        with pytest.raises(AssertionError):  # hidden while nothing runs
            button_of(user, "Stop")
        # the primary stays Encode while the dataset has a caption
        assert "rz-secondary" not in button_of(user, "Encode").classes
        assert "rz-secondary" in button_of(user, "Prepare all").classes


async def test_prepare_all_is_primary_when_nothing_is_captioned(env):
    (env["ds"] / "one.caption.txt").unlink()
    env["records"].clear()
    async with simulate() as user:
        await open_dataset(user, env)
        await user.should_see("2 of 2 songs need preparing")
        assert "rz-secondary" in button_of(user, "Encode").classes
        assert "rz-secondary" not in button_of(user, "Prepare all").classes


async def test_prepare_all_starts_the_job_saves_lrclib_and_shows_progress(env):
    st = env["state"]
    async with simulate() as user:
        await open_dataset(user, env)
        next(iter(user.find(kind=ui.switch).elements)).set_value(True)
        user.find(kind=ui.button, content="Prepare all").click()
        assert await wait_until(lambda: env["commands"])
        cmd = env["commands"][0]
        assert cmd["options"] == ["--lyrics", "auto", "--captions", "acestep", "--analysis", "--redo"]
        assert Path(cmd["job_dir"]).parent == st.output_root() / "_prepare"
        assert json.loads((env["ds"] / dataset.RIGHTS_FILE).read_text())["lrclib"] is True
        await user.should_see("3 of 10 songs", retries=80)
        assert button_of(user, "Stop").visible
        assert not button_of(user, "Prepare all").enabled and not button_of(user, "Encode").enabled
        user.find(kind=ui.button, content="Stop").click()
        await user.should_see("Stop preparing?")  # the confirm dialog
        assert st.prep.request_stop()
        assert await wait_until(lambda: not st.prep.is_running())


async def test_prepare_missing_only_runs_without_redo(env):
    async with simulate() as user:
        await open_dataset(user, env)
        user.find(kind=ui.button, content="Prepare missing only").click()
        assert await wait_until(lambda: env["commands"])
        assert "--redo" not in env["commands"][0]["options"] and "--only" not in " ".join(env["commands"][0]["options"])


async def test_prepare_refuses_while_training_runs(env):
    st = env["state"]
    st.jobs.start(st.output_root() / "run1", "x: 1\n")
    async with simulate() as user:
        await open_dataset(user, env)
        await user.should_see("A training job is running", retries=30)
        assert not button_of(user, "Prepare all").enabled
        assert not env["commands"]
        # a click on a disabled button does nothing, and the start itself refuses too
        with pytest.raises(jobs.JobError):
            st.prep.start(st.output_root() / "_prepare" / "x-1", env["ds"])


async def test_a_malformed_dataset_file_refuses_the_lrclib_save(env):
    (env["ds"] / dataset.RIGHTS_FILE).write_text("{broken")
    async with simulate() as user:
        await open_dataset(user, env)
        next(iter(user.find(kind=ui.switch).elements)).set_value(True)
        user.find(kind=ui.button, content="Prepare all").click()
        await user.should_see("not valid JSON", retries=30)
        assert not env["commands"] and (env["ds"] / dataset.RIGHTS_FILE).read_text() == "{broken"


async def test_a_running_prep_job_shows_again_after_a_restart(env):
    st = env["state"]
    job_dir = jobs.prep_job_dir(st.output_root(), env["ds"], "20261129T101500Z")
    st.prep.start(job_dir, env["ds"], [])
    assert await wait_until(lambda: jobs.read_status(job_dir) is not None)
    st.prep = jobs.PrepJob(folder=env["app"], cwd=env["app"], command=lambda *a: [])  # a new WebUI: only the record
    st.link_jobs()
    assert st.prep._proc is None and st.prep.is_running()
    async with simulate() as user:
        await open_dataset(user, env)
        await user.should_see("3 of 10 songs", retries=80)
        assert button_of(user, "Stop").visible
    jobs.request_stop(job_dir)
    assert await wait_until(lambda: not st.prep.is_running())


async def open_row(user, name="one.wav"):
    def labels(el):
        for slot in el.slots.values():
            for child in slot.children:
                if isinstance(child, ui.label):
                    yield child.text
                yield from labels(child)

    exp = next(e for e in user.find(kind=ui.expansion).elements if name in set(labels(e)))
    exp.open()
    await user.should_see("Save writes the caption", retries=50)


async def test_expanded_row_shows_the_suggestion_and_accept_resolves_it(env):
    async with simulate() as user:
        await open_dataset(user, env)
        await open_row(user)
        await user.should_see("Suggested caption, from ACE-Step captioner", retries=50)
        await user.should_see("A melancholic piano")
        await user.should_see("my own caption")  # the user's text stays in its own field
        await user.should_see("Written by the prepare step")
        assert [e.value for e in user.find(kind=ui.textarea, content="my own caption").elements]
        user.find(marker="accept-caption").click()
        assert await wait_until(lambda: ("resolve", "one.wav", "caption", "accept") in env["fake"].calls)
        assert (env["ds"] / "one.caption.txt").read_text() == "A melancholic piano"
        await user.should_not_see(marker="suggestion-caption", retries=50)
        await user.should_not_see("1 suggestion")


async def test_dismiss_keeps_the_users_text(env):
    async with simulate() as user:
        await open_dataset(user, env)
        await open_row(user)
        await user.should_see("Suggested caption", retries=50)
        user.find(marker="dismiss-caption").click()
        assert await wait_until(lambda: ("resolve", "one.wav", "caption", "dismiss") in env["fake"].calls)
        await user.should_not_see(marker="suggestion-caption", retries=50)
        assert (env["ds"] / "one.caption.txt").read_text() == "my own caption"


async def test_looks_right_marks_the_flagged_fields_reviewed(env):
    async with simulate() as user:
        await open_dataset(user, env)
        await open_row(user)
        await user.should_see("Read through")
        user.find(marker="looks-right").click()
        assert await wait_until(lambda: ("reviewed", "one.wav", "lyrics") in env["fake"].calls)
        await user.should_not_see("Written by the prepare step", retries=50)
        assert env["records"]["one.wav"]["fields"]["lyrics"]["reviewed"] is True


async def test_save_writes_the_json_and_marks_saved_read_fields_reviewed(env):
    async with simulate() as user:
        await open_dataset(user, env)
        await open_row(user)
        user.find(kind=ui.textarea, content="Lyrics").type(" changed")
        user.find(kind=ui.input, content="BPM").type("120")
        user.find(marker="save-song").click()
        assert await wait_until(lambda: (env["ds"] / "one.lyrics.txt").exists())
        assert (env["ds"] / "one.lyrics.txt").read_text(encoding="utf-8").strip().endswith("changed")
        assert await wait_until(lambda: ("reviewed", "one.wav", "lyrics") in env["fake"].calls)
        assert await wait_until(lambda: (env["ds"] / "one.json").exists())
        assert ("reviewed", "one.wav", "caption") not in env["fake"].calls
        assert json.loads((env["ds"] / "one.json").read_text())["bpm"] == 120
        assert (env["ds"] / "one.caption.txt").read_text() == "my own caption"


async def test_prepare_this_song_runs_only_that_song_with_redo(env):
    async with simulate() as user:
        await open_dataset(user, env)
        await open_row(user)
        user.find(marker="prepare-song").click()
        assert await wait_until(lambda: env["commands"])
        assert env["commands"][0]["options"][-2:] == ["--only=one.wav", "--redo"]


async def test_save_leaves_a_field_the_prepare_job_rewrote_meanwhile(env):
    """The editor opened with the old caption; the job then wrote a new one. Saving only the lyrics must not put the
    editor's stale caption (or key) back."""
    ds = env["ds"]
    (ds / "one.json").write_text(json.dumps({"keyscale": "A minor"}), encoding="utf-8")
    async with simulate() as user:
        await open_dataset(user, env)
        await open_row(user)
        (ds / "one.caption.txt").write_text("written by the job", encoding="utf-8")
        (ds / "one.json").write_text(json.dumps({"keyscale": "F major"}), encoding="utf-8")
        user.find(kind=ui.textarea, content="Lyrics").type(" changed")
        user.find(marker="save-song").click()
        assert await wait_until(lambda: (ds / "one.lyrics.txt").exists())
        assert (ds / "one.lyrics.txt").read_text(encoding="utf-8").strip().endswith("changed")
        await asyncio.sleep(0.3)
        assert (ds / "one.caption.txt").read_text(encoding="utf-8") == "written by the job"
        assert json.loads((ds / "one.json").read_text(encoding="utf-8")) == {"keyscale": "F major"}
