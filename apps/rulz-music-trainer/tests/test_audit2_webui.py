"""Second audit of the WebUI: pages that broke or mixed things up, settings that leaked from one run to the next."""
import asyncio
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from nicegui.testing.user_interaction import UserInteraction  # noqa: E402
from test_webui_pages import anyio_backend, env, simulate, wait_until  # noqa: E402,F401  (pytest fixtures)

from rulzmusic.webui import compare_page, dataset, jobs, tryit_page  # noqa: E402
from rulzmusic.webui import runconfig as rc  # noqa: E402

SLEEPER = [sys.executable, "-c", "import time; time.sleep(60)"]


def live(name: str):
    """The module the pages use now: a simulation imports them again, so patch this one, inside the simulation."""
    return sys.modules[f"rulzmusic.webui.{name}"]


def one(user, marker):
    return next(iter(user.find(marker=marker).elements))


def count(user, **kwargs) -> int:
    try:
        return len(user.find(**kwargs).elements)
    except AssertionError:
        return 0


def labels(user) -> list[str]:
    """The texts of the labels on the page that are not inside something hidden."""
    try:
        found = user.find(kind=ui.label).elements
    except AssertionError:
        return []
    return [e.text for e in found if e.text]


def write_status(folder: Path, **status) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "status.json").write_text(json.dumps({"updated": time.time(), **status}), encoding="utf-8")
    return folder


def end(proc) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)


# ---- Train page ------------------------------------------------------------------------------------------------

@pytest.mark.anyio
@pytest.mark.parametrize("family", ["yue2", "heartmula"])
async def test_train_page_opens_again_after_yue2_or_heartmula(env, family):
    st = env["state"]
    st.form.update(family=family, variant="3b", adapter="lora", license_accepted=True)
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Start training")
        variant = next(e for e in user.client.elements.values() if "variant" in e._markers)  # hidden: one choice only
        assert variant.value == "3b" and st.form["variant"] == "3b"


@pytest.mark.anyio
async def test_train_page_opens_again_with_a_chosen_delta(env):
    st = env["state"]
    delta = env["run"] / "finetune-delta.safetensors"
    delta.write_bytes(b"x" * 10)
    st.form.update(ft_enabled=True, ft_resume=str(delta))
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Start training")
        assert one(user, "ft-resume").value == str(delta) == st.form["ft_resume"]
        assert await wait_until(lambda: "old-run" in one(user, "ft-resume").options[str(delta)])


@pytest.mark.anyio
async def test_choosing_yue2_leaves_the_timestep_mode_of_the_other_models_alone(env):
    st = env["state"]
    async with simulate() as user:
        await user.open("/train")
        one(user, "family").set_value("yue2")
        assert await wait_until(lambda: count(user, marker="yue2-accept"))
        user.find(marker="yue2-accept").click()
        assert await wait_until(lambda: st.form["family"] == "yue2")
        assert rc.to_config(st.form)["train"]["timestep_mode"] == "logit_normal"
        one(user, "family").set_value("acestep15")
        assert await wait_until(lambda: st.form["family"] == "acestep15")
        assert rc.to_config(st.form)["train"]["timestep_mode"] == "reference"


@pytest.mark.anyio
async def test_loudness_target_is_hidden_where_it_is_not_used(env):
    async with simulate() as user:
        await user.open("/train")
        field = one(user, "loudness-lufs")
        assert field.visible
        one(user, "family").set_value("heartmula")
        assert await wait_until(lambda: not field.visible)
        one(user, "family").set_value("acestep15")
        assert await wait_until(lambda: field.visible)


@pytest.mark.anyio
@pytest.mark.parametrize("family,accepted", [("heartmula", False), ("yue2", True)])
async def test_cancelling_the_sa3_licence_stays_on_the_model_chosen_before(env, family, accepted):
    st = env["state"]
    st.form.update(family="acestep15")
    async with simulate() as user:
        await user.open("/train")
        toggle = one(user, "family")
        toggle.set_value(family)
        if family == "yue2":
            assert await wait_until(lambda: count(user, marker="yue2-accept"))
            user.find(marker="yue2-accept").click()
        assert await wait_until(lambda: st.form["family"] == family)
        before = dict(st.form)
        toggle.set_value("stableaudio3")
        assert await wait_until(lambda: count(user, marker="sa3-license-cancel"))
        user.find(marker="sa3-license-cancel").click()
        assert await wait_until(lambda: toggle.value != "stableaudio3")
        assert toggle.value == family and st.form == before
        assert st.form["license_accepted"] is accepted


# ---- run config ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("ranks", ["inf", "32, 1e999", "nan"])
def test_endless_extract_ranks_give_a_message(tmp_path, ranks):
    form = {**rc.form_defaults(str(tmp_path / "out"), str(tmp_path)), "ft_enabled": True, "ft_extract_ranks": ranks}
    errors, _ = rc.validate(form)
    assert "extract ranks must be whole numbers, like 64 or 32, 64" in " ".join(errors)


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_endless_whole_numbers_give_a_message(tmp_path, value):
    form = {**rc.form_defaults(str(tmp_path / "out"), str(tmp_path)), "steps": value}
    with pytest.raises(ValueError, match="steps must be a whole number"):
        rc.to_config(form)
    with pytest.raises(ValueError, match="different whole numbers"):
        rc.seeds_of({"probes_seeds": [1, value]})


def test_home_folder_sign_in_the_output_folder_is_expanded(tmp_path, monkeypatch):
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    form = rc.form_defaults("~/runs", str(tmp_path))
    run = tmp_path / "runs" / form["name"]
    assert Path(rc.to_config(form)["output_dir"]) == run
    run.mkdir(parents=True)
    (run / rc.DELTA_NAME).write_bytes(b"x")
    assert jobs.job_taken("~/runs", form["name"])
    assert jobs.suggest_free_name("~/runs", form["name"]) == form["name"] + "-2"
    assert list(rc.list_deltas("~/runs")) == [str(run / rc.DELTA_NAME)]


@pytest.mark.anyio
async def test_a_race_goes_into_the_expanded_home_folder(env, tmp_path, monkeypatch):
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    st = env["state"]
    st.form.update(dataset=str(env["ds"]), output_root="~/runs", race_values="8, 16")
    started = []
    monkeypatch.setattr(st.race, "start", lambda folder: started.append(Path(folder)))
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="start-race").click()
        assert await wait_until(lambda: started)
    assert started[0].parent == tmp_path / "runs"


# ---- jobs ------------------------------------------------------------------------------------------------------

def test_a_suggested_name_is_never_too_long(tmp_path):
    name = "a" * 62 + "-b"  # 64 characters: the longest a run name may be
    (tmp_path / name).mkdir()
    (tmp_path / name / "config.yaml").write_text("x", encoding="utf-8")
    new = jobs.suggest_free_name(tmp_path, name)
    assert new == "a" * 62 + "-2" and jobs.job_name_error(new) is None
    (tmp_path / new).write_text("x", encoding="utf-8")
    assert jobs.suggest_free_name(tmp_path, name) == "a" * 62 + "-3"
    assert jobs.suggest_free_name(tmp_path, "short") == "short"


def test_an_encode_is_still_known_after_a_webui_restart(tmp_path):
    first = jobs.EncodeJob(command=lambda _c: SLEEPER, cwd=tmp_path, folder=tmp_path)
    first.start(tmp_path / "config.yaml", tmp_path / "encode.log")
    try:
        second = jobs.EncodeJob(command=lambda _c: SLEEPER, cwd=tmp_path, folder=tmp_path)
        assert second.is_running()
        with pytest.raises(jobs.JobError):
            second.start(tmp_path / "config.yaml", tmp_path / "encode2.log")
        trainer = jobs.JobManager(folder=tmp_path, cwd=tmp_path, command=lambda _c, _d: SLEEPER)
        trainer.siblings = [second]
        with pytest.raises(jobs.JobError, match="encode"):
            trainer.start(tmp_path / "run", "x: 1")
        second.cancel()  # ends the process it did not start itself
        first.proc.wait(timeout=10)
        assert not second.is_running() and not first.is_running()
    finally:
        end(first.proc)


# ---- Wizard and Settings ---------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_wizard_run_keeps_nothing_of_an_earlier_setup(env):
    st = env["state"]
    st.form.update(timestep_mode="logit_normal", section_crops=True, ema_decay=0.98, ft_resume="old.safetensors")
    st.dataset_dir = str(env["ds"])
    async with simulate() as user:
        await user.open("/wizard")
        assert await wait_until(lambda: any(t.startswith("Starting settings") for t in labels(user)))
        user.find(kind=ui.button, content="Create run").click()
        assert await wait_until(lambda: st.form["dataset"] == str(env["ds"]))
    cfg = rc.to_config(st.form)
    assert cfg["train"]["timestep_mode"] == "reference" and "ema_decay" not in cfg["train"]
    assert "section_crops" not in cfg["model"] and st.form["ft_resume"] == ""


@pytest.mark.anyio
async def test_saving_the_settings_keeps_the_train_pages_own_output_folder(env, tmp_path):
    st = env["state"]
    st.form["output_root"] = str(tmp_path / "my-runs")
    async with simulate() as user:
        await user.open("/settings")
        user.find(kind=ui.button, content="Save").click()
        await user.should_see("Settings saved.")
        assert st.form["output_root"] == str(tmp_path / "my-runs")
        field = next(e for e in user.find(kind=ui.input).elements if e._props.get("label") == "Output folder")
        field.set_value(str(tmp_path / "other"))  # another output folder: the Train page follows
        user.find(kind=ui.button, content="Save").click()
        assert await wait_until(lambda: st.form["output_root"] == str(tmp_path / "other"))


# ---- Monitor ---------------------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_stop_on_a_vast_run_stops_that_run_not_the_local_race(env, monkeypatch):
    st, out = env["state"], env["app"] / "output"
    cloud = write_status(out / "cloud-run", state="training", step=5, steps=50)
    (cloud / "remote.json").write_text(json.dumps({"instance": "123", "entry": "e1", "send": "s1"}), encoding="utf-8")
    race, run = out / "myrace", write_status(out / "myrace-r8", state="training", step=3, steps=10)
    race.mkdir()
    proc = subprocess.Popen(SLEEPER)
    try:
        ids = {"pid": proc.pid, "create_time": jobs._create_time(proc.pid)}
        (race / "race.json").write_text(json.dumps({
            "name": "myrace", "state": "running", "setting": "rank", "values": [8, 16],
            "runs": [{"name": "myrace-r8", "value": 8, "state": "running", "job_dir": str(run), **ids}]}), encoding="utf-8")
        st.race.folder = env["app"]
        st.race.record_path.write_text(json.dumps({"job_dir": str(race), "started": time.time(), **ids}), encoding="utf-8")
        fleet = {"state": "running"}
        stopped = []
        st.monitor_job = str(cloud)
        async with simulate() as user:
            monkeypatch.setattr(live("monitor_page"), "remote_run_record", lambda r: dict(fleet) if r else None)
            monkeypatch.setattr(live("monitor_page"), "stop_remote_run", lambda r, d=None: stopped.append(r["entry"]))
            await user.open("/monitor")
            assert await wait_until(lambda: count(user, kind=ui.button, content="Stop"))
            user.find(kind=ui.button, content="Stop").click()
            await user.should_see("Stop this run?")
            user.find(kind=ui.button, content="Stop and save").click()
            assert await wait_until(lambda: stopped)
            assert stopped == ["e1"] and not (race / "STOP").exists()
            stop_btn = next(b for b in user.find(kind=ui.button).elements if b.text == "Stop")
            fleet["state"] = "ended"  # it ends before the button is hidden: still never the race's Stop
            UserInteraction(user, {stop_btn}, None).click()
            await asyncio.sleep(0.3)
            await user.should_not_see("Stop the race?")
    finally:
        end(proc)


@pytest.mark.anyio
async def test_earlier_runs_shows_the_running_run_as_training(env):
    st, live = env["state"], env["app"] / "output" / "live"
    st.jobs.command = lambda _c, _d: SLEEPER
    st.jobs.start(live, "x: 1")
    proc = st.jobs._proc
    write_status(live, state="training", step=1, steps=9)

    def row(user) -> list[str]:
        name = next((e for e in user.find(kind=ui.label).elements if e.text == "live" and "w-56" in e.classes), None)
        return [] if name is None else [e.text for e in name.parent_slot.parent.descendants() if isinstance(e, ui.label)]

    try:
        async with simulate() as user:
            await user.open("/monitor")
            assert await wait_until(lambda: row(user))
            assert "Training" in row(user) and "Interrupted" not in row(user)
            end(proc)  # it dies: now it was interrupted
            assert await wait_until(lambda: "Interrupted" in row(user))
    finally:
        end(proc)


@pytest.mark.anyio
async def test_monitor_clears_the_numbers_of_the_run_shown_before(env):
    st, out = env["state"], env["app"] / "output"
    bad = write_status(out / "bad", state="failed", step=3, steps=10, loss=9.5, error="CUDA out of memory")
    queued = out / "queued"
    queued.mkdir()
    (queued / "remote.json").write_text(json.dumps({"instance": "123", "entry": "e9"}), encoding="utf-8")
    st.monitor_job = str(bad)
    async with simulate() as user:
        await user.open("/monitor")
        assert await wait_until(lambda: "CUDA out of memory" in labels(user) and "9.5000" in labels(user))
        st.monitor_job = str(queued)
        assert await wait_until(lambda: any(t.startswith("Waiting for the trainer") for t in labels(user)))
        assert "CUDA out of memory" not in labels(user) and "9.5000" not in labels(user)


@pytest.mark.anyio
async def test_stop_confirmed_after_the_run_ended_says_so(env):
    st, live = env["state"], env["app"] / "output" / "live"
    st.jobs.command = lambda _c, _d: SLEEPER
    st.jobs.start(live, "x: 1")
    proc = st.jobs._proc
    write_status(live, state="training", step=1, steps=9)
    try:
        async with simulate() as user:
            await user.open("/monitor")
            assert await wait_until(lambda: count(user, kind=ui.button, content="Stop"))
            user.find(kind=ui.button, content="Stop").click()
            await user.should_see("Stop this run?")
            end(proc)
            user.find(kind=ui.button, content="Stop and save").click()
            assert await wait_until(lambda: user.notify.messages)
            assert user.notify.messages == ["The run has already ended: nothing was stopped."]
            assert not (live / "STOP").exists()
    finally:
        end(proc)


# ---- Try it ----------------------------------------------------------------------------------------------------

def make_run(env, family: str, **model) -> Path:
    run = env["run"]
    (run / "checkpoints" / "checkpoint-000010").mkdir(parents=True)
    (run / "checkpoints" / "checkpoint-000010" / "state.json").write_text("{}", encoding="utf-8")
    (run / "run_config.json").write_text(json.dumps({
        "family": family, "dataset": str(env["ds"]), "output_dir": str(run), "name": "old-run", "model": model,
        "train": {}, "samples": {}}), encoding="utf-8")
    return run


@pytest.mark.parametrize("family,model,sings", [
    ("acestep15", {}, True), ("yue2", {"license_accepted": True}, True), ("heartmula", {}, True),
    ("stableaudio3", {"license_accepted": True}, False)])
def test_try_it_knows_which_models_sing(env, family, model, sings):
    d = tryit_page.run_defaults(make_run(env, family, **model))
    assert d["family"] == family and d["lyrics_supported"] is sings


@pytest.mark.parametrize("family,model,caption", [
    ("yue2", {"license_accepted": True}, "rulzstyle, warm pad"), ("heartmula", {}, "rulzstyle, warm pad"),
    ("stableaudio3", {"license_accepted": True}, "rulzstyle, warm pad, 90 BPM")])
def test_try_it_suggests_the_caption_the_lora_was_trained_on(env, family, model, caption):
    (env["ds"] / "song.json").write_text(json.dumps({"custom_tag": "rulzstyle", "bpm": 90}), encoding="utf-8")
    assert tryit_page.run_defaults(make_run(env, family, **model))["caption"] == caption


@pytest.mark.anyio
async def test_try_it_sends_the_lyrics_of_a_yue2_run(env):
    (env["ds"] / "song.lyrics.txt").write_text("la la la", encoding="utf-8")
    make_run(env, "yue2", license_accepted=True)
    sent = []
    env["state"].tryit.start = lambda job, request: sent.append(request)
    async with simulate() as user:
        await user.open("/tryit")
        assert await wait_until(lambda: count(user, kind=ui.textarea) == 2)
        user.find(marker="tryit-render").click()
        assert await wait_until(lambda: sent)
    assert sent[0]["prompts"][0]["lyrics"].strip() == "la la la"


def gate_peaks(monkeypatch, gate: threading.Event) -> None:
    """The players wait for `gate`, as they do while a long song is decoded."""
    audio = live("audio")
    real = audio.compute_peaks

    def peaks(path, *args):
        assert gate.wait(20)
        return real(path, *args)

    monkeypatch.setattr(audio, "compute_peaks", peaks)


@pytest.mark.anyio
async def test_try_it_never_mixes_the_songs_of_two_renders(env, monkeypatch):
    run = make_run(env, "acestep15")
    for job, names in (("20260101-000000", ("old1", "old2")), ("20260102-000000", ("new1", "new2"))):
        renders = []
        for name in names:
            path = run / "tryit" / job / "s1" / f"{name}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(env["ds"] / "song.wav", path)
            renders.append({"name": name, "label": "s1", "strength": 1.0, "path": f"s1/{name}.wav"})
        write_status(run / "tryit" / job, state="done", done=2, total=2, renders=renders, step=10)
    gate = threading.Event()
    try:
        async with simulate() as user:
            gate_peaks(monkeypatch, gate)
            await user.open("/tryit")
            assert await wait_until(lambda: "new1" in labels(user))  # its first player is still being made
            one(user, "tryit-jobs").set_value(str(run / "tryit" / "20260101-000000"))
            assert await wait_until(lambda: "old1" in labels(user))
            gate.set()
            assert await wait_until(lambda: count(user, kind=live("player").Player) >= 2)
            await asyncio.sleep(0.5)
            shown = [t for t in labels(user) if t in ("old1", "old2", "new1", "new2")]
            assert sorted(shown) == ["old1", "old2"] and count(user, kind=live("player").Player) == 2
    finally:
        gate.set()


# ---- Dataset ---------------------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_dismissing_a_pair_while_the_others_load_shows_no_pair_twice(env, monkeypatch):
    ds = env["ds"]
    pairs = [{"a": "song.wav", "b": f"copy{i}.wav", "score": 0.99} for i in range(4)]
    for p in pairs:
        shutil.copy(ds / "song.wav", ds / p["b"])
    gate = threading.Event()
    env["state"].dataset_dir = str(ds)
    try:
        async with simulate() as user:
            monkeypatch.setattr(live("prep"), "duplicate_pairs", lambda d: (True, list(pairs)))
            monkeypatch.setattr(live("prep"), "duplicates_unchecked", lambda d: [])
            monkeypatch.setattr(live("prep"), "dismiss_duplicate", lambda d, a, b: pairs.pop(0))
            gate_peaks(monkeypatch, gate)
            await user.open("/dataset")
            assert await wait_until(lambda: count(user, marker="duplicate-pair") == 1)
            user.find(marker="dismiss-duplicate").click()
            assert await wait_until(lambda: "3 possible pairs." in labels(user))
            gate.set()
            assert await wait_until(lambda: count(user, marker="duplicate-pair") >= 3)
            await asyncio.sleep(0.7)
            assert count(user, marker="duplicate-pair") == 3
    finally:
        gate.set()


def link_song(env) -> Path:
    """`linked.wav` in the dataset folder, a symbolic link to a song outside it."""
    elsewhere = env["app"] / "library"
    elsewhere.mkdir()
    shutil.copy(env["ds"] / "song.wav", elsewhere / "original.wav")
    link = env["ds"] / "linked.wav"
    try:
        link.symlink_to(elsewhere / "original.wav")
    except OSError:
        pytest.skip("this account may not make symbolic links")
    return link


def test_a_linked_songs_texts_are_saved_next_to_the_link(env):
    link, ds = link_song(env), env["ds"]
    assert dataset.save_sidecars(link, ds, "pad", "la") == list(dataset.sidecar_paths(link))
    assert dataset.save_meta(link, ds, "120", "A minor") == ["bpm", "keyscale"]
    row = next(r for r in dataset.load_songs(ds) if r["rel"] == "linked.wav")
    assert (row["caption"], row["lyrics"], row["bpm"]) == ("pad", "la", 120)
    assert [p.name for p in (env["app"] / "library").iterdir()] == ["original.wav"]
    for outside in (env["app"] / "library" / "original.wav", ds / ".." / "app" / "library" / "original.wav"):
        with pytest.raises(ValueError):
            dataset.save_sidecars(outside, ds, "x", "y")
        with pytest.raises(ValueError):
            dataset.save_meta(outside, ds, "100", "")


@pytest.mark.anyio
async def test_a_linked_song_opens_with_its_editor(env):
    link_song(env)
    (env["ds"] / "song.wav").unlink()
    env["state"].dataset_dir = str(env["ds"])
    async with simulate() as user:
        await user.open("/dataset")
        assert await wait_until(lambda: count(user, kind=ui.expansion) and any(
            "linked.wav" in str(t) for t in labels(user)))
        for row in user.find(kind=ui.expansion).elements:
            row.set_value(True)
        assert await wait_until(lambda: count(user, marker="save-song"))
        assert any("linked.wav" in t and "outside" in t for t in labels(user))


# ---- Compare ---------------------------------------------------------------------------------------------------

@pytest.mark.anyio
async def test_compare_says_when_a_render_cannot_be_read(env):
    run = env["run"]
    (run / "p").mkdir()
    shutil.copy(env["ds"] / "song.wav", run / "p" / "a0.wav")
    (run / "p" / "a1.wav").write_bytes(b"")
    write_status(run, state="done", step=10, steps=10, probe_summary=[], scores=[
        {"step": 0, "probe": "in", "seed": 1, "path": "p/a0.wav"},
        {"step": 10, "probe": "in", "seed": 1, "path": "p/a1.wav"}])
    compare_page.file_lufs(run / "p" / "a0.wav")  # loads the loudness libraries: seconds the first time, not the page's
    async with simulate() as user:
        await user.open("/compare")
        assert await wait_until(lambda: count(user, marker="a-step") and one(user, "a-step").options)
        one(user, "a-step").set_value(0)
        assert await wait_until(lambda: any(t.startswith("A render cannot be read") for t in labels(user)))


@pytest.mark.anyio
async def test_a_choice_made_while_the_compare_page_loads_counts(env, monkeypatch):
    run = env["run"]
    (run / "p").mkdir()
    for step in (0, 10):
        shutil.copy(env["ds"] / "song.wav", run / "p" / f"a{step}.wav")
    write_status(run, state="done", step=10, steps=10, probe_summary=[], scores=[
        {"step": step, "probe": "in", "seed": 1, "path": f"p/a{step}.wav"} for step in (0, 10)])
    reading, go_on = threading.Event(), threading.Event()
    async with simulate() as user:
        votes = live("compare_page").votes
        tally = votes.tally

        def slow_tally(root):
            reading.set()
            assert go_on.wait(20)
            return tally(root)

        monkeypatch.setattr(votes, "tally", slow_tally)
        try:
            opening = asyncio.ensure_future(user.open("/compare"))
            assert await wait_until(reading.is_set)  # the first load waits for the votes
            await opening
            one(user, "a-step").set_value(0)
            assert await wait_until(lambda: count(user, marker="compare-player") == 1)
        finally:
            go_on.set()
        assert await wait_until(lambda: count(user, marker="no-votes"))
        await asyncio.sleep(0.5)
        assert count(user, marker="no-votes") == 1  # two reads of the votes, one table


COMPARE_SCRIPT = """
class Song {
  constructor(d) { this.duration = d; this.t = 0; this.paused = true; this.ended = false; }
  get currentTime() { return this.t; }
  set currentTime(v) { this.t = Math.min(v, this.duration); this.ended = false; }
  play() { this.paused = false; return Promise.resolve(); }
  pause() { this.paused = true; }
}
const short = new Song(5), long = new Song(10);
const vm = { ...C.data(), gains: [1, 1], $refs: { audio0: short, audio1: long } };
for (const k in C.methods) vm[k] = C.methods[k].bind(vm);
globalThis.setInterval = () => 1;
globalThis.clearInterval = () => {};
vm.hear(1);
vm.play();
short.t = 5; short.ended = true; short.paused = true; vm.onEnded(0);
long.t = 7;
const before = vm.playing;
vm.hear(0);
console.log(JSON.stringify({ before, playing: vm.playing, current: vm.current, a: short.t, b: long.t, stopped: long.paused }));
"""


def test_compare_stops_when_flipped_to_a_render_that_has_ended(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    source = Path(compare_page.__file__).with_name("compare.js").read_text(encoding="utf-8")
    script = tmp_path / "compare.mjs"
    script.write_text(source.replace("export default", "const C =", 1) + COMPARE_SCRIPT, encoding="utf-8")
    out = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == {"before": True, "playing": False, "current": 0, "a": 0, "b": 0, "stopped": True}
