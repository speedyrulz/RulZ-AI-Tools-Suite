"""WebUI audit fixes (2026-12): damaged votes and settings files are kept, partial settings saves, a missing audio
file, the cached "need preparing" count, stale answers dropped, held-out toggles in a row, the GPU name from torch,
the wizard's reset, the Keep button's busy flag, unsaved edits kept through a redraw, and the monitor's samples.

Page tests use NiceGUI's user simulation like test_webui_pages (no browser, no GPU). The browser side (compare.js,
player.js: keys and waveform) cannot run here; only its text is checked."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

from rulzmusic.webui import audio, dataset, jobs, pickers, runconfig, settings, state, theme, votes, wizard_page  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
WEBUI = Path(__file__).resolve().parents[1] / "rulzmusic" / "webui"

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


def wav(path: Path, seconds: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (0.3 * np.sin(np.arange(int(8000 * seconds)) / 20)).astype("float32")
    sf.write(str(path), data, 8000)
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app_dir))
    st = state.reset()
    audio.ROOTS.clear()
    st.jobs = jobs.JobManager(folder=app_dir, cwd=tmp_path, command=lambda cfg, job_dir: [sys.executable, "-c", "pass"])
    st.link_jobs()
    settings._warnings.clear()
    yield {"state": st, "app": app_dir, "tmp": tmp_path}
    settings._warnings.clear()


# ---- U4: a missing audio file ---------------------------------------------------------------------------------------

def test_compute_peaks_says_when_the_file_is_missing(tmp_path):
    with pytest.raises(ValueError, match="File missing: gone.wav"):
        audio.compute_peaks(tmp_path / "gone.wav")


# ---- U6: votes -------------------------------------------------------------------------------------------------------

X, Y = {"run": "run-x", "step": 100}, {"run": "run-y", "step": 100}


def test_a_damaged_votes_file_is_kept_aside_and_never_read_as_empty_by_record(tmp_path):
    path = votes.votes_path(tmp_path)
    path.write_text("{not json", encoding="utf-8")
    assert votes.load(tmp_path) == [] and path.read_text(encoding="utf-8") == "{not json"  # reading changes nothing
    notes: list[str] = []
    votes.record(tmp_path, X, Y, "p1", 1, "a", True, notes)
    kept = [p for p in tmp_path.iterdir() if p.name.startswith(votes.VOTES_FILE + ".corrupt-")]
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == "{not json"
    assert len(notes) == 1 and kept[0].name in notes[0]
    assert len(votes.load(tmp_path)) == 1  # the new vote started a new file
    votes.record(tmp_path, X, Y, "p1", 2, "b", True, notes)
    assert len(notes) == 1 and len(votes.load(tmp_path)) == 2  # no second notice, nothing else moved


def test_a_votes_file_that_cannot_be_read_refuses_the_vote(tmp_path):
    path = votes.votes_path(tmp_path)
    path.mkdir()  # a folder where the file should be: reading it raises OSError
    with pytest.raises(OSError, match="cannot be read"):
        votes.record(tmp_path, X, Y, "p1", 1, "a", True)
    assert path.is_dir()


def test_a_list_that_is_not_a_list_counts_as_damaged(tmp_path):
    votes.votes_path(tmp_path).write_text('{"a": 1}', encoding="utf-8")
    notes: list[str] = []
    votes.record(tmp_path, X, Y, "p1", 1, "tie", True, notes)
    assert notes and len(votes.load(tmp_path)) == 1


# ---- U7 / U9: settings -----------------------------------------------------------------------------------------------

def saved_fields(app_dir: Path) -> dict:
    return json.loads((app_dir / settings.SETTINGS_FILE).read_text(encoding="utf-8"))


def test_a_damaged_settings_file_is_kept_and_warned_about_once(env):
    path = env["app"] / settings.SETTINGS_FILE
    path.write_text('{"output_dir": "D:/out", ', encoding="utf-8")
    loaded = settings.load(env["app"])
    assert loaded.output_dir == "" and not path.exists()
    kept = [p for p in env["app"].iterdir() if p.name.startswith(settings.SETTINGS_FILE + ".corrupt-")]
    assert len(kept) == 1 and "D:/out" in kept[0].read_text(encoding="utf-8")
    assert kept[0].name in settings.take_warning()
    assert settings.take_warning() == ""  # shown once


def test_review_two_damaged_files_in_one_second_keep_both_copies(env, tmp_path):
    path = env["app"] / settings.SETTINGS_FILE
    for text in ('{"output_dir": "first", ', '{"output_dir": "second", '):
        path.write_text(text, encoding="utf-8")
        settings.load(env["app"])  # the same second: the second copy must not replace the first
    kept = sorted(p.read_text(encoding="utf-8") for p in env["app"].iterdir()
                  if p.name.startswith(settings.SETTINGS_FILE + ".corrupt-"))
    assert len(kept) == 2 and any("first" in k for k in kept) and any("second" in k for k in kept)
    settings.take_warning()
    for text in ("{bad", "{worse"):  # the votes file the same way
        votes.votes_path(tmp_path).write_text(text, encoding="utf-8")
        votes.record(tmp_path, X, Y, "p1", 1, "a", True)
    assert sorted(p.read_text(encoding="utf-8") for p in tmp_path.iterdir()
                  if p.name.startswith(votes.VOTES_FILE + ".corrupt-")) == ["{bad", "{worse"]


def test_review_two_updates_at_once_keep_both_fields(env, monkeypatch):
    import threading

    real_load = settings.load

    def slow_load(folder=None):  # both updates read the file before either writes, unless update holds a lock
        got = real_load(folder)
        time.sleep(0.3)
        return got

    monkeypatch.setattr(settings, "load", slow_load)
    threads = [threading.Thread(target=settings.update, args=(env["app"],), kwargs=kw)
               for kw in ({"output_dir": "D:/out"}, {"dataset_dir": "D:/ds"})]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    saved = saved_fields(env["app"])
    assert saved["output_dir"] == "D:/out" and saved["dataset_dir"] == "D:/ds"


def test_review_accepting_the_licence_keeps_another_tabs_save(env):
    from rulzmusic.webui import license_dialog

    st = env["state"]
    st.settings = settings.load(env["app"])  # this tab's copy, from before the other tab saved
    (env["app"] / settings.SETTINGS_FILE).write_text(json.dumps({"output_dir": "D:/other-tab"}), encoding="utf-8")
    license_dialog.accept_sa3_license(st, when="2026-12-13")
    saved = saved_fields(env["app"])
    assert saved["output_dir"] == "D:/other-tab"  # not undone by this tab's older copy
    assert saved["sa3_license_accepted"] is True and saved["sa3_license_accepted_at"] == "2026-12-13"
    assert st.settings.sa3_license_accepted is True and st.form.get("license_accepted") is True


def test_a_theme_toggle_does_not_overwrite_the_other_saved_fields(env):
    (env["app"] / settings.SETTINGS_FILE).write_text(json.dumps(
        {"output_dir": "D:/out", "dataset_dir": "D:/ds", "sa3_license_accepted": True,
         "sa3_license_accepted_at": "2026-12-01"}), encoding="utf-8")
    theme.save_look(True)
    saved = saved_fields(env["app"])
    assert saved["theme"] == "light" and saved["output_dir"] == "D:/out" and saved["sa3_license_accepted"] is True


def test_a_theme_toggle_after_the_file_was_damaged_keeps_the_damaged_file(env):
    path = env["app"] / settings.SETTINGS_FILE
    path.write_text("not json at all", encoding="utf-8")
    theme.save_look(False)
    kept = [p for p in env["app"].iterdir() if ".corrupt-" in p.name]
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == "not json at all"


def test_save_never_writes_over_a_file_damaged_after_it_was_read(env):
    path = env["app"] / settings.SETTINGS_FILE
    path.write_text("{broken", encoding="utf-8")
    settings.save(settings.Settings(output_dir="E:/x"), env["app"])
    assert [p for p in env["app"].iterdir() if ".corrupt-" in p.name]
    assert saved_fields(env["app"])["output_dir"] == "E:/x"


def test_update_refuses_to_save_over_a_file_it_cannot_read(env):
    (env["app"] / settings.SETTINGS_FILE).mkdir()
    with pytest.raises(OSError, match="cannot be read"):
        settings.update(theme="light")


async def test_the_settings_page_saves_only_its_fields_and_resets_the_train_folder(env):
    st = env["state"]
    out1 = env["tmp"] / "out1"
    (env["app"] / settings.SETTINGS_FILE).write_text(json.dumps({"output_dir": str(out1)}), encoding="utf-8")
    st.settings = settings.load(env["app"])
    st.form["output_root"] = str(out1)
    async with simulate() as user:
        await user.open("/settings")
        # another tab accepts the model licence after this page was built
        (env["app"] / settings.SETTINGS_FILE).write_text(json.dumps(
            {"output_dir": str(out1), "sa3_license_accepted": True, "sa3_license_accepted_at": "2026-12-02"}),
            encoding="utf-8")
        next(iter(user.find(kind=ui.input, content="Output folder").elements)).set_value("")  # back to the default
        next(iter(user.find(kind=ui.input, content="Hugging Face cache folder").elements)).set_value("D:/hf")
        user.find(kind=ui.button, content="Save").click()
        await user.should_see("Settings saved", retries=50)
    saved = saved_fields(env["app"])
    assert saved["sa3_license_accepted"] is True and saved["sa3_license_accepted_at"] == "2026-12-02"
    assert saved["hf_cache_dir"] == "D:/hf" and saved["output_dir"] == ""
    assert state.get().form["output_root"] == str(env["app"] / "output")  # U8: not the old folder


# ---- U14: the delta list ---------------------------------------------------------------------------------------------

def test_list_deltas_survives_a_run_folder_that_vanishes(tmp_path, monkeypatch):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / runconfig.DELTA_NAME).write_bytes(b"x" * 10)
    real_stat = Path.stat
    calls: dict[str, int] = {}

    def flaky(self, *args, **kwargs):
        if self.name == runconfig.DELTA_NAME and self.parent.name == "a":
            calls["a"] = calls.get("a", 0) + 1
            if calls["a"] > 1:
                raise FileNotFoundError(str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky)
    found = runconfig.list_deltas(tmp_path)
    assert {Path(p).parent.name for p in found} == {"a", "b"}  # one stat per file: the second never happens
    assert runconfig.list_deltas(tmp_path / "nope") == {}


# ---- U15: the GPU name ------------------------------------------------------------------------------------------------

def test_detect_gpu_reads_torch_not_an_nvidia_smi_row(monkeypatch):
    class Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def get_device_properties(index):  # review: this initializes CUDA, so never in the WebUI's own process
            pytest.fail("the WebUI process must not initialize CUDA")

    class FakeTorch:
        cuda = Cuda

    asked = []

    def run(cmd, **kw):  # the child process answers with torch's device 0
        if cmd[0] != sys.executable:
            pytest.fail("nvidia-smi must not be asked")
        asked.append(cmd)
        assert "get_device_properties(0)" in cmd[-1]  # training's GPU is the visible device 0

        class Done:
            stdout = 'some warning\n{"name": "NVIDIA GeForce RTX 4060 Ti", "gb": 16.0}\n'
        return Done

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    monkeypatch.setattr(state.shutil, "which", lambda name: "nvidia-smi")  # would name another card first
    monkeypatch.setattr(state.subprocess, "run", run)
    gpu = state.detect_gpu()
    assert gpu == {"name": "NVIDIA GeForce RTX 4060 Ti", "gb": 16.0} and len(asked) == 1


# ---- U20: the picker ---------------------------------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform != "win32", reason="drive letters")
def test_quick_places_lists_drives_without_touching_them(monkeypatch):
    monkeypatch.setattr(pickers, "_drive_letters", lambda: ["A", "C", "Q"])
    touched: list[str] = []
    real_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: (touched.append(str(self)) or real_exists(self))
                        if str(self).endswith(":\\") or str(self).endswith(":/") else real_exists(self))
    places = pickers.quick_places()
    labels = [p[0] for p in places]
    assert "C:" in labels and "Q:" in labels and "A:" not in labels  # Q: is listed although it does not exist
    assert not touched


# ---- U17: the key handling in the browser files (their text; no browser here) -------------------------------------------

def test_keyboard_handling_is_in_the_scripts():
    compare_js = (WEBUI / "compare.js").read_text(encoding="utf-8")
    assert "t.closest(" in compare_js and "[role=\"switch\"]" in compare_js and "e.key === ' '" in compare_js
    player_js = (WEBUI / "player.js").read_text(encoding="utf-8")
    for needle in ('tabindex="0"', 'aria-valuemin="0"', "aria-valuetext", "ArrowLeft", "ArrowRight", "'Home'", "'End'"):
        assert needle in player_js


# ---- U16: the wizard resets what the recommendation does not set ------------------------------------------------------

async def test_the_wizard_resets_the_fine_tune_race_loudness_and_audio_source(env):
    st = env["state"]
    ds = env["tmp"] / "ds"
    wav(ds / "a.wav")
    st.dataset_dir = str(ds)
    st.form.update(ft_enabled=True, race_values="4, 8", loudness_lufs=-14.0, audio_source="instrumental")
    async with simulate() as user:
        await user.open("/wizard")
        await user.should_see("1 songs", retries=50)
        user.find(kind=ui.button, content="Create run").click()
        assert await wait_until(lambda: st.form.get("dataset") == str(ds))
    assert st.form["ft_enabled"] is False and st.form["race_values"] == ""
    assert st.form["loudness_lufs"] is None and st.form["audio_source"] == "mix"
    assert set(wizard_page.WIZARD_RESET_KEYS) <= set(runconfig.form_defaults())


def test_the_wizard_counts_a_folder_without_the_per_song_prepare_work(env, monkeypatch):
    ds = env["tmp"] / "ds"
    wav(ds / "a.wav", 60)
    wav(ds / "sub" / "b.wav", 30)
    (ds / "a.caption.txt").write_text("warm pad", encoding="utf-8")
    monkeypatch.setattr(dataset, "load_songs", lambda *a: pytest.fail("the wizard must not load the whole table"))
    s = wizard_page.count_songs(str(ds))
    assert s["songs"] == 2 and s["with_captions"] == 1 and s["with_lyrics"] == 0
    assert s["minutes"] == pytest.approx(1.5, abs=0.01)


async def test_the_wizard_does_not_rescan_an_unchanged_path_on_blur(env, monkeypatch):
    ds = env["tmp"] / "ds"
    wav(ds / "a.wav")
    env["state"].dataset_dir = str(ds)
    calls: list[str] = []
    async with simulate() as user:
        await user.open("/wizard")
        await user.should_see("1 songs", retries=50)  # the first scan, when the page opened
        page = sys.modules["rulzmusic.webui.wizard_page"]  # a simulation imports the page modules again
        real = page.count_songs
        monkeypatch.setattr(page, "count_songs", lambda path: (calls.append(path), real(path))[1])
        field = user.find(kind=ui.input, content="Dataset folder")
        field.trigger("blur")
        field.trigger("blur")
        await asyncio.sleep(0.5)
        assert calls == []  # the path is the one already counted
        next(iter(field.elements)).set_value(str(ds) + "x")
        field.trigger("blur")
        assert await wait_until(lambda: len(calls) == 1)  # a new path is counted


# ---- the Dataset page --------------------------------------------------------------------------------------------------

def make_dataset(root: Path, names=("one", "two", "three")) -> Path:
    for name in names:
        wav(root / f"{name}.wav")
    return root


def row_expansion(user, name: str):
    def labels(el):
        for slot in el.slots.values():
            for child in slot.children:
                if isinstance(child, ui.label):
                    yield child.text
                yield from labels(child)

    return next(e for e in user.find(kind=ui.expansion).elements if name in set(labels(e)))


async def test_held_out_toggles_in_a_row_both_survive(env):
    ds = make_dataset(env["tmp"] / "ds")
    env["state"].dataset_dir = str(ds)
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("one.wav", retries=50)
        await user.should_see("held out", retries=50)
        a = next(iter(user.find(marker="held-out-one.wav").elements))
        b = next(iter(user.find(marker="held-out-two.wav").elements))
        a.set_value(True)
        b.set_value(True)  # the second toggle starts before the first one was written
        assert await wait_until(lambda: set(dataset.read_held_out(ds)[0]) == {"one.wav", "two.wav"})


async def test_unsaved_edits_survive_a_filter_and_show_more_only_adds_rows(env):
    ds = make_dataset(env["tmp"] / "ds", names=[f"s{i:03d}" for i in range(105)])  # 100 rows show, 5 wait
    env["state"].dataset_dir = str(ds)
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("s000.wav", retries=100)
        row_expansion(user, "s000.wav").open()
        await user.should_see("Save writes the caption", retries=50)
        caption = next(iter(user.find(kind=ui.textarea, content="Caption").elements))
        caption.set_value("typed but not saved")
        flt = [e for e in user.find(kind=ui.input).elements if e.props.get("placeholder", "").startswith("Filter")][0]
        flt.set_value("s003")  # s000 is filtered out: its edit must be kept
        await user.should_see("1 hidden song with unsaved edits", retries=50)
        flt.set_value("")
        await user.should_see("Save writes the caption", retries=50)
        assert await wait_until(lambda: any(e.value == "typed but not saved"
                                            for e in user.find(kind=ui.textarea).elements))
        # "Show more" adds the rest without redrawing the rows on screen
        rows_before = [e for e in user.find(kind=ui.expansion).elements]
        user.find(kind=ui.button, content="Show more").click()
        await user.should_see("s104.wav", retries=50)
        rows_after = [e for e in user.find(kind=ui.expansion).elements]
        assert all(any(old is new for new in rows_after) for old in rows_before)  # the same elements: not rebuilt
        assert len(rows_after) == 105


async def test_review_edits_survive_a_redraw_while_the_waveform_loads(env, monkeypatch):
    from rulzmusic.webui import dataset_page

    ds = make_dataset(env["tmp"] / "ds", names=["s000", "s001"])
    env["state"].dataset_dir = str(ds)
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("s000.wav", retries=100)
        row_expansion(user, "s000.wav").open()
        await user.should_see("Save writes the caption", retries=50)
        next(iter(user.find(kind=ui.textarea, content="Caption").elements)).set_value("typed but not saved")
        flt = [e for e in user.find(kind=ui.input).elements if e.props.get("placeholder", "").startswith("Filter")][0]
        flt.set_value("s001")  # s000 hidden: its edit is kept as a draft
        await user.should_see("1 hidden song with unsaved edits", retries=50)
        real_player = dataset_page.audio_player

        async def slow_player(*a, **k):  # a long file: the waveform takes a while
            await asyncio.sleep(1.5)
            return await real_player(*a, **k)

        monkeypatch.setattr(dataset_page, "audio_player", slow_player)
        flt.set_value("")  # s000 shows again and reopens with its draft, its waveform loading...
        await asyncio.sleep(0.6)
        flt.set_value("s00")  # ...when another redraw comes

        def draft_shown() -> bool:
            try:
                return any(e.value == "typed but not saved" for e in user.find(kind=ui.textarea).elements)
            except AssertionError:  # no editor on the page yet
                return False

        assert await wait_until(draft_shown, seconds=15)


async def test_a_slow_older_folder_does_not_paint_over_the_newer_one(env, monkeypatch):
    a = make_dataset(env["tmp"] / "folder-a", names=["alpha"])
    b = make_dataset(env["tmp"] / "folder-b", names=["beta1", "beta2"])
    real = dataset.load_songs

    def slow_a(folder):
        if Path(folder).name == "folder-a":
            time.sleep(1.5)
        return real(folder)

    env["state"].dataset_dir = ""
    async with simulate() as user:
        await user.open("/dataset")
        monkeypatch.setattr(sys.modules["rulzmusic.webui.dataset"], "load_songs", slow_a)
        field = user.find(kind=ui.input, content="Dataset folder")
        next(iter(field.elements)).set_value(str(a))
        field.trigger("blur")
        await asyncio.sleep(0.3)
        next(iter(field.elements)).set_value(str(b))
        field.trigger("blur")
        await user.should_see("2 songs", retries=50)
        await asyncio.sleep(2.0)  # the slow folder's answer arrives now
        await user.should_see("beta1.wav")
        with pytest.raises(AssertionError):
            await user.should_see("alpha.wav", retries=2)
        await user.should_see("2 songs")


async def test_the_need_preparing_count_is_not_recomputed_every_second(env, monkeypatch):
    ds = make_dataset(env["tmp"] / "ds", names=["one", "two"])
    env["state"].dataset_dir = str(ds)
    calls: list[int] = []
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("2 of 2 songs need preparing", retries=50)
        prep_mod = sys.modules["rulzmusic.webui.prep"]
        real = prep_mod.missing_count
        monkeypatch.setattr(prep_mod, "missing_count", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
        first = len(calls)
        await asyncio.sleep(3.5)  # three more timer ticks
        assert len(calls) == first
        # ticking a box changes the key: one more count, in a worker thread
        next(iter(user.find(kind=ui.checkbox, content="BPM and key").elements)).set_value(False)
        assert await wait_until(lambda: len(calls) == first + 1)


# ---- the Compare page: a double click on Keep ---------------------------------------------------------------------------

def compare_helpers():
    """The helpers of test_webui_compare (run folders with scores, the page opener); same folder, so importable."""
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        import test_webui_compare as tc
    finally:
        sys.path.remove(str(Path(__file__).parent))
    return tc


async def test_a_double_click_on_keep_starts_one_export(env, monkeypatch):
    tc = compare_helpers()
    from rulzmusic.webui import compare_page

    root = env["state"].output_root()
    root.mkdir(parents=True, exist_ok=True)
    tc.make_run(root, "run-x", [tc.score(0, "p1", 1), tc.score(100, "p1", 1)], checkpoint_steps=(100,))
    tc.make_run(root, "run-y", [tc.score(100, "p1", 1)], checkpoint_steps=(100,))
    monkeypatch.setattr(state, "active_run", lambda st: (None, False), raising=False)
    compare_page.TOKENS.clear()
    log = env["tmp"] / "calls.txt"
    script = env["tmp"] / "slow_export.py"
    script.write_text("import json, sys, time\n"
                      f"open({str(log)!r}, 'a').write('call\\n')\n"
                      "time.sleep(1.5)\n"
                      "print(json.dumps({'lora': sys.argv[1] + '/chosen.safetensors'}))\n", encoding="utf-8")
    export = lambda run_dir, step: [sys.executable, str(script), str(run_dir), str(step)]  # noqa: E731
    votes.record(root, {"run": "run-x", "step": 100}, {"run": "run-y", "step": 100}, "p1", 1, "a", blind=True)
    async with simulate() as user:
        await tc.open_page(user, monkeypatch, export=export)
        await tc.choose(user)
        await user.should_see("Wins 1", retries=50)
        button = user.find(marker="keep-run-x-100")
        button.click()
        button.click()  # a second click while the first export is starting
        await user.should_see("chosen.safetensors", retries=100)
        assert log.read_text(encoding="utf-8").count("call") == 1
        assert next(iter(user.find(marker="keep-run-x-100").elements)).enabled  # free again afterwards


async def test_a_damaged_votes_file_is_reported_when_the_next_vote_is_saved(env, monkeypatch):
    tc = compare_helpers()
    from rulzmusic.webui import compare_page

    root = env["state"].output_root()
    root.mkdir(parents=True, exist_ok=True)
    tc.make_run(root, "run-x", [tc.score(0, "p1", 1), tc.score(100, "p1", 1)])
    tc.make_run(root, "run-y", [tc.score(100, "p1", 1)])
    monkeypatch.setattr(state, "active_run", lambda st: (None, False), raising=False)
    compare_page.TOKENS.clear()
    votes.votes_path(root).write_text("{not json", encoding="utf-8")
    async with simulate() as user:
        await tc.open_page(user, monkeypatch)
        await tc.choose(user, blind=True)
        user.find(marker="vote-same").click()
        await user.should_see("You voted: same", retries=50)
        await user.should_see("The votes file was damaged", retries=50)
    assert [p for p in root.iterdir() if ".corrupt-" in p.name]
    assert votes.load(root)[0]["winner"] == "tie"


# ---- the Monitor -----------------------------------------------------------------------------------------------------------

async def test_skipped_samples_are_marked_handled():
    from rulzmusic.webui import monitor_page as mp

    job = Path(__file__).parent
    view = {"samples_built": set(), "step_cards": {}, "samples_gen": 0}
    status = {"samples": [{"step": 1, "name": "bad", "path": "../evil.wav"},
                          {"step": 1, "name": "gone", "path": "samples/never-written.wav"}]}
    await mp.sync_samples(job, status, view)
    assert (1, "bad") in view["samples_built"]  # an unsafe path is handled at once
    assert (1, "gone") not in view["samples_built"]  # a missing file is looked for a few times
    for _ in range(mp.SAMPLE_FILE_TRIES):
        await mp.sync_samples(job, status, view)
    assert (1, "gone") in view["samples_built"]  # then given up: the page stops looking every second


async def test_the_monitor_does_not_search_every_sibling_folder_on_every_tick(env, monkeypatch):
    out = env["state"].output_root()
    for i in range(30):
        folder = out / f"run-{i:02d}"
        folder.mkdir(parents=True)
        (folder / "status.json").write_text(json.dumps({"state": "done", "step": 5, "steps": 5}), encoding="utf-8")
    env["state"].monitor_job = str(out / "run-05")
    monkeypatch.setattr(state, "active_run", lambda st: (None, False), raising=False)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("run-05", retries=50)
        mp = sys.modules["rulzmusic.webui.monitor_page"]
        real = mp._read_race
        calls: list[str] = []
        monkeypatch.setattr(mp, "_read_race", lambda folder: (calls.append(str(folder)), real(folder))[1])
        await asyncio.sleep(3.5)  # about three ticks
    assert len(calls) < 15, len(calls)  # searching every sibling each tick would be about 90


class StubRace:
    """A running local race for the Monitor's Stop."""

    def __init__(self, race_dir: Path) -> None:
        self.job_dir, self.running, self.stop_calls = race_dir, True, 0

    def current_job_dir(self):
        return self.job_dir

    def is_running(self) -> bool:
        return self.running

    def request_stop(self) -> bool:
        self.stop_calls += 1
        return True

    def record(self):
        return None


async def test_stopping_a_local_race_asks_first(env, monkeypatch):
    st = env["state"]
    out = st.output_root()
    run1 = out / "r-rank-8"
    run1.mkdir(parents=True)
    (run1 / "status.json").write_text(json.dumps({"state": "training", "step": 4, "steps": 10}), encoding="utf-8")
    race_dir = out / "r"
    race_dir.mkdir()
    (race_dir / "race.json").write_text(json.dumps({"name": "r", "setting": "rank", "state": "running", "runs": [
        {"name": "r-rank-8", "value": 8, "job_dir": str(run1), "state": "running"}]}), encoding="utf-8")
    st.race = StubRace(race_dir)
    st.link_jobs()
    monkeypatch.setattr(state, "active_run", lambda s: (run1, True), raising=False)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Current run: r-rank-8", retries=50)
        user.find(kind=ui.button, content="Stop").click()
        await user.should_see("Stop the race?", retries=50)
        assert st.race.stop_calls == 0  # nothing yet: the dialog is waiting
        user.find(kind=ui.button, content="Stop the race").click()
        assert await wait_until(lambda: st.race.stop_calls == 1)
