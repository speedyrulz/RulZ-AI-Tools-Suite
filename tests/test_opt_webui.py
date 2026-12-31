"""WebUI speed fixes (2026-12): what a page reads, builds and sends again although nothing changed. Everything here
counts calls, file reads or page elements, never time. Page tests use NiceGUI's user simulation."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from nicegui.element import Element  # noqa: E402

from rulzmusic import probes, runsettings  # noqa: E402
from rulzmusic.webui import audio, compare_page, dataset, jobs, monitor_page, settings_page, tryit_page  # noqa: E402
from test_audit_webui import anyio_backend, env, make_dataset, simulate, wait_until, wav  # noqa: E402,F401


def put_status(folder: Path, age: float = 60.0, **fields) -> Path:
    """Write a status.json the way the trainer does (os.replace), with an mtime `age` seconds back."""
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "status.json.tmp"
    tmp.write_text(json.dumps({"state": "done", "step": 5, "steps": 10, "updated": 1000.0, **fields}), encoding="utf-8")
    when = time.time() - age
    os.utime(tmp, (when, when))
    for attempt in range(20):
        try:
            os.replace(tmp, folder / "status.json")
            break
        except PermissionError:  # Windows: the page is reading it
            if attempt == 19:
                raise
            time.sleep(0.05)
    return folder


@pytest.fixture
def reads(monkeypatch):
    """Counts jobs.read_status by folder name, also where the pages imported it."""
    count: Counter = Counter()
    real = jobs.read_status

    def counted(job_dir):
        count[Path(job_dir).name] += 1
        return real(job_dir)

    for module in (jobs, monitor_page, compare_page, tryit_page):
        monkeypatch.setattr(module, "read_status", counted)
    return count


# ---- the run list (63, 64, 74) -----------------------------------------------------------------------------------------

def test_an_unchanged_status_is_read_once(tmp_path, reads):
    for i in range(5):
        put_status(tmp_path / f"r{i}", updated=1000.0 + i)
    first = jobs.list_runs(tmp_path)
    assert [r["name"] for r in first] == ["r4", "r3", "r2", "r1", "r0"] and sum(reads.values()) == 5
    first[0]["remote"] = {"x": 1}  # the Monitor adds keys: the kept answer must not see them
    first[0]["state"] = "changed"
    second = jobs.list_runs(tmp_path)
    assert sum(reads.values()) == 5
    assert second[0]["state"] == "done" and "remote" not in second[0]


def test_a_replaced_status_with_the_same_size_and_time_is_read_again(tmp_path):
    run = put_status(tmp_path / "r", step=5)
    before = os.stat(run / "status.json")
    assert jobs.list_runs(tmp_path)[0]["step"] == 5
    tmp = run / "new.tmp"
    tmp.write_text((run / "status.json").read_text(encoding="utf-8").replace('"step": 5', '"step": 7'), encoding="utf-8")
    os.utime(tmp, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(tmp, run / "status.json")
    after = os.stat(run / "status.json")
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert jobs.list_runs(tmp_path)[0]["step"] == 7


def test_fresh_damaged_and_deleted_statuses_are_not_kept(tmp_path, reads):
    put_status(tmp_path / "fresh", age=-30.0)  # as new as can be: it may change again within one clock tick
    gone = put_status(tmp_path / "gone")
    bad = put_status(tmp_path / "bad")
    (bad / "status.json").write_text("{half", encoding="utf-8")
    for _ in range(2):
        assert sorted(r["name"] for r in jobs.list_runs(tmp_path)) == ["fresh", "gone"]
    assert (reads["fresh"], reads["gone"], reads["bad"]) == (2, 1, 2)
    (gone / "status.json").unlink()
    assert [r["name"] for r in jobs.list_runs(tmp_path)] == ["fresh"]
    assert "gone" not in jobs._run_summaries[str(tmp_path)]
    assert jobs.list_runs(tmp_path / "missing") == []


def test_a_run_folder_that_becomes_a_race_leaves_the_list(tmp_path):
    run = put_status(tmp_path / "r")
    assert len(jobs.list_runs(tmp_path)) == 1
    (run / "race.json").write_text("{}", encoding="utf-8")
    assert jobs.list_runs(tmp_path) == []


def test_has_runs_stops_at_the_first_run_and_keeps_the_folder_rules(tmp_path, reads):
    out = tmp_path / "out"
    assert jobs.has_runs(out) is False
    (put_status(out / "race") / "race.json").write_text("{}", encoding="utf-8")
    (put_status(out / "sent") / "remote_race.json").write_text("{}", encoding="utf-8")
    put_status(out / ".hidden")
    (put_status(out / "bad") / "status.json").write_text("{half", encoding="utf-8")
    assert jobs.has_runs(out) is False
    (out / "bad" / "status.json").unlink()
    for i in range(20):
        put_status(out / f"r{i}")
    reads.clear()
    assert jobs.has_runs(out) is True
    assert sum(reads.values()) - reads["bad"] == 1


@pytest.mark.anyio
async def test_the_start_page_reads_one_status(env, reads):
    out = env["state"].output_root()
    for i in range(20):
        put_status(out / f"r{i}")
    async with simulate() as user:
        reads.clear()
        answer = await user.http_client.get("/", follow_redirects=False)
    assert answer.headers["location"] == "/monitor" and sum(reads.values()) == 1


def test_compare_and_try_it_do_not_read_the_runs_twice(tmp_path, reads):
    for i in range(4):
        put_status(tmp_path / f"r{i}", scores=[{"step": 1}], updated=1000.0 + i)
    jobs.list_runs(tmp_path)
    reads.clear()
    assert list(compare_page.compare_runs(tmp_path)) == ["r3", "r2", "r1", "r0"]
    assert sum(reads.values()) == 4  # one full read each, for the scores
    reads.clear()
    tryit_page.try_runs(tmp_path)
    tryit_page.publish_runs(tmp_path)
    assert sum(reads.values()) == 0


# ---- the Monitor (62, 76) ----------------------------------------------------------------------------------------------

def texts_of(user) -> list[str]:
    return [e.text for e in user.client.elements.values() if isinstance(e, ui.label)]


@pytest.mark.anyio
async def test_a_moving_step_changes_two_labels_and_builds_nothing(env, monkeypatch):
    out = env["state"].output_root()
    for i in range(5):
        put_status(out / f"old{i}", updated=1000.0 + i)
    put_status(out / "live", state="training", step=0, steps=0, updated=5000.0)
    env["state"].monitor_job = str(out / "old0")
    async with simulate() as user:
        monkeypatch.setattr(sys.modules["rulzmusic.webui.monitor_page"], "RUNS_SCAN_SECONDS", 0.2)
        await user.open("/monitor")
        await user.should_see("old4", retries=50)
        await asyncio.sleep(1.5)
        before = set(user.client.elements)
        for step in (41, 42):
            put_status(out / "live", state="training", step=step, steps=99, updated=5000.0 + step * 86400)
            assert await wait_until(lambda: f"{step} / 99" in texts_of(user))
            assert monitor_page.fmt_when(5000.0 + step * 86400) in texts_of(user)
        assert set(user.client.elements) == before
        put_status(out / "live", state="done", step=99, steps=99, updated=9e6)  # another badge: the list is built again
        assert await wait_until(lambda: "99 / 99" in texts_of(user))
        assert set(user.client.elements) != before and "Interrupted" not in texts_of(user)
        put_status(out / "new", step=3, steps=77)
        assert await wait_until(lambda: "3 / 77" in texts_of(user))


@pytest.mark.anyio
async def test_a_remote_runs_badge_follows_its_send_and_the_sends_are_not_read_every_second(env, monkeypatch):
    out = env["state"].output_root()
    put_status(out / "old")
    run = put_status(out / "sent", state="training", step=4, steps=9, updated=2000.0)
    (run / "remote.json").write_text(json.dumps({"instance": 7, "send": "s1", "entry": "e1"}), encoding="utf-8")
    env["state"].monitor_job = str(out / "old")
    live, calls = {"on": True}, []

    def fake_live(job_dir, remote=None, status=None):
        if sys._getframe(1).f_code.co_name in ("run_badge", "sync_runs"):
            calls.append(1)
        return live["on"]

    async with simulate() as user:
        page = sys.modules["rulzmusic.webui.monitor_page"]
        monkeypatch.setattr(page, "is_remote_running", fake_live)
        monkeypatch.setattr(page, "RUNS_SCAN_SECONDS", 0.2)
        await user.open("/monitor")
        assert await wait_until(lambda: "4 / 9" in texts_of(user))
        assert "Training" in texts_of(user) and "Interrupted" not in texts_of(user)
        live["on"] = False  # the send ended; the copied status still says "training", with the same step
        assert await wait_until(lambda: "Interrupted" in texts_of(user))
        monkeypatch.setattr(page, "RUNS_SCAN_SECONDS", 1e9)
        await asyncio.sleep(1.5)  # a scan under way comes in
        calls.clear()
        await asyncio.sleep(2.5)
        assert calls == []  # no new scan: nothing is asked


def test_a_normal_run_folder_is_searched_for_a_race_once(tmp_path, monkeypatch):
    opened = []
    real = Path.read_text

    def read_text(self, *a, **k):
        opened.append(self.name)
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert monitor_page._read_race(tmp_path) is None and opened == ["race.json"]
    assert monitor_page._read_race(None) is None
    (tmp_path / "race.json").write_text(json.dumps({"runs": [], "name": "r"}), encoding="utf-8")
    assert monitor_page._read_race(tmp_path) == {"runs": [], "name": "r"}


# ---- dialogs, badge, the local-viewer rule (65, 71, 78, 77) --------------------------------------------------------------

def open_dialogs(user) -> list[ui.dialog]:
    return [e for e in user.client.elements.values() if isinstance(e, ui.dialog) and e.value]


async def answer(user, make, value) -> object:
    """Run `make()` (a coroutine that asks) on the page and submit `value` to its dialog."""
    async def on_page():
        with user.client:
            return await make()

    task = asyncio.create_task(on_page())
    assert await wait_until(lambda: bool(open_dialogs(user)))
    open_dialogs(user)[0].submit(value)
    return await task


@pytest.mark.anyio
async def test_closed_dialogs_leave_the_page(env, tmp_path):
    for i in range(12):
        (tmp_path / "music" / f"d{i}").mkdir(parents=True)
    async with simulate() as user:
        await user.open("/readme")
        frame, pickers = (sys.modules[f"rulzmusic.webui.{m}"] for m in ("frame", "pickers"))
        await asyncio.sleep(0.3)
        before = len(user.client.elements)
        assert await answer(user, lambda: frame.confirm("Sure?", "Really"), True) is True
        assert await answer(user, lambda: frame.confirm("Sure?"), None) is False
        assert await answer(user, lambda: pickers.pick_folder(start=tmp_path / "music"), "x") == "x"
        # NiceGUI's own hidden marker (one element) stays behind per dialog
        assert len(user.client.elements) - before <= 3
        assert not [e for e in user.client.elements.values() if isinstance(e, ui.dialog)]


@pytest.mark.anyio
async def test_a_folder_read_after_cancel_changes_nothing(env, tmp_path, monkeypatch, caplog):
    (tmp_path / "music" / "slow").mkdir(parents=True)
    gate, entered = threading.Event(), threading.Event()
    async with simulate() as user:
        await user.open("/readme")
        pickers = sys.modules["rulzmusic.webui.pickers"]
        monkeypatch.setattr(pickers, "_last_dir", None)
        real = pickers.list_folder

        def list_folder(path):
            if Path(path).name == "slow":
                entered.set()
                gate.wait(20)
            return real(path)

        monkeypatch.setattr(pickers, "list_folder", list_folder)

        async def pick():
            with user.client:
                return await pickers.pick_folder(start=tmp_path / "music")

        task = asyncio.create_task(pick())
        assert await wait_until(lambda: bool(open_dialogs(user)))
        try:
            user.find(kind=ui.item).click()  # the only subfolder
            assert await wait_until(entered.is_set)
            open_dialogs(user)[0].submit(None)
            assert await task is None
            caplog.clear()  # only what the late read logs counts, not NiceGUI's own start-up warnings
            with caplog.at_level(logging.WARNING):
                gate.set()
                await asyncio.sleep(0.5)
        finally:
            gate.set()
        assert pickers._last_dir == tmp_path / "music" and not caplog.records


@pytest.mark.anyio
async def test_a_cancelled_publish_leaves_no_dialog(env, monkeypatch):
    run = env["tmp"] / "r1"
    async with simulate() as user:
        page = sys.modules["rulzmusic.webui.tryit_page"]
        monkeypatch.setattr(page, "publish_runs", lambda root: [{"name": "r1", "path": str(run), "loras": ["a.safetensors"]}])
        monkeypatch.setattr(page, "publish_preview", lambda *a: {"files": ["a"], "card": "---\nx\n---\nhello"})
        await user.open("/tryit")
        assert await wait_until(lambda: next(iter(user.find(marker="publish-lora").elements)).value == "a.safetensors")
        user.find(marker="publish-go").click()
        assert await wait_until(lambda: bool(open_dialogs(user)))
        open_dialogs(user)[0].submit(False)
        assert await wait_until(lambda: not [e for e in user.client.elements.values() if isinstance(e, ui.dialog)], 3)


@pytest.mark.anyio
async def test_an_unchanged_badge_is_not_sent_again(env, monkeypatch):
    async with simulate() as user:
        await user.open("/readme")
        frame = sys.modules["rulzmusic.webui.frame"]
        with user.client:
            badge = frame.StatusBadge("done")
        sent = []
        real = Element.update
        monkeypatch.setattr(Element, "update", lambda self: (sent.append(self), real(self))[1])

        def look():
            tones = [c for c in badge.row.classes if c in ("ok", "warn", "danger", "info")]
            return badge.label.text, badge.icon.props["name"], tones

        for name in ("done", "failed", "no-such-state", "done"):
            badge.set(name)
            word, icon, tone = frame.STATUS.get(name, frame.STATUS["none"])
            assert look() == (word, icon, [tone])
            sent.clear()
            badge.set(name)
            assert not [e for e in sent if e in (badge.row, badge.icon, badge.label)]


def test_one_local_viewer_rule_for_both_pages():
    assert settings_page.request_is_local is monitor_page.request_is_local
    assert settings_page.request_is_local() is False  # no page, no request


@pytest.mark.anyio
async def test_the_local_viewer_rule_asks_vastui_at_call_time(env, monkeypatch):
    async with simulate() as user:
        await user.open("/readme")
        page, vast = (sys.modules[f"rulzmusic.webui.{m}"] for m in ("monitor_page", "vastui"))
        remote = SimpleNamespace(client=SimpleNamespace(host="192.168.1.9"), headers={})
        monkeypatch.setattr(type(user.client), "request", property(lambda self: remote))
        with user.client:
            assert page.request_is_local() is False
            monkeypatch.setattr(vast, "is_local_viewer", lambda req: req is remote)
            assert page.request_is_local() is True


# ---- the Dataset page (66, 67, 68, 69, 70) -------------------------------------------------------------------------------

GATED = """
import pathlib, sys, time
gate = pathlib.Path(sys.argv[1])
print("working", flush=True)
for _ in range(1200):
    if gate.exists():
        break
    time.sleep(0.05)
print(gate.read_text(), flush=True)
"""


@pytest.mark.anyio
async def test_a_preparation_counts_the_songs_once_for_all_changed_rows(env, monkeypatch):
    ds = make_dataset(env["tmp"] / "ds", names=[f"s{i}" for i in range(8)])
    st = env["state"]
    st.dataset_dir = str(ds)
    job, gate = env["tmp"] / "prep", env["tmp"] / "gate"
    st.prep = jobs.PrepJob(folder=env["app"], cwd=env["tmp"], command=lambda *a: [sys.executable, "-c", GATED, str(gate)])
    st.link_jobs()
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("8 songs", retries=50)
        st.prep.start(job, ds)
        await asyncio.sleep(2.5)  # the page sees it run
        mod = sys.modules["rulzmusic.webui.dataset"]
        counted, real = [], mod.summarize
        monkeypatch.setattr(mod, "summarize", lambda rows: (counted.append(1), real(rows))[1])
        for i in range(8):
            dataset.sidecar_paths(ds / f"s{i}.wav")[0].write_text(f"caption {i}", encoding="utf-8")
        put_status(job)
        gate.write_text("end", encoding="utf-8")
        await user.should_see("8 with captions", retries=100)
        await user.should_see("caption 7")
        await asyncio.sleep(0.5)
        assert len(counted) <= 2


def use_encoder(env) -> list[Path]:
    """An encoder whose n-th job prints "working", waits for the n-th gate file, prints its text and ends."""
    gates = [env["tmp"] / f"gate{i}" for i in range(2)]
    st, started = env["state"], []

    def command(_config):
        started.append(1)
        return [sys.executable, "-c", GATED, str(gates[len(started) - 1])]

    st.encoder = jobs.EncodeJob(command=command, cwd=env["tmp"], folder=env["app"])
    st.link_jobs()
    return gates


def encode_dirs() -> set[Path]:
    import tempfile
    return set(Path(tempfile.gettempdir()).glob("rulzmusic-encode-*"))


def encode_button(user):
    return next(e for e in user.find(kind=ui.button).elements if e.text == "Encode")


async def click_encode(user) -> None:
    assert await wait_until(lambda: encode_button(user).enabled)
    user.find(kind=ui.button, content="Encode").click()


@pytest.fixture
def temp(env, monkeypatch):
    import tempfile
    folder = env["tmp"] / "temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))


@pytest.mark.anyio
async def test_an_encode_that_ends_after_a_reload_shows_its_log_and_leaves_no_folder(env, temp, monkeypatch):
    gates = use_encoder(env)
    st = env["state"]
    st.dataset_dir = str(make_dataset(env["tmp"] / "ds"))
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("3 songs", retries=50)
        await click_encode(user)
        await user.should_see("working", retries=100)
        assert len(encode_dirs()) == 1
        user.client.delete()  # the page that started it is gone
        await user.open("/dataset")
        await user.should_see("3 songs", retries=50)
        tails, real = [], jobs.EncodeJob.tail

        def tail(self, *a):
            if self.returncode is not None:
                tails.append(1)
            return real(self, *a)

        monkeypatch.setattr(type(st.encoder), "tail", tail)
        gates[0].write_text("last words one", encoding="utf-8")
        await user.should_see("last words one", retries=100)
        await user.should_see("Encode finished.", retries=30)
        await asyncio.sleep(2.5)  # more ticks
        assert not encode_dirs()
        assert len(tails) == 1
        await user.open("/dataset")  # a page opened later shows it too
        await user.should_see("last words one", retries=50)
        await click_encode(user)  # another encode shows its own log
        await user.should_see("Encoding...", retries=50)
        gates[1].write_text("last words two", encoding="utf-8")
        await user.should_see("last words two", retries=100)
        await user.should_not_see("last words one")
        assert await wait_until(lambda: not encode_dirs())
        assert len(tails) == 2


@pytest.mark.anyio
async def test_the_encode_state_is_synced_once_per_tick(env, monkeypatch):
    env["state"].dataset_dir = str(make_dataset(env["tmp"] / "ds"))
    async with simulate() as user:
        await user.open("/dataset")
        await user.should_see("3 songs", retries=50)
        await asyncio.sleep(1)
        count: Counter = Counter()
        enc, prep = type(env["state"].encoder), type(env["state"].prep)
        real_running, real_dir = enc.is_running, prep.current_job_dir

        def is_running(self):
            count[sys._getframe(1).f_code.co_name] += 1
            return real_running(self)

        monkeypatch.setattr(enc, "is_running", is_running)
        monkeypatch.setattr(prep, "current_job_dir", lambda self: (count.update(ticks=1), real_dir(self))[1])
        assert await wait_until(lambda: count["ticks"] >= 5)
        assert 1 <= count["sync_encode"] <= count["ticks"] + 1


def test_finish_keeps_a_folder_that_cannot_be_removed_yet(tmp_path, monkeypatch):
    enc = jobs.EncodeJob(command=lambda _c: [sys.executable, "-c", "print('ok')"], cwd=tmp_path, folder=tmp_path)
    folder = tmp_path / "enc"
    enc.finish()  # nothing ran: nothing to do
    enc.start(folder / "config.yaml", folder / "encode.log")
    enc.tmp_dirs.append(str(folder))
    enc.proc.wait(30)
    with monkeypatch.context() as m:
        m.setattr(jobs.shutil, "rmtree", lambda *a, **k: None)  # Windows: the log is still open somewhere
        enc.finish()
    assert enc.last_log == "ok" and enc.tmp_dirs == [str(folder)]
    enc.finish()
    assert enc.last_log == "ok" and enc.tmp_dirs == [] and not folder.exists()


def test_the_lengths_of_a_large_dataset_are_kept(tmp_path, monkeypatch):
    import soundfile

    audio._durations.data.clear()
    first = wav(tmp_path / "s000.wav", 0.01).read_bytes()
    for i in range(1, 600):
        (tmp_path / f"s{i:03d}.wav").write_bytes(first)
    count, real = [], soundfile.info
    monkeypatch.setattr(soundfile, "info", lambda *a, **k: (count.append(1), real(*a, **k))[1])
    rows = dataset.load_songs(tmp_path)
    assert len(count) == 600
    assert dataset.load_songs(tmp_path) == rows and len(count) == 600


def test_a_file_that_is_locked_for_a_moment_is_read_again(tmp_path, monkeypatch):
    path = wav(tmp_path / "a.wav", 1.0)
    audio._durations.data.clear()

    def locked(*a, **k):
        raise PermissionError("in use")

    with monkeypatch.context() as m:
        m.setattr("soundfile.info", locked)
        m.setattr(audio, "_duration_av", locked)
        assert audio.duration_seconds(path) == 0.0
    assert audio.duration_seconds(path) == pytest.approx(1.0)


def test_the_held_out_songs_need_one_scan_or_none(tmp_path, monkeypatch):
    for i in range(12):
        (tmp_path / f"s{i}.wav").write_bytes(b"")
    scans, real = [], runsettings.scan_dataset

    def scan(folder):
        scans.append(1)
        return real(folder)

    monkeypatch.setattr(runsettings, "scan_dataset", scan)
    monkeypatch.setattr(dataset, "scan_dataset", scan)
    picked = probes.choose_held_out(tmp_path)
    scans.clear()
    assert dataset.read_held_out(tmp_path) == (picked, True) and picked and len(scans) == 1
    dataset.write_held_out(tmp_path, ["s1.wav", "gone.wav"])
    scans.clear()
    assert dataset.read_held_out(tmp_path) == (["s1.wav"], False) and len(scans) == 1
    assert dataset.read_held_out(tmp_path, ["s1.wav", "s2.wav"]) == (["s1.wav"], False) and len(scans) == 1
    assert dataset.read_held_out(tmp_path / "missing") == ([], True)


# ---- Try it (72, 73) ---------------------------------------------------------------------------------------------------

def test_only_the_shown_jobs_are_read(tmp_path, reads):
    for i in range(12):
        put_status(tmp_path / "tryit" / f"job{i:02d}")
    (tmp_path / "tryit" / "job11" / "status.json").unlink()  # the newest has not written one yet
    assert [j["name"] for j in tryit_page.past_jobs(tmp_path)] == [f"job{i:02d}" for i in range(10, 2, -1)]
    assert sum(reads.values()) == 9


@pytest.mark.anyio
async def test_a_tick_reads_the_job_once_and_paints_new_renders(env, monkeypatch):
    run = put_status(env["state"].output_root() / "r1")
    (run / "checkpoints" / "checkpoint-10").mkdir(parents=True)
    (run / "checkpoints" / "checkpoint-10" / "state.json").write_text("{}", encoding="utf-8")
    job = put_status(run / "tryit" / "job1", state="rendering", renders=[], done=0, total=1)
    st = env["state"]
    count: Counter = Counter()
    async with simulate() as user:
        page = sys.modules["rulzmusic.webui.tryit_page"]
        monkeypatch.setattr(type(st.tryit), "current_job_dir", lambda self: (count.update(ticks=1), job)[1]
                            if self is st.tryit else None)
        await user.open("/tryit")
        select = next(e for e in user.client.elements.values() if isinstance(e, ui.select) and str(job) in (e.options or {})) \
            if await wait_until(lambda: any(isinstance(e, ui.select) and str(job) in (e.options or {})
                                            for e in user.client.elements.values())) else None
        assert select is not None and await wait_until(lambda: select.value == str(job))
        await asyncio.sleep(1)
        real = page.read_status
        monkeypatch.setattr(page, "read_status", lambda d: (count.update(reads=1), real(d))[1])
        count.clear()
        assert await wait_until(lambda: count["ticks"] >= 5)
        assert 1 <= count["reads"] <= count["ticks"] + 1
        wav(job / "s1" / "p1.wav", 0.1)
        put_status(job, state="done", done=1, total=1,
                   renders=[{"name": "p1", "label": "s1", "strength": 1.0, "path": "s1/p1.wav"}])
        await user.should_see("Strength 1", retries=50)


# ---------------------------------------------------------------- waveforms (2026-12-23)


def test_the_waveforms_of_a_run_with_hundreds_of_samples_are_computed_once(tmp_path, monkeypatch):
    files = [wav(tmp_path / f"s{i:03d}.wav", 0.1) for i in range(130)]
    calls, real = [], audio._peaks_soundfile
    monkeypatch.setattr(audio, "_peaks_soundfile", lambda path, bins: (calls.append(path), real(path, bins))[1])
    for _ in range(2):  # a page draws them in the same order each time
        for f in files:
            audio.compute_peaks(f)
    assert len(calls) == len(files)


@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "FLOAT"])
def test_waveform_values_are_those_of_a_float_read(tmp_path, subtype):
    import numpy as np
    import soundfile as sf

    data = np.random.default_rng(1).uniform(-1, 1, (5000, 2)).astype("float32")
    data[0], data[1] = -1.0, 32767 / 32768
    path = tmp_path / "a.wav"
    sf.write(path, data, 48000, subtype=subtype)
    read = sf.read(path, dtype="float32", always_2d=True)[0]
    lo, hi, seconds = audio._peaks_soundfile(path, 50)
    assert np.array_equal(lo, read.reshape(50, -1).min(1)) and np.array_equal(hi, read.reshape(50, -1).max(1))
    assert seconds == pytest.approx(5000 / 48000)
