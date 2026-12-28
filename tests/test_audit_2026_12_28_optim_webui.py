"""Optimization audit of 28 December 2026, the WebUI: Try it keeps its players when a song is added, a long loss curve
is not sent every second, and the Fleet tab asks the downloads folder in a worker thread. Everything here counts calls
or looks at which page elements stay, never at time. Page tests use NiceGUI's user simulation."""
from __future__ import annotations

import asyncio
import sys
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402

import test_webui_fleet as fleet_tests  # noqa: E402
from rulzmusic.webui import fleet_page  # noqa: E402
from test_audit_webui import anyio_backend, env, simulate, wait_until, wav  # noqa: E402,F401
from test_opt_webui import put_status  # noqa: E402
from test_webui_fleet import env as fleet_env  # noqa: E402,F401


def one(user, marker: str):
    """The element with this mark, or None."""
    return next((e for e in user.client.elements.values() if marker in e._markers), None)


# ---------------------------------------------------------------- Try it


def song(job: Path, name: str, label: str, strength, make: bool = True) -> dict:
    if make:
        wav(job / label / f"{name}.wav", 0.1)
    return {"name": name, "label": label, "strength": strength, "path": f"{label}/{name}.wav"}


@pytest.fixture
def tryit(env, monkeypatch):
    """A run with a job that renders, the page set to it, and every audio player that the page builds."""
    run = put_status(env["state"].output_root() / "r1")
    (run / "checkpoints" / "checkpoint-10").mkdir(parents=True)
    (run / "checkpoints" / "checkpoint-10" / "state.json").write_text("{}", encoding="utf-8")
    job, built = run / "tryit" / "job1", []

    @asynccontextmanager
    async def page(**status):
        put_status(job, **status)
        async with simulate() as user:
            module = sys.modules["rulzmusic.webui.tryit_page"]
            monkeypatch.setattr(type(env["state"].tryit), "current_job_dir",
                                lambda self: job if self is env["state"].tryit else None)
            real = module.audio_player

            async def counted(root, path, *a, **k):
                built.append(Path(path).relative_to(job).as_posix() if Path(path).is_relative_to(job) else str(path))
                return await real(root, path, *a, **k)

            monkeypatch.setattr(module, "audio_player", counted)
            await user.open("/tryit")
            assert await wait_until(lambda: getattr(one(user, "tryit-jobs"), "value", None) == str(job))
            yield user

    return env, job, built, page


def players(user, place: str) -> list:
    return [e for e in one(user, f"tryit-{place}").descendants() if type(e).__name__ == "Player"]


@pytest.mark.anyio
async def test_every_song_gets_one_player_that_stays_while_others_come(tryit):
    _, job, built, page = tryit
    renders, first = [], None
    async with page(state="rendering", renders=[], done=0, total=12, step=5, family="acestep15") as user:
        for i in range(12):
            name, s = f"p{i // 4 + 1}", i % 4
            renders.append(song(job, name, f"s{s}", 0.25 * (s + 1)))
            put_status(job, age=30 - i, state="rendering", renders=list(renders), done=i + 1, total=12, step=5,
                       family="acestep15")
            assert await wait_until(lambda: len(built) >= i + 1 and one(user, f"tryit-{name}-s{s}") is not None
                                    and players(user, f"{name}-s{s}"))
            first = first or players(user, "p1-s0")
        assert built == [r["path"] for r in renders]  # 12, not one more grid of players for every new song
        assert players(user, "p1-s0") == first and not first[0].is_deleted  # the one you listen to plays on
        # the job ends with an error: its line comes, nothing else moves
        before = set(user.client.elements)
        put_status(job, state="failed", renders=renders, done=12, total=12, step=5, family="acestep15",
                   error="Out of memory")
        await user.should_see("Out of memory", retries=50)
        assert len(built) == 12 and before <= set(user.client.elements)
        assert players(user, "p1-s0") == first


@pytest.mark.anyio
async def test_the_workflow_buttons_come_with_the_songs_in_the_order_of_the_prompts(tryit):
    _, job, built, page = tryit

    def buttons(user) -> list[str]:
        tools = next(e for e in user.client.elements.values()
                     if any(m.startswith("tryit-workflow-") for m in e._markers)).parent_slot.children
        return [e.text for e in tools]

    status = dict(state="rendering", total=6, step=5, family="acestep15")
    renders = [song(job, "p1", "base", None), song(job, "p1", "s1", 0.5)]
    async with page(renders=renders, **status) as user:
        await user.should_see("ComfyUI workflow at 0.5", retries=50)  # one prompt: it is not named
        assert buttons(user) == ["ComfyUI workflow at 0.5"]  # and none for the base model
        for name, label, strength in (("p2", "s1", 0.5), ("p1", "s2", 1.0), ("p2", "s2", 1.0)):
            renders.append(song(job, name, label, strength))
        put_status(job, age=20, renders=renders, **status)
        await user.should_see("ComfyUI workflow: p2 at 1", retries=50)
        assert buttons(user) == [f"ComfyUI workflow: {name} at {s}" for name in ("p1", "p2") for s in ("0.5", "1")]
        assert await wait_until(lambda: len(built) == 5)


@pytest.mark.anyio
async def test_a_song_that_is_no_longer_the_same_and_another_job_build_the_grid_anew(tryit):
    env, job, built, page = tryit
    renders = [song(job, "p1", "s1", 1.0), song(job, "p2", "s1", 1.0)]
    other = put_status(job.parent / "job0", age=90, renders=[song(job.parent / "job0", "p1", "s1", 1.0)])
    async with page(state="rendering", renders=renders) as user:
        assert await wait_until(lambda: len(built) == 2 and players(user, "p2-s1"))
        old = players(user, "p1-s1")
        put_status(job, age=20, state="rendering", renders=[song(job, "q", "s1", 1.0)])  # the job was started anew
        assert await wait_until(lambda: one(user, "tryit-q-s1") is not None and players(user, "q-s1"))
        assert old[0].is_deleted and one(user, "tryit-p1-s1") is None
        one(user, "tryit-jobs").set_value(str(other))
        assert await wait_until(lambda: one(user, "tryit-p1-s1") is not None and players(user, "p1-s1"))
        assert one(user, "tryit-q-s1") is None and len(built) == 4


@pytest.mark.anyio
async def test_a_song_that_could_not_be_read_is_tried_again(tryit):
    _, job, built, page = tryit
    renders = [song(job, "p1", "s1", 1.0), song(job, "p1", "s2", 2.0, make=False)]
    async with page(state="rendering", renders=renders) as user:
        assert await wait_until(lambda: len(built) == 2 and players(user, "p1-s1"))
        good = players(user, "p1-s1")
        assert await wait_until(lambda: one(user, "tryit-p1-s2") is not None) and not players(user, "p1-s2")
        renders = [renders[0], song(job, "p1", "s2", 2.0), song(job, "p1", "s3", 3.0)]
        put_status(job, age=20, state="rendering", renders=renders)
        assert await wait_until(lambda: len(built) == 4 and players(user, "p1-s2") and players(user, "p1-s3"))
        assert players(user, "p1-s1") == good and built.count("s1/p1.wav") == 1


# ---------------------------------------------------------------- the Monitor's loss curve


class Clock:
    """The time module with a monotonic clock that stands still until the test moves it."""

    def __init__(self) -> None:
        self.now = time.monotonic()

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.mark.anyio
async def test_a_long_loss_curve_is_not_sent_at_every_step(env, monkeypatch):
    run = env["state"].output_root() / "live"
    env["state"].monitor_job = str(run)
    points = [[s, 0.5 + s / 1e4] for s in range(1, 1001)]

    def write(n: int, state: str = "training", losses=None) -> None:
        put_status(run, state=state, step=n, steps=3000, updated=float(n),
                   losses=(points + [[s, 0.1] for s in range(1001, n + 1)])[:n] if losses is None else losses)

    async with simulate() as user:
        page = sys.modules["rulzmusic.webui.monitor_page"]
        clock = Clock()
        monkeypatch.setattr(page, "time", clock)
        monkeypatch.setattr(page, "display_state", lambda status, running: status["state"])  # no process trains here
        write(1000)
        await user.open("/monitor")

        def loss_chart() -> ui.echart:
            return next(e for e in user.client.elements.values() if isinstance(e, ui.echart))

        def curve() -> list:
            return loss_chart().options["series"][0]["data"]

        def shows(n: int) -> bool:
            return any(isinstance(e, ui.label) and e.text == f"Step {n} of 3000" for e in user.client.elements.values())

        assert await wait_until(lambda: len(curve()) == 1000)  # the first look draws it at once
        chart = loss_chart()
        sent, real = {}, chart.update  # {length of each curve that went out: True}, in order
        monkeypatch.setattr(chart, "update", lambda: (sent.update({len(curve()): True}), real())[1])
        for n in range(1001, 1006):
            write(n)
            assert await wait_until(lambda: shows(n))  # the step itself is shown at once
        assert not sent and len(curve()) == 1000
        clock.now += 1 + 1005 / page.CHART_POINTS_PER_SECOND
        assert await wait_until(lambda: len(curve()) == 1005) and list(sent) == [1005]

        write(1500, losses=points[::2])  # thinned to every other point: drawn at once
        assert await wait_until(lambda: len(curve()) == 500) and list(sent) == [1005, 500]
        write(1501, losses=points[::2] + [[1501, 0.1]])
        assert await wait_until(lambda: shows(1501)) and list(sent) == [1005, 500]
        write(1502, "done", losses=points[::2] + [[1501, 0.1], [1502, 0.1]])  # the end of the run too, whole
        assert await wait_until(lambda: curve()[-1] == [1502, 0.1]) and list(sent) == [1005, 500, 502]


# ---------------------------------------------------------------- the Fleet tab


def real_fleet(env, runs: int):
    """A fleet with one instance and its runs' folders in a downloads folder that was chosen in the settings."""
    import rulz_fleet

    fleet = rulz_fleet.Fleet(home=env.tmp / "fleet")
    pulls = env.tmp / "pulls"
    pulls.mkdir()
    with fleet.edit() as st:
        st["settings"]["pulls_dir"] = str(pulls)
        st["instances"]["5"] = {"id": 5, "label": "box", "gpu": "RTX 4090", "dph": 0.4, "enabled": True}
    for i in range(runs):
        save_run(fleet, pulls, i)
    return fleet, pulls


def save_run(fleet, pulls: Path, i: int, **fields) -> None:
    folder = pulls / "5" / f"run-{i}"
    folder.mkdir(parents=True, exist_ok=True)
    fleet.save_run({"key": f"5-run-{i}", "job": f"run-{i}", "instance": 5, "gpu": "RTX 4090", "state": "done",
                    "step": 100, "total": 1000, "started": 1000.0 + i, "modified": 2000.0 + i, "folder": str(folder),
                    "config": {"name": f"run-{i}", "family": "acestep15"}, **fields})


@pytest.fixture
def quick_timer(monkeypatch):
    """The page's 3-second refresh at a tenth of that, so a test need not wait for it."""
    real = ui.timer

    def timer(interval, callback, **kw):
        return real(0.3 if interval == 3.0 and callback.__qualname__.startswith("build_fleet_page") else interval,
                    callback, **kw)

    def apply():
        monkeypatch.setattr(sys.modules["rulzmusic.webui.fleet_page"].ui, "timer", timer)

    return apply


@pytest.mark.anyio
async def test_the_fleet_tab_asks_the_downloads_folder_in_a_worker_and_each_folder_once(fleet_env, monkeypatch,
                                                                                        quick_timer):
    fleet, pulls = real_fleet(fleet_env, 6)
    fleet_tests.Holder.fleet = fleet
    asked: list[tuple[str, str, bool]] = []  # (what, which path, on the event loop)
    watch = threading.local()

    def spy(name):
        real = getattr(Path, name)

        def call(self, *a, **k):
            if str(self).startswith(str(fleet_env.tmp)) and not getattr(watch, "in", False):
                asked.append((name, str(self), threading.current_thread() is threading.main_thread()))
            setattr(watch, "in", True)
            try:
                return real(self, *a, **k)
            finally:
                setattr(watch, "in", False)

        monkeypatch.setattr(Path, name, call)

    spy("resolve"), spy("is_dir")
    beats = Counter()
    real_overview = fleet.overview
    monkeypatch.setattr(fleet, "overview", lambda: (beats.update(n=1), real_overview())[1])

    async def two_beats():
        n = beats["n"] + 2
        assert await wait_until(lambda: beats["n"] >= n, 20)

    def of_runs() -> list[str]:
        return [Path(p).name for what, p, _ in asked if what == "resolve" and Path(p).parent.name == "5"]

    async with fleet_tests.simulate() as user:
        quick_timer()
        asked.clear()
        await fleet_tests.open_fleet(user)
        await user.should_see("6 runs on record", retries=50)
        await two_beats()
        assert sorted(of_runs()) == [f"run-{i}" for i in range(6)]  # each folder once, not once per root and refresh
        assert any(what == "is_dir" and p == str(pulls) for what, p, _ in asked)
        assert [a for a in asked if a[2] and a[1].startswith(str(pulls))] == []  # not when the page opens either

        asked.clear()
        await asyncio.to_thread(save_run, fleet, pulls, 0, step=101)  # (it looks at folders itself)
        await user.should_see("step 101 / 1,000", retries=100)
        await two_beats()
        assert of_runs() == []  # the folders are known; only the one changed row is drawn again
        await asyncio.to_thread(save_run, fleet, pulls, 6)
        await user.should_see("7 runs on record", retries=100)
        assert of_runs() == ["run-6"]
        assert [a for a in asked if a[2]] == []  # and never on the event loop


class SlowFleet(fleet_tests.FakeFleet):
    """A fleet whose downloads folder is on a share that does not answer until `answer` is set. `on_loop` counts the
    questions that came on the event loop."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.answer, self.looks, self.on_loop = threading.Event(), 0, 0
        self.saved = super().overview()["settings"]

    def pulls_missing(self):
        self.looks += 1
        if threading.current_thread() is threading.main_thread():
            self.on_loop += 1  # (not waited for here: the test would hang)
        else:
            self.answer.wait(30)
        return None

    def pull_roots(self):  # (the real one looks for marker files in these folders)
        self.on_loop += threading.current_thread() is threading.main_thread()
        return super().pull_roots()

    def forget_run(self, key):
        super().forget_run(key)
        self._runs = [r for r in self._runs if r["key"] != key]

    def set_instance(self, iid, accept):
        self.log.append(("set_instance", iid, accept))
        self.instances = [{**i, "accept": accept} if i["id"] == iid else i for i in self.instances]

    def set_download(self, modes, every=None, run=None):
        super().set_download(modes, every, run)
        self.saved = {"download": {**self.saved["download"], **modes},
                      "download_every": every or self.saved["download_every"]}

    def overview(self):
        return {**super().overview(), "settings": self.saved}


@pytest.mark.anyio
async def test_a_share_that_does_not_answer_leaves_the_page_working(fleet_env, quick_timer):
    fleet = fleet_tests.Holder.fleet = SlowFleet([fleet_tests.inst(5)], [fleet_tests.rec(fleet_env)],
                                                  root=fleet_env.tmp)
    async with fleet_tests.simulate() as user:
        quick_timer()
        try:
            await fleet_tests.open_fleet(user)
            assert await wait_until(lambda: fleet.looks == 1) and fleet.on_loop == 0
            # the page is drawn, its controls hold the saved values, and the event loop is free
            await user.should_see("box-5", retries=30)
            assert one(user, "fleet-dl-every").value == 300 and one(user, "fleet-dl-logs").value == "end"
            assert list(one(user, "fleet-add-run").options) == ["r1"]
            await asyncio.sleep(1.2)  # some beats of the timer
            assert fleet.looks == 1  # one look at a time: a dead share does not use up the worker threads
        finally:
            fleet.answer.set()
        await user.should_see("1 run on record", retries=50)
        assert await wait_until(lambda: fleet.looks >= 3) and fleet.on_loop == 0  # and then the looks go on


@pytest.mark.anyio
async def test_a_click_shows_what_it_did_even_during_a_look(fleet_env, quick_timer):
    runs = [fleet_tests.rec(fleet_env), fleet_tests.rec(fleet_env, key="r2", job="run-b")]
    fleet = fleet_tests.Holder.fleet = SlowFleet([], runs, root=fleet_env.tmp)
    fleet.answer.set()
    async with fleet_tests.simulate() as user:
        quick_timer()
        await fleet_tests.open_fleet(user)
        await user.should_see("2 runs on record", retries=50)
        fleet.answer.clear()
        try:
            looks = fleet.looks
            assert await wait_until(lambda: fleet.looks > looks)  # a look of the timer, which saw both runs or not
            user.find(marker="fleet-run-forget-r2").click()
            assert await wait_until(lambda: fleet.calls("forget_run"))
            assert one(user, "fleet-run-r2") is not None
        finally:
            fleet.answer.set()
        await user.should_see("1 run on record", retries=50)
        assert one(user, "fleet-run-r2") is None and one(user, "fleet-run-r1") is not None


@pytest.mark.anyio
async def test_a_setting_that_is_changed_back_during_a_look_is_saved_again(fleet_env, quick_timer):
    fleet = fleet_tests.Holder.fleet = SlowFleet([fleet_tests.inst(5)], [fleet_tests.rec(fleet_env)],
                                                  root=fleet_env.tmp)
    fleet.answer.set()
    async with fleet_tests.simulate() as user:
        quick_timer()
        await fleet_tests.open_fleet(user)
        await user.should_see("1 run on record", retries=50)
        accept, logs, every = (one(user, f"fleet-{m}") for m in ("accept-5", "dl-logs", "dl-every"))
        assert (accept.value, logs.value, every.value) == (True, "end", 300)
        fleet.answer.clear()
        try:
            for n, (takes, rule, seconds) in enumerate(((False, "off", 600), (True, "end", 300)), 1):
                accept.set_value(takes), logs.set_value(rule), every.set_value(seconds)
                user.find(marker="fleet-dl-every").trigger("blur")
                assert await wait_until(lambda: len(fleet.calls("set_instance")) == n
                                        and len(fleet.calls("set_download")) == 2 * n), fleet.log
        finally:
            fleet.answer.set()
        assert fleet.instances[0]["accept"] is True and fleet.saved == {"download": {"logs": "end"},
                                                                        "download_every": 300}
        looks = fleet.looks
        assert await wait_until(lambda: fleet.looks >= looks + 3)
        assert (accept.value, logs.value, every.value) == (True, "end", 300)
        assert len(fleet.calls("set_instance")) == 2 and len(fleet.calls("set_download")) == 4  # a draw saves nothing


@pytest.mark.anyio
async def test_a_save_that_failed_puts_the_saved_value_back(fleet_env, quick_timer):
    fleet = fleet_tests.Holder.fleet = SlowFleet([fleet_tests.inst(5)], [], root=fleet_env.tmp)
    fleet.answer.set()
    tried = []

    def refuse(*args, **kw):
        tried.append(args)
        raise RuntimeError("The disk is full.")

    fleet.set_instance = fleet.set_download = refuse
    async with fleet_tests.simulate() as user:
        quick_timer()
        await fleet_tests.open_fleet(user)
        await user.should_see("0 runs on record", retries=50)
        accept, logs = one(user, "fleet-accept-5"), one(user, "fleet-dl-logs")
        accept.set_value(False), logs.set_value("off")
        assert await wait_until(lambda: len(tried) == 2 and accept.value is True and logs.value == "end")
        accept.set_value(False), logs.set_value("off")  # and the same change can be tried again
        assert await wait_until(lambda: len(tried) == 4)


@pytest.mark.anyio
async def test_clicks_that_wait_for_a_look_share_the_next_one(fleet_env, monkeypatch):
    fleet = fleet_tests.Holder.fleet = SlowFleet([fleet_tests.inst(5)], [fleet_tests.rec(fleet_env)],
                                                  root=fleet_env.tmp)
    fleet.answer.set()
    async with fleet_tests.simulate() as user:
        real = ui.timer  # the page's timer looks once, when the page is up: every later look is a click's
        monkeypatch.setattr(sys.modules["rulzmusic.webui.fleet_page"].ui, "timer",
                            lambda interval, callback, **kw: real(1e6 if interval == 3.0 else interval, callback, **kw))
        await fleet_tests.open_fleet(user)
        await user.should_see("1 run on record", retries=50)
        assert fleet.looks == 1
        fleet.answer.clear()
        try:
            for n in range(1, 7):
                user.find(marker="fleet-queue-pause").click()
                assert await wait_until(lambda: len(fleet.calls("queue_edit")) == n)
            fleet.queue["paused"] = True
        finally:
            fleet.answer.set()
        await user.should_see("Nothing queued \u00b7 paused", retries=50)
        assert fleet.looks <= 4  # the first click's and the last one's, not one after the other for all six


@pytest.mark.anyio
async def test_a_look_that_ends_after_the_page_was_left_draws_nothing(fleet_env, quick_timer, caplog):
    fleet = fleet_tests.Holder.fleet = SlowFleet([fleet_tests.inst(5)], [fleet_tests.rec(fleet_env)],
                                                  root=fleet_env.tmp)
    async with fleet_tests.simulate() as user:
        quick_timer()
        try:
            await fleet_tests.open_fleet(user)
            assert await wait_until(lambda: fleet.looks == 1)
            box = one(user, "fleet-runs")
            one(user, "fleet-host").parent_slot.parent.clear()
        finally:
            fleet.answer.set()
        await asyncio.sleep(0.8)
        assert box is None or not list(box.descendants())
    assert not [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]


@pytest.mark.anyio
async def test_a_downloads_folder_that_is_gone_is_said(fleet_env, quick_timer):
    fleet = fleet_tests.Holder.fleet = fleet_tests.FakeFleet([], [fleet_tests.rec(fleet_env)], root=fleet_env.tmp)
    async with fleet_tests.simulate() as user:
        quick_timer()
        await fleet_tests.open_fleet(user)
        await user.should_see("1 run on record", retries=50)
        await user.should_not_see("Downloads folder not found")
        fleet.pulls_missing = lambda: Path("unplugged")
        await user.should_see("Downloads folder not found: unplugged", retries=100)
        fleet.pulls_missing = lambda: None
        await user.should_not_see("Downloads folder not found", retries=100)


def test_run_places_gives_what_the_single_questions_give(tmp_path, monkeypatch):
    roots = [tmp_path / "pulls", tmp_path / "output"]
    inside, outside = roots[0] / "5" / "a", tmp_path / "elsewhere" / "b"
    for folder in (inside, outside, roots[1]):
        folder.mkdir(parents=True)
    folders = [str(inside), str(inside / ".." / "a"), str(outside), str(roots[1]), str(roots[0] / "gone"), "", None]
    runs = [{"key": str(i), "folder": f} for i, f in enumerate(folders)] + [{"key": "none"}]
    got = fleet_page.run_places(runs, roots, {})
    assert list(got) == [f for f in folders if f]
    for folder, (shown, network) in got.items():
        assert shown == (fleet_page.fleet_folder({"folder": folder}, roots) or Path(folder)), folder
        assert network == fleet_page.is_network_path(folder), folder
    assert got[str(inside / ".." / "a")] == (inside.resolve(), False)

    asked, real = [], Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, *a, **k: (asked.append(self), real(self, *a, **k))[1])
    again = fleet_page.run_places(runs[1:], roots, got)
    assert asked == [] and again == {k: v for k, v in got.items() if k != str(inside)}  # (a run that is gone)
    fleet_page.run_places(runs + [{"key": "new", "folder": str(inside / "deep")}], roots, got)
    assert asked == [*roots, inside / "deep"]
    monkeypatch.setattr(fleet_page, "resolved_path", Path)  # (Windows would look for the server)
    assert fleet_page.run_places([{"folder": "//server/share/run"}], [], {})["//server/share/run"][1] is True
