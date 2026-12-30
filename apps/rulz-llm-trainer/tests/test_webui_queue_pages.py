"""The run queue on the pages: Add to queue and Start on the Train page, the Run queue card and Stop on the Monitor,
the hint beside Task scores. NiceGUI's user simulation; the runner is there but its thread is not started, so a test
says what it sees (`runner.view`). The queue itself is tested in test_webui_queue.py."""
import asyncio
import json
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

from rulzllm.webui import jobs, runconfig, state  # noqa: E402
from rulzllm.webui import train_queue as tq  # noqa: E402
from rulzllm.webui.queue_view import HELD_TEXT, queue_line  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):  # NiceGUI 3.18 leaves it unset in the simulation
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds=30.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


class App:
    """A fresh state with a queue, a runner that never ticks, and the fake trainer behind the jobs."""

    def __init__(self, tmp_path):
        self.tmp, self.folder = tmp_path, tmp_path / "app"
        self.folder.mkdir()
        self.data = tmp_path / "train.jsonl"
        self.data.write_text('{"messages": []}\n', encoding="utf-8")
        self.st = st = state.reset()
        st.gpu, st.gpu_loaded = None, True
        st.jobs = jobs.JobManager(folder=self.folder, cwd=tmp_path, command=self.command("wait"))
        st.taskscores = jobs.TaskScoresJob(folder=self.folder, cwd=tmp_path,
                                           command=lambda cfg, work_dir, **kw: [sys.executable, "-c", "pass"])
        jobs.link_jobs(st.jobs, st.fit, st.export)
        st.runner = tq.QueueRunner(st, st.queue)  # (app.main() starts its thread; here nothing does)
        self.root = st.output_root()
        st.form.update(name="run-a", model_path="Qwen/Qwen3-8B", sources=[{"path": str(self.data), "kind": "re"}])

    @staticmethod
    def command(mode):
        return lambda cfg, job_dir, resume=False: [sys.executable, FAKE, str(job_dir), mode,
                                                   "resume" if resume else "start"]

    def sees(self, **view):
        self.st.runner.view = {**self.st.runner.view, "owner": True, **view}

    def raw(self, name):
        form = {**self.st.form, "name": name, "output_root": str(self.root)}
        return runconfig.build(form, self.root / name, llama_cpp_dir=self.st.settings.effective_llama_cpp_dir()).raw

    def add(self, name):
        return self.st.queue.add(self.raw(name), name, self.root, self.tmp)

    def data_of_queue(self):
        return self.st.queue.peek()

    def names(self):
        return [e["name"] for e in self.data_of_queue()["entries"]]

    def entry(self, name):
        return next(e for e in self.data_of_queue()["entries"] if e["name"] == name)

    def paused_by(self):
        return (self.data_of_queue()["paused"] or {}).get("by")

    async def running(self, name="live"):
        """A training run of this app that goes on until Stop."""
        folder = self.root / name
        self.st.jobs.start(folder, "name: x\n")
        assert await wait_until(lambda: jobs.read_status(folder) is not None)
        return folder

    def stop_all(self):
        folder = self.st.jobs.current_job_dir()
        if folder is not None and self.st.jobs.is_running():
            jobs.request_stop(folder)
            end = time.time() + 30
            while self.st.jobs.is_running() and time.time() < end:
                time.sleep(0.05)


@pytest.fixture
def app(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("RULZLLM_APP_DIR", str(tmp_path / "app"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    caplog.set_level(logging.ERROR)
    a = App(tmp_path)
    yield a
    a.stop_all()
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


def click(user, mark):
    user.find(marker=mark).click()


def shown(user, mark):
    try:
        return user.find(marker=mark).elements
    except AssertionError:
        return set()


def text_of(user, mark):
    return next(iter(user.find(marker=mark).elements)).text


# --------------------------------------------------------------------------------------------------- the Train page

async def test_add_to_queue_takes_the_settings_and_moves_the_name_on(app):
    st = app.st
    async with simulate() as user:
        await user.open("/train")
        assert not shown(user, "queue-line")
        click(user, "add-to-queue")
        await user.should_see("Added run-a to the queue. The next run is named run-a-2.", retries=100)
        assert app.names() == ["run-a"] and st.form["name"] == "run-a-2"
        assert app.entry("run-a")["config"] == app.raw("run-a")  # what Start would have written
        assert not (app.root / "run-a").exists() and st.jobs.current_job_dir() is None
        await user.should_see("Queue: 1 run waiting.")
        await user.should_see("Open the Monitor")
        app.sees(waiting_for="Waiting for the training run x to end.")
        await user.should_see("Queue: 1 run waiting. Waiting for the training run x to end.", retries=30)
        # a queued name is taken although no folder exists, in any case
        st.form["name"] = "Run-A"
        await user.open("/train")
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see("A run named Run-A is in the queue already. Use another name, for example Run-A-2.")
        assert st.form["name"] == "Run-A-2" and st.jobs.current_job_dir() is None
        st.form["name"] = "run-a"
        await user.open("/train")
        click(user, "add-to-queue")
        await user.should_see("A run named run-a is in the queue already.")
        assert app.names() == ["run-a"]


async def test_adding_to_a_paused_queue_says_so(app):
    app.st.queue.pause()
    async with simulate() as user:
        await user.open("/train")
        click(user, "add-to-queue")
        await user.should_see("The queue is paused: press Continue on the Monitor page.", retries=100)
        await user.should_see("Queue: 1 run waiting. The queue is paused.")
        assert app.paused_by() == "user"


async def test_add_to_queue_is_there_while_a_run_trains(app):
    await app.running()
    async with simulate() as user:
        await user.open("/train")
        assert not next(iter(user.find(kind=ui.button, content="Start training").elements)).enabled
        assert next(iter(user.find(marker="add-to-queue").elements)).enabled
        click(user, "add-to-queue")
        await user.should_see("Added run-a to the queue.", retries=100)


async def test_add_to_queue_says_why_the_files_were_not_read(app, monkeypatch):
    def busy(*a, **k):
        raise tq.FilesBusy("train.jsonl is still being written.")

    monkeypatch.setattr(tq, "files_of", busy)
    async with simulate() as user:
        await user.open("/train")
        click(user, "add-to-queue")
        await user.should_see("train.jsonl is still being written.", retries=100)
        assert app.names() == [] and app.st.form["name"] == "run-a"
        button = next(iter(user.find(marker="add-to-queue").elements))
        assert button.enabled and button.text == "Add to queue"


@pytest.mark.parametrize("choice", ["Cancel", "Add to queue", "Start anyway"])
async def test_start_asks_while_task_scores_runs(app, monkeypatch, choice):
    monkeypatch.setattr(app.st.taskscores, "is_running", lambda: True)
    app.st.jobs.command = app.command("quick")
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see("Task scores is running")
        await user.should_see("You can add it to the queue instead.")
        assert app.st.jobs.current_job_dir() is None and app.names() == []
        app.st.form["rank"] = 3  # an edit made while the question is open does not slip in
        dialog_add = [b for b in user.find(kind=ui.button, content=choice).elements
                      if getattr(b, "text", "") == choice and "add-to-queue" not in b._markers]  # noqa: SLF001
        assert len(dialog_add) == 1
        from nicegui.testing.user_interaction import UserInteraction

        UserInteraction(user, set(dialog_add), None).click()
        if choice == "Start anyway":
            assert await wait_until(lambda: (app.root / "run-a" / "config.yaml").exists())
            assert "r: 3\n" not in (app.root / "run-a" / "config.yaml").read_text(encoding="utf-8")
            assert app.names() == []
        else:
            await asyncio.sleep(0.5)
            if choice == "Add to queue":
                assert await wait_until(lambda: app.names() == ["run-a"])
                assert app.entry("run-a")["config"]["lora"]["rank"] != 3
            else:
                assert app.names() == []
            assert not (app.root / "run-a").exists() and app.st.jobs.current_job_dir() is None


async def test_pages_without_a_runner_show_nothing_of_the_queue(app, monkeypatch):
    app.add("waiting-1")
    app.st.runner = None
    monkeypatch.setattr(app.st.taskscores, "is_running", lambda: True)
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Start training")
        assert not shown(user, "add-to-queue") and not shown(user, "queue-line")
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see("Task scores is running")
        await user.should_not_see("add it to the queue")
        await user.open("/monitor")
        await user.should_see("Earlier runs")
        assert not shown(user, "queue-card")
        # a queued name is still taken
        app.st.form["name"] = "waiting-1"
        await user.open("/train")
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see("A run named waiting-1 is in the queue already.")


def test_the_train_pages_line():
    def data(*states, paused=None):
        return {"entries": [{"state": s} for s in states], "paused": paused}

    view = {"waiting_for": "Waiting for the export to end."}
    assert queue_line(data(), view) == ""
    assert queue_line(data("waiting", "waiting"), view) == "Queue: 2 runs waiting. Waiting for the export to end."
    assert queue_line(data("running"), {"waiting_for": ""}) == "Queue: no run waiting."
    assert queue_line(data("held"), {"waiting_for": ""}) == "Queue: no run waiting, 1 held."
    assert queue_line(data("waiting", "held", paused={}), view) == \
        "Queue: 1 run waiting, 1 held. The queue is paused."


# ------------------------------------------------------------------------------------------------- the Monitor page

async def test_the_queue_card_is_hidden_while_there_is_nothing_to_show(app):
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Earlier runs")
        assert not shown(user, "queue-card")
        app.add("run-a")  # the page is open: the card comes by itself
        assert await wait_until(lambda: shown(user, "queue-card"))
        await user.should_see("Active: the next run starts when nothing else uses the cards.")


async def test_the_card_pauses_moves_removes_and_starts_anyway(app):
    a, b, c = (app.add(n) for n in ("a", "b", "c"))
    app.st.monitor_job = ""
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Qwen/Qwen3-8B")
        assert not shown(user, "queue-continue") and not shown(user, "queue-anyway") \
            and not shown(user, "queue-waiting")
        up, down = (next(iter(user.find(marker=f"q-{w}-{a['id']}").elements)) for w in ("up", "down"))
        assert not up.enabled and down.enabled and up._props["aria-label"] == "Move a up"  # noqa: SLF001
        click(user, f"q-up-{c['id']}")
        assert await wait_until(lambda: app.names() == ["a", "c", "b"])
        assert await wait_until(lambda: next(iter(shown(user, f"q-down-{b['id']}")), None) is not None
                                and not next(iter(shown(user, f"q-down-{b['id']}"))).enabled)
        click(user, f"q-down-{a['id']}")
        assert await wait_until(lambda: app.names() == ["c", "a", "b"])
        click(user, f"q-remove-{a['id']}")
        await user.should_see("Remove a from the queue?")
        click(user, "confirm-ok")
        assert await wait_until(lambda: app.names() == ["c", "b"])
        await user.should_see("Removed a from the queue.")
        click(user, "queue-pause")
        assert await wait_until(lambda: app.paused_by() == "user")
        await user.should_see("Paused. The run under way goes on; no other run starts.")
        app.sees(waiting_for="Waiting for the export to end.", next_id=c["id"])
        assert not shown(user, "queue-waiting")  # a paused queue waits for nothing
        click(user, "queue-continue")
        assert await wait_until(lambda: app.paused_by() is None)
        app.sees(waiting_for="Waiting for memory on GPU 0: 4.1 GiB free, about 13.5 GiB needed. Another program is "
                             "using it.", room=True, next_id=c["id"], looks_changed={b["id"]})
        await user.should_see("Waiting for memory on GPU 0", retries=30)
        await user.should_see("A data file looks changed.", retries=30)
        click(user, "queue-anyway")
        assert await wait_until(lambda: app.entry("c")["anyway"])
        await user.should_see("Starts without waiting for free memory.", retries=30)
        app.sees(waiting_for="Another copy of this app runs the queue.", room=False, owner=False)
        app.st.runner.view["owner"] = False
        app.st.queue.pause()
        await user.should_see("Another copy of this app runs the queue.", retries=30)


async def test_a_running_entry_has_no_buttons(app):
    a = app.add("a")
    assert app.st.queue.begin(a["id"])
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Starting")
        assert not shown(user, f"q-up-{a['id']}") and not shown(user, f"q-remove-{a['id']}")
        app.st.queue.started(a["id"], {"pid": 1, "started": 1.0, "create_time": 1.0})
        await user.should_see("Running", retries=30)


async def test_held_rows_say_why_and_offer_the_way_on(app):
    changed, missing, taken, unclear, config = (app.add(n) for n in ("changed", "missing", "taken", "unclear", "cfg"))
    q = app.st.queue
    q.hold(changed["id"], "files_changed", "A data file changed since you queued this run: train.jsonl.")
    q.hold(missing["id"], "files_missing", "train.jsonl is not there.")
    (app.root / "taken").mkdir(parents=True)
    (app.root / "taken" / "config.yaml").write_text("x: 1\n", encoding="utf-8")
    (app.root / "taken-2").mkdir()  # taken as well: the next free one is offered
    (app.root / "taken-2" / "config.yaml").write_text("x: 1\n", encoding="utf-8")
    q.hold(taken["id"], "name_taken", "The folder taken already holds a run.")
    q.hold(unclear["id"], "unclear", tq.UNCLEAR_TEXT)
    q.hold(config["id"], "config", "The settings are not accepted: <b>no</b>")
    app.data.write_text('{"messages": [1]}\n', encoding="utf-8")
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see(HELD_TEXT)
        for text in ("A data file changed since you queued this run: train.jsonl.", "train.jsonl is not there.",
                     "The folder taken already holds a run.", tq.UNCLEAR_TEXT,
                     "The settings are not accepted: <b>no</b>", "Rename to taken-3", "Rename to unclear-2"):
            await user.should_see(text)
        for mark in (f"q-accept-{changed['id']}", f"q-check-{missing['id']}", f"q-folder-{unclear['id']}"):
            assert shown(user, mark), mark
        for e in (changed, missing, taken, unclear, config):
            assert shown(user, f"q-remove-{e['id']}")
        for w in ("accept", "check", "rename", "folder"):
            assert not shown(user, f"q-{w}-{config['id']}")

        before = app.entry("changed")["files"]
        click(user, f"q-accept-{changed['id']}")
        assert await wait_until(lambda: app.entry("changed")["state"] == "waiting")
        assert app.entry("changed")["files"] != before
        click(user, f"q-check-{missing['id']}")
        assert await wait_until(lambda: app.entry("missing")["state"] == "waiting")
        click(user, f"q-rename-{taken['id']}")
        assert await wait_until(lambda: "taken-3" in app.names())
        assert app.entry("taken-3")["state"] == "waiting"
        await user.should_see("Renamed to taken-3.")
        click(user, f"q-remove-{config['id']}")
        await user.should_see("Remove cfg from the queue?")
        click(user, "confirm-ok")
        assert await wait_until(lambda: "cfg" not in app.names())


async def test_a_refused_change_is_shown_and_the_offer_made_again(app):
    taken = app.add("taken")
    (app.root / "taken").mkdir(parents=True)  # why it is held
    (app.root / "taken" / "config.yaml").write_text("x: 1\n", encoding="utf-8")
    app.st.queue.hold(taken["id"], "name_taken", "The folder taken already holds a run.")
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Rename to taken-2")
        (app.root / "taken-2").mkdir()  # someone was faster
        (app.root / "taken-2" / "config.yaml").write_text("x: 1\n", encoding="utf-8")
        click(user, f"q-rename-{taken['id']}")
        await user.should_see("The name taken-2 is already used. The next free name is taken-3.", retries=30)
        await user.should_see("Rename to taken-3")
        assert app.names() == ["taken"]


@pytest.mark.parametrize("by, says", [
    ("restart", "Paused because the app was restarted. Press Continue to go on."),
    ("stop", "Paused because you stopped run-z."),
    ("killed", "Paused because run-z ended without a message (closed from outside, or a crash)."),
    ("failures", "Paused: three runs in a row failed. Look at them before you continue."),
    ("error", "Paused: run-z could not be started: a run"),
])
async def test_each_pause_says_its_reason(app, by, says):
    app.add("a")
    app.st.queue.pause(by, name="run-z")
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see(says.removesuffix("a run"))
        assert shown(user, "queue-continue") and not shown(user, "queue-pause")


async def test_a_damaged_queue_file_is_named(app):
    app.st.queue.path.write_text("{half", encoding="utf-8")
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("The queue file is damaged.")
        assert not shown(user, "queue-continue")  # until the runner has put it aside
        app.st.queue.repair()
        await user.should_see("The queue file was damaged. It was kept as", retries=30)
        click(user, "queue-continue")
        assert await wait_until(lambda: app.paused_by() is None)


async def test_finished_runs_are_listed_and_open_on_the_monitor(app):
    ids = {}
    for name, result, text in (("good", "done", ""), ("bad", "failed", "CUDA out of memory"), ("gone", "killed", "")):
        ids[name] = app.add(name)["id"]
        assert app.st.queue.begin(ids[name])
        app.st.queue.finish(ids[name], result, text)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Nothing is waiting.")
        await user.should_see("Finished from the queue: 1 done, 1 failed, 1 interrupted")
        assert not shown(user, "queue-pause") and not shown(user, "queue-continue")
        next(iter(user.find(kind=ui.expansion).elements)).set_value(True)
        for text in ("Done", "Failed", "Interrupted", "CUDA out of memory"):
            await user.should_see(text)
        click(user, f"q-open-{ids['bad']}")
        assert await wait_until(lambda: app.st.monitor_job == str(app.root / "bad"))


# ------------------------------------------------------------------------------------------------- Stop and Resume

async def stop_on_the_monitor(app, user):
    app.st.monitor_job = ""
    await user.open("/monitor")
    user.find(kind=ui.button, content="Stop").click()


def has_stop(folder):
    return (folder / "STOP").exists()


@pytest.mark.parametrize("choice", ["Stop and pause the queue", "Stop, then start the next run", "Cancel"])
async def test_stop_asks_what_the_queue_does(app, choice):
    folder = await app.running()
    app.add("a")
    app.add("b")
    async with simulate() as user:
        await stop_on_the_monitor(app, user)
        await user.should_see("Stop this run?")
        await user.should_see("2 runs are waiting in the queue.")
        for label in ("Cancel", "Stop and pause the queue", "Stop, then start the next run"):
            user.find(kind=ui.button, content=label)
        assert not has_stop(folder) and app.paused_by() is None
        user.find(kind=ui.button, content=choice).click()
        if choice == "Cancel":
            await asyncio.sleep(0.5)
            assert not has_stop(folder) and app.paused_by() is None and app.st.jobs.is_running()
            return
        assert await wait_until(lambda: has_stop(folder))
        data = app.data_of_queue()
        if choice == "Stop and pause the queue":
            assert app.paused_by() == "stop" and data["go_on"] is None
            assert data["paused"]["text"] == "Paused because you stopped live."
        else:
            assert data["paused"] is None and data["go_on"] == str(folder)


@pytest.mark.parametrize("queue", ["empty", "paused", "held only"])
async def test_stop_asks_nothing_when_nothing_would_start(app, queue):
    folder = await app.running()
    if queue == "paused":
        app.add("a")
        app.st.queue.pause()
    elif queue == "held only":
        app.st.queue.hold(app.add("a")["id"], "config", "no")
    async with simulate() as user:
        await stop_on_the_monitor(app, user)
        assert await wait_until(lambda: has_stop(folder))
        await user.should_not_see("Stop this run?")


@pytest.mark.parametrize("choice", ["Stop and pause the queue", "Stop, then start the next run"])
async def test_a_run_that_ended_during_the_question_takes_no_other_with_it(app, choice):
    folder = await app.running()
    app.add("a")
    async with simulate() as user:
        await stop_on_the_monitor(app, user)
        await user.should_see("1 run is waiting in the queue.")
        jobs.request_stop(folder)
        assert await wait_until(lambda: not app.st.jobs.is_running())
        later = await app.running("next-one")
        user.find(kind=ui.button, content=choice).click()
        await user.should_see("live had already ended.", retries=30)
        assert not has_stop(later) and app.st.jobs.is_running()
        assert app.paused_by() == ("stop" if choice == "Stop and pause the queue" else None)
        assert app.data_of_queue()["go_on"] is None


async def test_resume_asks_while_task_scores_runs(app, monkeypatch):
    folder = app.root / "old"
    (folder / "checkpoints" / "step-10").mkdir(parents=True)
    (folder / "checkpoints" / "step-10" / "trainer_state.json").write_text("{}", encoding="utf-8")
    (folder / "config.yaml").write_text("name: x\n", encoding="utf-8")
    (folder / "status.json").write_text(json.dumps({"state": "stopped", "step": 10, "steps": 20}), encoding="utf-8")
    app.st.monitor_job = str(folder)
    monkeypatch.setattr(app.st.taskscores, "is_running", lambda: True)
    async with simulate() as user:
        await user.open("/monitor")
        user.find(kind=ui.button, content="Resume").click()
        await user.should_see("Task scores is running")
        user.find(kind=ui.button, content="Cancel").click()
        await asyncio.sleep(0.5)
        assert app.st.jobs.current_job_dir() is None
        await user.open("/monitor")  # (a new page: the closed question of the old one is still found by its words)
        user.find(kind=ui.button, content="Resume").click()
        await user.should_see("Resume anyway")
        user.find(kind=ui.button, content="Resume anyway").click()
        assert await wait_until(lambda: app.st.jobs.current_job_dir() == folder)


# --------------------------------------------------------------------------------------------------- Task scores

async def test_task_scores_says_that_the_queue_waits(app, monkeypatch):
    from rulzllm.webui import taskscores_page

    monkeypatch.setattr(taskscores_page, "probe_suite",
                        lambda: {"ok": False, "error": "LLM Suite is not running.", "models": [], "sets": []})
    running = [False]
    monkeypatch.setattr(app.st.taskscores, "is_running", lambda: running[0])
    app.add("a")
    async with simulate() as user:
        await user.open("/compare")
        assert not shown(user, "ts-queue-hint")
        running[0] = True
        assert await wait_until(lambda: shown(user, "ts-queue-hint"))
        app.st.queue.pause()  # a paused queue waits for more than Task scores
        assert await wait_until(lambda: not shown(user, "ts-queue-hint"))
