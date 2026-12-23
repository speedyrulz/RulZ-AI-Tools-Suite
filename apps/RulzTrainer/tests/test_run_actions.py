"""The classic Previous Runs actions as the person sees them: Open in Train tab, Queue again (this PC) and Continue on
this PC (phase 3 release 2, stage 3c). Written on the code before their logic moved into module-level functions the new
UI's routes share, and run unchanged after it: every notice and refusal text, the order of the checks, what reaches the
form (Form.load_with_undo), the Undo card, and the queue entries made.

The History tab's buttons are closures of build_history_tab; each is rebuilt here from its code object with the cells
it names (closure()), so the page's own function runs without a page. `ui` is a recording fake. tmp_path only, CPU
only: nothing starts (Popen is faked by test_app_train_start's `machine`)."""
import asyncio
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from test_app_train_start import machine  # noqa: E402,F401  (the fixture)


# ---------------------------------------------------------------- a recording ui


class El:
    def __init__(self, fake, kind, args, kw):
        self.fake, self.kind, self.args, self.kw = fake, kind, args, kw
        self.value = kw.get("value")
        self.text = args[0] if args and isinstance(args[0], str) else ""
        self.cls = ""
        self.is_deleted = False
        self.opened = False

    def props(self, *a, **k):
        return self

    def classes(self, text="", *a, **k):
        self.cls += " " + str(text)
        return self

    def tooltip(self, *a, **k):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def open(self):
        self.opened = True

    def close(self):
        self.opened = False

    def delete(self):
        self.is_deleted = True

    def submit(self, value):
        self.fake.submitted = value

    def __await__(self):  # a dialog: the person's answer
        async def answer():
            return self.fake.answer(self.fake)

        return answer().__await__()


class FakeUI:
    def __init__(self):
        self.notices: list[tuple[str, dict]] = []
        self.elements: list[El] = []
        self.answer = lambda fake: None
        self.submitted = None

    def notify(self, message, **kw):
        self.notices.append((message, kw))

    def __getattr__(self, kind):
        def make(*args, **kw):
            el = El(self, kind, args, kw)
            self.elements.append(el)
            return el

        return make

    def of(self, kind) -> list[El]:
        return [e for e in self.elements if e.kind == kind]

    def find_button(self, label):
        return next(e for e in self.of("button") if e.text == label)

    def labels(self) -> list[El]:
        return self.of("label")


@pytest.fixture
def fake(monkeypatch, machine):  # noqa: F811
    f = FakeUI()
    monkeypatch.setattr(webui, "ui", f)
    monkeypatch.setattr(webui, "VAST_INSTANCE", None)

    def no_fleet():
        raise RuntimeError("no fleet here")

    monkeypatch.setattr(webui, "fleet", no_fleet)
    f.tmp = machine["tmp"]
    f.machine = machine
    return f


def closure(name: str, **cells):
    """build_history_tab's nested function `name`, made from its code object with these values for the names it
    closes over (every one must be given)."""
    code = next(c for c in webui.build_history_tab.__code__.co_consts
                if isinstance(c, types.CodeType) and c.co_name == name)
    missing = [v for v in code.co_freevars if v not in cells]
    assert not missing, f"{name} closes over {missing}: give them"
    return types.FunctionType(code, webui.__dict__, name, None,
                              tuple(types.CellType(cells[v]) for v in code.co_freevars))


class FakeForm:
    def __init__(self, fail: Exception | None = None):
        self.loaded: list[TrainConfig] = []
        self.put_backs = 0
        self.fail = fail

    def load_with_undo(self, cfg):
        if self.fail is not None:
            raise self.fail
        self.loaded.append(cfg)

        def put_back():
            self.put_backs += 1

        return put_back


def full(tmp, job="alice", **kw) -> dict:
    return TrainConfig(**{"job_name": job, "output_dir": str(tmp / "output"), "seed": 42, **kw}).to_dict()


def record(tmp, rid="alice-1", job="alice", label="Alice", config_all=None, config=None, **kw) -> dict:
    rec = {"id": rid, "job": job, "label": label, "job_dir": str(tmp / "gone" / rid), "started": 1000.0,
           "identity": {}, "probes": {}, "config": config if config is not None else {"job_name": job}}
    if config_all is not False:
        rec["config_all"] = config_all if config_all is not None else full(tmp, job)
    rec.update(kw)
    return rec


def earlier_output(tmp, job="alice"):
    d = tmp / "output" / job
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{job}.safetensors").write_bytes(b"x")


# ---------------------------------------------------------------- Open in Train tab


def open_in_train(fake, picked, form=None, goto=None, runs=None):
    gone = []
    fn = closure("open_in_train", f=form, goto=goto if goto is not None else gone.append,
                 selected_runs=lambda: list(picked), state={"runs": runs if runs is not None else list(picked)})
    fn()
    return gone


def test_open_needs_one_ticked_run_and_the_train_tab(fake):
    form = FakeForm()
    rec = record(fake.tmp)
    for picked, f, goto in (([], form, None), ([rec, rec], form, None), ([rec], None, None)):
        fake.notices.clear()
        fn = closure("open_in_train", f=f, goto=goto if goto is not None else (lambda _: None),
                     selected_runs=lambda p=picked: p, state={"runs": picked})
        fn()
        assert fake.notices == [("Tick one run to open its settings in the Train tab.", {"type": "warning"})]
    fake.notices.clear()
    closure("open_in_train", f=form, goto=None, selected_runs=lambda: [rec], state={"runs": [rec]})()
    assert fake.notices == [("Tick one run to open its settings in the Train tab.", {"type": "warning"})]
    assert form.loaded == []


def test_open_a_run_without_settings(fake):
    form = FakeForm()
    rec = record(fake.tmp, config_all=False, config={})
    gone = open_in_train(fake, [rec], form)
    assert fake.notices == [("This run has no settings on record.", {"type": "warning"})]
    assert form.loaded == [] and gone == []


def test_open_takes_a_free_job_name_and_offers_undo(fake):
    earlier_output(fake.tmp)
    form = FakeForm()
    rec = record(fake.tmp)
    gone = open_in_train(fake, [rec], form)
    assert gone == ["Train"] and fake.notices == []
    [cfg] = form.loaded
    assert cfg.job_name == "alice_001" and cfg.seed == 42
    [card] = [e for e in fake.labels() if e.text.startswith("Opened")]
    assert card.text == "Opened Alice in the Train tab as 'alice_001'."
    assert "rz-warn" not in card.cls
    assert fake.of("dialog")[0].opened and fake.of("timer")[0].args[0] == 30.0
    fake.find_button("Undo").kw["on_click"]()
    assert form.put_backs == 1 and fake.notices == [("The Train tab is back as it was.", {"type": "info"})]
    assert fake.of("dialog")[0].is_deleted
    fake.find_button("Dismiss").kw["on_click"]()  # (once deleted, nothing more)


def test_open_a_name_waiting_in_the_queue_is_skipped(fake):
    webui.QUEUE.add(full(fake.tmp), label="x")
    form = FakeForm()
    open_in_train(fake, [record(fake.tmp)], form)
    assert form.loaded[0].job_name == "alice_001"


def test_open_a_partial_record_with_an_option_this_version_lacks(fake):
    form = FakeForm()
    rec = record(fake.tmp, config_all=False, config={"job_name": "alice", "seed": 3, "gone_option": 1})
    open_in_train(fake, [rec], form)
    n = len(webui.train_config_keys()) - 2  # (job_name and seed recorded)
    [card] = [e for e in fake.labels() if e.text.startswith("Opened")]
    assert card.text == (f"Opened Alice in the Train tab as 'alice'. This run did not record {n} settings (the model "
                         "and dataset paths among them); they were left at their defaults, so check them before you "
                         "start. Ignored settings this version no longer has: gone_option.")
    assert "rz-warn" in card.cls and form.loaded[0].seed == 3


def test_open_a_vast_runs_network_output_and_state_are_left_out(fake):
    form = FakeForm()
    cfg = full(fake.tmp, output_dir="\\\\host\\share\\out", resume_state="//host/s/state_000010")
    rec = record(fake.tmp, config_all=cfg, source={"kind": "vast", "key": "k1"})
    open_in_train(fake, [rec], form)
    [loaded] = form.loaded
    assert loaded.output_dir == TrainConfig.output_dir and loaded.resume_state == ""
    [card] = [e for e in fake.labels() if e.text.startswith("Opened")]
    assert card.text == ("Opened Alice in the Train tab as 'alice'. Left out a network path the record names (not "
                         "looked at on this computer): output_dir (\\\\host\\share\\out), resume_state "
                         "(//host/s/state_000010); pick the folder again if the run needs it.")
    assert "rz-warn" in card.cls


def test_open_a_local_runs_network_output_is_kept(fake):
    form = FakeForm()
    rec = record(fake.tmp, config_all=full(fake.tmp, output_dir="\\\\host\\share\\out"))
    open_in_train(fake, [rec], form)
    assert form.loaded[0].output_dir == "\\\\host\\share\\out"


@pytest.mark.parametrize("cfg_kw, text", [
    ({"job_name": "a/b"}, "Could not open the settings: 'a/b' is not a job name a run can use (no folders, drives or "
                          "network paths): rename it on the Train tab"),
    ({"dataset_dir": "\\\\host\\share\\photos"},
     "Could not open the settings: its settings name a network path (dataset_dir (\\\\host\\share\\photos)), which "
     "this computer never looks up for a vast.ai run's record: open your own run's settings, or pick the file on the "
     "Train tab"),
])
def test_open_a_vast_record_refusals(fake, cfg_kw, text):
    if "dataset_dir" in cfg_kw and "dataset_dir" not in webui.HF_RUN_PATH_KEYS + webui.RECORD_FOLDER_KEYS:
        cfg_kw = {"datasets": [{"path": "\\\\host\\share\\photos"}]}
        text = text.replace("dataset_dir (", "datasets[0].path (")
    form = FakeForm()
    rec = record(fake.tmp, config_all={**full(fake.tmp), **cfg_kw}, source={"kind": "vast", "key": "k1"})
    gone = open_in_train(fake, [rec], form)
    assert fake.notices == [(text, {"type": "negative", "multi_line": True})]
    assert form.loaded == [] and gone == []


def test_open_settings_that_cannot_be_read_or_loaded(fake, monkeypatch):
    form = FakeForm()
    rec = record(fake.tmp)

    def broken(data):
        raise ValueError("not readable")

    monkeypatch.setattr(webui, "config_from_dict", broken)
    open_in_train(fake, [rec], form)
    assert fake.notices == [("Could not open the settings: not readable", {"type": "negative", "multi_line": True})]
    monkeypatch.undo()
    monkeypatch.setattr(webui, "ui", fake)
    fake.notices.clear()
    failing = FakeForm(fail=RuntimeError("the form refused it"))
    gone = open_in_train(fake, [rec], failing)
    assert fake.notices == [("Could not open the settings: the form refused it",
                             {"type": "negative", "multi_line": True})]
    assert gone == []


def test_open_reads_record_config_from_the_module(fake, monkeypatch):
    """(tests/golden/wizard_loads.py replaces webui.record_config: the button looks it up when clicked)"""
    form = FakeForm()
    monkeypatch.setattr(webui, "record_config", lambda rec, runs: (full(fake.tmp, "other", seed=7), []))
    open_in_train(fake, [record(fake.tmp)], form)
    assert form.loaded[0].job_name == "other" and form.loaded[0].seed == 7


# ---------------------------------------------------------------- Queue again (this PC)


def queue_again(fake, picked, seeds="", experiment="", runs=None, answer=True):
    fake.answer = (lambda f: (seeds, "pc", experiment)) if answer else (lambda f: None)
    fn = closure("queue_again", selected_runs=lambda: list(picked),
                 state={"runs": runs if runs is not None else list(picked)})
    asyncio.run(fn())


def waiting():
    return [(e["job"], e["config"].get("seed"), e["config"].get("experiment"), e["config"].get("experiment_arm"))
            for e in webui.QUEUE.snapshot()["waiting"]]


def test_queue_again_needs_ticked_runs_and_a_seed_list(fake):
    queue_again(fake, [])
    assert fake.notices == [("Tick the runs to queue again.", {"type": "warning"})]
    fake.notices.clear()
    queue_again(fake, [record(fake.tmp)], answer=False)
    assert fake.notices == [] and waiting() == []
    queue_again(fake, [record(fake.tmp)], seeds="abc")
    assert fake.notices == [("'abc' is not a seed list: use 1-4, 1, 3, 7 or +1, or leave it empty.",
                             {"type": "warning"})]
    assert waiting() == []
    # no radio without a fleet
    assert fake.of("radio") == []


def test_queue_again_the_same_seed_keeps_the_name_or_the_next_free_one(fake):
    queue_again(fake, [record(fake.tmp)])
    assert fake.notices[-1] == ("Queued 1 run in the queue.", {"type": "positive", "multi_line": True,
                                                                "timeout": 5000})
    queue_again(fake, [record(fake.tmp)])
    assert [w[0] for w in waiting()] == ["alice", "alice_001"]
    earlier_output(fake.tmp, "bob")
    queue_again(fake, [record(fake.tmp, "bob-1", "bob", "Bob", config_all=full(fake.tmp, "bob"))])
    assert [w[0] for w in waiting()] == ["alice", "alice_001", "bob_001"]


def test_queue_again_seeds_and_an_experiment_make_arms(fake):
    a = record(fake.tmp)
    b = record(fake.tmp, "bob-1", "bob", "Bob", config_all=full(fake.tmp, "bob", learning_rate=2e-4))
    queue_again(fake, [a, b], seeds="1-2", experiment=" exp ")
    assert waiting() == [("alice_s1", 1, "exp", "Alice"), ("alice_s2", 2, "exp", "Alice"),
                         ("bob_s1", 1, "exp", "Bob"), ("bob_s2", 2, "exp", "Bob")]
    assert fake.notices[-1][0] == "Queued 4 runs in the queue."
    queue_again(fake, [a], seeds="+1")
    assert waiting()[-1] == ("alice_s43", 43, "", "")


def test_queue_again_two_runs_with_one_arm_name_and_other_settings(fake):
    tagged = full(fake.tmp, experiment="old", experiment_arm="arm")
    a = record(fake.tmp, config_all=tagged)
    b = record(fake.tmp, "bob-1", "bob", "Bob", config_all={**tagged, "job_name": "bob", "learning_rate": 5e-4})
    queue_again(fake, [a, b], experiment="new")
    assert [(w[0], w[3]) for w in waiting()] == [("alice", "arm"), ("bob", "arm (2)")]
    queue_again(fake, [a])  # no name typed: not an experiment, though the run was one
    assert waiting()[-1][2:] == ("", "")


def test_queue_again_refusals_and_the_summary(fake):
    partial = record(fake.tmp, "p-1", "part", "Part", config_all=False, config={"job_name": "part"})
    bad = record(fake.tmp, "v-1", "a/b", "Vast", config_all=full(fake.tmp, "a/b"), source={"kind": "vast"})
    share = record(fake.tmp, "v-2", "far", "Far", config_all=full(fake.tmp, "far", sample_lora="//host/s/x.safetensors"),
                   source={"kind": "vast"})
    race = record(fake.tmp, "r-1", "race", "Race", config_all=full(fake.tmp, "race", race=True, race_configs=[]))
    good = record(fake.tmp)
    queue_again(fake, [partial, bad, share, race, good])
    assert waiting() == [("alice", 42, "", "")]
    text, kw = fake.notices[-1]
    assert kw == {"type": "warning", "multi_line": True, "timeout": 12000}
    head = "Queued 1 run in the queue. 4 not queued: "
    assert text.startswith(head)
    parts = text[len(head):]
    assert parts.startswith("Part: only some of its settings were recorded, so it cannot be run again as it was. "
                            "Vast (a/b): 'a/b' is not a job name a run can use (no folders, drives or network paths): "
                            "rename it on the Train tab Far (far): its settings name a network path (sample_lora "
                            "(//host/s/x.safetensors)), which a vast.ai run queued again here never reads or writes: "
                            "pick the files on the Train tab and queue from there Race (race): ")
    assert "A setting is invalid" not in parts  # (validated_config's own text, without Start's prefix)


def test_queue_again_a_name_taken_between_the_free_name_and_the_add(fake, monkeypatch):
    """The free name is worked out before the queue's locks; the add's own check (queue_add_result) has the last
    word: since 4.140.0 it gives the run the next free name (it refused the run until then)."""
    real = webui.free_job_name

    def racing(name, busy, out, resume=""):
        free = real(name, busy, out, resume)
        webui.QUEUE.add(full(fake.tmp, free), label="someone else")
        return free

    monkeypatch.setattr(webui, "free_job_name", racing)
    queue_again(fake, [record(fake.tmp)])
    assert fake.notices[-1][0] == "Queued 1 run in the queue."
    assert [(w[0], w[1]) for w in waiting()] == [("alice", 42), ("alice_001", 42)]  # (someone else's, then this one)


# ---------------------------------------------------------------- Queue again (the Fleet)


class FleetQueue:
    """rulz_fleet.Fleet's read() as Queue again's Fleet branch reads it: one instance, a job waiting, a job active."""

    def read(self):
        return {"instances": [{"id": 7}], "queue": {"waiting": [{"job": "bob"}], "active": [{"job": "carl"}]}}


def queue_again_fleet(fake, monkeypatch, picked, seeds="", experiment=""):
    """The Fleet branch of the closure, fleet_again_flow stubbed: what reaches it [(job, seed, experiment, arm)].
    Its job "said" stands for the person saying no to the uploads, "boom" for a refusal it raises."""
    fl = FleetQueue()
    monkeypatch.setattr(webui, "fleet", lambda: fl)
    reached = []

    async def flow(fleet_, job, config, confirm, io):
        assert fleet_ is fl and confirm is webui.confirm_fleet_uploads and io is webui.run.io_bound
        assert config["job_name"] == job
        reached.append((job, config.get("seed"), config.get("experiment"), config.get("experiment_arm")))
        if job == "said":
            return False
        if job == "boom":
            raise RuntimeError("instance 7: the dataset folder is not there")
        return True

    monkeypatch.setattr(webui, "fleet_again_flow", flow)
    fake.answer = lambda f: (seeds, "fleet", experiment)
    asyncio.run(closure("queue_again", selected_runs=lambda: list(picked), state={"runs": list(picked)})())
    return reached


def test_queue_again_on_the_fleet_seeds_experiment_and_busy_names(fake, monkeypatch):
    vast = record(fake.tmp, source={"kind": "vast", "key": "7-alice-1"})
    bob = record(fake.tmp, "bob-1", "bob", "Bob", config_all=full(fake.tmp, "bob", learning_rate=2e-4))
    reached = queue_again_fleet(fake, monkeypatch, [vast, bob], "1-2", " exp ")
    assert fake.of("radio")[0].value == "fleet"  # (a vast.ai run ticked: the Fleet is offered first)
    assert reached == [("alice_s1", 1, "exp", "Alice"), ("alice_s2", 2, "exp", "Alice"),
                       ("bob_s1", 1, "exp", "Bob"), ("bob_s2", 2, "exp", "Bob")]
    assert fake.notices[-1] == ("Queued 4 runs in the Fleet queue.", {"type": "positive", "multi_line": True,
                                                                     "timeout": 5000})
    reached = queue_again_fleet(fake, monkeypatch, [bob, bob])
    assert fake.of("radio")[-1].value == "pc"  # (no vast.ai run ticked)
    assert reached == [("bob_001", 42, "", ""), ("bob_002", 42, "", "")]  # ("bob" waits in the Fleet queue; the batch's
    assert waiting() == []  # own adds are busy too) (nothing on this PC's queue)
    reached = queue_again_fleet(fake, monkeypatch, [record(fake.tmp, "c-1", "carl", "Carl",
                                                           config_all=full(fake.tmp, "carl"))])
    assert reached == [("carl_001", 42, "", "")]  # ("carl" is active on the Fleet)


def test_queue_again_on_the_fleet_refusals_and_the_summary(fake, monkeypatch):
    partial = record(fake.tmp, "p-1", "part", "Part", config_all=False, config={"job_name": "part"})
    bad = record(fake.tmp, "v-1", "a/b", "Vast", config_all=full(fake.tmp, "a/b"), source={"kind": "vast"})
    share = record(fake.tmp, "v-2", "far", "Far", config_all=full(fake.tmp, "far", sample_lora="//host/s/x.safetensors"),
                   source={"kind": "vast"})
    said = record(fake.tmp, "s-1", "said", "Said", config_all=full(fake.tmp, "said"))
    boom = record(fake.tmp, "b-1", "boom", "Boom", config_all=full(fake.tmp, "boom"))
    reached = queue_again_fleet(fake, monkeypatch, [partial, bad, share, said, boom])
    # a network path in a vast.ai run's settings is not refused here on the Fleet (the instance reads them, and
    # fl.plan refuses a path of this computer): the run reaches fleet_again_flow; a job name that is a path does not
    assert [r[0] for r in reached] == ["far", "said", "boom"]
    text, kw = fake.notices[-1]
    assert kw == {"type": "warning", "multi_line": True, "timeout": 12000}
    assert text == (
        "Queued 1 run in the Fleet queue. 4 not queued: Part: only some of its settings were recorded, so it cannot "
        "be run again as it was. Vast (a/b): 'a/b' is not a job name a run can use (no folders, drives or network "
        "paths): rename it on the Train tab Said (said): not queued: its uploads from this computer were not confirmed "
        "Boom (boom): instance 7: the dataset folder is not there")
    assert waiting() == []


# ---------------------------------------------------------------- Continue on this PC


def pulled_state(tmp, step=20, complete=True) -> Path:
    folder = tmp / "pulls" / "alice" / f"state_{step:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    if complete:
        (folder / "train_state.pt").write_bytes(b"s")
        (folder / "lora.safetensors").write_bytes(b"l")
    return folder


def fleet_record(tmp, **kw) -> dict:
    state = pulled_state(tmp)
    return {"key": "7-alice-1", "job": "alice", "instance": 7, "config": full(tmp),
            "states_pulled": [{"path": str(state), "step": 20}], **kw}


def test_continue_fills_the_form_with_the_state_and_the_name(fake):
    earlier_output(fake.tmp)  # (the name is kept: the run carries on)
    form, gone = FakeForm(), []
    rec = fleet_record(fake.tmp, config={**full(fake.tmp), "gone_option": 1})
    webui.continue_on_this_pc(rec, form, gone.append)
    assert gone == ["Train"] and fake.notices == []
    [cfg] = form.loaded
    assert cfg.job_name == "alice" and cfg.resume_state == rec["states_pulled"][-1]["path"]
    [card] = [e for e in fake.labels() if e.text.startswith("Filled")]
    assert card.text == ("Filled the Train tab with alice from the downloaded training state. Model and dataset paths "
                         "are this PC's; check them. Training has not started. Ignored settings this version no "
                         "longer has: gone_option.")
    assert "rz-warn" in card.cls
    fake.find_button("Undo").kw["on_click"]()
    assert form.put_backs == 1 and fake.notices == [("The Train tab is back as it was.", {"type": "info"})]


def test_continue_uses_the_config_this_pc_sent(fake, monkeypatch):
    form = FakeForm()
    sent = {"job": "alice", "config_in": {**full(fake.tmp, "sent"), "seed": 5}}
    monkeypatch.setattr(webui, "send_entry_for_job", lambda job: sent if job == "alice" else None)
    webui.continue_on_this_pc(fleet_record(fake.tmp), form, lambda _: None)
    assert form.loaded[0].job_name == "alice" and form.loaded[0].seed == 5


def test_continue_refusals_in_order(fake, monkeypatch):
    form = FakeForm()
    rec = fleet_record(fake.tmp)
    gone_state = dict(rec, states_pulled=[{"path": str(fake.tmp / "nowhere")}])
    webui.continue_on_this_pc(gone_state, None, None)  # (the state first, then the Train tab)
    assert fake.notices[-1] == (f"The downloaded training state is gone or incomplete: {fake.tmp / 'nowhere'}",
                                {"type": "warning"})
    webui.continue_on_this_pc(dict(rec, states_pulled=[]), form, None)
    assert fake.notices[-1] == ("The downloaded training state is gone or incomplete: ", {"type": "warning"})
    webui.continue_on_this_pc(rec, None, lambda _: None)
    assert fake.notices[-1] == ("The Train tab is not available from here.", {"type": "warning"})
    webui.continue_on_this_pc(rec, form, None)
    assert fake.notices[-1] == ("The Train tab is not available from here.", {"type": "warning"})
    monkeypatch.setattr(webui, "continue_pc_config", lambda record, send: {})
    webui.continue_on_this_pc(rec, form, lambda _: None)
    assert fake.notices[-1] == ("This run has no settings on record.", {"type": "warning"})
    monkeypatch.undo()
    monkeypatch.setattr(webui, "ui", fake)
    far = dict(rec, config={**full(fake.tmp), "sample_lora": "//host/s/x.safetensors"})
    webui.continue_on_this_pc(far, form, lambda _: None)
    assert fake.notices[-1] == (
        "Could not open the settings: they name a network path (sample_lora (//host/s/x.safetensors)), which this "
        "computer never looks up for a vast.ai run's record: pick the files on the Train tab and continue from there",
        {"type": "negative", "multi_line": True})

    def broken(data):
        raise ValueError("not readable")

    monkeypatch.setattr(webui, "config_from_dict", broken)
    webui.continue_on_this_pc(rec, form, lambda _: None)
    assert fake.notices[-1] == ("Could not open the settings: not readable", {"type": "negative", "multi_line": True})
    monkeypatch.undo()
    monkeypatch.setattr(webui, "ui", fake)
    webui.continue_on_this_pc(rec, FakeForm(fail=RuntimeError("no")), lambda _: None)
    assert fake.notices[-1] == ("Could not open the settings: no", {"type": "negative", "multi_line": True})
    assert form.loaded == []


def test_continue_an_incomplete_state_is_refused(fake):
    rec = fleet_record(fake.tmp)
    Path(rec["states_pulled"][-1]["path"], "lora.safetensors").unlink()
    webui.continue_on_this_pc(rec, FakeForm(), lambda _: pytest.fail("navigated"))
    assert fake.notices[-1][0].startswith("The downloaded training state is gone or incomplete: ")


def test_the_history_rows_continue_button_shows_on_a_folder_that_exists(fake, monkeypatch):
    """(the classic rule stays: the button shows while the folder exists, Continue then refuses an incomplete one)"""
    rec = fleet_record(fake.tmp)
    Path(rec["states_pulled"][-1]["path"], "lora.safetensors").unlink()
    assert webui._pulled_folder_exists(rec) and not webui._pulled_state_complete(rec)
    assert webui.fleet_run_rows([rec])[0]["can_continue"] is True


def test_records_are_plain_json(fake):
    json.dumps(record(fake.tmp))  # (the helpers above make records a history file can hold)
