"""The "a GPU of this run is already in use" warning (rulztrainer/gpubusy.py and webui's part): a warning only, never
for the app's own memory and never for a run on vast.ai. Every GPU here is a row given by the test: nvidia-smi is never
run."""
import asyncio
import json
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from rulztrainer import awake, gpubusy

GB = 1024  # MiB


def row(index, used_gb, total_gb=16, name="RTX 4080", bus=""):
    return {"index": index, "name": name, "util": 0, "used": used_gb * GB, "total": total_gb * GB, "bus": bus}


def test_a_gpu_at_or_over_the_threshold_is_named_with_its_memory():
    assert gpubusy.warnings([row(0, 2.4)], {"cuda:0"}, set(), {}, 2.5) == []
    [at] = gpubusy.warnings([row(0, 2.5)], {"cuda:0"}, set(), {}, 2.5)
    assert at.startswith("GPU 0 (RTX 4080) is already in use: other programs hold 2.5 of its 16.0 GB.")
    assert "Close ComfyUI" in at and "run out of memory" in at


def test_zero_switches_it_off_and_no_rows_say_nothing():
    assert gpubusy.warnings([row(0, 15)], {"cuda:0"}, set(), {}, 0) == []
    assert gpubusy.warnings([], {"cuda:0"}, set(), {}, 2.5) == []
    assert gpubusy.warnings([row(0, 15)], set(), set(), {}, 2.5) == []
    assert gpubusy.warnings([row(0, 15)], {"cpu", "cuda:3"}, set(), {}, 2.5) == []  # no such row


def test_only_the_chosen_gpus_that_the_app_is_not_using():
    rows = [row(0, 9), row(1, 8), row(2, 7)]
    out = gpubusy.warnings(rows, {"cuda:2", "cuda:0"}, set(), {}, 2.5)
    assert [w.split(" (")[0] for w in out] == ["GPU 0", "GPU 2"]
    out = gpubusy.warnings(rows, {"cuda:2", "cuda:0"}, {"cuda:0"}, {}, 2.5)
    assert [w.split(" (")[0] for w in out] == ["GPU 2"]


def test_what_this_process_holds_is_taken_off():
    assert gpubusy.warnings([row(0, 5)], {"cuda:0"}, set(), {"cuda:0": 3 * GB}, 2.5) == []
    [w] = gpubusy.warnings([row(0, 6)], {"cuda:0"}, set(), {"cuda:0": 3 * GB}, 2.5)
    assert "hold 3.0 of its 16.0 GB" in w


def test_cuda_numbers_are_matched_to_nvidia_smi_by_the_pci_bus():
    rows = [row(0, 1, 8, "small", "00000000:01:00.0"), row(1, 12, 24, "big", "00000000:0A:00.0")]
    buses = {"cuda:0": "0000:0a:00.0", "cuda:1": "0000:01:00.0"}  # cuda numbers the faster card first
    [w] = gpubusy.warnings(rows, {"cuda:0"}, set(), {}, 2.5, buses)
    assert w.startswith("GPU 0 (big)")
    assert gpubusy.warnings(rows, {"cuda:1"}, set(), {}, 2.5, buses) == []
    # no match, or no bus ids at all: by the index
    [w] = gpubusy.warnings(rows, {"cuda:1"}, set(), {}, 2.5, {"cuda:1": "0000:ff:00.0"})
    assert w.startswith("GPU 1 (big)")
    assert gpubusy.warnings(rows, {"cuda:0"}, set(), {}, 2.5) == []


def test_a_gpu_just_let_go_is_left_out_for_a_while():
    recent = gpubusy.Recent()
    recent.note({"cuda:0"}, 100.0)
    assert recent.since(99.0) == {"cuda:0"}  # a sample from while it was held
    assert recent.since(100.0 + gpubusy.RECENT_SECONDS - 1) == {"cuda:0"}
    assert recent.since(100.0 + gpubusy.RECENT_SECONDS) == set()


def test_the_threshold_is_saved_beside_keep_awake(tmp_path):
    path = tmp_path / "s.json"
    assert gpubusy.load(path) == 2.5
    awake.save(path, {"keep_awake": False})
    assert gpubusy.save(path, 4) == 4.0
    awake.save(path, {"keep_awake": True})
    assert json.loads(path.read_text(encoding="utf-8"))["pc"] == {"keep_awake": True, "gpu_busy_warn_gb": 4.0}
    for good in (0, 64, 0.5):
        assert gpubusy.valid(good), good
    for bad in (-0.1, 64.1, True, "2", None, float("nan"), float("inf")):
        assert not gpubusy.valid(bad), bad


@pytest.mark.parametrize("text", ["not json", '{"pc": 3}', '{"pc": {"gpu_busy_warn_gb": "8"}}',
                                  '{"pc": {"gpu_busy_warn_gb": 100}}', '{"pc": {"gpu_busy_warn_gb": true}}'])
def test_a_broken_saved_threshold_reads_as_the_default(tmp_path, text):
    path = tmp_path / "s.json"
    path.write_text(text, encoding="utf-8")
    assert gpubusy.load(path) == 2.5


# ---------------------------------------------------------------- the WebUI


webui = pytest.importorskip("webui")
REAL_SAMPLE = webui.gpu_busy_sample  # (conftest stubs it for every test)
REAL_HOOKS = webui.gpu_stats_for_hooks  # (the pc fixture stubs it)

from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.train_queue import TrainQueue  # noqa: E402


class Proc:
    pid = 999999
    ended = None

    def poll(self):
        return self.ended


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """webui idle on a PC with one GPU on which another program holds 9 GB; `w.rows` is what nvidia-smi says."""
    w = SimpleNamespace(rows=[row(0, 9)], started=[], tmp=tmp_path, clock=[1000.0],
                        settings=tmp_path / ".rulz_settings.json")
    for name, value in (("JOB_FILE", tmp_path / "job.json"), ("QUEUE", TrainQueue(tmp_path / "queue.json")),
                        ("_proc", None), ("_adopted", None), ("_job_dir", None), ("SETTINGS_FILE", w.settings),
                        ("lt_live_test", lambda *a, **k: None), ("it_busy_gpus", lambda gpus, root=None: {}),
                        ("sf_busy_gpus", lambda gpus, root=None: {}), ("sf_holder_text", lambda: None),
                        ("_record_job", lambda pid, job_dir: None), ("_RENDER_HELPERS", None),
                        ("GPU_OWN_RECENT", gpubusy.Recent()), ("gpu_busy_sample", REAL_SAMPLE),
                        ("gpu_stats", lambda: [dict(r) for r in w.rows]),
                        ("gpu_stats_for_hooks", lambda: [dict(r) for r in w.rows]),
                        ("_gpu_cache", {"at": 1000.0, "stats": [], "busy": False})):
        monkeypatch.setattr(webui, name, value)
    monkeypatch.setattr(webui, "time", SimpleNamespace(time=lambda: w.clock[0], monotonic=time.monotonic,
                                                       sleep=time.sleep, strftime=time.strftime))

    def popen(args, **kw):
        w.started.append(args)
        return Proc()

    monkeypatch.setattr(webui.subprocess, "Popen", popen)
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.png").write_bytes(b"x")
    (data / "a.txt").write_text("a picture", encoding="utf-8")
    w.cfg = lambda name="run", **kw: TrainConfig(job_name=name, output_dir=str(tmp_path / "output"),
                                                 dataset_dir=str(data), **kw)
    w.log = lambda name: (tmp_path / "output" / name / "train.log").read_text(encoding="utf-8")
    return w


def test_the_gpus_of_a_run(pc):
    assert webui.gpu_run_devices(pc.cfg()) == {"cuda:0"}
    assert webui.gpu_run_devices(pc.cfg(device="cpu")) == set()
    assert webui.gpu_run_devices(pc.cfg(multi_gpu="data_parallel", devices="cuda:1,cuda:2")) == {"cuda:1", "cuda:2"}
    # body_device is cuda:0 by default: it counts only when the run loads a body model there
    assert webui.gpu_run_devices(pc.cfg(device="cuda:1")) == {"cuda:1"}
    assert webui.gpu_run_devices(pc.cfg(device="cuda:1", body_refs=["x.png"])) == {"cuda:0", "cuda:1"}
    both = pc.cfg(race=True, race_parallel=True, devices="cuda:0,cuda:1")
    assert webui.gpu_run_devices(both) == {"cuda:0", "cuda:1"}


def test_the_warning_of_a_run(pc):
    [w] = webui.gpu_busy_warnings(pc.cfg(), fresh=True)
    assert "GPU 0" in w and "9.0 of its 16.0 GB" in w
    assert webui.gpu_busy_warnings(pc.cfg(device="cpu"), fresh=True) == []
    gpubusy.save(pc.settings, 10)
    assert webui.gpu_busy_warnings(pc.cfg(), fresh=True) == []
    gpubusy.save(pc.settings, 0)
    pc.rows = None  # off: the GPUs are not even read
    assert webui.gpu_busy_warnings(pc.cfg(), fresh=True) == []


def test_no_nvidia_smi_and_a_broken_read_give_no_warning(pc, monkeypatch):
    pc.rows = []
    assert webui.gpu_busy_warnings(pc.cfg(), fresh=True) == []

    def broken():
        raise RuntimeError("driver")

    monkeypatch.setattr(webui, "gpu_stats", broken)
    assert webui.gpu_busy_warnings(pc.cfg(), fresh=True) == []


def test_the_pages_use_the_last_sample_only_while_it_is_young(pc, monkeypatch):
    def fresh():
        raise AssertionError("a page waited for nvidia-smi")

    monkeypatch.setattr(webui, "gpu_stats", fresh)
    assert webui.gpu_busy_warnings(pc.cfg(), fresh=False)
    pc.clock[0] += webui.GPU_HOOK_KEEP_SECONDS + 1
    assert webui.gpu_busy_warnings(pc.cfg(), fresh=False) == []


@pytest.mark.parametrize("age", [None, webui.GPU_HOOK_KEEP_SECONDS + 10])
def test_the_summary_waits_a_moment_for_a_first_reading(pc, monkeypatch, age):
    def slow():
        time.sleep(0.2)
        return [dict(r) for r in pc.rows]

    old = [] if age is None else [row(0, 0)]  # never sampled, or a sample too old to trust
    monkeypatch.setattr(webui, "gpu_stats_for_hooks", REAL_HOOKS)
    monkeypatch.setattr(webui, "gpu_stats", slow)
    monkeypatch.setitem(webui._gpu_cache, "stats", old)
    monkeypatch.setitem(webui._gpu_cache, "at", 0.0 if age is None else pc.clock[0] - age)
    [w] = webui.gpu_busy_warnings(pc.cfg(), fresh=False)  # the only time the page asks
    assert "9.0 of its 16.0 GB" in w


def test_a_hung_nvidia_smi_does_not_hold_the_summary(pc, monkeypatch):
    release = threading.Event()

    def hung():
        release.wait(10)
        return []

    monkeypatch.setattr(webui, "gpu_stats_for_hooks", REAL_HOOKS)
    monkeypatch.setattr(webui, "gpu_stats", hung)
    monkeypatch.setattr(webui, "GPU_BUSY_WAIT_SECONDS", 0.2)
    monkeypatch.setitem(webui._gpu_cache, "at", 0.0)
    started = time.monotonic()
    try:
        assert webui.gpu_busy_warnings(pc.cfg(), fresh=False) == []
        assert time.monotonic() - started < 5
    finally:
        release.set()
        while webui._gpu_cache["busy"]:  # its thread ends before the stubs are taken back
            time.sleep(0.01)


class Page:
    """Just enough of the classic wizard for render_review: what it shows ends up in `shown`, Start's state in `can`."""

    render_review = webui.Wizard.render_review
    schedule_review = webui.Wizard.schedule_review

    def __init__(self, pc):
        page = self
        self.shown, self.can, self.broken, self.data, self.goal, self.gpus = [], None, False, None, "character", [0]
        self.experiment_on, self.review_task = False, None
        self.cfg = pc.cfg()
        self.f = SimpleNamespace(to_config=self.to_config,
                                 rules=SimpleNamespace(follow_save_path=lambda name: None))
        self.start_btn = SimpleNamespace(set_enabled=lambda on: setattr(page, "can", on))
        self.review_box = type("Box", (), {"clear": lambda s: page.shown.clear(),
                                           "__enter__": lambda s: s, "__exit__": lambda s, *a: None})()

    def to_config(self):
        if self.broken:
            raise ValueError("steps")
        return self.cfg

    def is_remote(self):
        return False

    def on_last_page(self):
        return True


def stale_review(pc, monkeypatch, meanwhile, held: str) -> Page:
    """A review waits in `held` (its disk or GPU read) while `meanwhile(page)` happens, then gets its answer."""
    page = Page(pc)
    monkeypatch.setattr(webui, "card", nullcontext)
    monkeypatch.setattr(webui, "review_rows", lambda *a: [])

    async def main():
        gate, reached = asyncio.Event(), asyncio.Event()

        async def io_bound(fn, *args):
            if fn.__name__ == held and not reached.is_set():
                reached.set()
                await gate.wait()
            return fn(*args)

        def label(text):
            page.shown.append(text)
            return SimpleNamespace(classes=lambda c: None)

        monkeypatch.setattr(webui, "run", SimpleNamespace(io_bound=io_bound))
        monkeypatch.setattr(webui, "ui", SimpleNamespace(label=label, element=lambda *a: nullcontext()))
        monkeypatch.setattr(webui, "background_tasks",
                            SimpleNamespace(create=lambda coro, **kw: asyncio.ensure_future(coro)))
        older = asyncio.ensure_future(page.render_review())
        await asyncio.wait_for(reached.wait(), 5)
        await meanwhile(page)
        gate.set()
        await older
        if page.review_task is not None:
            page.review_task.cancel()

    asyncio.run(main())
    return page


@pytest.mark.parametrize("held", ["datasets_summary", "gpu_busy_warnings"])
def test_an_older_review_does_not_cover_an_invalid_setting(pc, monkeypatch, held):
    async def meanwhile(page):
        page.broken = True
        await page.render_review()

    page = stale_review(pc, monkeypatch, meanwhile, held)
    assert page.shown == ["A setting is invalid: steps"] and page.can is False


def test_a_change_drops_the_review_still_reading_the_gpus(pc, monkeypatch):
    async def meanwhile(page):
        page.schedule_review()  # Start is off until the review of this change has run

    page = stale_review(pc, monkeypatch, meanwhile, "gpu_busy_warnings")
    assert page.shown == [] and page.can is False


def test_nvidia_smi_is_asked_for_the_pci_bus_too(monkeypatch):
    asked = []

    def run(cmd, **kw):
        asked.extend(cmd)
        return SimpleNamespace(stdout="0, RTX 4080, 3, 9000, 16376, 00000000:01:00.0\n1, Old, 0, 1, 2\n")

    monkeypatch.setattr(webui.subprocess, "run", run)
    assert [g["bus"] for g in webui.gpu_stats()] == ["00000000:01:00.0", ""]
    assert any(a.startswith("--query-gpu=") and a.endswith(",pci.bus_id") for a in asked)


def running(pc, monkeypatch, **kw) -> Proc:
    """A training job of this WebUI is going, with these settings."""
    job = pc.tmp / "output" / "now"
    job.mkdir(parents=True, exist_ok=True)
    pc.cfg("now", **kw).save(job / "config.yaml")
    proc = Proc()
    webui.JOB.proc, webui.JOB.job_dir = proc, job
    return proc


def test_the_apps_own_work_never_warns(pc, monkeypatch):
    cfg = pc.cfg()
    running(pc, monkeypatch)
    assert webui.gpu_busy_warnings(cfg, fresh=True) == []
    webui.JOB.proc, webui.GPU_OWN_RECENT = None, gpubusy.Recent()
    monkeypatch.setattr(webui, "lt_live_test", lambda *a, **k: "t1")  # a LoRA test: every GPU
    assert webui.gpu_busy_warnings(cfg, fresh=True) == []
    for name in ("it_busy_gpus", "sf_busy_gpus"):
        webui.GPU_OWN_RECENT = gpubusy.Recent()
        monkeypatch.setattr(webui, "lt_live_test", lambda *a, **k: None)
        monkeypatch.setattr(webui, name, lambda gpus, root=None: {"cuda:0": "in use"})
        assert webui.gpu_busy_warnings(cfg, fresh=True) == [], name
        monkeypatch.setattr(webui, name, lambda gpus, root=None: {})
    webui.GPU_OWN_RECENT = gpubusy.Recent()
    helpers = SimpleNamespace(_procs={"7": None}, gpu_of=lambda i: [0])  # Render on this PC
    monkeypatch.setattr(webui, "_RENDER_HELPERS", helpers)
    assert webui.gpu_busy_warnings(cfg, fresh=True) == []


def test_a_running_job_hides_only_its_own_gpus(pc, monkeypatch):
    pc.rows = [row(0, 9), row(1, 9)]
    monkeypatch.setattr(webui, "gpu_bus_ids", lambda: {})
    running(pc, monkeypatch)
    [w] = webui.gpu_busy_warnings(pc.cfg(device="cuda:1"), fresh=True)
    assert w.startswith("GPU 1")


def test_the_next_queued_run_does_not_warn_about_the_one_that_just_ended(pc, monkeypatch):
    proc = running(pc, monkeypatch)
    webui.gpu_own_tick()  # queue_loop, while the run trains
    proc.ended = 0
    pc.clock[0] += 3  # the next tick: the run has ended, its memory may still be in nvidia-smi
    webui.gpu_own_tick()
    ok, message = webui._start_queued(pc.cfg("next").to_dict())
    assert ok and "Warning" not in message and pc.log("next") == ""
    webui.JOB.proc = None
    pc.clock[0] += gpubusy.RECENT_SECONDS  # much later the memory is another program's
    ok, message = webui._start_queued(pc.cfg("later").to_dict())
    assert ok and "Warning: GPU 0" in message


def test_a_start_and_a_queued_start_say_it_and_run_anyway(pc):
    message = webui.start_training(pc.cfg("one"))
    assert message.startswith("Started job 'one'") and " Warning: GPU 0 (RTX 4080) is already in use" in message
    assert pc.log("one").startswith("[gpu] Warning: GPU 0 (RTX 4080)") and pc.log("one").endswith("\n")
    assert len(pc.started) == 1
    webui.JOB.proc = None
    ok, message = webui._start_queued(pc.cfg("two").to_dict())
    assert ok and "Warning: GPU 0" in message and "Warning: GPU 0" in pc.log("two")


def test_an_out_of_memory_restart_adds_nothing(pc):
    message = webui._start_training(pc.cfg("again"), recovery_note="[oom recovery] try 1\n")
    assert message.startswith("Started") and "Warning" not in message
    assert pc.log("again") == "[oom recovery] try 1\n"


def test_the_summary_and_the_review_warn_and_start_stays_open(pc):
    summary = webui.train_summary(pc.cfg(), 1)
    [issue] = [i for i in summary["issues"] if "already in use" in i["message"]]
    assert issue["level"] == "warning" and issue["blocks"] == []
    assert summary["start"]["can"] is True and summary["queue"]["can"] is True
    cfg = pc.cfg()
    data = webui.datasets_summary([cfg.dataset_dir])
    assert any("already in use" in t for k, t in webui.review_issues(cfg, "character", data, 1) if k == "warning")


def test_a_send_to_vast_never_hears_of_this_pcs_gpus(pc):
    cfg = pc.cfg()
    data = webui.datasets_summary([cfg.dataset_dir])
    assert not any("already in use" in t for _, t in webui.review_issues(cfg, "character", data, 1, remote=True))
    assert not any("already in use" in t for t in webui.start_warnings(cfg))  # what Send's dialog lists
    assert not any("already in use" in t for _, t in
                   webui.review_issues(cfg, "character", data, 1, remote=True, gpu=["GPU 0 is already in use"]))


def test_the_queue_loop_notes_the_apps_gpus_before_it_starts_the_next_run():
    import inspect

    loop = inspect.getsource(webui.queue_loop)
    assert loop.index("gpu_own_tick()") < loop.index("queue_tick()")


def test_the_texts_say_it_is_a_warning_only():
    root = Path(gpubusy.__file__).resolve().parents[1]
    for name in ("webui.py", "web/src/SettingsPage.tsx", "rulztrainer/app/help/topics/quick-start.md", "README.md"):
        text = " ".join((root / name).read_text(encoding="utf-8").split())
        assert "already in use" in text and "still starts" in text, name
