"""Audit of 2026-12-23: the queue, the settings file, the history imports, a save-folder move and the smaller tools
keep what they hold when a file is locked for a moment, damaged or crafted. No GPU, no network, temp folders only."""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from rulztrainer import comfycopy, history, notify, storage, train_queue  # noqa: E402
from rulztrainer.train_queue import TrainQueue  # noqa: E402


@pytest.fixture
def locked(monkeypatch):
    """locked(path, times): the next reads of this file raise PermissionError, as Windows does while another program
    holds it (times=None: always). The waits in between are skipped."""
    real_text, held = Path.read_text, {}

    def read_text(self, *a, **k):
        left = held.get(str(self), 0)
        if left is None or left > 0:
            held[str(self)] = None if left is None else left - 1
            raise PermissionError(13, "held by another program", str(self))
        return real_text(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(train_queue.time, "sleep", lambda s: None)
    return lambda path, times: held.__setitem__(str(path), times)


# ---------------------------------------------------------------- the queue file (tools-1)

@pytest.fixture
def queue(tmp_path):
    q = TrainQueue(tmp_path / "_queue.json")
    for name in ("r0", "r1", "r2"):
        q.add({"job_name": name})
    return q


def jobs(q):
    return [e["job"] for e in q.snapshot()["waiting"]]


def test_a_queue_file_held_for_a_moment_keeps_its_runs(queue, locked):
    locked(queue.path, 1)
    queue.add({"job_name": "new"})
    assert jobs(queue) == ["r0", "r1", "r2", "new"]
    locked(queue.path, 1)
    assert jobs(queue) == ["r0", "r1", "r2", "new"]  # (reading it for the page too)


def test_a_queue_file_that_stays_held_is_not_written(queue, locked):
    before = queue.path.read_bytes()
    locked(queue.path, None)
    for write in (lambda: queue.add({"job_name": "new"}), lambda: queue.add_many([({"job_name": "new"}, "")]),
                  queue.clear, lambda: queue.advance(False, lambda c: (True, "Started"))):
        with pytest.raises(OSError):
            write()
    assert queue.snapshot() == {"waiting": [], "recent": [], "paused": False}  # the page still draws
    with pytest.raises(OSError):
        queue.snapshot(strict=True)
    assert queue.path.read_bytes() == before


@pytest.mark.parametrize("damage", [lambda b: b[:len(b) // 2], lambda b: b"[]", lambda b: b"\xff\xfe\x00"])
def test_a_damaged_queue_file_is_kept_aside(queue, damage):
    broken = damage(queue.path.read_bytes())
    queue.path.write_bytes(broken)
    assert jobs(queue) == [] and queue.path.read_bytes() == broken  # looking at it changes nothing
    queue.add({"job_name": "new"})
    assert jobs(queue) == ["new"]
    kept = list(queue.path.parent.glob("_queue.unreadable-*.json"))
    assert [p.read_bytes() for p in kept] == [broken] and queue.moved_aside == kept[0]


def test_wrong_types_inside_the_queue_file_do_not_stop_it(queue):
    good = json.loads(queue.path.read_text(encoding="utf-8"))["waiting"]
    queue.path.write_text(json.dumps({"waiting": [*good, 7], "recent": None}), encoding="utf-8")
    assert queue.on_startup(running=False) and jobs(queue) == ["r0", "r1", "r2"]


class Ended(BaseException):
    pass


class Clock:
    """The time module for webui alone, with its own sleep."""

    def __init__(self, sleep):
        self.sleep = sleep

    def __getattr__(self, name):
        return getattr(time, name)


def test_the_queue_thread_pauses_waiting_runs_even_when_its_first_look_fails(queue, monkeypatch):
    webui = pytest.importorskip("webui")
    started, sleeps, real = [], [], queue.on_startup
    answers = iter([PermissionError("held")])

    def on_startup(running):
        for e in answers:
            raise e
        return real(running)

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) == 3:
            raise Ended

    monkeypatch.setattr(queue, "on_startup", on_startup)
    monkeypatch.setattr(webui, "QUEUE", queue)
    monkeypatch.setattr(webui, "reattach_job", lambda: None)
    monkeypatch.setattr(webui, "_running", lambda: False)
    monkeypatch.setattr(webui, "queue_tick", lambda: queue.advance(False, lambda c: started.append(c) or (True, "")))
    monkeypatch.setattr(webui, "after_queue_tick", lambda: None)
    monkeypatch.setattr(webui.rulz_power, "load", lambda path: {"action": "nothing", "command": ""})
    monkeypatch.setattr(webui, "time", Clock(sleep))
    with pytest.raises(Ended):
        webui.queue_loop()
    assert started == [] and queue.snapshot()["paused"]


@pytest.mark.parametrize("how", ["held", "damaged"])
def test_an_unreadable_queue_file_is_not_an_empty_queue(queue, locked, monkeypatch, how):
    """No "queue empty" message and no countdown to sleep or shut down when the waiting runs just cannot be read."""
    webui = pytest.importorskip("webui")
    posted, counted = [], []
    monkeypatch.setattr(webui, "QUEUE", queue)
    monkeypatch.setattr(webui, "reattach_job", lambda: None)
    monkeypatch.setattr(webui, "_running", lambda: False)
    monkeypatch.setattr(webui, "_job_pid", lambda: None)
    monkeypatch.setattr(webui, "lt_live_test", lambda: None)
    monkeypatch.setattr(webui, "sf_holder_text", lambda: None)
    monkeypatch.setattr(webui, "slow_notify", lambda: None)
    monkeypatch.setattr(webui, "notify_post", posted.append)
    monkeypatch.setattr(webui.AFTER_QUEUE, "on_queue_empty", lambda: counted.append(1))
    monkeypatch.setitem(webui._queue_empty, "was", False)
    monkeypatch.setattr(webui.JOB, "watched", {})
    if how == "held":
        locked(queue.path, None)
    else:
        queue.path.write_text("{", encoding="utf-8")
    webui._queue_tick_locked()
    assert posted == [] and counted == []


# ---------------------------------------------------------------- the settings file (tools-2, vast-4)

SETTINGS = {"notify": {"channels": [{"id": "a", "kind": "discord", "url": "https://example.invalid/hook"}]},
            "after_queue": {"action": "nothing", "command": ""}, "comfy_loras": "D:/loras", "comfy_subfolders": True}
WRITERS = {"write_key": (lambda p: notify.write_key(p, "ledger", {"daily_budget": 3}), "ledger"),
           "comfycopy": (lambda p: comfycopy.save_settings(p, {"comfy_loras": "E:/other"}), "comfy_loras")}


@pytest.fixture(params=sorted(WRITERS))
def writer(request):
    return WRITERS[request.param]


@pytest.fixture
def settings(tmp_path):
    path = tmp_path / ".rulz_settings.json"
    path.write_text(json.dumps(SETTINGS), encoding="utf-8")
    return path


def others_kept(path, key):
    now = json.loads(path.read_text(encoding="utf-8"))
    return key in now and {k: v for k, v in now.items() if k in SETTINGS and k != key} == \
        {k: v for k, v in SETTINGS.items() if k != key}


def test_a_settings_file_held_for_a_moment_keeps_its_other_keys(settings, locked, writer):
    save, key = writer
    locked(settings, 1)
    save(settings)
    assert others_kept(settings, key)
    locked(settings, 1)
    assert notify.load(settings)["channels"][0]["url"] == "https://example.invalid/hook"


def test_a_settings_file_that_stays_held_is_not_written(settings, locked, writer):
    before = settings.read_bytes()
    locked(settings, None)
    with pytest.raises(OSError):
        writer[0](settings)
    assert settings.read_bytes() == before and [p.name for p in settings.parent.iterdir()] == [settings.name]


def test_a_settings_file_with_a_bom_is_read_and_kept(settings, writer):
    save, key = writer
    settings.write_text(json.dumps(SETTINGS), encoding="utf-8-sig")
    assert notify.load(settings)["channels"] and comfycopy.load_settings(settings)["comfy_loras"] == "D:/loras"
    save(settings)
    assert others_kept(settings, key)


def test_a_damaged_settings_file_is_kept_aside(settings, writer):
    save, key = writer
    broken = json.dumps(SETTINGS)[:-1] + ",}"
    settings.write_text(broken, encoding="utf-8")
    save(settings)
    assert key in json.loads(settings.read_text(encoding="utf-8"))
    assert [p.read_text(encoding="utf-8") for p in settings.parent.glob(".rulz_settings.unreadable-*.json")] == [broken]


def test_a_settings_file_held_as_it_is_replaced_is_tried_again(settings, monkeypatch, writer):
    real, tries = os.replace, []

    def replace(src, dst):
        tries.append(1)
        if len(tries) == 1:
            raise PermissionError(13, "held by another program")
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    writer[0](settings)
    assert others_kept(settings, writer[1])


def test_saves_at_the_same_time_all_stay(settings):
    for n in range(10):
        gate = threading.Barrier(4)

        def save(key):
            gate.wait()
            notify.write_key(settings, key, n)

        threads = [threading.Thread(target=save, args=(f"k{i}",)) for i in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        now = json.loads(settings.read_text(encoding="utf-8"))
        assert [now.get(f"k{i}") for i in range(4)] == [n] * 4


def test_settings_kept_aside_stay_out_of_git_and_the_docker_image():
    """They can hold secret webhook addresses. (A sync to vast.ai sends only what git lists: rulz_remote.code_files.)"""
    names = [".rulz_settings.json", ".rulz_settings.unreadable-20261223-120000.json", ".rulz_settings.json.12.34.tmp",
             ".webui_form.json"]
    docker = (APP / ".dockerignore").read_text(encoding="utf-8").split()
    assert all(any(Path(n).match(p) for p in docker) for n in names)
    git = shutil.which("git")
    if git is None or subprocess.run([git, "-C", str(APP), "rev-parse"], capture_output=True).returncode != 0:
        pytest.skip("no git checkout here")
    out = subprocess.run([git, "-C", str(APP), "check-ignore", "--no-index", *names], capture_output=True, text=True)
    assert out.stdout.split() == names


# ---------------------------------------------------------------- the history imports (tools-3, api-5, tools-4)

def probe(step, images=()):
    return {"step": step, "face": 40.0, "body": 30.0, "combined": 35.0 + step / 100, "face_ema": 40.0,
            "body_ema": 30.0, "combined_ema": 35.0, "images": list(images)}


def fleet_run(tmp_path, key, status):
    folder = tmp_path / "downloads" / key
    (folder / "probes").mkdir(parents=True)
    (folder / "status.json").write_text(json.dumps(status), encoding="utf-8")
    runs = tmp_path / "fleet"
    runs.mkdir(exist_ok=True)
    (runs / f"{key}.json").write_text(json.dumps(
        {"key": key, "job": key, "state": "done", "started": 1.0, "ended": 2.0, "step": 1, "total": 1,
         "config": {"job_name": key}, "probes": [], "folder": str(folder), "downloaded": []}), encoding="utf-8")
    return folder


def huge_png(path: Path):
    """A picture file of a few bytes whose header says 30000 x 30000."""
    def chunk(kind, data):
        return len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")

    side = (30000).to_bytes(4, "big")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", side + side + b"\x08\x02\x00\x00\x00")
                     + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b""))


@pytest.mark.parametrize("bad", [[{**probe(0), "face_ema": "x"}], [1]])
def test_a_damaged_vast_run_does_not_stop_the_import(tmp_path, caplog, bad):
    fleet_run(tmp_path, "a-bad", {"probes": bad})
    fleet_run(tmp_path, "b-good", {"probes": [probe(0), probe(100)]})
    root = tmp_path / "hist"
    assert history.import_fleet_runs(tmp_path / "fleet", root) == 1
    assert [r["id"] for r in history.list_runs(root)] == ["vast-b-good"]
    assert "a-bad.json" in caplog.text


def test_a_picture_too_large_to_open_costs_only_itself(tmp_path):
    pytest.importorskip("PIL")
    folder = fleet_run(tmp_path, "a", {"probes": [probe(0, ["probes/step000000_face_0.png"])]})
    huge_png(folder / "probes" / "step000000_face_0.png")
    root = tmp_path / "hist"
    assert history.import_fleet_runs(tmp_path / "fleet", root) == 1
    assert history.list_runs(root)[0]["probe_images"] == []


@pytest.mark.parametrize("status, config", [("[]", "job_name: bad"), ('{"probes": []}', "just text"),
                                            ('{"probes": [1]}', "job_name: bad")])
def test_a_damaged_job_folder_does_not_stop_the_import(tmp_path, status, config):
    output, root = tmp_path / "output", tmp_path / "hist"
    for name, st, cfg in (("aa_bad", status, config),
                          ("good", json.dumps({"probes": [probe(0), probe(100)], "done": True}), "job_name: good")):
        (output / name).mkdir(parents=True)
        (output / name / "status.json").write_text(st, encoding="utf-8")
        (output / name / "config.yaml").write_text(cfg, encoding="utf-8")
    assert history.import_jobs(output, root) == 1
    assert [r["job"] for r in history.list_runs(root)] == ["good"]


def test_an_import_that_cannot_be_written_still_says_so(tmp_path, monkeypatch):
    job = tmp_path / "output" / "good"
    job.mkdir(parents=True)
    (job / "status.json").write_text(json.dumps({"probes": [probe(0), probe(100)]}), encoding="utf-8")
    (job / "config.yaml").write_text("job_name: good", encoding="utf-8")

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(history, "_write", full)
    with pytest.raises(OSError):
        history.import_jobs(tmp_path / "output", tmp_path / "hist")


# ---------------------------------------------------------------- a move cut off while the old folder goes (tools-5)

def test_a_move_cut_off_after_the_switch_resumes_with_a_changed_run(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(), new.mkdir()
    (old / "run.json").write_text("{}", encoding="utf-8")
    os.utime(old / "run.json", (1000, 1000))
    kept = {}
    kw = dict(kind="history", switch=lambda: None, set_move=lambda j: kept.update(j=dict(j)),
              clear_move=lambda: kept.pop("j"))
    with monkeypatch.context() as m:
        def cut(root):
            raise KeyboardInterrupt

        m.setattr(storage, "_delete_tree", cut)
        with pytest.raises(KeyboardInterrupt):
            storage.move_folder(old, new, **kw)
    assert kept["j"]["phase"] == "switched"
    (new / "run.json").write_text('{"label": "mine"}', encoding="utf-8")  # the folder in use: the run was renamed
    storage.move_folder(old, new, journal=kept["j"], **kw)
    assert not old.exists() and "j" not in kept
    assert (new / "run.json").read_text(encoding="utf-8") == '{"label": "mine"}'


def test_a_short_copy_is_still_refused_after_the_switch(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(), new.mkdir()
    for folder, text in ((old, "whole"), (new, "wh")):
        (folder / "a").write_text(text, encoding="utf-8")
        os.utime(folder / "a", (1000, 1000))  # a copy carries its source's time
    with pytest.raises(storage.StorageError):
        storage._verify_catch_up(old, new)
    os.utime(new / "a", (2000, 2000))
    storage._verify_catch_up(old, new)
    with pytest.raises(storage.StorageError):  # before the switch nothing may differ
        storage._verify(old, new)


# ---------------------------------------------------------------- the Score sample folders workbook (tools-6)

def test_names_in_the_score_workbook_are_never_formulas(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from rulztrainer import score_folders as SF

    def pic(run, rel, step=10):
        return {"run": run, "step": step, "kind": "both", "rel": rel, "face": 50.0, "gold": None, "body": 40.0,
                "faces": 1, "cover": 1.0}

    runs = ["=1+1", "_=1+1", ">5"]
    result = {"refs": {"face": [], "body": []}, "runs": runs, "baseline": True, "warnings": [],
              "pictures": [pic(SF.BASELINE, "base.png", None), *(pic(r, "=best step_10.png") for r in runs)]}
    wb = openpyxl.load_workbook(SF.export(result, tmp_path / "out.xlsx"))
    names = [wb["Pictures"].cell(r, 1) for r in range(6, 9)]
    shown = [c.value for c in names]
    assert len(set(shown)) == 3 and not any(re.match("[=<>]", n) for n in shown) and shown[1] == "_=1+1"
    assert [wb["Summary"].cell(r, 1).value for r in range(6, 9)] == shown
    assert [wb["By step"].cell(r, 1).value for r in range(6, 9)] == shown
    assert [wb["Chart data"].cell(4, c).value for c in range(2, 5)] == shown
    files = [wb["Pictures"].cell(r, 4) for r in range(6, 9)]
    assert {(c.value, c.data_type) for c in files} == {("=best step_10.png", "s")}
    assert wb["Summary"]["B6"].data_type == "f"  # the workbook's own formulas stay
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["runs"] == runs  # the raw data as it is


# ---------------------------------------------------------------- a damaged dataset check (tools-7)

@pytest.mark.parametrize("wrong", [{"duplicates": [1]}, {"duplicates": {"groups": [1]}}, {"faces": [1]},
                                   {"faces": {"no_face": [[]]}}, {"framing": {"files": ["a"]}}, {"stamps": [1]},
                                   {"resolution": {"upscaled": 5}}])
def test_a_damaged_dataset_check_reads_as_none(tmp_path, wrong):
    from PIL import Image

    from rulztrainer import datacheck as DC

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    (tmp_path / DC.CACHE_DIR).mkdir()
    (tmp_path / DC.CACHE_DIR / DC.REPORT_FILE).write_text(json.dumps({"version": DC.VERSION, **wrong}),
                                                          encoding="utf-8")
    assert DC.load_report(tmp_path) is None


# ---------------------------------------------------------------- texts

def test_the_help_names_the_adapter_the_wizard_recommends():
    topic = (APP / "rulztrainer/app/help/topics/identity-training.md").read_text(encoding="utf-8")
    classic = (APP / "webui.py").read_text(encoding="utf-8")
    for text in (topic, classic):
        said = re.search(r"also recommends the adapter \((.*?)\)", text, re.S).group(1)
        assert "every model" not in said
        assert re.search(r"OFT for a character on\s+Krea 2", said) and "LoKr at factor 4" in said


def test_the_help_says_where_the_vast_key_is_set():
    topic = (APP / "rulztrainer/app/help/topics/vast-ai.md").read_text(encoding="utf-8")
    assert "never asks for it" not in topic and "**Settings > Keys**" in topic and "vastai set api-key" in topic


def test_the_vast_template_names_what_the_app_trains():
    script = (APP / "scripts/vast/create_template.sh").read_text(encoding="utf-8")
    assert "MOSS-Image LoRA trainer" not in script
    assert script.lower().count("lora trainer for image and video models") == 2
