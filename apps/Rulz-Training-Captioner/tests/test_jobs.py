"""captioner/jobs.py: the step `caption` of a workflow (docs/job-contract.md, docs/workflow-steps.md in the suite repository).

The command runs as a real program (python -m captioner.jobs), on a handful of small real pictures (PNG, JPEG, WebP) with
a pretend model: tests/pretend_llama_server.py, a tiny HTTP server that speaks what the engine asks llama-server for. The
test's settings.json points llama_server at a .cmd file that starts it, and an environment variable tells it what to get
wrong. Nothing of the shipped code knows about it. No GPU, no network (the pretend server listens on 127.0.0.1 only).
The scenarios run side by side, once, and the tests read what they left."""
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtGui import QColor, QImage

from captioner import __version__, config, jobs, rulz_job as rj

APP = Path(__file__).resolve().parents[1]
PRETEND = Path(__file__).with_name("pretend_llama_server.py")
UUID = "GPU-5f0c1a2b-0000-0000-0000-000000000000"
WORKFLOW = "2026-12-20-mira_v1"
PROMPT = {"system": "You caption for {trigger}. Folder {folder}.", "user": "ID={filename} folder={folder} trigger={trigger}",
          "temperature": 0.7, "max_tokens": 300, "max_image_side": 512, "disable_thinking": True, "thinking_budget": 1024,
          "single_line": True, "prefix": "{trigger}, ", "suffix": ""}
SECRETS = ("SECRET-KEY-1", "SECRET-VAST-2", "SECRET-HF-3")
win_only = pytest.mark.skipif(sys.platform != "win32", reason="the step runs on Windows only")


# ---- the setting up --------------------------------------------------------------------------------------------------
_QT = threading.Lock()  # the scenarios are made side by side; Qt's image plug-ins are loaded one at a time


def picture(path: Path, kind: str, shade: int) -> bytes:
    with _QT:
        img = QImage(40, 30, QImage.Format_RGB32)
        img.fill(QColor(shade, 90, 200 - shade))
        assert img.save(str(path), kind), f"this Qt cannot write {kind}"
    return path.read_bytes()


class Run:
    """One step on disk: the app's own data folder, the pictures of the step before, the request, and the program."""

    def __init__(self, tmp: Path, pictures, *, leave_out=(), captions=None, pretend=None, settings=None, slots=1,
                 prompt=None, where=None, trigger="mira_v1"):
        self.tmp, self.slots = tmp, slots
        self.mark = tmp.name  # in the command line of everything the pretend server runs
        self.data, self.src, self.out = tmp / "appdata", tmp / "3-prepare", tmp / "4-caption"
        for d in (self.data, self.src):
            d.mkdir(parents=True)
        (tmp / "model.gguf").write_bytes(b"m" * 4096)
        (tmp / "mmproj.gguf").write_bytes(b"p" * 2048)
        (tmp / "llama-server.cmd").write_text(f'@"{sys.executable}" "{PRETEND}" %*\r\n', encoding="utf-8")
        s = {"backend": "managed", "llama_server": str(tmp / "llama-server.cmd"), "model": str(tmp / "model.gguf"),
             "mmproj": str(tmp / "mmproj.gguf"), "ctx_size": 2048, "slots_per_server": slots, "api_key": SECRETS[0],
             "vast_api_key": SECRETS[1], "hf_token": SECRETS[2], **(settings or {})}
        (self.data / "settings.json").write_text(json.dumps(s), encoding="utf-8")
        items = []
        for pid, name, data in pictures:
            (self.src / name).write_bytes(data)
            items.append({"id": pid, "state": "done", "file": name, "sha256": hashlib.sha256(data).hexdigest(), "from": pid})
        (self.src / "result.json").write_text(json.dumps({"contract": 1, "kind": "prepare", "version": "1.0.0", "items": items,
                                                          "summary": {}}), encoding="utf-8")
        self.request = {"contract": 1, "kind": "caption", "workflow": WORKFLOW,
                        "input": {"folder": str(self.src), "leaveOut": list(leave_out), "captions": captions or {}},
                        "where": where or {"place": "this-pc", "gpu": UUID},
                        "settings": {"prompt": {"name": "Test prompt", "value": prompt or PROMPT}, "trigger": trigger}}
        self.req = tmp / "request.json"
        self.env = {**os.environ, "RULZ_CAPTIONER_DIR": str(self.data), "RULZ_BACKGROUND": "1", "PYTHONUTF8": "1",
                    "PRETEND_LOG": str(tmp / "requests.jsonl"), "PRETEND_PID": str(tmp / "pids.txt"),
                    **{"PRETEND_" + k: str(v) for k, v in (pretend or {}).items()}}
        self.out_lines: list[dict] = []
        self.stderr_path = tmp / "stderr.txt"

    def write_request(self):
        self.req.write_text(json.dumps(self.request), encoding="utf-8")

    def args(self, verb, kind="caption", watch=True):
        a = [sys.executable, "-m", "captioner.jobs", verb, "--kind", kind]
        if verb != "options":
            a += ["--request", str(self.req)]
        if verb == "run":
            a += ["--out", str(self.out)] + (["--watch-stdin"] if watch else [])
        return a

    def start(self, verb="run", *, watch=True, stdin=subprocess.PIPE) -> subprocess.Popen:
        self.write_request()
        p = subprocess.Popen(self.args(verb, watch=watch), cwd=APP, env=self.env, stdin=stdin, stdout=subprocess.PIPE,
                             stderr=open(self.stderr_path, "ab"), creationflags=0x08000000)
        self.began = time.monotonic()
        threading.Thread(target=self._read, args=(p,), daemon=True).start()
        return p

    def _read(self, p):
        for raw in p.stdout:
            e = rj.line_ok(raw.rstrip(b"\r\n"))
            self.out_lines.append(e if e is not None else {"event": "invalid", "raw": raw[:200]})

    def wait(self, p, seconds=90) -> int:
        code = p.wait(seconds)
        time.sleep(0.3)  # the reader thread has the last line
        if p.stdin:
            try:
                p.stdin.close()
            except OSError:
                pass
        return code

    def until(self, cond, seconds=60):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.05)
        return False

    def finish(self, verb="run", **kw):
        p = self.start(verb, **kw)
        return self.wait(p)

    # -- what it left
    def events(self, name):
        return [e for e in self.out_lines if e.get("event") == name]

    def stderr(self) -> str:
        return self.stderr_path.read_text(encoding="utf-8", errors="replace") if self.stderr_path.exists() else ""

    def asked(self):
        path = self.tmp / "requests.jsonl"
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []

    def count(self, pid) -> int:
        return sum(1 for r in self.asked() if r["id"] == pid)

    def result(self):
        return json.loads((self.out / "result.json").read_text(encoding="utf-8"))

    def item(self, pid):
        return next(i for i in self.result()["items"] if i["id"] == pid)

    def caption(self, pid) -> str:
        return (self.out / self.item(pid)["caption"]["file"]).read_text(encoding="utf-8")

    def nothing_left(self, seconds=15) -> bool:
        """No program of this scenario runs (the pretend server, its .cmd file, the command)."""
        return self.until(lambda: not rj.find_programs(self.mark), seconds)

    def last_event(self):
        return self.out_lines[-1] if self.out_lines else None


def make_pictures(tmp: Path, kinds):
    """[(id, name, bytes)] of small real files, one per (id, kind) of `kinds`: png, jpg, webp, or ("junk", name, bytes)."""
    out = []
    scratch = tmp / "made"
    scratch.mkdir()
    ext = {"png": ("PNG", ".png"), "jpg": ("JPG", ".jpg"), "webp": ("WEBP", ".webp")}
    for n, (pid, kind) in enumerate(kinds, 1):
        if isinstance(kind, tuple):
            out.append((pid, kind[0], kind[1]))
            continue
        fmt, suffix = ext[kind]
        out.append((pid, pid + suffix, picture(scratch / (pid + suffix), fmt, 30 + n * 20)))
    return out


def plain(tmp, n, **kw):
    kinds = [(f"{i:04d}", ("png", "jpg", "webp")[i % 3]) for i in range(1, n + 1)]
    return Run(tmp, make_pictures(tmp, kinds), **kw)


# ---- the scenarios, each a real program run, all started together ----------------------------------------------------
def s_end(tmp):
    pics = make_pictures(tmp, [("0001", "png"), ("0002", "jpg"), ("0003", "webp"), ("0004", "png"), ("0005", "jpg"),
                               ("0006", "png"), ("0007", ("0007.svg", b"<svg/>")), ("0008", ("0008.png", b"not a picture")),
                               ("0009", "webp")])
    r = Run(tmp, pics, leave_out=["0006"], captions={"0001": "mira_v1, smiling, in the garden"}, slots=1,
            pretend={"BAD": "0002", "ALWAYS_BAD": "0003", "FAIL": "0004", "CUT": "0009"})
    r.sources = {pid: data for pid, _, data in pics}
    r.code = r.finish()
    return r


def s_later(tmp):
    """check and options as real programs: 'later', a real input, and each thing that can be missing."""
    r = plain(tmp, 3)
    out = {}
    base = json.loads((r.data / "settings.json").read_text(encoding="utf-8"))

    def check(name, *, input_later=False, prompt=None, settings=None, kill=()):
        s = {**base, **(settings or {}), **{k: str(tmp / "gone") for k in kill}}
        (r.data / "settings.json").write_text(json.dumps(s), encoding="utf-8")
        r.request["input"] = "later" if input_later else {"folder": str(r.src), "leaveOut": [], "captions": {}}
        if prompt is not None:
            r.request["settings"]["prompt"]["value"] = prompt
        r.out_lines = []
        began = time.monotonic()
        code = r.finish("check")
        out[name] = (code, r.events("check"), time.monotonic() - began, list(r.out_lines))
        r.request["settings"]["prompt"]["value"] = PROMPT

    before = sorted(p.name for p in r.data.iterdir())
    check("later", input_later=True)
    check("real")
    check("model gone", kill=["model"])
    check("mmproj gone", kill=["mmproj"])
    check("no server", kill=["llama_server"])
    check("external", settings={"backend": "external"})
    check("bad prompt", prompt={**PROMPT, "temperature": 9})
    check("unknown field", prompt={**PROMPT, "colour": "red"})
    r.out_lines = []
    began = time.monotonic()
    code = r.finish("options")
    out["options"] = (code, list(r.out_lines), time.monotonic() - began)
    out["written"] = sorted(p.name for p in r.data.iterdir()) != before
    (r.data / "settings.json").write_text(json.dumps(base), encoding="utf-8")
    return out


def s_stop_resume(tmp):
    # 0001 cannot be read: a left-out line is in items.jsonl when the step is stopped and started again
    kinds = [("0001", ("0001.png", b"not a picture"))] + [(f"{i:04d}", ("png", "jpg", "webp")[i % 3]) for i in range(2, 9)]
    r = Run(tmp, make_pictures(tmp, kinds), pretend={"DELAY": 0.6})
    p = r.start()
    assert r.until(lambda: len(r.events("item")) >= 4, 60), r.stderr()[-2000:]
    r.out.joinpath("STOP").write_text("", encoding="utf-8")
    r.code1 = r.wait(p)
    r.lines1 = list(r.out_lines)
    r.gone1 = r.nothing_left()
    r.asked1 = [x["id"] for x in r.asked()]
    r.items1 = (r.out / "items.jsonl").read_text(encoding="utf-8").splitlines()
    r.result1 = (r.out / "result.json").exists()
    (r.out / "STOP").unlink()
    r.out_lines = []
    r.code2 = r.finish()
    r.lines2 = list(r.out_lines)
    return r


def s_stdin(tmp):
    r = plain(tmp, 6, pretend={"DELAY": 0.8})
    p = r.start()
    assert r.until(lambda: len(r.events("item")) >= 1, 60), r.stderr()[-2000:]
    p.stdin.close()  # the runner is gone
    r.code = r.wait(p, 60)
    r.gone = r.nothing_left()
    return r


def s_force(tmp):
    r = plain(tmp, 6, pretend={"DELAY": 0.8})
    p = r.start()
    assert r.until(lambda: len(r.events("item")) >= 1, 60), r.stderr()[-2000:]
    assert rj.find_programs(r.mark), "the pretend server should be running"
    p.kill()  # no chance to say anything
    r.code = p.wait(30)
    r.gone = r.nothing_left()
    return r


def s_start_once(tmp):
    r = plain(tmp, 3, pretend={"NO_START": str(tmp / "started-once")})
    r.code = r.finish()
    return r


def s_start_never(tmp):
    r = plain(tmp, 3, pretend={"NEVER": 1})
    r.code = r.finish()
    r.gone = r.nothing_left()
    return r


def s_dies_once(tmp):
    r = plain(tmp, 6, pretend={"DIE_AT": 3, "DELAY": 0.1})
    r.code = r.finish()
    return r


def s_dies_twice(tmp):
    r = plain(tmp, 4, pretend={"DIE_FIRST": 1})
    r.code = r.finish()
    r.gone = r.nothing_left()
    return r


def s_hang(tmp):
    r = plain(tmp, 4, pretend={"HANG": "0003"})
    p = r.start()
    assert r.until(lambda: any(x["id"] == "0003" for x in r.asked()), 60), r.stderr()[-2000:]
    r.out.joinpath("STOP").write_text("", encoding="utf-8")
    stopped = time.monotonic()
    r.code = r.wait(p, 100)
    r.waited = time.monotonic() - stopped
    r.gone = r.nothing_left()
    return r


def s_too_many(tmp):
    r = plain(tmp, 4, pretend={"FAIL": "0001 0002 0003"})
    r.code = r.finish()
    r.gone = r.nothing_left()
    return r


def s_vast(tmp):
    r = plain(tmp, 2, where={"place": "vast", "rental": {"gpus": ["RTX 4090"], "pricePerHour": 0.8, "hours": 8, "diskGb": 100, "mostTraffic": 0.5,
                                                          "lookHours": 6, "mostCost": 8, "then": "delete"}})
    r.code = r.finish()
    return r


SCENARIOS = {"end": s_end, "later": s_later, "stop_resume": s_stop_resume, "stdin": s_stdin, "force": s_force,
             "start_once": s_start_once, "start_never": s_start_never, "dies_once": s_dies_once,
             "dies_twice": s_dies_twice, "hang": s_hang, "too_many": s_too_many, "vast": s_vast}


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """Every scenario, started together (the slowest, a stop that waits 40 seconds for a request, sets the time)."""
    pool = cf.ThreadPoolExecutor(max_workers=len(SCENARIOS))
    folders = {n: tmp_path_factory.mktemp("job-" + n.replace("_", "-")) for n in SCENARIOS}
    futures = {n: pool.submit(f, folders[n]) for n, f in SCENARIOS.items()}
    yield lambda name: futures[name].result(timeout=300)
    pool.shutdown(wait=True)
    for folder in folders.values():  # whatever a failed scenario left running
        for p in rj.find_programs(folder.name) if sys.platform == "win32" else []:
            rj.end_program(p)


def valid(r: Run):
    bad = [e for e in r.out_lines if e.get("event") == "invalid"]
    assert not bad, bad


def reasons(r: Run):
    return {i["id"]: i["reason"] for i in r.result()["items"] if i["state"] == "left-out"}


# ---- to the end ------------------------------------------------------------------------------------------------------
@win_only
def test_to_the_end_with_every_picture_accounted_for(ran):
    r = ran("end")
    assert r.code == 0, r.stderr()[-3000:]
    valid(r)
    assert r.last_event() == {"event": "done"}
    result = r.result()
    assert rj.result_ok(result) and result["kind"] == "caption" and result["version"] == __version__
    assert [i["id"] for i in result["items"]] == [f"{n:04d}" for n in range(1, 10)]
    done = {i["id"] for i in result["items"] if i["state"] == "done"}
    assert done == {"0001", "0002", "0003", "0005", "0009"}
    assert result["summary"] == {}
    assert not list(r.out.rglob("*.part")) and not (r.out / ".work").exists()


@win_only
def test_pictures_are_copies_and_the_caption_lies_beside_each(ran):
    r = ran("end")
    for pid in ("0001", "0002", "0003", "0005", "0009"):
        i = r.item(pid)
        data = (r.out / i["file"]).read_bytes()
        assert data == r.sources[pid] and hashlib.sha256(data).hexdigest() == i["sha256"]  # byte for byte
        assert i["caption"]["file"] == pid + ".txt" and (r.out / (pid + ".txt")).is_file()
        assert hashlib.sha256((r.out / (pid + ".txt")).read_bytes()).hexdigest() == i["caption"]["sha256"]
        assert not os.path.islink(r.out / i["file"])
    # JPEG, PNG and WebP were all read with a QCoreApplication only
    assert {Path(r.item(p)["file"]).suffix for p in ("0001", "0002", "0003", "0009")} == {".png", ".jpg", ".webp"}


@win_only
def test_placeholders_use_the_workflow_and_the_picture_id_and_the_prompt_values_arrive(ran):
    r = ran("end")
    cap = r.caption("0005")
    assert cap == "mira_v1, ID=0005 folder=2026-12-20-mira v1 trigger=mira_v1."  # the workflow's name, not "4-caption"
    assert "4-caption" not in "".join(x["user"] + x["system"] for x in r.asked())
    first = r.asked()[0]
    assert first["system"] == "You caption for mira_v1. Folder 2026-12-20-mira v1."
    assert first["temperature"] == 0.7 and first["max_tokens"] == 300 and first["thinking"] is True
    assert r.caption("0001") == "mira_v1, smiling, in the garden"  # the user's correction, as it is


@win_only
def test_corrected_captions_are_not_asked_and_unticked_and_unreadable_ones_are_left_out_with_reasons(ran):
    r = ran("end")
    assert r.count("0001") == 0 and r.count("0006") == 0 and r.count("0007") == 0 and r.count("0008") == 0
    why = reasons(r)
    assert why["0006"] == "left out by you"
    assert why["0007"] == "This kind of file cannot be captioned."
    assert why["0008"] == "The picture could not be read."
    assert why["0004"] == "The model could not caption this picture."  # 1 of 5 asked failed: fewer than half
    assert set(why) == {"0004", "0006", "0007", "0008"}


@win_only
def test_flagged_captions_are_written_again_once_and_the_rest_are_not(ran):
    r = ran("end")
    assert r.count("0005") == 1 and r.count("0002") == 2 and r.count("0003") == 2 and r.count("0009") == 2
    assert r.item("0002")["caption"]["problems"] == []  # the second try was good
    assert r.caption("0002").startswith("mira_v1, ID=0002")
    assert r.item("0003")["caption"]["problems"] == ["Looks like a refusal, not a caption."]  # still flagged, said so
    assert r.item("0009")["caption"]["problems"] == ["Cut off at the token limit."]  # the model stopped at the limit
    assert r.item("0005")["caption"]["problems"] == [] and r.item("0001")["caption"]["problems"] == []
    assert any("written again" in e["message"] for e in r.events("note"))


@win_only
def test_no_key_or_token_in_any_line_and_nothing_is_left_running(ran):
    r = ran("end")
    text = json.dumps(r.out_lines) + r.stderr()
    assert not any(s in text for s in SECRETS)
    assert r.nothing_left()
    assert [e["event"] for e in r.out_lines][-1] == "done"
    ids = {e["id"] for e in r.events("item")}
    assert ids == {f"{n:04d}" for n in range(1, 10)} - {"0006"}  # announced, done or left out (the unticked one only in the result)


@win_only
def test_items_jsonl_has_the_contracts_first_line_and_one_line_for_each_finished_picture(ran):
    r = ran("end")
    log = [json.loads(x) for x in (r.out / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    assert log[0]["contract"] == 1 and len(log[0]["work"]) == 64
    assert {x["id"] for x in log[1:]} == {f"{n:04d}" for n in range(1, 10)} - {"0006"}
    assert all(x["source"] == hashlib.sha256(r.sources[x["id"]]).hexdigest() for x in log[1:])  # what Resume checks


# ---- stop and resume -------------------------------------------------------------------------------------------------
@win_only
def test_stopped_in_the_middle_and_resumed_without_doing_a_picture_again(ran):
    r = ran("stop_resume")
    assert r.code1 == 3, r.stderr()[-3000:]
    assert r.gone1 and not r.result1
    assert 4 <= len(r.items1) - 1 < 8  # some were finished, not all
    assert r.code2 == 0, r.stderr()[-3000:]
    assert rj.result_ok(r.result()) and [i["state"] for i in r.result()["items"]] == ["left-out"] + ["done"] * 7
    ids = [x["id"] for x in r.asked()]
    assert sorted(ids) == [f"{n:04d}" for n in range(2, 9)]  # the counter: every picture was asked exactly once, over both starts
    first = {json.loads(x)["id"] for x in r.items1[1:]}
    assert not first & {e["id"] for e in r.events("item")}  # the second start announced only what was left
    assert r.nothing_left()


@win_only
def test_stdin_closed_ends_the_step_as_a_stop_and_ends_the_server(ran):
    r = ran("stdin")
    assert r.code == 3 and r.gone
    assert not (r.out / "result.json").exists()


@win_only
def test_ended_by_force_leaves_nothing_of_what_it_started(ran):
    r = ran("force")
    assert r.code != 0 and r.gone
    assert not (r.out / "result.json").exists()


@win_only
def test_a_stop_waits_for_a_request_in_flight_then_ends_the_server(ran):
    r = ran("hang")
    assert r.code == 3 and r.gone
    assert 35 <= r.waited <= 60, r.waited  # the request never comes back: 40 seconds, then the server goes
    assert [i["id"] for i in (json.loads(x) for x in (r.out / "items.jsonl").read_text(encoding="utf-8").splitlines()[1:])] == ["0001", "0002"]


# ---- the server ------------------------------------------------------------------------------------------------------
@win_only
def test_a_server_that_does_not_start_is_started_once_more(ran):
    r = ran("start_once")
    assert r.code == 0, r.stderr()[-3000:]
    assert any("once more" in e["message"] for e in r.events("note"))
    assert r.nothing_left()


@win_only
def test_a_server_that_never_starts_ends_the_step_as_failed_with_retry(ran):
    r = ran("start_never")
    assert r.code == 2 and r.gone
    e = r.last_event()
    assert e["event"] == "error" and e["code"] == "failed" and e["retry"] is True and "second try" in e["message"]


@win_only
def test_a_server_that_dies_is_started_again_and_the_rest_is_captioned(ran):
    r = ran("dies_once")
    assert r.code == 0, r.stderr()[-3000:]
    assert {i["state"] for i in r.result()["items"]} == {"done"}
    assert any("started again" in e["message"] for e in r.events("note"))
    assert r.nothing_left()


@win_only
def test_a_server_that_dies_twice_ends_the_step_as_failed_with_retry(ran):
    r = ran("dies_twice")
    assert r.code == 2 and r.gone
    e = r.last_event()
    assert e["event"] == "error" and e["code"] == "failed" and e["retry"] is True


@win_only
def test_more_than_half_of_the_pictures_failing_ends_the_step(ran):
    r = ran("too_many")
    assert r.code == 2 and r.gone
    e = r.last_event()
    assert e["event"] == "error" and e["code"] == "failed" and not (r.out / "result.json").exists()
    assert not any(json.loads(x).get("state") == "left-out" for x in
                   (r.out / "items.jsonl").read_text(encoding="utf-8").splitlines()[1:])  # a later start tries them again


@win_only
def test_a_request_for_a_rental_is_refused_as_a_bad_request(ran):
    r = ran("vast")
    e = r.last_event()
    assert r.code == 2 and e["event"] == "error" and e["code"] == "bad-request"
    assert not r.asked()


# ---- options and check -----------------------------------------------------------------------------------------------
def test_options_lists_the_saved_prompts_with_their_whole_value_and_writes_nothing(ran):
    out = ran("later")
    code, lines, seconds = out["options"]
    assert code == 0 and seconds < 10 and lines[-1] == {"event": "done"}
    got = [p for e in lines if e["event"] == "options" for p in e["lists"].get("prompt", [])]
    assert [p["name"] for p in got] == [p["name"] for p in config.DEFAULT_PROMPTS]  # no prompts.json: the built-in ones
    value = got[0]["value"]
    assert set(value) == {"system", "user", "temperature", "max_tokens", "max_image_side", "disable_thinking",
                          "thinking_budget", "single_line", "prefix", "suffix"}
    assert not any(s in json.dumps(lines) for s in SECRETS)
    assert out["written"] is False
    jobs.prompt_value(value)  # what it offers, the request accepts


def test_check_later_and_with_a_real_input_have_no_problem_of_the_app_and_say_what_is_needed(ran):
    out = ran("later")
    for name in ("later", "real"):
        code, events, seconds, lines = out[name]
        assert code == 0 and seconds < 30 and len(events) == 1 and lines[-1] == {"event": "done"}
        e = events[0]
        # (the card of the request is not in this PC: the shared part says so, and nothing else is wrong)
        assert [p["code"] for p in e["problems"]] in ([], ["missing"])
        assert all(p["message"].startswith("The graphics card") for p in e["problems"])
        assert e["needs"]["vramMb"] >= 1024 and e["needs"]["diskMb"] >= 64
    assert out["real"][1][0]["needs"]["diskMb"] >= out["later"][1][0]["needs"]["diskMb"]


def test_check_names_what_is_missing_in_plain_sentences(ran):
    out = ran("later")

    def mine(name):
        return [(p["code"], p["message"]) for p in out[name][1][0]["problems"] if not p["message"].startswith("The graphics card")]
    assert mine("model gone") == [("missing", "The Captioner has no model file set, or the file is gone.")]
    assert mine("mmproj gone") == [("missing", "The vision file (mmproj) set in the Captioner is gone.")]
    assert mine("no server")[0][0] == "missing" and "llama-server" in mine("no server")[0][1]
    assert mine("external")[0][0] == "failed" and "server of its own" in mine("external")[0][1]
    assert mine("bad prompt")[0][0] == "bad-request" and "temperature" in mine("bad prompt")[0][1]
    assert mine("unknown field")[0][0] == "bad-request" and "does not know" in mine("unknown field")[0][1]


# ---- the pieces ------------------------------------------------------------------------------------------------------
def test_the_prompt_value_must_be_whole_and_known():
    ok = jobs.prompt_value({"system": "s", "user": "u"})
    assert ok["temperature"] == config.DEFAULT_SETTINGS["temperature"] and ok["single_line"] is True  # the app's defaults
    for bad in ("text", None, {"system": "s"}, {"system": "s", "user": 3}, {"system": "s", "user": "u", "x": 1},
                {"system": "s", "user": "u", "max_tokens": 1.5}, {"system": "s", "user": "u", "max_tokens": True},
                {"system": "s", "user": "u", "disable_thinking": "yes"}, {"system": "s", "user": "u", "temperature": float("nan")},
                {"system": "s", "user": "u", "max_image_side": 100}):
        with pytest.raises(rj.JobError) as e:
            jobs.prompt_value(bad)
        assert e.value.code == "bad-request" and e.value.message.endswith(".")


def test_options_and_check_read_without_repairing_a_broken_file(tmp_path, monkeypatch):
    broken = tmp_path / "settings.json"
    broken.write_text("{ not json", encoding="utf-8")
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps([{"name": "Mine", "system": "S", "user": "U"}, {"name": 3}]), encoding="utf-8")
    monkeypatch.setattr(config, "SETTINGS_FILE", broken)
    monkeypatch.setattr(config, "PROMPTS_FILE", prompts)
    got = jobs.Caption().options()["prompt"]
    assert [p["name"] for p in got] == ["Mine"] and got[0]["value"]["system"] == "S"
    assert broken.read_text(encoding="utf-8") == "{ not json"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["prompts.json", "settings.json"]  # nothing set aside, nothing made


def test_a_llama_server_that_is_gone_falls_back_to_the_copy_in_the_apps_folder(tmp_path, monkeypatch):
    here = tmp_path / "app" / "llama.cpp"
    here.mkdir(parents=True)
    exe = here / "llama-server.exe"
    exe.write_bytes(b"x")
    assert config.find_llama_server(str(tmp_path / "app")) == str(exe)
    beside = tmp_path / "llama.cpp"
    beside.mkdir()
    (beside / "llama-server.exe").write_bytes(b"x")
    assert config.find_llama_server(str(tmp_path / "app")) == str(beside / "llama-server.exe")  # beside the app's folder first, as before
    monkeypatch.setattr(config, "find_llama_server", lambda base=None: str(exe))
    assert jobs.llama_server({"llama_server": str(tmp_path / "gone.exe")}) == str(exe)
    assert jobs.llama_server({"llama_server": str(exe)}) == str(exe)
    monkeypatch.setattr(config, "find_llama_server", lambda base=None: "")
    assert jobs.llama_server({"llama_server": ""}) == ""


def test_the_settings_dialog_still_finds_the_server_the_way_it_did(monkeypatch):
    from captioner import settings_dialog
    seen = []
    monkeypatch.setattr(config, "find_llama_server", lambda base=None: seen.append(base) or "found")
    assert settings_dialog.find_llama_server() == "found"
    assert seen == [os.path.dirname(os.path.abspath(sys.argv[0]))]


def test_the_vram_estimate_covers_the_files_and_the_context_and_leans_high():
    gb = 2 ** 30
    small = jobs.vram_mb(5 * gb, 1 * gb, 4096)
    assert small >= 5 * 1024 + 1024 + 4096 * 0.15  # files and the cache at its lowest guess
    assert jobs.vram_mb(5 * gb, 1 * gb, 8192) > small and jobs.vram_mb(10 * gb, 1 * gb, 4096) > small
    assert 7000 <= small <= 9500  # an 8B model at 4 bits with a 4096 context takes about 6.5 GB: a margin on top, not a multiple


def test_rulz_jobs_json_names_the_kind():
    assert json.loads((APP / "rulz-jobs.json").read_text(encoding="utf-8")) == {"version": 1, "kinds": ["caption", "rental-end"]}
