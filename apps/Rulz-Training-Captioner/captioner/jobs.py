"""The Captioner's job command: the step `caption` of a workflow, without a window, on this PC or on a rented vast.ai
machine (jobs_vast.py), and `rental-end`, what becomes of such machines (jobs_end.py). The rules are docs/job-contract.md and
docs/workflow-steps.md in the suite repository.

    python -m captioner.jobs options --kind caption
    python -m captioner.jobs check   --kind caption --request REQ.json
    python -m captioner.jobs run     --kind caption --request REQ.json --out DIR --watch-stdin

On this PC the model server and the engine are the window's own (backend.ServerManager and backend.CaptionEngine), run under a
QCoreApplication with no widgets. options and check only read the app's files, and never write them (load_settings and
load_prompts repair and create files, so this module has its own reader). Heavy libraries are imported inside methods."""
from __future__ import annotations

import json
import math
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

from . import __version__, config, rulz_job as rj

STOP_WAIT = 40.0  # seconds a stopped job waits for the requests in flight, then its server is ended
ALL_FAILED = 3  # when more pictures than this were asked for and every one failed, it is the model
MIN_SERVER_MB = 1024  # compute buffers and the picture encoder, on top of the files and the context
_WORDS = {"system": "the prompt text", "user": "the prompt text", "temperature": "the temperature",
          "max_tokens": "the longest caption", "max_image_side": "the largest picture side",
          "disable_thinking": "the thinking switch", "thinking_budget": "the thinking budget",
          "single_line": "the one-line switch", "prefix": "the text before each caption",
          "suffix": "the text after each caption"}
_NUMBERS = {"temperature": (0, 2, False), "max_tokens": (16, 8192, True), "max_image_side": (256, 4096, True),
            "thinking_budget": (-1, 32768, True)}  # low, high, whole numbers only
_FLAGS = ("disable_thinking", "single_line")
_TEXTS = ("system", "user", "prefix", "suffix")


def read_settings() -> dict:
    """The app's settings as load_settings gives them (defaults, then the saved values of the right type), but
    nothing is repaired, set aside or written."""
    s = dict(config.DEFAULT_SETTINGS)
    try:
        with open(config.SETTINGS_FILE, "r", encoding="utf-8-sig") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        saved = None
    if isinstance(saved, dict):
        for k, v in saved.items():
            if k in config.DEFAULT_SETTINGS and config._fits(v, config.DEFAULT_SETTINGS[k]):
                s[k] = v
    return s


def read_prompts() -> list[dict]:
    """The saved prompts, or the built-in ones when there is no usable file. Never writes."""
    try:
        with open(config.PROMPTS_FILE, "r", encoding="utf-8-sig") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        saved = None
    found = [p for p in map(config._prompt, saved) if p] if isinstance(saved, list) else []
    return found or [dict(p) for p in config.DEFAULT_PROMPTS]


def _clamp(key: str, v):
    low, high, whole = _NUMBERS[key]
    v = min(high, max(low, v))
    return int(round(v)) if whole else float(v)


def shape(s: dict) -> dict:
    """What the app's settings put into a prompt's value besides its two texts."""
    out = {k: _clamp(k, s[k]) for k in _NUMBERS if k != "thinking_budget"}
    out.update(disable_thinking=bool(s["disable_thinking"]), thinking_budget=_clamp("thinking_budget", s["thinking_budget"]),
               single_line=bool(s["single_line"]), prefix=str(s["prefix"])[:2000], suffix=str(s["suffix"])[:2000])
    return out


def prompt_value(v) -> dict:
    """The whole value of a prompt of the request, checked. `system` and `user` must be there; what is left out of
    the rest is the app's built-in default (never the user's own settings, so a workflow stays what was approved)."""
    bad = rj.JobError("bad-request", "The prompt of this step is not one the Captioner can use.")
    if not isinstance(v, dict) or not isinstance(v.get("system"), str) or not isinstance(v.get("user"), str):
        raise bad
    out = shape(dict(config.DEFAULT_SETTINGS))
    for k, x in v.items():
        if k not in _WORDS:
            raise rj.JobError("bad-request", "The prompt of this step has a setting the Captioner does not know.")
        if k in _TEXTS:
            ok = isinstance(x, str) and len(x) <= (2000 if k in ("prefix", "suffix") else 50000)
        elif k in _FLAGS:
            ok = isinstance(x, bool)
        else:
            low, high, whole = _NUMBERS[k]
            ok = type(x) in (int, float) and low <= x <= high and (not whole or float(x).is_integer())
        if not ok:
            raise rj.JobError("bad-request", f"The prompt of this step has a value that does not fit: {_WORDS[k]}.")
        out[k] = x if k in _TEXTS or k in _FLAGS else (int(x) if _NUMBERS[k][2] else float(x))
    out["system"], out["user"] = v["system"], v["user"]
    return out


def llama_server(s: dict) -> str:
    """The llama-server to start: the one set in the app, else the copy in the app's folder or on PATH ("" when none)."""
    return s["llama_server"] if s["llama_server"] and os.path.isfile(s["llama_server"]) else config.find_llama_server()


def vram_mb(model_bytes: int, mmproj_bytes: int, tokens: int) -> int:
    """What the server needs on the card: the model file, the projector file, the context (key/value cache) and a fixed
    margin. The cache per token is not known without opening the model, so it is guessed from the model's size
    (0.15 MB, plus 0.01 MB for each GB) and sits above what the usual models need: the estimate is meant to be high."""
    model_mb, mmproj_mb = model_bytes / 2 ** 20, mmproj_bytes / 2 ** 20
    return math.ceil(model_mb + mmproj_mb + tokens * (0.15 + 0.01 * model_mb / 1024) + MIN_SERVER_MB)


def _size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _model_size(path: str) -> int:
    """The model file's bytes, with all parts of a split model (name-00001-of-00003.gguf): the server loads them all."""
    m = re.search(r"-\d{5}-of-(\d{5})(\.gguf)$", path, re.I)
    if not m:
        return _size(path)
    return sum(_size(f"{path[:m.start()]}-{i:05d}-of-{m[1]}{m[2]}") for i in range(1, int(m[1]) + 1))


def _qt():
    """A QCoreApplication (the image plug-ins need one), no widgets, no window."""
    from PySide6.QtCore import QCoreApplication
    return QCoreApplication.instance() or QCoreApplication(sys.argv[:1])


def _log(line: str) -> None:
    print(config.SECRET_ARGS.sub(r"\1***", str(line)), file=sys.stderr, flush=True)


def _sentence(text: str) -> str:
    text = " ".join(str(text).split())
    text = text[:1].upper() + text[1:]
    return text if text[-1:] in ".!?)" or not text else text + "."


def _reason(err: str) -> str:
    from . import backend
    if err.startswith("Could not read image"):
        return "The picture could not be read."
    if err.startswith(backend.OUT_OF_TOKENS[:20]):
        return "The model ran out of room before it wrote a caption."
    if "empty caption" in err:
        return "The model wrote no caption for this picture."
    return "The model could not caption this picture."


class Caption(rj.Step):
    kind = "caption"

    def needs_card(self, request: dict) -> bool:
        return True

    def can_rent(self, request: dict) -> bool:
        return True

    def options(self) -> dict:
        from . import jobs_vast
        s = read_settings()
        extra = shape(s)
        return {"prompt": [{"name": p["name"], "value": {"system": p["system"], "user": p["user"], **extra}}
                           for p in read_prompts()], "model": jobs_vast.model_options()}

    def check(self, request: dict, source) -> rj.Check:
        problems, prompt = [], None
        try:
            prompt = prompt_value(request["settings"]["prompt"]["value"])
        except rj.JobError as e:
            problems.append((e.code, e.message))
        s = read_settings()
        if (request.get("where") or {}).get("place") == "vast":
            from . import jobs_vast
            c = jobs_vast.check(request, source, prompt, s)
            return rj.Check(problems + list(c.problems), vram_mb=c.vram_mb, disk_mb=c.disk_mb)
        if s["backend"] != "managed":
            problems.append(("failed", "The Captioner is set to use a server of its own, so it cannot put a model on the "
                                       "graphics card of a workflow."))
            return rj.Check(problems)
        if not llama_server(s):
            problems.append(("missing", "llama-server is not set up in the Captioner yet."))
        if not (s["model"] and os.path.isfile(s["model"])):
            problems.append(("missing", "The Captioner has no model file set, or the file is gone."))
        if s["mmproj"] and not os.path.isfile(s["mmproj"]):
            problems.append(("missing", "The vision file (mmproj) set in the Captioner is gone."))
        tokens = int(s["ctx_size"]) * max(1, int(s["slots_per_server"]))
        need = vram_mb(_model_size(s["model"]), _size(s["mmproj"]) if s["mmproj"] else 0, tokens)
        pictures = 0
        if source is not None:
            for item in source.items:
                pictures += _size(str(source.folder.joinpath(*item.file.split("/"))))
        return rj.Check(problems, vram_mb=need, disk_mb=math.ceil(pictures * 1.05 / 2 ** 20) + 64)

    def run(self, job: rj.Job) -> dict:
        prompt = prompt_value(job.settings["prompt"]["value"])
        s = read_settings()
        if job.request["where"]["place"] == "vast":
            from . import jobs_vast
            _qt()
            return jobs_vast.run(job, prompt, s)
        if s["backend"] != "managed":
            raise rj.JobError("failed", "The Captioner is set to use a server of its own, so it cannot put a model on the "
                                        "graphics card of a workflow.")
        exe = llama_server(s)
        if not exe:
            raise rj.JobError("missing", "llama-server is not set up in the Captioner yet.")
        if not (s["model"] and os.path.isfile(s["model"])):
            raise rj.JobError("missing", "The Captioner has no model file set, or the file is gone.")
        if s["mmproj"] and not os.path.isfile(s["mmproj"]):
            raise rj.JobError("missing", "The vision file (mmproj) set in the Captioner is gone.")
        _qt()
        _Captions(job, prompt, job.settings["trigger"], dict(s, llama_server=exe)).go()
        return {}

    def end(self, job: rj.Job) -> None:
        """Only a rented machine is a long job: on this PC nothing outlives the command."""
        if job.request["where"]["place"] != "vast":
            return super().end(job)
        from . import jobs_vast
        jobs_vast.end(job)


class RentalEnd(rj.Step):
    kind = "rental-end"

    def run(self, job: rj.Job) -> dict:
        from . import jobs_end
        return jobs_end.run(job)

    def end(self, job: rj.Job) -> None:
        from . import jobs_end
        jobs_end.end(job)


class _Rec:
    """One picture with its caption."""

    def __init__(self, item, corrected: bool):
        self.item, self.corrected = item, corrected
        self.img = item.id + Path(item.file).suffix.lower()
        self.txt = item.id + ".txt"
        self.text: str | None = None
        self.info = None  # check.inspect's answer
        self.issues: list[tuple[str, str]] = []
        self.cut = False  # the model stopped at the token limit
        self.asked = False  # written again once already
        self.recorded: list[str] | None = None  # the problems of the last line in items.jsonl


class _Captions:
    def __init__(self, job: rj.Job, prompt: dict, trigger: str, s: dict):
        from .placeholders import _words
        self.job, self.trigger = job, trigger
        folder = _words(str(job.request["workflow"]))  # {folder} is the workflow's name, not the name of --out
        fill = lambda t: t.replace("{folder}", folder)  # noqa: E731
        self.system, self.user = fill(prompt["system"]), fill(prompt["user"])
        self.s = dict(s, gpus=[job.gpu], gpu_mode="parallel", tensor_split="", trigger=trigger,
                      temperature=prompt["temperature"], max_tokens=prompt["max_tokens"],
                      max_image_side=prompt["max_image_side"], disable_thinking=prompt["disable_thinking"],
                      thinking_budget=prompt["thinking_budget"], single_line=prompt["single_line"],
                      prefix=fill(prompt["prefix"]), suffix=fill(prompt["suffix"]), folder_settings={},
                      slots_per_server=max(1, int(s["slots_per_server"])))
        self.recs: list[_Rec] = []
        self.sm = None
        self.eps: list = []
        self.deaths = 0
        self.total = len(job.source.items)
        self.count = 0  # pictures dealt with, for the progress line
        self.first = 0  # ... and how many were already dealt with when this start began
        self.began = time.monotonic()
        self.fresh: set[str] = set()  # pictures whose newest caption came from the pass that runs
        self.refused: set[str] = set()  # pictures an earlier start failed on when it failed on all it asked
        self.state = job.work / "captioner.json"  # what Resume needs besides items.jsonl

    # -- what Resume keeps
    def _load_state(self) -> tuple[set, set]:
        try:
            data = json.loads(self.state.read_text(encoding="utf-8"))
            self.refused = set(map(str, data.get("refused", [])))
            return set(map(str, data.get("asked", []))), set(map(str, data.get("cut", [])))
        except (OSError, ValueError, AttributeError):
            return set(), set()

    def _save_state(self) -> None:
        data = {"asked": [r.item.id for r in self.recs if r.asked], "cut": [r.item.id for r in self.recs if r.cut],
                "refused": sorted(self.refused)}
        rj._write_file(self.state, json.dumps(data).encode("utf-8"))  # tries again while a scanner has it open

    # -- the work
    def go(self) -> None:
        try:
            self._go()
        finally:
            self._stop_servers()

    def _place(self, rec: _Rec) -> bool:
        """Copy the picture into --out, where it is captioned. False when it can't be read. A function of its own, so
        that the last picture's bytes are let go here and not held for as long as the job captions."""
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice
        from PySide6.QtGui import QImageReader
        data = self.job.source.read(rec.item)
        held = QByteArray(data)
        buf = QBuffer(held)
        buf.open(QIODevice.ReadOnly)
        if not QImageReader(buf).canRead():
            return False
        self.job.place(rec.img, data)
        return True

    def _go(self) -> None:
        from . import backend
        backend.allow_large_images()
        job = self.job
        asked, cut = self._load_state()
        self.count = self.first = sum(1 for i in job.source.items if i.id in job.finished)
        todo: list[_Rec] = []
        for item in job.source.items:
            job.check_stop()
            old = job.finished.get(item.id)
            if old is not None and old["state"] == "left-out":
                continue
            rec = _Rec(item, item.correction is not None)
            rec.asked, rec.cut = item.id in asked, item.id in cut
            if old is not None:  # made by an earlier start, and still right
                rec.text = (job.out / old["caption"]["file"]).read_bytes().decode("utf-8", "replace")
                rec.recorded = list(old["caption"]["problems"])
                self.recs.append(rec)
                continue
            if Path(item.file).suffix.lower() not in config.IMAGE_EXTS:
                self._left_out(item, "This kind of file cannot be captioned.")
                continue
            if not self._place(rec):
                self._left_out(item, "The picture could not be read.")
                continue
            self.recs.append(rec)
            if rec.corrected:  # the user's own words, as they are, without asking the model
                self._put(rec, item.correction)
                self._save(rec)
                self.count += 1
            else:
                todo.append(rec)
        self._progress()
        if todo:
            failed = self._ask(todo, "first")
            ids = {rec.item.id for rec in todo}
            if len(failed) == len(todo) > ALL_FAILED and not ids <= self.refused:
                # more likely the model than the pictures: left out now, a Resume with a working one would never ask
                # for them again. When that Resume fails on the same ones too, they are left out.
                self.refused = ids
                self._save_state()
                raise rj.JobError("failed",
                                  "The model could not caption any of the pictures that were left. Its log says why.")
            for rec, err in failed:
                self.recs.remove(rec)
                self._left_out(rec.item, _reason(err))
        self._review()
        again = [r for r in self.recs if r.issues and not r.corrected and not r.asked]
        if again:
            job.note(f"{len(again)} of the captions look wrong. They are written again, once.")
            self._ask(again, "again")
            self._review()
        for rec in self.recs:  # what the whole set showed that a caption alone did not
            if self._texts(rec) != rec.recorded:
                self._save(rec)

    def _left_out(self, item, reason: str) -> None:
        self.job.leave_out(item.id, reason, item)
        self.count += 1
        self._progress()

    # -- one caption
    def _inspect(self, rec: _Rec, text: str):
        from . import check, placeholders
        path = self.job.out / rec.img
        fill = lambda t: placeholders.fill(t, path, self.trigger)  # noqa: E731
        return check.inspect(text, None, fill(self.s["suffix"]), fill(self.s["prefix"]), (), None)

    def _merge(self, rec: _Rec, issues) -> list:
        """The check's findings, with the model's own "stopped at the token limit" first, as the window does."""
        return ([("cut", "cut off at the token limit")] if rec.cut else []) + [i for i in issues if not (rec.cut and i[0] == "cut")]

    def _put(self, rec: _Rec, text: str) -> None:
        """Writes `<id>.txt` as the window writes a caption (UTF-8, no end of line added)."""
        self.job.place(rec.txt, text.encode("utf-8"))
        rec.text = text
        rec.info = self._inspect(rec, text)
        rec.issues = self._merge(rec, rec.info[0])

    def _problems(self, rec: _Rec, info, cut: bool) -> int:
        """How many problems `rec` has among all captions with this text (its inspect answer) in place."""
        from . import check
        found = check.review([info if r is rec else r.info for r in self.recs])[self.recs.index(rec)]
        return len(found) + (cut and all(code != "cut" for code, _ in found))

    def _texts(self, rec: _Rec) -> list[str]:
        return [_sentence(m) for _, m in rec.issues][:20]

    def _save(self, rec: _Rec) -> None:
        rec.recorded = self._texts(rec)
        self.job.done(rec.item.id, rec.img, rec.item, caption=rec.txt, problems=rec.recorded)

    def _review(self) -> None:
        """Looks at all captions together (length, the same caption twice), as the window's check does."""
        from . import check
        for rec in self.recs:
            if rec.info is None:
                rec.info = self._inspect(rec, rec.text)
        for rec, found in zip(self.recs, check.review([r.info for r in self.recs])):
            rec.issues = self._merge(rec, found)

    def _progress(self) -> None:
        fresh, left = self.count - self.first, None
        if fresh > 0 and self.total > self.count:
            left = (time.monotonic() - self.began) / fresh * (self.total - self.count)
        self.job.progress("Captioning the pictures", done=self.count, total=self.total, seconds_left=left)

    # -- the model
    def _stop_servers(self) -> None:
        if self.sm is not None:
            self.sm.cancel()
            self.sm.stop()
        self.eps = []

    def _server(self) -> list:
        """The running server's endpoints. One that does not start is tried once more."""
        from . import backend
        if self.eps and self.sm is not None and self.sm.running():
            return self.eps
        job = self.job
        if self.sm is None:
            self.sm = backend.ServerManager()
        for attempt in (1, 2):
            job.progress("Loading the model onto the graphics card")
            self.s["base_port"] = rj.free_port()  # asked for right before each start: another program may take one
            ticket, box = self.sm.begin(), {}

            def start():
                try:
                    box["eps"] = self.sm.start(self.s, _log, ticket=ticket)
                except BaseException as e:  # noqa: BLE001
                    box["err"] = e
            t = threading.Thread(target=start, daemon=True)
            t.start()
            try:
                while t.is_alive():
                    job.check_stop()
                    time.sleep(0.2)
            except BaseException:
                self.sm.cancel()
                self.sm.stop()
                t.join(15)
                raise
            if "eps" in box:
                self.eps = box["eps"]
                return self.eps
            _log(f"The model server did not start: {box.get('err')}")
            if isinstance(box.get("err"), backend.StartCancelled):
                raise rj.Stopped()
            if attempt == 2:
                raise rj.JobError("failed", "The model server did not start, also not on a second try. Its log says why.",
                                  retry=True)
            job.note("The model server did not start. It is started once more.", "warning")
            job.wait(3)
        raise AssertionError("unreachable")

    def _ask(self, recs: list, phase: str) -> list:
        """Has the model caption `recs`. Phase "first": every caption is kept, and the pictures it fails on are answered
        as (rec, error). Phase "again": a new caption replaces the old one unless it has more problems. A server that
        stops answering is started once more."""
        from . import backend
        from PySide6.QtCore import Qt
        job = self.job
        run = {"pend": {str(job.out / r.img): r for r in recs}, "failed": [], "phase": phase, "old": {}}
        self.fresh = set()
        while run["pend"]:
            eps = self._server()
            q: queue.Queue = queue.Queue()
            eng = backend.CaptionEngine()
            D = Qt.DirectConnection  # the workers' threads only put into the queue: no event loop is needed
            eng.captioned.connect(lambda p, t: q.put(("ok", p, t)), D)
            eng.failed.connect(lambda p, e: q.put(("fail", p, e)), D)
            eng.warning.connect(lambda p, m: q.put(("warn", p, m)), D)
            eng.finished.connect(lambda: q.put(("fin", "", "")), D)
            eng.start(list(run["pend"]), eps, self.system, self.user, self.s)
            try:
                over = False
                while not over:
                    job.check_stop()
                    try:
                        ev = q.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    over = self._event(ev, run, eng)
            except BaseException as e:
                self._wind(eng, q, run, patient=isinstance(e, rj.Stopped))
                raise
            if not run["pend"]:
                break
            if eng.stop_reason:
                _log(eng.stop_reason)
            self.deaths += 1
            self._stop_servers()
            if self.deaths > 1:
                raise rj.JobError("failed", "The model server stopped answering twice, so the captions were not finished.",
                                  retry=True)
            job.note("The model server stopped answering. It is started again.", "warning")
        return run["failed"]

    def _event(self, ev, run: dict, eng) -> bool:
        kind, path, value = ev
        if kind == "fin":
            return True
        pend, rec = run["pend"], run["pend"].get(path)
        if kind == "warn":
            if rec is None and path in self.fresh:  # the caption just kept was cut off at the token limit
                rec = next((r for r in self.recs if str(self.job.out / r.img) == path), None)
                if rec is not None and not rec.cut:
                    old, was_cut = run["old"].get(path, (None, False))
                    if old is not None and (self._problems(rec, rec.info, True)
                                            > self._problems(rec, self._inspect(rec, old), was_cut)):
                        rec.cut = was_cut  # with this problem too it is worse than the one before, which comes back
                        self._put(rec, old)
                    else:
                        rec.cut = True
                        rec.issues = self._merge(rec, rec.info[0])
                    self._save_state()
                    self._save(rec)
            elif not path:
                _log(f"The model server reported: {value}")
            return False
        if rec is None:
            return False
        del pend[path]
        if kind == "fail":
            _log(f"No caption for {rec.img}: {value}")
            if run["phase"] == "first":
                run["failed"].append((rec, value))
                if len(run["failed"]) * 2 > self.total:  # of the whole step: a Resume may have only a few left
                    raise rj.JobError("failed", "The model could not caption most of the pictures. Its log says why.")
            return False
        if run["phase"] == "first":
            self._put(rec, value)
            self._save(rec)
            self.fresh.add(path)
            self.count += 1
            self._progress()
        else:  # written again: kept unless it has more problems than the one before
            rec.asked = True
            if self._problems(rec, self._inspect(rec, value), False) <= self._problems(rec, rec.info, rec.cut):
                run["old"][path] = rec.text, rec.cut  # the warning that the new one was cut off comes after it
                rec.cut = False
                self._put(rec, value)
                self._save(rec)
                self.fresh.add(path)
            self._save_state()
        return False

    def _wind(self, eng, q, run: dict, patient: bool) -> None:
        """A stop (or an error): no new picture is begun. A stop waits for the requests in flight, then ends the server."""
        eng.cancel()
        end = time.monotonic() + (STOP_WAIT if patient else 0)
        while eng.active and time.monotonic() < end:
            self._drain(q, run, eng, 0.2)
        self._stop_servers()
        self._drain(q, run, eng, 0)

    def _drain(self, q, run: dict, eng, wait: float) -> None:
        while True:
            try:
                ev = q.get(timeout=wait) if wait else q.get_nowait()
            except queue.Empty:
                return
            try:
                self._event(ev, run, eng)
            except Exception as e:  # noqa: BLE001  (the end that is under way matters more)
                _log(f"A result could not be kept while stopping: {e}")


if __name__ == "__main__":
    rj.main([Caption, RentalEnd], __version__)
