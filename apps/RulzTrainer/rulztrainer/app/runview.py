"""What the run page reads (docs/new-ui-contract.md, "Phase 2: Runs"): a run's cleaned status.json and its diffs, its
pictures, training maps, log, saved files and settings. Every function here reads files: call them off the event
loop. webui's own functions come through `Hooks` (probe_steps, sample_steps, job_loras ...); nothing here imports webui.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter, OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any

from rulztrainer import clarity, trainmaps

from . import jobs
from .runs import HISTORY_STATES, FolderRun, Run, contained, safe_parts, state_of, tail_lines
from .state import Hooks

ROOT = jobs.ROOT
URL = "/api/v1/runs/{id}/{kind}/{rel}"
PATH_KEYS = ("samples", "saved", "states", "images", "image")  # status keys whose strings are trainer paths
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
NEWEST_LIMIT = 120  # the Samples list
LOG_DEFAULT, LOG_MAX = 400, 2000
CONSOLE_LINES = 30
SLIDE_SEARCH = 512  # a capped list moves on by at most this many items between two looks
_ABS = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")
_PROBE_IMAGE = re.compile(r"step(?P<step>\d{6})_(?:(?P<person>[A-Za-z0-9]+)_)?(?P<kind>face|body)_(?P<seed>\d+)\.png$")
_SAMPLE_IMAGE = re.compile(r"step(\d{6})_(\d+)\.png$")


# ---------------------------------------------------------------- cleaning status.json


@lru_cache(maxsize=16384)
def _lexical(text: str, root: str, folder: str, real: str) -> str | None:
    """_relative's part that asks no disk: the path below folder (or real), None when its text is in neither. Kept: a
    long run's status.json lists thousands of pictures, the same ones at every poll."""
    joined = text if _ABS.match(text) else os.path.join(root, text)
    norm = os.path.normcase(os.path.normpath(joined))
    for base in (folder, real):
        b = os.path.normcase(os.path.normpath(base))
        if norm.startswith(b.rstrip("\\/") + os.sep):
            rel = os.path.normpath(joined)[len(os.path.normpath(base)) + 1:].replace("\\", "/")
            if safe_parts(rel) is not None:
                return rel
    return None


def _relative(value: str, folder: Path, real: Path, touched: list | None = None) -> str | None:
    """A path the trainer wrote, relative to the run's folder with forward slashes; None when it is outside it. A
    relative path is the trainer's own (relative to the app folder, where it ran). Lexical first (no disk access); then,
    for a run brought back from another computer, the last one or two parts when that file is in the folder (`touched`
    gets an item when the disk was asked)."""
    text = str(value)
    if not text or "\x00" in text:
        return None
    rel = _lexical(text, str(ROOT), str(folder), str(real))
    if rel is not None:
        return rel
    parts = [p for p in re.split(r"[\\/]+", text) if p]
    if touched is not None:
        touched.append(text)
    for n in (2, 1):
        if len(parts) >= n:
            rel = "/".join(parts[-n:])
            if safe_parts(rel) is not None and (contained(folder, rel) is not None
                                                or contained(folder, rel, want_dir=True) is not None):
                return rel
    return None


def clean_status(status: dict, folder: Path | None, rel_of=None, touched: list | None = None) -> dict:
    """status.json for the page: a number that is not finite becomes null; every path the trainer wrote (the known
    keys `samples`, `saved`, `states`, `images`, `image`, and any other absolute path) becomes relative to the run's
    folder, and one outside it is dropped (null; out of a list). rel_of(path) -> relative path | None: the mapping
    for a run whose folder is not on this computer (remoterun.remote_rel_of; folder is None then). touched: a list that
    gets an item for each path that was looked for on disk (not told by its text alone), for a caller that keeps the
    result."""
    try:
        real = Path(folder).resolve() if folder is not None else None
    except (OSError, RuntimeError):
        real = None

    def path_of(v: str):
        if rel_of is not None:
            return rel_of(v)
        return _relative(v, Path(folder), real or Path(folder), touched) if folder is not None else None

    def walk(v, pathy: bool = False):
        if isinstance(v, bool) or v is None:
            return v
        if isinstance(v, float):
            return v if math.isfinite(v) else None
        if isinstance(v, str):
            if pathy and "/" not in v and "\\" not in v:  # a bare file name (the watch tables' `image`): no folder in it
                return v if safe_parts(v) is not None else None
            return path_of(v) if (pathy or _ABS.match(v) and ("/" in v or "\\" in v)) else v
        if isinstance(v, list):
            return [x for x in (walk(i, pathy) for i in v) if not (pathy and x is None)]
        if isinstance(v, dict):
            return {k: walk(x, k in PATH_KEYS) for k, x in v.items()}
        return v

    return walk(status)  # type: ignore[return-value]


def slide_of(old: list, new: list):
    """(drop, append) when `new` is `old` moved on (its first `drop` items gone, `append` added at the end), else
    None. Only for a list that keeps most of what it had."""
    if not old or not new:
        return None
    n_old = len(old)
    first = new[0]
    for d in range(0, min(n_old, SLIDE_SEARCH) + 1):
        if d == n_old:
            return None  # nothing kept
        if old[d] != first:
            continue
        keep = n_old - d
        if keep <= len(new) and old[d:] == new[:keep]:
            return d, new[keep:]
    return None


def diff_status(old: dict, new: dict) -> dict:
    """The change from one status to the next over their top-level keys: {"set": {k: v}, "drop": [k], "slide": {k:
    {"drop": n, "append": [...]}}}. A list that moved on is a slide when that is smaller than sending it whole."""
    out: dict[str, Any] = {"set": {}, "drop": [], "slide": {}}
    for k, v in new.items():
        if k not in old:
            out["set"][k] = v
        elif old[k] != v:
            o = old[k]
            if isinstance(o, list) and isinstance(v, list):
                s = slide_of(o, v)
                if s is not None and s[0] + len(s[1]) < len(v):
                    out["slide"][k] = {"drop": s[0], "append": s[1]}
                    continue
            out["set"][k] = v
    out["drop"] = [k for k in old if k not in new]
    return out


def apply_diff(base: dict, diff: dict) -> dict:
    """What the page does with a diff (tests use it): the next status."""
    out = dict(base)
    out.update(diff.get("set") or {})
    for k in diff.get("drop") or []:
        out.pop(k, None)
    for k, s in (diff.get("slide") or {}).items():
        out[k] = list(out.get(k) or [])[s["drop"]:] + list(s["append"])
    return out


# ---------------------------------------------------------------- state of a run


def history_state(rec: dict | None, live: bool) -> tuple[str, bool]:
    """(state, interrupted) of a record: `running` only while the job runs; a record still saying running that is not
    live is stopped, interrupted. A record from a vast.ai instance keeps its own state (its run lives there)."""
    raw = str((rec or {}).get("state") or "")
    state = HISTORY_STATES.get(raw, "stopped")
    src = (rec or {}).get("source")
    if live:
        return "running", False
    if state == "running":
        if isinstance(src, dict) and src.get("kind") == "vast":
            return "running", False
        return "stopped", True
    return state, False


def run_state(run: Run, status: dict | None, live: bool | None = None) -> tuple[str, bool]:
    if run.kind == "fleet":
        return run.summary()["state"], False
    if run.kind == "queue":
        return "queued", False
    live = run.live() if live is None else live
    if live:
        return "running", False
    if run.record is not None:
        return history_state(run.record, False)
    if status:
        interrupted = not status.get("done") and not status.get("error")
        return state_of(status, False), bool(interrupted)
    return ("queued", False) if run.kind == "queue" else ("stopped", False)


def where_of(run: Run, instance_id=None) -> dict:
    if run.kind == "fleet":  # a fleet run is on a vast.ai instance by definition; it has no Previous Runs record
        fleet_rec = getattr(run, "_rec", None) or {}
        return {"place": "vast.ai", "detail": str(fleet_rec.get("gpu") or "")}
    rec = run.record or {}
    src = rec.get("source") if isinstance(rec.get("source"), dict) else {}
    if src.get("kind") == "vast":
        return {"place": "vast.ai", "detail": str(src.get("gpu") or "")}
    return {"place": "this PC", "detail": ""}


# ---------------------------------------------------------------- the status answer


def _record_view(rec: dict | None) -> dict | None:
    if rec is None:
        return None
    keep = ("id", "job", "label", "arch", "started", "updated", "state", "step", "total", "identity", "probes",
            "probe_raw", "sweeps", "clock", "clock_racers", "clock_of", "config", "maps", "source")
    out = {k: rec[k] for k in keep if k in rec}
    if "config" in out:
        from .draft import json_safe

        out["config"] = json_safe(out["config"])  # (a config file may hold .inf, which JSON has not)
    return out


def _record_with_clarity(record: dict | None, merged: list) -> dict | None:
    """The record view with the sidecar's clarity in every place the record carries probe numbers: probes (the series,
    and a race's per-configuration series under racers, built the way the likeness series are: every probe of the
    run together at the top) and probe_raw.records (matched by step and racer). Only what the record lacks is filled."""
    if record is None:
        return None
    from rulztrainer import history as H

    out = dict(record)
    raw = record.get("probe_raw") if isinstance(record.get("probe_raw"), dict) else None
    names = list((raw or {}).get("names") or [])
    series = H.probe_series(merged, names)
    probes = record.get("probes")
    if isinstance(probes, dict):
        probes = dict(probes)
        for k in ("face_clarity", "body_clarity"):
            if k not in probes and series.get(k):
                probes[k] = series[k]
        probe_racer = H.probe_racer

        def area_of(rows):
            area = clarity.series_of(rows)["clarity_area"]
            return area if any(area.values()) else None

        if "clarity_area" not in probes:
            # a race's top level is its after-race (plain) rows, each configuration's its own (under racers); a
            # configuration's own view, or a plain run, is every row it has
            area = area_of([r for r in merged if probe_racer(r, names) == ""] if names else merged)
            if area:
                probes["clarity_area"] = area
        if isinstance(probes.get("racers"), dict):
            racers = {}
            for name, own in probes["racers"].items():
                if not isinstance(own, dict):
                    racers[name] = own
                    continue
                mine = (series.get("racers") or {}).get(name) or {}
                add = {k: mine[k] for k in ("face_clarity", "body_clarity") if k not in own and mine.get(k)}
                if "clarity_area" not in own:
                    area = area_of([r for r in merged if probe_racer(r, names) == ("" if name == "winner" else name)])
                    if area:
                        add["clarity_area"] = area
                racers[name] = {**own, **add} if add else own
            probes["racers"] = racers
        out["probes"] = probes
    if raw is not None and isinstance(raw.get("records"), list):
        fresh = {}
        for e in H.probe_raw({"probes": merged, "race": {"names": names}}).get("records") or []:
            fresh[(e.get("step"), e.get("racer", ""))] = e
        recs = []
        for e in raw["records"]:
            f = fresh.get((e.get("step"), e.get("racer", ""))) if isinstance(e, dict) else None
            add = {k: f[k] for k in clarity.FIELDS if f and f.get(k) is not None and e.get(k) is None}
            recs.append({**e, **add} if add else e)
        out["probe_raw"] = {**raw, "records": recs}
    return out


def notes_of(hooks: Hooks, status: dict | None, live: bool) -> dict:
    st = status or {}

    def call(fn, *a, default=""):
        try:
            return fn(*a) if fn is not None else default
        except Exception:  # noqa: BLE001  (one note that cannot be made must not break the answer)
            return default

    rw = st.get("region_watch")
    region = ""
    if isinstance(rw, dict) and rw:
        from rulztrainer.regionwatch import describe

        region = call(describe, rw)
        if region:
            region = f"Epoch {rw.get('epoch')} (step {rw.get('step')}): {region}"
    sg = call(hooks.second_gpu_text, st.get("second_gpu"), live, time.time(), default=None)
    return {"near_duplicates": call(hooks.near_duplicate_note, st.get("near_duplicates")) if st.get("near_duplicates")
            else "", "working_rate": call(hooks.working_rate_text, st) if st else "", "region_watch": region,
            "second_gpu": sg}


ANSWERS_KEEP = 8  # runs whose answer is kept, for each kind of answer
ANSWERS_HOLD = 30.0  # seconds: a kept answer is made again after this long whatever the files say (a backstop)


def file_stamp(path) -> tuple | None:
    """(change time, size, file id) of a file, None when it is not there. The trainer and the history write a file whole
    and move it into place, which gives it a new file id: a rewrite within one clock tick and to the same size shows."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size, st.st_ino


class _Kept:
    """A few answers about runs that are not running, each with the stamps of the files it was made from and the record
    it was made from. Bounded, and safe for several threads; get() gives an answer only while all of those are the
    same."""

    def __init__(self, keep: int = ANSWERS_KEEP):
        self._keep = keep
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, stamps, record=None):
        with self._lock:
            kept = self._items.get(key)
            if kept is None or kept[0] != stamps or kept[1] is not record \
                    or time.monotonic() - kept[2] >= ANSWERS_HOLD:
                return None
            self._items.move_to_end(key)
            return kept[3]

    def put(self, key, stamps, record, value) -> None:
        with self._lock:
            self._items[key] = (stamps, record, time.monotonic(), value)
            self._items.move_to_end(key)
            while len(self._items) > self._keep:
                self._items.popitem(last=False)


_kept_status, _kept_logs, _kept_counts = _Kept(), _Kept(), _Kept()


def _folder_run(run: Run, folder, live: bool) -> bool:
    """Is this a run whose answers are made of its folder's files alone, and not running (so kept ones stay true until
    a file changes)? A running run's files change at every step."""
    return (folder is not None and not live and isinstance(run, FolderRun) and not getattr(run, "subrun", False)
            and type(run).status is FolderRun.status)


def _status_parts(run: Run, folder, live: bool) -> tuple:
    """(raw status of this run or None, its cleaned status, its record's view): made again only when status.json,
    clarity.jsonl or the record changed for a run that is not running. What clean_status found out from the disk, not
    from the paths' text (a run brought back from another computer), is not kept."""
    keep = _folder_run(run, folder, live)
    if keep:
        try:
            real = str(Path(folder).resolve())
        except (OSError, RuntimeError):
            real = None
        where = Path(folder)
        stamps = (file_stamp(where / "status.json"), file_stamp(where / "clarity.jsonl"), real)
        hit = _kept_status.get(str(folder), stamps, run.record)
        if hit is not None:
            return hit
    raw = run.status() if folder is not None else None
    read = raw is not None
    if run.record is not None and folder is not None and raw is not None and not _holds(run, raw):
        raw = None  # the folder holds a later run: its status is not this run's
    record = _record_view(run.record)
    shown = raw
    if raw is not None and folder is not None and isinstance(raw.get("probes"), list):
        # clarity (clarity.py): a finished run measured later has its numbers in clarity.jsonl, not in its probes.
        # Merged into the raw rows, before clean_status drops the pictures that are gone: the sidecar's rows are
        # matched by the picture names as written
        merged = clarity.merged_records(folder, raw["probes"])
        if any(a is not b for a, b in zip(merged, raw["probes"])):
            shown = {**raw, "probes": merged}
    touched: list = []
    status = clean_status(shown, folder, touched=touched) if shown is not None else None
    if shown is not raw:
        record = _record_with_clarity(record, status["probes"])
    parts = (raw, status, record)
    if keep and read and stamps[0] is not None and not touched:
        _kept_status.put(str(folder), stamps, run.record, parts)
    return parts


def status_answer(run: Run, hooks: Hooks, cpu: bool = True) -> dict:
    """GET /api/v1/runs/{id}/status (a fleet run's: remoterun.status_answer). What is made of the run's files only (the
    cleaned status and the record's view) is kept for a run that is not running, and handed to every caller as it is:
    read it, never change it."""
    if run.kind == "fleet":
        from . import remoterun

        return remoterun.status_answer(run, hooks)
    folder = run.disk_folder()
    live = run.live()
    raw, status, record = _status_parts(run, folder, live)
    state, interrupted = run_state(run, raw, live)
    activity = None
    sub = getattr(run, "subrun", False)  # a race configuration: the race's activity line is not its own
    if sub:  # its own state (subruns.RaceConfigRun.run_state); live() stays the race's for the guards
        state = run.run_state(state)
        interrupted = interrupted and state not in ("finished", "stopped")
    if live and not sub and folder is not None and hooks.run_activity is not None and raw is not None:
        try:
            cpu_pct = hooks.job_cpu_percent() if (cpu and hooks.job_cpu_percent is not None) else None
            act = hooks.run_activity(folder, raw, time.time(), cpu_pct)
            activity = {"text": str(act.get("text") or ""), "line": str(act.get("line") or ""),
                        "stale": bool(act.get("stale"))}
        except Exception:  # noqa: BLE001
            activity = None
    queue_config = run.entry().get("config") if run.kind == "queue" and hasattr(run, "entry") else None
    return {"id": run.id, "canonical": run.canonical, "kind": run.kind, "state": state, "interrupted": interrupted,
            "where": where_of(run), "files": folder is not None and raw is not None, "status": status,
            "record": record, "activity": activity,
            "notes": notes_of(hooks, raw, live), **({"queued": True} if queue_config is not None else {}),
            **({"race_config": dict(run.info)} if sub else {})}


def _holds(run: Run, raw: dict) -> bool:
    """Does the folder's status.json belong to the run's record (its run_id, when it has one; a run downloaded from
    vast.ai holds its own folder: clarity.record_holds)?"""
    return clarity.record_holds(run.record, raw)


# ---------------------------------------------------------------- pictures


def _file_url(run: Run, rel: str, kept: bool = False) -> str:
    from urllib.parse import quote

    return f"/api/v1/runs/{quote(run.canonical, safe=':')}/{'kept' if kept else 'files'}/{quote(rel)}"


def _probe_scores(rec: dict | None, person: str) -> dict:
    if not rec:
        return {}
    src = rec
    if person:
        src = (rec.get("people") or {}).get(person) or {}
    norm = src.get("face_norm") is not None or src.get("body_norm") is not None
    out = {"face": src.get("face_norm") if norm else src.get("face"),
           "body": src.get("body_norm") if norm else src.get("body"), "combined": src.get("combined")}
    return {k: _round(v) for k, v in out.items() if v is not None}


def _round(v):
    return round(float(v), 1) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _sample_score(sc: dict | None):
    if not sc:
        return None
    for k in ("combined_norm", "combined_percent"):
        if sc.get(k) is not None:
            return _round(sc[k])
    return None


def _kept_pictures(run: Run) -> list[dict]:
    """The probes a record kept: [{"step", "summary", "images"}] from its probe_images (its copies, by file)."""
    rec = run.record or {}
    by_step: dict[int, list[dict]] = {}
    for e in rec.get("probe_images") or []:
        if not isinstance(e, dict) or not e.get("file"):
            continue
        rel = str(e["file"]).split("/", 1)[-1] if "/" in str(e["file"]) else str(e["file"])
        if safe_parts(rel) is None:
            continue
        img = {"url": _file_url(run, rel, True), "kind": e.get("kind"), "seed": e.get("seed")}
        if e.get("person"):
            img["person"] = e["person"]
        if e.get("racer"):
            img["racer"] = e["racer"]
        img.update(_probe_scores(e, ""))
        if isinstance(e.get("clarity"), (int, float)) and not isinstance(e.get("clarity"), bool):
            img["clarity"] = _round(e["clarity"])
            if e.get("clarity_area"):
                img["clarity_area"] = e["clarity_area"]
        by_step.setdefault(int(e.get("step") or 0), []).append(img)
    return [{"step": s, "summary": "", "images": by_step[s]} for s in sorted(by_step)]


def pictures_answer(run: Run, hooks: Hooks) -> dict:
    if run.kind == "fleet":
        from . import remoterun

        return remoterun.pictures_answer(run, hooks)
    folder = run.disk_folder()
    raw = run.status() if folder is not None else None
    if raw is not None and run.record is not None and not _holds(run, raw):
        raw = None
    if raw is None:
        kept = _kept_pictures(run) if run.record is not None and run.kept_folder() is not None else []
        out = {"source": "kept" if kept else "none", "probes": kept, "samples": [], "newest": []}
        out["rev"] = _hash(out)
        return out
    if isinstance(raw.get("probes"), list):  # (a sidecar's numbers too: clarity.py; merged before the missing files go)
        raw = {**raw, "probes": clarity.merged_records(folder, raw["probes"])}
    status = clean_status(raw, folder)
    from rulztrainer import history as H

    names = H.race_names(status)
    probes, samples = status.get("probes") or [], status.get("samples") or []
    by_image: dict[str, dict] = {}
    for rec in probes:
        for img in rec.get("images") or []:
            by_image[Path(img).name] = rec
    out_probes = []
    if hooks.probe_steps is not None:
        for step, (summary, items) in sorted(hooks.probe_steps(probes, names).items()):
            images = []
            for group, path, title, _scores in items:
                name = Path(path).name
                m = _PROBE_IMAGE.search(name)
                rec = by_image.get(name)
                img: dict[str, Any] = {"url": _file_url(run, path), "kind": m["kind"] if m else None,
                                       "seed": int(m["seed"]) if m else None}
                if m and m["person"]:
                    img["person"] = m["person"]
                if names:
                    img["racer"] = title
                if not m:
                    img["prompt"] = group or title
                img.update(_probe_scores(rec, m["person"] if m and m["person"] else ""))
                if m:
                    sharp = clarity.picture_of(rec, name, m["person"] or "")
                    if sharp is not None:  # clarity.py: this picture's index (and the area it was measured at)
                        img["clarity"] = _round(sharp[0])
                        if sharp[1]:
                            img["clarity_area"] = sharp[1]
                images.append(img)
            out_probes.append({"step": int(step), "summary": summary, "images": images})
    scores = status.get("face_scores") or []
    by_name = {Path(sc["image"]).name: sc for sc in scores if isinstance(sc, dict) and sc.get("image")}
    out_samples = []
    beside = _suffixes(folder)
    if hooks.sample_steps is not None:
        for step, (summary, items) in sorted(hooks.sample_steps(samples, scores, names).items()):
            images = []
            for group, path, title, _scores in items:
                media = _media(run, folder, path, hooks, beside)
                m = _SAMPLE_IMAGE.search(Path(path).name)
                img = {**media}
                if m:
                    img["prompt_index"] = int(m.group(2))
                if names:
                    img["racer"] = title
                score = _sample_score(by_name.get(Path(path).name))
                if score is not None:
                    img["score"] = score
                images.append(img)
            out_samples.append({"step": int(step), "summary": summary, "images": images})
    newest = _newest(run, folder, by_name, hooks, beside)
    own = getattr(run, "own_file", None)
    if getattr(run, "subrun", False) and own is not None:  # a race configuration: its own sample pictures only
        newest = [n for n in newest if own(f"samples/{n['name']}")]
    out = {"source": "folder", "probes": out_probes, "samples": out_samples, "newest": newest}
    out["rev"] = _hash(out)
    return out


def _suffixes(folder: Path) -> dict[str, int]:
    """{file name without its ending: how many files of samples/ have it}: a picture alone in it has no clip beside it.
    One listing instead of a few looks at the disk for each of a long run's pictures."""
    try:
        with os.scandir(Path(folder) / "samples") as it:
            return Counter(os.path.normcase(os.path.splitext(e.name)[0]) for e in it)
    except OSError:
        return {}


def _media(run: Run, folder: Path, rel: str, hooks: Hooks, beside: dict[str, int]) -> dict:
    """{"url", "media": image|video|clip, "poster"?} of a sample picture: its mp4 or animated webp beside it, else the
    still. beside: _suffixes of the folder."""
    still = {"url": _file_url(run, rel), "media": "image"}
    sub, _, name = rel.rpartition("/")
    if sub == "samples" and beside.get(os.path.normcase(os.path.splitext(name)[0]), 0) == 1:
        return still
    if hooks.sample_media is None or contained(folder, rel) is None:
        return still
    try:
        kind, shown = hooks.sample_media(Path(folder) / rel)
        shown_rel = Path(shown).relative_to(folder).as_posix()
    except Exception:  # noqa: BLE001
        return still
    if shown_rel == rel:
        return still
    return {"url": _file_url(run, shown_rel), "media": "video" if kind == "video" else "clip",
            "poster": _file_url(run, rel)}


def _newest(run: Run, folder: Path, by_name: dict, hooks: Hooks, beside: dict[str, int]) -> list[dict]:
    d = contained(folder, "samples", want_dir=True)
    if d is None:
        return []
    rows = []
    try:
        for e in os.scandir(d):
            if e.name.lower().endswith(".png") and e.is_file():
                rows.append((e.stat().st_mtime, e.name))
    except OSError:
        return []
    rows.sort(reverse=True)
    out = []
    for mtime, name in rows[:NEWEST_LIMIT]:
        item = {**_media(run, folder, f"samples/{name}", hooks, beside), "name": name, "modified": mtime}
        score = _sample_score(by_name.get(name))
        if score is not None:
            item["score"] = score
        out.append(item)
    return out


def _hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


def _picture_counts(run: Run, folder) -> tuple[int, int] | None:
    """(probe rows, sample rows) of the run's status.json, None without one. Kept by the file's stamp for a run that is
    not running: its status.json is read again only when it changed."""
    keep = isinstance(run, FolderRun) and _folder_run(run, folder, run.live())
    stamp = file_stamp(Path(folder) / "status.json") if keep else None
    if stamp is not None:
        hit = _kept_counts.get(str(folder), stamp)
        if hit is not None:
            return hit
    raw = run.status()
    if not isinstance(raw, dict):
        return None
    counts = (len(raw.get("probes") or []), len(raw.get("samples") or []))
    if stamp is not None:
        _kept_counts.put(str(folder), stamp, None, counts)
    return counts


def images_rev(run: Run, hooks: Hooks) -> str:
    """A cheap fingerprint of what the pictures, maps and saved files views show (the `run.images` topic): the
    folders' modification times, the maps files' sizes, the saved files' names and sizes. No pictures are listed."""
    if run.kind == "fleet":
        from . import remoterun

        return remoterun.images_rev(run)
    parts: list = [run.canonical]
    folder = run.disk_folder()
    stamps = []

    def stamp(path: Path):
        try:
            st = path.stat()
            return [path.name, st.st_mtime_ns, st.st_size]
        except OSError:
            return None

    if folder is not None:
        for sub in ("samples", "probes", "training_maps", "training_maps/maps.jsonl", "training_maps/probes.json",
                    "clarity.jsonl"):  # (a measure of the finished run's pictures changes what they show)
            stamps.append(stamp(Path(folder) / sub))
        try:
            stamps.append(sorted((p.name, p.stat().st_size) for p in Path(folder).glob("*.safetensors")))
        except OSError:
            pass
        counts = _picture_counts(run, folder)
        if counts is not None:
            stamps.append(list(counts))
    kept = run.kept_folder()
    if kept is not None:
        stamps.append(stamp(kept))
        stamps.append(stamp(kept / "maps" / "maps.jsonl"))
    parts.append(stamps)
    return _hash(parts)


# ---------------------------------------------------------------- training maps

_maps_cache: dict[str, tuple] = {}
_maps_lock = threading.Lock()
MAPS_CACHE_KEEP = 4


def _read_maps(d: Path) -> dict | None:
    """The maps of a folder holding probes.json and maps.jsonl (trainmaps.read's shape, for any folder)."""
    try:
        meta = json.loads((d / "probes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    by: dict[int, dict] = {}
    number = trainmaps.shared_floats()  # these maps stay in _maps_cache
    try:
        with open(d / "maps.jsonl", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line, parse_float=number)
                    by[int(row.get("step", 0))] = row
                except (ValueError, TypeError):
                    continue  # a line still being written
    except OSError:
        pass
    return {"probes": meta.get("probes") or [], "sigmas": meta.get("sigmas") or [0.25, 0.5, 0.75],
            "words": meta.get("words") or [],
            "captures": [{"step": s, "epoch": by[s].get("epoch"), "maps": by[s].get("maps") or {},
                          "bleed": by[s].get("bleed")} for s in sorted(by)],
            **({"sigma_labels": meta["sigma_labels"]} if meta.get("sigma_labels") else {})}


def maps_answer(run: Run, step: int | None = None) -> dict:
    """GET /api/v1/runs/{id}/maps: trainmaps.read's data with each picture's url. step: only that capture."""
    folder = run.disk_folder()
    raw = run.status() if folder is not None else None
    sources = []
    if folder is not None and (raw is None or run.record is None or _holds(run, raw)):
        sources.append((Path(folder) / "training_maps", False, "training_maps"))
    kept = run.kept_folder()
    if kept is not None:
        sources.append((kept / "maps", True, "maps"))
    for d, is_kept, sub in sources:
        sig = None
        try:
            sig = (str(d), (d / "probes.json").stat().st_mtime_ns, (d / "maps.jsonl").stat().st_mtime_ns,
                   (d / "maps.jsonl").stat().st_size)
        except OSError:
            continue
        with _maps_lock:
            hit = _maps_cache.get(str(d))
        if hit is not None and hit[0] == sig:
            data = hit[1]
        else:
            data = _read_maps(d)
            if data is None:
                continue
            with _maps_lock:
                if len(_maps_cache) >= MAPS_CACHE_KEEP:
                    _maps_cache.pop(next(iter(_maps_cache)))
                _maps_cache[str(d)] = (sig, data)
        probes = []
        for p in data["probes"]:
            item = dict(p)
            image = p.get("image")
            if isinstance(image, str) and safe_parts(image) is not None:
                item["url"] = _file_url(run, f"{sub}/{image}" if not is_kept else f"maps/{image}", is_kept)
            probes.append(item)
        caps = data["captures"]
        if step is not None:
            caps = [c for c in caps if c["step"] == step]
        return {"steps": [c["step"] for c in data["captures"]], "probes": probes, "sigmas": data["sigmas"],
                "words": data["words"], "captures": caps, "source": "kept" if is_kept else "folder",
                **({"sigma_labels": data["sigma_labels"]} if data.get("sigma_labels") else {})}
    return {"steps": [], "probes": [], "sigmas": [], "words": [], "captures": [], "source": "none"}


# ---------------------------------------------------------------- the log


def log_answer(run: Run, hooks: Hooks, lines: int = LOG_DEFAULT) -> dict:
    n = max(1, min(int(lines), LOG_MAX))
    if run.kind == "fleet":
        from . import remoterun

        return remoterun.log_answer(run, n)
    folder = run.disk_folder()
    live = run.live() if folder is not None else False
    stamps = None
    if _folder_run(run, folder, live):  # (a run that is not running: the answer is kept until a file it reads changes)
        where = Path(folder)
        stamps = (run.canonical, n, file_stamp(where / "train.log"), file_stamp(where / "console.log"),
                  file_stamp(where / "status.json"))
        hit = _kept_logs.get(str(folder), stamps)
        if hit is not None:
            return {**hit, "lines": list(hit["lines"]), "console": list(hit["console"]) if hit["console"] else None}
    log = contained(folder, "train.log") if folder is not None else None
    out: dict[str, Any] = {"lines": tail_lines(log, n) if log is not None else [], "size": 0, "url": None,
                           "console": None}
    if log is not None:
        try:
            out["size"] = log.stat().st_size
        except OSError:
            pass
        out["url"] = _file_url(run, "train.log")
    unread = asked = False
    if folder is not None:
        got = run.status()
        unread = got is None
        raw = got or {}
        if not live and (raw.get("error") or not raw.get("done")):  # the Monitor adds console.log then
            cons = contained(folder, "console.log")
            asked = True
            if cons is not None:
                tail = tail_lines(cons, CONSOLE_LINES)
                out["console"] = tail if tail else None
    # (a file that is there but gave nothing may have been locked for a moment: not kept)
    if stamps is not None and not (stamps[2] and stamps[2][1] and not out["lines"]) \
            and not (stamps[3] and stamps[3][1] and asked and not out["console"]) \
            and not (unread and stamps[4] is not None):
        _kept_logs.put(str(folder), stamps, None, {**out, "lines": list(out["lines"]),
                                                    "console": list(out["console"]) if out["console"] else None})
    return out


# ---------------------------------------------------------------- saved files


def _saved_probe_scores(raw: dict | None) -> dict[int, float]:
    out = {}
    for rec in (raw or {}).get("probes") or []:
        v = rec.get("combined_ema", rec.get("combined"))
        if isinstance(v, (int, float)) and not isinstance(v, bool) and rec.get("step") is not None:
            out[int(rec["step"])] = _round(v)
    return out


# a best file has no step in its name: its own header says which step it was saved at and what it scored (the trainer
# writes both; trainer.py "_best", "_best_face", "_best_body", "_holdout_best"). kind -> (the header's key, what turns
# it into a 0 to 100 number, what the score is of: None is the combined likeness the step files' column shows)
BEST_SCORE = {"best": ("likeness_best", 1.0, None), "best_face": ("likeness_best_face", 1.0, "face"),
              "best_body": ("likeness_best_body", 1.0, "body"), "holdout_best": ("holdout_best", 100.0, "held-out")}
_best_facts_cache: dict = {}


def best_file_facts(path: Path, kind: str, stat=None) -> tuple[int | None, float | None]:
    """(the step a best file was saved at, its score on the 0 to 100 scale), each None when the header does not say.
    Read once per saved file (the answer is asked for again and again; a best file is rewritten at every new best)."""
    from rulztrainer import ckptnames

    key, scale, _of = BEST_SCORE[kind]
    try:
        st = stat or Path(path).stat()
    except OSError:
        return None, None
    at = (str(path), st.st_mtime_ns, st.st_size)
    if at not in _best_facts_cache:
        meta = ckptnames.checkpoint_metadata(path) or {}
        try:
            step = int(meta["ss_steps"])
        except (KeyError, TypeError, ValueError):
            step = None
        try:
            score = _round(float(meta[key]) * scale)
        except (KeyError, TypeError, ValueError):
            score = None
        if len(_best_facts_cache) > 400:
            _best_facts_cache.clear()
        _best_facts_cache[at] = (step, score)
    return _best_facts_cache[at]


def saved_answer(run: Run, hooks: Hooks) -> dict:
    """The Monitor's saved files: groups of LoRA files (an expert pair is one group), the training states, the ZIPs."""
    from rulztrainer import ckptnames

    if run.kind == "fleet":
        from . import remoterun

        return remoterun.saved_answer(run)
    folder = run.disk_folder()
    empty = {"groups": [], "states": [], "zips": {"loras": None, "logs": None, "probes": None, "samples": None},
             "comfyui": False}
    if folder is None:
        return empty
    raw = run.status()
    if raw is not None and run.record is not None and not _holds(run, raw):
        raw = None
    loras = hooks.job_loras(folder) if hooks.job_loras is not None else []
    sub = getattr(run, "subrun", False)
    if sub:  # a race configuration: only the files attributed to it (subruns.adapter_owner), no states, no ZIPs
        loras = [(p, s) for p, s in loras if run.own_file(Path(p).name)]
    scores = _saved_probe_scores(raw)
    groups = []
    rows = hooks.group_job_loras(loras) if hooks.group_job_loras is not None else \
        [{"key": str(p), "label": p.name, "files": [p], "size": s} for p, s in loras]
    for row in rows:
        files = []
        for p in row["files"]:
            p = Path(p)
            if sub and not run.own_file(p.name):
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            c = ckptnames.parse(p.name, job=Path(folder).name)  # (a switch file is kind "switch", not a step)
            kind = c.kind if c else "other"
            # (a switch file holds the weights after the pull: the probe of its step scored the ones before it)
            scored = c is not None and c.step is not None and kind != "switch"
            step, likeness = (c.step if c else None), (scores.get(c.step) if scored else None)
            if kind in BEST_SCORE:  # (no step in the name: the file's own header has it, and its score)
                step, likeness = best_file_facts(p, kind, st)
            files.append({"name": p.name, "url": _file_url(run, p.name), "size": st.st_size, "modified": st.st_mtime,
                          "step": step, "kind": kind, "likeness": likeness,
                          "likeness_of": BEST_SCORE[kind][2] if kind in BEST_SCORE and likeness is not None else None,
                          "best": kind in BEST_SCORE})
        if files:
            title = Path(str(row.get("key"))).name if len(files) > 1 else files[0]["name"]
            groups.append({"title": title, "files": files})
    states = []
    for s in (raw or {}).get("states") or []:
        rel = _relative(s, folder, Path(folder).resolve()) if isinstance(s, str) else None
        d = contained(folder, rel, want_dir=True) if rel else None
        if d is not None:
            size = 0
            try:
                size = sum(f.stat().st_size for f in d.iterdir() if f.is_file())
            except OSError:
                pass
            states.append({"name": rel, "size": size})
    if sub:
        return {"groups": groups, "states": [], "zips": dict(empty["zips"]),
                "comfyui": bool(groups) and not hooks.instance()}
    has_logs = (Path(folder) / "status.json").is_file()
    zips = {"loras": _zip_url(run, "loras") if loras else None,
            "logs": _zip_url(run, "logs") if has_logs else None,
            "probes": _zip_url(run, "probes") if has_logs and _has_images(folder, "probes") else None,
            "samples": _zip_url(run, "samples") if has_logs and _has_images(folder, "samples") else None}
    return {"groups": groups, "states": states, "zips": zips, "comfyui": bool(loras) and not hooks.instance()}


def _zip_url(run: Run, kind: str) -> str:
    from urllib.parse import quote

    return f"/api/v1/runs/{quote(run.canonical, safe=':')}/zip/{kind}"


def _has_images(folder, sub: str) -> bool:
    d = Path(folder) / sub
    try:
        return any(e.name.lower().endswith(IMAGE_SUFFIXES) for e in os.scandir(d))
    except OSError:
        return False


# ---------------------------------------------------------------- the settings of a run


def config_answer(run: Run) -> dict | None:
    """{"config", "missing", "changed"}; None when the run has no settings here."""
    from rulztrainer import history as H

    from .draft import json_safe

    if getattr(run, "subrun", False):  # a race configuration: its own settings, never the parent's (subruns.py)
        return json_safe(run.settings_view())
    if run.kind == "fleet":
        from . import remoterun

        return remoterun.config_answer(run)
    if run.kind == "queue":
        cfg = dict(run.entry().get("config") or {})
        missing: list[str] = []
    else:
        rec = run.record or {}
        folder = run.disk_folder()
        raw = run.status() if folder is not None else None
        keep_folder = folder if folder is not None and (raw is None or not rec or _holds(run, raw)) else None
        keys = train_config_keys()
        if not rec and keep_folder is None:
            return None
        cfg, missing = H.full_config(rec, keep_folder, keys)
    defaults = default_config()
    changed = sorted(k for k, v in cfg.items() if k in defaults and defaults[k] != v)
    return {"config": json_safe(cfg), "missing": missing, "changed": changed}


_defaults_cache: dict = {}


def default_config() -> dict:
    if not _defaults_cache:
        from rulztrainer.config import TrainConfig

        _defaults_cache.update(TrainConfig().to_dict())
    return _defaults_cache


def train_config_keys() -> list[str]:
    return list(default_config())
