"""The Datasets routes of the new UI, slice 2 (docs/new-ui-contract.md, "Phase 5: Datasets"): Check dataset (a CPU job
and its saved report, findings mapped to picture names), the near-identical groups and their move out, and the look
filter (scores, marks, suggest, move out, move back, the Face / Body scan job). The rules are the classic ones:
rulztrainer.datacheck for the check and its report, rulztrainer.lookfilter for the scores, the fence, suggest and the
moves; the models come through Hooks.datasets (webui.ds_api: check_run, look_face_embedder, look_body_embedder,
look_body_drop, gpu_claim / gpu_release), so tests and the demo hand in fakes and nothing loads a model or touches a
GPU there.

A Body scan on a GPU takes the classic Score claim (webui.look_gpu_claim: sf_claim, then scoreruns.claim) when it is
asked for, after the dataset's own look mark, so training, the queue, the LoRA tester and intruder reduction see the
GPU held; refused with the classic text (409 `gpu_busy`) while one of those (or another scoring) holds it. When the
scan ends the body model is dropped and its memory given back first, then the claim is let go: a free claim is a free
GPU.

The saved look and check files are not trusted (a copied or crafted dataset): every name in them passes a pure-string
check (lookfilter.safe_name) before any file system call, wrong types are ignored, scores are finite numbers."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import threading
from pathlib import Path

from rulztrainer import captioncheck, lookfilter
from rulztrainer.train_queue import read_object

from .datasets import (EXCLUDED_DIR, WHAT, ApiError, busy, check_name, inside, path_key, real_root, rel_name,
                       untick_refs)
from .dsjobs import Cancelled

MARKS_FILE = "look_marks.json"  # in <dataset>/.rulz_cache: {"mode", "marks": {"face": [names], "body": [names]}}
MODES = ("face", "body")
KIND_WORD = {"face": "Face", "body": "Body"}
FINDING_KEYS = (("no_face", "No face found"), ("ambiguous", "Several faces of similar size"),
                ("too_small", "Face too small"), ("cut_off", "Face cut off by the frame"))
CHANGED_SINCE_CHECK = "The pictures changed since the check: run it again."


def _image_exts() -> set[str]:
    from rulztrainer.dataset import IMAGE_EXTS

    return {e.lower() for e in IMAGE_EXTS}


def _is_image_name(n) -> bool:
    return lookfilter.safe_name(n) and Path(n).suffix.lower() in _image_exts()


def _names(items) -> list[str]:
    """A report's picture list: names, or [name, value] pairs; only names that pass lookfilter.safe_name."""
    out = []
    for x in items if isinstance(items, list) else []:
        n = x[0] if isinstance(x, (list, tuple)) and x else x
        if lookfilter.safe_name(n):
            out.append(n)
    return out


def _dict(x) -> dict:
    return x if isinstance(x, dict) else {}


def _finite_tree(x):
    """A report read from disk as JSON can be answered: NaN and infinities (json reads them) become null."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite_tree(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_finite_tree(v) for v in x]
    return x


def _token(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8", "surrogatepass")) \
        .hexdigest()[:32]


def _stamp(p: Path):
    try:
        st = p.stat()
    except OSError:
        return None
    return [st.st_mtime_ns, st.st_size]


# ---------------------------------------------------------------- the saved look data (read by pictures, too)

_CACHE: dict = {}  # (what, folder, kind) -> (the files' (mtime_ns, size), the parsed data)
_CACHE_LOCK = threading.Lock()


def _sig(paths) -> tuple:
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append((st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


def _cached(key, paths, load):
    """load(), kept while the files' change times and sizes hold."""
    sig = _sig(paths)
    with _CACHE_LOCK:
        held = _CACHE.get(key)
    if held is not None and held[0] == sig:
        return held[1]
    data = load()
    with _CACHE_LOCK:
        _CACHE[key] = (sig, data)
        while len(_CACHE) > 256:
            del _CACHE[next(iter(_CACHE))]
    return data


def forget(folder) -> None:
    """Drop this folder's kept marks and scans (written here: a write within one change-time tick of the file system
    must still be seen)."""
    key = os.path.normcase(str(folder))
    with _CACHE_LOCK:
        for k in [k for k in _CACHE if k[1] == key]:
            del _CACHE[k]


def marks_path(folder) -> Path:
    return Path(folder) / ".rulz_cache" / MARKS_FILE


def _no_marks() -> dict:
    return {"mode": None, "marks": {"face": [], "body": []}}


def _load_marks(folder) -> dict:
    """The saved marks; none for a missing or damaged file. OSError when it cannot be read now (never kept as none)."""
    out = _no_marks()
    try:
        data = read_object(marks_path(folder))
    except (ValueError, RecursionError):  # (RecursionError: nested very deep)
        return out
    if data.get("mode") in MODES:
        out["mode"] = data["mode"]
    marks = _dict(data.get("marks"))
    for m in MODES:
        got = marks.get(m)
        out["marks"][m] = list(dict.fromkeys(n for n in got if _is_image_name(n))) if isinstance(got, list) else []
    return out


def read_marks(folder, strict: bool = False) -> dict:
    """{"mode": "face" | "body" | None, "marks": {"face": [names], "body": [names]}} (empty when none is saved); only
    picture names that pass the pure-string check (a copied or crafted file). A file that cannot be read now shows no
    marks; strict (a change that is written back) answers 503 instead."""
    try:
        data = _cached(("marks", os.path.normcase(str(folder)), ""), [marks_path(folder)], lambda: _load_marks(folder))
    except OSError:
        if strict:
            raise ApiError(503, "marks", "The saved marks cannot be read right now; nothing was changed. "
                                         "Try again.") from None
        data = _no_marks()
    return {"mode": data["mode"], "marks": {m: list(data["marks"][m]) for m in MODES}}


def write_marks(folder, data: dict) -> None:
    path = marks_path(folder)
    path.parent.mkdir(exist_ok=True)  # (only .rulz_cache: never the dataset folder, a deleted one stays deleted)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
        forget(folder)


def _load_scan(folder, mode: str) -> dict | None:
    """lookfilter.load_scores with names inside the dataset (its keys already passed safe_name): {"scores": {name:
    score | None}, "stamps": {name: stamp}, "baselines": [names]}."""
    data = lookfilter.load_scores(folder, mode)
    if not data:
        return None
    root = Path(folder)

    def name_of(p):
        try:
            n = Path(p).relative_to(root).as_posix()
        except ValueError:
            return None
        return n if lookfilter.safe_name(n) and n.split("/")[0].casefold() != EXCLUDED_DIR else None

    scores, stamps = {}, {}
    for p, s in (data.get("scores") or {}).items():
        n = name_of(p)
        if n is not None:
            scores[n] = s
            if p in (data.get("stamps") or {}):
                stamps[n] = data["stamps"][p]
    bases = [n for n in (name_of(b) for b in data.get("baselines") or []) if n is not None]
    return {"scores": scores, "stamps": stamps, "baselines": bases}


def _scan_files(folder, mode: str) -> list:
    names = (lookfilter.BODY_SCORES_FILE,) if mode == "body" else (lookfilter.SCORES_FILE, lookfilter.FIZGIG_FILE)
    return [Path(folder) / n for n in names] + [Path(folder)]  # (the folder: Fizgig's file is matched to its pictures)


def scan_of(folder, mode: str, names=None) -> dict | None:
    """The saved scan of that kind with names inside the dataset: {"scores": {name: score | None}, "baselines":
    [names]}; a picture replaced since its score was taken scores None (as lookfilter.outliers), one that is gone is
    left out. `names`: only those pictures are looked at (the pictures page asks for its page only)."""
    parsed = _cached(("scan", os.path.normcase(str(folder)), mode), _scan_files(folder, mode),
                     lambda: _load_scan(folder, mode))
    if not parsed:
        return None
    root = Path(folder)
    wanted = parsed["scores"] if names is None else {n: parsed["scores"][n] for n in names if n in parsed["scores"]}
    scores: dict[str, float | None] = {}
    for n, s in wanted.items():
        now = _stamp(root / n)
        if now is None:
            continue
        fresh = n not in parsed["stamps"] or parsed["stamps"][n] == now
        scores[n] = s if fresh else None
    return {"scores": scores, "baselines": list(parsed["baselines"])}


def current_mode(folder, strict: bool = False) -> str | None:
    """The kind the look panel shows: the last one scanned or marked, else the one with a saved scan (face first)."""
    m = read_marks(folder, strict)["mode"]
    if m:
        return m
    for kind in MODES:
        if scan_of(folder, kind, names=[]) is not None:
            return kind
    return None


def look_map(folder, names=None) -> dict[str, dict]:
    """{picture name: {"score", "marked", "baseline"}} for the pictures route, from the current kind's saved scan and
    marks (empty when there is neither); `names`: only those pictures (the page's), so a page stats its own pictures
    only."""
    mode = current_mode(folder)
    if mode is None:
        return {}
    scan = scan_of(folder, mode, names) or {"scores": {}, "baselines": []}
    marks = set(read_marks(folder)["marks"][mode])
    bases = set(scan["baselines"])
    keys = set(scan["scores"]) | marks | bases
    if names is not None:
        keys &= set(names)
    return {n: {"score": scan["scores"].get(n), "marked": n in marks, "baseline": n in bases} for n in keys}


def under(scores: dict, baselines, cut) -> list[str]:
    """The pictures under the fence `cut` (lookfilter.suggest's rule): never a baseline, never one without a score."""
    if cut is None:
        return []
    keep = set(baselines)
    return sorted(n for n, s in scores.items() if s is not None and s < cut and n not in keep)


# ---------------------------------------------------------------- the service


class Scans:
    """The slice 2 work over the slice 1 service (datasets.Datasets: resolve, in_use, locks, jobs, writing)."""

    def __init__(self, svc):
        self.svc = svc

    @property
    def api(self):
        return self.svc.api

    def form(self) -> dict:
        try:
            return self.svc.ui.draft().whole_state().get("form") or {}
        except ApiError:
            return {}

    def resolutions(self) -> list[float]:
        """The draft's Training resolutions in megapixels ([1.0] as the classic check when none can be read)."""
        raw = self.form().get("resolutions")
        items = raw if isinstance(raw, list) else str(raw or "").replace(",", " ").split()
        out = []
        for x in items:
            try:
                v = float(x)
            except (TypeError, ValueError):
                continue
            if v > 0:
                out.append(v)
        return sorted(out) or [1.0]

    def body_device(self) -> str:
        return str(self.form().get("body_device") or "cpu").strip() or "cpu"

    def entry(self, ident: str, fresh: bool = True):
        """The dataset, its draft side and control folder. Read fresh (no kept list: a folder that left the list a
        moment ago is refused) unless `fresh` is False, for the read-only GETs."""
        from .datasets import draft_side

        side = draft_side(self.svc.ui)
        e = self.svc.resolve(ident, side=side, fresh=fresh)
        return e, side, self.svc.control_dir(e, side)

    def refuse_if(self, e: dict, kinds) -> None:
        using = self.svc.in_use(e)
        for k in using:
            if kinds is None or k in kinds:
                raise busy(WHAT.get(k, k))

    @staticmethod
    def excluded_ok(e: dict) -> None:
        """excluded_by_look must be a real folder inside the dataset (or not there yet): a link, a junction, a file or
        a folder whose real place is elsewhere is refused (409 `refused`) before anything moves."""
        d = Path(e["abs"]) / EXCLUDED_DIR
        if not os.path.lexists(d):
            return
        link = d.is_symlink() or bool(getattr(d, "is_junction", lambda: False)())
        if link or not d.is_dir() or not inside(d, e["abs"]):
            raise ApiError(409, "refused", f"{EXCLUDED_DIR} in this dataset is a link or not a folder of the dataset: "
                                           "nothing is moved. Fix it on disk first.")

    # ---- check
    def report(self, e: dict, cdir: str) -> dict | None:
        """The saved check report; one the classic reader cannot take (wrong types in a crafted file) is none."""
        try:
            rep = self.api.check_load(e["abs"], cdir)
        except (TypeError, AttributeError, KeyError, ValueError):
            return None
        return rep if isinstance(rep, dict) else None

    def check_get(self, ident: str, fresh: bool = False) -> dict:
        """The saved report's findings, and the caption findings worked out now (never saved)."""
        e, side, cdir = self.entry(ident, fresh=fresh)
        return {**self.saved_check(e, cdir), "captions": self.caption_check(e, side, cdir)}

    def caption_check(self, e: dict, side: dict, cdir: str) -> dict:
        folder, form = e["abs"], self.form()
        wins, root = self.svc.json_wins(side), real_root(folder)
        rows = []
        for img in self.svc._media_of(e, cdir)[0]:
            cap = self.svc.caption_of(img, wins, folder, root)
            if not cap.get("error"):
                rows.append((rel_name(img, folder), cap["text"], cap["kind"] == "json"))
        # the trigger word the run adds: the dataset row's own, else the run's
        mine = [str(r.get("trigger") or "").strip() for r in side["rows"]
                if path_key(str(r["path"]), self.svc.base) == e["key"]]
        triggers = [t or str(form.get("trigger_word") or "").strip() for t in mine] \
            or [str(form.get("trigger_word") or "").strip()]
        limit = captioncheck.token_limit(side["family"], form.get("max_token_length"))
        return captioncheck.check(rows, limit, triggers, caption_lines=bool(form.get("caption_lines")))

    def flags(self, e: dict, cdir: str) -> dict[str, list[str]]:
        """{picture name: the kinds of the saved check's findings it is in} (none without a saved report). Every page of
        pictures asks, so it is kept while the report file holds: reading a report stats the whole dataset to say whether
        it is stale, and flags need neither that nor whether a name is still there (only listed pictures are looked up).
        """
        from rulztrainer import datacheck

        def load():
            saved = self.saved_check(e, cdir, present=lambda n: True)
            out: dict[str, list[str]] = {}
            for f in saved["findings"]:
                for n in f["pictures"]:
                    out.setdefault(n, []).append(f["kind"])
            for g in saved["near_dups"]:
                for n in g["pictures"]:
                    if "near_duplicate" not in out.get(n, []):
                        out.setdefault(n, []).append("near_duplicate")
            return out

        path = Path(e["abs"]) / datacheck.CACHE_DIR / datacheck.REPORT_FILE
        if not path.is_file():
            return load()  # (no report file to tell a change by: nothing is kept)
        return _cached(("flags", os.path.normcase(str(e["abs"])), cdir), [path], load)

    def saved_check(self, e: dict, cdir: str, present=None) -> dict:
        """The saved report's findings; `present(name)` says which pictures count (by default those still there)."""
        rep = self.report(e, cdir)
        if rep is None:
            return {"report": None, "stale": False, "findings": [], "resolutions": None, "near_dups": []}
        root = Path(e["abs"])
        # a moved-out picture is no longer shown (names are safe)
        here = present or (lambda n: (root / n).is_file())
        findings = []
        faces = _dict(rep.get("faces"))
        if faces.get("available", True):
            for key, label in FINDING_KEYS:
                names = [n for n in _names(faces.get(key)) if here(n)]
                if names:
                    findings.append({"kind": key, "text": f"{label}: {len(names)}", "pictures": names})
        res = _dict(rep.get("resolution"))
        up_items = [x for x in (res.get("upscaled") if isinstance(res.get("upscaled"), list) else [])
                    if _names([x]) and here(_names([x])[0])]
        up = _names(up_items)
        if up:
            target = res.get("target_mp") if isinstance(res.get("target_mp"), (int, float)) \
                and not isinstance(res.get("target_mp"), bool) else 1.0
            findings.append({"kind": "upscaled", "text": f"Upscaled more than 1.25x in area at {target:g} MP: "
                             f"{len(up)}", "pictures": up})
        bad = [n for n in _names(rep.get("unreadable")) if here(n)]
        if bad:
            findings.append({"kind": "unreadable", "text": f"Could not be read: {len(bad)}", "pictures": bad})
        for wtext in rep.get("warnings") if isinstance(rep.get("warnings"), list) else []:
            findings.append({"kind": "warning", "text": str(wtext), "pictures": []})
        groups = []
        raw_groups = _dict(rep.get("duplicates")).get("groups")
        for g in raw_groups if isinstance(raw_groups, list) else []:  # (a crafted report's wrong shapes: ignored)
            if not isinstance(g, dict):
                continue
            pics = [n for n in _names(g.get("files")) if here(n)]
            if len(pics) >= 2:
                pairs = g.get("pairs") if isinstance(g.get("pairs"), list) else []
                try:
                    score = float(pairs[0][2] or 0)
                except (IndexError, KeyError, TypeError, ValueError, OverflowError):
                    score = 0.0
                if not math.isfinite(score):
                    score = 0.0
                groups.append({"pictures": pics, "score": score})
        try:
            return _finite_tree({"report": rep, "stale": bool(rep.get("stale")), "findings": findings,
                                 "resolutions": {"buckets": res.get("buckets"), "sizes": _dict(res.get("bucket_sizes")),
                                                 "target_mp": res.get("target_mp"), "upscaled": up_items},
                                 "near_dups": groups})
        except RecursionError:  # (a crafted report nested deeper than can be answered)
            return {"report": None, "stale": False, "findings": [], "resolutions": None, "near_dups": []}

    def check_start(self, ident: str) -> dict:
        e, _, cdir = self.entry(ident)
        resolutions = self.resolutions()
        api = self.api

        def work(ctx):
            from rulztrainer import datacheck

            try:
                rep = api.check_run(e["abs"], cdir, resolutions=resolutions,
                                    progress=lambda frac, text: ctx.progress(frac, text), cancel=ctx.cancelled)
            except datacheck.CheckCancelled:
                raise Cancelled("Cancelled: the pictures it had read are kept for the next check.") from None
            return {"count": int(rep.get("count") or 0), "warnings": len(rep.get("warnings") or []),
                    "seconds": rep.get("seconds")}

        return self.svc.start_job(e, "check", work, text="Starting the check...")

    # ---- moves (near-identical photos, look marks): plan, then apply
    def _move_plan(self, e: dict, names: list[str], text: str, extra=None) -> dict:
        root = Path(e["abs"])
        files = [root / n for n in names]
        caps = sum(1 for p in files for x in lookfilter.CAPTION_EXTS if p.with_suffix(x).is_file())
        size = sum((_stamp(p) or [0, 0])[1] for p in files)
        return {"count": len(names), "images": len(names), "captions": caps, "bytes": size,
                "text": f"{text} Nothing is deleted; Move all back restores them.",
                "names": names[:50], "token": _token(e["id"], [(n, _stamp(root / n)) for n in names], extra)}

    def _move_apply(self, e: dict, names: list[str], token, plan_of, after=None, places: dict | None = None) -> dict:
        """Move `names` out under the `move` mark (taken first, then everything else checked under it), one picture
        per write guard; whatever moved (also when the pass stops half-way, a write refused) has `after(moved names)`
        run and its Face / Body references taken out of the draft. `places`: filled by lookfilter.move_out, for
        pictures set aside one by one (a picture whose caption cannot go along then stays)."""
        moved, errors = [], []
        rev = None
        with self.svc.locks.claim(e["id"], "move"):
            self.svc.recheck(e, "move")
            self.excluded_ok(e)
            plan = plan_of()
            if plan["token"] != token:
                raise ApiError(409, "changed", "The dataset changed since the plan: look at it again.")
            root = Path(e["abs"])
            try:
                for n in names:
                    with self.svc.writing(e):
                        m, err = lookfilter.move_out(e["abs"], [str(root / n)], places=places,
                                                     whole=places is not None)
                    moved += m
                    errors += err
            finally:
                done = [rel_name(Path(p), e["abs"]) for p in moved]
                if moved:
                    forget(e["abs"])
                    try:
                        if after is not None:
                            after(done)
                    finally:
                        rev = untick_refs(self.svc.ui, set(moved), self.svc.base)
        return {"moved": done, "errors": errors, "draft_rev": rev}

    @staticmethod
    def _apply_args(body, extra=()):
        allowed = {"apply", "token", *extra}
        if not isinstance(body, dict) or set(body) - allowed:
            raise ApiError(400, "bad_request", "The body takes: " + ", ".join(sorted(allowed)) + ".")
        apply, token = body.get("apply", False), body.get("token")
        if not isinstance(apply, bool) or (apply and not isinstance(token, str)):
            raise ApiError(400, "bad_request", "apply is true or false; apply needs the plan's token.")
        return apply, token

    def near_dups_move(self, ident: str, body) -> dict:
        apply, token = self._apply_args(body, ("groups",))
        groups = body.get("groups")
        if not isinstance(groups, list) or not groups:
            raise ApiError(400, "bad_request", 'groups is [{"keep": <name>, "others": [<names>]}, ...].')
        e, _, cdir = self.entry(ident)
        self.refuse_if(e, None)
        self.excluded_ok(e)
        known = [set(g["pictures"]) for g in self.saved_check(e, cdir)["near_dups"]]
        rep = self.report(e, cdir) or {}
        saved = _dict(rep.get("stamps"))
        names: list[str] = []
        keeps: list[str] = []
        clean = []
        for g in groups:
            if not isinstance(g, dict) or set(g) - {"keep", "others"} or not isinstance(g.get("keep"), str) \
                    or not isinstance(g.get("others"), list) or not all(isinstance(x, str) for x in g["others"]):
                raise ApiError(400, "bad_request", 'Each group is {"keep": <name>, "others": [<names>]}.')
            for n in [g["keep"], *g["others"]]:
                check_name(e["abs"], n)
            if g["keep"] in g["others"]:
                raise ApiError(400, "bad_request", "The picture kept is not one of the others.")
            if not any({g["keep"], *g["others"]} <= k for k in known):
                raise ApiError(409, "changed", "These pictures are not a near-identical group of the saved check: "
                                               "run the check again.")
            keeps.append(g["keep"])
            names += [n for n in g["others"] if n not in names]
            clean.append({"keep": g["keep"], "others": list(g["others"])})
        if set(keeps) & set(names):
            raise ApiError(400, "bad_request", "A picture is kept in one group and moved in another.")
        if not names:
            raise ApiError(400, "empty", "There is nothing to move.")
        root = Path(e["abs"])
        for n in dict.fromkeys(keeps + names):
            got = saved.get(n)
            if not isinstance(got, list) or list(got) != (_stamp(root / n) or []):
                raise ApiError(409, "changed", CHANGED_SINCE_CHECK)

        def plan_of():
            return self._move_plan(e, names, f"{len(names)} picture(s) move to {EXCLUDED_DIR}/ with their captions: "
                                   "the other copies of near-identical photos.",
                                   extra=[clean, [(k, _stamp(root / k)) for k in keeps]])

        if not apply:
            return plan_of()
        return self._move_apply(e, names, token, plan_of)

    # ---- set aside: single pictures out of the dataset and back (the Pictures tool's cards)
    @staticmethod
    def _names_arg(body) -> list[str]:
        names = body.get("names") if isinstance(body, dict) else None
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ApiError(400, "bad_request", 'names is a list of picture names, at least one.')
        return list(dict.fromkeys(names))

    def pictures_move_out(self, ident: str, body) -> dict:
        apply, token = self._apply_args(body, ("names",))
        names = self._names_arg(body)
        e, _, cdir = self.entry(ident)
        self.refuse_if(e, None)
        self.excluded_ok(e)
        root = Path(e["abs"])
        # only pictures the dataset trains on: not a control picture, not the cache
        listed = {rel_name(p, e["abs"]) for p in self.svc._media_of(e, cdir)[0]}
        for n in names:
            p = check_name(e["abs"], n)
            if n not in listed or not p.is_file():
                raise ApiError(404, "name", f"{n} is not a picture in this dataset.")
            if p.is_symlink():
                raise ApiError(409, "refused", f"{n} is a link to a file elsewhere: move it on disk.")

        def plan_of():
            return self._move_plan(e, names, f"{len(names)} picture(s) move to {EXCLUDED_DIR}/ with their captions.",
                                   extra="set aside")

        if not apply:
            return plan_of()

        def unmark(moved):
            with self.svc.writing(e):
                saved, gone, changed = read_marks(e["abs"]), set(moved), False
                for m in MODES:
                    left = [n for n in saved["marks"][m] if n not in gone]
                    changed = changed or len(left) != len(saved["marks"][m])
                    saved["marks"][m] = left
                if changed:
                    write_marks(e["abs"], saved)

        places: dict = {}
        out = self._move_apply(e, names, token, plan_of, after=unmark, places=places)
        aside = root / EXCLUDED_DIR
        out["places"] = {n: Path(places[str(root / n)]).relative_to(aside).as_posix()
                         for n in out["moved"] if str(root / n) in places}
        return out

    def pictures_move_back(self, ident: str, body) -> dict:
        if not isinstance(body, dict) or set(body) - {"names"}:
            raise ApiError(400, "bad_request", 'The body is {"names": [<names inside excluded_by_look>]}.')
        names = self._names_arg(body)
        e, _, _ = self.entry(ident)
        self.refuse_if(e, None)
        self.excluded_ok(e)
        with self.svc.locks.claim(e["id"], "move"):
            self.svc.recheck(e, "move")
            self.excluded_ok(e)
            # one already brought back (its card's Restore, Move all back) must not hold the others where they are
            here = [n for n in names if self.svc.aside_file(e, n).is_file()]  # (a bad name refuses the whole request)
            if not here:
                raise ApiError(404, "name", f"{names[0]} is not a set aside picture of this dataset.")
            with self.svc.writing(e):
                moved, errors = lookfilter.move_back(e["abs"], names=here)
            forget(e["abs"])
        return {"moved": [rel_name(Path(p), e["abs"]) for p in moved], "errors": errors,
                "gone": [n for n in names if n not in here], "excluded": len(lookfilter.excluded_images(e["abs"]))}

    # ---- look
    def look_get(self, ident: str, mode: str | None = None) -> dict:
        """Read-only (nothing is written, whatever `mode`)."""
        e, _, _ = self.entry(ident, fresh=False)
        folder = e["abs"]
        if mode is not None and mode not in MODES:
            raise ApiError(400, "bad_request", 'mode is "face" or "body".')
        mode = mode or current_mode(folder)
        saved = read_marks(folder)
        out = {"mode": mode, "scores": {}, "marks": [], "baselines": [], "median": None, "cutoff": None,
               "device": self.body_device() if mode == "body" else "cpu",
               "excluded": len(lookfilter.excluded_images(folder))}
        if mode is None:
            return out
        scan = scan_of(folder, mode)
        if scan:
            med, cut = lookfilter.fence(scan["scores"], mode)  # (one fence: the cutoff answered is the one suggested)
            out.update(scores=scan["scores"], median=med, cutoff=cut,
                       suggested=under(scan["scores"], scan["baselines"], cut))
        root = Path(folder)
        # a baseline that is gone (set aside, deleted) is not answered: a scan would be refused for it. The saved scan
        # keeps it, so it is a baseline again once it is back.
        out["baselines"] = [n for n in (scan or {}).get("baselines", []) if (root / n).is_file()]
        out["marks"] = [n for n in saved["marks"][mode] if (root / n).is_file()]
        return out

    def look_scan(self, ident: str, body) -> dict:
        if not isinstance(body, dict) or set(body) - {"mode", "baselines"} or body.get("mode") not in MODES \
                or not isinstance(body.get("baselines"), list) \
                or not all(isinstance(b, str) for b in body["baselines"]):
            raise ApiError(400, "bad_request", 'The body is {"mode": "face" | "body", "baselines": [<names>]}.')
        mode = body["mode"]
        e, _, cdir = self.entry(ident)
        api = self.api
        bases = []
        for b in dict.fromkeys(body["baselines"]):
            p = check_name(e["abs"], b)
            if p.suffix.lower() not in api.image_exts or not p.is_file():
                raise ApiError(404, "name", f"{b} is not a picture in this dataset.")
            bases.append(str(p))
        if not bases:
            raise ApiError(400, "baselines", "Pick at least one baseline picture (3 is a good number).")
        files = [str(p) for p in api.images(e["abs"], cdir)]
        device = self.body_device() if mode == "body" else "cpu"
        held = {"token": None, "done": False}

        def claim_gpu():  # (after the dataset's look mark: a refused scan never holds the GPU)
            why, held["token"] = api.gpu_claim(device)
            if why:
                raise ApiError(409, "gpu_busy", str(why))

        def release():
            """Once: the body model dropped and its memory given back, then the claim let go."""
            if held["done"]:
                return
            held["done"] = True
            if held["token"]:
                try:
                    drop = getattr(api, "look_body_drop", None)
                    if drop is not None:
                        drop(device)
                finally:
                    api.gpu_release(held["token"])

        def work(ctx):
            embed = None
            try:
                note = lambda text, frac=None: ctx.progress(frac, str(text))  # noqa: E731
                embed = api.look_body_embedder(device, note) if mode == "body" else api.look_face_embedder(note)
                if ctx.cancelled():  # (pressed while the model loaded)
                    raise Cancelled("Cancelled: nothing was saved.")

                def checked(path):
                    if ctx.cancelled():
                        raise Cancelled("Cancelled: nothing was saved.")
                    return embed(path)

                word = "bodies" if mode == "body" else "faces"
                scores = lookfilter.score_images(files, bases, checked,
                                                 lambda i, n: ctx.progress(i / n if n else None,
                                                                           f"Scanning {word}: {i} of {n}"))
                if ctx.cancelled():  # (pressed during the last picture)
                    raise Cancelled("Cancelled: nothing was saved.")
                with self.svc.writing(e):
                    lookfilter.save_scores(e["abs"], bases, scores, mode)
                    forget(e["abs"])
                    # (marks that cannot be read now stay as they are: the scan is saved all the same)
                    with contextlib.suppress(ApiError):
                        saved = read_marks(e["abs"], strict=True)
                        saved["mode"] = mode
                        saved["marks"][mode] = []  # (as the classic scan: a new scan starts without marks)
                        write_marks(e["abs"], saved)
                med, cut = lookfilter.fence(scores, mode)
                return {"mode": mode, "scanned": len(scores), "median": med, "cutoff": cut,
                        "under": len(lookfilter.suggest(scores, bases, mode))}
            except BaseException as err:
                raise lookfilter.shed_frames(err)  # noqa: B904 - (its frames would keep the model alive)
            finally:
                # Every reference to the body model goes before release() drops it, collects and gives its VRAM back,
                # then lets the GPU claim go: nothing of this job still holds the model once the claim is free.
                embed = checked = None  # noqa: F841
                release()

        try:
            return self.svc.start_job(e, "look", work, text="Loading the body model..." if mode == "body"
                                      else "Loading the face model...", before=claim_gpu if mode == "body" else None)
        except BaseException:
            release()
            raise

    @contextlib.contextmanager
    def _marks_claim(self, e: dict):
        """Marks change only while no move and no scan runs on the dataset (409 `busy`): the `marks` mark is taken
        under the same lock as every job's and move's (a scan or a move that starts later is refused until the write
        is done), then the jobs and the classic side are looked at under it."""
        with self.svc.locks.claim(e["id"], "marks"):
            self.svc.recheck(e, "marks")
            yield

    def look_marks(self, ident: str, body) -> dict:
        if not isinstance(body, dict) or set(body) - {"marked", "mode"} or not isinstance(body.get("marked"), list) \
                or not all(isinstance(n, str) for n in body["marked"]) or body.get("mode", "face") not in MODES:
            raise ApiError(400, "bad_request", 'The body is {"marked": [<names>], "mode"?: "face" | "body"}.')
        e, _, _ = self.entry(ident)
        mode = body.get("mode") or current_mode(e["abs"], strict=True) or "face"
        names = []
        for n in dict.fromkeys(body["marked"]):
            p = check_name(e["abs"], n)
            if p.suffix.lower() not in self.api.image_exts:
                raise ApiError(400, "name", f"{n} is not a picture: only pictures can be marked.")
            if not p.is_file():
                raise ApiError(404, "name", f"{n} is not a picture in this dataset.")
            names.append(n)
        with self._marks_claim(e), self.svc.writing(e):
            saved = read_marks(e["abs"], strict=True)
            saved["mode"] = mode
            saved["marks"][mode] = names
            write_marks(e["abs"], saved)
        return {"mode": mode, "marks": names}

    def look_suggest(self, ident: str, body) -> dict:
        if body not in ({}, None) and not (isinstance(body, dict) and set(body) <= {"mode"}):
            raise ApiError(400, "bad_request", 'The body is empty, or {"mode": "face" | "body"}.')
        e, _, _ = self.entry(ident)
        mode = (body or {}).get("mode") or current_mode(e["abs"], strict=True)
        with self._marks_claim(e):  # (the scan read under the mark: no new scan replaces it before the write)
            scan = scan_of(e["abs"], mode) if mode in MODES else None
            if scan is None:
                raise ApiError(409, "no_scan", "Scan the pictures first.")
            _, cut = lookfilter.fence(scan["scores"], mode)
            picked = under(scan["scores"], scan["baselines"], cut)
            with self.svc.writing(e):
                saved = read_marks(e["abs"], strict=True)
                saved["mode"] = mode
                saved["marks"][mode] = picked
                write_marks(e["abs"], saved)
        return {"mode": mode, "marks": picked, "cutoff": cut,
                **({"note": f"No fence: it needs {lookfilter.MIN_FACES} scored pictures."} if cut is None else {})}

    def look_move_out(self, ident: str, body) -> dict:
        apply, token = self._apply_args(body, ("mode",))
        if body.get("mode") is not None and body.get("mode") not in MODES:
            raise ApiError(400, "bad_request", 'mode is "face" or "body".')
        e, _, _ = self.entry(ident)
        self.refuse_if(e, None)
        self.excluded_ok(e)
        mode = body.get("mode") or current_mode(e["abs"], strict=True) or "face"
        root = Path(e["abs"])
        exts = self.api.image_exts

        def marked() -> list[str]:
            return [n for n in read_marks(e["abs"], strict=True)["marks"][mode]
                    if Path(n).suffix.lower() in exts and (root / n).is_file()]

        names = marked()
        if not names:
            raise ApiError(400, "empty", "No picture is marked.")
        for n in names:
            check_name(e["abs"], n)

        def plan_of():
            now = marked()
            return self._move_plan(e, now, f"{len(now)} picture(s) marked in the {KIND_WORD[mode]} scan move to "
                                   f"{EXCLUDED_DIR}/ with their captions.", extra=mode)

        if not apply:
            return plan_of()

        def unmark(moved):
            # (the pictures are moved: marks that cannot be read now keep their names, which no longer count)
            with self.svc.writing(e), contextlib.suppress(ApiError):
                saved = read_marks(e["abs"], strict=True)
                saved["marks"][mode] = [n for n in saved["marks"][mode] if n not in set(moved)]
                write_marks(e["abs"], saved)

        return self._move_apply(e, names, token, plan_of, after=unmark)

    def look_move_back(self, ident: str, body) -> dict:
        if body not in ({}, None):
            raise ApiError(400, "bad_request", "The body is {}.")
        e, _, _ = self.entry(ident)
        self.refuse_if(e, None)
        self.excluded_ok(e)
        root = Path(e["abs"])
        with self.svc.locks.claim(e["id"], "move"):
            self.svc.recheck(e, "move")
            self.excluded_ok(e)
            with self.svc.writing(e):
                moved, errors = lookfilter.move_back(e["abs"])
            forget(e["abs"])
        kept = [rel_name(p, e["abs"]) for p in lookfilter.excluded_images(e["abs"])]
        return {"moved": [rel_name(Path(p), e["abs"]) for p in moved], "kept": kept, "errors": errors,
                "excluded": len(kept), "root": str(root.name)}
