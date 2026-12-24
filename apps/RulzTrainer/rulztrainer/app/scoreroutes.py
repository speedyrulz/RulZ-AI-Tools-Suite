"""Score sample folders on the new UI's Compare page (docs/new-ui-contract.md, "Phase 4, release 4d", slice 2): the
classic page's scoring (rulztrainer.score_folders), started as a detached process of its own
(`python -m rulztrainer.score_folders ... --status`), one at a time, holding its GPU in the source that training's
Start, the queue, the LoRA tester and intruder reduction read (rulztrainer.scoreruns, webui.sf_*).

Folders come two ways: picked runs (opaque run ids: the run's probes/ folder, whose pictures are named by step and by
face / body) and typed folders on this PC (absolute, existing, read only: never written to). References: a picked run's
face / body references (the first picked run's by default) or typed files / folders. Results are written only under
output/_compare/<id>/. Answers echo a typed path as it was typed (it is the user's own) and never a picked run's
folder; error texts are redacted.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from fastapi import Depends, Request
from starlette.responses import Response

from rulztrainer import scoreruns
from rulztrainer.score_folders import BASELINE, TooManyFiles, racer_unprefixed, kind_of, racer_files, step_of

from .answers import JSONResponse
from .runs import contained
from .security import ApiError
from .subruns import is_subrun
from .testroutes import ANSWERS_KEPT_FOR, START_KEY_RE, StartKeys, fingerprint, redact


_DRIVE_PATH = re.compile(r"[A-Za-z]:[\\/]")


def record_network_path(value) -> bool:
    """True for a path a run's record names that is not a plain local path, so it is never looked up here: on Windows
    anything but a drive path ("C:\\..."): UNC (\\\\host\\share), device and NT forms (\\\\?\\, \\\\.\\, \\??\\),
    rooted or relative text; elsewhere anything not absolute or starting with two slashes. Told by the text alone:
    on Windows a lookup of such a path can reach a host over SMB and hand it the person's credentials."""
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        return True
    if os.name == "nt":
        return not _DRIVE_PATH.match(text)
    return not text.startswith("/") or text.startswith("//")

RUNS_MAX = 8  # runs (picked and typed together) one scoring compares
REFS_MAX = 64  # typed references of one kind
REFS_TOTAL_MAX = 200  # references of both kinds together (a run's own included); more is refused
ENTRIES_MAX = 50_000  # files looked at under one folder before it is refused (a drive root would take forever)
NAME_MAX = 60
PATH_MAX = 1000
# a rough time per picture, seconds (face on the CPU as the classic page has it; body on the device): an estimate only
SECONDS_FACE, SECONDS_BODY_GPU, SECONDS_BODY_CPU, SECONDS_LOAD = 0.4, 0.5, 3.0, 60.0
WORKBOOK = "likeness_runs.xlsx"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def count_pictures(folder: Path, racer: dict | None = None) -> dict:
    """{"pictures", "face", "body", "both", "steps", "too_many"} of a folder, by score_folders.picture_files (the walk
    the scoring itself does: links and junctions below the folder are not followed); at most ENTRIES_MAX entries are
    looked at (too_many then). racer: one race configuration's pictures only (score_folders.racer_files, the scorer's
    own filter)."""
    out = {"pictures": 0, "face": 0, "body": 0, "both": 0, "steps": 0, "too_many": False}
    try:
        files = racer_files(folder, racer, ENTRIES_MAX)
    except TooManyFiles:
        out["too_many"] = True
        return out
    except OSError:
        return out
    steps = set()
    for p in files:
        out["pictures"] += 1
        q = racer_unprefixed(p, racer)
        out[kind_of(q, Path(folder))] += 1
        s = step_of(q)
        if s is not None:
            steps.add(s)
    out["steps"] = len(steps)
    return out


def register(api, ui, *, json_body, send_file, no_store: dict) -> None:
    hooks = ui.hooks
    keys = StartKeys(keep_for=ANSWERS_KEPT_FOR)
    ui.score_keys = keys

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def bad(message: str) -> ApiError:
        return ApiError(400, "bad_request", message)

    def scorer():
        if hooks.scorer is None:
            raise ApiError(503, "unavailable", "Score sample folders is not available here.")
        return hooks.scorer

    def as_dict(body) -> dict:
        if not isinstance(body, dict):
            raise bad("The body must be a JSON object.")
        return body

    def only(body: dict, allowed: set) -> None:
        extra = sorted(set(body) - allowed)
        if extra:
            raise bad(f"The body does not take: {', '.join(extra)}.")

    def typed_path(text, what: str) -> tuple[str, Path]:
        """(as typed, the absolute path) of a typed path: one line, absolute, normalised; nothing is looked up."""
        if not isinstance(text, str) or not text.strip() or len(text) > PATH_MAX or "\n" in text or "\x00" in text:
            raise bad(f"{what}: a folder path on this PC.")
        shown = text.strip()
        raw = shown.strip('"').strip()
        p = Path(raw)
        if not p.is_absolute():
            raise bad(f"{what}: {shown} is not a full path (start it with the drive, e.g. D:\\results\\run).")
        return shown, Path(os.path.normpath(str(p)))

    def live_folders() -> list[Path]:
        out = []
        try:
            from . import jobs

            job = hooks.job
            if job is not None and jobs.running(job) and job.job_dir is not None:
                out.append(Path(job.job_dir).resolve())
        except Exception:  # noqa: BLE001
            pass
        return out

    def folder_row(name: str, shown: str | None, path: Path, source: dict, racer: dict | None = None) \
            -> tuple[dict, Path]:
        """(the folder's row, the folder resolved once: what is checked, counted and scored is that one path). racer:
        a race configuration's filter (its pictures only, counted as the scorer will take them)."""
        row = {"name": name, **source, "path": shown, "ok": False, "reason": None, "pictures": 0, "face": 0, "body": 0,
               "both": 0, "steps": 0}
        try:
            real = path.resolve()
        except (OSError, RuntimeError):
            real = path
        if not os.path.isdir(real):  # (os.path: False for a name too long for the disk, where Path raises)
            row["reason"] = "Not a folder on this PC." if not os.path.exists(real) else "Not a folder."
            return row, real
        for live in live_folders():
            if real == live or live in real.parents:
                row["reason"] = "This folder belongs to the training run that is running now."
                return row, real
        try:
            results = Path(scorer().root()).resolve()
        except OSError:
            results = None
        if results is not None and (real == results or results in real.parents):
            row["reason"] = "This is the Trainer's own scoring results folder (being written)."
            return row, real
        got = count_pictures(real, racer)
        row.update({k: got[k] for k in ("pictures", "face", "body", "both", "steps")})
        if got["too_many"]:
            row["reason"] = f"More than {ENTRIES_MAX:,} files under it: pick the run's own picture folder."
        elif not got["pictures"]:
            row["reason"] = "No pictures in it (png, jpg, webp, bmp; sub-folders included)."
        else:
            row["ok"] = True
        return row, real

    def run_config(run) -> dict:
        if is_subrun(run):  # (a race configuration: its own settings, never the race's config.yaml behind them)
            got = run.settings_view()
            return dict(got["config"]) if got else {}
        rec = run.record if isinstance(run.record, dict) else {}
        cfg = rec.get("config_all") if isinstance(rec.get("config_all"), dict) else rec.get("config")
        if isinstance(cfg, dict) and cfg:
            return cfg
        folder = run.disk_folder()
        try:
            import yaml

            data = yaml.safe_load((Path(folder) / "config.yaml").read_text(encoding="utf-8")) if folder else None
        except Exception:  # noqa: BLE001
            data = None
        return data if isinstance(data, dict) else {}

    def label_of(run, rid: str) -> str:
        if isinstance(run.record, dict) and hooks.history_label is not None:
            try:
                return str(hooks.history_label(run.record))
            except Exception:  # noqa: BLE001
                pass
        folder = run.disk_folder()
        return Path(folder).name if folder else rid

    def plan(b: dict) -> dict:
        """The validated request: {"answer", "spec" (None when it cannot start)}."""
        sc = scorer()
        run_ids = b.get("runs", [])
        folders = b.get("folders", [])
        if not isinstance(run_ids, list) or not all(isinstance(x, str) for x in run_ids):
            raise bad("runs: a list of run ids.")
        if not isinstance(folders, list) or not all(isinstance(x, dict) for x in folders):
            raise bad('folders: a list of {"path", "name"?}.')
        if not run_ids and not folders:
            raise bad("Pick a run or type a folder to score.")
        if len(run_ids) + len(folders) > RUNS_MAX:
            raise bad(f"At most {RUNS_MAX} runs and folders together.")
        if len(set(run_ids)) != len(run_ids):
            raise bad("The same run is picked twice.")
        rows, spec_runs, names, picked, racers = [], [], set(), [], {}

        def unique(name: str) -> str:
            base = re.sub(r"\s+", " ", name.replace("=", "-")).strip()[:NAME_MAX] or "run"
            out, n = base, 2
            while out.lower() in names or out.lower() == BASELINE.lower():  # (the scorer takes no two that differ in case)
                out, n = f"{base} ({n})", n + 1
            names.add(out.lower())
            return out

        for rid in run_ids:
            run = ui.resolver.resolve_any(rid)  # (release 4e: a race configuration scores its own pictures only)
            if run is None:
                rows.append({"name": rid, "source": "run", "id": rid, "path": None, "ok": False,
                             "reason": "No such run.", "pictures": 0, "face": 0, "body": 0, "both": 0, "steps": 0})
                continue
            folder = run.disk_folder()
            name = unique(label_of(run, rid))
            src = {"source": "run", "id": rid}
            if folder is None:
                rows.append({"name": name, **src, "path": None, "ok": False, "reason": "This run has no folder here.",
                             "pictures": 0, "face": 0, "body": 0, "both": 0, "steps": 0})
                continue
            if run.live():
                rows.append({"name": name, **src, "path": None, "ok": False, "reason": "This run is running now.",
                             "pictures": 0, "face": 0, "body": 0, "both": 0, "steps": 0})
                continue
            racer = run.racer() if is_subrun(run) else None
            row, real = folder_row(name, None, Path(folder) / "probes", src, racer)
            if row["reason"] == "Not a folder on this PC.":
                row["reason"] = "This run has no probe pictures (probes/)."
            elif racer is not None and row["reason"] and row["reason"].startswith("No pictures"):
                row["reason"] = "This race configuration has no probe pictures of its own."
            rows.append(row)
            if row["ok"]:
                picked.append(run)  # (the default references come from the first picked run that can be scored)
                spec_runs.append([name, str(real)])
                if racer is not None:
                    racers[name] = racer
        for i, f in enumerate(folders):
            only(f, {"path", "name"})
            shown, path = typed_path(f.get("path"), f"folders[{i}]")
            nm = f.get("name")
            if nm is not None and (not isinstance(nm, str) or len(nm) > 200):
                raise bad(f"folders[{i}].name: a short text.")
            name = unique(nm or path.name)
            row, real = folder_row(name, shown, path, {"source": "folder", "id": None})
            rows.append(row)
            if row["ok"]:
                spec_runs.append([name, str(real)])
        # references
        refs = b.get("refs")
        ref_answer = {"from": None, "face": 0, "body": 0, "missing": [], "typed": None}
        face, body = [], []
        if refs is None or (isinstance(refs, dict) and refs.get("from")):
            rid = refs.get("from") if isinstance(refs, dict) else None
            if rid is not None and not isinstance(rid, str):
                raise bad("refs.from: a run id.")
            run = ui.resolver.resolve_any(rid) if rid else (picked[0] if picked else None)
            if rid and run is None:
                raise bad(f"refs.from: no run {rid} here.")
            if run is not None:
                cfg = run_config(run)
                ref_answer["from"] = rid or run.canonical
                network = 0
                for key, dest in (("face_refs", face), ("body_refs", body)):
                    for v in cfg.get(key) or []:
                        if not (isinstance(v, str) and v.strip()):
                            continue
                        if record_network_path(v):
                            # A record (maybe from an instance) names it, not the person: never looked up (on Windows
                            # that can reach the host over SMB and hand it the person's credentials).
                            network += 1
                            continue
                        (dest if os.path.exists(v) else ref_answer["missing"]).append(v)
                ref_answer["missing"] = [f"{len(ref_answer['missing'])} reference(s) of that run are not on this PC"] \
                    if ref_answer["missing"] else []
                if network:
                    ref_answer["missing"].append(
                        f"{network} reference(s) of that run are network or other non-local paths, not looked up")
        elif isinstance(refs, dict):
            only(refs, {"face", "body"})
            typed = {"face": [], "body": []}
            for key, dest in (("face", face), ("body", body)):
                vals = refs.get(key, [])
                if not isinstance(vals, list) or len(vals) > REFS_MAX:
                    raise bad(f"refs.{key}: a list of files or folders.")
                for j, v in enumerate(vals):
                    shown, p = typed_path(v, f"refs.{key}[{j}]")
                    typed[key].append(shown)
                    if not os.path.exists(p):
                        ref_answer["missing"].append(f"{shown}: not on this PC")
                    else:
                        dest.append(str(p))
            ref_answer["typed"] = typed
        else:
            raise bad('refs: {"from": run id} or {"face": [...], "body": [...]}.')
        ref_answer["face"], ref_answer["body"] = len(face), len(body)
        too_many_refs = len(face) + len(body) > REFS_TOTAL_MAX
        # baseline
        base_row, baseline = None, None
        if b.get("baseline") not in (None, ""):
            shown, path = typed_path(b["baseline"], "baseline")
            base_row, real = folder_row(BASELINE, shown, path, {"source": "folder", "id": None})
            baseline = str(real) if base_row["ok"] else None
        gpu = b.get("gpu", "cpu")
        gpus = sc.gpus()
        if gpu != "cpu" and gpu not in gpus:
            raise bad(f"gpu: cpu or one of {', '.join(gpus) or '(none on this PC)'}.")
        fw = b.get("face_weight", 70)
        if isinstance(fw, bool) or not isinstance(fw, (int, float)) or not 0 <= fw <= 100:
            raise bad("face_weight: 0 to 100 (%).")
        held = sc.refusal(gpu)
        refusals = [f"{r['name']}: {r['reason']}" for r in rows if not r["ok"]]
        if base_row is not None and not base_row["ok"]:
            refusals.append(f"Baseline: {base_row['reason']}")
        refusals += ref_answer["missing"]
        if too_many_refs:
            refusals.append(f"More than {REFS_TOTAL_MAX} references: put them in one folder and give that folder.")
        if not face and not body:
            refusals.append("No face or body references: nothing to score against.")
        n_face = sum(r["face"] + r["both"] for r in rows if r["ok"]) + (
            (base_row["face"] + base_row["both"]) if base_row and base_row["ok"] else 0)
        n_body = sum(r["body"] + r["both"] for r in rows if r["ok"]) + (
            (base_row["body"] + base_row["both"]) if base_row and base_row["ok"] else 0)
        total = sum(r["pictures"] for r in rows if r["ok"]) + (base_row["pictures"] if base_row and base_row["ok"]
                                                                else 0)
        estimate = round(SECONDS_LOAD + n_face * SECONDS_FACE * bool(face)
                         + n_body * (SECONDS_BODY_GPU if gpu != "cpu" else SECONDS_BODY_CPU) * bool(body and baseline))
        notes = []
        if body and not baseline:
            notes.append("No baseline folder: the body score has no zero, so there is no body score (face only).")
        answer = {"ok": not refusals and not held, "runs": rows, "baseline": base_row, "refs": ref_answer,
                  "pictures": total, "face_pictures": n_face, "body_pictures": n_body, "estimate_s": estimate,
                  "gpu": {"device": gpu, "free": held is None, "held_by": redact(held) if held else None},
                  "refusals": [redact(r) or "" for r in refusals], "notes": notes, "face_weight": fw}
        spec = None
        if not refusals and spec_runs:
            spec = {"runs": spec_runs, "face_refs": face, "body_refs": body, "baseline": baseline, "device": gpu,
                    "face_weight": float(fw) / 100.0,
                    "sources": [{"name": r["name"], "source": r["source"], "id": r["id"], "path": r["path"]}
                                for r in rows if r["ok"]],
                    "baseline_typed": base_row["path"] if base_row else None}
            if racers:  # (only when a race configuration is scored: the spec of any other scoring is as before)
                spec["racers"] = racers
        return {"answer": answer, "spec": spec, "picked": [r["id"] for r in rows if r["ok"] and r["source"] == "run"]}

    def recheck(p: dict):
        """Asked again under the start lock (webui.sf_start): a picked run that started running meanwhile, or a folder
        (a run's, a typed one, the baseline) that went away, refuses the start."""
        spec = p["spec"]

        def again():
            for rid in p["picked"]:
                run = ui.resolver.resolve_any(rid)
                if run is None or run.live():
                    return f"Not started: run {rid} is running now (or is gone); check again."
            lives = live_folders()
            for name, folder in spec["runs"] + ([[BASELINE, spec["baseline"]]] if spec.get("baseline") else []):
                f = Path(folder)
                if not f.is_dir():
                    return f"Not started: the folder of {name} is gone; check again."
                if any(f == lv or lv in f.parents for lv in lives):
                    return (f"Not started: the folder of {name} belongs to the training run that started meanwhile; "
                            "check again.")
            for ref in spec["face_refs"] + spec["body_refs"]:
                if not Path(ref).exists():
                    return "Not started: a reference is gone; check again."
            return None

        return again

    BODY_KEYS = {"runs", "folders", "refs", "baseline", "gpu", "face_weight"}

    @api.post("/compare/score-folders/check")
    def api_score_check(body=Depends(json_body)) -> Response:
        """What a scoring run would score (each folder's pictures, kinds and steps; the references; the baseline), a
        rough time, and whether its GPU is free now. Nothing is written or started."""
        b = as_dict(body)
        only(b, BODY_KEYS)
        return reply(plan(b)["answer"])

    @api.post("/compare/score-folders")
    def api_score_start(body=Depends(json_body)) -> Response:
        """{... as check, "start_key", "confirm": true}: start the scoring as a process of its own (one at a time), under
        the start lock with the GPU asked again. Idempotent by start_key."""
        b = as_dict(body)
        only(b, BODY_KEYS | {"start_key", "confirm"})
        if b.get("confirm") is not True:
            raise bad('Send {"confirm": true} to start the scoring.')
        key = b.get("start_key")
        if not isinstance(key, str) or not START_KEY_RE.match(key):
            raise bad("start_key: 8 to 80 letters, digits, - or _ (one per press).")
        got = keys.begin(key, fingerprint({k: b.get(k) for k in BODY_KEYS}))
        if got is StartKeys.BUSY:
            raise ApiError(409, "in_progress", "This start is still on its way.")
        if got is StartKeys.MISMATCH:
            raise ApiError(409, "start_key_reused", "This start_key was already used for another start; make a new one "
                                                    "for each press.")
        if got is not None:
            status, kept = got
            return reply({**kept, "repeat": True}, status)
        answer = None
        try:
            p = plan(b)
            if p["spec"] is None or p["answer"]["refusals"]:
                return reply({"error": "refused", "message": (p["answer"]["refusals"] or ["Nothing to score."])[0],
                              "check": p["answer"]}, 409)
            status = 200
            try:
                rid, message, outcome = scorer().start(p["spec"], recheck(p))
            except Exception as e:  # noqa: BLE001 - whether a process was made is not known
                rid, message, outcome = None, f"The scoring may have started ({type(e).__name__}: {e}).", "unknown"
            if outcome in ("refused", "failed"):  # (nothing runs: not kept, the same key may try again)
                return reply({"error": "refused", "message": redact(message), "check": p["answer"]}, 409)
            if outcome == "unknown":  # (kept: a retry must not start a second one)
                status = 502
                answer = {"error": "unknown", "id": rid, "message": redact(message) or "", "repeat": False}
                return reply(answer, status)
            answer = {"id": rid, "message": redact(message), "repeat": False}
            return reply(answer)
        finally:
            keys.finish(key, answer, status if answer is not None else 200)

    def root() -> Path:
        return Path(scorer().root())

    def summary_of(folder: Path, full: bool) -> dict:
        meta = scoreruns.read_json(folder / "run.json") or {}
        st = scoreruns.read_json(folder / "status.json") or {}
        state = scoreruns.state_of(folder)
        text = redact(st.get("text")) if state not in scoreruns.FINAL_STATES else None
        stopping = state not in scoreruns.FINAL_STATES and (folder / "STOP").exists()
        if stopping:  # (a run still loading its models stops when they are loaded)
            text = "Stopping after loading..." if state in ("queued", "loading") else "Stopping..."
        out = {"id": folder.name, "state": state, "created": meta.get("created"), "device": meta.get("device"),
               "names": [s.get("name") for s in meta.get("sources") or [] if isinstance(s, dict)],
               "text": text, "stopping": stopping,
               "frac": st.get("frac") if isinstance(st.get("frac"), (int, float)) else None}
        if not full:
            return out
        wb = folder / WORKBOOK
        out.update({"sources": [{k: s.get(k) for k in ("name", "source", "id", "path")}
                                for s in meta.get("sources") or [] if isinstance(s, dict)],
                    "baseline": meta.get("baseline_typed"), "face_weight": meta.get("face_weight"),
                    "summary": [str(x) for x in st.get("summary") or []] if state == "done" else [],
                    "error": redact(st.get("error") or meta.get("failed")) if state == "failed" else None,
                    "workbook": (f"/api/v1/compare/score-folders/{folder.name}/workbook"
                                 if state == "done" and wb.is_file() else None),
                    "by_step": [], "pictures": st.get("pictures")})
        if state == "done":
            try:
                from rulztrainer.score_folders import by_step

                data = json.loads((folder / "likeness_runs.json").read_text(encoding="utf-8"))
                out["by_step"] = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}
                                  for r in by_step(data)]
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return out

    def run_dir(rid: str) -> Path:
        """output/_compare/<rid> resolved, only when it lies inside the resolved results folder (no link or junction
        out of it)."""
        if not scoreruns.ID_RE.match(rid or ""):
            raise ApiError(404, "score", "No such scoring run.")
        d = scoreruns.inside(root(), root() / rid)
        if d is None or not d.is_dir():
            raise ApiError(404, "score", "No such scoring run.")
        return d

    @api.get("/compare/score-folders")
    def api_score_list() -> Response:
        return reply({"runs": [summary_of(d, False) for d in scoreruns.run_dirs(root())[:50]],
                      "live": scoreruns.live(root())})

    @api.get("/compare/score-folders/{rid}")
    def api_score_one(rid: str) -> Response:
        return reply(summary_of(run_dir(rid), True))

    @api.get("/compare/score-folders/{rid}/workbook")
    def api_score_workbook(rid: str, request: Request) -> Response:
        f = contained(run_dir(rid), WORKBOOK)
        if f is None or not f.is_file():
            raise ApiError(404, "file", "No workbook (yet).")
        return send_file(f, request, XLSX, {"Cache-Control": "no-store"}, download=True)

    @api.post("/compare/score-folders/{rid}/stop")
    def api_score_stop(rid: str, body=Depends(json_body)) -> Response:
        b = as_dict(body)
        only(b, {"confirm"})
        if b.get("confirm") is not True:
            raise bad('Send {"confirm": true} to stop the scoring.')
        run_dir(rid)
        ok, message = scorer().stop(rid)
        if not ok:
            raise ApiError(409, "state", redact(message))
        return reply({"id": rid, "message": message})
