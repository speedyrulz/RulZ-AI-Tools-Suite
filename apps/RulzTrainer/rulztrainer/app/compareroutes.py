"""The Compare page's extras for the new UI (docs/new-ui-contract.md, "Phase 4, release 4d"): the settings that
differ, experiment statistics, seed soup (Average now, and the probe-selected soup as a run) and post-hoc EMA.

Every action goes through the functions the classic page uses: webui.record_config and webui.compare_table (Compare
settings), webui.experiment_report (the Experiments section) and history.save_experiment_ex (its choices, one locked
writer for both pages), rulztrainer.averaging (Average now and post-hoc EMA: one averaging job at a time in this
process, never replacing a file), webui.soup_run_config plus the Start / Add to queue hooks and checks (blocking,
start_run, queue_add: the same start lock, GPU-held, live-test, queue and cleanup checks as Start and Queue again).

Files are named by opaque keys this server listed ("<run id>::<file name>", GET /compare/average/options): no path
from the browser is ever opened. Answers carry labels, file names and numbers, never a config body with a token or an
absolute path; error texts go through testroutes.redact. Every route is a plain def (the worker pool, never the event
loop); the averaging itself runs in a thread of its own, and the page follows it with GET /compare/average/jobs/{id}.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote

from fastapi import Depends
from starlette.responses import Response

from rulztrainer import averaging, history

from .answers import JSONResponse
from .runs import Run, contained
from .security import ApiError
from .subruns import NO_SETTINGS, RELAY_SOUP, is_subrun, output_name_ok, race_facts
from .testroutes import _AMZ, _AUTH, _HEX, _SECRET, ANSWERS_KEPT_FOR, START_KEY_RE, StartKeys, fingerprint, redact

COMPARE_MAX = 12  # runs one Compare page shows
FILES_MAX = 32  # files one soup or EMA takes
MEMORY_SHARE = 0.4  # an average's files may take up to this share of the free RAM (memory_refusal)
MEMORY_CAP = 8 << 30
EXPERIMENTS_WAIT = 2.0  # seconds the choices route waits for the experiments file's lock, then 409 busy  # ... or this many bytes when the free RAM cannot be read
KEY_SEP = "::"
JOBS_KEPT = 50
SUFFIX = ".safetensors"
METRICS = ("combined", "face", "body", "gold")
HOWS = ("mean", "best", "final")
DEFAULT_RANK = 32
DEFAULT_STRENGTHS = "1.0, 1.15, 1.3"
SIGMA_MAX = 0.288
EMA_DEFAULTS = {"mode": "power", "sigma": 0.15, "decay": 0.5, "end_decay": None, "rank": None}
NO_RUN = "No such run."
WAN22_14B = "Not available for Wan 2.2 A14B yet (two-expert LoRA pairs)."  # (webui.WAN22_14B_TOOLS_REASON)
_HF = re.compile(r"hf_[A-Za-z0-9]{10,}")
# a setting whose whole value is a secret by its name (a token, key, secret or password): never shown
SECRET_SETTING = re.compile(r"(?i)(^|_)(token|secret|password|passwd|api_?key|access_key|secret_key)$")
_BEARER = re.compile(r"(?i)bearer\s+\S+")


def scrub_value(text: str) -> str:
    """A setting's value as the settings table shows it: token-like parts taken out (hf_ tokens, Bearer values,
    `Authorization:` values, the value after token=, key=, api_key= ..., X-Amz-* values, hex strings of 32 or more
    characters), paths and addresses left as they are (the run page shows the same settings)."""
    out = _HF.sub("<token>", str(text))
    out = _BEARER.sub("Bearer <token>", out)
    out = _AMZ.sub(r"\1<signature>", out)
    out = _AUTH.sub(r"\1<token>", out)
    out = _SECRET.sub(r"\1<token>", out)
    return _HEX.sub("<token>", out)


def _spawn(fn) -> None:
    threading.Thread(target=fn, daemon=True, name="rulz-average").start()


class AverageJobs:
    """The averaging jobs this process ran (the last JOBS_KEPT): each {"id", "kind", "state", "message", ...}. start()
    is called with averaging.JOB_LOCK held by the caller; the job's thread releases it when it ends."""

    def __init__(self, spawn=_spawn, clock=time.time):
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self.spawn, self.clock = spawn, clock

    def start(self, kind: str, run: str, message: str, work, done) -> dict:
        jid = secrets.token_hex(6)
        job = {"id": jid, "kind": kind, "run": run, "state": "running", "message": message, "started": self.clock(),
               "ended": None, "result": None, "error": None}
        with self._lock:
            self._jobs[jid] = job
            while len(self._jobs) > JOBS_KEPT:
                self._jobs.popitem(last=False)

        def go():
            try:
                rep = work()
                result = done(rep)
                with self._lock:
                    job.update(state="done", result=result, message="Done.", ended=self.clock())
            except Exception as e:  # noqa: BLE001 - the classic text of the refusal or failure, redacted
                with self._lock:
                    job.update(state="failed", error=redact(str(e) or type(e).__name__), message="Not made.",
                               ended=self.clock())
            finally:
                averaging.JOB_LOCK.release()

        try:
            self.spawn(go)
        except BaseException:
            with self._lock:
                self._jobs.pop(jid, None)
            averaging.JOB_LOCK.release()
            raise
        return self.view(jid)

    def view(self, jid: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(jid)
            if job is None:
                return None
            out = dict(job)
        end = out["ended"] if out["ended"] is not None else self.clock()
        out["seconds"] = round(max(0.0, end - out["started"]), 1)
        return out

    def recent(self) -> list[dict]:
        with self._lock:
            ids = list(self._jobs)
        return [v for v in (self.view(j) for j in reversed(ids)) if v is not None]


def _num(value) -> float | None:
    import math

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        f = float(value)
    except OverflowError:  # (a whole number no float holds)
        return None
    return f if math.isfinite(f) else None


def _round(value, nd: int = 4):
    f = _num(value)
    return None if f is None else round(f, nd)


def register(api, ui, *, json_body, no_store: dict) -> None:
    hooks = ui.hooks
    jobs = AverageJobs()
    keys = StartKeys(keep_for=ANSWERS_KEPT_FOR)
    ui.average_jobs = jobs  # (tests reach them through ui)
    ui.soup_run_keys = keys

    def reply(data, status: int = 200) -> Response:
        return JSONResponse(data, status_code=status, headers=no_store)

    def bad(message: str) -> ApiError:
        return ApiError(400, "bad_request", message)

    def need(hook, what: str):
        if hook is None:
            raise ApiError(503, "unavailable", f"{what} is not available here.")
        return hook

    def as_dict(body) -> dict:
        if not isinstance(body, dict):
            raise bad("The body must be a JSON object.")
        return body

    def only(body: dict, allowed: set) -> None:
        extra = sorted(set(body) - allowed)
        if extra:
            raise bad(f"The body does not take: {', '.join(extra)}.")

    def records() -> list[dict]:
        return ui.resolver.history_index().records

    def label_of(run: Run | None, rid: str) -> str:
        try:
            if run is not None and isinstance(run.record, dict):
                if hooks.history_label is not None:
                    return str(hooks.history_label(run.record))
                from .comparescale import history_label

                return history_label(run.record)
            if run is not None:
                return str(run.summary().get("job") or rid)
        except Exception:  # noqa: BLE001
            pass
        return rid

    def run_ids(text: str, least: int) -> list[str]:
        ids = list(dict.fromkeys(p.strip() for p in str(text or "").split(",") if p.strip()))
        if len(ids) < least:
            raise bad(f"Give {least} or more runs: ?runs=id1,id2.")
        if len(ids) > COMPARE_MAX:
            raise bad(f"Compare takes at most {COMPARE_MAX} runs.")
        return ids

    def arch_of(run: Run) -> str:
        rec = run.record if isinstance(run.record, dict) else {}
        if rec.get("arch"):
            return str(rec["arch"])
        cfg = rec.get("config_all") if isinstance(rec.get("config_all"), dict) else {}
        return str(cfg.get("model_arch") or "")

    def a14b(run: Run) -> bool:
        from .rules import is_wan22_14b_arch

        try:
            return bool(is_wan22_14b_arch(arch_of(run)))
        except Exception:  # noqa: BLE001
            return False

    def run_url(run: Run) -> str:
        return quote(run.canonical, safe=":")

    def job_of(run: Run, folder: Path) -> str:
        """The run's job name (its files are <job>_<step>.safetensors): the record's, else the folder's name (a
        Fleet download or a renamed folder keeps the record's job)."""
        rec = run.record if isinstance(run.record, dict) else {}
        job = str(rec.get("job") or "").strip()
        return job if job and "/" not in job and "\\" not in job else folder.name

    # ================================================================ settings that differ

    @api.get("/compare/settings")
    def api_compare_settings(runs: str = "") -> Response:
        """The settings that differ between 2-12 runs, by the classic Compare settings (webui.compare_table: settings a
        run did not record are left out for every run and the answer is marked partial)."""
        table = need(hooks.compare_table, "Compare settings")
        rows_in, shown, unavailable = [], [], []
        recs = records()
        from . import runview

        for rid in run_ids(runs, 2):
            run = ui.resolver.resolve_any(rid)  # (release 4e: a race configuration's own settings)
            if run is None:
                unavailable.append({"id": rid, "label": rid, "reason": NO_RUN})
                continue
            label = label_of(run, rid)
            try:
                if getattr(run, "subrun", False):  # never record_config: it falls back to the parent's config.yaml
                    got = runview.config_answer(run)
                    data, notrec = (got["config"], got["missing"]) if got else ({}, [])
                elif run.record is not None and hooks.record_config is not None:
                    data, notrec = hooks.record_config(run.record, recs)
                else:
                    got = runview.config_answer(run)
                    data, notrec = (got["config"], got["missing"]) if got else ({}, [])
            except Exception:  # noqa: BLE001 - an odd record: this run is left out, the others compared
                data, notrec = {}, []
            if not data:
                unavailable.append({"id": rid, "label": label, "reason": "This run has no settings on record."})
                continue
            rows_in.append((label, data, list(notrec)))
            shown.append({"id": rid, "label": label, "partial": bool(notrec)})
        if len(rows_in) < 2:
            raise ApiError(409, "state", "Fewer than two of these runs have settings to compare.")
        columns, rows, partial = table(rows_in)
        skip = sorted({k for _, _, notrec in rows_in for k in notrec})
        out_rows = []
        for row in rows:  # (compared before anything is scrubbed: a difference stays one)
            setting = str(row.get("setting"))
            raw = [str(row.get(f"c{i}", "")) for i in range(len(rows_in))]
            if SECRET_SETTING.search(setting) and not row.get("head"):
                values = ["<hidden>" if v.strip() else "" for v in raw]
            else:
                values = [scrub_value(v) for v in raw]
            # a difference the scrub hid (two tokens both shown as <token>): said, so the row is not a riddle
            hidden = len(set(values)) < len(set(raw))
            out_rows.append({"setting": setting, "head": bool(row.get("head")), "values": values,
                             "hidden_difference": hidden})
        return reply({"runs": shown, "rows": out_rows, "same": len(out_rows) <= 1, "partial": bool(partial),
                      "left_out": skip, "unavailable": unavailable})

    # ================================================================ experiments

    def history_root() -> Path | None:
        root = ui.resolver.history_root
        try:
            return Path(root()) if root is not None else None
        except OSError:
            return None

    def experiments_of(recs: list[dict]) -> "OrderedDict[str, list[dict]]":
        found: OrderedDict[str, list[dict]] = OrderedDict()
        for rec in recs:  # (newest first, as the classic picker lists them)
            name = history.experiment_of(rec)[0]
            if name:
                found.setdefault(name, []).append(rec)
        return found

    def saved_choices(root: Path | None) -> tuple[dict, bool]:
        """({name: choices}, unreadable: the file is there and could not be read)."""
        if root is None:
            return {}, False
        path = root / history.EXPERIMENTS_FILE
        try:
            got, corrupt = history._read_experiments_for_write(path)
        except history.ExperimentsUnreadable:
            return history.load_experiments(root), True
        return got, corrupt

    def clean_choices(saved: dict) -> dict:
        """The classic section's reading of saved choices (load_exp_choices): unknown values fall back."""
        start = saved.get("start")
        return {"metric": saved.get("metric") if saved.get("metric") in METRICS else "combined",
                "start": start if isinstance(start, int) and not isinstance(start, bool) and start >= 0 else "half",
                "how": saved.get("how") if saved.get("how") in HOWS else "mean",
                "baseline_arm": str(saved.get("baseline_arm") or "")}

    def arms_of(recs: list[dict]) -> list[dict]:
        arms: OrderedDict[str, dict] = OrderedDict()
        for rec in sorted(recs, key=lambda r: _num(r.get("started")) or 0.0):  # (an odd started value: first)
            arm = history.experiment_of(rec)[1] or "(no arm)"
            row = arms.setdefault(arm, {"arm": arm, "runs": 0, "finished": 0, "ids": []})
            row["runs"] += 1
            row["finished"] += rec.get("state") == "finished"
            row["ids"].append(f"history:{rec.get('id')}")
        return list(arms.values())

    @api.get("/experiments")
    def api_experiments() -> Response:
        """The experiments in the history (newest first), each with its arms and runs and its saved choices."""
        found = experiments_of(records())
        saved, unreadable = saved_choices(history_root())
        out = [{"name": name, "runs": len(recs), "arms": arms_of(recs), "choices": clean_choices(saved.get(name, {}))}
               for name, recs in found.items()]
        return reply({"experiments": out, "choices_unreadable": unreadable, "metrics": list(METRICS),
                      "hows": list(HOWS)})

    def parse_start(value):
        if value in (None, ""):
            return None
        if isinstance(value, bool):
            raise bad('start is "half" or a step number (0 or more).')
        if value == "half":
            return "half"
        if isinstance(value, int) and 0 <= value <= 999_999_999:
            return value
        if isinstance(value, str) and value.isascii() and value.isdigit() and len(value) <= 9:
            return int(value)
        raise bad('start is "half" or a step number (0 or more).')

    def choices_from(name: str, metric, start, how, baseline) -> dict:
        saved = clean_choices(saved_choices(history_root())[0].get(name, {}))
        if metric not in (None, "") and metric not in METRICS:
            raise bad(f"metric is one of {', '.join(METRICS)}.")
        if how not in (None, "") and how not in HOWS:
            raise bad(f"how is one of {', '.join(HOWS)}.")
        if baseline is not None and not isinstance(baseline, str):
            raise bad("baseline_arm is a text.")
        start = parse_start(start)
        return {"metric": metric or saved["metric"], "start": saved["start"] if start is None else start,
                "how": how or saved["how"], "baseline_arm": saved["baseline_arm"] if baseline is None else baseline}

    def report_view(rep: dict) -> dict:
        rows = []
        for r in rep.get("rows") or []:
            seeds = list(r.get("seeds") or [])
            pts = [{"label": str(lbl), "score": _round(v, 3), "seed": seeds[i] if i < len(seeds) else None}
                   for i, (lbl, v) in enumerate(r.get("points") or [])]
            rows.append({"arm": str(r.get("arm")), "runs": int(r.get("runs") or 0), "total": int(r.get("total") or 0),
                         "mean": _round(r.get("mean"), 3), "sd": _round(r.get("sd"), 3),
                         "ci_low": _round(r.get("ci_low"), 3), "ci_high": _round(r.get("ci_high"), 3),
                         "copy_over": int(r.get("copy_over") or 0), "kept": _round(r.get("kept"), 4),
                         "source": str(r.get("source") or "-"), "points": pts,
                         "labels": [str(x) for x in r.get("labels") or []]})
        return {"rows": rows, "arms": [str(a) for a in rep.get("arms") or []], "baseline": str(rep.get("baseline") or ""),
                "verdicts": [str(v) for v in rep.get("verdicts") or []], "pool": str(rep.get("pool") or "")}

    @api.get("/experiments/report")
    def api_experiment_report(name: str = "", metric: str = "", start: str = "", how: str = "",
                              baseline: str | None = None) -> Response:
        """One experiment's numbers by the classic section's own function (webui.experiment_report): the choices left
        out are the experiment's saved ones (the classic defaults when none are saved)."""
        report = need(hooks.experiment_report, "Experiment statistics")
        recs = records()
        if not name or name not in experiments_of(recs):
            raise ApiError(404, "experiment", "No experiment of that name in your runs.")
        choices = choices_from(name, metric, start, how, baseline)
        job_dir_of = None
        if hooks.history_job_dir is not None:
            def job_dir_of(rec):
                return hooks.history_job_dir(rec, recs)
        try:
            rep = report(name, recs, choices, job_dir_of=job_dir_of)
        except Exception as e:  # noqa: BLE001 - runstats missing or a failure while reading
            raise ApiError(500, "report", redact(f"Could not compare this experiment: {e}")) from e
        return reply({"name": name, "choices": choices, **report_view(rep)})

    @api.put("/experiments/choices")
    def api_experiment_choices(body=Depends(json_body)) -> Response:
        """{"name", "metric", "start", "how", "baseline_arm"}: kept for the experiment in the history's
        _experiments.json, by the one locked writer both pages use (history.save_experiment_ex)."""
        b = as_dict(body)
        only(b, {"name", "metric", "start", "how", "baseline_arm"})
        name = b.get("name")
        if not isinstance(name, str) or not name.strip():
            raise bad("name: the experiment.")
        if name not in experiments_of(records()):
            raise ApiError(404, "experiment", "No experiment of that name in your runs.")
        if b.get("metric") not in METRICS or b.get("how") not in HOWS:
            raise bad(f"metric is one of {', '.join(METRICS)}; how one of {', '.join(HOWS)}.")
        start = parse_start(b.get("start"))
        base = b.get("baseline_arm", "")
        if not isinstance(base, str) or len(base) > 200:
            raise bad("baseline_arm is a text.")
        choices = {"metric": b["metric"], "start": "half" if start is None else start, "how": b["how"],
                   "baseline_arm": base}
        root = history_root()
        if root is None:
            raise ApiError(503, "history", "The history folder is not available.")
        try:
            kept, moved = history.save_experiment_ex(name, choices, root, wait=EXPERIMENTS_WAIT)
        except history.ExperimentsBusy as e:
            raise ApiError(409, "busy", str(e)) from e
        except history.ExperimentsUnreadable as e:
            raise ApiError(409, "unreadable", redact(str(e))) from e
        except history.HistoryUnavailable as e:
            raise ApiError(503, "history", "The history folder is not available.") from e
        except PermissionError as e:  # (Windows: another program holds the file for a moment)
            raise ApiError(409, "busy", "Your experiment choices file is in use by another program; nothing was "
                                        "saved. Try again in a moment.") from e
        except OSError as e:
            raise ApiError(500, "write", redact(f"Your choices could not be saved: {e}")) from e
        return reply({"name": name, "choices": kept, "moved_aside": moved})

    # ================================================================ files to average

    def file_key(run_id: str, name: str) -> str:
        return f"{run_id}{KEY_SEP}{name}"

    def file_row(run_id: str, p: Path, run: Run, job: str) -> dict | None:
        from rulztrainer import ckptnames

        try:
            st = p.stat()
        except OSError:
            return None
        if is_subrun(run) and run.file_job and p.name.startswith(run.file_job + "_"):
            job = run.file_job  # (a race configuration's own names: <job>_<name>_000100 is its step save)
        c = ckptnames.parse(p.name, prefix=job)  # (the record's job, as run_checkpoints: a renamed folder keeps it)
        kind = c.kind if c else "other"
        return {"key": file_key(run_id, p.name), "name": p.name, "kind": kind,
                "step": c.step if c is not None and c.kind == "step" else None,
                "expert": c.expert if c is not None else None, "size": st.st_size, "modified": st.st_mtime,
                "url": f"/api/v1/runs/{run_url(run)}/files/{quote(p.name)}"}

    def folder_files(folder: Path) -> list[Path]:
        """The run folder's LoRA files, a link or junction pointing outside the folder left out (contained)."""
        try:
            names = sorted(p.name for p in folder.iterdir() if p.name.endswith(SUFFIX))
        except OSError:
            return []
        return [folder / n for n in names if contained(folder, n) is not None]

    def own_checkpoints(folder: Path, job: str, run: Run | None = None) -> list[Path]:
        """averaging.run_checkpoints, a link pointing outside the folder left out (contained). A race configuration
        (release 4e): its own step saves only (subruns.RaceConfigRun.step_saves)."""
        found = run.step_saves() if is_subrun(run) else averaging.run_checkpoints(folder, job)
        return [p for p in found if contained(folder, p.name) is not None]

    def run_files(run: Run, folder: Path) -> list[Path]:
        """folder_files; a race configuration's: only the files attributed to it (own_file)."""
        found = folder_files(folder)
        return [p for p in found if run.own_file(p.name)] if is_subrun(run) else found

    def out_job(run: Run, folder: Path) -> str:
        """The job name an average's output is named after: the run's, or a race configuration's <job>_<name>
        (its outputs are then its own files: subruns.adapter_owner)."""
        return (run.file_job or job_of(run, folder)) if is_subrun(run) else job_of(run, folder)

    MIXED_SOUP = "This soup mixes configurations, so it is in the race's own files, not in a column."
    NO_OUTPUT_NAME = ("No name for this output reads as {whose} alone: the race's configurations' names would also "
                      "read it as theirs. Nothing is written.")

    def name_rule(run: Run, first: Path):
        """(accept, refusal) for an output whose first name is `first` (then -2, -3 ...) in a race's folder (fix
        s2-4): accept(name) takes only a name that subruns.adapter_owner gives uniquely to this configuration (or, for
        the race's own output, to nobody); refusal when none of the names does. (None, None) for a run that is no
        race."""
        try:
            facts = run.facts if is_subrun(run) else race_facts(run)
        except Exception:  # noqa: BLE001  (a record this code cannot read: not a race it can name for)
            facts = None
        if facts is None or not facts.names or not facts.job:
            return None, None
        want = run.name if is_subrun(run) else None
        names, job = list(facts.names), facts.job

        def accept(name: str) -> bool:
            return output_name_ok(name, job, names, want)

        if not averaging.output_names(first, accept):
            whose = f"{run.name}'s" if want is not None else "the race's own"
            return accept, NO_OUTPUT_NAME.format(whose=whose)
        return accept, None

    def soup_owner(got: list) -> tuple[Run, str, str | None]:
        """(the run the soup is written for, its id, a note) by fix s2-5: all files of ONE configuration: that
        configuration (its own name); files mixing a race's configurations (or a configuration and the race's own
        files): the race itself (<job>_soup_plain, in no column) and MIXED_SOUP; anything else the 4d rule, the first
        file's run, but a race configuration first gives the race (never a configuration's name)."""
        first, first_id = got[0][0], got[0][2]
        if not is_subrun(first):  # (the race's own file first with its configurations' files: the race's soup too)
            mixes = any(is_subrun(r) and r.parent.canonical == first.canonical for r, _, _ in got)
            same = all((r.parent.canonical if is_subrun(r) else r.canonical) == first.canonical for r, _, _ in got)
            return first, first_id, MIXED_SOUP if mixes and same else None
        if all(is_subrun(r) and r.parent.canonical == first.parent.canonical and r.name == first.name
               for r, _, _ in got):
            return first, first_id, None
        race = first.parent
        same_race = all((r.parent.canonical if is_subrun(r) else r.canonical) == race.canonical for r, _, _ in got)
        return race, race.canonical, MIXED_SOUP if same_race else (
            "The first file is a race configuration's, and the others are not all its own: the soup is in the race's "
            "own files, not in a column.")

    @api.get("/compare/average/options")
    def api_average_options(runs: str = "") -> Response:
        """What Average now and post-hoc EMA can take from the Compare page's runs: each run's LoRA files on this PC
        (opaque keys), its own step checkpoints (for EMA) and why a run cannot take part."""
        out = []
        for rid in run_ids(runs, 1):
            run = ui.resolver.resolve_any(rid)  # (release 4e: a race configuration offers its own files only)
            row = {"id": rid, "label": label_of(run, rid), "job": "", "ok": False, "reason": None, "live": False,
                   "files": [], "checkpoints": []}
            folder = run.disk_folder() if run is not None else None
            if run is None:
                row["reason"] = NO_RUN
            elif folder is None or not Path(folder).is_dir():
                row["reason"] = "This run has no files on this PC."
            elif a14b(run):
                row["reason"] = WAN22_14B
            else:
                folder = Path(folder)
                row["job"] = job_of(run, folder)
                row["live"] = run.live()
                row["files"] = [r for r in (file_row(rid, p, run, row["job"]) for p in run_files(run, folder))
                                if r is not None]
                row["checkpoints"] = [file_key(rid, p.name) for p in own_checkpoints(folder, row["job"], run)]
                row["ok"] = bool(row["files"]) and not row["live"]
                if row["live"]:
                    row["reason"] = "This run is running now: average its files when it has ended."
                elif not row["files"]:
                    row["reason"] = "No LoRA files in this run's folder."
            out.append(row)
        return reply({"runs": out, "busy": averaging.busy(), "defaults": {"rank": DEFAULT_RANK,
                                                                          "strengths": DEFAULT_STRENGTHS,
                                                                          "ema": EMA_DEFAULTS}})

    def resolve_key(key) -> tuple[Run, Path, str]:
        """(run, file, run id) of a key this server listed; 400 for anything else, 404 when it is gone, 409 when the
        run cannot take part (running now, Wan 2.2 A14B)."""
        if not isinstance(key, str) or KEY_SEP not in key or len(key) > 600:
            raise bad("files: keys from GET /compare/average/options.")
        rid, _, name = key.rpartition(KEY_SEP)
        if not name.endswith(SUFFIX) or "/" in name or "\\" in name or name in (".", ".."):
            raise bad("files: keys from GET /compare/average/options.")
        run = ui.resolver.resolve_any(rid)  # (release 4e: a race configuration's key names one of its own files)
        if run is None:
            raise ApiError(404, "run", NO_RUN)
        folder = run.disk_folder()
        f = contained(folder, name) if folder is not None else None
        if is_subrun(run) and not run.own_file(name):  # (checked again here, not only in the listing)
            raise ApiError(404, "file", redact(f"{name} is not one of that race configuration's files."))
        if f is None or not f.is_file():
            raise ApiError(404, "file", redact(f"{name} is not in that run's folder any more."))
        if run.live():
            raise ApiError(409, "state", redact(f"{label_of(run, rid)} is running now: average its files when it has "
                                               "ended."))
        if a14b(run):
            raise ApiError(409, "refused", WAN22_14B)
        return run, f, rid

    def resolve_files(value, least: int = 2) -> list[tuple[Run, Path, str]]:
        if not isinstance(value, list) or not value:
            raise bad("files: a list of keys from GET /compare/average/options.")
        if len(value) > FILES_MAX:
            raise bad(f"At most {FILES_MAX} files.")
        if len(set(map(str, value))) != len(value):
            raise bad("The same file is listed twice.")
        got = [resolve_key(k) for k in value]
        if len({os.path.normcase(str(f)) for _, f, _ in got}) != len(got):  # (two ids of one run: an alias of the same file)
            raise bad("The same file is listed twice.")
        if len(got) < least:
            raise ApiError(409, "refused", f"Pick {least} or more files.")
        why = averaging.expert_refusal([f for _, f, _ in got])
        if why:
            raise ApiError(409, "refused", redact(why))
        return got

    def memory_refusal(files: list[Path]) -> str | None:
        """An average reads every file into memory: refused when their total size passes MEMORY_SHARE of the RAM free
        now (psutil), or MEMORY_CAP without psutil."""
        total = 0
        for f in files:
            try:
                total += f.stat().st_size
            except OSError:
                pass
        try:
            import psutil

            limit = int(psutil.virtual_memory().available * MEMORY_SHARE)
        except Exception:  # noqa: BLE001
            limit = MEMORY_CAP
        if total > limit:
            gib = 1 << 30
            return (f"These files come to {total / gib:.1f} GB and the average holds them all in memory; that is more "
                    f"than this PC can spare now ({limit / gib:.1f} GB). Pick fewer or smaller files, or free memory.")
        return None

    def family_of(run: Run, f: Path) -> str:
        """The model a file was trained on: the run's record (arch), else the file's modelspec.architecture."""
        arch = arch_of(run)
        if arch:
            return arch
        try:
            meta = averaging.read_header(f).get("__metadata__") or {}
        except (OSError, ValueError, UnicodeDecodeError):
            return ""
        return str(meta.get("modelspec.architecture") or "").removesuffix("/lora") if isinstance(meta, dict) else ""

    def soup_refusal(got: list, rank) -> str | None:
        """What Average now and the soup run refuse before anything starts: soup.read_ingredient's refusals from the
        files' headers (averaging.ingredient_refusal) and files of different models."""
        why = averaging.ingredient_refusal([f for _, f, _ in got], rank)
        if why:
            return redact(why)
        families = {family_of(r, f) for r, f, _ in got} - {""}
        if len(families) > 1:
            return ("These files were trained on different models; a soup averages LoRAs of one model: "
                    + ", ".join(sorted(families)) + ".")
        return None

    def rank_of(value, default, allow_none: bool = False):
        if value is None and allow_none:
            return None
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 4096:
            raise bad("rank: a whole number from 0 (exact) to 4096.")
        return value

    def need_confirm(body: dict, what: str) -> None:
        if body.get("confirm") is not True:
            raise bad(f"Send {{\"confirm\": true}} to {what}.")

    def result_of(run: Run, kind: str, note: str | None = None):
        """What a finished job answers: the new file (its name, its address among the run's files) and the report.
        note: where the file went when that is not the obvious place (a soup of mixed configurations), first in the
        text and as `note`."""
        def done(rep: dict) -> dict:
            from rulztrainer import posthoc_ema, soup

            out = Path(rep["out"])  # (written: from here on a failure only thins the answer, the job is done)
            answer = {"file": out.name, "url": f"/api/v1/runs/{run_url(run)}/files/{quote(out.name)}",
                      "saved": f"/api/v1/runs/{run_url(run)}/saved", "text": note or "", "report": {}, "note": note}
            try:
                text = soup.describe(rep) if kind == "soup" else posthoc_ema.describe(rep)
                answer["text"] = redact(" ".join(t for t in (note, text) if t))
                report = {k: _round(rep.get(k)) for k in ("agreement", "norm_ratio", "energy", "strength",
                                                          "effective_step") if rep.get(k) is not None}
                report.update({k: int(rep[k]) for k in ("layers", "ingredients", "rank") if k in rep})
                if kind == "ema":
                    report["steps"] = [int(s) for s in rep.get("steps") or []]
                    report["weights"] = [_round(w) for w in rep.get("weights") or []]
                    report["how"] = str(rep.get("how") or "")
                answer["report"] = report
            except Exception:  # noqa: BLE001
                answer["text"] = f"Made {out.name} (its report could not be read)."
            return answer
        return done

    def take_lock() -> None:
        if not averaging.JOB_LOCK.acquire(blocking=False):
            raise ApiError(409, "busy", averaging.BUSY)

    @api.post("/compare/soup")
    def api_compare_soup(body=Depends(json_body)) -> Response:
        """{"files": [keys], "rank": 32, "confirm": true}: Average now (seed soup at strength 1, no probes) as a
        background job on the CPU. The soup is written to the FIRST file's run folder as
        <job>_soup_plain.safetensors (the next free name: -2, -3 ...), with every input's run id and file name in its
        metadata. 202 {"job"}; 409 `busy` while another averaging job runs (either page)."""
        b = as_dict(body)
        only(b, {"files", "rank", "confirm"})
        need_confirm(b, "make the soup")
        rank = rank_of(b.get("rank"), DEFAULT_RANK)
        got = resolve_files(b.get("files"))
        why = soup_refusal(got, rank) or memory_refusal([f for _, f, _ in got])
        if why:
            raise ApiError(409, "refused", why)
        owner, owner_id, note = soup_owner(got)
        folder = Path(owner.disk_folder())  # (a race configuration's: the race's folder)
        job = out_job(owner, folder)  # (a configuration's soup: <job>_<name>_soup_plain, its own file)
        accept, why = name_rule(owner, averaging.soup_output(folder, job))
        if why:
            raise ApiError(409, "refused", redact(why))
        provenance = {"rulztrainer_soup_owner": owner_id,
                      "rulztrainer_soup_inputs": json.dumps([{"run": rid, "file": f.name} for _, f, rid in got])}
        files = [f for _, f, _ in got]
        take_lock()
        view = jobs.start("soup", owner_id, f"Averaging {len(files)} files...",
                          lambda: averaging.make_plain_soup(files, folder, job, rank, provenance, held=True,
                                                            accept=accept),
                          result_of(owner, "soup", note))
        return reply({"job": view, "note": note}, 202)

    def ema_number(value, name: str, low: float, high: float, low_open: bool = False):
        f = _num(value)
        if f is None or not (low < f if low_open else low <= f) or not f < high:
            raise bad(f"{name}: a number from {low:g} to below {high:g}.")
        return f

    @api.post("/runs/{run_id}/ema")
    def api_run_ema(run_id: str, body=Depends(json_body)) -> Response:
        """{"files": "checkpoints" | [keys of this run's step checkpoints], "mode": "power" | "decay", "sigma": 0.15,
        "decay": 0.5, "end_decay": null, "rank": null, "confirm": true}: post-hoc EMA of this run's checkpoints as a
        background job on the CPU, written to the run's folder as <job>_posthoc_ema_<tag>.safetensors (the next free
        name). "checkpoints": the run's own step saves (never a final, best, soup or EMA file). 202 {"job"}."""
        b = as_dict(body)
        only(b, {"files", "mode", "sigma", "decay", "end_decay", "rank", "confirm"})
        need_confirm(b, "make the average")
        run = ui.resolver.get(run_id, allow_subrun=True)  # (release 4e: a configuration's own step saves)
        folder = run.disk_folder()
        if folder is None or not Path(folder).is_dir():
            raise ApiError(409, "state", "This run has no files on this PC.")
        folder = Path(folder)
        if run.live():
            raise ApiError(409, "state", "This run is running now: average its checkpoints when it has ended.")
        if a14b(run):
            raise ApiError(409, "refused", WAN22_14B)
        mode = b.get("mode", "power")
        if mode not in ("power", "decay"):
            raise bad('mode is "power" or "decay".')
        power = mode == "power"
        sigma = ema_number(b.get("sigma", EMA_DEFAULTS["sigma"]), "sigma", 0.0, SIGMA_MAX, low_open=True) \
            if power else None
        decay = ema_number(b.get("decay", EMA_DEFAULTS["decay"]), "decay", 0.0, 1.0) if not power else 0.5
        end = b.get("end_decay")
        end = None if power or end is None else ema_number(end, "end_decay", 0.0, 1.0)
        rank = rank_of(b.get("rank"), None, allow_none=True)
        job = job_of(run, folder)
        own = own_checkpoints(folder, job, run)
        out = out_job(run, folder)  # (a configuration's: <job>_<name>_posthoc_ema_..., never the race's name)
        sel = b.get("files", "checkpoints")
        if sel == "checkpoints":
            files = own
        else:
            got = resolve_files(sel)
            mine = {p.name for p in own}
            for r, f, _ in got:
                # (one folder holds every configuration of a race: the file must also be one of THIS one's saves,
                # the `mine` check below)
                if r.disk_folder() is None or Path(r.disk_folder()).resolve() != folder.resolve():
                    raise ApiError(409, "refused", "Post-hoc EMA averages one run's checkpoints: every file must be "
                                                   "this run's.")
                if f.name not in mine:
                    raise ApiError(409, "refused", redact(f"{f.name} is not one of this run's step checkpoints "
                                                          "(post-hoc EMA orders them by the step in their names; a "
                                                          "final, best, soup or EMA file has none)."))
            files = [f for _, f, _ in got]
        if len(files) < 2:
            raise ApiError(409, "refused", "Post-hoc EMA needs 2 or more of this run's step checkpoints.")
        if len(files) > FILES_MAX:
            raise ApiError(409, "refused", f"Post-hoc EMA takes at most {FILES_MAX} checkpoints: pick some.")
        why = averaging.ingredient_refusal(files) or memory_refusal(files)
        if why:
            raise ApiError(409, "refused", redact(why))
        accept, why = name_rule(run, averaging.ema_output(folder, out, averaging.ema_tag(power, sigma, decay, end)))
        if why:
            raise ApiError(409, "refused", redact(why))
        take_lock()
        view = jobs.start("ema", run_id, f"Averaging {len(files)} checkpoints...",
                          lambda: averaging.make_posthoc(files, folder, out, power=power, sigma=sigma,
                                                         beta=decay, beta2=end, rank=rank, held=True, accept=accept),
                          result_of(run, "ema"))
        return reply({"job": view}, 202)

    @api.get("/compare/average/jobs")
    def api_average_jobs() -> Response:
        return reply({"busy": averaging.busy(), "jobs": jobs.recent()})

    @api.get("/compare/average/jobs/{jid}")
    def api_average_job(jid: str) -> Response:
        view = jobs.view(jid)
        if view is None:
            raise ApiError(404, "job", "No such averaging job (the server keeps the last 50).")
        return reply({"job": view})

    # ================================================================ the probe-selected soup, as a run

    def soup_plan(b: dict) -> dict:
        """The soup run's config and what the page shows before the confirm: {"cfg", "answer"}. Raises ApiError for a
        body that is not one; a refusal of the classic function is the answer's `refusal`."""
        build = need(hooks.soup_run_config, "The probe-selected soup")
        check = need(hooks.blocking, "Starting a run")
        got = resolve_files(b.get("files"))
        rank = rank_of(b.get("rank"), DEFAULT_RANK)
        strengths = b.get("strengths", DEFAULT_STRENGTHS)
        name = b.get("name", "")
        if not isinstance(strengths, str) or len(strengths) > 200:
            raise bad("strengths: numbers above 0, separated by commas.")
        if not isinstance(name, str) or len(name) > 120:
            raise bad("name: a job name, or empty for <job>-soup.")
        src_run, _, src_id = got[0]
        files = [{"key": file_key(rid, f.name), "run": rid, "name": f.name} for _, f, rid in got]
        answer = {"ok": False, "can_queue": False, "source": {"id": src_id, "label": label_of(src_run, src_id),
                                                              "job": str((src_run.record or {}).get("job") or "")},
                  "job": None, "files": files, "rank": rank, "strengths": None, "refusal": None, "start": [],
                  "queue": [], "warnings": [], "notes": []}
        if src_run.record is None:
            answer["refusal"] = "The first file's run has no settings on record, so the soup has no model, probes " \
                                "and references to use."
            return {"cfg": None, "answer": answer}
        src_rec = src_run.record
        if any(is_subrun(r) and r.relay for r, _, _ in got):
            answer["refusal"] = RELAY_SOUP
            return {"cfg": None, "answer": answer}
        if is_subrun(src_run):
            # release 4e: from the configuration's own settings (race.py's override code, race keys off: a plain run),
            # under a job name of its own (<job>_<name>-soup unless one is given), never the race's folder; never from
            # a relay's (one shared lineage), never with the race's config.yaml behind it (no settings: refused)
            if not src_run.settings_view() or not isinstance(src_rec.get("config_all"), dict):
                answer["refusal"] = NO_SETTINGS
                return {"cfg": None, "answer": answer}
            if soup_owner(got)[0] is src_run:
                # (soup_run_config names the run <record job>-soup: here <job>_<name>-soup; the copy is never written)
                answer["source"]["job"] = src_run.file_job
                src_rec = {**src_rec, "job": src_run.file_job}
            else:  # fix s2-5: files of several configurations (or other runs): the 4d rule, the first file's run's
                # settings (this configuration's), but the race's name (<job>-soup), never one configuration's
                answer["notes"].append(redact(
                    f"These files are not all {label_of(src_run, src_id)}'s: the soup run uses its settings (the "
                    "first file's), under the race's name."))
        why = soup_refusal(got, rank)
        if why:
            answer["refusal"] = why
            return {"cfg": None, "answer": answer}
        try:
            plan = build(src_rec, records(), [str(f) for _, f, _ in got], rank, strengths, name.strip())
        except Exception as e:  # noqa: BLE001 - the classic refusal (RunRefused) or what broke
            answer["refusal"] = redact(getattr(e, "message", None) or str(e) or type(e).__name__)
            return {"cfg": None, "answer": answer}
        cfg = plan["config"]
        answer.update(job=cfg.job_name, strengths=cfg.soup_strengths,
                      notes=answer["notes"] + [redact(n) for n in plan["notes"]])
        if not (cfg.steps == 0 and len(cfg.soup_files) >= 2):  # (never a training run started from Compare)
            answer["refusal"] = "This would not be a soup run (steps 0 and 2 or more files); nothing is started."
            return {"cfg": None, "answer": answer}
        try:
            found = check(cfg)
        except Exception as e:  # noqa: BLE001
            found = {"start": [f"{type(e).__name__}: {e}"], "queue": [f"{type(e).__name__}: {e}"], "warnings": []}
        answer.update(start=[redact(t) for t in found.get("start") or []],
                      queue=[redact(t) for t in found.get("queue") or []],
                      warnings=[redact(t) for t in found.get("warnings") or []])
        answer["ok"], answer["can_queue"] = not answer["start"], not answer["queue"]
        return {"cfg": cfg, "answer": answer}

    @api.post("/compare/soup-run/check")
    def api_soup_run_check(body=Depends(json_body)) -> Response:
        """{"files": [keys], "rank", "strengths", "name"?}: what the probe-selected soup run would be (which run
        supplies the model, probes and references, its job name) and what stops Start and Add to queue now. Nothing is
        written or started."""
        b = as_dict(body)
        only(b, {"files", "rank", "strengths", "name"})
        return reply(soup_plan(b)["answer"])

    def unknown(check: dict, what: str, e: BaseException) -> dict:
        """The answer kept for a start or queue add that broke: it may have gone, so the same key repeats this (502)
        and never tries again."""
        where = "Runs" if what == "started" else "the queue"
        return {"error": "unknown", "started": None, "run": None, "entry": None,
                "message": redact(f"The soup run may have {what} ({type(e).__name__}: {e}). Look at {where} before you "
                                  "try again."), "notices": [], "source": check.get("source"), "job": check.get("job"),
                "repeat": False}

    @api.post("/compare/soup-run")
    def api_soup_run(body=Depends(json_body)) -> Response:
        """{"files", "rank", "strengths", "name"?, "start": "now" | "queue", "start_key", "confirm": true}: the
        probe-selected soup as a run (steps 0: it trains nothing), started or queued through the same Start / Add to
        queue as the Train page (hooks.blocking, then start_run / queue_add under the start lock). Idempotent by
        start_key. Not through the Train draft: the draft is left as it is."""
        b = as_dict(body)
        only(b, {"files", "rank", "strengths", "name", "start", "start_key", "confirm"})
        need_confirm(b, "start the soup run")
        how = b.get("start")
        if how not in ("now", "queue"):
            raise bad('start is "now" or "queue".')
        key = b.get("start_key")
        if not isinstance(key, str) or not START_KEY_RE.match(key):
            raise bad("start_key: 8 to 80 letters, digits, - or _ (one per press).")
        got = keys.begin(key, fingerprint({k: b.get(k) for k in ("files", "rank", "strengths", "name", "start")}))
        if got is StartKeys.BUSY:
            raise ApiError(409, "in_progress", "This start is still on its way.")
        if got is StartKeys.MISMATCH:
            raise ApiError(409, "start_key_reused", "This start_key was already used for another start; make a new one "
                                                    "for each press.")
        if got is not None:
            status, kept = got
            return reply({**kept, "repeat": True}, status)
        answer, status = None, 200
        try:
            plan = soup_plan(b)
            check, cfg = plan["answer"], plan["cfg"]
            if cfg is None:
                return reply({"error": "refused", "message": check["refusal"], "check": check}, 409)
            if how == "now":
                if check["start"]:
                    return reply({"error": "refused", "message": check["start"][0], "check": check}, 409)
                start = need(hooks.start_run, "Starting a run")
                try:
                    done = start(cfg)
                    if not isinstance(done, dict):
                        raise TypeError("the start gave no answer")
                except Exception as e:  # noqa: BLE001 - it may have gone before it broke: kept, never "Not started"
                    answer, status = unknown(check, "started", e), 502
                    return reply(answer, status)
                if not done.get("ok"):
                    return reply({"error": "refused", "message": redact(done.get("message")), "check": check}, 409)
                answer = {"started": True, "run": None, "entry": None, "message": "Started.", "notices": [],
                          "source": check["source"], "job": check["job"], "repeat": False}
                try:  # (the run went: whatever fails from here only thins the answer, which is kept for the key)
                    answer["message"] = redact(done.get("message")) or "Started."
                    answer["notices"] = [redact(done["notice"])] if done.get("notice") else []
                    if done.get("job_dir") is not None:
                        answer["run"] = ui.resolver.local_id(done["job_dir"])
                except Exception:  # noqa: BLE001
                    pass
            else:
                if check["queue"]:
                    return reply({"error": "refused", "message": check["queue"][0], "check": check}, 409)
                add = need(hooks.queue_add, "Adding to the queue")
                try:
                    done = add(cfg)
                    if not isinstance(done, dict):
                        raise TypeError("the queue gave no answer")
                except Exception as e:  # noqa: BLE001 - it may have been queued before it broke: kept
                    answer, status = unknown(check, "queued", e), 502
                    return reply(answer, status)
                if not done.get("ok"):
                    return reply({"error": "refused", "message": redact(done.get("message")), "check": check}, 409)
                answer = {"started": False, "run": None, "entry": None, "message": "Queued.", "notices": [],
                          "source": check["source"], "job": check["job"], "repeat": False}
                try:  # (queued: as above)
                    entry = done.get("entry") or {}
                    answer["entry"] = f"queue:{entry.get('id')}" if entry else None
                    answer["message"] = redact(done.get("message")) or "Queued."
                    answer["notices"] = [redact(done["notice"])] if done.get("notice") else []
                except Exception:  # noqa: BLE001
                    pass
            return reply(answer, status)
        finally:
            keys.finish(key, answer, status)
