"""What the new UI's top bar shows (GET /api/v1/state and the live topics "current" and "machine"), built from the job
state (jobs.JOB) and the hooks webui.py hands over. Every function here reads files or processes: call them off the
event loop. A reader that fails makes its object null (the run: idle), never an error for the whole answer; an object
that is there has every field web/src/types.ts declares non-null filled in."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import jobs
from .jobs import JOB, JobState
from .runs import state_of


@dataclass
class Hooks:
    """What lives in webui.py and the API reads, as callables (webui.new_ui_hooks makes the real ones; tests pass
    fakes). A hook left None reads as unknown."""
    version: str = ""
    instance: Callable[[], dict | None] = lambda: None  # webui.VAST_INSTANCE: {"id", ...} on a vast.ai instance
    run_activity: Callable[..., dict] | None = None  # webui.run_activity(job_dir, status, now, cpu)
    job_cpu_percent: Callable[[], float | None] | None = None
    queue_snapshot: Callable[[], dict] | None = None  # webui.QUEUE.snapshot(): {"waiting": [...], "paused": bool}
    autostop: Callable[[], Any] | None = None  # webui.AUTOSTOP (machine.AutoStop: armed, seconds_left())
    disk_rows: Callable[[], list[dict]] | None = None  # machine.disks(...) for the runs and models folders
    vast_account: Callable[[], dict | None] | None = None  # vastui.WATCH.snapshot() on a PC, else None
    history_job_dir: Callable[[dict, list], Any] | None = None  # webui.history_job_dir(record, records)
    fleet: Callable[[], Any] | None = None  # webui.fleet (None on an instance)
    history_root: Callable[[], Any] | None = None  # rulztrainer.history.history_dir (None: api.mount's default)
    # webui.headless_form(notify=None): the classic Train form and its Model rules without a page (the settings draft)
    form_factory: Callable[..., Any] | None = None
    draft_file: Any = None  # webui.DRAFT_FILE (.webui_draft.json): where the draft is kept (None: in memory only)
    # webui._gpus(): this machine's GPUs ("cuda:0", ...; ["cpu"] without one), which the draft's device, devices and
    # text_encoder_device hold as a fresh classic page does (rules.device_entries); None: the control spec's neutral
    gpus: Callable[[], list[str]] | None = None
    job: JobState = field(default_factory=lambda: JOB)
    # ---- phase 2 (Runs): what the run list, the run page, the queue and Settings read and do (webui.new_ui_hooks)
    runs_folders: Callable[[], list] | None = None  # the folders whose sub-folders are job folders (output, output_dir)
    models_dir: Callable[[], Any] | None = None  # the models folder (the model download banner)
    history_rows: Callable[[list], list] | None = None  # webui.history_rows (the Adapter text)
    history_label: Callable[[dict], str] | None = None  # webui.history_label
    vast_run_costs: Callable[[], dict] | None = None  # webui.vast_run_costs
    probe_steps: Callable[[list, list], dict] | None = None  # webui.probe_steps
    sample_steps: Callable[[list, list, list], dict] | None = None  # webui.sample_steps
    sample_media: Callable[[Any], tuple] | None = None  # webui.sample_media
    # webui.sample_thumb(picture, grid_thumbs_dir(the run's or test's folder), px): the picture's small copy for a grid,
    # or None when it has none (the page gets the picture itself)
    grid_picture: Callable[[Any, Any, int], Any] | None = None
    job_loras: Callable[[Any], list] | None = None  # webui.job_loras
    group_job_loras: Callable[[list], list] | None = None  # webui.group_job_loras
    job_zip: Callable[[str, str], Any] | None = None  # webui._serve_job_zip(job, kind): a FileResponse
    likeness_xlsx: Callable[[str], Any] | None = None  # webui._serve_likeness_xlsx(job): a FileResponse
    history_xlsx: Callable[[str], Any] | None = None  # webui._serve_history_xlsx(run): a FileResponse
    near_duplicate_note: Callable[[Any], str] | None = None
    working_rate_text: Callable[[dict], str] | None = None
    second_gpu_text: Callable[[Any, bool, float], Any] | None = None
    stop_training: Callable[[], str] | None = None
    kill_training: Callable[[], str] | None = None
    request_race_drop: Callable[[Any, str], None] | None = None
    request_race_pick: Callable[[Any, str], None] | None = None
    request_now: Callable[[Any, str], None] | None = None  # (job folder, "save" | "sample"): livereq.ask
    busy_job_names: Callable[[], set] | None = None
    # webui.dispose_run_folder(folder) -> bool: delete a job folder, to the Recycle Bin where there is one (True), else
    # for good (False); OSError when it did not work (runremove.py; the tests and the demo pass a delete of their own)
    dispose_folder: Callable[[Any], bool] | None = None
    queue: Callable[[], Any] | None = None  # webui.QUEUE (train_queue.TrainQueue)
    # ---- parity release: classic(name) -> webui's module-level name (function, lock, constant), looked up at each
    # call so a test that replaces it is seen; None when webui has no such name. Route modules call it with fixed
    # names written in their own code (never a name from a request). Tests pass a fake mapping lookup.
    classic: Callable[[str], Any] | None = None
    after_queue: Callable[[], Any] | None = None  # webui.AFTER_QUEUE (power.AfterQueue)
    # webui.auto_test_view(): {"note", "state"} of the automatic test when a run ends; None on a vast.ai instance
    auto_test: Callable[[], dict | None] | None = None
    settings_file: Any = None  # webui.SETTINGS_FILE (.rulz_settings.json)
    notifier: Callable[[], Any] | None = None  # webui.notifier()
    history_blocked: Callable[[], str] | None = None  # why the history folder cannot change now ("" when it can)
    tk_dialog: Callable[[str, str], str] | None = None  # webui.tk_dialog(kind, initial): the native folder dialog
    native_dialogs: bool = False  # webui.HAS_DISPLAY
    comfy_settings_path: Any = None  # webui.JobFiles.comfy_settings_path()
    pair_conflicts: Callable[[list], tuple] | None = None
    keep_both_pair_targets: Callable[[list], list] | None = None
    replace_pair: Callable[[list], tuple] | None = None
    gpu_stats: Callable[[], list] | None = None  # webui.gpu_stats_cached
    comfy_detect: Callable[[], list] | None = None  # comfycopy.detect(launcher config, wsl user): ComfyUI folders
    # ---- phase 3 release 2, stage 3 (Train: config files, the classic page's settings, what this machine offers)
    classic_file: Callable[[], Any] | None = None  # webui.FORM_FILE (.webui_form.json), looked up at each call
    classic_write: Callable[[str], bool] | None = None  # webui.save_form_state(text): whole or not at all
    app_root: Any = None  # webui.ROOT: where configs/example.yaml is (None: configfiles.APP_ROOT)
    train_options: Callable[[list], dict] | None = None  # webui.train_options(gpus: Hooks.gpus's list)
    dataset_list: Callable[[list, dict], list] | None = None  # webui.dataset_list(extra, control_dirs=)
    add_dataset_folder: Callable[[str], tuple] | None = None  # webui.add_picked_dataset_folder(path): (ok, text, rel)
    # ---- phase 3 release 2, stage 3b (Train: what blocks, the summary, Start, Add to queue)
    blocking: Callable[[Any], dict] | None = None  # webui.blocking(cfg): {"start", "queue", "warnings"}
    train_summary: Callable[..., dict] | None = None  # webui.train_summary(cfg, n_gpus, memo)
    start_run: Callable[[Any], dict] | None = None  # webui.start_training_result: {"ok", "message", "job_dir"}
    queue_add: Callable[[Any], dict] | None = None  # webui.queue_add_result: {"ok", "message", "entry"}
    emptied_notice: Callable[[Any, list], str] | None = None  # webui.emptied_notice(cfg, emptied)
    # ---- phase 3 release 2, stage 3c (Run again, Continue and Queue again from a run)
    run_again: Callable[[dict, list], dict] | None = None  # webui.run_again_config(record, records)
    continue_config: Callable[[dict], dict] | None = None  # webui.continue_here_config(fleet record)
    queue_again: Callable[..., dict] | None = None  # webui.queue_again_here(records, all, seeds, experiment, before=)
    pulled_state_complete: Callable[[dict], bool] | None = None  # webui._pulled_state_complete(fleet record)
    # webui.continue_local_config(record, folder): Continue for a run trained on this PC (its job folder's newest
    # complete saved state); raises RunRefused
    continue_local: Callable[[dict, Any], dict] | None = None
    # webui.local_continue(record, folder) -> (newest complete state folder | None, highest-numbered state folder |
    # None, may continue): what the Runs list asks (cached) to offer Continue; (None, None, False) for a run that
    # cannot continue (network path, other folder, fine-tune, race, no whole settings), decided without touching the
    # disk
    local_continue: Callable[[dict, Any], tuple] | None = None
    # ---- phase 3 release 2, stage 3d (the model link and the Civitai token)
    check_link: Callable[[Any], tuple] | None = None  # webui.check_link_config(cfg): (ok, text, pinned link); network
    link_clash: Callable[[str, str], str] | None = None  # webui.link_clash_message(link, file): the either-or words
    civitai_token_status: Callable[[], dict] | None = None  # modellink.civitai_token_status: {"set", "from"}
    civitai_token_line: Callable[[], str] | None = None  # webui.civitai_token_line(): the classic status line
    civitai_token_save: Callable[[str, bool], tuple] | None = None  # webui.save_civitai_token_action(value, remote)
    civitai_token_clear: Callable[[bool], tuple] | None = None  # webui.clear_civitai_token_action(remote)
    # ---- phase 3 release 3a (the Guide's photo scan): webui.datasets_summary(paths, control_dirs) -> dict | None
    datasets_summary: Callable[..., dict | None] | None = None
    # ---- phase 3 release 3b (Train: several seeds as one run set; time, disk and memory estimates)
    # webui.run_set_names(config dict, seeds text) -> [{"seed", "job"}]: the run set's job names as they would be taken now
    run_set_names: Callable[[dict, str], list[dict]] | None = None
    # webui.start_run_set(cfg, seeds text, check=blocking) -> {"ok", "message", "job_dir", "entries", "notice"?}: the
    # whole set checked, the other runs queued at the front, the first started; nothing is kept when any step fails
    start_run_set: Callable[..., dict] | None = None
    # webui.queue_run_set(cfg, seeds text, check=blocking) -> {"ok", "message", "entries"}: every run queued, in order
    queue_run_set: Callable[..., dict] | None = None
    # (kind "load" | "save", the file's resolved path) -> a refusal text or None; draft/load and draft/save ask it
    # before they read or write a typed path. None (production: the classic page and the real new UI): no such check.
    # scripts/demo_runs.py sets one that keeps every file inside its own folder.
    config_path_guard: Callable[[str, Any], str | None] | None = None
    # Phase 4, release 4c (Test LoRAs): webui.lt_api(...), the tester's functions bound to their folders (the install
    # folder, the Fleet downloads folder, the instances, the launch). The classic tab calls the same lt_* functions.
    # None: the /api/v1/tests routes answer 503. scripts/demo_runs.py sets one rooted in its own folder.
    tester: Any = None
    # ---- Phase 6 (vast.ai): webui.render_helpers (Render on this PC, fleetroutes.py) and vastroutes.from_services(...)
    # (account, instances, rent; vastroutes.py). None (an instance, tests): those routes answer 503 or unavailable.
    render_helpers: Callable[[], Any] | None = None
    vast: Any = None
    # sendroutes.from_services(vastui.SERVICES, vastui.WATCH, version): Send to vast.ai from Train (sendroutes.py)
    send: Any = None
    # saladroutes.from_services(...): SaladCloud. None (not switched on, an instance, tests): there are no such routes.
    salad: Any = None
    # rulztrainer.sendto.SendTo (webui.SENDTO): Send to (docs/send-to-contract.md), the inbox of folders the launcher
    # handed over and the send of a LoRA to RulZ Render. None (a vast.ai instance, Linux, tests, the demo): no Send to.
    sendto: Any = None
    # ---- Phase 4, release 4d (Compare extras): the classic functions the Compare page's routes call
    # (compareroutes.py). None: those routes answer 503.
    record_config: Callable[[dict, list], tuple] | None = None  # webui.record_config(record, records)
    compare_table: Callable[[list], tuple] | None = None  # webui.compare_table([(name, config, not recorded)])
    # webui.experiment_report(name, records, choices, job_dir_of=None): the classic Experiments section's numbers
    experiment_report: Callable[..., dict] | None = None
    # webui.soup_run_config(record, records, files, rank, strengths, name="") -> {"config", "label", "job", "notes"}:
    # the probe-selected soup run built from a record (raises RunRefused)
    soup_run_config: Callable[..., dict] | None = None
    # ---- release 4d, slice 2: model card upload (cardroutes.py) and Score sample folders (scoreroutes.py)
    # hf_api_factory(token or None) -> a huggingface_hub.HfApi-like client (repo_info, create_repo, create_commit).
    # None: the upload routes answer 503 (there is never a default client).
    hf_api_factory: Callable[[str | None], Any] | None = None
    hf_saved_login: Callable[[], bool] | None = None  # whether huggingface_hub has a saved login (a bool, never the token)
    # Score sample folders (webui's sf_* functions): an object with root(), gpus(), check(spec), start(spec),
    # stop(id) (webui.sf_api; the demo gives its own, rooted in its folder, whose launch runs nothing)
    scorer: Any = None
    # ---- Phase 5 (Datasets, slice 1): the classic Dataset tab's functions bound to one datasets folder
    # (webui.ds_api: listing, captions, upload, delete, copy, the Hugging Face zips; datasets.py lists what it calls).
    # None: the /api/v1/datasets routes answer 503. Tests and scripts/demo_datasets.py pass one rooted in their folder.
    datasets: Any = None
    # ---- Phase 7 (Help and search; the keys on Settings)
    help_dir: Any = None  # the help content's folder (helproutes.py; None: rulztrainer/app/help)
    # {"hf" | "civitai" | "vast": a store with status(), save(value), clear()} (keystores.py): webui gives the real
    # ones (keystores.real_stores), tests and scripts/demo_runs.py fakes or stores in a temporary home. None, or a name
    # left out: that key's PUT / DELETE answer 503 and its status reads as not available. ("salad": SaladCloud's; without
    # it there is no such key at all.)
    key_stores: dict | None = None


IDLE_RUN = {"id": None, "job": "", "state": "idle", "stage": None, "step": None, "total": None, "frac": None,
            "eta_seconds": None, "elapsed_seconds": None, "setup": False, "setup_frac": None, "activity": None}


def _num(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe(fn, fallback):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001  (one broken reader must not break the whole answer)
        print(f"[new ui] {getattr(fn, '__name__', 'reader')}: {type(e).__name__}: {e}", flush=True)
        return fallback() if callable(fallback) else fallback


def elapsed_seconds(st: dict, now: float) -> int | None:
    """How long this launch has been training, in seconds: from the trainer's `train_started` (when its training steps
    began, after the setup; a Continue counts from when it continued), else, for a trainer that does not write it,
    its `elapsed` (the same count, written at each step). None before the training steps begin."""
    if st.get("done") or st.get("error"):  # an earlier launch's status, still on disk while a new one loads
        return None
    began = _num(st.get("train_started"))
    if began is not None and 0 < began <= now + 60:  # (a clock that jumped back gives 0, not a negative time)
        return max(0, int(round(now - began)))
    old = _num(st.get("elapsed"))
    return int(round(old)) if old is not None and old > 0 else None


def instance_view(hooks: Hooks) -> dict | None:
    inst = hooks.instance() if hooks.instance else None
    return {"id": inst.get("id")} if isinstance(inst, dict) else None


def run_view(hooks: Hooks, run_id: Callable[[Any], str | None], now: float | None = None) -> dict:
    """The run pill: the job webui looks after (JOB), with the classic run strip's rules (webui.pill_tick)."""
    job_dir, running = jobs.current(hooks.job)  # folder and process read together (a start swaps them one at a time)
    st = jobs.read_status(job_dir)
    st = st if isinstance(st, dict) else {}
    shown = job_dir is not None and (running or bool(st))
    state = state_of(st, running)
    if state == "idle":
        return dict(IDLE_RUN)
    step, total = _num(st.get("step")) or 0, _num(st.get("total")) or 0
    stage = str(st.get("stage") or ("starting" if running else "")) or None
    eta = _num(st.get("eta"))
    act = None
    if running and job_dir is not None and hooks.run_activity is not None:
        cpu = hooks.job_cpu_percent() if hooks.job_cpu_percent is not None else None
        act = hooks.run_activity(job_dir, st, time.time() if now is None else now, cpu)
    setup = act is not None and step == 0 and not str(st.get("stage") or "").startswith("training")
    elapsed = elapsed_seconds(st, time.time() if now is None else now) if running else None
    return {"id": run_id(job_dir) if shown else None, "job": job_dir.name if shown else "", "state": state,
            "stage": stage, "step": int(step), "total": int(total) or None,
            "frac": min(1.0, step / total) if total else None,
            "eta_seconds": int(round(eta)) if running and stage == "training" and eta and eta > 0 else None,
            "elapsed_seconds": elapsed,
            "setup": bool(setup), "setup_frac": _num(act.get("frac")) if setup else None,
            "activity": {"text": str(act.get("text") or ""), "line": str(act.get("line") or ""),
                         "stale": bool(act.get("stale"))} if act is not None else None}


def queue_view(hooks: Hooks) -> dict | None:
    """{"waiting", "paused"}, or None when the queue cannot be read (the whole object unknown, never half of it)."""
    if hooks.queue is not None:
        try:
            snap = hooks.queue().snapshot(strict=True)
        except (OSError, ValueError):
            return None
    else:
        snap = hooks.queue_snapshot() if hooks.queue_snapshot is not None else None
    if not isinstance(snap, dict):
        return None
    return {"waiting": len(snap.get("waiting") or []), "paused": bool(snap.get("paused"))}


def autostop_view(hooks: Hooks) -> dict:
    stop = hooks.autostop() if hooks.autostop is not None else None
    if stop is None:
        return {"armed": False, "seconds_left": None}
    left = _num(stop.seconds_left())
    return {"armed": bool(getattr(stop, "armed", False)), "seconds_left": round(left, 1) if left is not None else None}


LEVELS = ("ok", "warning", "critical")


def machine_view(hooks: Hooks) -> dict | None:
    """The machine chip: the least free drive of the runs folder and the models folder; None when no drive could be
    read (the whole object unknown: level and the rows' numbers are never null inside it)."""
    rows = hooks.disk_rows() if hooks.disk_rows is not None else []
    out = []
    for r in rows or []:
        free, total = _num(r.get("free")), _num(r.get("total"))
        if free is None or total is None or r.get("level") not in LEVELS:
            continue
        out.append({"label": str(r.get("label") or ""), "free": round(free, 1), "total": round(total, 1),
                    "path": str(r.get("path") or "").replace("\\", "/"), "level": r.get("level")})
    if not out:
        return None
    low = min(out, key=lambda r: r["free"])
    return {"free_gb": low["free"], "level": low["level"],
            "rows": [{k: r[k] for k in ("label", "free", "total", "path")} for r in out]}


def credit_view(hooks: Hooks) -> dict | None:
    """{"dollars", "hours_left"} while something on the vast.ai account bills (its burn per hour is above 0), else
    None; always None on an instance. From the account watch's last look: nothing here calls vast.ai."""
    if instance_view(hooks) is not None or hooks.vast_account is None:
        return None
    snap = hooks.vast_account()
    acct = snap.get("account") if isinstance(snap, dict) else None
    if not isinstance(acct, dict):
        return None
    burn = acct.get("burn") if isinstance(acct.get("burn"), dict) else {}
    cost = _num(burn.get("per_hour"))
    if cost is None or cost <= 0:
        return None
    dollars, hours = _num(acct.get("credit")), _num(acct.get("hours_left"))
    if dollars is None:  # (billed, credit unknown: nothing to show in the chip's number)
        return None
    return {"dollars": round(dollars, 2), "hours_left": round(hours, 1) if hours is not None else None}


def credit_topic(hooks: Hooks) -> dict:
    """The live topic `vast.credit` (phase 6): the vast.ai account as the account watch last read it (vastui.WATCH,
    about once a minute; nothing here calls vast.ai). {"available": false} on an instance or without the watch. Its
    error and alert texts are redacted (a vast.ai error can carry a request address with the key)."""
    try:
        return _credit(hooks)
    except Exception as e:  # noqa: BLE001  (caught here: _safe would print the raw text)
        return {"available": True, "error": f"The account could not be read ({type(e).__name__}).", "has_key": None,
                "checked_at": None, "dollars": None, "per_hour": None, "hours_left": None, "empty_at": None,
                "running": None, "stopped": None, "alerts": [], "stopping": []}


def _credit(hooks: Hooks) -> dict:
    from .testroutes import redact

    if instance_view(hooks) is not None or hooks.vast_account is None:
        return {"available": False}
    snap = hooks.vast_account()
    snap = snap if isinstance(snap, dict) else {}
    acct = snap.get("account") if isinstance(snap.get("account"), dict) else {}
    burn = acct.get("burn") if isinstance(acct.get("burn"), dict) else {}
    credit = _num(acct.get("credit"))
    hours = _num(acct.get("hours_left"))
    alerts = []
    for a in snap.get("alerts") or []:
        if isinstance(a, dict):
            alerts.append({"id": a.get("id") if isinstance(a.get("id"), int) else None,
                           "text": redact(a.get("text")) or "", "at": _num(a.get("at"))})
    stopping = sorted(int(k) for k in (snap.get("stopping") or {}) if str(k).isdigit())
    return {"available": True, "has_key": snap.get("key") if isinstance(snap.get("key"), bool) else None,
            "checked_at": _num(snap.get("at")) or None, "error": redact(snap.get("error")) or None,
            "dollars": round(credit, 2) if credit is not None else None,
            "per_hour": round(_num(burn.get("per_hour")), 3) if _num(burn.get("per_hour")) is not None else None,
            "hours_left": round(hours, 1) if hours is not None else None, "empty_at": _num(acct.get("empty_at")),
            "running": burn.get("running") if isinstance(burn.get("running"), int) else None,
            "stopped": burn.get("stopped") if isinstance(burn.get("stopped"), int) else None,
            "alerts": alerts, "stopping": stopping}


def current_topic(hooks: Hooks, run_id: Callable[[Any], str | None]) -> dict:
    return {"run": _safe(lambda: run_view(hooks, run_id), lambda: dict(IDLE_RUN)),
            "queue": _safe(lambda: queue_view(hooks), None),
            "autostop": _safe(lambda: autostop_view(hooks), {"armed": False, "seconds_left": None})}


def machine_topic(hooks: Hooks) -> dict:
    return {"machine": _safe(lambda: machine_view(hooks), None), "credit": _safe(lambda: credit_view(hooks), None)}


def gpus_topic(hooks: Hooks) -> dict:
    """The `gpus` topic: this PC's GPUs (nvidia-smi through the hook; memory in MB, load in percent), memory in GB, and
    the model download banner's state ({"state", "gb"} while there is one, else null)."""
    stats = _safe(lambda: hooks.gpu_stats() if hooks.gpu_stats is not None else [], [])
    gpus = [{"index": g.get("index"), "name": str(g.get("name") or ""), "vram_used": _num(g.get("used")),
             "vram_total": _num(g.get("total")), "load": _num(g.get("util"))} for g in stats or []]

    def ram():
        from rulztrainer import machine

        mem = machine.memory()
        return {"used": round(mem["used"], 1), "total": round(mem["total"], 1)} if mem else None

    def bucket():
        from rulztrainer import machine

        models = hooks.models_dir() if hooks.models_dir is not None else None
        dl = machine.bucket_download(models) if models is not None else None
        return {"state": dl["state"], "gb": round(float(dl.get("gb") or 0), 1)} if dl else None

    return {"gpus": gpus, "ram": _safe(ram, None), "bucket_download": _safe(bucket, None)}


def full_state(hooks: Hooks, run_id: Callable[[Any], str | None], local: bool) -> dict:
    """GET /api/v1/state: every field always there (null when unknown), but "salad" only where SaladCloud is switched on."""
    return {"version": hooks.version, "local": bool(local), "instance": _safe(lambda: instance_view(hooks), None),
            **current_topic(hooks, run_id), **machine_topic(hooks), **({"salad": True} if hooks.salad is not None else {})}
