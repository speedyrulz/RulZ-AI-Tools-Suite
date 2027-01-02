"""`train`: a training run of the Trainer as one step of a workflow (docs/workflow-steps.md in the suite repository,
"Train"; the rules are docs/job-contract.md's "Long jobs").

The command starts the run itself, not through the Trainer's queue, and the run stays the Trainer's: it lies in
output/<name>, so Runs lists it, and `.webui_job.json` names it, so an open or a later WebUI picks it up and starts
nothing beside it. It is started as webui._start_run_checked starts a run (the same files are reset, the same command
line), only on the card of the request, which is in its environment alone.

There is never a second run: every start happens under the queue's lock, after a search for a training of this run's
config among the running programs; job.json is written (`asked`) before the start and names the programs after it; a
command that finds an open job follows it. The start key is also in the run's folder (KEY_FILE): webui.recover_after_oom
leaves such a run alone, as its own start could land on another card.

Light to import: TrainConfig and the runplan checks are imported inside the functions."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from . import jobs_common as jc
from . import rulz_job as rj
from .triggers import run_trigger

KEY_FILE = "rulz-flow.key"  # the start key in the run's folder (webui.recover_after_oom reads this name)
STOPPED = "stopped.json"  # in .work: the workflow wrote STOP for this key (before STOP was written)
FIRST_STEP_WAIT = 30.0  # seconds a run that has not reached its first step gets after STOP
KEEP_WAIT = 60.0  # seconds the copies of the saves may take once a Stop is done
SO_FAR = "saved-so-far"  # the folder in --out with the saves of a training that was stopped (flowService.ts reads it)
SAVE_WAIT = 480.0  # seconds a training run gets after STOP to save and end
FOLLOW = 2.0  # seconds between two looks at a run
CHILD_WAIT = 10.0  # seconds to find the real Python behind a venv's python.exe after the start
# a run's own things, never part of the settings a workflow approves (the design: datasets, names, folders, reference
# photos, states), and the one-off actions; `device` is the card of the request
RUN_KEYS = frozenset({
    "job_name", "output_dir", "datasets", "dataset_dir", "trigger_word", "face_refs", "body_refs",
    "resume_state", "resume_from", "resume_force", "finetune_resume", "reg_dir", "device", "experiment",
    "experiment_arm", "sample_reference_images", "sample_start_images", "sample_end_images", "soup_files",
    "noise_files", "ema_files", "race_configs", "soup_run", "noise_run"})
# what describes the subject of one run. Not in RUN_KEYS, whose keys are refused: a workflow approved before these were
# left out of its list may name them, and is trained without them
SUBJECT_KEYS = frozenset({"isolation_class", "isolation_kind", "probe_subject"})
# what reads the likeness probes or the reference photos, with its "off" (TrainConfig.validate refuses them without)
NEEDS_REFS = {"probe_every": 0, "probe_checks": [], "block_audit_every": 0, "resolution_step_up": False,
              "reward_steps": 0, "reward_probe_every": 0, "selftrain": False, "likeness_best_min_kept": 0.0}
TRIGGER = "{trigger}"
SECOND_CARD = " (needs a second card)"
BEST_IDS = {"best": "best", "best_face": "best-face", "best_body": "best-body", "holdout_best": "holdout-best"}


# ---- the settings ---------------------------------------------------------------------------------------------------


def _cuda(d) -> str:
    d = str(d or "").strip().lower()
    return "cuda:0" if d == "cuda" else d


def cards_named(d: dict) -> set[str]:
    """Every card a config uses (webui.lt_job_gpus's reading of it): the training card or cards, an async worker's
    second card, and every cuda:N of the split plan and the text encoder. (body_device is set to the training card: a
    workflow's run has no reference photos, so nothing is scored on it.)"""
    train = _cuda(d.get("device") or "cuda:0")
    multi = str(d.get("multi_gpu") or "off")
    held: set[str] = set()
    if multi != "off":
        held |= {_cuda(x) for x in str(d.get("devices") or "").split(",") if _cuda(x).startswith("cuda")}
    elif train.startswith("cuda"):
        held.add(train)
    if multi == "off" and any(d.get(k) for k in ("probe_async", "sample_async", "maps_async", "sweep_async")):
        probe = _cuda(d.get("probe_device"))
        for x in [probe] if probe else [_cuda(x) for x in str(d.get("devices") or "").split(",")]:
            if x.startswith("cuda") and x != train:
                held.add(x)
                break
    for key in ("split_plan", "text_encoder_device"):
        held |= {f"cuda:{m.group(1) or 0}" for m in re.finditer(r"cuda(?::(\d+))?", str(d.get(key) or ""), re.I)}
    return held


def one_card(d: dict) -> dict:
    """A run's settings with its training card called cuda:0 wherever a setting names it (the card of the request is
    the only one the run sees), and without `device`. A config that uses two cards has the two swapped in its lists."""
    train = _cuda(d.get("device") or "cuda:0")
    out = {k: v for k, v in d.items() if k != "device"}
    for key in ("text_encoder_device", "probe_device", "body_device"):
        if key in out and _cuda(out[key]) == train:
            out[key] = "cuda:0"
    if train != "cuda:0" and len(cards_named(d)) > 1:
        for key in ("devices", "split_plan"):
            if isinstance(out.get(key), str):
                out[key] = re.sub(r"cuda(?::(\d+))?(?!\d)", lambda m: {train: "cuda:0", "cuda:0": train}.get(
                    f"cuda:{m.group(1) or 0}", m.group(0)), out[key], flags=re.I)
    return out


def _prompt_keys(d: dict) -> list[str]:
    return [k for k, v in d.items() if "prompt" in k and (isinstance(v, str) or (
        isinstance(v, list) and all(isinstance(x, str) for x in v)))]


def _swap(v, old: str, new: str):
    if isinstance(v, list):
        return [_swap(x, old, new) for x in v]
    if old == TRIGGER:
        return v.replace(TRIGGER, new)
    return re.sub(r"(?<!\w)" + re.escape(old) + r"(?!\w)", new.replace("\\", "\\\\"), v)


def offered(path: Path) -> tuple[str, dict] | None:
    """(name, value) of an earlier run's config as `options` offers it: only what differs from the defaults, without
    what belongs to one run, the old trigger word in prompts as {trigger}. None when it cannot be read."""
    from .config import TrainConfig

    try:
        cfg, _, _ = TrainConfig.load_report(path)
        d, fresh = cfg.to_dict(), TrainConfig().to_dict()
        named = cards_named(d)
        d = one_card(d)
        trigger = run_trigger(cfg)
        if trigger:
            for k in _prompt_keys(d):
                d[k] = _swap(d[k], trigger, TRIGGER)
        value = {k: v for k, v in d.items() if k not in RUN_KEYS | SUBJECT_KEYS and k in fresh
                 and json.dumps(v, sort_keys=True, default=str) != json.dumps(fresh[k], sort_keys=True, default=str)}
        json.dumps(value, allow_nan=False)
    except Exception:  # noqa: BLE001 - a config this version cannot read is not offered
        return None
    return path.parent.name + (SECOND_CARD if len(named) > 1 else ""), value


def build(settings: dict, dataset: str, name: str, resume: str = ""):
    """(TrainConfig, notes) of the approved settings for this run. A value that is no config of this version, or one that
    names something of one run, is bad-request."""
    from .config import TrainConfig

    value = settings["config"]["value"]
    if not isinstance(value, dict):
        raise rj.JobError("bad-request", "The training settings are not a config of the Trainer.")
    bound = sorted(set(value) & RUN_KEYS)
    if bound:
        raise rj.JobError("bad-request", f"The training settings name what belongs to one run: {', '.join(bound)}.")
    old = sorted(set(value) & SUBJECT_KEYS)
    d = {k: v for k, v in value.items() if k not in SUBJECT_KEYS}
    for k in _prompt_keys(d):
        d[k] = _swap(d[k], TRIGGER, settings["trigger"])
    out = str(jc.output())
    d.update(job_name=name, output_dir=out, datasets=[{"path": dataset}], dataset_dir=dataset,
             trigger_word=settings["trigger"], device="cuda:0", resume_state=resume)
    if "body_device" not in value or _cuda(value.get("body_device")).startswith("cuda"):
        d["body_device"] = "cuda:0"
    try:
        cfg = TrainConfig.from_dict(d)
    except (TypeError, ValueError) as e:
        print(f"train: the settings are not a config of this Trainer: {type(e).__name__}: {e}", file=sys.stderr)
        raise rj.JobError("bad-request", "The training settings are not a config of this Trainer; the log says which "
                          "setting.") from None
    notes = [f"Left out, as they describe the subject of an earlier run: {', '.join(old)}."] if old else []
    off = [k for k, v in NEEDS_REFS.items() if getattr(cfg, k) != v]
    if off and not cfg.face_refs and not cfg.body_refs:
        for k in off:
            setattr(cfg, k, NEEDS_REFS[k])
        notes.append(f"A workflow's training has no reference photos, so these are off: {', '.join(off)}.")
    return cfg, notes


def refusals(cfg) -> list[str]:
    """What a workflow does not train, each a sentence."""
    from . import runplan

    out = []
    if cfg.race:
        out.append("A race of several configs is not offered in a workflow.")
    if cfg.finetune:
        out.append("Fine-tuning trains no LoRA of its own and is not offered in a workflow.")
    if len(cards_named(cfg.to_dict())) > 1:
        out.append("These training settings need a second graphics card, and a workflow's step has one.")
    if runplan.is_expert_pair(cfg):
        out.append("A model with two experts (Wan 2.2 A14B) is not offered in a workflow yet.")
    return out


def failed_because(error) -> str:
    """The sentence for a training that failed: the trainer's own reason when it is one short line, else a pointer to
    its log (an exception's text or trace is for the log only)."""
    print(f"train: the training failed: {error}", file=sys.stderr)
    first = str(error).strip().splitlines()[0].strip() if str(error).strip() else ""
    if not first or len(first) > 300 or "Traceback" in first or "File \"" in first:
        return "The training failed. The log of this run in the Trainer says why."
    return f"The training failed: {first}"


def start_problems(cfg, files: bool = True) -> list[tuple[str, str]]:
    """What the WebUI refuses to start and can be asked without it (start_checks): the trainer's first checks on a
    copy, the state paths, a model link, missing model files, files of another model, a missing turbo LoRA. `files`
    False: the run goes to another machine, where the plan of what is sent decides about missing files."""
    from . import modellink, runplan

    try:
        runplan.first_checks(copy.deepcopy(cfg), wait=False)
        runplan.check_state_paths(cfg)
    except (TypeError, ValueError) as e:
        return [("bad-request", f"The training settings were refused: {e}")]
    except Exception as e:  # noqa: BLE001 - a check that broke is a reason not to start (its trace goes to the log)
        import traceback

        traceback.print_exc()
        return [("failed", f"The training settings could not be checked ({type(e).__name__}).")]
    out = []
    problem = modellink.link_problem(cfg)
    if problem:
        out.append(("missing", problem))
    if files and cfg.model_source == "files":
        for n in ("transformer_file", "text_encoder_file", "vae_file"):
            if getattr(cfg, n) and not Path(getattr(cfg, n)).is_file():
                out.append(("missing", f"A model file of the training settings is missing: {getattr(cfg, n)}"))
    for found in cfg.foreign_sampling_files():
        out.append(("bad-request", f"The training settings name another model's file: {found}"))
    for lost in cfg.missing_turbo_lora_files() if files else ():
        out.append(("missing", f"The turbo LoRA is missing: {lost}"))
    return out


# ---- the run's folder ------------------------------------------------------------------------------------------------


def read_status(run_dir: Path) -> dict:
    return jc.read_json(Path(run_dir) / "status.json") or {}


def finished(st: dict) -> bool:
    return bool(st.get("done")) and st.get("stage") == "finished" and not st.get("error")


def complete(st: dict) -> bool:
    return int(st.get("total") or 0) > 0 and int(st.get("step") or 0) >= int(st.get("total") or 0)


def training(st: dict) -> bool:
    """It has reached its first step: it reads STOP and saves (before, `step` counts cached latents and the like)."""
    return st.get("stage") == "training" or bool(st.get("train_started"))


def shows_start(run_dir: Path) -> bool:
    """The trainer wrote something: status.json or a console line (both are cleared before the start)."""
    try:
        return (run_dir / "status.json").exists() or (run_dir / "console.log").stat().st_size > 0
    except OSError:
        return False


def newest_state(run_dir: Path) -> Path | None:
    def is_state(p):
        return p.is_dir() and (p / "train_state.pt").is_file() and (p / "lora.safetensors").is_file()

    states = [p for p in Path(run_dir).glob("state_*") if p.name[6:].isdigit() and is_state(p)]  # (as the trainer)
    return max(states, key=lambda p: int(p.name[6:])) if states else None


def stop_seen(run_dir: Path) -> int | None:
    """The step at which the trainer ended for a STOP: its train.log says "Stop requested at step N" (trainer.py, the
    training loop). An end of its own (early stopping on the held-out pictures, the last step) says otherwise."""
    try:
        with open(Path(run_dir) / "train.log", "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 4 * 1024 * 1024))
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    found = re.findall(r"Stop requested at step (\d+)", text)
    return int(found[-1]) if found else None


def copy_until(src: Path, target: Path, until: float) -> bool:
    """Copies a file as `<name>.part` and renames it. False, with nothing left behind, when `until` (monotonic) passes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        with open(src, "rb") as a, open(part, "wb") as b:
            while chunk := a.read(4 * 1024 * 1024):
                if time.monotonic() >= until:
                    return False
                b.write(chunk)
        os.replace(part, target)
        return True
    finally:
        part.unlink(missing_ok=True)


def keep_earlier_logs(job_dir: Path) -> str | None:
    """webui.keep_earlier_logs, copied (importing webui is not possible here); a test compares them."""
    job_dir = Path(job_dir)
    moved: list[tuple[Path, Path]] = []
    for stem, ext in (("train", ".log"), ("console", ".log"), ("status", ".json")):
        src = job_dir / (stem + ext)
        if not src.is_file():
            continue
        n = 1
        while (job_dir / f"{stem}_segment{n}{ext}").exists():
            n += 1
        kept = job_dir / f"{stem}_segment{n}{ext}"
        try:
            src.rename(kept)
            moved.append((src, kept))
        except OSError as e:
            for was, now in moved:
                with contextlib.suppress(OSError):
                    now.rename(was)
            return f"{src.name} could not be kept ({e}); close what holds it and start again"
    return None


def saves(run_dir: Path) -> list[tuple[str, Path]]:
    """(id, file) of the run's LoRA files: step-NNNNNN in step order, final, the Trainer's best ones."""
    from . import averaging, ckptnames

    name = run_dir.name
    out = [(f"step-{ckptnames.step_of(p.name, name):06d}", p) for p in averaging.run_checkpoints(run_dir, name)]
    final = run_dir / f"{name}.safetensors"
    if final.is_file():
        out.append(("final", final))
    for kind, sid in BEST_IDS.items():
        p = run_dir / f"{name}_{kind}.safetensors"
        if p.is_file():
            out.append((sid, p))
    return out


# ---- the step -------------------------------------------------------------------------------------------------------


class Train:
    files_here = True  # it trains on this PC: every file its settings name must be here

    def __init__(self, job: rj.Job):
        self.job = job
        self.s = job.settings

    # -- programs
    def programs(self, run_dir: Path) -> list[rj.Program]:
        """The programs of this run that run now: those of job.json, and any whose command line trains its config."""
        found = {p.pid: p for p in self.job.long.running()}
        for p in rj.find_programs("rulztrainer.train", str(run_dir / "config.yaml")):
            found.setdefault(p.pid, p)
        return sorted(found.values(), key=lambda p: p.started_at)

    def adopt(self, run_dir: Path, progs: list[rj.Program]) -> None:
        """A run found running: job.json names it, and so does .webui_job.json, unless another live run is there."""
        self.job.long.started(*progs)
        lock = jc.queue().lock  # (as a start writes it: no WebUI or other step writes .webui_job.json in between)
        for n in range(jc.LOCK_TRIES):
            try:
                lock.__enter__()
                break
            except OSError:  # (held for long: the record is written without it, as before)
                lock = None if n == jc.LOCK_TRIES - 1 else lock
                time.sleep(0.25)
        try:
            live = jc.webui_run()
            if live is None:
                jc.record_run(progs[0], run_dir)
        finally:
            if lock is not None:
                lock.__exit__(None, None, None)
        if live is not None and not live.get("unreadable") and \
                Path(str(live.get("job_dir") or "")).resolve() != run_dir.resolve():
            self.job.note("Another training run goes in the Trainer beside this one.", "warning")

    def ended(self, run_dir: Path) -> None:
        """job.json `ended`: nothing of it runs. The key file goes with it, so the user's own OOM recovery works again
        when the folder is resumed in the Trainer (webui.recover_after_oom leaves a workflow's run alone)."""
        key = Path(run_dir) / KEY_FILE
        for n in range(10):  # first, so a key that cannot go (held open for a moment) is tried again
            try:
                key.unlink(missing_ok=True)
                break
            except OSError as e:
                if n == 9:
                    print(f"train: {KEY_FILE} could not be removed: {e}", file=sys.stderr)
                else:
                    time.sleep(0.2)
        self.job.long.ended()

    # -- the run
    def run(self) -> dict:
        long = self.job.long
        if long.open:
            return self.resume_open()
        carry = None
        if long.state == "ended" and long.app.get("folder"):  # an earlier start of this step
            run_dir = Path(long.app["folder"])
            st = read_status(run_dir)
            if finished(st):
                return self.finished_run(run_dir, st)
            carry = run_dir  # failed or gone: it goes on from its newest state
        return self.start(carry)

    def dataset(self) -> str:
        """The final dataset of the step before, copied to <out>/dataset (the Trainer keeps its caches beside the
        pictures, and no earlier folder may change). Files already there with the right content stay."""
        src, folder = self.job.source, self.job.out / "dataset"
        folder.mkdir(exist_ok=True)
        for n, item in enumerate(src.items):
            self.job.check_stop()
            self.job.progress("Copying the dataset", done=n, total=len(src.items))
            files = [(item.file, item.sha256, None)]
            c = item.data.get("caption")
            if item.correction is not None:  # (a correction made on this step's input)
                text = item.correction.encode("utf-8")
                files.append((str(Path(item.file).with_suffix(".txt")).replace("\\", "/"), hashlib.sha256(text).hexdigest(), text))
            elif c:
                files.append((c["file"], c["sha256"], None))
            for name, sha, data in files:
                target = folder.joinpath(*name.split("/"))
                if rj._hash(target) == sha:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if rj._write_file(target, data if data is not None else src.file(name, sha)) != sha:
                    raise rj.JobError("failed", f"The file {name} of the dataset changed while it was copied.")
        return str(folder)

    def config(self, name: str, resume: str = ""):
        cfg, notes = build(self.s, self.dataset(), name, resume)
        bad = refusals(cfg)
        if bad:
            raise rj.JobError("bad-request", bad[0])
        self.job.progress("Checking the training settings")
        for code, message in start_problems(cfg, self.files_here):
            raise rj.JobError(code, message)
        for note in notes:
            self.job.note(note, "info")
        return cfg

    def start(self, carry: Path | None, key: str | None = None) -> dict:
        """Steps 1 to 6 of the design: the config and its checks, the wait, the lock, job.json and the key, the start,
        .webui_job.json and job.json `started`. carry: the run's folder of an earlier start (the run goes on there from
        its newest state); key: job.json is `asked` with this key already (it is started with that key)."""
        job = self.job
        resume = ""
        if carry is not None:
            state = newest_state(carry)
            resume = str(state) if state is not None else ""
            if key is None:
                job.note(f"The training goes on from step {int(state.name[6:])}." if state is not None
                         else "The training starts again from the beginning: it had saved no state.", "info")
        name = carry.name if carry is not None else self.s["name"]
        cfg = self.config(name, resume)  # step 1
        job.progress("Waiting for the card")
        run_dir = jc.take_card(job, lambda q: self.start_locked(q, cfg, carry, key))  # steps 2 to 6
        job.progress("The training has started")
        return self.follow(run_dir)

    def start_locked(self, q, cfg, carry: Path | None, key: str | None) -> Path:
        from . import oom_recovery, runplan

        job = self.job
        if carry is None:  # step 3: the name, as the WebUI settles it
            try:
                waiting = {e.get("job", "") for e in q._read()["waiting"] if isinstance(e, dict)}
            except OSError:  # (held by another program just now; nothing is started yet)
                raise rj.JobError("failed", "The Trainer's queue cannot be read, so nothing was started.",
                                  retry=True) from None
            runplan.settle_job_name(cfg, waiting, waiting)
        run_dir = cfg.job_dir().resolve()
        cfg_path = run_dir / "config.yaml"
        if rj.find_programs("rulztrainer.train", str(cfg_path)):
            raise rj.JobError("busy", f"A training run already goes in the folder {run_dir.name}.", retry=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        if key is None:
            if (carry is not None or runplan.carries_on(run_dir, cfg.resume_state)) and (bad := keep_earlier_logs(run_dir)):
                raise rj.JobError("failed", f"The training was not started: {bad}.")
        # webui._start_run_checked's resets, before job.json: what is in the folder now was written by this start
        oom_recovery.reset(run_dir)
        for stale in ("status.json", "STOP", "RACE_DROP", "RACE_PICK", "SAVE_NOW", "SAMPLE_NOW"):
            (run_dir / stale).unlink(missing_ok=True)
        (run_dir / "train.log").write_text("", encoding="utf-8")
        (run_dir / "console.log").write_bytes(b"")
        if key is None:  # step 4
            key = job.long.ask(folder=str(run_dir), resume=cfg.resume_state)
        (run_dir / KEY_FILE).write_text(key, encoding="utf-8")
        cfg.save(cfg_path)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        p = rj.spawn_detached([jc.python(), "-m", "rulztrainer.train", "--config", str(cfg_path)],  # step 5
                              cwd=str(jc.ROOT), env=env, log=run_dir / "console.log")
        try:  # step 6
            jc.record_run(p, run_dir)
        except rj.JobError:  # no WebUI would know of it: it does not go on
            job.long.started(p)
            if rj.end_program(p):
                self.ended(run_dir)
            raise
        job.long.started(p)
        if os.path.normcase(getattr(sys, "_base_executable", jc.python())) != os.path.normcase(jc.python()):
            until = time.monotonic() + CHILD_WAIT  # a venv's python.exe starts the real Python: it is listed too
            while time.monotonic() < until and len(progs := self.programs(run_dir)) < 2:
                if not any(x.same(p) for x in progs):
                    break
                time.sleep(0.1)
            job.long.started(*self.programs(run_dir))
        return run_dir

    def resume_open(self) -> dict:
        """job.json names an open job: follow it, start it with its key when it never started, or go on from its
        newest state when it is gone (the PC was off)."""
        job, long = self.job, self.job.long
        run_dir = Path(long.app.get("folder") or "")
        if not long.app.get("folder"):
            raise rj.JobError("failed", "The training this step started cannot be found again.")
        progs = self.programs(run_dir)
        if progs:
            self.adopt(run_dir, progs)
            job.progress("The training is going on")
            return self.follow(run_dir)
        if long.state == "asked" and not shows_start(run_dir):  # never started: with the same key
            return self.start_again(run_dir)
        st = read_status(run_dir)
        if finished(st):
            return self.finished_run(run_dir, st)
        if st.get("error"):
            self.ended(run_dir)
            raise rj.JobError("failed", failed_because(st["error"]))
        self.ended(run_dir)  # gone without a word, found now: the PC was off
        return self.start(run_dir)

    def start_again(self, run_dir: Path) -> dict:
        """job.json is `asked` and nothing of it ran: the same start with the same key, in the same folder."""
        long = self.job.long
        resume = str(long.app.get("resume") or "")
        cfg = self.config(run_dir.name, resume)
        cfg.output_dir = str(run_dir.parent)
        self.job.progress("Waiting for the card")
        self.job.note("The training is started again: its first start did not happen.", "info")
        run = jc.take_card(self.job, lambda q: self.start_locked(q, cfg, run_dir, long.key))
        self.job.progress("The training has started")
        return self.follow(run)

    def follow(self, run_dir: Path) -> dict:
        """Follows the run to its end; Stopped passes (rulz_job then ends it, or lets it go when the runner is gone)."""
        job = self.job
        while True:
            job.check_stop()
            st = read_status(run_dir)
            if self.programs(run_dir):
                total, step = int(st.get("total") or 0), int(st.get("step") or 0)
                if training(st) and total:
                    eta = st.get("eta")
                    job.progress(f"Training: step {step} of {total}", done=step, total=total,
                                 seconds_left=eta if isinstance(eta, (int, float)) else None)
                else:
                    job.progress(f"Training: {str(st.get('stage') or 'starting')}")
                job.wait(FOLLOW)
                continue
            st = read_status(run_dir)  # (gone: what it wrote last)
            if finished(st):
                return self.finished_run(run_dir, st)
            self.ended(run_dir)
            if st.get("error"):
                raise rj.JobError("failed", failed_because(st["error"]))
            raise rj.JobError("failed", "The training ended without saying why.", retry=True)

    def finished_run(self, run_dir: Path, st: dict) -> dict:
        """The run has finished: its saves are the result, unless this step's own Stop cut it short: then a Resume goes
        on from its newest state."""
        if not self.cut_short(run_dir, st):
            return self.collect(run_dir, st)
        self.ended(run_dir)
        return self.start(run_dir)

    def cut_short(self, run_dir: Path, st: dict) -> bool:
        """This step's Stop ended the run before its last step: the marker of its key is there, and the trainer says it
        ended for a STOP at or after the step at which this step wrote it. A run that ended by itself below `steps`
        (early stopping) after a Stop was asked has finished."""
        marker = self.stopped_marker(self.job.long.key)
        if complete(st) or marker is None:
            return False
        at = stop_seen(run_dir)
        step = marker.get("step")
        if not isinstance(step, int) or isinstance(step, bool):  # a marker without its step proves nothing
            return False
        return at is not None and at >= step

    def collect(self, run_dir: Path, st: dict) -> dict:
        """The run has finished: its saves into --out, then done."""
        found = saves(run_dir)
        if not found:
            self.ended(run_dir)
            raise rj.JobError("failed", "The training finished without saving a LoRA.")
        self.how_it_ended(run_dir, st)
        summary = self.place_saves(found, run_dir / "config.yaml")
        self.ended(run_dir)  # finished: an earlier run of the user's own from now on
        return summary

    def how_it_ended(self, run_dir: Path, st: dict) -> None:
        """A note when the run ended below its steps."""
        job = self.job
        step, total = int(st.get("step") or 0), int(st.get("total") or 0)
        if total and not complete(st):
            if stop_seen(run_dir) is None:
                job.note(f"The training ended by itself at step {step} of {total}; its saves are used.", "info")
            elif self.stopped_marker(job.long.key) is None:
                job.note(f"The training was stopped in the Trainer at step {step} of {total}; its saves are used.",
                         "warning")

    def place_saves(self, found: list[tuple[str, Path]], config: Path | bytes) -> dict:
        """The saves and the settings into --out; answers the summary."""
        job = self.job
        for n, (sid, path) in enumerate(found):
            job.progress("Copying the saves", done=n, total=len(found))
            if sid in job.finished and job.finished[sid]["file"] == path.name:
                continue
            job.place(path.name, path)
            job.done(sid, path.name)
        job.progress("Copying the saves", done=len(found), total=len(found))  # the last line a finished step shows
        sha = job.place("config.yaml", config)
        shutil.rmtree(job.out / SO_FAR, ignore_errors=True)  # (of an earlier Stop: the finished saves are here now)
        return {"best": "best" if any(sid == "best" for sid, _ in found) else None,
                "config": {"file": "config.yaml", "sha256": sha}}

    # -- the end
    def keep_so_far(self, run_dir: Path, find) -> None:
        """After a Stop: the saves made so far (find() lists them as saves() does) into --out/saved-so-far, where the user
        looks for them. They are no result: a folder of their own, no item, and place_saves removes them once the training
        has finished. Best effort: the Stop has done its work by now, so nothing here may change how it ends or hold it up."""
        job, until, kept = self.job, time.monotonic() + KEEP_WAIT, []
        try:
            found = find()
            if not found:
                return
            folder = job.out / SO_FAR
            job.progress("Copying the saves made so far")
            for _, path in found:
                if not copy_until(path, folder / path.name, until):
                    break
                kept.append(path.name)
            st = read_status(run_dir)
            step, total = int(st.get("step") or 0), int(st.get("total") or 0)
            at = f"The training was stopped at step {step} of {total}." if total else "The training was stopped."
            if len(kept) == len(found):
                job.note(f"{at} What it saved is in the folder of this step, under {SO_FAR}: {', '.join(kept)}.", "info")
            else:
                job.note(f"{at} Not everything it saved could be copied to the folder of this step. All of it is in {run_dir}.",
                         "warning")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            print(f"train: the saves could not be copied after the Stop: {type(e).__name__}: {e}", file=sys.stderr)

    def stopped_marker(self, key: str | None) -> dict | None:
        """{"key", "step"}: this step wrote STOP into its run when the run's status showed `step`, else None."""
        data = jc.read_json(self.job.out / ".work" / STOPPED)
        return data if key and data is not None and data.get("key") == key else None

    def mark_stop(self, step: int) -> None:
        """Before STOP: a Resume must know whose STOP it was. Best effort: STOP is written all the same."""
        try:
            jc.write_json(self.job.work / STOPPED, {"key": self.job.long.key, "step": step})
        except OSError as e:
            print(f"train: the stop marker could not be written: {e}", file=sys.stderr)

    def end(self) -> None:
        """Stop: STOP into the run's folder. A run that has not reached its first step is ended after FIRST_STEP_WAIT
        seconds; one that trains saves and ends, or is ended with its children after SAVE_WAIT. job.json is `ended`
        only once nothing of it runs."""
        long = self.job.long
        if not long.app.get("folder"):
            long.ended()
            return
        run_dir = Path(long.app["folder"])
        progs = self.programs(run_dir)
        if progs:
            since, trains = time.monotonic(), training(read_status(run_dir))
            while progs:
                if not (run_dir / "STOP").exists():  # (the trainer deletes a STOP it finds as it starts)
                    st = read_status(run_dir)
                    self.mark_stop(int(st.get("step") or 0) if training(st) else 0)
                    (run_dir / "STOP").touch()
                trains = trains or training(read_status(run_dir))
                if time.monotonic() - since > (SAVE_WAIT if trains else FIRST_STEP_WAIT):
                    for p in progs:
                        rj.end_program(p)
                    if self.programs(run_dir):
                        return  # (job.json stays open: rulz_job says it could not be ended for certain)
                    break
                time.sleep(0.5)
                progs = self.programs(run_dir)
        self.ended(run_dir)
        self.keep_so_far(run_dir, lambda: saves(run_dir))


def check(request: dict, source) -> rj.Check:
    s = request["settings"]
    dataset = str(source.folder) if source is not None else str(jc.output() / "_workflow_check")
    try:
        cfg, _ = build(s, dataset, s["name"])
    except rj.JobError as e:
        return rj.Check([(e.code, e.message)])
    problems = [("bad-request", m) for m in refusals(cfg)]
    if not problems:
        problems += start_problems(cfg)
    size = 0
    for i in source.items if source is not None else ():
        try:
            size += source.folder.joinpath(*i.file.split("/")).stat().st_size
        except OSError:
            pass
    return rj.Check(problems, vram_mb=0, disk_mb=size // (1024 * 1024) + 2048)


def options() -> dict:
    out, seen = [], set()
    try:
        runs = sorted((d for d in jc.output().iterdir() if d.is_dir() and not d.name.startswith("_")
                       and (d / "config.yaml").is_file()),
                      key=lambda d: (d / "config.yaml").stat().st_mtime, reverse=True)
    except OSError:
        runs = []
    for d in runs[:300]:
        found = offered(d / "config.yaml")
        if found is None:
            continue
        key = json.dumps(found[1], sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append({"name": found[0], "value": found[1]})
    return {"config": out}
