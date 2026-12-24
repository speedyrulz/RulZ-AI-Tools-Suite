r"""`python -m rulzllm.taskscores <job dir> --model <LLM Suite model> --adapter <adapter> [options]`

Scores a LoRA adapter on RE practice tasks through RulZ LLM Suite: the base model on a task set, then the base model
plus the adapter on the same set (two runs one after the other, the adapter given to the second run only; LLM Suite
never saves it in the model's settings), then the two scoreboards side by side. Nothing runs on this app's GPU; LLM Suite
loads the model and runs the tasks. Needs LLM Suite open with its API server on (LLM Suite 0.49.0 or newer).

  --model M            the base model: an LLM Suite model id, file name, or a part of it (as listed by `/v1/models`)
  --adapter A          the adapter: its LLM Suite name (the GGUF file name without .gguf, as in the model's adapter
                       choices) or the path of the GGUF file (its file name is used). The file must be in LLM Suite's
                       models folder: copy it there from the Export page.
  --set-id ID          score on this task set (see LLM Suite's New session page); default: generate a new set
  --per-family N       with a new set: tasks per family (default 3)       --seed N   its seed (default: random)
  --attempts N         tries per task (default 2; also --tries)
  --minutes-per-task M a task still running after this long is stopped (default 30; also --minutes)
  --max-tasks N        at most this many tasks per try, spread over the families (default: all)
  --out FILE           the comparison file (default <job>/taskscores/<id>.json)
  --scale S            the adapter's strength (default 1.0)
  --url / --api-key    where LLM Suite listens (default: read from its settings.json, else http://127.0.0.1:1234)

The comparison file `<job>/taskscores/<id>.json` is written when the work starts and after every poll, so a page can
follow it. Fields:

  id, created, updated   epoch seconds (updated changes at every write)
  status                 starting | running | done | error | stopped | failed (an unexpected LLM Suite problem)
  error                  a sentence when status is error (or stopped)
  job, suite_url         the job folder, LLM Suite's address
  model                  {id, name} of the base model;  adapter_name  the adapter file name
  set_id, set            the task set (list_sets entry: id, label, count, families, seed)
  options                {attempts, minutesPerTask, maxTasks, perFamily, seed}
  phase                  generating_set | base | adapter | done
  active_batch_id        the LLM Suite run under way (None when none)
  base, adapter          one arm each: id (LLM Suite run id), label, status, stopReason, modelId, modelName, adapters,
                         contextLength, maxToolRounds, setId, options, items {total, finished}, tasks (every try's
                         taskId, family, attempt, status, ...), summary {solved, scored, rate, total, finished,
                         tasksSolved, tasksScored, counts, medianRounds, medianMs, outputTokens, denied, perFamily
                         {family: {solved, scored, rate}}}.  rate is a fraction (solved / scored)
  comparable             True / False when the file is final, None while it is not
  refusal_reason         why the arms must not be set side by side (a different set, model, context length,
                         tool-round limit or option; a run that did not finish), else None
  pairs                  {paired, counts {both, neither, adapter_only, base_only, unpaired}, tasks [{taskId, attempt,
                         family, base, adapter, outcome}]}

At the end of a comparable run the command line also says which of the tasks the run was trained on and whether the
difference is more than chance (rulzllm.taskstats); the file does not keep that, it is worked out when shown.

Exit codes: 0 done, 1 other errors, 2 LLM Suite not running, 3 unknown model, adapter or set, 4 another run is going on
in LLM Suite, 5 a run did not finish.
"""
from __future__ import annotations

import argparse
import filecmp
import json
import math
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

from . import keepawake, taskstats
from .suite import (MAX_SCALE, SuiteBusy, SuiteClient, SuiteError, SuiteNotFound, SuiteNotRunning, SuiteTimeout, arm_of,
                    compare, models_dir_hint, suite_connection)


REPLACE_TRIES = 6
# LLM Suite's own limits (src/main/re/batchApi.ts and generate.ts): checked here before a new task set is generated
MAX_ATTEMPTS, MAX_MINUTES, MAX_TASKS, MAX_PER_FAMILY = 10, 1440, 100000, 50


class TaskScoresError(Exception):
    """A problem to tell the user; `code` is the exit code."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


def adapter_name_of(arg: str) -> str:
    """The adapter's LLM Suite name from `--adapter`: a name as it is, a file path by its file name without .gguf."""
    text = arg.strip()
    if "/" in text or "\\" in text or text.lower().endswith(".gguf"):
        return Path(text.replace("\\", "/")).name.removesuffix(".gguf").removesuffix(".GGUF")
    return text


def _same_file(local: Path, choice: dict, models_dir: str) -> bool | None:
    """Whether LLM Suite's adapter file is the file `local`: by its size, then by its content when LLM Suite's models
    folder can be read here (two runs of one rank have files of the same size). None: cannot tell."""
    try:
        size = choice.get("size_bytes")
        if isinstance(size, int) and size != local.stat().st_size:
            return False
        theirs = Path(models_dir) / str(choice.get("id") or "") if models_dir else None  # the id is a relative path
        return filecmp.cmp(local, theirs, shallow=False) if theirs is not None and theirs.is_file() else None
    except OSError:
        return None


def _name_of_file(client: SuiteClient, model: dict, local: Path, name: str, choices: list[dict],
                  log: Callable[[str], None]) -> str | None:
    """The LLM Suite name of the exported file `local`, looked for under its own name and the `-2`, `-3` ... that a copy
    gets when LLM Suite's folder still has an older file of that name. None when no such name is there. Raises when all
    of them are other files: a score of an old adapter must not pass for one of this file."""
    alike = [c for c in choices if re.fullmatch(re.escape(name) + r"(-\d+)?", str(c.get("name")), re.IGNORECASE)]
    if not alike:
        return None
    # The models folder in LLM Suite's settings says nothing about an LLM Suite at another address
    models_dir = models_dir_hint() if client.base_url == suite_connection()[0] else ""
    verdicts = [(c, _same_file(local, c, models_dir)) for c in alike]
    fits = [c for c, same in verdicts if same] or [c for c, same in verdicts if same is None]
    if not fits:
        raise TaskScoresError(
            f"LLM Suite has {', '.join(str(c.get('name')) for c in alike)} for {model.get('name')}, but with another "
            f"content than {local}: an older adapter of the same name. Copy this export into LLM Suite's models folder "
            "first (Export page), then rescan the models in LLM Suite.", 3)
    fits.sort(key=lambda c: (str(c.get("name")) != name, str(c.get("name")).lower() != name.lower()))
    names = [str(c.get("name")) for c in choices]
    picked = next((n for n in (str(c.get("name")) for c in fits) if names.count(n) == 1), str(fits[0].get("name")))
    if not any(same for _c, same in verdicts):
        log(f"Scoring LLM Suite's adapter {picked}, chosen by its name: its content could not be compared with {local}.")
    elif picked != name:
        log(f"LLM Suite has this export as {picked}.")
    return picked


def pick_adapter(client: SuiteClient, model: dict, arg: str, log: Callable[[str], None] = print) -> str:
    """The adapter name LLM Suite knows for this model, or a TaskScoresError saying what to do. `arg` that is a GGUF
    file here must also be that file in LLM Suite, as far as this can be seen."""
    name = adapter_name_of(arg)
    choices = client.adapter_choices(str(model["id"]))
    names = [str(c.get("name")) for c in choices]
    local = Path(arg.strip())
    if local.suffix.lower() == ".gguf" and local.is_file():
        name = _name_of_file(client, model, local, name, choices, log) or name
    hits = [n for n in names if n == name] or [n for n in names if n.lower() == name.lower()]
    if len(hits) == 1:
        return hits[0]
    if len(set(hits)) > 1:
        raise TaskScoresError(f"The adapter name {name!r} is ambiguous for {model.get('name')}: {', '.join(hits)}. "
                              "Give the exact name.", 3)
    if hits:  # LLM Suite refuses such a name too, but only when the adapter run starts: after the whole base run
        files = ", ".join(str(c.get("id")) for c in choices if str(c.get("name")) == hits[0])
        raise TaskScoresError(f"LLM Suite has more than one adapter file called {hits[0]!r} ({files}). Rename or remove "
                              "one, then rescan the models in LLM Suite.", 3)
    where = models_dir_hint()
    hint = (f" Copy the GGUF adapter into LLM Suite's models folder ({where}) from the Export page, "
            "then rescan the models in LLM Suite." if where else
            " Copy the GGUF adapter into LLM Suite's models folder from the Export page, then rescan the models in LLM Suite.")
    listing = ", ".join(names[:8]) if names else "none"
    raise TaskScoresError(f"LLM Suite has no adapter called {name!r} for {model.get('name')} (its adapters: {listing}).{hint}", 3)


def write_json(path: Path, data: dict) -> None:
    """Writes `data` as JSON next to its final place and renames it, so a page never reads half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            # On Windows the page that reads this file every 2 s can briefly lock it.
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def stop_marker(out: str | Path) -> Path:
    """The file beside a comparison file that says Stop was pressed. LLM Suite ends a run stopped during its last try as
    `done`, so its answer alone would let the second run start."""
    return Path(out).with_suffix(".stop")


def clear_stop(out: str | Path) -> None:
    try:
        stop_marker(out).unlink(missing_ok=True)
    except OSError:
        pass


def _free_path(folder: Path, stem: str) -> Path:
    path = folder / f"{stem}.json"
    n = 2
    while path.exists():
        path = folder / f"{stem}-{n}.json"
        n += 1
    return path


def exit_code_of(e: SuiteError) -> int:
    """The exit code for an LLM Suite problem: 2 not running, 3 not found, 4 busy, 1 anything else."""
    if isinstance(e, SuiteNotRunning):
        return 2
    if isinstance(e, SuiteNotFound):
        return 3
    if isinstance(e, SuiteBusy):
        return 4
    return 1


def run_taskscores(job_dir: str | Path, *, model: str, adapter: str, set_id: str | None = None, per_family: int = 3,
                   seed: int | None = None, attempts: int = 2, minutes_per_task: float = 30.0, max_tasks: int = 0,
                   scale: float = 1.0, client: SuiteClient | None = None, out: str | Path | None = None,
                   poll: float = 5.0, timeout: float | None = None, log: Callable[[str], None] = print,
                   now: Callable[[], float] = time.time) -> dict:
    """Base run, then base + adapter run, then the comparison file. Returns the final file's content. Raises
    TaskScoresError (with its exit code) when something stops the work; the file then says so too (status error,
    stopped or failed, never left at running).

    `timeout`: seconds each run may take from its start; default is every try's time limit (minutes per task x tasks x
    tries) plus 15 minutes for the model to load."""
    job = Path(job_dir)
    if not job.is_dir():
        raise TaskScoresError(f"The job folder {job} does not exist.", 1)
    if not (isinstance(poll, (int, float)) and math.isfinite(poll) and poll > 0):
        raise TaskScoresError("The polling interval (--poll) must be above 0 seconds.", 1)
    if not (isinstance(scale, (int, float)) and math.isfinite(scale) and scale != 0 and abs(scale) <= MAX_SCALE):
        raise TaskScoresError(f"The adapter strength (--scale) must be a number other than 0, within +-{MAX_SCALE:g}.", 1)
    if timeout is not None and not (math.isfinite(timeout) and timeout > 0):
        raise TaskScoresError("--timeout must be above 0 seconds.", 1)
    if not (isinstance(minutes_per_task, (int, float)) and 0 < minutes_per_task <= MAX_MINUTES):
        raise TaskScoresError(f"The minutes per task must be above 0 and at most {MAX_MINUTES}.", 1)
    if not 1 <= int(attempts) <= MAX_ATTEMPTS:
        raise TaskScoresError(f"The tries per task must be from 1 to {MAX_ATTEMPTS}.", 1)
    if not 0 <= int(max_tasks) <= MAX_TASKS:
        raise TaskScoresError(f"--max-tasks must be from 0 (all) to {MAX_TASKS}.", 1)
    if not set_id and not 1 <= int(per_family) <= MAX_PER_FAMILY:
        raise TaskScoresError(f"The tasks per family must be from 1 to {MAX_PER_FAMILY}.", 1)
    cli = client or SuiteClient()
    started = now()
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(started))
    path = Path(out) if out else _free_path(job / "taskscores", f"scores-{stamp}")
    if path.is_dir():
        raise TaskScoresError(f"--out names a folder ({path}); give the path of a .json file.", 1)
    clear_stop(path)  # one left by an earlier run with the same --out
    minutes_sent = max(1, math.ceil(minutes_per_task))  # what LLM Suite is told (whole minutes, 0 would mean no limit)
    doc: dict = {"id": path.stem, "created": started, "updated": started, "status": "starting", "error": None,
                 "job": str(job), "suite_url": cli.base_url, "phase": "starting", "active_batch_id": None,
                 "options": {"attempts": int(attempts), "minutesPerTask": minutes_sent, "maxTasks": int(max_tasks),
                             "perFamily": int(per_family) if not set_id else None, "seed": seed if not set_id else None},
                 "comparable": None, "refusal_reason": None}

    def save(**changes: object) -> None:
        doc.update(changes)
        doc["updated"] = now()
        write_json(path, doc)

    def fail(message: str, code: int, status: str = "error") -> TaskScoresError:
        try:
            save(status=status, error=message, active_batch_id=None)
        except OSError as e:  # what went wrong first is what the user needs to read
            message += f" (And {path} could not be written: {e}.)"
        return TaskScoresError(message, code)

    def stop_active() -> None:
        active = doc.get("active_batch_id")
        if active:
            try:
                cli.stop_batch(str(active), "now")
            except SuiteError:
                pass

    try:
        try:
            cli.health()
        except SuiteNotRunning as e:
            raise fail(str(e), 2) from None
        # What LLM Suite knows: the model, the adapter in its models folder, the set.
        base_model = cli.find_model(model)
        doc["model"] = {"id": base_model["id"], "name": base_model["name"]}
        try:
            adapter_name = pick_adapter(cli, base_model, adapter, log)
        except TaskScoresError as e:
            raise fail(str(e), e.code) from None
        doc["adapter_name"] = adapter_name
        busy = cli.active_batch()
        if busy:
            raise fail(f"Another batch run is already running in LLM Suite (run {busy}). Wait for it or stop it there first.", 4)

        sets = cli.list_sets()
        if set_id:
            found = next((x for x in sets if x.get("id") == set_id), None)
            if not found:
                have = ", ".join(str(x.get("id")) for x in sets[:8]) or "none"
                raise fail(f"LLM Suite has no task set {set_id!r} (its sets: {have}).", 3)
            task_set = found
        else:
            save(status="running", phase="generating_set")
            log(f"Generating a task set ({per_family} per family{f', seed {seed}' if seed is not None else ''}) ...")
            task_set = cli.generate_set(f"{job.name} task scores"[:80], per_family, seed=seed, poll=min(poll, 2.0))
        doc["set_id"] = task_set.get("id")
        doc["set"] = task_set
        options: dict = {"attempts": int(attempts), "minutesPerTask": minutes_sent}
        if max_tasks:
            options["maxTasks"] = int(max_tasks)
        count = int(task_set.get("count") or 0)
        tries = (min(count, int(max_tasks)) if max_tasks and count else (int(max_tasks) or count)) * int(attempts)
        # Each try may use its time limit; the model loads before the first. No set size known: a generous day.
        run_timeout = timeout if timeout is not None else (tries * minutes_sent * 60 + 900 if tries else 86400.0)
        save(status="running")

        arms: dict[str, dict] = {}
        stop_asked = False
        for phase, label, adapters in (("base", f"{job.name} base", []),
                                       ("adapter", f"{job.name} + {adapter_name}", [{"name": adapter_name, "scale": scale}])):
            label = label[:80]  # LLM Suite's limit; checked here so a long job name cannot fail the second run
            save(phase=phase)
            log(f"Starting the {phase} run ({label}) ...")
            try:
                run_id = cli.start_batch(label, str(task_set["id"]), str(base_model["id"]), adapters, options)
            except SuiteBusy as e:
                raise fail(str(e), 4) from None
            except (SuiteNotRunning, SuiteTimeout):
                raise
            except SuiteError as e:
                raise fail(f"LLM Suite could not start the {phase} run: {e}", 5) from None
            save(active_batch_id=run_id)

            def on_update(run: dict, phase: str = phase) -> None:
                nonlocal stop_asked
                stop_asked = stop_asked or bool(run.get("stopping"))  # LLM Suite forgets it when the run ends
                items = run.get("items") or {}
                log(f"  {phase}: {items.get('finished', 0)} / {items.get('total', 0)} tries, "
                    f"{(run.get('summary') or {}).get('solved', 0)} solved")
                try:
                    save(**{phase: arm_of(run, "Base" if phase == "base" else "Base + adapter")})
                except OSError as e:  # a progress save that cannot be written now must not stop a healthy run
                    log(f"  (could not save the progress file this time: {e})")

            final = cli.wait_batch(run_id, poll=poll, timeout=run_timeout, on_update=on_update)
            arms[phase] = final
            save(**{phase: arm_of(final, "Base" if phase == "base" else "Base + adapter")}, active_batch_id=None)
            if final.get("status") != "done":
                why = final.get("stopReason") or f"the run ended as {final.get('status')}"
                raise fail(f"The {phase} run did not finish ({why}). It is in LLM Suite's run list; the partial "
                           "scoreboard is in this file.", 5, status="stopped")
            log(f"The {phase} run is done: {final.get('summary', {}).get('solved', 0)} of "
                f"{final.get('summary', {}).get('scored', 0)} solved.")
            if phase == "base" and (stop_asked or stop_marker(path).exists()):
                raise fail("Stopped after the base run: the adapter run was not started.", 5, status="stopped")

        result = compare(arms["base"], arms["adapter"])
        save(status="done", phase="done", comparable=result["comparable"], refusal_reason=result["refusal_reason"],
             pairs=result["pairs"], base=result["base"], adapter=result["adapter"], active_batch_id=None)
        log(f"Done: {path}")
        if not result["comparable"]:
            log(str(result["refusal_reason"]))
        return doc
    except TaskScoresError:
        raise
    except KeyboardInterrupt:
        stop_active()
        save(status="stopped", error="Stopped.", active_batch_id=None)
        raise TaskScoresError("Stopped.", 5) from None
    except SuiteError as e:
        # Whatever else LLM Suite answered or did not answer: the file must not stay at "running" with a run id, and a
        # run still going there is stopped (it would score tasks nobody reads).
        stopping = bool(doc.get("active_batch_id"))
        stop_active()
        raise fail(str(e) + (" The run was asked to stop in LLM Suite." if stopping else ""),
                   exit_code_of(e), status="failed") from None
    except Exception as e:  # noqa: BLE001 - the file is the record of what happened
        stop_active()
        raise fail(f"Unexpected error: {type(e).__name__}: {e}", 1, status="failed") from None
    finally:
        clear_stop(path)


def _log_assessment(job: str, doc: dict) -> None:
    """The honest reading of a comparable result (rulzllm.taskstats). The comparison file is complete by now, so
    nothing here, not even Ctrl+C while the data files are read, changes it or the exit code."""
    if not doc.get("comparable"):
        return
    try:
        print("Checking which tasks this run was trained on ...", flush=True)
        result = taskstats.assess((doc.get("pairs") or {}).get("tasks"), taskstats.training_tasks(job))
        for line in taskstats.report_lines(result) if result else []:
            print(line, flush=True)
    except (Exception, KeyboardInterrupt) as e:  # noqa: BLE001
        print(f"The training tasks were not checked ({type(e).__name__}: {e}).", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m rulzllm.taskscores", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job", help="the job (run) folder; the result goes to <job>/taskscores/")
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--set-id", "--set", dest="set_id", default=None)
    p.add_argument("--new-set", action="store_true", help="generate a new set (the default without --set-id)")
    p.add_argument("--per-family", type=int, default=3)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--attempts", "--tries", dest="attempts", type=int, default=2)
    p.add_argument("--minutes-per-task", "--minutes", dest="minutes", type=float, default=30.0)
    p.add_argument("--max-tasks", type=int, default=0)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--out", default=None)
    p.add_argument("--url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--poll", type=float, default=5.0)
    p.add_argument("--timeout", type=float, default=None,
                   help="seconds each run may take (default: its tasks' time limits plus 15 minutes)")
    p.add_argument("--no-verdict", action="store_true",
                   help="do not say at the end which tasks the run was trained on and whether the difference is more "
                        "than chance (that can read the training data again)")
    return p


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as e:  # argparse ends with 2 for a wrong option, which means "LLM Suite is not running" here
        return 1 if e.code else 0
    if hasattr(sys.stdout, "reconfigure"):  # redirected on Windows it has the code page: a name outside it must not
        sys.stdout.reconfigure(errors="backslashreplace")  # end the run with a UnicodeEncodeError
    if args.set_id and args.new_set:
        print("Give --set-id or --new-set, not both.", file=sys.stderr)
        return 1
    if args.attempts < 1 or args.minutes <= 0 or args.per_family < 1:
        print("--attempts and --per-family must be at least 1 and --minutes-per-task above 0.", file=sys.stderr)
        return 1
    try:
        client = SuiteClient(args.url, args.api_key)
        with keepawake.hold():  # LLM Suite does the work, but this process has to live to collect it
            doc = run_taskscores(args.job, model=args.model, adapter=args.adapter, set_id=args.set_id,
                                 per_family=args.per_family, seed=args.seed, attempts=args.attempts,
                                 minutes_per_task=args.minutes, max_tasks=args.max_tasks, scale=args.scale,
                                 client=client, out=args.out, poll=args.poll, timeout=args.timeout,
                                 log=lambda text: print(text, flush=True))
    except TaskScoresError as e:
        print(str(e), file=sys.stderr)
        return e.code
    except SuiteError as e:  # the address
        print(str(e), file=sys.stderr)
        return 1
    if not args.no_verdict:
        _log_assessment(args.job, doc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
