"""A race: the same training run repeated with one setting changed (2 to 4 values), one run after another on this GPU.

    python -m rulzmusic.race <race folder>

`make_race` (called by the WebUI) writes `<output root>/<race name>/race.json` and one run folder per value next to it,
each holding its own `config.yaml`. The runner (this module's `main`) then starts the pending runs one after another as
ordinary trainer processes (`python -m rulzmusic.train <config> --job-dir <run folder>`) and keeps `race.json` current.
A `STOP` file in the race folder ends the current run cleanly (a `STOP` is written into its folder) and cancels the
rest. The race folder also gets a `status.json` (state `training`, `step` = runs done, `steps` = runs total, `current`
= the running run's name).

The trainer command can be replaced for tests: the environment variable `RULZ_RACE_TRAINER` holds a JSON list of
arguments where `{config}` and `{job_dir}` are replaced by the run's config file and folder.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

# MT: the race settings, value parsing, run names and run configs live in race_plan (light, no torch at import)
from . import race_plan
from .race_plan import (MAX_VALUES, MIN_VALUES, RACE_SETTINGS, TIMESTEP_MODES, _parse_one,  # noqa: F401
                        _validate_family_model, _value_text, apply_setting, family_adapters, parse_values)

log = logging.getLogger("rulzmusic")

RACE_FILE = "race.json"
STOP_FILE = "STOP"
VERSION = 1
TRAINER_ENV = "RULZ_RACE_TRAINER"
RUN_STATES = ("pending", "running", "done", "stopped", "failed")
TERMINATE_WAIT = 10.0  # seconds a child gets to end after terminate(), then kill()
KILL_WAIT = 5.0


# ---------------------------------------------------------------------------------------------------- race.json

def _atomic_write(path: Path, payload: bytes) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(payload)
        for attempt in range(6):  # on Windows a reader can briefly lock the target
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def read_race(folder: str | Path) -> dict | None:
    """The race folder's race.json, or None when it is missing, half-written or not a race."""
    try:
        data = json.loads((Path(folder) / RACE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("runs"), list) else None


def write_race(folder: str | Path, race: dict) -> None:
    _atomic_write(Path(folder) / RACE_FILE, json.dumps(race, indent=2).encode("utf-8"))


def _run_names(output_root: Path, race_name: str, setting: str, values: list) -> list[str]:
    from .webui.jobs import job_taken

    def taken(name: str) -> bool:
        if job_taken(output_root, name):
            raise ValueError(f"The run folder {Path(output_root) / name} is already in use. Use another race name.")
        return False

    return race_plan.run_names(taken, race_name, setting, values)


def make_race(output_root: str | Path, name: str, setting: str, values: Sequence, base_config: dict) -> Path:
    """Validate and write a race: `race.json` and a folder with `config.yaml` for every value. Returns the race
    folder. A ValueError says what is wrong; nothing is written then."""
    from .probes import held_out_songs
    from .webui.jobs import job_name_error, job_taken

    root = Path(output_root)
    error = job_name_error(name)
    if error:
        raise ValueError(error)
    if setting not in RACE_SETTINGS:
        raise ValueError(f"Unknown race setting {setting!r}: use one of {', '.join(RACE_SETTINGS)}.")
    parsed = race_plan.validate(setting, values, str(base_config.get("family") or "acestep15"))
    for value in parsed:
        apply_setting(base_config, setting, value)
    if not isinstance(base_config.get("probes"), dict):
        raise ValueError("A race compares runs by their probe scores: turn Probes and scores on.")
    if job_taken(root, name):
        raise ValueError(f"The race folder {root / name} is already in use. Use another race name.")
    names = _run_names(root, name, setting, parsed)

    base = copy.deepcopy(base_config)
    probes = base["probes"]
    # The same held-out songs for every run, fixed now even if the dataset file changes during the race.
    probes["held_out"] = held_out_songs(str(base.get("dataset") or ""), probes.get("held_out"))
    race_dir = root / name
    runs = []
    race_dir.mkdir(parents=True, exist_ok=True)
    configs = race_plan.run_configs(base, setting, parsed, names, output_dir=lambda n: str(root / n))
    for run_name, value, cfg in zip(names, parsed, configs):
        run_dir = root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_bytes(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, default_flow_style=False).encode("utf-8"))
        runs.append({"name": run_name, "value": value, "job_dir": str(run_dir), "state": "pending",
                     "pid": None, "create_time": None})
    write_race(race_dir, {"version": VERSION, "name": name, "setting": setting, "values": parsed, "base": base,
                          "runs": runs, "state": "pending"})
    return race_dir


# ---------------------------------------------------------------------------------------------------- runner

def _command_builder(command: Callable[[Path, Path], Sequence[str]] | None) -> Callable[[Path, Path], list[str]]:
    from .webui.jobs import trainer_command

    if command is not None:
        return lambda config, job_dir: list(command(config, job_dir))
    template = os.environ.get(TRAINER_ENV)
    if template:
        parts = json.loads(template)
        return lambda config, job_dir: [str(p).replace("{config}", str(config)).replace("{job_dir}", str(job_dir))
                                        for p in parts]
    return lambda config, job_dir: trainer_command(config, job_dir)


def _wait_gone(proc: Any, seconds: float) -> bool:
    end = time.time() + seconds
    while proc.poll() is None:
        if time.time() >= end:
            return False
        time.sleep(0.05)
    return True


def _end_child(proc: Any) -> bool:
    """Terminate a child trainer (kill it when it does not end); True when it is gone."""
    if proc is None or proc.poll() is not None:
        return True
    try:
        proc.terminate()
    except OSError:
        pass
    if _wait_gone(proc, TERMINATE_WAIT):
        return True
    try:
        proc.kill()
    except OSError:
        pass
    return _wait_gone(proc, KILL_WAIT)


def run_race(folder: str | Path, command: Callable[[Path, Path], Sequence[str]] | None = None,
             poll: float = 0.2, cwd: Path | None = None) -> str:
    """Run the pending runs of the race in `folder` one after another and return the race's final state."""
    from .status import StatusWriter
    from .webui.jobs import LOG_FILE, _create_time, _popen, process_alive, read_status, request_stop
    from .webui.settings import package_root

    folder = Path(folder)
    race = read_race(folder)
    if race is None:
        raise ValueError(f"{folder} holds no race.json")
    build = _command_builder(command)
    cwd = cwd or package_root()
    runs = race["runs"]
    for run in runs:  # left "running" by a runner that was interrupted
        if run["state"] != "running":
            continue
        if process_alive(run.get("pid"), run.get("create_time")):
            raise ValueError(f"{run['name']} is still training (pid {run['pid']}): wait until it ends, or stop it with "
                             f"a STOP file in {run['job_dir']}")
        ended = (read_status(run["job_dir"]) or {}).get("state")  # its trainer may have ended by itself since
        run.update(state=ended if ended in ("done", "stopped") else "pending", pid=None, create_time=None)
    status = StatusWriter(folder, str(race.get("name") or folder.name), len(runs))
    stop_file = folder / STOP_FILE
    stopped = False

    def save() -> None:
        write_race(folder, race)

    def done_count() -> int:
        return sum(1 for r in runs if r["state"] in ("done", "failed", "stopped"))

    proc: Any = None
    race["state"] = "running"
    save()
    try:
        for run in runs:
            if run["state"] != "pending":
                continue
            if stopped or stop_file.exists():
                stopped = True
                run["state"] = "stopped"
                save()
                continue
            run_dir = Path(run["job_dir"])
            run_dir.mkdir(parents=True, exist_ok=True)
            status.set_state("training", step=done_count(), current=run["name"])
            try:
                with open(run_dir / LOG_FILE, "wb") as log_file:
                    proc = _popen(build(run_dir / "config.yaml", run_dir), cwd, log_file)
            except OSError as e:
                log.warning("race run %s did not start: %s", run["name"], e)
                run["state"] = "failed"
                save()
                continue
            run.update(state="running", pid=proc.pid, create_time=_create_time(proc.pid))
            save()
            stop_sent = False
            while proc.poll() is None:
                if not stop_sent and stop_file.exists():
                    request_stop(run_dir)  # the trainer saves, exports and ends this run cleanly
                    stop_sent = True
                    stopped = True
                time.sleep(poll)
            code = proc.returncode
            if stop_sent or (stop_file.exists() and (read_status(run_dir) or {}).get("state") == "stopped"):
                stopped = True
            state = (read_status(run_dir) or {}).get("state")
            if code != 0 or state == "failed":
                run["state"] = "failed"
            elif state == "done":  # also when a STOP came too late to end it early
                run["state"] = "done"
            elif state == "stopped" or stop_sent:
                run["state"] = "stopped"
            else:
                run["state"] = "done"
            run.update(pid=None, create_time=None)
            save()
            status.set_state("training", step=done_count(), current=run["name"])
    except Exception as e:  # noqa: BLE001 - the race must end with a state, whatever went wrong
        log.exception("race runner failed")
        gone = _end_child(proc)  # never leave a trainer running behind a race that says it is over
        if gone:
            for run in runs:
                if run["state"] == "running":
                    run.update(state="failed", pid=None, create_time=None)
            race["state"] = "failed"
        # else the row keeps "running" and its pid, so RaceJob.is_running() stays true while the trainer lives
        try:
            save()
            if gone:
                status.finish("failed", str(e))
        except Exception:  # noqa: BLE001 - the disk that broke the runner may still be broken
            log.exception("could not record the failure")
        return "failed"

    if stopped:
        for run in runs:
            if run["state"] == "pending":
                run["state"] = "stopped"
    if stopped and any(r["state"] != "done" for r in runs):
        final = "stopped"
    elif all(r["state"] == "failed" for r in runs):
        final = "failed"
    else:
        final = "done"
    race["state"] = final
    save()
    status.update(step=done_count(), current=None)
    status.finish(final, "every run failed" if final == "failed" else None)
    return final


# MT: the instance's agent makes a race through this (JSON on stdin, no shell string built from config values)
def make_from_request(request: dict) -> dict:
    """`{"output_root", "name", "setting", "values", "config", "runs"?}` -> `{"race", "runs": [names]}`. When `runs` is
    given (the names the PC reserved) and the names `make_race` would give differ, a ValueError says so and nothing is
    written. `dry_run` does the same checks and writes nothing. A `race` key in the config is dropped (the trainer's
    RunConfig refuses it; the race is the request's own `name`, `setting` and `values`)."""
    if not isinstance(request, dict) or not isinstance(request.get("config"), dict):
        raise ValueError("The race request needs a config.")
    request = dict(request, config={k: v for k, v in request["config"].items() if k != "race"})
    root = Path(str(request.get("output_root") or "output"))
    name, setting = str(request.get("name") or ""), str(request.get("setting") or "")
    values = request.get("values") if isinstance(request.get("values"), list) else []
    expected = request.get("runs")
    if expected is not None:
        from .webui.jobs import job_name_error, job_taken

        error = job_name_error(name)
        if error:
            raise ValueError(error)
        if job_taken(root, name):
            raise ValueError(f"The race folder {root / name} is already in use. Use another race name.")
        parsed = race_plan.validate(setting, values, str(request["config"].get("family") or "acestep15"))
        names = _run_names(root, name, setting, parsed)
        if [str(n) for n in expected] != names:
            raise ValueError("The run names here would be " + ", ".join(names) + ", not the reserved "
                             + ", ".join(str(n) for n in expected) + ": nothing was started.")
    if request.get("dry_run"):
        if expected is None:
            raise ValueError("A dry run needs the reserved run names (runs).")
        return {"race": name, "runs": [str(n) for n in expected], "dry_run": True}
    folder = make_race(root, name, setting, values, request["config"])
    return {"race": folder.name, "runs": [r["name"] for r in (read_race(folder) or {}).get("runs", [])]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rulzmusic.race", description=__doc__.split("\n")[0])
    parser.add_argument("folder", nargs="?", help="the race folder (holds race.json)")
    parser.add_argument("--make", action="store_true",
                        help="make a race from the JSON request on stdin (see make_from_request) and print its names")
    args = parser.parse_args(argv)
    if args.make:
        try:
            print(json.dumps(make_from_request(json.loads(sys.stdin.read() or "null"))))
        except (ValueError, OSError) as e:
            print(json.dumps({"error": str(e)}))
            return 1
        return 0
    if not args.folder:
        parser.error("give the race folder, or --make")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        final = run_race(args.folder)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"race": str(args.folder), "state": final}))
    return 0 if final != "failed" else 1


if __name__ == "__main__":
    sys.exit(main())
