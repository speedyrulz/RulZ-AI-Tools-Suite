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

from .families.acestep15.stage import ADAPTERS

log = logging.getLogger("rulzmusic")

RACE_FILE = "race.json"
STOP_FILE = "STOP"
VERSION = 1
TRAINER_ENV = "RULZ_RACE_TRAINER"
RUN_STATES = ("pending", "running", "done", "stopped", "failed")
TIMESTEP_MODES = ("reference", "logit_normal", "uniform")
MIN_VALUES, MAX_VALUES = 2, 4
TERMINATE_WAIT = 10.0  # seconds a child gets to end after terminate(), then kill()
KILL_WAIT = 5.0

RACE_SETTINGS: dict[str, dict[str, str]] = {
    "rank": {"label": "LoRA rank", "type": "int",
             "note": "Alpha follows the rank: it keeps the base alpha / rank ratio (rank 8 with alpha 16 becomes "
                     "rank 16 with alpha 32), so the LoRA's scale does not change with the rank."},
    "lr": {"label": "Learning rate", "type": "float", "note": "For example 5e-5, 1e-4, 2e-4."},
    "max_seconds": {"label": "Seconds per song", "type": "float",
                    "note": "The longest stretch of each song that training uses."},
    "timestep_mode": {"label": "Timestep mode", "type": "text",
                      "note": "One of reference, logit_normal, uniform."},
    "steps": {"label": "Steps", "type": "int", "note": "Each run trains for its own number of steps."},
    "adapter": {"label": "Adapter (LoRA or LoKr)", "type": "adapter",
                "note": "LoRA or LoKr; a LoKr usually needs another learning rate: give one with @, e.g. lokr@1e-3."},
}


# ---------------------------------------------------------------------------------------------------- values

def family_adapters(family: str = "acestep15") -> tuple[str, ...]:
    """Allowed adapters for a model family (`acestep15` or `stableaudio3`)."""
    fam = str(family or "acestep15").strip() or "acestep15"
    if fam == "acestep15":
        return ADAPTERS
    if fam == "stableaudio3":
        from .webui.runconfig import sa3_adapters

        return sa3_adapters()
    raise ValueError(f"Unknown family {fam!r}.")


def _validate_family_model(cfg: dict) -> None:
    import dataclasses

    from .families.acestep15.stage import TRAIN_VARIANTS, AceStepSettings
    from .webui.runconfig import FAMILIES, _validate_sa3_model

    family = str(cfg.get("family") or "acestep15").strip() or "acestep15"
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}: use one of {', '.join(FAMILIES)}.")
    model = cfg.get("model") or {}
    if family == "stableaudio3":
        _validate_sa3_model(model)
    else:
        fields = {f.name for f in dataclasses.fields(AceStepSettings)}
        settings = AceStepSettings(**{k: v for k, v in model.items() if k in fields})
        if settings.variant not in TRAIN_VARIANTS:
            raise ValueError(f"variant must be one of {', '.join(TRAIN_VARIANTS)}, not {settings.variant!r}")


def _parse_one(setting: str, raw: Any, family: str = "acestep15") -> Any:
    kind = RACE_SETTINGS[setting]["type"]
    label = RACE_SETTINGS[setting]["label"].lower()
    if kind == "adapter":
        adapters = family_adapters(family)
        if isinstance(raw, dict):
            unknown = set(raw) - {"adapter", "lr"}
            if unknown:
                raise ValueError(f"Unknown adapter race keys: {', '.join(sorted(unknown))}.")
            adapter = str(raw.get("adapter") or "").strip().lower()
            lr_raw = raw.get("lr")
            if adapter not in adapters:
                raise ValueError(f"{raw!r} is not an adapter: use {', '.join(adapters)}.")
            if lr_raw is None:
                return {"adapter": adapter, "lr": None}
            if isinstance(lr_raw, bool):
                raise ValueError(f"{lr_raw!r} is not a number (learning rate).")
            return {"adapter": adapter, "lr": _parse_one("lr", str(lr_raw), family=family)}
        text_raw = str(raw).strip()
        if "@" in text_raw:
            adapter_part, lr_part = text_raw.split("@", 1)
            adapter = adapter_part.strip().lower()
            if adapter not in adapters:
                raise ValueError(f"{raw!r} is not an adapter: use {', '.join(adapters)}.")
            if not lr_part.strip():
                raise ValueError(f"{raw!r} needs a learning rate after '@', e.g. {adapters[0]}@1e-4.")
            return {"adapter": adapter, "lr": _parse_one("lr", lr_part.strip(), family=family)}
        adapter = text_raw.lower()
        if adapter not in adapters:
            raise ValueError(f"{raw!r} is not an adapter: use {', '.join(adapters)}.")
        return {"adapter": adapter, "lr": None}
    if kind == "text":
        value = raw.strip().lower()
        if value not in TIMESTEP_MODES:
            raise ValueError(f"{raw!r} is not a timestep mode: use {', '.join(TIMESTEP_MODES)}.")
        return value
    try:
        number = float(raw)
    except ValueError:
        raise ValueError(f"{raw!r} is not a number ({label}).") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{raw!r} is not a usable number ({label}).")
    if kind == "int":
        if number != int(number):
            raise ValueError(f"{raw!r} is not a whole number ({label}).")
        number = int(number)
    if number <= 0:
        raise ValueError(f"{label.capitalize()} must be above 0, not {raw!r}.")
    return number


def parse_values(setting: str, text: str, family: str = "acestep15") -> list:
    """2 to 4 distinct values of `setting` from comma (or semicolon, or line) separated text. A ValueError says what
    is wrong in plain words."""
    if setting not in RACE_SETTINGS:
        raise ValueError(f"Unknown race setting {setting!r}: use one of {', '.join(RACE_SETTINGS)}.")
    parts = [p.strip() for p in str(text or "").replace(";", ",").replace("\n", ",").split(",")]
    parts = [p for p in parts if p]
    values: list = []
    for raw in parts:
        value = _parse_one(setting, raw, family=family)
        if value in values:
            raise ValueError(f"The value {raw!r} is listed twice: a race needs {MIN_VALUES} to {MAX_VALUES} "
                             "different values.")
        values.append(value)
    if not MIN_VALUES <= len(values) <= MAX_VALUES:
        raise ValueError(f"A race needs {MIN_VALUES} to {MAX_VALUES} values, comma separated; got {len(values)}.")
    return values


def apply_setting(config: dict, setting: str, value: Any) -> dict:
    """A copy of the run config with `setting` set to `value` (for `rank`, alpha keeps its ratio to the rank)."""
    cfg = copy.deepcopy(config)
    family = str(cfg.get("family") or "acestep15")
    model = cfg.setdefault("model", {})
    train = cfg.setdefault("train", {})
    if setting == "rank":
        old_rank, old_alpha = model.get("rank"), model.get("alpha")
        model["rank"] = int(value)
        if old_rank and old_alpha is not None:
            alpha = float(old_alpha) / float(old_rank) * int(value)
            model["alpha"] = int(alpha) if alpha == int(alpha) else alpha
    elif setting == "max_seconds":
        model["max_seconds"] = float(value)
    elif setting == "lr":
        train["lr"] = float(value)
    elif setting == "timestep_mode":
        train["timestep_mode"] = str(value)
    elif setting == "steps":
        train["steps"] = int(value)
    elif setting == "adapter":
        item = _parse_one("adapter", value, family=family)
        model["adapter"] = str(item["adapter"])
        if item.get("lr") is not None:
            train["lr"] = float(item["lr"])
    else:
        raise ValueError(f"Unknown race setting {setting!r}.")
    _validate_family_model(cfg)
    return cfg


def _value_text(value: Any) -> str:
    if isinstance(value, dict):
        adapter = str(value.get("adapter") or "")
        lr = value.get("lr")
        return f"{adapter}-{_value_text(lr)}" if lr is not None else adapter
    text = value if isinstance(value, str) else format(value, "g")
    return text.replace(".", "p").replace("+", "")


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
    _atomic_write(Path(folder) / RACE_FILE, json.dumps(race, indent=2, ensure_ascii=False).encode("utf-8"))


def _run_names(output_root: Path, race_name: str, setting: str, values: list) -> list[str]:
    from .webui.jobs import job_taken, safe_job_name

    names: list[str] = []
    for value in values:
        # the setting and value (an adapter's learning rate included) are what tell the runs apart: when the name
        # is too long, the race name is shortened, never the value
        tail = safe_job_name(f"-{setting}-{_value_text(value)}".lstrip("-"))
        base = safe_job_name(f"{race_name[:max(1, 63 - len(tail))].rstrip('-_.')}-{tail}")
        name, n = base, 1
        while name in names or name == race_name:
            n += 1
            suffix = f"-{n}"
            name = base[:64 - len(suffix)] + suffix
        if job_taken(output_root, name):
            raise ValueError(f"The run folder {output_root / name} is already in use. Use another race name.")
        names.append(name)
    return names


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
    family = str(base_config.get("family") or "acestep15")
    parsed: list = []
    for v in values:
        value = _parse_one(setting, v if isinstance(v, dict) else str(v), family=family)
        if value in parsed:
            raise ValueError(f"The value {v!r} is listed twice.")
        apply_setting(base_config, setting, value)
        parsed.append(value)
    if not MIN_VALUES <= len(parsed) <= MAX_VALUES:
        raise ValueError(f"A race needs {MIN_VALUES} to {MAX_VALUES} values; got {len(parsed)}.")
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
    for run_name, value in zip(names, parsed):
        run_dir = root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = apply_setting(base, setting, value)
        cfg["name"] = run_name
        cfg["output_dir"] = str(run_dir)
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
    from .webui.jobs import LOG_FILE, _create_time, _popen, read_status, request_stop
    from .webui.settings import package_root

    folder = Path(folder)
    race = read_race(folder)
    if race is None:
        raise ValueError(f"{folder} holds no race.json")
    build = _command_builder(command)
    cwd = cwd or package_root()
    runs = race["runs"]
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rulzmusic.race", description=__doc__.split("\n")[0])
    parser.add_argument("folder", help="the race folder (holds race.json)")
    args = parser.parse_args(argv)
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
