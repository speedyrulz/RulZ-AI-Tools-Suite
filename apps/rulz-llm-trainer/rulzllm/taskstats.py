"""What a Task scores comparison can honestly say: which tasks the run was trained on, and whether the adapter's
difference is more than chance.

    training = training_tasks(job_dir)          # never raises; reading the data files again can take minutes
    result = assess(doc["pairs"]["tasks"], training)
    for line in report_lines(result): print(line)

Everything is worked out when it is shown, from the pairs a comparison file already keeps, so older files get it too.
This module sits outside rulzllm/data/, whose code is hashed into the data cache key, and writes nothing.

The test is an exact two-sided paired sign-flip test with the task as the unit (tries of one task are not independent):
d is a task's number of paired tries solved with the adapter minus the number solved without it, and p is the share of
all sign assignments of the d's whose |sum| is at least the observed one. It is counted in whole numbers, so a p right
at the threshold cannot be pushed across it by rounding.

When m variants are compared with the same base run, one of them passes by luck more often, so each needs p < 0.05 / m
(Bonferroni): `assess(..., m)`, with `compared(variants)` for m.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

from .suite import SCORED

SIGNIFICANCE = 20  # a verdict needs p < 1 / SIGNIFICANCE = 0.05, divided by the number of variants compared
MIN_DIFFERING = 6  # the smallest p of n differing tasks is 2 / 2**n: below 0.05 from 6 tasks on
BETTER, WORSE, CLOSE = "better", "worse", "too close to tell"
GROUPS = (("never", "Never in the data"), ("held_out", "Held out (used to follow the run)"), ("trained", "Trained on"))
_OUTCOMES = {"both": (True, True), "neither": (False, False), "adapter_only": (False, True),
             "base_only": (True, False)}  # outcome -> (solved by base, solved with the adapter)


@dataclass(frozen=True)
class TrainingTasks:
    """The task ids a run trained on and held out, and where that was read from."""
    source: str                          # cache | sources | unknown
    train: frozenset[str] = frozenset()
    held_out: frozenset[str] = frozenset()
    untagged: int = 0                    # training samples (or rows) without a task id: they cannot be checked
    reason: str = ""                     # why source is unknown
    doubt: str = ""                      # why an id that is not listed may still have been trained on
    earlier_untagged: bool = False       # start.run: an earlier run trained rows without a task id

    @property
    def known(self) -> bool:
        return self.source != "unknown"

    @property
    def approximate(self) -> bool:
        """Read from the data files as they are now: the split is unknown, so every id counts as trained."""
        return self.source == "sources"


# ------------------------------------------------------------------------------------------------ the training ids
class _Unknown(Exception):
    def __init__(self, reason: str, keep: bool = True) -> None:
        super().__init__(reason)
        self.keep = keep  # False: cheap to find out again, and putting a file back would change the answer


_results: dict[str, tuple[tuple, TrainingTasks]] = {}  # run folder -> (what it was read from, result)
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _read_json(path: Path) -> dict | None:
    for attempt in range(8):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except PermissionError:  # on Windows a file is briefly locked while it is replaced
            if attempt == 7:
                return None
            time.sleep(0.01)
            continue
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None
    return None


def _run_fingerprint(job: Path) -> str | None:
    """status.json data.fingerprint, else the newest checkpoint's data_fingerprint."""
    data = (_read_json(job / "status.json") or {}).get("data")
    if isinstance(data, dict) and isinstance(data.get("fingerprint"), str):
        return data["fingerprint"]
    steps = []
    try:
        for p in (job / "checkpoints").iterdir():
            m = re.fullmatch(r"step-(\d+)", p.name)
            if m and (p / "trainer_state.json").is_file():
                steps.append((int(m.group(1)), p))
    except OSError:
        return None
    for _step, folder in sorted(steps, reverse=True)[:1]:
        fp = (_read_json(folder / "trainer_state.json") or {}).get("data_fingerprint")
        if isinstance(fp, str):
            return fp
    return None


def _signature(job: Path, fingerprint: str | None) -> tuple:
    stamps = []
    for p in [job / "config.yaml", job / "start" / "start.json", job / "start" / "history.json",
              *sorted((job / "data_cache").glob("*.json"))]:
        try:
            stamps.append((p.name, p.stat().st_mtime_ns))
        except OSError:
            continue
    return (fingerprint, tuple(stamps))


def _from_cache(job: Path, fingerprint: str) -> tuple[TrainingTasks, bool] | None:
    """(the ids in the data cache entry that holds exactly the run's data (its fingerprint), whether it may lack some),
    else None. Only a source read as `re` keeps its task ids, so one that auto-detection took for plain chat has rows
    without them although the file names them. Only the JSON half of the entry is read: the token arrays stay on disk."""
    from .data import cache
    from .data.cutting import LATER_PART

    for path in (job / "data_cache").glob("*.json"):
        try:
            doc = _read_json(path) or {}
            payload = doc.get("payload")
            if (doc.get("format") != cache.CACHE_FORMAT or not isinstance(payload, dict)
                    or payload.get("fingerprint") != fingerprint or doc.get("sha256") != cache._sha256_json(payload)):
                continue
            train, held, untagged, partial = set(), set(), 0, False
            for row in payload["samples"]:
                task_id, split = row[3], row[6]
                if task_id is None:
                    untagged += split == "train" and row[5] != LATER_PART  # (a session counts once)
                    partial = partial or row[2] not in ("re", "text")
                elif split == "held_out":
                    held.add(str(task_id))
                else:
                    train.add(str(task_id))
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        return TrainingTasks("cache", frozenset(train), frozenset(held - train), untagged), partial
    return None


def _from_sources(job: Path, *, skip_re: bool = False) -> TrainingTasks:
    """meta.task of every row of the config's data sources, read line by line (an export is hundreds of MB). Every row
    is looked at, also of a source that `kind: auto` took for plain chat. `skip_re`: leave out the sources read as
    `re`, whose ids the data cache has. A file written after the run started may be another export under the same name:
    then an id that is not in it proves nothing (`doubt`)."""
    import yaml

    from .data import formats

    try:
        cfg = yaml.safe_load((job / "config.yaml").read_text(encoding="utf-8-sig"))
        sources = [s if isinstance(s, dict) else {"path": s} for s in cfg["data"]["sources"]]
        entries = [(Path(str(s["path"])), str(s.get("kind") or "auto")) for s in sources]
        detect = str(cfg["data"].get("detect") or "head")
        started = (job / "config.yaml").stat().st_mtime  # written when the run (or its last resume) starts
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        raise _Unknown("the run's config.yaml does not give its data files", keep=False) from None
    if not entries:
        raise _Unknown("the run's config.yaml lists no data files", keep=False)
    for path, _kind in entries:  # all there, before minutes go into the first: part of the data proves nothing
        if not path.exists():
            raise _Unknown(f"the data file {path} is gone", keep=False)
    train: set[str] = set()
    untagged, doubt = 0, ""
    for path, kind in entries:
        resolved, file = formats.resolve(path, kind, detect)
        if resolved == "text" or (skip_re and resolved == "re"):
            continue
        if file.stat().st_mtime > started:
            doubt = f"the data file {file.name} was changed after the run started"
        for _index, obj, _error in formats.iter_json_rows(file):
            if not isinstance(obj, dict):
                continue
            meta = obj.get("meta")
            task = meta.get("task") if isinstance(meta, dict) else None
            if task in (None, ""):
                untagged += 1
            else:
                train.add(str(task))
    return TrainingTasks("sources", frozenset(train), untagged=untagged, doubt=doubt)


def _earlier(job: Path) -> TrainingTasks:
    """What the runs before this one trained and held out, for a run that continues from an earlier one (start.run):
    its data need not hold their tasks any more. Nothing for any other run."""
    import yaml

    from . import starting

    try:
        cfg = yaml.safe_load((job / "config.yaml").read_text(encoding="utf-8-sig"))
        continues = bool((cfg.get("start") or {}).get("run"))
    except (OSError, ValueError, AttributeError, yaml.YAMLError):  # (then its folder says it)
        continues = (job / starting.FOLDER / starting.INFO).is_file()
    if not continues:
        return TrainingTasks("cache")
    doubt = "the run continues from an earlier one whose training data is not known"
    try:
        h = starting.read(job).history
    except starting.StartRefused:
        return TrainingTasks("cache", doubt=doubt)
    return TrainingTasks("cache", *(frozenset(map(str, h.sides[s]["task"])) for s in ("trained", "held_out")),
                         doubt=doubt if h.unknown else "", earlier_untagged=any(r.get("no_task") for r in h.runs))


def _find(job: Path, fingerprint: str | None) -> TrainingTasks:
    if not job.is_dir():
        raise _Unknown("the run folder is gone", keep=False)
    own, before = _own(job, fingerprint), _earlier(job)
    train = own.train | before.train
    held = (own.held_out | before.held_out) - train
    if not (train or held):
        raise _Unknown("the training data carries no task ids")
    return replace(own, train=train, held_out=held, doubt=own.doubt or before.doubt,
                   earlier_untagged=before.earlier_untagged)


def _own(job: Path, fingerprint: str | None) -> TrainingTasks:
    """The tasks in the run's own data (without a single id when its rows name none)."""
    cached = _from_cache(job, fingerprint) if fingerprint else None
    if cached is not None and (cached[0].train or cached[0].held_out):
        found, partial = cached
        if not partial:
            return found
        try:
            more = _from_sources(job, skip_re=True)
        except (_Unknown, OSError, ValueError) as e:
            return replace(found, doubt=f"part of the training data carries no task ids and {e}")
        return replace(found, train=found.train | (more.train - found.held_out), doubt=more.doubt)
    # No matching cache, or one without a single id (auto-detection can miss them): the data files may still say
    return _from_sources(job)


def training_tasks(job_dir: str | Path) -> TrainingTasks:
    """The task ids the run in `job_dir` trained on and held out: from its data cache, else (approximate) from its
    data files, else unknown with a reason. Of a run that continues from an earlier one, with those of all runs before
    it: a task any of them trained is trained. Never raises and writes nothing. Kept per run, and only one caller at a
    time reads a run's data; it can take minutes, so call it off the UI's event loop."""
    try:
        job = Path(job_dir)
        key = str(job.resolve())
        with _locks_guard:
            lock = _locks.setdefault(key, threading.Lock())
        with lock:
            fingerprint = _run_fingerprint(job)
            signature = _signature(job, fingerprint)
            hit = _results.get(key)
            if hit is not None and hit[0] == signature:
                return hit[1]
            try:
                result = _find(job, fingerprint)
            except _Unknown as e:
                result = TrainingTasks("unknown", reason=str(e))
                if not e.keep:
                    return result
            _results[key] = (signature, result)
            return result
    except Exception as e:  # noqa: BLE001  (a page and the end of a run call this: an answer, never a traceback)
        return TrainingTasks("unknown", reason=f"the data could not be read ({type(e).__name__}: {e})")


# ------------------------------------------------------------------------------------------------ the test
def sign_flip_counts(differences: list[int]) -> tuple[int, int]:
    """(sign assignments with |sum of +-d| >= |sum of d|, all sign assignments) over the non-zero differences. Exact:
    the assignments are counted by the sum of the |d| they make positive, one difference at a time."""
    sizes = [abs(int(d)) for d in differences if d]
    total = sum(sizes)
    ways = [1] + [0] * total  # ways[k]: assignments whose positive sizes add up to k; their signed sum is 2k - total
    reach = 0
    for size in sizes:
        for k in range(reach, -1, -1):
            ways[k + size] += ways[k]
        reach += size
    observed = abs(sum(int(d) for d in differences))
    return sum(n for k, n in enumerate(ways) if abs(2 * k - total) >= observed), 2 ** len(sizes)


def compared(variants: object) -> int:
    """m for `assess`: the variants of a finished file that have a comparable result (at least 1)."""
    return max(1, sum(isinstance(v, dict) and v.get("comparable") is True for v in variants or []))


def min_differing(m: int = 1) -> int:
    """The fewest tasks that must differ for any verdict: the smallest n with 2 / 2**n < 1 / (SIGNIFICANCE * m)."""
    n = 1
    while 2 ** n <= 2 * SIGNIFICANCE * m:
        n += 1
    return n


def _verdict(differences: list[int], m: int = 1) -> dict:
    """`word` (better | worse | too close to tell), `p`, and the tasks the adapter won, lost and tied."""
    hits, assignments = sign_flip_counts(differences)
    total = sum(differences)
    word = CLOSE if total == 0 or hits * SIGNIFICANCE * m >= assignments else (BETTER if total > 0 else WORSE)
    return {"word": word, "p": hits / assignments, "tasks": len(differences),
            "wins": sum(d > 0 for d in differences), "losses": sum(d < 0 for d in differences),
            "ties": sum(d == 0 for d in differences)}


def _solved(row: dict) -> tuple[bool | None, bool | None]:
    """Whether one try was solved by the base and with the adapter; None where that arm has no score."""
    if "base" in row or "adapter" in row:
        return tuple(row.get(arm) == "solved" if row.get(arm) in SCORED else None for arm in ("base", "adapter"))
    return _OUTCOMES.get(row.get("outcome"), (None, None))


def assess(pairs: object, training: TrainingTasks, m: int = 1) -> dict | None:
    """The groups and the verdict of a comparison's `pairs.tasks` rows; None when no try in them has a score.

    `m`: how many variants were judged against this base run together; the threshold is 0.05 / m.
    `{scored_tasks, trained_tasks, groups, verdict, basis, basis_count, training, compared}`: `groups` (None when the
    training ids are unknown) holds per group `{key, label, tasks, base: [solved, scored], adapter: [solved, scored]}`;
    `verdict` is judged on the tasks never in the data (`basis` "never"), or on all tasks (`basis` "all") when there is
    no such task or it cannot be told which they are."""
    tasks: dict[str, dict] = {}
    for row in pairs if isinstance(pairs, list) else []:
        if not isinstance(row, dict):
            continue
        base, adapter = _solved(row)
        if base is None and adapter is None:
            continue
        task = tasks.setdefault(str(row.get("taskId")), {"base": [0, 0], "adapter": [0, 0], "d": None})
        for arm, solved in (("base", base), ("adapter", adapter)):
            if solved is not None:
                task[arm][0] += solved
                task[arm][1] += 1
        if base is not None and adapter is not None:
            task["d"] = (task["d"] or 0) + int(adapter) - int(base)
    if not tasks:
        return None

    def group_of(task_id: str) -> str:
        return "trained" if task_id in training.train else "held_out" if task_id in training.held_out else "never"

    groups, basis, judged = None, "all", list(tasks)
    if training.known:
        members = {key: [t for t in tasks if group_of(t) == key] for key, _label in GROUPS}
        groups = [{"key": key, "label": label, "tasks": len(members[key]),
                   **{arm: [sum(tasks[t][arm][i] for t in members[key]) for i in (0, 1)]
                      for arm in ("base", "adapter")}}
                  for key, label in GROUPS]
        if training.doubt:
            next(g for g in groups if g["key"] == "never")["label"] = "Not found in the data"
        elif members["never"]:
            basis, judged = "never", members["never"]
    return {"scored_tasks": len(tasks),
            "trained_tasks": sum(t in training.train for t in tasks) if training.known else 0,
            "groups": groups, "basis": basis, "basis_count": len(judged),
            "verdict": _verdict([tasks[t]["d"] for t in judged if tasks[t]["d"] is not None], m), "training": training,
            "compared": m}


# ------------------------------------------------------------------------------------------------ in words
def warning_line(result: dict) -> str | None:
    n = result["trained_tasks"]
    return f"{n} of {result['scored_tasks']} tasks were in this run's training data." if n else None


def verdict_line(result: dict) -> str:
    v = result["verdict"]
    word = v["word"] if v["word"] == CLOSE else f"{v['word']} with the adapter"
    if not v["tasks"]:
        return f"Verdict: {word} (no task has a try scored in both runs)."
    p = "p < 0.001" if v["p"] < 0.001 else f"p = {v['p']:.3f}"
    return (f"Verdict: {word}. Of {v['tasks']} tasks, {v['wins']} did better with the adapter, {v['losses']} worse and "
            f"{v['ties']} the same ({p}).")


def stricter_line(m: int) -> str | None:
    if m < 2:
        return None
    return (f"The bar is stricter because {m} variants were compared: a verdict needs p below 0.05 / {m} = "
            f"{1 / (SIGNIFICANCE * m):.3g}.")


def note_lines(result: dict) -> list[str]:
    """What the verdict rests on, and what limits it."""
    training: TrainingTasks = result["training"]
    out = []
    if result["basis"] == "never":
        out.append("Judged on the tasks never in the data.")
    elif not training.known:
        out.append(f"Judged on all scored tasks: which tasks the run was trained on could not be checked, because "
                   f"{training.reason}.")
    elif training.doubt:
        out.append(f"Judged on all scored tasks: a task that was not found may still have been trained on, because "
                   f"{training.doubt}.")
    else:
        out.append("Judged on all scored tasks, because every one of them was in the run's data: this says little about "
                   "how the adapter does on new tasks.")
    if training.approximate:
        out.append("Approximate: the task ids were read from the data files as they are now, so held-out tasks count "
                   "as trained.")
    if training.known and training.untagged:
        what = "rows of the data files" if training.approximate else "training samples"
        out.append(f"{training.untagged} {what} carry no task id and could not be checked.")
    if training.known and training.earlier_untagged:
        out.append("An earlier run this one continues from also trained rows without a task id, which could not be "
                   "checked.")
    m = result.get("compared", 1)
    if stricter := stricter_line(m):
        out.append(stricter)
    if result["verdict"]["word"] == CLOSE:
        out.append(f"A verdict needs at least {min_differing(m)} tasks that differ between the two runs.")
    return out


def report_lines(result: dict) -> list[str]:
    """The same as the page shows, as text for the command line."""
    out = [w] if (w := warning_line(result)) else []
    for g in result["groups"] or []:
        if g["tasks"]:
            out.append(f"{g['label']} ({g['tasks']} tasks): base {g['base'][0]} of {g['base'][1]} solved, with the "
                       f"adapter {g['adapter'][0]} of {g['adapter'][1]}.")
    return out + [verdict_line(result)] + note_lines(result)
