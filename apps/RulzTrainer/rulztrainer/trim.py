"""Keep newest N: trim the step checkpoints of a FINISHED run's job folder.

keep_checkpoints (trainer.prune_checkpoints) deletes old checkpoints while a run trains. This is the same idea for a run
that has finished: the step checkpoints beyond the newest N are MOVED (not deleted) into a subfolder of the job folder,
`_trimmed_<YYYYmmdd-HHMMSS>/`, because Linux, Docker and vast.ai have no Recycle Bin. The user deletes that folder to
free the space. It follows the `<job>_replaced_<time>` idea.

The files that count as step checkpoints come from ckptnames.parse (the one parser pruning, resume and the check run
use): <prefix>_<6-digit step>[_r<rank>][_high_noise|_low_noise]. A race configuration's own set (a different prefix)
is counted on its own, so each set keeps its newest N. Never moved: the final file, the best files (<prefix>_best,
_best_face, _best_body, _holdout_best: they are never numbered; the LoRAs saved at a timestep switch,
<job>_switch<n>_<type>_<step>, end in six digits but are kind "switch"), state folders, subfolders (an earlier trim's
included) and every file that is not a step checkpoint. A job that is running or waiting in the queue is refused.
"""
from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import ckptnames

TRIM_PREFIX = "_trimmed_"


@dataclass
class TrimPlan:
    job_dir: Path
    keep: int
    refused: str = ""  # why nothing may be moved (a running or queued job, a missing folder, a bad number)
    kept_steps: dict[str, list[int]] = field(default_factory=dict)  # {prefix: the steps kept}
    move: list[Path] = field(default_factory=list)  # the files that would be / were moved
    bytes: int = 0  # their size together
    target: Path | None = None  # the folder they go to (set when something moves)
    moved: bool = False  # True once execute ran

    @property
    def count(self) -> int:
        return len(self.move)

    @property
    def gb(self) -> float:
        return self.bytes / 1e9

    def summary(self) -> str:
        if self.refused:
            return self.refused
        if not self.move:
            return f"Nothing to move: no more than {self.keep} step checkpoint(s) in each set."
        verb = "Moved" if self.moved else "Will move"
        return f"{verb} {self.count} file(s), {self.gb:.2f} GB, to {self.target.name if self.target else TRIM_PREFIX + '...'}/"


def _size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


def _busy(job: str, busy) -> bool:
    from . import runplan

    return runplan.name_in(job, busy or ())


def trim_checkpoints(job_dir, keep: int, busy=(), dry_run: bool = True, now: float | None = None) -> TrimPlan:
    """The plan to keep the newest `keep` step checkpoints of each file set in `job_dir`, and, when dry_run is False,
    carry it out (the files are moved into <job_dir>/_trimmed_<time>/). busy: the job names running or waiting
    (webui.busy_job_names); the job's folder name in it refuses the trim. Moves nothing in a dry run."""
    job_dir = Path(job_dir)
    plan = TrimPlan(job_dir, int(keep))
    if plan.keep < 1:
        plan.refused = "Keep at least 1 checkpoint."
        return plan
    if not job_dir.is_dir():
        plan.refused = f"The job folder {job_dir} is not there."
        return plan
    if _busy(job_dir.name, busy):
        plan.refused = f"{job_dir.name} is running or waiting in the queue: trim it when it has finished."
        return plan
    by_prefix: dict[str, dict[int, list[Path]]] = {}
    for p in job_dir.iterdir():
        if not p.is_file():
            continue  # state folders, an earlier _trimmed_ folder, reports
        c = ckptnames.parse(p.name, job=job_dir.name)  # (the switch files, _switch<n>_, never move)
        if c is None or c.kind != "step" or c.step is None:
            continue  # the final file, the best files and everything else stay
        if c.stem == job_dir.name:
            continue  # the final file of a job whose own name ends in _<6 digits> (e.g. portrait_000001)
        prefix = c.stem[: c.stem.rfind("_%06d" % c.step)]
        by_prefix.setdefault(prefix, {}).setdefault(c.step, []).append(p)
    for prefix, steps in sorted(by_prefix.items()):
        order = sorted(steps)
        plan.kept_steps[prefix] = order[len(order) - plan.keep:] if len(order) > plan.keep else order
        for step in order[: max(0, len(order) - plan.keep)]:
            plan.move.extend(sorted(steps[step]))
    plan.move.sort()
    plan.bytes = sum(_size(p) for p in plan.move)
    if plan.move:
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
        target, n = job_dir / f"{TRIM_PREFIX}{stamp}", 1
        while target.exists():  # a second trim in the same second
            n += 1
            target = job_dir / f"{TRIM_PREFIX}{stamp}-{n}"
        plan.target = target
    if not dry_run and plan.move:
        target = plan.target
        target.mkdir(parents=True)
        moved = []
        for p in plan.move:
            try:
                shutil.move(str(p), str(target / p.name))
                moved.append(p)
            except OSError as e:
                plan.refused = f"Stopped after {len(moved)} file(s): could not move {p.name} ({e}). Nothing was deleted."
                break
        plan.move = moved
        plan.bytes = sum(_size(target / p.name) for p in moved)
        plan.moved = True
    return plan
