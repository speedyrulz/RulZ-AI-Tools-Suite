"""LoRA checkpoint file names, one parser for every place that reads them (pruning, the status's saved list, best and
held-out saves, the final save, resume's best scores, the check run, the vast.ai agent).

A checkpoint is one file, or one file per expert for a model with two experts (Wan 2.2 A14B):

    <stem>.safetensors                    a single file (every other family)
    <stem>_high_noise.safetensors         the high-noise expert's LoRA
    <stem>_low_noise.safetensors          the low-noise expert's LoRA (a one-expert run saves only its own)

where <stem> is what a single file would be called: <job><tag>_<6-digit step>[_r<rank>] (a step checkpoint; a
fine-tune's extra ranks carry _r<rank>), <job><tag> (the final save), <job><tag>_best, _best_face, _best_body,
<job>_holdout_best, and <job>_switch<1|2>_<timestep type that finished>_<6-digit step> (the LoRA saved at a timestep
switch of Keel's lookahead: kind "switch", its step the one it was saved at; a name that ends in six digits like a step
checkpoint, so the parser reads the _switch<n>_ part first, and never prunes or trims these files). The expert files of
one stem are one checkpoint: pruning deletes them together, and a stem is complete when every expert the run trains has
its file."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUFFIX = ".safetensors"
EXPERT_SUFFIXES = {"high": "_high_noise", "low": "_low_noise"}
EXPERTS = tuple(EXPERT_SUFFIXES)
_EXPERT_RE = re.compile(r"_(high|low)_noise$")
_STEP_RE = re.compile(r"_(\d{6})(?:_r(\d+))?$")
_BEST_RE = re.compile(r"_(holdout_best|best_face|best_body|best)$")
_SWITCH_BODY = r"_switch([12])_([A-Za-z0-9_.+-]+?)_(\d{6})"
_SWITCH_RE = re.compile(_SWITCH_BODY + r"$")  # (the timestep type is the sampling's name: letters, digits and _)
_NAME_SAFE = re.compile(r"[^A-Za-z0-9_.+-]")


@dataclass(frozen=True)
class CheckpointFile:
    path: Path
    stem: str  # the name a single file would have, without .safetensors and the expert suffix
    expert: str | None  # "high" / "low" for an expert's file, None for a single file
    kind: str  # step | final | best | best_face | best_body | holdout_best | switch | other (no prefix: final = other)
    step: int | None = None  # a step checkpoint's step (a switch file's: the step it was saved at)
    rank: int | None = None  # a fine-tune's extra rank (_r<rank>)
    switch: int | None = None  # a switch file's number: 1 (the 1st timestep switch) or 2
    finished: str | None = None  # a switch file's timestep type that finished


def switch_name(job: str, n: int, finished: str, step: int) -> str:
    """The file a timestep switch's LoRA is saved as: <job>_switch<n>_<the type that finished>_<6-digit step>.safetensors
    (a type name with an odd character loses it)."""
    return f"{job}_switch{int(n)}_{_NAME_SAFE.sub('', str(finished)) or 'type'}_{int(step):06d}{SUFFIX}"


def _switch_part(stem: str, job: str | None = None) -> re.Match | None:
    """The _switch<n>_<type>_<step> end of a stem, or None. With the job's name (a stem that starts with it) only what
    follows the name is read, so a job called "x_switch1_y" keeps its own step checkpoints (x_switch1_y_000200)."""
    return _SWITCH_RE.search(stem[len(job):] if job and stem.startswith(job) else stem)


def split_expert(stem: str) -> tuple[str, str | None]:
    """(the stem without its expert suffix, "high" / "low" / None)."""
    m = _EXPERT_RE.search(stem)
    if not m:
        return stem, None
    return stem[: m.start()], m.group(1)


def expert_file(path, expert: str) -> Path:
    """The expert's file of a checkpoint named as a single file: job_000200.safetensors -> job_000200_high_noise..."""
    p = Path(path)
    stem = p.name[: -len(SUFFIX)] if p.name.endswith(SUFFIX) else p.name
    return p.with_name(f"{stem}{EXPERT_SUFFIXES[expert]}{SUFFIX}")


def checkpoint_files(path, experts=None) -> list[Path]:
    """The files a checkpoint named as a single file is saved as: [path] (experts None or empty), else one per expert
    in `experts` order."""
    if not experts:
        return [Path(path)]
    return [expert_file(path, e) for e in experts]


def parse(name, prefix: str | None = None, job: str | None = None) -> CheckpointFile | None:
    """A LoRA file name (or path) read as a checkpoint; None for a file that is not a .safetensors. prefix: the job
    name with its tag (<job><tag>): the stem must start with it, and the stem that is the prefix alone is the final
    save; without a prefix the kind is read from the end of the name (a final save is then "other"). job (without a
    prefix): the job's name, so that a job called "x_switch1_y" is not read as having switch files."""
    p = Path(str(name))
    if not p.name.endswith(SUFFIX):
        return None
    stem, expert = split_expert(p.name[: -len(SUFFIX)])
    if prefix is not None:
        if not stem.startswith(prefix):
            return None
        rest = stem[len(prefix):]
        if rest == "":
            return CheckpointFile(p, stem, expert, "final")
        m = re.fullmatch(r"_(\d{6})(?:_r(\d+))?", rest)
        if m:
            return CheckpointFile(p, stem, expert, "step", int(m.group(1)), int(m.group(2)) if m.group(2) else None)
        m = re.fullmatch(r"_(holdout_best|best_face|best_body|best)", rest)
        if m:
            return CheckpointFile(p, stem, expert, m.group(1))
        m = re.fullmatch(_SWITCH_BODY, rest)
        if m:
            return CheckpointFile(p, stem, expert, "switch", int(m.group(3)), None, int(m.group(1)), m.group(2))
        return CheckpointFile(p, stem, expert, "other")
    m = _switch_part(stem, job)
    if m:  # (before the step: a switch file ends in six digits as a step checkpoint does)
        return CheckpointFile(p, stem, expert, "switch", int(m.group(3)), None, int(m.group(1)), m.group(2))
    m = _STEP_RE.search(stem)
    if m:
        return CheckpointFile(p, stem, expert, "step", int(m.group(1)), int(m.group(2)) if m.group(2) else None)
    m = _BEST_RE.search(stem)
    if m:
        return CheckpointFile(p, stem, expert, m.group(1))
    return CheckpointFile(p, stem, expert, "other")


def step_of(name, prefix: str) -> int | None:
    """The step of a step checkpoint of `prefix` (<prefix>_<6 digits>[_r<rank>][_high_noise|_low_noise]), else None."""
    c = parse(name, prefix)
    return c.step if c is not None and c.kind == "step" else None


def step_checkpoints(folder, prefix: str) -> dict[int, list[Path]]:
    """{step: its files} of `prefix`'s step checkpoints in a folder: an expert pair and a fine-tune's extra ranks are
    one checkpoint."""
    out: dict[int, list[Path]] = {}
    try:
        entries = list(Path(folder).iterdir())
    except OSError:
        return out
    for p in entries:
        step = step_of(p.name, prefix)
        if step is not None:
            out.setdefault(step, []).append(p)
    return out


def group(paths) -> dict[str, dict]:
    """{stem: {expert or None: path}}: the files of each checkpoint together (single files under None)."""
    out: dict[str, dict] = {}
    for path in paths:
        c = parse(path)
        if c is not None:
            out.setdefault(str(Path(path).with_name(c.stem)), {})[c.expert] = Path(path)
    return out


def existing(path) -> list[Path]:
    """The files on disk of a checkpoint named as a single file: [path] when it is there, else its expert files that
    are (high first), else []."""
    p = Path(path)
    if p.is_file():
        return [p]
    return [f for f in (expert_file(p, e) for e in EXPERTS) if f.is_file()]


def first_existing(path) -> Path | None:
    """One file of a checkpoint named as a single file (to read its metadata: an expert pair's files carry the same
    step and scores), None when none is on disk."""
    found = existing(path)
    return found[0] if found else None


PAIR_ID_KEY, PAIR_STEP_KEY = "rz_pair_id", "rz_pair_step"  # the metadata one save stamps on every file of a pair


def _metadata(path) -> dict | None:
    try:
        from safetensors import safe_open

        with safe_open(str(path), "pt") as f:
            return f.metadata() or {}
    except Exception:  # noqa: BLE001  (unreadable: a torn or foreign file)
        return None


def pair_problem(files) -> str | None:
    """Why an expert pair's files are not one checkpoint (None: they are): each must carry the same rz_pair_id and
    rz_pair_step, the stamps one save writes on all of them. A crash between two saves (a best checkpoint written
    again) could otherwise leave one expert's file of one step beside the other's of another."""
    files = [Path(f) for f in files]
    if len(files) < 2:
        return None
    stamps = []
    for f in files:
        meta = _metadata(f)
        if meta is None:
            return f"{f.name} cannot be read"
        if not meta.get(PAIR_ID_KEY):
            return f"{f.name} carries no pair stamp ({PAIR_ID_KEY})"
        stamps.append((meta.get(PAIR_ID_KEY), meta.get(PAIR_STEP_KEY)))
    if len(set(stamps)) > 1:
        return ("the files are from different saves (" + ", ".join(
            f"{f.name}: step {s[1]}" for f, s in zip(files, stamps)) + ")")
    return None


def complete(path, experts=None) -> bool:
    """Is the checkpoint named as a single file saved whole: the file itself (experts None), or every expert's file in
    `experts`, stamped as one save (pair_problem)? With experts None an expert pair counts too when both of its files
    are there and match."""
    if not experts:
        p = Path(path)
        if p.is_file():
            return True
        files = [expert_file(p, e) for e in EXPERTS]
    else:
        files = [expert_file(path, e) for e in experts]
    return all(f.is_file() for f in files) and pair_problem(files) is None


def checkpoint_metadata(path, experts=None) -> dict | None:
    """The metadata of a checkpoint named as a single file (the best-score reader's). experts None (every other
    family): the single file's own, None when it is not there. experts (the run's trained experts, e.g. ("high",
    "low")): the expert files' common metadata, only when the checkpoint is complete (every one of those experts' files,
    stamped as one save); a pair that lost a file, or mixes two saves, gives None."""
    if not experts:
        p = Path(path)
        return _metadata(p) if p.is_file() else None
    if not complete(path, experts):
        return None
    return _metadata(expert_file(path, experts[0]))


def is_named(name, base: str) -> bool:
    """Is `name` (a file name or path) the checkpoint `base` (a single file's name, e.g. job.safetensors) or one of its
    expert files?"""
    n = Path(str(name).replace("\\", "/")).name
    if n == base:
        return True
    stem = base[: -len(SUFFIX)] if base.endswith(SUFFIX) else base
    return n in {f"{stem}{s}{SUFFIX}" for s in EXPERT_SUFFIXES.values()}
