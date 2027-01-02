"""Seed soup's "Average now" and post-hoc EMA as CPU file jobs: the functions the classic Train tab's buttons and the
new UI's Compare page (rulztrainer/app/compareroutes.py) both call, so both follow the same rules.

- One averaging job at a time in this process (JOB_LOCK, taken without waiting: a second one is refused with Busy,
  whichever page asked). An average reads every file into memory and can need a lot of RAM.
- An output never replaces a file: <job>_soup_plain.safetensors, or <job>_posthoc_ema_<tag>.safetensors, gets "-2",
  "-3" ... when the name is taken (free_output; never "_<digits>", which posthoc_ema and ckptnames would read as a
  step). It is written to a partial file of its own first (job_loras and the tester list only *.safetensors), then
  given the free name by a hard link, which never replaces a file, also against another process (_publish).
- "This run's checkpoints" (run_checkpoints) are the run's own step saves only: <job>_<6-digit step>.safetensors,
  no fine-tune extra rank, no expert file. Earlier soup and EMA outputs, best and final files are never among them:
  a step-less file would switch posthoc_ema.order_checkpoints to modification-time order and change the result.
- Two-expert files (Wan 2.2 A14B: <stem>_high_noise / _low_noise) are refused by name (expert_refusal); the soup
  and EMA themselves refuse OFT, BOFT, DoRA, the combined kinds and GLoRA (soup.read_ingredient).

torch and the averaging modules are imported inside the functions: the web process imports this module."""
from __future__ import annotations

import contextlib
import os
import threading
import uuid
from pathlib import Path

JOB_LOCK = threading.Lock()
SOUP_SUFFIX = "_soup_plain"
EMA_PREFIX = "_posthoc_ema_"
SUFFIX = ".safetensors"
PARTIAL = ".partial"
FREE_TRIES = 999
STALE_PARTIAL = 86400.0  # seconds after which a leftover partial file of an output is removed
BUSY = "Another averaging job (Seed soup or Post-hoc EMA) is running; wait for it to finish."


class Busy(RuntimeError):
    """JOB_LOCK is held: another averaging job runs in this process (either page)."""

    def __init__(self, message: str = BUSY):
        super().__init__(message)


@contextlib.contextmanager
def hold():
    """JOB_LOCK for one job, taken without waiting (Busy when another job holds it)."""
    if not JOB_LOCK.acquire(blocking=False):
        raise Busy()
    try:
        yield
    finally:
        JOB_LOCK.release()


def busy() -> bool:
    return JOB_LOCK.locked()


def output_names(path, accept=None) -> list[Path]:
    """`path`, then <stem>-2<suffix>, <stem>-3<suffix> ...: the names an output may take, in order. accept(name):
    only the names it says yes to (a race's folder: a name some other configuration's name would also read as is
    skipped, subruns.output_name_ok)."""
    p = Path(path)
    stem, suffix = (p.name[: -len(SUFFIX)], SUFFIX) if p.name.endswith(SUFFIX) else (p.stem, p.suffix)
    names = [p] + [p.with_name(f"{stem}-{n}{suffix}") for n in range(2, FREE_TRIES + 2)]
    return [n for n in names if accept(n.name)] if accept is not None else names


def free_output(path, after: Path | None = None, accept=None) -> Path:
    """`path` when no file or folder has that name, else <stem>-2<suffix>, <stem>-3<suffix> ... (the first free one;
    after: a name already found taken, the search starts past it; accept: as output_names). Partial files do not count:
    each write has its own (_write_new), and the final name is claimed without ever replacing a file."""
    p = Path(path)
    names = output_names(p, accept)
    if after is not None and after in names:
        names = names[names.index(after) + 1:]
    for cand in names:
        if not os.path.lexists(cand):
            return cand
    raise FileExistsError(f"{p.name}: no free name left beside it (up to -{FREE_TRIES + 1})")


def _publish(partial: Path, final: Path) -> None:
    """Give the finished partial file the name `final` without ever replacing a file, also against another process:
    a hard link (FileExistsError when the name is taken), then the partial name removed; where links are not
    possible, a rename (on Windows it refuses an existing name too; elsewhere the name is checked just before)."""
    try:
        os.link(partial, final)
    except FileExistsError:
        raise
    except OSError:
        if os.name != "nt" and os.path.lexists(final):
            raise FileExistsError(final) from None
        os.rename(partial, final)
        return
    with contextlib.suppress(OSError):
        os.unlink(partial)


def _clear_stale_partials(folder: Path, base: str, older: float = STALE_PARTIAL) -> None:
    """Partial files of an earlier write of this output that crashed, a day old or more: removed."""
    import time

    try:
        for p in Path(folder).iterdir():
            if p.name.startswith(base) and p.name.endswith(PARTIAL) and time.time() - p.stat().st_mtime > older:
                with contextlib.suppress(OSError):
                    p.unlink()
    except OSError:
        pass


def soup_output(folder, job: str) -> Path:
    return Path(folder) / f"{job}{SOUP_SUFFIX}{SUFFIX}"


def ema_tag(power: bool, sigma=None, beta=None, beta2=None) -> str:
    """The classic button's tag in the EMA output's name: sr<sigma> (Power) or b<decay>[-<end decay>]."""
    if power:
        return f"sr{float(sigma):g}"
    return f"b{float(beta or 0):g}" + (f"-{float(beta2):g}" if beta2 not in (None, "") else "")


def ema_output(folder, job: str, tag: str) -> Path:
    return Path(folder) / f"{job}{EMA_PREFIX}{tag}{SUFFIX}"


def run_checkpoints(folder, job: str) -> list[Path]:
    """The run's own step checkpoints in its job folder, in step order: <job>_<6-digit step>.safetensors (ckptnames
    kind "step"), not a fine-tune's extra rank (_r<rank>), not an expert's file, not the final, best, soup or EMA
    files, nor anything else without a step in its name. The classic "Use this job's checkpoints" lists the same."""
    from . import ckptnames

    found = []
    try:
        entries = list(Path(folder).iterdir())
    except OSError:
        return []
    for p in entries:
        c = ckptnames.parse(p.name, prefix=job)
        if c is None or c.kind != "step" or c.rank is not None or c.expert is not None or c.stem != f"{job}_{c.step:06d}":
            continue
        if p.is_file():
            found.append((c.step, p))
    return [p for _, p in sorted(found)]


def expert_refusal(paths) -> str | None:
    """Why these files cannot be averaged by name alone: an expert's file of a two-expert pair (Wan 2.2 A14B)."""
    from . import ckptnames

    for p in paths:
        stem = Path(p).name[: -len(SUFFIX)] if Path(p).name.endswith(SUFFIX) else Path(p).stem
        if ckptnames.split_expert(stem)[1] is not None:
            return (f"{Path(p).name} is one expert's file of a two-expert pair (Wan 2.2 A14B): seed soup and "
                    "post-hoc EMA are not available for those yet.")
    return None


HEADER_MAX = 64 << 20  # a safetensors header larger than this is not read (not a LoRA file)
_LORA_PARTS = ("lora_up", "lora_down", "lora_A", "lora_B")
_OTHER_PARTS = ("lokr_w", "hada_w")


def conv_refusal(name: str, shapes: dict) -> str | None:
    """Why the file `name` ({key: shape} of its tensors) cannot be averaged when it trains a convolution with a kernel
    above 1x1 (LoCon files): the averaging and the files it writes know linear layers only. A 1x1 one is a linear
    layer."""
    for k in sorted(shapes):
        part = next((p for p in ("lora_mid", *_LORA_PARTS, *_OTHER_PARTS) if f".{p}" in k), None)
        # (lora_mid: the kernel of a Tucker LoCon layer, whose other two factors are 1x1)
        if part == "lora_mid" or part and any(n != 1 for n in shapes[k][2:]):
            return (f"{name}: {k[: k.index(f'.{part}')]} is a convolution layer (a LoCon file), which cannot be "
                    "averaged; use LoRA files that train linear layers only")
    return None


def read_header(path) -> dict:
    """A safetensors file's header (its tensor names and metadata) without reading a tensor: no torch."""
    import json
    import struct

    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError("too short")
        n = struct.unpack("<Q", head)[0]
        if not 0 < n <= HEADER_MAX:
            raise ValueError("no safetensors header")
        data = json.loads(f.read(n).decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("no safetensors header")
    return data


def ingredient_refusal(paths, rank: int | None = None) -> str | None:
    """Why these files cannot be souped, from their headers alone (soup.read_ingredient's refusals, before a job or a
    run starts): a file that is not safetensors, a combined file (OFT + LoRA ...), OFT, BOFT, DoRA, GLoRA, no LoRA /
    LoKr / LoHa layers, convolution layers; and an exact soup (rank 0) of anything but LoRA files."""
    from . import combined as CB
    from . import lycoris_kinds as LY

    other = False
    for p in paths:
        name = Path(p).name
        try:
            header = read_header(p)
            keys = [k for k in header if k != "__metadata__"]
        except (OSError, ValueError, UnicodeDecodeError):
            return f"{name}: not a readable safetensors file"
        if any(CB.is_combined_key(k) for k in keys):
            return (f"{name}: a combined file (several adapters under prefixed keys) cannot be averaged from the file "
                    "alone; soup LoRA, LoKr or LoHa files")
        if any(k.endswith((".oft_blocks", ".dora_scale")) for k in keys):
            return (f"{name}: OFT, BOFT and DoRA change the weights through the base weights, so they cannot be "
                    "averaged from the files alone; soup LoRA, LoKr or LoHa files")
        if "glora" in LY.file_entries(dict.fromkeys(keys)).values():
            return (f"{name}: a GLoRA change depends on the base weights and cannot be averaged from the files alone; "
                    "soup LoRA, LoKr or LoHa files")
        lora = any(part in k for k in keys for part in _LORA_PARTS)
        rest = any(part in k for k in keys for part in _OTHER_PARTS)
        if not lora and not rest:
            return f"{name}: no LoRA, LoKr or LoHa layers found"
        why = conv_refusal(name, {k: header[k].get("shape", ()) for k in keys})
        if why:
            return why
        other = other or rest
    if rank == 0 and other:
        return "An exact soup (rank 0) needs LoRA files: a LoKr or LoHa change is not low-rank; give a rank"
    return None


def _check_inputs(paths, least: int, what: str) -> list[Path]:
    files = [Path(p) for p in paths]
    if len(files) < least:
        raise ValueError(f"{what} needs {least} or more files")
    if len({str(p) for p in files}) != len(files):
        raise ValueError("the same file is listed twice")
    why = expert_refusal(files)
    if why:
        raise ValueError(why)
    return files


def _write_new(out: Path, write, accept=None) -> Path:
    """write(partial path) into a partial file of its own (<name>.<pid>-<random>.partial: a crashed write's leftover
    never blocks a name), then claim the first free name (free_output, only names `accept` says yes to) without
    replacing a file (_publish: a name another process took meanwhile moves it on to the next). The partial file is
    removed when anything fails."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    base = out.name[: -len(SUFFIX)] if out.name.endswith(SUFFIX) else out.stem
    _clear_stale_partials(out.parent, base)
    partial = out.with_name(f"{out.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}{PARTIAL}")
    try:
        write(partial)
        more = {"accept": accept} if accept is not None else {}  # (only when given: free_output's plain call as before)
        final = free_output(out, **more)
        for _ in range(FREE_TRIES):
            try:
                _publish(partial, final)
                return final
            except FileExistsError:
                final = free_output(out, after=final, **more)
        raise FileExistsError(f"{out.name}: no free name left beside it")
    finally:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)


def make_plain_soup(paths, folder, job: str, rank: int = 32, provenance: dict | None = None,
                    held: bool = False, accept=None) -> dict:
    """Average now: soup.make_soup of `paths` at strength 1 into <folder>/<job>_soup_plain.safetensors (or the next
    free name `accept` takes, as output_names). provenance: extra metadata (the runs and file names, no paths). held:
    the caller holds JOB_LOCK (the new UI's background job), else it is taken here (Busy when another job runs).
    Returns soup.make_soup's report with "out" the file written."""
    files = _check_inputs(paths, 2, "a soup")
    if held:
        return _plain(files, folder, job, rank, provenance, accept)
    with hold():
        return _plain(files, folder, job, rank, provenance, accept)


def _plain(files, folder, job, rank, provenance, accept=None) -> dict:
    from .soup import make_soup

    got: dict = {}

    def write(partial: Path) -> None:
        got.update(make_soup(files, partial, int(rank), meta=provenance))

    final = _write_new(soup_output(folder, job), write, accept)
    got["out"] = str(final)
    return got


def make_posthoc(paths, folder, job: str, *, power: bool = True, sigma: float | None = 0.15, beta: float = 0.5,
                 beta2: float | None = None, rank: int | None = None, held: bool = False, accept=None) -> dict:
    """Post-hoc EMA (posthoc_ema.make_ema) of one run's checkpoints into <folder>/<job>_posthoc_ema_<tag>.safetensors
    (or the next free name `accept` takes): power True uses sigma_rel (Power, EDM2), else the decay beta (and end
    decay beta2). rank None: the inputs' rank, 0 exact. held: as make_plain_soup. Returns make_ema's report with "out"
    the file written."""
    files = _check_inputs(paths, 2, "post-hoc EMA")
    if held:
        return _ema(files, folder, job, power, sigma, beta, beta2, rank, accept)
    with hold():
        return _ema(files, folder, job, power, sigma, beta, beta2, rank, accept)


def _ema(files, folder, job, power, sigma, beta, beta2, rank, accept=None) -> dict:
    from .posthoc_ema import make_ema

    got: dict = {}

    def write(partial: Path) -> None:
        got.update(make_ema(files, partial, float(beta or 0), None if power or beta2 in (None, "") else float(beta2),
                            float(sigma) if power else None, None if rank in (None, "") else int(rank)))

    final = _write_new(ema_output(folder, job, ema_tag(power, sigma, beta, beta2)), write, accept)
    got["out"] = str(final)
    return got
