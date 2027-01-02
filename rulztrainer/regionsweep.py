"""Region sweep: the loss per region read at fixed noise, picture by picture, and on pictures kept out of training.

The region watch reads each picture once an epoch from its training step, at a random noise level: free, but noisy.
A sweep runs the model again on a picture at three fixed noise levels with fixed noise (as the training maps do), so
between two sweeps only the weights change, and a picture's "learned" is measured against its own first sweep. It
reads three noise levels per picture per sweep (four when Keel's lookahead follows the held-out score: the levels are
a property of the RegionSweep, LOOKAHEAD_SIGMAS then, and a saved state with other levels starts the baseline over).
Compatible pictures and levels are batched, and loaded pictures are kept on the CPU between sweeps up to a shared memory
limit (their fixed noise is drawn again from its seed). Readings at another batch size can differ very slightly with bf16
kernels; a batch size reduced after a GPU memory error stays reduced for the rest of the run.

Two kinds of picture are swept:
  * training pictures (region_sweep_every, region_sweep_pictures): a clean per-picture reading, and what the "ahead"
    steering rule reads with region_steer_signal: sweep;
  * held-out pictures (holdout_images): photos kept out of training. What the model learns on them it has learned of
    the subject, not of the photos; the gap to the training pictures is memorising. The held-out subject score can
    keep a best checkpoint (holdout_track_best) and stop the run (holdout_patience).

How the model is read (the noise it is given, the number a region gets) is the family's reader's (readings.py): Ostris
MGIT has no noise, its levels are shares of hidden codes. Like the training maps it changes nothing about training: no
gradients, the model in eval mode and put back, the global RNG restored, the weight average used as samples and probes
use it. A failure is never fatal: one log line and the sweeps stop for the rest of the run.

Output in the job folder: region_sweep.jsonl (one line per sweep) and region_sweep.json (the whole state: a resumed
run reads it back, because a first sweep of an already trained model would be the wrong start).

In a configuration race every configuration has its own RegionSweep (tag "race<i>"): its files are
region_sweep.race<i>.json / .jsonl, each row carries "config" and "index" as well, and it is measured against its own
first sweep and scheduled on its own step count. The plain files are not written then.
"""
from __future__ import annotations

import contextlib
import json
import logging
import re
import time
import zlib
from pathlib import Path

from .regionwatch import COLUMNS, MIN_CELLS, PROTECTED, REGIONS, SUBJECT, drop_rows_after, tracked
from .regionwatch import region_losses  # noqa: F401  (the default reader's call, kept here for the tests)

log = logging.getLogger("rulztrainer")

SIGMAS = (0.25, 0.5, 0.75)
LOOKAHEAD_SIGMAS = (0.25, 0.5, 0.75, 0.9)  # with Keel's lookahead on the held-out score: 0.9 appended last, so the fixed
#                                            noise of the first three stays what it always was
SEED = 4321
STATE_FILE, LOG_FILE = "region_sweep.json", "region_sweep.jsonl"


def file_names(tag: str = "") -> tuple[str, str]:
    """(state file, log file) of a sweep: the plain run's, or a race configuration's (tag "race<i>")."""
    mid = f".{tag}" if tag else ""
    return f"region_sweep{mid}.json", f"region_sweep{mid}.jsonl"


MIN_SET = 10  # photos a set needs before any may be held out
MAX_SHARE = 0.2  # of the photos, at most this share held out
STALL = 0.005  # a held-out score within this of its earlier best has not improved


def whole_photo(item) -> bool:
    """A photo as it is: not a close-up crop made from one, not a generated or paired picture."""
    return getattr(item, "category", "image") == "image" and tracked(item)


def _spread(sources: list[str], n: int) -> set[str]:
    """n of `sources`, spread evenly through them: the middles of n equal stretches."""
    n = max(0, min(int(n), len(sources)))
    return {sources[int((i + 0.5) * len(sources) / n)] for i in range(n)}


def pick_holdout(items, n: int) -> set[str]:
    """The source images to keep out of training: n of the set's photos spread evenly through them by name, so the same
    set always gives the same ones."""
    return _spread(sorted({str(it.image) for it in items if whole_photo(it)}), n)


def photo_name(item) -> tuple[str, str]:
    """A photo as a training state names it: (its dataset folder, its path in there with /)."""
    folder, path = str(getattr(item, "dataset", "") or ""), Path(str(item.image))
    try:
        return folder, path.relative_to(folder).as_posix()
    except ValueError:
        return folder, path.as_posix()


def _last(path) -> str:
    """The last part of a path of any system (a training state may come from another machine)."""
    return re.split(r"[\\/]", str(path).rstrip("\\/"))[-1]


def _found(items, saved) -> dict[tuple[str, str], str]:
    """{name: file} for the held-out photos of a training state (`saved`: their photo_names) that are among `items`. A
    dataset folder this run does not have means the one of the same name somewhere else: a dataset that was moved, or
    trained on another machine."""
    photos = {photo_name(it): str(it.image) for it in items if whole_photo(it)}
    saved = [(str(folder), str(name)) for folder, name in saved]
    here, there = {folder for folder, _ in photos}, {folder for folder, _ in saved}
    now, new = {folder: folder for folder in here & there}, here - there
    for folder in there - here:
        same = [f for f in new if _last(f) == _last(folder)]
        if len(same) == 1:
            now[folder] = same[0]
    files = {(folder, name): photos.get((now.get(folder), name)) for folder, name in saved}
    return {name: file for name, file in files.items() if file}


def keep_holdout(items, saved, n: int, changed: bool = False) -> set[str]:
    """The source images a resumed run keeps out of training: the ones its training state held out (`saved`: their
    photo_names) that are still in the set. pick_holdout goes by a photo's place in the list, so one photo more or fewer
    would hold out photos the LoRA has trained on and train some it has not seen.

    None takes the place of one that is gone, since every other photo has trained. n counts only when the setting is not
    the one the state was saved with (`changed`): fewer of the saved ones then, or more beside them. When none of them is
    there: n picked afresh."""
    sources = sorted({str(it.image) for it in items if whole_photo(it)})
    kept = sorted(set(_found(items, saved).values()))
    if not kept:
        return _spread(sources, n)
    if not changed:
        n = min(len(kept), max(1, int(len(sources) * MAX_SHARE)))  # (the set may have shrunk)
    return _spread(kept, n) | _spread([s for s in sources if s not in kept], n - len(kept))


def _names(files) -> str:
    """The files' names for a log line, at most 10 of them."""
    names = sorted({_last(f) for f in files})
    return ", ".join(names[:10]) + (f" and {len(names) - 10} more" if len(names) > 10 else "")


def holdout_changes(items, held: set[str], saved) -> str:
    """How the photos a resumed run holds out (`held`) differ from its training state's (`saved`), for the log; "" when
    they are the same."""
    found = _found(items, saved)
    before = set(found.values())
    gone = {(str(folder), str(name)) for folder, name in saved} - set(found)
    # a dataset folder that was renamed: picked afresh, and a photo with the name of a saved one is taken for that one
    renamed = {_last(name) for _, name in gone} & {_last(file) for file in held - before}
    out = []
    if added := {file for file in held - before if _last(file) not in renamed}:
        out.append(f"{_names(added)} not held out then, so the LoRA has trained on them, unless they are new in the "
                   "dataset: the held-out score reads better than it should")
    if gone := {name for _, name in gone if _last(name) not in renamed}:
        out.append(f"{_names(gone)} not among this run's photos any more")
    if freed := before - held:
        out.append(f"{_names(freed)} held out until now, in training from here on")
    return "; ".join(out)


def swept_changes(held: set[str], swept) -> str:
    """holdout_changes() for a training state that does not name its held-out photos: against the ones its run's last
    sweep read (`swept`: their keys), by file name alone, since the dataset may have moved. A photo without a parts map
    is in no sweep, so only one that was swept and is not held out any more tells."""
    if {_last(key) for key in swept} <= {_last(file) for file in held}:
        return ""
    return (f"its last sweep held out {_names(swept)}, this run {_names(held)}: what the LoRA has trained on of these "
            "makes the held-out score read better than it should")


def check_holdout(n_photos: int, n: int, setting: str = "holdout_images") -> None:
    """Raises ValueError when n photos cannot be held out of a set of n_photos; `setting` is the one named in it."""
    if n_photos < MIN_SET:
        raise ValueError(f"{setting} needs a set of at least {MIN_SET} photos, this one has {n_photos}")
    if n > max(1, int(n_photos * MAX_SHARE)):
        raise ValueError(f"{setting} {n} is more than a fifth of the set's {n_photos} photos: at most "
                         f"{max(1, int(n_photos * MAX_SHARE))}")


def split_holdout(items, n: int, held: set[str] | None = None) -> tuple[list, list]:
    """(training items, held-out items): everything made from a held-out photo (its crops, its other resolutions)
    leaves training; the held-out items are those photos themselves. held: the source images to hold out
    (keep_holdout's); None: n of them, picked afresh."""
    held = pick_holdout(items, n) if held is None else held
    if not held:
        return list(items), []
    return ([it for it in items if str(it.image) not in held],
            [it for it in items if str(it.image) in held and whole_photo(it)])


def fixed_noise(key: str, level: int, shape, reader=None):
    """The noise of one picture at one noise level: its own generator, the same in every sweep and every run. What is
    drawn from it is the reader's (readings.py: Gaussian noise; Ostris MGIT's, the order its codes are hidden in)."""
    import torch

    from .readings import DEFAULT

    g = torch.Generator("cpu").manual_seed((SEED * 1000003 + zlib.crc32(str(key).encode("utf-8")) * 31 + level)
                                           % (2 ** 63 - 1))
    return (reader or DEFAULT).draw(shape, g)


def load_picture(arch, latent_path, text_path) -> tuple:
    """A sweep picture from its cache files: (latents [1, C, h, w] fp32, embeds [1, S, D], mask [1, S])."""
    from safetensors.torch import load_file

    latents = load_file(str(latent_path))["latent"][None].float()
    embeds, mask = arch.pad_embeds([load_file(str(text_path))["embeds"]])
    return latents, embeds, mask


SWEEP_BATCH = 12
CACHE_BYTES = 4 * 1024 ** 3
_cache_bytes = 0
_cache = {}
_batch_sizes = {}


def clear_cache():
    """Release all cached pictures and reset the shared byte count."""
    global _cache_bytes
    _cache.clear()
    _cache_bytes = 0


def _cache_identity(pr, sigmas=SIGMAS, reader=None):
    paths = (pr.get("latent_path"), pr.get("text_path"))
    levels = tuple(float(x) for x in sigmas)  # (the size counted for an entry depends on how many levels there are)
    if reader is not None and reader.name != "noise":
        levels += (reader.name,)  # (and on what is drawn for them: a noise tensor is not a code order)
    if not any(paths):
        return ("probe", id(pr), levels), None
    names = tuple(str(p) if p is not None else None for p in paths)
    stamps = []
    for name in names:
        try:
            stat = Path(name).stat() if name is not None else None
            stamps.append((stat.st_mtime_ns, stat.st_size) if stat else None)
        except OSError:
            stamps.append(None)
    return ("files", *names, pr["key"], levels), tuple(stamps)


def _picture_data(pr, sigmas=SIGMAS, reader=None):
    """Load a picture (latents, embeds, mask), retaining it on the CPU if the budget permits. The budget counts its fixed
    noise too (one tensor per level, drawn as it is read and never held): which pictures are kept decides which are
    batched together, and a reading depends a little on its batch."""
    import torch
    global _cache_bytes
    identity, stamp = _cache_identity(pr, sigmas, reader)
    entry = _cache.get(identity)
    if entry is not None:
        if entry[0] == stamp:
            return entry[1], True
        _cache_bytes -= entry[2]
        del _cache[identity]
    latents, embeds, mask = pr["load"]()
    latents = latents.to("cpu", torch.float32).clone()
    embeds, mask = embeds.to("cpu").clone(), mask.to("cpu").clone()
    data = (latents, embeds, mask)
    noise = fixed_noise(pr["key"], 0, latents.shape, reader)  # (every level's has this size)
    size = sum(t.numel() * t.element_size() for t in (*data, *[noise] * len(sigmas)))
    if _cache_bytes + size <= CACHE_BYTES:
        _cache_bytes += size
        # Retain fake probe dictionaries to prevent their ids being reused while cached.
        _cache[identity] = (stamp, data, size, pr if identity[0] == "probe" else None)
        return data, True
    return data, False


def _forward_chunk(model, device, chunk, sigmas=SIGMAS, reader=None):
    """Read compatible picture/level items in one forward pass."""
    import torch

    from .readings import DEFAULT

    reader = reader or DEFAULT
    latents = torch.cat([item[2][0] for item in chunk]).to(device, torch.float32)
    embeds = torch.cat([item[2][1] for item in chunk]).to(device)
    mask = torch.cat([item[2][2] for item in chunk]).to(device)
    noise = torch.cat([fixed_noise(pr["key"], i, data[0].shape, reader) for pr, i, data in chunk]).to(device)
    levels = torch.tensor([sigmas[item[1]] for item in chunk], device=device, dtype=torch.float32)
    given, held = reader.corrupt(latents, noise, levels)
    out = model(given, levels * 1000.0, embeds, mask)
    losses, cells = reader.region_readings(model, out, given, held, latents, [item[0]["parts"] for item in chunk])
    rows = []
    for i, (pr, _, _) in enumerate(chunk):
        if losses[i] is None:
            raise RuntimeError(f"the parts map of {Path(pr['key']).name} does not fit its latent")
        rows.append([losses[i], cells[i]])
    return rows


def forward_readings(model, device, chosen: list[dict], averaged=None, sigmas=SIGMAS, reader=None) -> dict:
    """key -> per noise level [losses, cells] (COLUMNS order) at the fixed noise, at the levels `sigmas`. reader: how
    the family's model is read (readings.py; None: the flow-matching families' noise)."""
    import torch

    from .trainmaps import eager_stance

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    was_training = model.training
    out = {}
    try:
        model.eval()
        with (averaged() if averaged is not None else contextlib.nullcontext()), torch.no_grad(), eager_stance():
            groups = {}
            device_key = str(torch.device(device))
            batch_size = min(SWEEP_BATCH, _batch_sizes.get(device_key, SWEEP_BATCH))

            def read_items(items):
                nonlocal batch_size
                start = 0
                while start < len(items):
                    chunk = items[start:start + batch_size]
                    try:
                        rows = _forward_chunk(model, device, chunk, sigmas, reader)
                    except RuntimeError as e:
                        if not isinstance(e, torch.cuda.OutOfMemoryError) and "out of memory" not in str(e).lower():
                            raise
                        if len(chunk) == 1:
                            raise
                        batch_size = max(1, batch_size // 2)
                        _batch_sizes[device_key] = batch_size
                        e.__traceback__ = None  # release the failed forward's tensors before emptying the cache
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    for (pr, i, _), row in zip(chunk, rows):
                        out[pr["key"]][i] = row
                    start += len(chunk)

            for pr in chosen:
                data, cached = _picture_data(pr, sigmas, reader)
                items = [(pr, i, data) for i in range(len(sigmas))]
                out[pr["key"]] = [None] * len(sigmas)
                if cached:
                    shape = tuple((tuple(t.shape), t.dtype) for t in data)
                    groups.setdefault(shape, []).extend(items)
                else:
                    read_items(items)
                del data, items
            for items in groups.values():
                read_items(items)
    finally:
        model.train(was_training)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    return out


class SplitSizer:
    """sweep_split: how many of a sweep's pictures go to the second GPU, the rest being read on the training GPU. It
    learns seconds per picture on each side from the sweeps already done and keeps the second GPU's share inside
    SHARE of the time before the next sweep is due, less what the probes, samples and maps take of it. When a sweep
    was not in as the next one came due (training waited), the budget shrinks by that overrun, and grows back a little
    with every sweep that was in time."""

    SHARE = 0.8  # of the interval the second GPU may spend on a sweep (the rest is slack)
    SMOOTH = 0.5  # weight of the older seconds per picture
    LATE = 0.25  # seconds of waiting that count as an overrun

    def __init__(self):
        self.remote_spp: float | None = None  # seconds per picture on the second GPU (compute only)
        self.local_spp: float | None = None  # and on the training GPU
        self.scale = 1.0  # what the overrun feedback has left of the budget
        self.remote_total = 0.0  # compute seconds of the sweeps' remote parts so far
        self.mark: float | None = None  # the second GPU's other work (seconds) at the previous sweep

    def _note(self, old: float | None, seconds: float, pictures: int) -> float | None:
        if pictures <= 0 or seconds <= 0:
            return old
        new = seconds / pictures
        return new if old is None else self.SMOOTH * old + (1 - self.SMOOTH) * new

    def note_remote(self, seconds: float, pictures: int) -> None:
        self.remote_total += max(0.0, seconds)
        self.remote_spp = self._note(self.remote_spp, seconds, pictures)

    def note_local(self, seconds: float, pictures: int) -> None:
        self.local_spp = self._note(self.local_spp, seconds, pictures)

    def note_wait(self, waited: float, interval: float | None) -> None:
        """Training waited `waited` seconds for the last sweep when the next one came due, `interval` seconds after
        it (None: not known)."""
        if not interval or interval <= 0:
            return
        if waited > self.LATE:
            self.scale = max(0.05, self.scale * interval / (interval + waited))
        else:
            self.scale = min(1.0, self.scale * 1.1)

    def other_work(self, busy: float) -> float:
        """Seconds the second GPU spent on other jobs since the previous sweep, from its busy seconds in all (the
        sweeps' own are taken off)."""
        other = max(0.0, busy - self.remote_total)
        out = 0.0 if self.mark is None else max(0.0, other - self.mark)
        self.mark = other
        return out

    def remote_count(self, n: int, held: int, every: int, step_seconds: float | None, other: float,
                     last: bool = False) -> int:
        """How many of this sweep's n pictures the second GPU reads: the first `held` ones (the held-out pictures
        come first and always go there) and, of the rest, as many as fit in the budget. The first sweep and the last
        (training ends after it) have nothing to wait for or to hide behind, so they split by speed; so does any sweep
        before the second GPU's speed and the step time are known (an unmeasured side counts as equally fast)."""
        if n <= 0:
            return 0
        held = max(0, min(held, n))
        if last or self.remote_spp is None or not step_seconds:
            r = self.remote_spp or self.local_spp or 1.0
            lo = self.local_spp or self.remote_spp or 1.0
            # (at least one picture while the second GPU's speed is unknown, or a small sweep would never measure it)
            floor = held if self.remote_spp is not None else max(held, 1)
            return min(n, max(floor, int(round(n * lo / (lo + r)))))
        budget = self.SHARE * every * step_seconds * self.scale - other
        fit = int(budget // self.remote_spp) if budget > 0 else 0
        return min(n, max(held, fit))


class RegionSweep:
    """probes: [{"key", "held": bool, "parts": the picture's parts tensor, "load": () -> (latents [1, C, h, w],
    embeds [1, S, D], mask [1, S])}]. every: steps between sweeps. rotate: training pictures per sweep (0 = all); the
    first sweep and the held-out pictures always take all. tag / extra (a race configuration's sweep): the tag
    picks the file names (file_names) and the extra keys are added to every summary row. reader: how the family's
    model is read (readings.py; None: the flow-matching families' noise). side: the one resolution every picture is
    read at when the run's own changes (resolution_step_up with step_up_holdout: the highest); None when the pictures
    are the batcher's. A saved state read at another side is not carried on. resume_step: the step the resumed training
    state is from; sweeps saved after it belong to a stretch this run trains again. stages: the held-out subject score is
    also counted per resolution stage (new_stage starts one), which a row then carries as stage_since / stage_mark."""

    def __init__(self, job_dir, probes: list[dict], every: int, rotate: int = 0, resume: bool = False,
                 patience: int = 0, tag: str = "", extra: dict | None = None, sigmas=SIGMAS, reader=None,
                 side: int | None = None, stages: bool = False, resume_step: int | None = None):
        from .readings import DEFAULT

        self.reader = reader or DEFAULT
        self.job_dir = Path(job_dir)
        self.sigmas = tuple(float(x) for x in sigmas)  # the fixed noise levels every picture is read at
        self.hold_stop = False  # the trainer holds the held-out stop back (Keel's lookahead has a switch to come)
        self.count_after = -1  # a sweep of this step or earlier (it came in late, from before a timestep switch) is
        #                        recorded, but is no count toward the stop
        self.tag = str(tag or "")
        self.extra = dict(extra or {})
        self.state_name, self.log_name = file_names(self.tag)
        self.probes = [p for p in probes if p.get("parts") is not None]
        self.every = max(1, int(every))
        self.rotate = max(0, int(rotate))
        self.patience = max(0, int(patience))
        self.base: dict[str, list] = {}  # key -> per noise level [losses, cells] at its first sweep
        self.latest: dict[str, dict] = {}  # key -> {"step", "learned": {column: share}, "contrast": {region: x}}
        self.cursor = 0
        self.next_step = 0
        self.last_step: int | None = None
        self.failed = False
        self.late = False  # the first sweep was of an already trained model (a resume without a saved state)
        self.history: list[dict] = []
        self.best: tuple[float, int] | None = None  # the held-out subject score's highest and its step
        self.mark: float | None = None  # the held-out subject score at its last rise of more than STALL
        self.since_best = 0  # sweeps since that rise (what holdout_patience counts)
        self.counted_from = -1  # the step the counts toward the stops last began again at (restart_patience)
        self.held_best: dict[str, float] = {}  # region -> its best held-out learned share before the last sweep
        self.held_flat: dict[str, int] = {}  # region -> sweeps in a row without a new best on the held-out pictures
        self.side = None if side is None else int(side)
        self.stages = bool(stages)
        self.stage_mark: float | None = None  # the held-out subject score at its last rise of more than STALL in
        #                                       this resolution stage
        self.stage_since = 0  # sweeps of this stage since that rise (what step_up_holdout's patiences count)
        self.stage_after = -1  # the step this stage began at: a sweep of that step or earlier is no count for it
        self.last_stage = False  # the highest resolution: a stall here is the run's early stop (count_after applies)
        self.log_end = resume_step if resume else None  # the log's rows after it go when the first new one is written
        if resume:
            self.late = not self._load(resume_step)
        else:
            for name in (self.state_name, self.log_name):
                with contextlib.suppress(OSError):
                    (self.job_dir / name).unlink()

    # ------------------------------------------------------------ persistence
    def _load(self, resume_step: int | None = None) -> bool:
        try:
            data = json.loads((self.job_dir / self.state_name).read_text(encoding="utf-8"))
            keys = {p["key"] for p in self.probes}
            if not data.get("base") or set(data.get("held") or []) != {p["key"] for p in self.probes if p["held"]}:
                return False  # nothing swept yet, or other pictures held out: start again
            saved = tuple(float(x) for x in (data.get("sigmas") or SIGMAS))  # (a state without them: the three)
            if saved != self.sigmas:
                return False  # read at other noise levels: the readings are not comparable, start again
            side = data.get("side")  # (a state without one: the batcher's pictures, as before step_up_holdout)
            if (None if side is None else int(side)) != self.side:
                return False  # read at another resolution: not comparable either
            self.base = {k: v for k, v in data["base"].items() if k in keys}
            self.latest = {k: v for k, v in (data.get("latest") or {}).items() if k in keys}
            self.cursor, self.late = int(data.get("cursor", 0)), bool(data.get("late"))
            self.history = list(data.get("history") or [])
            best = data.get("best")
            self.best = (float(best[0]), int(best[1])) if best else None
            mark = data.get("mark")  # (a state saved before 3.35.2 has none: its best was the mark)
            self.mark = float(mark) if mark is not None else (self.best[0] if self.best else None)
            self.since_best = int(data.get("since_best", 0))
            self.counted_from = int(data.get("counted_from", -1))
            self.held_best = {str(k): float(v) for k, v in (data.get("held_best") or {}).items()}
            self.held_flat = {str(k): int(v) for k, v in (data.get("held_flat") or {}).items()}
            mark = data.get("stage_mark")
            self.stage_mark = None if mark is None else float(mark)
            self.stage_since = int(data.get("stage_since", 0))
            self.stage_after = int(data.get("stage_after", -1))
            if resume_step is not None and not self._rewind(int(resume_step)):
                self.base, self.latest, self.history = {}, {}, []  # every sweep is from after that step: start again
                self.best = self.mark = self.stage_mark = None
                self.since_best, self.counted_from, self.held_best, self.held_flat = 0, -1, {}, {}
                self.stage_since, self.stage_after = 0, -1
                return False
            if self.history:
                self.next_step = int(self.history[-1]["step"]) + self.every
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return False
        return True

    def _rewind(self, step: int) -> bool:
        """Back to how the saved state stood at `step`, when it holds later sweeps (the run went on past the training
        state it resumes from): those sweeps are dropped, with the best and the counts toward the stop they made.
        False when none is left."""
        kept = [r for r in self.history if int(r["step"]) <= step]
        if len(kept) == len(self.history):
            return True
        if not kept:
            return False
        log.info("Region sweep: %d sweep(s) after step %d belong to the stretch this run trains again, so they are "
                 "dropped", len(self.history) - len(kept), step)
        self.history, last = kept, kept[-1]
        self.latest = {k: v for k, v in self.latest.items() if int(v["step"]) <= step}
        best = last.get("best")
        self.best = (float(best[0]), int(best[1])) if best else None
        self.since_best = int(last.get("since_best", 0))
        self.held_flat = {str(k): int(v) for k, v in (last.get("flat") or {}).items()}
        self.mark, self.held_best = None, {}
        for row in kept:  # the scores the counts run from are not in the rows: read again as _summarise does
            held = {} if row.get("first") else row.get("held") or {}
            for c, v in held.items():
                if v is None:
                    continue
                if c == SUBJECT and (self.mark is None or v > self.mark + STALL):
                    self.mark = v
                if c in REGIONS and (c not in self.held_best or v > self.held_best[c] + STALL):
                    self.held_best[c] = v
        if self.stage_after < int(last["step"]):  # the last sweep left counted for the stage that runs now
            mark = last.get("stage_mark")
            self.stage_mark = None if mark is None else float(mark)
            self.stage_since = int(last.get("stage_since", 0))
        else:
            self.stage_mark, self.stage_since = None, 0
        if self.counted_from > step:
            self.counted_from = -1  # (this run comes to it again)
        elif self.counted_from >= int(last["step"]):  # the counts began again after the last sweep left
            self.since_best = self.stage_since = 0
        return True

    def _save(self) -> None:
        data = {"sigmas": list(self.sigmas), "base": self.base, "latest": self.latest, "cursor": self.cursor, "late": self.late,
                "held": [p["key"] for p in self.probes if p["held"]], "history": self.history[-400:],
                "best": list(self.best) if self.best else None, "mark": self.mark, "since_best": self.since_best,
                "counted_from": self.counted_from, "held_best": self.held_best, "held_flat": self.held_flat}
        if self.side is not None:
            data["side"] = self.side
        if self.stages:
            data.update(stage_mark=self.stage_mark, stage_since=self.stage_since, stage_after=self.stage_after)
        from .atomic import writing  # here, not at the top: atomic loads PyTorch, which this module leaves to callers

        with contextlib.suppress(OSError), writing(self.job_dir / self.state_name) as tmp:  # whole: a resumed run reads it
            tmp.write_text(json.dumps(data), encoding="utf-8")

    # ------------------------------------------------------------ schedule
    def due(self, step: int, last: bool = False) -> bool:
        if self.failed or not self.probes or step == self.last_step:
            return False
        return step >= self.next_step or last

    def chosen(self) -> list[dict]:
        """This sweep's pictures: every held-out one, every one without a first sweep yet, and of the rest all of
        them or the next `rotate` in turn."""
        held = [p for p in self.probes if p["held"]]
        train = [p for p in self.probes if not p["held"]]
        new = [p for p in train if p["key"] not in self.base]
        old = [p for p in train if p["key"] in self.base]
        if self.rotate and len(old) > self.rotate:
            n, start = len(old), self.cursor % len(old)
            old = (old + old)[start:start + self.rotate]
            self.cursor = (start + self.rotate) % n
        return held + new + old

    # ------------------------------------------------------------ the sweep
    def run(self, step: int, epoch: float, model, device, averaged=None) -> dict | None:
        """One sweep; its summary, or None after a failure (which turns the sweeps off, never the run)."""
        if self.failed or not self.probes:
            return None
        t0 = time.time()
        try:
            chosen = self.chosen()
            readings = self._forward(model, device, chosen, averaged)
        except Exception as e:  # noqa: BLE001
            self.fail(step, e)
            return None
        finally:
            self.last_step = step
            self.next_step = step + self.every
        return self.record(step, epoch, [pr["key"] for pr in chosen], readings, time.time() - t0)

    def begin(self, step: int) -> list[dict]:
        """A sweep of `step` that is computed elsewhere (probe_async's second GPU): its pictures, with the schedule
        moved on now, so due() does not fire again while it is out. record() takes the readings when they are in."""
        chosen = self.chosen()
        self.last_step = step
        self.next_step = step + self.every
        return chosen

    def restart_patience(self) -> None:
        """The sweeps without a better score count from zero again, in the saved state too (a resume reads it): the
        run's count and the resolution stage's (the last timestep type began, at count_after: the early stops count
        from here)."""
        self.since_best, self.counted_from = 0, self.count_after
        self.stage_since = 0
        self._save()

    def new_stage(self, step: int, last: bool = False) -> None:
        """A resolution stage begins at `step` (step_up_holdout): its mark and its count start over, in the saved
        state too, and a sweep read at `step` or earlier (one that comes in late) counts nothing for it. last: it is
        the highest resolution."""
        self.stage_mark, self.stage_since, self.stage_after, self.last_stage = None, 0, int(step), bool(last)
        self._save()

    def fail(self, step: int, e) -> None:
        """A sweep failed: the sweeps are off for the rest of the run, training goes on."""
        self.failed = True
        log.warning("Region sweep failed at step %d, so the sweeps are off for the rest of this run; training "
                    "goes on (%s: %s)", step, type(e).__name__, str(e)[:200])
        log.debug("region sweep error", exc_info=True)

    def record(self, step: int, epoch: float, keys: list[str], readings: dict, seconds: float) -> dict:
        """What follows a sweep's readings, wherever they were computed: each picture's reading against its own
        first sweep, the summary row, the log and the saved state. Its summary."""
        for key in keys:
            self._record(key, readings[key], step)
        row = self._summarise(step, epoch, len(keys), seconds)
        row.update(self.extra)  # (a race configuration's name and index)
        self.history.append(row)
        if self.log_end is not None:
            drop_rows_after(self.job_dir / self.log_name, self.log_end)
            self.log_end = None
        with contextlib.suppress(OSError):
            with open(self.job_dir / self.log_name, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        self._save()
        return row

    def _forward(self, model, device, chosen: list[dict], averaged) -> dict:
        """key -> per noise level [losses, cells] (COLUMNS order) at the fixed noise."""
        return forward_readings(model, device, chosen, averaged, self.sigmas, self.reader)

    def _record(self, key: str, rows: list, step: int) -> None:
        """A picture's reading against its own first sweep: the learned share per region (the mean over the noise
        levels) and, for the background and the clothes, the contrast with its subject."""
        if key not in self.base:
            self.base[key] = rows
        base = self.base[key]
        learned, contrast = {}, {}
        j_subject = COLUMNS.index(SUBJECT)
        for j, c in enumerate(COLUMNS):
            left = [rows[i][0][j] / base[i][0][j] for i in range(len(self.sigmas))
                    if base[i][1][j] >= MIN_CELLS and base[i][0][j] > 0]
            if left:
                learned[c] = round(1.0 - sum(left) / len(left), 5)
        for p in PROTECTED:
            j = COLUMNS.index(p)
            ratios = []
            for i in range(len(self.sigmas)):
                b, r = base[i], rows[i]
                if min(b[1][j], b[1][j_subject]) < MIN_CELLS or min(b[0][j], b[0][j_subject], r[0][j_subject]) <= 0:
                    continue
                ratios.append((r[0][j] / b[0][j]) / (r[0][j_subject] / b[0][j_subject]))
            if ratios:
                contrast[p] = round(sum(ratios) / len(ratios), 5)
        self.latest[key] = {"step": int(step), "learned": learned, "contrast": contrast}

    def _mean(self, held: bool) -> dict:
        """The mean learned share per region over the held-out (or the training) pictures swept so far."""
        out = {}
        keys = [p["key"] for p in self.probes if p["held"] == held and p["key"] in self.latest]
        for c in COLUMNS:
            vals = [self.latest[k]["learned"][c] for k in keys if c in self.latest[k]["learned"]]
            out[c] = round(sum(vals) / len(vals), 5) if vals else None
        return out

    def _summarise(self, step: int, epoch: float, swept: int, seconds: float) -> dict:
        train, held = self._mean(False), self._mean(True)
        gap = {c: (round(train[c] - held[c], 5) if train[c] is not None and held[c] is not None else None)
               for c in COLUMNS}
        first = len(self.history) == 0
        new_best = False
        score = held.get(SUBJECT)
        if score is not None and not first:  # (the first sweep is the start: nothing learned, nothing to keep)
            # The best (the chart's marker, holdout_track_best's checkpoint) is the highest score: a sweep reads at
            # fixed noise, so any rise is the weights. Only the stop waits for a rise of more than STALL, counted from
            # the score at the last such rise, so a slow creep of 0.1 points a sweep neither stops the run nor leaves
            # the best behind (with one band for both, a creep under STALL kept an early sweep as the best).
            if self.best is None or score > self.best[0]:
                self.best, new_best = (score, int(step)), True
            if self.mark is None or score > self.mark + STALL:
                self.mark, self.since_best = score, 0
            elif step > self.count_after:
                self.since_best += 1
            if self.stages and step > self.stage_after:  # the same rise, counted from the stage's own start
                if self.stage_mark is None or score > self.stage_mark + STALL:
                    self.stage_mark, self.stage_since = score, 0
                elif not self.last_stage or step > self.count_after:  # (a step-up is no early stop)
                    self.stage_since += 1
        for c in REGIONS:  # per region: has the held-out reading stopped getting better?
            v = held.get(c)
            if v is None or first:
                continue
            if c not in self.held_best or v > self.held_best[c] + STALL:
                self.held_best[c], self.held_flat[c] = v, 0
            else:
                self.held_flat[c] = self.held_flat.get(c, 0) + 1
        return {"step": int(step), "epoch": round(float(epoch), 3), "train": train, "held": held, "gap": gap,
                "first": first, "swept": swept, "pictures": len([p for p in self.probes if not p["held"]]),
                "held_pictures": len([p for p in self.probes if p["held"]]), "seconds": round(seconds, 2),
                "new_best": new_best, "best": list(self.best) if self.best else None, "since_best": self.since_best,
                "flat": dict(self.held_flat), "late": self.late,
                "stop": bool(self.patience and self.best is not None and self.since_best >= self.patience
                             and not self.hold_stop and step > self.count_after),
                **({"stage_since": self.stage_since, "stage_mark": self.stage_mark,
                    "stage_counts": bool(score is not None and not first and step > self.stage_after)}
                   if self.stages else {})}

    # ------------------------------------------------------------ for the region watch and its steering
    def contrasts(self) -> dict[str, dict[str, float]]:
        """key -> {protected region: its contrast with the subject since the first sweep} for the training pictures
        swept so far (1 = as at the start, under 1 = learned faster than the subject)."""
        return {p["key"]: dict(self.latest[p["key"]]["contrast"]) for p in self.probes
                if not p["held"] and p["key"] in self.latest and self.latest[p["key"]]["contrast"]}


def learned_by_picture(sweep: "RegionSweep") -> dict[str, dict[str, float]]:
    """key -> {region: learned share since its first sweep} for the training pictures swept so far."""
    return {p["key"]: {c: v for c, v in sweep.latest[p["key"]]["learned"].items() if c in REGIONS}
            for p in sweep.probes if not p["held"] and p["key"] in sweep.latest}


def describe(row: dict) -> str:
    """One line for the log and the WebUI from a sweep's summary."""
    def shares(d):
        return ", ".join(f"{c} {100 * d[c]:.0f}%" for c in REGIONS if d.get(c) is not None)

    if row.get("first"):
        return (f"first sweep of {row.get('swept', 0)} pictures ({row.get('seconds', 0):.1f}s): the start every later "
                "one is measured from")
    text = f"training pictures learned {shares(row['train'])}" if row.get("pictures") else ""
    if row.get("held_pictures"):
        text += (" | " if text else "") + f"held-out pictures learned {shares(row['held'])}"
        gap = row.get("gap") or {}
        if gap.get(SUBJECT) is not None:
            text += f" | subject gap {100 * gap[SUBJECT]:+.0f} points"
        if row.get("best"):
            text += f" | held-out subject best {100 * row['best'][0]:.0f}% at step {row['best'][1]}"
    if row.get("late"):
        text += " | first sweep taken after a resume, so this counts from there"
    return text + f" ({row.get('swept', 0)} pictures, {row.get('seconds', 0):.1f}s)"


def read(job_dir, tag: str = "") -> dict | None:
    """A job's saved sweep state (region_sweep.json, or a race configuration's region_sweep.<tag>.json), or None."""
    try:
        return json.loads((Path(job_dir) / file_names(tag)[0]).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
