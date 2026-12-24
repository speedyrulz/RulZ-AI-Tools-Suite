"""Probes and scores for a training run (RulZ Music Trainer 0.4.0).

With a `probes` section in the run config, every sample set is a probe set: each probe is rendered at each seed and the
renders are scored against the training songs, the held-out songs and the probe's own prompt. Nothing here picks a
"best" step: the numbers (with their seed spread) are shown and the user decides. The same goes for the loss on the
held-out songs, which rulzmusic.heldout measures and `probes_state.json` keeps as `held_loss`.

Probes: `in_style` (the first training song's caption and lyrics), `instrumental` (the same caption,
"[Instrumental]"), `neutral` (a fixed caption with no dataset words: its drift toward the training songs is the
measurable sign of the LoRA learning the style), `held_out_<n>` (each held-out song's own prompt) and the user's own
`samples.prompts` as `custom_<name>`.

Held-out songs: `held_out_songs` resolves the config list, then `.rulz_dataset.json`'s "held_out", then the automatic
pick (`choose_held_out`: stable per song, so adding a song never reshuffles the others).

The scorer models (CLAP, Whisper, Audiobox aesthetics, the memorization check) are imported and loaded lazily; a
scorer that fails is logged and its fields stay null, the run never fails because of scoring.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .prep.store import atomic_write, dataset_lock

log = logging.getLogger("rulzmusic")

SCORES = ("clap", "memorization", "lyrics", "aesthetics")
DEFAULT_SEEDS = (42, 7, 1234, 99)
DEFAULT_NEUTRAL = "acoustic folk song with a solo singer and guitar"
INSTRUMENTAL = "[Instrumental]"
STATE_NAME = "probes_state.json"
DATASET_FILE = ".rulz_dataset.json"
HELD_OUT_MODULO = 8  # a song is held out when its hash mod 8 is 0 (1 in 8)
MIN_SONGS = 6  # a smaller folder holds nothing out
STATE_VERSION = 1
CACHE_LOCK_TIMEOUT = 5.0  # seconds to wait for a busy dataset before the reference cache is not written
# the loss on held-out songs (rulzmusic.heldout measures it, rulzmusic.estimate counts its time)
LOSS_SONGS = 4  # measured on at most this many
LOSS_INTERVAL = 25  # steps between two checks at least, besides those at a save or a sample set
LOSS_SHARE = 0.10  # of the run's time: above it every second check still to come is left out


# ---------------------------------------------------------------------------------------------------- settings

@dataclasses.dataclass
class ProbeSettings:
    """The `probes` section."""

    seeds: list = dataclasses.field(default_factory=lambda: list(DEFAULT_SEEDS))
    held_out: list | None = None  # None: the dataset file's list, else the automatic pick
    neutral: str = DEFAULT_NEUTRAL
    scores: list = dataclasses.field(default_factory=lambda: list(SCORES))
    device: str = "auto"  # auto: the training device; or cpu

    def __post_init__(self) -> None:
        if (not isinstance(self.seeds, list) or not self.seeds or len(set(self.seeds)) != len(self.seeds)
                or not all(isinstance(s, int) and not isinstance(s, bool) for s in self.seeds)):
            raise ValueError("probes.seeds must be a non-empty list of different whole numbers")
        if self.held_out is not None and (not isinstance(self.held_out, list)
                                          or not all(isinstance(p, str) for p in self.held_out)):
            raise ValueError("probes.held_out must be null or a list of song paths")
        if not isinstance(self.neutral, str) or not self.neutral.strip():
            raise ValueError("probes.neutral must be a caption")
        if not isinstance(self.scores, list) or not all(isinstance(s, str) for s in self.scores):
            raise ValueError("probes.scores must be a list of score names")
        unknown = sorted(set(self.scores) - set(SCORES))
        if unknown:
            raise ValueError(f"unknown probes.scores: {', '.join(unknown)} (expected {', '.join(SCORES)})")
        if self.device not in ("auto", "cpu"):
            raise ValueError("probes.device must be auto or cpu")

    @classmethod
    def from_dict(cls, d: dict | None) -> "ProbeSettings":
        d = {} if d is None else d
        if not isinstance(d, dict):
            raise ValueError("probes must be a mapping")
        unknown = sorted(set(d) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise ValueError(f"unknown probes keys: {', '.join(unknown)}")
        return cls(**d)


# ---------------------------------------------------------------------------------------------------- held-out songs

def _rels(dataset: str | Path) -> list[str]:
    """Relative POSIX paths of the dataset's songs, sorted (hidden files and folders skipped)."""
    from .runsettings import scan_dataset

    root = Path(dataset)
    return [p.relative_to(root).as_posix() for p in scan_dataset(root)]


def _hash(rel: str) -> int:
    return int(hashlib.sha256(rel.encode("utf-8", "surrogatepass")).hexdigest(), 16)


def _excluded(dataset: str | Path, exclude: list[str] | None) -> set[str]:
    from .runsettings import song_edits

    return set(song_edits(dataset, exclude, {})[0])


def _duplicate_songs(dataset: str | Path, excluded: set[str]) -> set[str]:
    """Songs in a visible duplicate pair, not counting pairs with an excluded song; no report (or a broken one) gives
    none."""
    try:
        from .prep import duplicates

        pairs = duplicates.visible_pairs(duplicates.load_report(dataset))
        return {name for p in pairs for name in (p["a"], p["b"]) if not {p["a"], p["b"]} & excluded}
    except Exception as e:  # the duplicate report is optional
        log.debug("no duplicate report for the held-out pick: %s", e)
        return set()


def choose_held_out(dataset: str | Path, exclude: list[str] | None = None) -> list[str]:
    """The automatic held-out pick among the songs that are not excluded (`exclude`; None: the dataset file's). A song
    is held out when `sha256(rel) % 8 == 0` (so the others never change when a song is added), there are 6 or more songs
    and the song is in no visible duplicate pair. When that picks none, the song with the smallest hash is held out. At
    least one song always stays for training."""
    excluded = _excluded(dataset, exclude)
    rels = [r for r in _rels(dataset) if r not in excluded]
    if len(rels) < MIN_SONGS:
        return []
    duplicated = _duplicate_songs(dataset, excluded)
    eligible = [r for r in rels if r not in duplicated]
    picked = [r for r in eligible if _hash(r) % HELD_OUT_MODULO == 0]
    if not picked and eligible:
        picked = [min(eligible, key=_hash)]
    if len(picked) >= len(rels):  # never all of them
        picked = sorted(picked, key=_hash)[:-1]
    return sorted(picked)


def dataset_held_out(dataset: str | Path) -> list[str] | None:
    """The list in `.rulz_dataset.json` ("held_out"), or None when the file or the key is missing or malformed."""
    path = Path(dataset) / DATASET_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig") or "{}")
    except (OSError, ValueError):
        return None
    value = data.get("held_out") if isinstance(data, dict) else None
    if isinstance(value, list) and all(isinstance(p, str) for p in value):
        return list(value)
    return None


def held_out_explicit(dataset: str | Path, config_value: list | None) -> bool:
    """True when the user (config or dataset file) named the held-out list rather than leaving it automatic."""
    return config_value is not None or dataset_held_out(dataset) is not None


def held_out_songs(dataset: str | Path, config_value: list | None = None, exclude: list[str] | None = None) -> list[str]:
    """The held-out songs: the config list, else `.rulz_dataset.json`'s "held_out", else the automatic pick. Paths
    that are not songs of the dataset any more are ignored, and so are excluded songs (`exclude`: the config's list;
    None: the dataset file's)."""
    chosen = config_value if config_value is not None else dataset_held_out(dataset)
    if chosen is None:
        return choose_held_out(dataset, exclude)
    songs = set(_rels(dataset)) - _excluded(dataset, exclude)
    seen: list[str] = []
    for p in chosen:
        rel = str(p).replace("\\", "/")
        if rel in songs and rel not in seen:
            seen.append(rel)
    return sorted(seen)


def resume_held_out(dataset: str | Path, config_value: list | None, state: dict | None,
                    exclude: list[str] | None = None) -> list[str]:
    """The held-out songs of a run that continues another one. `state` is that run's `probes_state.json` (read_state);
    without one this is `held_out_songs`. The earlier run's list is kept, less the songs that are gone or excluded
    (`exclude`, as in held_out_songs), and songs the user has named as held out since then are added. A ValueError when
    the user named a list (config or dataset file) that now leaves one of the earlier run's held-out songs in training.
    The trainer and the Monitor's Continue dialog both ask here, so that the dialog refuses exactly what the run
    would."""
    resolved = held_out_songs(dataset, config_value, exclude)
    if state is None:
        return resolved
    songs = set(_rels(dataset)) - _excluded(dataset, exclude)
    held = [h for h in state["held_out"] if h in songs]  # a song deleted or excluded since then is simply gone
    if held_out_explicit(dataset, config_value):
        back = [h for h in held if h not in resolved]
        if back:
            raise ValueError(f"cannot resume: held-out song(s) {', '.join(back)} would now be trained on; the run "
                             "being continued held them out (keep them in probes.held_out or the Dataset page's "
                             "Held out ticks)")
        added = [h for h in resolved if h not in held]
        if added:
            log.warning("also holding out %s from now on (the run being continued may have trained on them)",
                        ", ".join(added))
            held = sorted([*held, *added])
    elif resolved != held:
        log.info("resuming with the held-out songs of the earlier run (%d), not the current automatic pick", len(held))
    return held


def loss_check_steps(steps: int, every: Iterable[int]) -> tuple[list[int], list[int]]:
    """When a run of `steps` steps measures the loss on its held-out songs: every how many steps, and at which ones.
    `every`: the steps between saves and between sample sets, where a check is made too (0: none)."""
    each = sorted({n for n in (max(LOSS_INTERVAL, steps // 20), *every, steps) if n > 0})
    return each, sorted({0, *(s for n in each for s in range(n, steps + 1, n))})


# ---------------------------------------------------------------------------------------------------- probe prompts

def is_instrumental_text(lyrics: str | None) -> bool:
    return (lyrics or "").strip() in ("", INSTRUMENTAL)


def probe_prompts(dataset: str | Path, stage: Any, settings: ProbeSettings, train_rels: list[str],
                  held_out: list[str], audio_source: str, custom: list[dict] | None = None) -> list[dict]:
    """The probes of one set, each {"name", "id", "caption", "lyrics", "own"} (`own`: the held-out song's path, else
    None). `id` is what the step-0 baseline is keyed by: the name, but for a held-out probe the song's path, so a
    renumbered `held_out_<n>` never meets another song's baseline. The same list is rendered at every seed."""
    from .runsettings import read_sidecars

    root = Path(dataset)
    caption_of = getattr(stage, "sample_caption", None)  # the stage may apply the item's custom tag

    def caption(item: dict) -> str:
        return caption_of(item) if callable(caption_of) else item.get("caption", "")

    supports_lyrics = getattr(stage, "supports_lyrics", True)
    instrumental = audio_source == "instrumental" or not supports_lyrics
    first = read_sidecars(root / train_rels[0]) if train_rels else {}
    text = caption(first)
    prompts = [{"name": "in_style", "id": "in_style", "caption": text,
                "lyrics": INSTRUMENTAL if instrumental else first.get("lyrics", ""), "own": None},
               {"name": "instrumental", "id": "instrumental", "caption": text, "lyrics": INSTRUMENTAL, "own": None},
               {"name": "neutral", "id": "neutral", "caption": settings.neutral, "lyrics": INSTRUMENTAL, "own": None}]
    for n, rel in enumerate(held_out, 1):
        item = read_sidecars(root / rel)
        prompts.append({"name": f"held_out_{n}", "id": f"held_out:{rel}", "caption": caption(item),
                        "lyrics": INSTRUMENTAL if instrumental else item.get("lyrics", ""), "own": rel})
    used = {p["name"] for p in prompts}
    for p in custom or []:
        base = name = f"custom_{p.get('name') or 'prompt'}"
        n = 2
        while name in used:  # two prompts of one name (or without one) are two probes, each with its own baseline
            name, n = f"{base}_{n}", n + 1
        used.add(name)
        prompts.append({"name": name, "id": name, "caption": p.get("caption", ""),
                        "lyrics": INSTRUMENTAL if not supports_lyrics else p.get("lyrics", ""), "own": None})
    if not supports_lyrics:
        prompts = [p for p in prompts if p["name"] != "instrumental"]
    return prompts


def prompts_from_state(state: dict | None, held_out: list[str]) -> list[dict] | None:
    """The probes of the run a state file belongs to, so a resumed run compares like with like (the captions, lyrics
    and held-out songs of the step-0 baseline). Probes of a held-out song that is gone are dropped. None when the
    state has no usable list (the caller builds the probes from the dataset)."""
    raw = (state or {}).get("prompts")
    if not isinstance(raw, list) or not raw:
        return None
    out = []
    for p in raw:
        if not (isinstance(p, dict) and isinstance(p.get("name"), str) and isinstance(p.get("caption"), str)
                and isinstance(p.get("lyrics"), str)):
            return None
        own = p.get("own")
        if own is not None and own not in held_out:
            continue
        out.append({"name": p["name"], "id": p.get("id") or p["name"], "caption": p["caption"],
                    "lyrics": p["lyrics"], "own": own})
    return out or None


# ---------------------------------------------------------------------------------------------------- the maths

def _plain(x: Any) -> Any:
    """JSON-safe copy: numpy numbers and arrays become Python numbers and lists; nan and inf become None."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 and math.isfinite(n) else v


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    """Mean and sample standard deviation (n - 1) over seeds; (None, None) with no values, spread 0 for one."""
    if not values:
        return None, None
    mean = float(np.mean(values))
    return mean, (float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)


def _by_seed(rows: list[tuple[int, float]]) -> list[float]:
    """Per-seed values from (seed, value) pairs: the mean of each seed's values, in seed order."""
    seeds: dict[int, list[float]] = {}
    for seed, value in rows:
        seeds.setdefault(seed, []).append(value)
    return [float(np.mean(v)) for _, v in sorted(seeds.items())]


def summarize(step: int, scores: list[dict], baseline: dict, memorization_lyric_threshold: float = 0.3) -> dict:
    """The per-step summary of the `scores` of one probe set. Each number is the mean over seeds of the per-seed
    value, with `<name>_spread` the standard deviation over seeds (n - 1; 0 for one seed).

    - drift: the neutral probe's style_train minus its step-0 value (`baseline[probe][seed]["style_train"]`)
    - held_out: the mean style_held_out of the held_out_<n> probes
    - wer_change: the mean WER of the lyric probes minus their step-0 WER
    - pq: the mean aesthetics PQ
    - flagged: the renders memorization flagged, with the track"""
    def base(probe: str, seed: int, key: str):
        return ((baseline.get(probe) or {}).get(str(seed)) or {}).get(key)

    def pid(r: dict) -> str:
        return r.get("probe_id") or r["probe"]

    drift = [(r["seed"], r["style_train"] - base("neutral", r["seed"], "style_train")) for r in scores
             if pid(r) == "neutral" and r.get("style_train") is not None
             and base("neutral", r["seed"], "style_train") is not None]
    held = [(r["seed"], r["style_held_out"]) for r in scores
            if r["probe"].startswith("held_out_") and r.get("style_held_out") is not None]
    wer = [(r["seed"], r["wer"] - base(pid(r), r["seed"], "wer")) for r in scores
           if r.get("wer") is not None and base(pid(r), r["seed"], "wer") is not None]
    pq = [(r["seed"], r["aesthetics"]["PQ"]) for r in scores
          if isinstance(r.get("aesthetics"), dict) and r["aesthetics"].get("PQ") is not None]
    out: dict[str, Any] = {"step": int(step)}
    for key, rows in (("drift", drift), ("held_out", held), ("wer_change", wer), ("pq", pq)):
        out[key], out[f"{key}_spread"] = _mean_std(_by_seed(rows))
    flagged = []
    for r in scores:
        if r.get("flagged"):
            lyric = r.get("lyrics") is not None and r["lyrics"] >= memorization_lyric_threshold
            flagged.append({"probe": r["probe"], "seed": r["seed"],
                            "track": (r.get("lyrics_track") if lyric else r.get("melody_track"))
                            or r.get("melody_track") or r.get("lyrics_track")})
    out["flagged"] = flagged
    return _plain(out)


# ---------------------------------------------------------------------------------------------------- the state file

def state_path(output_dir: str | Path) -> Path:
    """`probes_state.json` next to the checkpoints (`<output_dir>/checkpoints/`): the latest state of the run, for a
    person looking; resuming reads the copy inside the checkpoint instead."""
    return Path(output_dir) / "checkpoints" / STATE_NAME


def checkpoint_state_path(checkpoint: str | Path) -> Path:
    """`probes_state.json` inside a checkpoint folder: the state as it was when that checkpoint was written."""
    return Path(checkpoint) / STATE_NAME


def resume_state_path(resume_from: str | Path) -> Path | None:
    """The state file to resume from: only the one inside the checkpoint being continued (the output folder's own
    file is replaced by every later run there, so it says nothing about this checkpoint). None when it has none."""
    path = checkpoint_state_path(resume_from)
    return path if path.is_file() else None


def read_state(path: str | Path) -> dict | None:
    """The state file, or None when it is missing or malformed (a baseline is then not available)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("held_out"), list) or not isinstance(data.get("seeds"), list):
        return None
    data.setdefault("baseline", {})
    return data


def write_state(path: str | Path, state: dict) -> None:
    """Write the state file whole (temporary file, then replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(_plain(state)).encode("utf-8"))


# ---------------------------------------------------------------------------------------------------- the scorer

def default_factories(hf_cache_dir: str | None = None) -> dict[str, Callable[[str], Any]]:
    """How the real scorers are built: each `device -> scorer`, importing and downloading only when called."""
    def clap(device: str):
        from .prep import duplicates as dup
        from .prepare import download_model
        from .scores.clap import ClapScorer

        return ClapScorer(download_model(dup.CLAP_REPO, hf_cache_dir, dup.CLAP_DOWNLOAD_PATTERNS), device)

    def lyrics(device: str):
        from .scores.lyrics import LyricScorer

        return LyricScorer(device, hf_cache_dir)

    def aesthetics(device: str):
        from .prepare import download_model
        from .scores.aesthetics import AESTHETICS_DOWNLOAD_PATTERNS, AESTHETICS_REPO, AestheticsScorer

        return AestheticsScorer(download_model(AESTHETICS_REPO, hf_cache_dir, AESTHETICS_DOWNLOAD_PATTERNS), device)

    return {"clap": clap, "lyrics": lyrics, "aesthetics": aesthetics}


def _check_npz(path: Path) -> None:
    """MT (review fix): refs.npz may come from another machine. np.savez stores members uncompressed, so a
    compressed member is refused, and every array's header must not claim more data than its member holds (numpy
    allocates the claimed shape before it reads). Raises ValueError."""
    import zipfile

    try:
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                if info.compress_type != zipfile.ZIP_STORED:
                    raise ValueError(f"refs.npz: {info.filename} is compressed")
                if not info.filename.endswith(".npy"):
                    raise ValueError(f"refs.npz: {info.filename} is not an array")
                with zf.open(info) as f:
                    version = np.lib.format.read_magic(f)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(f)
                    elif version in ((2, 0), (3, 0)):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(f)
                    else:
                        raise ValueError(f"refs.npz: {info.filename} has an unknown format")
                if dtype.hasobject:
                    raise ValueError(f"refs.npz: {info.filename} holds objects")
                if math.prod(shape) * dtype.itemsize > info.file_size:
                    raise ValueError(f"refs.npz: {info.filename} claims more data than it holds")
    except (OSError, zipfile.BadZipFile) as e:
        raise ValueError(f"refs.npz cannot be read: {e}") from None


def _file_stat(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


class _ReferenceAudio:
    """One reference song's audio: read when a score first needs it, then shared by the others. `stat` is the file's
    (size, mtime_ns) from before it was read."""

    def __init__(self, scorer: "Scorer", rel: str) -> None:
        self._scorer = scorer
        self._result: tuple[np.ndarray, int] | None = None
        self._error: Exception | None = None
        try:
            self.path = scorer._reference_path(rel)
        except Exception as e:  # a song outside the dataset has no stem: every read says so
            self.path, self._error = Path(rel), e
        self.stat = _file_stat(self.path) if self._error is None else None

    def read(self) -> tuple[np.ndarray, int]:
        if self._error is not None:
            raise self._error
        if self._result is None:
            try:
                self._result = self._scorer._audio(self.path)
            except Exception as e:
                self._error = e
                raise
        return self._result


class Scorer:
    """Scores the renders of a probe set. Models load lazily and once, and move to the CPU after every set.

    `factories` maps "clap", "lyrics" and "aesthetics" to `device -> scorer` (tests inject fakes); `memorization` is
    the module of rulzmusic.scores.memorization (or a fake); `clap_module` likewise for rulzmusic.scores.clap's
    `song_vector`, `style_similarity` and `prompt_match`; `load_audio(path) -> (mono wave, sr)`.
    `baseline` is the step-0 data of the run (`{probe: {str(seed): {"vector", "wer", "style_train"}}}`): empty at
    the start of a fresh run, where the first set fills it.
    """

    def __init__(self, dataset: str | Path, settings: ProbeSettings, *, train_rels: list[str], held_out: list[str],
                 audio_source: str = "mix", device: str = "cpu", hf_cache_dir: str | None = None,
                 factories: dict[str, Callable[[str], Any]] | None = None, memorization: Any = None,
                 load_audio: Callable[[Path], tuple[np.ndarray, int]] | None = None,
                 baseline: dict | None = None, clap_module: Any = None, supports_lyrics: bool = True) -> None:
        self.dataset = Path(dataset)
        self.settings = settings
        self.train_rels, self.held_out = list(train_rels), list(held_out)
        self.instrumental = audio_source == "instrumental"
        self.supports_lyrics = supports_lyrics
        self.device = device
        self.factories = factories if factories is not None else default_factories(hf_cache_dir)
        self._memorization = memorization
        self._load_audio = load_audio
        self._clap_mod = clap_module
        self.baseline: dict = baseline if baseline is not None else {}
        self.prompts: list[dict] = []  # the probes of a set (probe_prompts), set by the caller
        self.models: dict[str, Any] = {}
        self.broken: set[str] = set()
        self.refs_ready = False
        self._cache_writable = True  # until a write into the dataset's cache fails
        self.train_vectors: list[np.ndarray] = []
        self.held_vectors: dict[str, np.ndarray] = {}
        self.tracks: dict[str, np.ndarray] = {}
        self.lyrics: dict[str, str] = {}
        self._text_vectors: dict[str, np.ndarray] = {}

    # ---- plumbing
    def wants(self, name: str) -> bool:
        return name in self.settings.scores and name not in self.broken

    def _fail(self, name: str, what: str, error: BaseException) -> None:
        log.warning("score %s: %s failed (%s: %s); its values stay empty", name, what, type(error).__name__, error)

    def _audio(self, path: Path) -> tuple[np.ndarray, int]:
        if self._load_audio is None:
            from .prepare import load_audio

            self._load_audio = load_audio
        return self._load_audio(Path(path))

    def _clap_module(self):
        if self._clap_mod is None:
            from .scores import clap

            self._clap_mod = clap
        return self._clap_mod

    def _mem(self):
        if self._memorization is None:
            from .scores import memorization

            self._memorization = memorization
        return self._memorization

    def _model(self, name: str):
        """The scorer model `name`, built on first use; None when it is switched off or failed to load."""
        if not self.wants(name):
            return None
        if name not in self.models:
            try:
                self.models[name] = self.factories[name](self.device)
            except Exception as e:
                self.broken.add(name)
                self._fail(name, "loading", e)
                return None
        return self.models[name]

    def _move(self, device: str, only: str | None = None) -> None:
        if self.device == "cpu":
            return
        for name, model in list(self.models.items()):
            if only is not None and name != only:
                continue
            try:
                model.to(device)
            except Exception as e:
                self._fail(name, f"moving to {device}", e)

    def offload(self) -> None:
        """Move every loaded model to the CPU and give the freed GPU memory back (training takes the GPU back)."""
        self._move("cpu")
        if self.models and str(self.device).startswith("cuda"):
            import torch

            torch.cuda.empty_cache()

    def _use(self, name: str) -> None:
        """Have only the model `name` on the device: the scorers take turns (together they are over 4 GB, beside the
        model in training). One that is not loaded yet loads there when it is first needed."""
        self.offload()
        if name in self.models:
            self._move(self.device, only=name)

    def close(self) -> None:
        for name, model in self.models.items():
            try:
                model.close()
            except Exception as e:
                self._fail(name, "closing", e)
        self.models.clear()

    def _reference_path(self, rel: str) -> Path:
        path = self.dataset / rel
        if self.instrumental:
            from .prep.stems import stem_path

            path = stem_path(self.dataset, path, "instrumental")
        return path

    # ---- the reference songs
    def prepare_references(self) -> None:
        """Read the reference songs once: CLAP song vectors (training and held out), chroma and lyrics of the training
        songs. A part that fails is logged and left empty."""
        if self.refs_ready:
            return
        self.refs_ready = True
        clap = self._model("clap")
        clap_mod = self._clap_module() if clap is not None else None
        mem = None
        if self.wants("memorization"):
            try:
                mem = self._mem()
            except Exception as e:
                self._fail("memorization", "loading", e)
                self.broken.add("memorization")
        # one song at a time, decoded once at most; one unreadable song is skipped, not the whole score
        for rel, training in [*((r, True) for r in self.train_rels), *((r, False) for r in self.held_out)]:
            if clap is None and (mem is None or not training):
                continue
            audio = _ReferenceAudio(self, rel)
            if clap is not None:
                try:
                    vector = clap_mod.song_vector(self._reference_windows(rel, clap, audio))
                    if rel in self.held_out:
                        self.held_vectors[rel] = vector
                    else:
                        self.train_vectors.append(vector)
                except Exception as e:
                    log.warning("score clap: reference song %s skipped (%s: %s)", rel, type(e).__name__, e)
            if mem is not None and training:
                try:
                    self.tracks[rel] = self._reference_chroma(rel, mem, audio)
                except Exception as e:
                    log.warning("score memorization: reference song %s skipped (%s: %s)", rel, type(e).__name__, e)
        if clap is not None and not self.train_vectors:
            log.warning("score clap: no readable training song, the CLAP scores stay empty")
            self.broken.add("clap")
            self.held_vectors = {}
        if mem is not None:
            if not self.tracks:
                log.warning("score memorization: no readable training song, the memorization check stays empty")
                self.broken.add("memorization")
            if self.tracks and not self.instrumental and self.supports_lyrics:
                from .runsettings import read_sidecars

                for rel in self.tracks:
                    try:
                        self.lyrics[rel] = read_sidecars(self.dataset / rel).get("lyrics", "")
                    except Exception as e:
                        log.warning("score memorization: lyrics of %s skipped (%s)", rel, e)

    def _reference_windows(self, rel: str, clap, audio: "_ReferenceAudio") -> np.ndarray:
        if self.instrumental:  # the duplicate check's cache is keyed to the original file
            return clap.windows(*audio.read())
        song = self.dataset / rel
        try:
            from .prep import duplicates

            cached = duplicates.cached_embedding(self.dataset, song)
            if cached is not None:
                return cached
        except Exception as e:
            log.debug("no cached CLAP embedding for %s: %s", rel, e)
        windows = clap.windows(*audio.read())
        rows = np.asarray(windows)
        if rows.dtype.kind == "f" and rows.ndim == 2 and np.isfinite(rows).all():
            self._keep(rel, audio, lambda stat: duplicates.save_embedding(self.dataset, song, rows, source_stat=stat))
        return windows

    def _reference_chroma(self, rel: str, mem, audio: "_ReferenceAudio") -> np.ndarray:
        from .prep import chroma_cache
        from .scores import memorization

        source = "instrumental" if self.instrumental else "mix"
        cacheable = mem is memorization  # another module's chroma is not what the cache holds
        if cacheable and audio.stat is not None:
            cached = chroma_cache.load_chroma(self.dataset, rel, source, audio.stat)
            if cached is not None:
                return cached
        chroma = mem.chroma(*audio.read())
        if cacheable:
            self._keep(rel, audio, lambda stat: chroma_cache.save_chroma(self.dataset, rel, source, stat, chroma))
        return chroma

    def _keep(self, rel: str, audio: "_ReferenceAudio", save: Callable[[tuple[int, int]], None]) -> None:
        """Save a reference song's part for the next run. The cache only saves time: a failure is logged, and after a
        folder that cannot be written or stays locked nothing more is tried in this run."""
        if not self._cache_writable or audio.stat is None or _file_stat(audio.path) != audio.stat:
            return
        try:
            with dataset_lock(self.dataset, timeout=CACHE_LOCK_TIMEOUT):
                save(audio.stat)
        except OSError as e:
            self._cache_writable = False
            log.info("the reference songs' scores are not cached in the dataset folder (%s)", e)
        except Exception as e:
            log.debug("the scores of reference song %s are not cached: %s", rel, e)

    # ---- scoring
    def score_set(self, step: int, renders: list[dict]) -> list[dict]:
        """Score the renders of one set. Each item of `renders`: {"probe", "seed", "path", "caption", "lyrics",
        "own"}. Returns the per-render score records (JSON-safe); a step-0 set also fills the baseline.

        One model at a time scores the whole set (`_use`), so each render is read once per pass."""
        records = [self._blank_record(step, r) for r in renders]
        readable, was_read = [True] * len(renders), [False] * len(renders)
        vectors: list[np.ndarray | None] = [None] * len(renders)

        def clap(i: int, rec: dict, r: dict, wave, sr) -> None:
            vectors[i] = self._score_clap(rec, r, wave, sr)

        def words(i: int, rec: dict, r: dict, wave, sr) -> None:
            lyrics = r.get("lyrics") or ""
            transcript = self._score_lyrics(rec, r, wave, sr, lyrics)
            self._score_memorization(rec, r, wave, sr, transcript, lyrics)

        def aesthetics(i: int, rec: dict, r: dict, wave, sr) -> None:
            self._score_aesthetics(rec, wave, sr)

        try:
            self._use("clap")
            self.prepare_references()
            for name, score in (("clap", clap), ("lyrics", words), ("aesthetics", aesthetics)):
                if not (self.wants(name) or (name == "lyrics" and self.wants("memorization"))):
                    continue
                if name != "clap":
                    self._use(name)
                for i, (rec, r) in enumerate(zip(records, renders)):
                    if not readable[i]:
                        continue
                    try:
                        wave, sr = self._audio(Path(r["path"]))
                    except Exception as e:
                        readable[i] = False
                        log.warning("score: cannot read %s (%s); its scores stay empty", r["path"], e)
                        continue
                    was_read[i] = True
                    score(i, rec, r, wave, sr)
        finally:
            self.offload()
        if step == 0:
            for i, rec in enumerate(records):
                if was_read[i]:
                    self._keep_baseline(rec, vectors[i])
        return _plain(records)

    @staticmethod
    def _blank_record(step: int, r: dict) -> dict[str, Any]:
        return {"step": int(step), "probe": r["probe"], "probe_id": r.get("id") or r["probe"], "seed": int(r["seed"]),
                "path": r.get("path_out", r["path"]),
                "style_train": None, "style_held_out": None, "prompt_match": None, "from_start": None,
                "melody": None, "melody_track": None, "lyrics": None, "lyrics_track": None,
                "flagged": False, "wer": None, "aesthetics": None}

    def _keep_baseline(self, rec: dict, vector: np.ndarray | None) -> None:
        entry: dict[str, Any] = {"wer": rec["wer"], "style_train": rec["style_train"]}
        if vector is not None:
            entry["vector"] = [float(x) for x in vector]
        self.baseline.setdefault(rec["probe_id"], {})[str(rec["seed"])] = entry
        if rec["flagged"]:
            log.warning("memorization flag on the step-0 render %s (seed %d): the base model cannot have memorized the "
                        "training songs, so this is a false positive (kept in the data)", rec["probe"], rec["seed"])

    def _score_aesthetics(self, rec: dict, wave, sr) -> None:
        model = self._model("aesthetics")
        if model is None:
            return
        try:
            rec["aesthetics"] = {k: float(v) for k, v in model.score(wave, sr).items()}
        except Exception as e:
            self._fail("aesthetics", "scoring", e)

    def _score_clap(self, rec: dict, r: dict, wave, sr) -> np.ndarray | None:
        clap = self._model("clap")
        if clap is None:
            return None
        clap_mod = self._clap_module()
        try:
            windows = clap.windows(wave, sr)
            vector = clap_mod.song_vector(windows)
            if self.train_vectors:
                rec["style_train"] = float(clap_mod.style_similarity(windows, self.train_vectors))
            own = [self.held_vectors[r["own"]]] if r.get("own") in self.held_vectors else (
                list(self.held_vectors.values()) if not r.get("own") else [])
            if own:
                rec["style_held_out"] = float(clap_mod.style_similarity(windows, own))
            caption = r.get("caption") or ""
            if caption not in self._text_vectors:
                self._text_vectors[caption] = np.asarray(clap.texts([caption]))[0]
            rec["prompt_match"] = float(clap_mod.prompt_match(windows, self._text_vectors[caption]))
            base = ((self.baseline.get(rec["probe_id"]) or {}).get(str(rec["seed"])) or {}).get("vector")
            if rec["step"] != 0 and base is not None:
                rec["from_start"] = float(np.dot(_unit(vector), _unit(np.asarray(base))))
            return vector
        except Exception as e:
            self._fail("clap", "scoring", e)
            return None

    def _score_lyrics(self, rec: dict, r: dict, wave, sr, lyrics: str) -> str | None:
        if self.instrumental or not self.supports_lyrics:  # no lyrics to compare with
            return None
        model = self._model("lyrics")
        if model is None:
            return None
        try:
            out = model.score(wave, sr, lyrics)
            rec["wer"] = None if out.get("wer") is None else float(out["wer"])  # None for instrumental text
            rec["transcript"] = str(out.get("transcript") or "")[:400]  # what was heard, for the Monitor and the log
            return out.get("transcript")
        except Exception as e:
            self._fail("lyrics", "scoring", e)
            return None

    def _score_memorization(self, rec: dict, r: dict, wave, sr, transcript: str | None, lyrics: str) -> None:
        if not self.wants("memorization") or not self.tracks:
            return
        try:
            mem = self._mem()
            result = mem.check(mem.chroma(wave, sr), self.tracks, transcript, self.lyrics,
                               "" if is_instrumental_text(lyrics) else lyrics)
            for key in ("melody", "melody_track", "lyrics", "lyrics_track"):
                rec[key] = result.get(key)
            rec["flagged"] = bool(result.get("flagged"))
        except Exception as e:
            self._fail("memorization", "scoring", e)

    # ---- the references for another machine (remote render, 0.10.0)
    def export_references(self, folder: str | Path) -> dict:
        """Write what scoring needs besides the renders into `folder`, so a scorer on another machine needs no
        dataset (Scorer.from_references): `refs.npz` (numeric arrays only, read with allow_pickle=False:
        `train_vectors` stacked, `held_<i>` and `track_<i>` by index) and `refs.json` (the rel order of those
        indexes, lyrics by rel, train_rels, held_out, baseline, broken scores, instrumental, supports_lyrics,
        prompts). Reads the reference songs first (prepare_references) when that has not happened. Returns the
        refs.json data."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._use("clap")
        try:
            self.prepare_references()
        finally:
            self.offload()

        def numeric(a: Any) -> np.ndarray:
            a = np.asarray(a)
            if a.dtype.kind not in "fiub":
                raise ValueError(f"a reference array of dtype {a.dtype} cannot be exported")
            return a

        arrays: dict[str, np.ndarray] = {}
        if self.train_vectors:
            arrays["train_vectors"] = np.stack([numeric(v) for v in self.train_vectors])
        held = list(self.held_vectors)
        tracks = list(self.tracks)
        for i, rel in enumerate(held):
            arrays[f"held_{i}"] = numeric(self.held_vectors[rel])
        for i, rel in enumerate(tracks):
            arrays[f"track_{i}"] = numeric(self.tracks[rel])
        meta = {"version": STATE_VERSION, "train_vectors": len(self.train_vectors), "held": held, "tracks": tracks,
                "lyrics": {rel: str(text) for rel, text in self.lyrics.items()}, "train_rels": list(self.train_rels),
                "held_out": list(self.held_out), "baseline": _plain(self.baseline), "broken": sorted(self.broken),
                "instrumental": bool(self.instrumental), "supports_lyrics": bool(self.supports_lyrics),
                "prompts": [dict(p) for p in self.prompts]}
        npz, js = folder / "refs.npz", folder / "refs.json"
        tmp = npz.with_name(f"{npz.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, npz)
        write_state(js, meta)  # (the same whole-file write as the state file)
        return meta

    @classmethod
    def from_references(cls, folder: str | Path, settings: ProbeSettings, *, device: str = "cpu",
                        hf_cache_dir: str | None = None, factories: dict[str, Callable[[str], Any]] | None = None,
                        memorization: Any = None, load_audio: Callable[[Path], tuple[np.ndarray, int]] | None = None,
                        clap_module: Any = None) -> "Scorer":
        """A scorer built from export_references' files in `folder` (another machine's run): it needs no dataset,
        its references are ready, and its baseline, broken scores and probes are the run's. ValueError when the
        files are missing or malformed."""
        folder = Path(folder)
        try:
            meta = json.loads((folder / "refs.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ValueError(f"refs.json cannot be read: {e}") from None

        def strings(key: str) -> list[str]:
            v = meta.get(key)
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise ValueError(f"refs.json: {key} is not a list of names")
            return list(v)

        if not isinstance(meta, dict):
            raise ValueError("refs.json is not a mapping")
        held, tracks = strings("held"), strings("tracks")
        train_rels, held_out, broken = strings("train_rels"), strings("held_out"), strings("broken")
        lyrics, baseline = meta.get("lyrics") or {}, meta.get("baseline") or {}
        if not isinstance(lyrics, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in lyrics.items()):
            raise ValueError("refs.json: lyrics is not a mapping of texts")
        if not isinstance(baseline, dict):
            raise ValueError("refs.json: baseline is not a mapping")
        count = meta.get("train_vectors")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("refs.json: train_vectors is not a count")
        scorer = cls(folder, settings, train_rels=train_rels, held_out=held_out,
                     audio_source="instrumental" if meta.get("instrumental") else "mix", device=device,
                     hf_cache_dir=hf_cache_dir, factories=factories, memorization=memorization,
                     load_audio=load_audio, baseline=baseline, clap_module=clap_module,
                     supports_lyrics=bool(meta.get("supports_lyrics", True)))
        try:
            _check_npz(folder / "refs.npz")
            with np.load(folder / "refs.npz", allow_pickle=False) as z:
                names = set(z.files)
                want = {f"held_{i}" for i in range(len(held))} | {f"track_{i}" for i in range(len(tracks))}
                if count:
                    want.add("train_vectors")
                if names != want:
                    raise ValueError("refs.npz does not hold the arrays refs.json names")
                if count:
                    vectors = np.asarray(z["train_vectors"])
                    if vectors.ndim != 2 or vectors.shape[0] != count:
                        raise ValueError("refs.npz: train_vectors has the wrong shape")
                    scorer.train_vectors = [vectors[i].copy() for i in range(count)]
                scorer.held_vectors = {rel: np.asarray(z[f"held_{i}"]) for i, rel in enumerate(held)}
                scorer.tracks = {rel: np.asarray(z[f"track_{i}"]) for i, rel in enumerate(tracks)}
        except (OSError, KeyError) as e:
            raise ValueError(f"refs.npz cannot be read: {e}") from None
        scorer.lyrics = dict(lyrics)
        scorer.broken = {b for b in broken if b in SCORES}
        prompts = meta.get("prompts")
        if isinstance(prompts, list) and all(isinstance(p, dict) for p in prompts):
            scorer.prompts = [dict(p) for p in prompts]
        scorer.refs_ready = True
        return scorer

    # ---- the state file
    def state(self, settings: ProbeSettings | None = None) -> dict:
        """What `probes_state.json` holds: the held-out list, seeds, neutral caption, the probes (name, id, caption,
        lyrics, own song) and the step-0 baseline keyed by probe id."""
        s = settings or self.settings
        return {"version": STATE_VERSION, "held_out": list(self.held_out), "seeds": list(s.seeds),
                "neutral": s.neutral, "prompts": [dict(p) for p in self.prompts], "baseline": self.baseline}
