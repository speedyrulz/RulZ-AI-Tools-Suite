"""What a run is, without torch: the songs of a folder and their sidecars, RunConfig and its checks, the cache keys.

rulzmusic.train (which trains) reads all of it from here. The WebUI, the race plan and the jobs that may never need
torch import this module and the families' settings.py instead of rulzmusic.train and stage.py: torch takes seconds to
import and a few hundred MB (tests/test_webui_without_torch.py)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

import yaml

from .core.config import (FINETUNE_LOOP_DEFAULTS, FinetuneConfig, LoopConfig, _number, _whole, no_resume)

log = logging.getLogger("rulzmusic")

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus")
META_KEYS = ("caption", "bpm", "keyscale", "timesignature", "language", "custom_tag", "duration")


EXPORT_NAME_MAX = 120  # exports add to a run's name (`<run>-chosen`, `<run>-ft-step000100-r64`)
_RESERVED = re.compile(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\..*)?")


def check_export_name(name: object) -> str:
    """`name` itself when it can be the stem of an export file, else ValueError. A run's name may hold spaces and the
    like (a YAML or CLI config), so this refuses only what is not a plain file name or what Windows cannot hold: a path,
    ':' (on NTFS `a:b` writes an alternate data stream), control characters, <>"|?*, a trailing dot or space, a reserved
    device name (CON, NUL, COM1 ..., also with an extension), an empty name and more than 120 characters."""
    bad = (not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name
           or "/" in name or "\\" in name or len(name) > EXPORT_NAME_MAX
           or any(ord(c) < 0x20 or c in ':<>"|?*' for c in name) or name[-1] in ". "
           or _RESERVED.fullmatch(name) is not None)
    if bad:
        raise ValueError(f"name {name!r} must be a plain file name: no path, ':', control characters, <>\"|?*, trailing "
                         f"dot or space, device name such as CON or NUL, up to {EXPORT_NAME_MAX} characters")
    return name


def scan_dataset(folder: str | Path) -> list[Path]:
    """Audio files under `folder`, recursively, sorted; hidden files and folders are skipped."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset folder {root} does not exist")
    found = []
    for folder_path, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]  # never walk the cache and the stems
        for name in names:
            p = Path(folder_path, name)
            if not name.startswith(".") and p.suffix.lower() in AUDIO_EXTS and p.is_file():
                found.append(p)
    return sorted(found)


MIN_KEPT_SECONDS = 5.0  # what a trim leaves of a song at least (the health check calls a shorter song too short)


def check_exclude(value: Any) -> list[str]:
    """An `exclude` list checked: the songs' paths in the dataset folder, with "/", sorted."""
    if not isinstance(value, list) or not all(isinstance(p, str) for p in value):
        raise ValueError("exclude must be a list of song paths")
    return sorted({p.replace("\\", "/") for p in value})


def check_trim(value: Any) -> dict[str, list]:
    """A `trim` mapping checked: {song path: [start, end or None]} in seconds. A trim that cuts nothing is left out."""
    if not isinstance(value, dict):
        raise ValueError("trim must be a mapping of song paths to [start, end]")
    out: dict[str, list] = {}
    for song, times in value.items():
        if not (isinstance(song, str) and isinstance(times, (list, tuple)) and len(times) == 2):
            raise ValueError("trim must be a mapping of song paths to [start, end]")
        start, end = times
        if not all(isinstance(t, (int, float)) and not isinstance(t, bool) and 0 <= t < math.inf
                   for t in (start, 0 if end is None else end)):
            raise ValueError(f"trim of {song}: the times must be seconds from 0 up")
        start, end = round(float(start), 3), None if end is None else round(float(end), 3)
        if end is not None and end - start < MIN_KEPT_SECONDS - 0.001:
            raise ValueError(f"trim of {song}: at least {MIN_KEPT_SECONDS:g} s of the song must be left")
        if start > 0 or end is not None:
            out[song.replace("\\", "/")] = [start, end]
    return dict(sorted(out.items()))


def song_edits(dataset: str | Path, exclude: list | None = None, trim: dict | None = None
               ) -> tuple[list[str], dict[str, list]]:
    """(excluded songs, trims): the config's values, and for a None the dataset file's (`.rulz_dataset.json`). A
    ValueError when that file holds values that cannot be used: a run must not train on what was excluded."""
    if exclude is None or trim is None:
        path = Path(dataset) / RIGHTS_DATASET_FILE
        text = _read_text(path) or "{}"
        try:
            data = json.loads(text)
        except ValueError as e:
            if '"exclude"' in text or '"trim"' in text:
                raise ValueError(f"{path} is not valid JSON ({e}), so the excluded and trimmed songs are not known. "
                                 "Fix or delete it.") from e
            data = {}
        data = data if isinstance(data, dict) else {}
        try:
            exclude = check_exclude(data.get("exclude") or []) if exclude is None else exclude
            trim = check_trim(data.get("trim") or {}) if trim is None else trim
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e
    return check_exclude(exclude), check_trim(trim)


@dataclasses.dataclass
class RunSongs:
    """The songs one run uses (`run_songs`). `held_out`, `excluded` and the keys of `trim` are paths in the dataset."""

    training: list[Path]
    held_out: list[str]
    excluded: list[str]
    trim: dict[str, list]

    def check(self) -> None:
        """Raises ValueError when no song is left to train on."""
        if self.training:
            return
        if not self.held_out and not self.excluded:
            raise ValueError(f"no audio files ({', '.join(AUDIO_EXTS)}) in the dataset folder")
        why = "every song is excluded (change the Exclude ticks on the Dataset page)" if not self.held_out else \
            ("every song is " + ("excluded or " if self.excluded else "") + "held out (change probes.held_out or the "
             "Held out ticks on the Dataset page)")
        raise ValueError(f"no training song is left: {why}")


def run_songs(cfg: "RunConfig", held_out: list[str] | None = None) -> RunSongs:
    """The songs a run uses: the folder's songs without the excluded ones, split into training and held-out songs, and
    the trims. Only a run with probes holds songs out: `held_out`, else as rulzmusic.probes resolves them. Everything
    that trains on, encodes, sends or counts the songs of a run asks here."""
    root = Path(cfg.dataset)
    songs = {p.relative_to(root).as_posix(): p for p in scan_dataset(root)}
    exclude, trim = song_edits(root, getattr(cfg, "exclude", None), getattr(cfg, "trim", None))
    probes = getattr(cfg, "probes", None)
    if probes is None:
        held_out = []
    elif held_out is None:
        from .probes import held_out_songs

        held_out = held_out_songs(root, probes.get("held_out"), exclude=exclude)
    kept = {rel: p for rel, p in songs.items() if rel not in exclude}
    held = [rel for rel in held_out if rel in kept]
    return RunSongs(training=[p for rel, p in kept.items() if rel not in held], held_out=held,
                    excluded=[rel for rel in songs if rel not in kept],
                    trim={rel: times for rel, times in trim.items() if rel in kept})


def kept_seconds(seconds: float, trim: list | None) -> float:
    """The length of a song after its trim."""
    if not trim:
        return seconds
    start, end = trim
    return max(0.0, (seconds if end is None else min(seconds, end)) - start)


def trim_item(item: dict[str, Any], trim: list | None) -> None:
    """Write a song's trim into its sidecar item, so that it is part of the cache key and the stage cuts the audio. The
    lyric timings move with the start; the sidecar's length is the whole song's, so it goes. Without a trim the item
    stays as it is, and so does the key of its cached entry."""
    if not trim:
        return
    item["trim"] = list(trim)
    item.pop("duration", None)
    if item.get("timing"):
        item["timing"] = [{**line, "start": round(line["start"] - trim[0], 3)} for line in item["timing"]]


def _read_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()  # Windows line endings in lyrics files


def read_sidecars(audio: Path) -> dict[str, Any]:
    """ACE-Step's sidecar files next to an audio file: `<name>.json` (caption, bpm, keyscale, timesignature,
    language, custom_tag), `<name>.caption.txt` and `<name>.lyrics.txt` (or `<name>.lyrics`, SimpleTuner's name).
    A caption or lyrics file wins over the same field in the JSON; a JSON file that does not parse, or holds no
    object, is a ValueError naming it (never skipped: its caption and BPM would be lost without notice)."""
    item: dict[str, Any] = {"audio_path": str(audio)}
    base = audio.with_suffix("")  # every sidecar is "<name>" + its own ending: "song.v2.wav" has "song.v2.json"
    meta_file = Path(str(base) + ".json")
    if meta_file.is_file():
        try:
            meta = json.loads(_read_text(meta_file) or "{}")
        except ValueError as e:
            raise ValueError(f"{meta_file} is not valid JSON: {e}. Fix or remove it.") from e
        if not isinstance(meta, dict):
            raise ValueError(f"{meta_file} must hold a JSON object ({{...}}), not {type(meta).__name__}. Fix or remove "
                             "it.")
        item.update({k: meta[k] for k in META_KEYS if meta.get(k) not in (None, "")})
        for k in ("caption", "keyscale", "custom_tag"):  # a hand-made file may hold a list of words
            if isinstance(item.get(k), list):
                item[k] = ", ".join(str(v) for v in item[k])
        if meta.get("lyrics"):
            item["lyrics"] = str(meta["lyrics"]).replace("\r\n", "\n").replace("\r", "\n")
    caption = _read_text(Path(str(base) + ".caption.txt"))
    if caption:
        item["caption"] = caption
    lyrics = _read_text(Path(str(base) + ".lyrics.txt"))
    if lyrics is None:
        lyrics = _read_text(Path(str(base) + ".lyrics"))
    if lyrics is not None:
        item["lyrics"] = lyrics
    item.setdefault("caption", "")
    item.setdefault("lyrics", "")
    return item


RIGHTS_SOURCES = ("own", "licensed", "public-domain", "other")
RIGHTS_DATASET_FILE = ".rulz_dataset.json"


@dataclasses.dataclass
class SampleSettings:
    """The `samples` section: sample renders during training."""

    every: int = 250  # 0: none during training (one set is still rendered at the end)
    at_start: bool = True  # render with the untrained LoRA (the base model) at step 0
    seconds: float = 30.0
    steps: int = 50  # sampler steps (base / sft); turbo uses its own
    guidance: float = 7.0  # CFG for base / sft
    seed: int = 42
    prompts: list = dataclasses.field(default_factory=list)  # [{name, caption, lyrics}]; empty: the default pair

    def __post_init__(self) -> None:
        for k in ("seconds", "guidance"):
            setattr(self, k, _number(f"samples.{k}", getattr(self, k)))
        for k in ("every", "steps", "seed"):
            setattr(self, k, _whole(f"samples.{k}", getattr(self, k)))
        if self.every < 0 or self.seconds <= 0 or self.steps < 1:
            raise ValueError("samples: every must be >= 0, seconds > 0 and steps >= 1")
        if not isinstance(self.prompts, list) or not all(isinstance(p, dict) for p in self.prompts):
            raise ValueError("samples.prompts must be a list of {name, caption, lyrics}")
        for p in self.prompts:
            unknown = sorted(set(p) - {"name", "caption", "lyrics"})
            if unknown:
                raise ValueError(f"unknown sample prompt keys: {', '.join(unknown)}")

    @classmethod
    def from_dict(cls, d: dict | None) -> "SampleSettings":
        d = d or {}
        if not isinstance(d, dict):
            raise ValueError("samples must be a mapping")
        unknown = sorted(set(d) - {f.name for f in dataclasses.fields(cls)})
        if unknown:
            raise ValueError(f"unknown samples keys: {', '.join(unknown)}")
        # a setting left blank (`every:`) means its default, as in the train section
        return cls(**{k: v for k, v in d.items() if v is not None and not (isinstance(v, str) and not v.strip())})


def check_rights(d: Any) -> dict[str, str]:
    """A `rights` mapping checked and completed: {"source": ..., "note": ...}."""
    if not isinstance(d, dict):
        raise ValueError("rights must be a mapping {source, note}")
    unknown = sorted(set(d) - {"source", "note"})
    if unknown:
        raise ValueError(f"unknown rights keys: {', '.join(unknown)}")
    source = d.get("source", "unknown")
    if source not in (*RIGHTS_SOURCES, "unknown"):
        raise ValueError(f"rights.source must be one of {', '.join(RIGHTS_SOURCES)}, not {source!r}")
    return {"source": str(source), "note": str(d.get("note") or "")}


@dataclasses.dataclass
class RunConfig:
    family: str
    dataset: str
    output_dir: str
    name: str = "lora"
    cache_dir: str | None = None
    model: dict = dataclasses.field(default_factory=dict)
    train: dict = dataclasses.field(default_factory=dict)
    resume_from: str | None = None  # a checkpoint folder of an earlier run to continue from
    samples: dict | None = None  # None: no sample renders; a mapping (even empty): SampleSettings, defaults filled in
    rights: dict | None = None  # None: the dataset's .rulz_dataset.json, then "unknown"
    probes: dict | None = None  # None: 0.3.0's behaviour; a mapping (even empty): ProbeSettings, defaults filled in
    # auto: on a Linux instance the sample and probe sets may go to a helper on the user's PC (rulzmusic.remoterender;
    # nothing happens without one); off: they always render here
    remote_render: str = "auto"
    # full fine-tune (M10): None or {enabled: false}: a LoRA run; see core.config.FinetuneConfig and check_finetune_config
    finetune: dict | None = None
    # songs left out of the run, and the part of a song that is used ({song: [start, end or null]}, in seconds). None:
    # the dataset's .rulz_dataset.json. Written only into the config of a race and of a run sent to vast.ai
    exclude: list | None = None
    trim: dict | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        if not isinstance(d, dict):
            raise ValueError("the config must be a mapping of settings (family:, dataset:, output_dir: ...)")
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        missing = [k for k in ("family", "dataset", "output_dir") if not d.get(k)]
        if missing:
            raise ValueError(f"missing config keys: {', '.join(missing)}")
        if d.get("remote_render", "auto") not in ("auto", "off"):
            raise ValueError(f"remote_render must be auto or off, not {d.get('remote_render')!r}")
        if d.get("samples") is not None:
            SampleSettings.from_dict(d["samples"])  # refuse a bad section now, not after the encoding
        if d.get("rights") is not None:
            check_rights(d["rights"])
        if d.get("exclude") is not None:
            check_exclude(d["exclude"])
        if d.get("trim") is not None:
            check_trim(d["trim"])
        if d.get("probes") is not None:
            from .probes import ProbeSettings

            ProbeSettings.from_dict(d["probes"])
            if d.get("samples") is None:
                raise ValueError("probes need the samples section (they use its cadence, seconds, steps and guidance)")
        d = dict(d)
        for k in ("model", "train"):  # an empty section (every line commented out) means its defaults
            if d.get(k) is None:
                d[k] = {}
            if not isinstance(d[k], dict):
                raise ValueError(f"{k} must be a mapping of settings")
        name = d.get("name")
        if name is None or (isinstance(name, str) and not name.strip()):
            d["name"] = "lora"
        elif not isinstance(name, (str, dict, list)):  # YAML reads `name: 2024` as a number
            d["name"] = str(name)
        if no_resume(d.get("resume_from")):
            d["resume_from"] = None
        cfg = cls(**d)
        check_finetune_config(cfg)  # refuse a fine-tune that cannot run now, not after the encoding
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except UnicodeDecodeError as e:
            raise ValueError(f"{path} is not UTF-8 text: save it as UTF-8 ({e})") from e
        except yaml.YAMLError as e:
            raise ValueError(f"{path} is not valid YAML (indent with spaces, not tabs; write a Windows path without "
                             f"quotes or in single quotes): {e}") from e
        return cls.from_dict({} if data is None else data)


def check_finetune_config(cfg: "RunConfig", *, race: bool = False) -> FinetuneConfig | None:
    """The run's FinetuneConfig when full fine-tune is on, else None. Raises ValueError (a sentence saying what to
    change) for what a fine-tune cannot do: bad `finetune` settings, `resume_from` (use `finetune.resume`), a race
    (`race=True`: the caller is a race), and the adapter options (LoKr, DoRA) that only mean something for a LoRA.
    A family without a fine-tune is refused later, when its stage is known (`_run`). Remote render is not refused:
    the run turns it off, since a PC would not have the fine-tuned weights."""
    raw = cfg.finetune
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("finetune must be a mapping of settings")
    ft = FinetuneConfig.from_dict(raw)
    if not ft.enabled:
        return None
    ft.check_run(resume_from=cfg.resume_from)
    if race:
        raise ValueError("a race cannot run full fine-tunes (each run would rotate its own windows and write a "
                         "multi-GB delta): turn the full fine-tune off, or start the fine-tune without a race")
    model = cfg.model or {}
    adapter = model.get("adapter", "lora")
    if adapter != "lora":
        raise ValueError(f"a full fine-tune trains the model's own weights, not a {adapter} adapter: set the adapter "
                         "to lora (it is ignored) or turn the full fine-tune off")
    if model.get("dora"):
        raise ValueError("a full fine-tune has no DoRA (it trains the weights themselves): turn DoRA off or turn the "
                         "full fine-tune off")
    if float((cfg.train or {}).get("ema_decay") or 0) > 0:
        raise ValueError("a full fine-tune has no weight average (EMA): set ema_decay to 0 or turn the full fine-tune "
                         "off")
    return ft


def check_resume(cfg: "RunConfig") -> None:
    """Raises ValueError when `resume_from` names no complete checkpoint folder, or a fine-tune's `finetune.resume` no
    file. Asked when a run starts (and by
    --check), not when a config is read: a finished run's config is read again after its checkpoint is gone."""
    if cfg.resume_from is not None and not (Path(cfg.resume_from) / "state.json").is_file():
        raise ValueError(f"resume_from is not a complete checkpoint folder (no state.json in it): {cfg.resume_from}")
    ft = check_finetune_config(cfg)
    if ft is not None and ft.resume and not Path(ft.resume).is_file():
        raise ValueError(f"finetune.resume: no such fine-tune delta file: {ft.resume}")


def loop_settings(cfg: "RunConfig", ft: FinetuneConfig | None) -> dict[str, Any]:
    """The dict `LoopConfig.from_dict` reads for a run: the family's official defaults, a fine-tune's own under the
    run's `train` section (lr 1e-5 unless it sets one; a blank setting is one it does not set), and where the loop writes: `<output_dir>/checkpoints` for a
    LoRA run, the run folder itself for a fine-tune (its delta file goes there; it writes no checkpoint folders)."""
    out = Path(cfg.output_dir) if ft is not None else Path(cfg.output_dir) / "checkpoints"
    return {**FAMILY_LOOP_DEFAULTS.get(cfg.family, {}), **(FINETUNE_LOOP_DEFAULTS if ft is not None else {}),
            **{k: v for k, v in cfg.train.items() if v is not None and not (isinstance(v, str) and not v.strip())},
            "output_dir": str(out)}


FILE_KEYS = ("dit_dir", "vae_dir", "text_encoder_dir", "hf_cache_dir")


# Loop settings a family's official training uses, applied only where train: leaves them out. Stable Audio 3:
# the reference timestep sampler (truncated logit-normal, flipped, length shift), the 0.1 CFG dropout and no clipping.
# ACE-Step 1.5: its own sample_t_r timesteps (the WebUI and the example config set them too).
FAMILY_LOOP_DEFAULTS: dict[str, dict[str, Any]] = {
    "acestep15": {"timestep_mode": "reference"},
    "stableaudio3": {"timestep_mode": "reference", "caption_dropout": 0.1, "max_grad_norm": 0.0},
    # YuE2: ai-toolkit's flow-matching default (sigmoid of a standard normal) and no caption dropout
    "yue2": {"timestep_mode": "logit_normal", "caption_dropout": 0.0},
    # HeartMuLa: next-token loss (no timesteps); 10% of steps without the prompt keep classifier-free guidance working
    "heartmula": {"caption_dropout": 0.1},
}


def check_loop_for_family(family_name: str, loop: LoopConfig) -> None:
    """ACE-Step 1.5's decoder drops its attention masks (the official code sets them to None), so padded frames would
    be attended to: until that is handled, one item per micro-batch (use grad_accum for a larger batch)."""
    if family_name == "acestep15" and loop.batch_size != 1:
        raise ValueError("acestep15 trains with batch_size 1 (its decoder ignores attention masks, so padded clips "
                         "would leak into each other); raise grad_accum instead")
    if family_name == "stableaudio3" and loop.batch_size != 1:
        raise ValueError("stableaudio3 trains with batch_size 1; raise grad_accum instead")
    if family_name == "yue2" and loop.batch_size != 1:
        raise ValueError("yue2 trains with batch_size 1; raise grad_accum instead")
    if family_name == "heartmula" and loop.batch_size != 1:
        raise ValueError("heartmula trains with batch_size 1; raise grad_accum instead")
    if family_name == "yue2" and loop.timestep_mode == "reference":
        raise ValueError("yue2 has no reference timestep distribution: use timestep_mode uniform or logit_normal")


def _cache_name(audio: Path, dataset: Path) -> str:
    """Cache file of an audio file: its relative path with the extension, made filesystem-safe, plus a short hash of
    the exact relative POSIX path, so "song.wav" / "song.mp3" and "a/b.wav" / "a__b.wav" never share an entry."""
    posix = audio.relative_to(dataset).as_posix()
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", posix)[-100:]
    return f"{safe}-{hashlib.sha256(posix.encode('utf-8', 'surrogatepass')).hexdigest()[:10]}.pt"


# a name _cache_name makes: it ends with the audio file's extension, then the hash
_CACHE_ENTRY = re.compile(r"[A-Za-z0-9._-]*\.(?i:" + "|".join(e[1:] for e in AUDIO_EXTS) + r")-[0-9a-f]{10}\.pt")


def is_cache_name(name: str) -> bool:
    """Whether a file name is one this app's cache gives an entry: only such files are ever deleted from a cache
    folder (cache_dir may be set by hand, to a folder with other files in it)."""
    return _CACHE_ENTRY.fullmatch(name) is not None


def _item_key(audio: Path, item: dict, settings: dict) -> str:
    """What a cached entry was built from: the audio file's size and mtime, the sidecar item and the stage's
    cache-relevant settings. An entry is reused only while this stays the same."""
    stat = audio.stat()
    payload = json.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "item": item, "settings": settings},
                         sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_rights(cfg: RunConfig) -> dict[str, str]:
    """The rights to record in the exports: the config's `rights`, else `<dataset>/.rulz_dataset.json`'s, else
    {"source": "unknown", "note": ""}."""
    if cfg.rights is not None:
        return check_rights(cfg.rights)
    path = Path(cfg.dataset) / RIGHTS_DATASET_FILE
    if path.is_file():
        try:
            data = json.loads(_read_text(path) or "{}")
            if isinstance(data, dict) and data.get("rights") is not None:
                return check_rights(data["rights"])
        except (ValueError, OSError) as e:
            log.warning("ignoring the rights in %s: %s", path, e)
    return {"source": "unknown", "note": ""}


