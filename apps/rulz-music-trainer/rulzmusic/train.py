"""Command line: encode a dataset folder into the cache, train a LoRA, export it.

    python -m rulzmusic.train config.yaml            encode (if needed), train, export
    python -m rulzmusic.train config.yaml --encode-only
    python -m rulzmusic.train config.yaml --check            check the config and print one JSON line; start nothing
    python -m rulzmusic.train config.yaml --job-dir RUN     as above, reporting in RUN/status.json; a RUN/STOP file
                                                           ends the run cleanly after the current step

The config (YAML):

    family: acestep15
    dataset: D:/music/my-style            # audio files with ACE-Step sidecars (see read_sidecars)
    cache_dir: null                       # default <dataset>/.rulz_cache/<family>-<variant>
    output_dir: D:/runs/my-style          # checkpoints and exported LoRAs
    name: my-style                        # exported file names
    model: {variant: base, rank: 8, alpha: 16, max_seconds: 30, dit_dir: null, ...}
    train: {steps: 1000, lr: 1e-4, timestep_mode: reference, caption_dropout: 0.1, ...}
    finetune: {enabled: false, window_gb: 0, reserve_gb: 0, window_steps: 100, extract_ranks: [64], anchor: 0.01,
               save_delta: true, resume: "", optimizer: adafactor}   # optional: full fine-tune instead of a LoRA (below)
    samples: {every: 250, at_start: true, seconds: 30, steps: 50, guidance: 7.0, seed: 42, prompts: []}
    probes: {seeds: [42, 7, 1234, 99], held_out: null, neutral: "...", scores: [clap, memorization, lyrics,
             aesthetics], device: auto}       # optional: probe sets and scores (needs samples; see rulzmusic.probes)
    rights: {source: own, note: ""}       # own | licensed | public-domain | other; written into the exports

Without a `samples` section no audio is rendered. Without a `probes` section the sample sets are the plain ones
(no held-out songs, no scores). Without `rights` the dataset's `.rulz_dataset.json` is read, then
"unknown" is recorded.

Hidden files and folders (a name starting with ".") never train, as in RulZ AI Trainer.

Full fine-tune (`finetune.enabled: true`): the selected Linear weights of the model itself are trained, one window of
them at a time (rulzmusic.common.finetune), instead of a LoRA. The run writes `finetune-delta.safetensors` (the
weights' change from the base, bf16) in the run folder, and from it one LoRA per rank in `finetune.extract_ranks`
(`<name>-ft-r64...`): the usual export names with "-ft-r<rank>". No checkpoint folders are written (a delta file is
continued with `finetune.resume`, with a fresh optimizer and schedule, not an exact resume). `python -m
rulzmusic.extract_finetune <delta> --rank 32 64` extracts more ranks later. Not available with a race, `resume_from`,
LoKr or DoRA; remote render is off for such a run.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import logging
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import torch
import yaml

from . import remoterender
from .common.machine import cap_cpu_threads
from .core.cache import CacheManifest, atomic_write_bytes, is_valid, read_manifest, write_manifest
from .core.config import FINETUNE_LOOP_DEFAULTS, FinetuneConfig, LoopConfig, no_resume
from .core.loop import DELTA_FILE, FineTuneRun, eval_mode, train
from .status import StatusWriter, by_step, rel_path, stop_requested

log = logging.getLogger("rulzmusic")

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus")
META_KEYS = ("caption", "bpm", "keyscale", "timesignature", "language", "custom_tag", "duration")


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
        return cls(**d)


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

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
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
        if no_resume(d.get("resume_from")):
            d["resume_from"] = None
        cfg = cls(**d)
        check_finetune_config(cfg)  # refuse a fine-tune that cannot run now, not after the encoding
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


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
    """Raises ValueError when `resume_from` names no complete checkpoint folder. Asked when a run starts (and by
    --check), not when a config is read: a finished run's config is read again after its checkpoint is gone."""
    if cfg.resume_from is not None and not (Path(cfg.resume_from) / "state.json").is_file():
        raise ValueError(f"resume_from is not a complete checkpoint folder (no state.json in it): {cfg.resume_from}")


def loop_settings(cfg: "RunConfig", ft: FinetuneConfig | None) -> dict[str, Any]:
    """The dict `LoopConfig.from_dict` reads for a run: the family's official defaults, a fine-tune's own under the
    run's `train` section (lr 1e-5 unless it sets one; a blank setting is one it does not set), and where the loop writes: `<output_dir>/checkpoints` for a
    LoRA run, the run folder itself for a fine-tune (its delta file goes there; it writes no checkpoint folders)."""
    out = Path(cfg.output_dir) if ft is not None else Path(cfg.output_dir) / "checkpoints"
    return {**FAMILY_LOOP_DEFAULTS.get(cfg.family, {}), **(FINETUNE_LOOP_DEFAULTS if ft is not None else {}),
            **{k: v for k, v in cfg.train.items() if v is not None and not (isinstance(v, str) and not v.strip())},
            "output_dir": str(out)}


FILE_KEYS = ("dit_dir", "vae_dir", "text_encoder_dir", "hf_cache_dir")


def build_family(cfg: RunConfig):
    """The family and its trainable stage for a run."""
    from .families import family_module

    return family_module(cfg.family).build(cfg)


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


def _audio_source(cfg: RunConfig, stage: Any = None, family: Any = None) -> str:
    for obj in (stage, family):
        source = getattr(getattr(obj, "settings", None), "audio_source", None)
        if source and source != "mix":
            return str(source)
    if isinstance(cfg.model, dict) and cfg.model.get("audio_source"):
        return str(cfg.model["audio_source"])
    for obj in (stage, family):
        source = getattr(getattr(obj, "settings", None), "audio_source", None)
        if source:
            return str(source)
    return "mix"


def default_sample_prompts(cfg: RunConfig, stage, held_out: list[str] | None = None) -> list[dict]:
    """"in_style" (the first dataset item's caption and lyrics) and "instrumental" (its caption, no lyrics). With
    probes on, the first *training* song: the held-out songs (`held_out`, else resolved here) are skipped."""
    files = scan_dataset(cfg.dataset)
    if cfg.probes is not None:
        from .probes import held_out_songs

        held = set(held_out if held_out is not None
                   else held_out_songs(cfg.dataset, (cfg.probes or {}).get("held_out")))
        root = Path(cfg.dataset)
        files = [f for f in files if f.relative_to(root).as_posix() not in held]
    first = read_sidecars(files[0]) if files else {}
    caption_of = getattr(stage, "sample_caption", None)  # the stage may apply the item's custom tag
    caption = caption_of(first) if callable(caption_of) else first.get("caption", "")
    supports_lyrics = getattr(stage, "supports_lyrics", True)
    lyrics = "[Instrumental]" if not supports_lyrics or _audio_source(cfg, stage) == "instrumental" else first.get("lyrics", "")
    prompts = [{"name": "in_style", "caption": caption, "lyrics": lyrics}]
    if supports_lyrics:
        prompts.append({"name": "instrumental", "caption": caption, "lyrics": "[Instrumental]"})
    return prompts


class StopRequested(Exception):
    """The run's STOP file appeared before the training began: nothing was trained."""


def encode_dataset(cfg: RunConfig, family, stage, progress: Callable[[int, int], None] | None = None,
                   should_stop: Callable[[], bool] | None = None, held_out: list[str] | None = None) -> list[dict]:
    """Encode every audio file into the cache folder (reusing valid entries) and return the cached items.
    `progress(done, total)` is called before the first file and after each one. `should_stop()` is asked before each
    file; when it returns True the encoders are released and StopRequested is raised (the entries written so far
    stay in the cache). With probes on, the held-out songs (`held_out`, else resolved here) are not encoded, and a
    folder with no training song left is refused."""
    dataset = Path(cfg.dataset)
    files = scan_dataset(dataset)
    if not files:
        raise ValueError(f"no audio files ({', '.join(AUDIO_EXTS)}) in {dataset}")
    instrumental = _audio_source(cfg, stage, family) == "instrumental"
    held: set[str] = set()
    if cfg.probes is not None:
        from .probes import held_out_songs

        held = set(held_out if held_out is not None else held_out_songs(dataset, (cfg.probes or {}).get("held_out")))
    training = [f for f in files if f.relative_to(dataset).as_posix() not in held]
    if not training:
        raise ValueError("no training song is left: every song is held out (change probes.held_out or the "
                         "Held out ticks on the Dataset page)")
    if instrumental:
        from .prep.stems import stem_path, stems_current

        # only the songs that will be encoded need a stem; a held-out song without one just has no reference
        missing = [audio.relative_to(dataset).as_posix() for audio in training if not stems_current(dataset, audio)]
        if missing:
            shown = ", ".join(missing[:5])
            more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            raise ValueError(
                f"{len(missing)} of {len(training)} song(s) have no current instrumental stem ({shown}{more}): "
                "run Prepare with Stems first"
            )
        no_stem = [audio.relative_to(dataset).as_posix() for audio in files
                   if audio not in training and not stems_current(dataset, audio)]
        if no_stem:
            log.warning("held-out song(s) without a current instrumental stem: %s; their scores have no reference",
                        ", ".join(no_stem))
    files = training
    variant = getattr(getattr(family, "settings", None), "variant", "") or ""
    cache_dir = Path(cfg.cache_dir) if cfg.cache_dir else dataset / ".rulz_cache" / f"{cfg.family}-{variant}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected = CacheManifest(family=cfg.family, variant=variant, stage="acoustic",
                             fields={f.name: f.producer for f in stage.cache_fields()})
    ok, reasons = is_valid(read_manifest(cache_dir), expected)
    if not ok:
        stale = list(cache_dir.glob("*.pt"))
        if stale:
            log.info("cache in %s is out of date (%s): encoding again", cache_dir, "; ".join(reasons))
        for p in stale:
            p.unlink()
        write_manifest(cache_dir, expected)
    settings_of = getattr(stage, "cache_settings", None)
    settings = settings_of() if callable(settings_of) else {}
    entry_current = getattr(stage, "entry_current", None)  # False for the few songs an older version encoded wrongly
    items = []
    timed = 0
    if progress is not None:
        progress(0, len(files))
    for i, audio in enumerate(files, 1):
        if should_stop is not None and should_stop():
            release = getattr(stage, "release_encoders", None)
            if callable(release):
                release()
            raise StopRequested("stopped while encoding")
        target = cache_dir / _cache_name(audio, dataset)
        sidecars = read_sidecars(audio)
        source_audio = audio
        if instrumental:
            source_audio = Path(stem_path(dataset, audio, "instrumental"))
            sidecars["audio_path"] = str(source_audio)
            sidecars["lyrics"] = "[Instrumental]"
        elif settings.get("section_crops"):
            from .prep.timing import read_timing

            lines = read_timing(dataset, audio, sidecars["lyrics"])
            if lines:
                sidecars["timing"] = lines
                timed += 1
        key = _item_key(source_audio, sidecars, settings)
        if target.is_file():
            try:
                entry = torch.load(target, map_location="cpu", weights_only=True)
            except Exception:  # a damaged entry is encoded again
                entry = None
            if isinstance(entry, dict) and entry.get("item_key") == key and (
                    not callable(entry_current) or entry_current(entry, sidecars)):
                items.append(entry)
                if progress is not None:
                    progress(i, len(files))
                continue
        log.info("encoding %d/%d: %s", i, len(files), audio.name)
        cached = {**stage.build_cache(sidecars), "item_key": key}
        buf = io.BytesIO()
        torch.save(cached, buf)
        atomic_write_bytes(target, buf.getvalue())
        items.append(cached)
        if progress is not None:
            progress(i, len(files))
    release = getattr(stage, "release_encoders", None)
    if callable(release):
        release()
    if settings.get("section_crops"):
        log.info("section crops: %d of %d song(s) have lyric timings (the others pair every crop with their whole "
                 "lyrics; run Prepare with Time lyric lines)", timed, len(files))
    return items


def run(cfg: RunConfig, encode_only: bool = False,
        family_factory: Callable[[RunConfig], tuple[Any, Any]] = build_family, job_dir: str | Path | None = None,
        status: StatusWriter | None = None) -> dict:
    """Encode, train and export. Returns the paths written and the final loss.

    With `job_dir` (or a ready `status`) the run reports in `<job_dir>/status.json`, renders the configured sample
    audio and ends cleanly, saving a checkpoint and exporting, when `<job_dir>/STOP` appears. An exception sets the
    state `failed` (its message in `error`) and is raised again."""
    if status is None and job_dir is not None:
        status = StatusWriter(job_dir, Path(job_dir).name, 0)
    delta_before = _delta_stamp(cfg)
    try:
        return _run(cfg, encode_only, family_factory, status)
    except StopRequested:
        return _stopped_untrained(status)
    except Exception as e:
        if status is not None and status.data["state"] != "failed":
            _note_failed_delta(cfg, status, delta_before)
            status.finish("failed", str(e) or type(e).__name__)
        raise


def _license_meta(stage: Any) -> dict[str, str]:
    """The licence text a stage must ship with its exports, kept in the delta file so extraction needs no model files."""
    get = getattr(stage, "finetune_license_text", None)
    text = get() if callable(get) else None
    return {"license_text": text} if text else {}


def _delta_stamp(cfg: RunConfig) -> tuple[int, int] | None:
    """(mtime_ns, size) of the run folder's fine-tune delta file, None when there is none (or no fine-tune)."""
    if not isinstance(cfg.finetune, dict) or not cfg.finetune.get("enabled"):
        return None
    try:
        st = (Path(cfg.output_dir) / DELTA_FILE).stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def _note_failed_delta(cfg: RunConfig, status: StatusWriter, before: tuple[int, int] | None) -> None:
    """A fine-tune that raised may still have a delta file (the loop writes one best-effort on an exception): say in
    status.json whether this run saved one (`finetune.delta_saved`, `finetune.delta`) and list it under the exports
    (the Monitor shows it; only the delta download kind fetches it). The file is only read here, never rewritten."""
    if not isinstance(cfg.finetune, dict) or not cfg.finetune.get("enabled"):
        return
    now = _delta_stamp(cfg)
    saved = now is not None and now != before  # a file left by an earlier run in the same folder is not this run's
    info = dict(status.data.get("finetune") or {})
    info.update(delta_saved=saved, delta=DELTA_FILE if saved else None)
    fields: dict[str, Any] = {"finetune": info}
    if saved:
        fields["exports"] = {**(status.data.get("exports") or {}), "delta": DELTA_FILE}
    status.update(force=True, **fields)


def _stopped_untrained(status: StatusWriter | None) -> dict:
    """End a run whose STOP came before any training step: state `stopped`, nothing saved or exported."""
    log.info("stopped before any training step: no checkpoint saved and nothing exported")
    if status is not None:
        status.finish("stopped")
    return {"checkpoints": [], "stopped": True, "final_loss": None}


def _probe_setup(cfg: RunConfig) -> tuple[Any, list[str], dict | None]:
    """The probe settings, the held-out list and (for a resumed run) the state of the run it continues.

    A resumed run keeps the held-out list, seeds, neutral caption and probes of the `probes_state.json` inside the
    checkpoint it continues (a checkpoint without one has no baseline). Songs the user has named as held out since
    then are held out too. It is refused when the user named a held-out list (config or dataset file) that now leaves
    one of the earlier run's held-out songs in training."""
    from . import probes

    settings = probes.ProbeSettings.from_dict(cfg.probes)
    resolved = probes.held_out_songs(cfg.dataset, settings.held_out)
    state = None
    if cfg.resume_from is not None:
        path = probes.resume_state_path(cfg.resume_from)  # only the file inside the checkpoint being continued
        state = probes.read_state(path) if path is not None else None
    if state is None:
        return settings, resolved, None
    songs = {p.relative_to(Path(cfg.dataset)).as_posix() for p in scan_dataset(cfg.dataset)}
    held = [h for h in state["held_out"] if h in songs]  # a song deleted since then is simply gone
    if probes.held_out_explicit(cfg.dataset, settings.held_out):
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
    if list(state["seeds"]) != list(settings.seeds) or state.get("neutral", settings.neutral) != settings.neutral:
        log.info("resuming with the seeds and neutral caption of the earlier run")
    settings = dataclasses.replace(settings, seeds=list(state["seeds"]), neutral=state.get("neutral") or settings.neutral)
    return settings, held, state


def _training_device(nets: dict) -> str:
    """The device the trainable weights live on (the LoRA, which never moves during a run)."""
    for net in nets.values():
        for p in net.parameters():
            if p.requires_grad:
                return str(p.device)
    return "cpu"


def _make_scorer(cfg: RunConfig, stage, family, nets: dict, settings, held_out: list[str], state: dict | None,
                 train_device: str | None = None):
    from .probes import Scorer, probe_prompts, prompts_from_state

    source = _audio_source(cfg, stage, family)
    root = Path(cfg.dataset)
    train_rels = [p.relative_to(root).as_posix() for p in scan_dataset(root)]
    train_rels = [r for r in train_rels if r not in set(held_out)]
    device = "cpu" if settings.device == "cpu" else (train_device or _training_device(nets))
    scorer = Scorer(root, settings, train_rels=train_rels, held_out=held_out, audio_source=source, device=device,
                    hf_cache_dir=(cfg.model or {}).get("hf_cache_dir"),
                    baseline=dict((state or {}).get("baseline") or {}),
                    supports_lyrics=getattr(stage, "supports_lyrics", True))
    # a resumed run reuses the probes (captions, lyrics, held-out songs) its baseline was measured with
    scorer.prompts = prompts_from_state(state, held_out) or probe_prompts(
        root, stage, settings, train_rels, held_out, source, (cfg.samples or {}).get("prompts") or [])
    if not getattr(stage, "supports_lyrics", True):
        scorer.prompts = [{**p, "lyrics": "[Instrumental]"} for p in scorer.prompts if p["name"] != "instrumental"]
    return scorer


def _save_probe_state(out: Path, scorer, settings, checkpoint: str | Path | None = None) -> None:
    """Write `probes_state.json`: inside `checkpoint` (what a resume reads), else next to the checkpoints."""
    from . import probes

    path = probes.checkpoint_state_path(checkpoint) if checkpoint is not None else probes.state_path(out)
    try:
        probes.write_state(path, scorer.state(settings))
    except OSError as e:  # a state that cannot be written must not stop the training
        log.warning("could not write %s: %s", path, e)


def _sample_rate(stage, family_name: str) -> int | None:
    """The rate the stage's renders are written at: its `sample_rate`, its module's SAMPLE_RATE, else the family's."""
    rate = getattr(stage, "sample_rate", None) or getattr(sys.modules.get(type(stage).__module__), "SAMPLE_RATE", None)
    return int(rate) if isinstance(rate, (int, float)) and not isinstance(rate, bool) and rate > 0 \
        else remoterender.FAMILY_RATES.get(family_name)


def _remote_sections(cfg: RunConfig, family, samples: SampleSettings, probe_cfg, held_out: list[str]):
    """prepare.json's `model`, `samples` and `probes` (without the prompts), which recipe_hash is computed over."""
    model = dict(cfg.model or {})
    variant = getattr(getattr(family, "settings", None), "variant", None)
    if variant and not model.get("variant"):
        model["variant"] = variant
    sections = {"seconds": samples.seconds, "steps": samples.steps, "guidance": samples.guidance, "seed": samples.seed}
    probes = None if probe_cfg is None else {"seeds": list(probe_cfg.seeds), "scores": list(probe_cfg.scores),
                                             "neutral": probe_cfg.neutral, "held_out": list(held_out)}
    return remoterender.recipe_model(model), sections, probes


def _plan_finetune(stage, nets: dict, ft: FinetuneConfig, model_cfg: dict) -> tuple[Any, dict]:
    """The fine-tune's controller on the loaded, frozen model, with its window plan, and the plan as a JSON-able dict
    (the status file's `finetune` section). The window budget is the GPU memory free after the model has loaded less
    the reserve (finetune.reserve_gb, else the stage's measured one), or finetune.window_gb. On the CPU (no GPU memory
    to run out of) an automatic plan is one window holding every weight."""
    from .common import finetune as F

    roots, slots, identity = stage.finetune_targets(nets)
    controller = F.FineTuneController(roots, slots, identity=identity, anchor=ft.anchor)
    reserve = int(ft.reserve_gb * 2 ** 30) if ft.reserve_gb > 0 else int(stage.finetune_reserve_bytes(model_cfg))
    if reserve <= 0:
        raise F.FineTuneError("the stage's fine-tune reserve must be above 0 (set finetune.reserve_gb)")
    per_weight = F.bytes_per_weight(ft.optimizer, anchored=ft.anchor > 0)
    free_gb = None
    if controller.device.type == "cuda":
        torch.cuda.empty_cache()
        free = int(torch.cuda.mem_get_info(controller.device)[0])
        free_gb = round(free / 2 ** 30, 3)
    else:
        free = controller.n_params * per_weight + reserve
    budget = F.window_budget(free, reserve_bytes=reserve, largest_layer_numel=controller.largest_layer_numel,
                             bytes_per_weight=per_weight, window_gb=ft.window_gb)
    windows = controller.plan(budget, per_weight)
    weights = [controller.window_params(i) for i in range(len(windows))]
    info = {"mode": "full fine-tune", "weights": controller.n_params, "layers": len(controller.slots),
            "windows": len(windows), "window_layers": [len(w) for w in windows], "window_weights": weights,
            "window_gb": [round(n * per_weight / 2 ** 30, 3) for n in weights],
            "budget_gb": round(budget / 2 ** 30, 3), "reserve_gb": round(reserve / 2 ** 30, 3), "free_gb": free_gb,
            "bytes_per_weight": per_weight, "optimizer": ft.optimizer, "anchor": ft.anchor,
            "window_steps": ft.window_steps if len(windows) > 1 else None, "extract_ranks": list(ft.extract_ranks),
            "active": None, "window_started_step": 0, "optimizer_resets": 0, "partial": False, "saves": 0,
            "delta": None, "continued_from": None, "exports": []}
    log.info("Fine-tune plan: %.1fM weights in %d layers, %d window(s) of %s weights (%s GiB each at %d bytes per "
             "weight; budget %.2f GiB = %s less %.2f GiB reserve); %s", controller.n_params / 1e6,
             len(controller.slots), len(windows), "/".join(f"{n / 1e6:.1f}M" for n in weights),
             "/".join(f"{g:.3f}" for g in info["window_gb"]), per_weight, budget / 2 ** 30,
             f"{free_gb:.2f} GiB free" if free_gb is not None else "no GPU limit", reserve / 2 ** 30,
             f"each window trains {ft.window_steps} steps, then the next comes up with a fresh optimizer"
             if len(windows) > 1 else "one window: nothing rotates")
    return controller, info


def _run(cfg: RunConfig, encode_only: bool, family_factory: Callable[[RunConfig], tuple[Any, Any]],
         status: StatusWriter | None) -> dict:
    ft = check_finetune_config(cfg)  # before anything is written: a refused fine-tune leaves no run folder
    check_resume(cfg)
    atomic_write_bytes(Path(cfg.output_dir) / "run_config.json",
                       json.dumps(dataclasses.asdict(cfg), default=str, indent=2).encode("utf-8"))
    loop_cfg = LoopConfig.from_dict(loop_settings(cfg, ft))
    check_loop_for_family(cfg.family, loop_cfg)
    samples = None if cfg.samples is None else SampleSettings.from_dict(cfg.samples)
    rights = resolve_rights(cfg)
    if status is not None:
        status.update(steps=loop_cfg.steps)
        status.set_state("downloading")  # family_factory resolves (and may download) the model files
    def stop_seen() -> bool:
        return status is not None and stop_requested(status.job_dir)

    family, stage = family_factory(cfg)
    if stop_seen():
        raise StopRequested("stopped while downloading")
    if ft is not None and not (callable(getattr(stage, "finetune_supported", None)) and stage.finetune_supported()):
        raise ValueError(f"{cfg.family} has no full fine-tune: turn finetune off to train a LoRA")
    probe_cfg = None
    held_out: list[str] = []
    resume_state: dict | None = None
    if cfg.probes is not None:
        if samples is None or not callable(getattr(stage, "render", None)):
            log.warning("probes need sample renders (a samples section and a stage that can render): they are ignored")
            cfg = dataclasses.replace(cfg, probes=None)
        else:
            probe_cfg, held_out, resume_state = _probe_setup(cfg)
    if status is not None:
        status.set_state("encoding")
    items = encode_dataset(cfg, family, stage, progress=None if status is None else status.encode_progress,
                           should_stop=stop_seen if status is not None else None,
                           held_out=held_out if probe_cfg is not None else None)
    if encode_only:
        if status is not None:
            status.finish("done")
        return {"items": len(items)}
    if stop_seen():
        raise StopRequested("stopped after encoding")
    torch.manual_seed(loop_cfg.seed)  # seeds the LoRA initialisation the stage draws while loading
    controller, ft_info, ft_model = None, {}, None
    if ft is not None:
        ft_model = {**(cfg.model or {}), "finetune": ft.to_dict()}  # the stage loads frozen, with no adapters
        nets = stage.load_trainable(ft_model)
        controller, ft_info = _plan_finetune(stage, nets, ft, ft_model)
        if status is not None:
            status.update(force=True, finetune=ft_info)
    else:
        nets = stage.load_trainable(cfg.model)
    out = Path(cfg.output_dir)
    job_root = status.job_dir if status is not None else out

    rendered: set[int] = set()  # steps that already have a sample set
    written_samples: list[str] = []
    scorer = None
    score_rows: list[dict] = []
    summaries: list[dict] = []
    if probe_cfg is not None:
        scorer = _make_scorer(cfg, stage, family, nets, probe_cfg, held_out, resume_state,
                              train_device=None if controller is None else str(controller.device))
        if status is not None:
            status.update(force=True, held_out=list(held_out))
        _save_probe_state(out, scorer, probe_cfg)  # a run that dies early can still be resumed with its held-out list

    def render_probe_set(step: int) -> None:
        """One probe set: every probe at every seed (one `stage.render` per seed), then the scores."""
        collected: list[dict] = []
        for seed in probe_cfg.seeds:
            if stop_seen():
                break
            probes = scorer.prompts
            named = [{"name": f"{p['name']}_s{seed}", "caption": p["caption"], "lyrics": p["lyrics"]} for p in probes]
            renders = None
            try:
                renders = stage.render(nets, named, samples.seconds, seed, samples.steps, samples.guidance,
                                       job_root / "samples", step)
                for p, r in zip(probes, renders):  # the stage yields in prompt order
                    written_samples.append(r["path"])
                    rel = rel_path(job_root, r["path"])
                    if status is not None:
                        status.add_sample({**r, "path": rel})
                    collected.append({"probe": p["name"], "id": p.get("id"), "seed": seed, "path": r["path"], "path_out": rel,
                                      "caption": p["caption"], "lyrics": p["lyrics"], "own": p["own"]})
                    if stop_seen():
                        break
            except Exception:  # a failed render must not end a long run: the log has the reason
                log.warning("probe render at step %d (seed %d) failed:\n%s", step, seed, traceback.format_exc())
            finally:
                close = getattr(renders, "close", None)
                if callable(close):
                    close()
        if not collected or stop_seen():
            return
        if status is not None:
            status.set_state("scoring")
        try:
            records = scorer.score_set(step, collected)
        except Exception:  # scoring never fails the run
            log.warning("scoring at step %d failed:\n%s", step, traceback.format_exc())
            records = []
        if records:
            add_rows(step, [{**r, "rendered_on": "instance"} for r in records])
            if step == 0:
                _save_probe_state(out, scorer, probe_cfg)

    last_renderer = ["instance"]  # where the latest probe rows were rendered

    def add_rows(step: int, records: list[dict]) -> None:
        """A probe set's score rows (rendered here, or arriving later from the PC, in any order): the rows and the
        per-step summaries stay sorted by step, and the step's summary is worked out again from all its rows."""
        from .probes import summarize

        if not records:
            return
        mem = getattr(scorer, "_memorization", None)
        score_rows[:] = by_step([*score_rows, *records])
        summary = summarize(step, [r for r in score_rows if r.get("step") == step], scorer.baseline,
                            getattr(mem, "LYRIC_THRESHOLD", 0.3))
        checkpoint = out / "checkpoints" / f"checkpoint-{step:06d}"
        summary["checkpoint"] = rel_path(job_root, checkpoint) if step and (checkpoint / "state.json").is_file() else None
        summaries[:] = by_step([*(s for s in summaries if s.get("step") != step), summary])
        if status is not None:
            status.update(force=True, scores=list(score_rows), probe_summary=list(summaries))
        label = records[0].get("rendered_on") or "instance"
        if label != last_renderer[0]:
            log.info("Remote render: probes now render on %s (they rendered on %s before)", label, last_renderer[0])
            last_renderer[0] = label

    def render_sample_set(step: int) -> None:
        """One plain sample set (no probes) at `step`, on this machine."""
        prompts = samples.prompts or default_sample_prompts(cfg, stage)
        renders = None
        try:
            renders = stage.render(nets, prompts, samples.seconds, samples.seed, samples.steps, samples.guidance,
                                   job_root / "samples", step)
            for r in renders:
                written_samples.append(r["path"])
                if status is not None:
                    status.add_sample({**r, "path": rel_path(job_root, r["path"])})
                if stop_seen():  # the remaining prompts are skipped
                    break
        except Exception:  # a failed sample must not end a long run: the log has the reason
            log.warning("sample render at step %d failed:\n%s", step, traceback.format_exc())
        finally:
            close = getattr(renders, "close", None)
            if callable(close):
                close()  # a generator left half way runs its clean-up (devices, caches)

    kind = "probe" if scorer is not None else "sample"
    remote: remoterender.RemoteRenderer | None = None  # while sets may go to a helper on the user's PC (0.10.0)
    sections: tuple = ()

    def write_prepare() -> None:
        """prepare/ after the first set this process rendered (amendment 4): from here on sets may be delegated."""
        model_sec, samples_sec, probes_sec = sections
        fields = {"model": model_sec, "license_accepted": bool((cfg.model or {}).get("license_accepted")),
                  "samples": samples_sec,
                  "probes": None if probes_sec is None else {**probes_sec,
                                                             "prompts": [dict(p) for p in scorer.prompts]},
                  "audio_source": _audio_source(cfg, stage, family),
                  "supports_lyrics": bool(getattr(stage, "supports_lyrics", True))}
        try:
            fields["env"] = {"gpu": torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else "",
                             "torch": str(torch.__version__)}
        except Exception:  # environment diagnostics must never prevent preparation
            pass
        try:
            remote.write_prepare(fields, scorer)
        except Exception:  # remote render never fails the run
            log.warning("Remote render: could not write prepare/, every set renders here:\n%s", traceback.format_exc())
            remote.off_reason = "prepare/ could not be written"

    def round_prompts() -> list[dict]:
        """The set as a round's prompts; `name` is the file stem the stage writes (the same rule as an inline render)."""
        if scorer is not None:
            out_prompts = []
            for seed in probe_cfg.seeds:
                names = remoterender.stage_names([f"{p['name']}_s{seed}" for p in scorer.prompts])
                out_prompts += [{"name": n, "caption": p["caption"], "lyrics": p["lyrics"], "probe": p["name"],
                                 "id": p.get("id") or p["name"], "seed": int(seed), "own": p.get("own")}
                                for n, p in zip(names, scorer.prompts)]
            return out_prompts
        prompts = samples.prompts or default_sample_prompts(cfg, stage)
        names = remoterender.stage_names([p.get("name") for p in prompts])
        return [{"name": n, "caption": p.get("caption", ""), "lyrics": p.get("lyrics", ""), "probe": None, "id": None,
                 "seed": int(samples.seed), "own": None} for n, p in zip(names, prompts)]

    def apply_taken(r, got, score: bool = True) -> None:
        """A round's songs are in the run's samples folder: list them, and add its score rows (or score the songs here
        when the PC could not)."""
        for s in got.samples:
            written_samples.append(s["path"])
        if status is not None:
            status.add_samples([{**s, "path": rel_path(job_root, s["path"])} for s in got.samples])
        log.info("Remote render: the %s set of step %d came back from %s", r.kind, r.step, got.label)
        if r.kind != "probe" or scorer is None:
            return
        rows = got.rows
        if rows is None:
            if not score:
                return
            collected = [{"probe": p["probe"], "id": p["id"], "seed": p["seed"], "path": s["path"],
                          "path_out": rel_path(job_root, s["path"]), "caption": p["caption"], "lyrics": p["lyrics"],
                          "own": p["own"]} for p, s in zip(r.prompts, got.samples)]
            log.info("Remote render: scoring the songs of step %d here (the helper does not score)", r.step)
            try:
                with eval_mode(nets):
                    rows = [{**x, "rendered_on": got.label} for x in scorer.score_set(r.step, collected)]
            except Exception:  # scoring never fails the run
                log.warning("scoring at step %d failed:\n%s", r.step, traceback.format_exc())
                return
        add_rows(r.step, rows)

    def render_round_here(r) -> None:
        """A round that did not come back usable: rendered (and scored) here from the adapter state it was sent with,
        the live weights restored after (amendment 8)."""
        log.info("Remote render: rendering the %s set of step %d here from the weights it was sent with", r.kind, r.step)
        before = status.data["state"] if status is not None else None
        if status is not None:
            status.set_state("sampling")
        try:
            with remoterender.swapped_adapter(nets, r.state), eval_mode(nets):
                if r.kind == "probe" and scorer is not None:
                    render_probe_set(r.step)
                else:
                    render_sample_set(r.step)
        finally:
            if status is not None and before in ("training", "sampling", "scoring"):
                status.set_state(before)

    def finish(r, state: str) -> None:
        got = remote.settle(r, state)
        if got is not None:
            apply_taken(r, got)
        elif not stop_seen():
            render_round_here(r)

    def remote_guard(what: str, fn, *args):
        """MT (review fix): remote render never ends the run. Any error in it (a full GPU in a fallback render, a full
        disk, a reply nobody expected) turns delegation off for the rest of the run; the rounds still out are dropped,
        not waited for. Returns fn's result, or None after an error."""
        try:
            return fn(*args)
        except StopRequested:  # a STOP is not a remote failure (review fix)
            raise
        except Exception:
            log.warning("Remote render: %s failed; every set renders here for the rest of the run:\n%s", what,
                        traceback.format_exc())
            remote.off_reason = remote.off_reason or f"{what} failed"
            try:
                abandon_rounds()  # rounds already back are kept (review fix); the open ones are dropped
            except Exception:  # noqa: BLE001
                log.warning("Remote render: the rounds still out were dropped:\n%s", traceback.format_exc())
                remote.rounds.clear()
            return None

    def service_rounds(force: bool = True) -> None:
        for r, state in remote.due(force):
            finish(r, state)

    def abandon_rounds() -> None:
        for r, got in remote.abandon_all():
            apply_taken(r, got, score=False)

    def drain_rounds() -> None:
        """Before the final set: wait for the rounds still out (while the helper is fresh, up to a cap), else take them
        back and render them here. A STOP meanwhile abandons them."""
        for r in list(remote.rounds):
            if r not in remote.rounds:
                continue
            state = remote.wait_for(r, stop_seen)
            if state == "stopped":
                abandon_rounds()
                return
            finish(r, state)

    def delegate(step: int) -> bool:
        """Hand the set at `step` to the helper when that is allowed (a set due with two rounds out takes the oldest
        back first, amendment 1). False: it renders here."""
        if not remote.can_delegate(kind):
            return False
        if len(remote.rounds) >= remoterender.MAX_OUTSTANDING:
            finish(*remote.take_back_oldest())
            if not remote.can_delegate(kind):
                return False
        try:
            remote.submit(kind, step, round_prompts(), remoterender.adapter_state(nets), seconds=samples.seconds,
                          steps=samples.steps, guidance=samples.guidance, seed=samples.seed)
        except (OSError, ValueError, remoterender.RemoteRenderError) as e:
            log.info("Remote render: the set at step %d renders here (%s)", step, e)
            return False
        log.info("Remote render: the %s set of step %d went to the helper %s; training goes on", kind, step,
                 remote.label)
        return True

    def hand_off(step: int) -> bool:
        """The remote part of a set: rounds that came back are taken, the final set drains first; True when this set
        went to the helper."""
        remote.note_set(kind)
        service_rounds()
        if step >= loop_cfg.steps:
            drain_rounds()
            return False
        return delegate(step)

    def render_set(step: int, back_to: str) -> None:
        """One sample (or probe) set at `step` (the nets are already in eval mode under no_grad): handed to the helper
        when one is ready, else rendered here. The final set always renders here, after the drain."""
        if step in rendered or stop_seen():
            return
        rendered.add(step)
        if remote is not None:
            if remote_guard("handing a set to the helper", hand_off, step):
                return
            if stop_seen():
                return
        if status is not None:
            status.set_state("sampling")
        t0 = time.perf_counter()  # MT: perf_counter, monotonic ticks in ~16 ms on Windows
        if scorer is not None:
            render_probe_set(step)
        else:
            render_sample_set(step)
        if remote is not None and not stop_seen():
            remote.note_own(kind, time.perf_counter() - t0)
            if not remote.prepared and not remote.off_reason:
                write_prepare()
        if status is not None:
            status.set_state(back_to)

    every_steps: list[tuple[int, Callable[[int], None]]] = []
    if samples is not None and not callable(getattr(stage, "render", None)):
        log.warning("this stage cannot render samples; the samples section is ignored")
        samples = None
    # MT: the PC loads the model from family and variant only, so a run on its own model files keeps every set here
    own_files = [k for k in ("dit_dir", "vae_dir", "text_encoder_dir", "model_dir") if (cfg.model or {}).get(k)]
    if status is not None and remoterender.supported_host():
        if own_files and cfg.remote_render == "auto" and samples is not None:
            log.info("Remote render: off, this run uses its own model files (%s) that a PC would not have",
                     ", ".join(own_files))
        if ft is not None and cfg.remote_render == "auto" and samples is not None:
            log.info("Remote render: off, a full fine-tune's renders need the whole fine-tuned model, which a PC "
                     "would not have")
        if cfg.remote_render == "auto" and samples is not None and not own_files and ft is None:
            try:
                sections = _remote_sections(cfg, family, samples, probe_cfg, held_out)
                remote = remoterender.RemoteRenderer(job_root, cfg.family, sample_rate=_sample_rate(stage, cfg.family))
                remote.start_run(job_root.name, *sections)
            except Exception:  # remote render never fails the run
                log.warning("Remote render: could not publish the run, every set renders here:\n%s",
                            traceback.format_exc())
                remote = None
        else:  # an earlier run's folder in this job folder must not invite a helper
            shutil.rmtree(remoterender.remote_dir(job_root), ignore_errors=True)
    if samples is not None:
        if scorer is not None:
            # probes always get a step-0 baseline (whatever samples.at_start says); a resumed run reads its baseline
            # from the state file, or renders one with the LoRA switched off when the stage can
            if cfg.resume_from is None:
                with eval_mode(nets):
                    render_set(0, "training")
            elif not scorer.baseline:
                off = getattr(stage, "adapters_off", None)
                if callable(off):
                    with eval_mode(nets), off():
                        render_set(0, "training")
                else:
                    log.warning("no probes_state.json for the run being resumed and the stage cannot switch its LoRA "
                                "off: no step-0 baseline, so from_start and the drift stay empty")
        elif samples.at_start and cfg.resume_from is None:
            with eval_mode(nets):
                render_set(0, "training")
        if samples.every > 0:
            every_steps.append((samples.every, lambda step: render_set(step, "training")))

    def on_step(step: int, loss: float, lr: float) -> None:
        log.info("step %d/%d  loss %.4f  lr %.3g", step, loop_cfg.steps, loss, lr)
        if status is not None:
            status.step(step, loss, lr)
        if remote is not None and remote.rounds:  # a stat or two, at most once a second
            remote_guard("taking the helper's rounds", service_rounds, False)

    if stop_seen():  # during the step-0 sample set, or while the model loaded
        if remote is not None:
            remote.close()
        raise StopRequested("stopped before training")

    def on_resume(step: int) -> None:
        if status is not None:  # a resumed run shows its restored step, not 0
            status.update(force=True, step=step, steps=loop_cfg.steps)

    def on_skip(step: int, total: int) -> None:  # the loop has logged the step; the Monitor shows the count
        if status is not None:
            status.update(skipped_steps=total)

    ft_run = None
    ft_paths: dict[str, Path] = {}  # fine-tune: the delta file and every LoRA written so far, by name
    if ft is not None:
        def ft_show() -> None:
            if status is not None:
                status.update(force=True, finetune=ft_info,
                              exports={k: rel_path(job_root, p) for k, p in ft_paths.items()})

        def on_ft_window(step: int, index: int, optimizer) -> None:
            ft_info.update(active=index, window_started_step=step, optimizer_resets=controller.rotations)
            if step:
                log.info("Fine-tune: window %d/%d is up at step %d (fresh optimizer, reset %d)", index + 1,
                         len(controller.windows), step, controller.rotations)
            ft_show()

        def on_ft_save(save) -> None:
            """A save point: the factors of the current deltas, one LoRA per rank through the family's own export."""
            before = status.data["state"] if status is not None else None
            if status is not None:
                status.set_state("exporting")
            try:
                if save.delta_path is not None:
                    ft_paths["delta"] = Path(save.delta_path)
                factors = controller.extract(ft.extract_ranks)
                written_now: list[Path] = []
                if any(factors.values()):
                    export_meta = {"trainer": "RulZ Music Trainer", "steps": save.step, "full_fine_tune": True,
                                   "rights_source": rights["source"], "rights_note": rights["note"]}
                    written_now = [Path(p) for p in stage.finetune_export(
                        factors, out, cfg.name, step=save.step, final=save.final, partial=save.partial,
                        meta=export_meta)]
                else:
                    log.warning("Fine-tune save at step %d: no layer has moved yet, so no LoRA was extracted", save.step)
                for p in written_now:
                    ft_paths[p.name] = p
                ft_info.update(saves=ft_info["saves"] + 1, last_save_step=save.step, partial=save.partial,
                               delta=None if save.delta_path is None else rel_path(job_root, save.delta_path),
                               exports=[rel_path(job_root, p) for p in ft_paths.values()],
                               continued_from=controller.continued_from)
                log.info("Fine-tune save at step %d%s: delta %s; LoRA files %s", save.step,
                         " (partial cycle: the layers have trained unequal steps)" if save.partial else "",
                         "kept" if save.delta_path is not None else "not saved",
                         ", ".join(p.name for p in written_now) or "none")
                ft_show()
            finally:
                if status is not None and before in ("training", "sampling", "scoring"):
                    status.set_state(before)

        if ft.resume:
            # after the step-0 baseline set above: that one is the base model's. Strict: a delta of another model, variant,
            # quantization or target set is refused here, before any training.
            layers = controller.load_delta(ft.resume)
            ft_info.update(continued_from=str(ft.resume), resumed_layers=layers)
            log.info("Fine-tune: continuing from %s (%d layers have a delta; fresh optimizer and schedule, not an "
                     "exact resume)", ft.resume, layers)
        steps_total = loop_cfg.steps
        if len(controller.windows) > 1 and steps_total < len(controller.windows) * ft.window_steps:
            log.warning("Fine-tune: %d steps do not finish one cycle of %d windows x %d steps: the last save is "
                        "labelled partial (the layers trained unequal steps)", steps_total, len(controller.windows),
                        ft.window_steps)
        model_meta = {k: v for k, v in (cfg.model or {}).items() if k not in (*FILE_KEYS, "model_dir", "device")}
        ft_run = FineTuneRun.from_config(
            controller, ft, on_save=on_ft_save, on_window=on_ft_window,
            delta_metadata={"name": cfg.name, "trainer": "RulZ Music Trainer", "model": model_meta,
                            "rights_source": rights["source"], "rights_note": rights["note"],
                            "extract_ranks": list(ft.extract_ranks), **_license_meta(stage)})
    if status is not None:
        status.set_state("training")
    def on_checkpoint(path) -> None:
        if scorer is not None:  # the state this checkpoint can be resumed with: held-out list, probes, baseline
            _save_probe_state(out, scorer, probe_cfg, checkpoint=path)
        if status is not None:
            status.add_checkpoint(path)

    try:
        save_steps = set()
        if scorer is not None and samples is not None and ft is None:  # a fine-tune has no checkpoint to keep per probe set
            save_steps.add(loop_cfg.steps)
            if samples.every > 0:
                save_steps.update(range(samples.every, loop_cfg.steps + 1, samples.every))
        result = train(stage, items, loop_cfg, nets=nets, resume_from=cfg.resume_from, on_step=on_step,
                       should_stop=None if status is None else (lambda: stop_requested(status.job_dir)),
                       every_steps=every_steps, save_steps=save_steps, on_checkpoint=on_checkpoint, on_resume=on_resume,
                       finetune=ft_run, on_skip=on_skip)
        if result.skipped_steps:
            log.warning("%d step(s) of this run were left out for non-finite gradients", result.skipped_steps)
        stopped = result.stopped
        if remote is not None:
            if stopped or stop_seen():
                remote_guard("dropping the helper's rounds", abandon_rounds)  # never promised: not rendered
            else:
                remote_guard("waiting for the helper's last rounds", drain_rounds)
        if samples is not None and not stopped and result.step not in rendered:
            with eval_mode(nets):
                render_set(result.step, "training")  # the state moves on to exporting just below
    finally:
        if remote is not None:
            if remote.stats["rounds"] or remote.stats["taken_back"]:
                log.info("Remote render: %s", remote.summary())
            remote.close()  # remote_render/ goes after the final drain (its lora.pt copies are large)
        if scorer is not None:
            scorer.close()  # frees the scorer models
    if stop_seen():  # a STOP on the last step, in the final sample set or before the export ends the run as stopped
        stopped = True

    if status is not None:
        status.set_state("exporting")
    written: dict[str, Any] = {"checkpoints": [str(p) for p in result.checkpoints]}
    meta = {"trainer": "RulZ Music Trainer", "steps": result.step, "rights_source": rights["source"],
            "rights_note": rights["note"]}
    if ft is not None:  # the loop's last save already wrote the delta and the LoRAs (on_ft_save)
        paths = dict(ft_paths)
        written["finetune"] = {k: v for k, v in ft_info.items() if k != "exports"}
    elif hasattr(stage, "export_run"):
        paths = stage.export_run(out, cfg.name, meta)
    else:  # Compatibility with stages implementing the original export interface.
        single = out / f"{cfg.name}.safetensors"
        stage.export(fmt="ace_peft", path=single, **meta)
        paths = {"lora": single}
        if cfg.family == "acestep15" and stage.supports_peft_folder():
            folder = out / f"{cfg.name}_peft"
            stage.export(fmt="peft_folder", path=folder, **meta)
            paths["peft_folder"] = folder
    paths.update(comfy_workflows(cfg, paths))
    written.update({key: str(path) for key, path in paths.items()})
    exports = {key: rel_path(job_root, path) for key, path in paths.items()}
    written["final_loss"] = result.losses[-1] if result.losses else None
    written["stopped"] = stopped
    if samples is not None:
        written["samples"] = written_samples
    if scorer is not None:
        written["probe_summary"] = summaries
        written["held_out"] = list(held_out)
    if status is not None:
        status.update(force=True, exports=exports)
        status.finish("stopped" if stopped else "done")
    return written


def comfy_workflows(cfg: RunConfig, paths: dict[str, Any]) -> dict[str, Path]:
    """A ComfyUI workflow next to each ComfyUI LoRA file of an export (rulzmusic.comfy_workflow): the run's "lora", and
    for a full fine-tune each extracted `<name>-ft-r<rank>.safetensors`. Keys: "workflow" for the run's LoRA,
    "<file stem>.workflow" for the others. A workflow that cannot be written is logged and left out: the LoRA is
    what matters."""
    from .comfy_workflow import write_workflow

    targets: list[tuple[str, Path]] = []
    if paths.get("lora"):
        targets.append(("workflow", Path(paths["lora"])))
    for key, value in paths.items():
        p = Path(value)
        if key != "lora" and re.fullmatch(r".+-ft-r\d+\.safetensors", p.name):
            targets.append((p.stem + ".workflow", p))
    out: dict[str, Path] = {}
    for key, lora_file in targets:
        try:
            written = write_workflow(cfg, lora_file)
        except Exception as e:  # noqa: BLE001
            log.warning("could not write the ComfyUI workflow for %s: %s", lora_file.name, e)
            continue
        if written is not None:
            out[key] = written
    return out


def check_run_config(path: str | Path) -> dict[str, Any]:
    """What `--check` answers for a config file, as one JSON-able dict: {"ok": True, "job", "family", "name", "steps",
    "dataset", "output_dir", "files", "arch"} or {"ok": False, "error"}. Nothing is created or started (no status file,
    no folder). `job` is the last part of `output_dir`, which a run sent to another machine must write as
    `output/<job>`. Checks: the config parses, the dataset folder exists and holds songs, the loop settings are valid,
    and a family that needs the owner's licence acceptance has it (`model.license_accepted` true)."""
    try:
        cfg = RunConfig.from_yaml(path)
        if not Path(cfg.dataset).is_dir():
            return {"ok": False, "error": f"Dataset folder not found: {cfg.dataset}"}
        files = scan_dataset(cfg.dataset)
        if not files:
            raise ValueError(f"no audio files ({', '.join(AUDIO_EXTS)}) in {cfg.dataset}")
        ft = check_finetune_config(cfg)
        check_resume(cfg)
        loop = LoopConfig.from_dict(loop_settings(cfg, ft))
        check_loop_for_family(cfg.family, loop)
        if cfg.family == "stableaudio3" and (cfg.model or {}).get("license_accepted") is not True:
            raise ValueError("Stable Audio 3 needs the Stability AI Community License and the Gemma Terms of Use "
                             "accepted in the WebUI first (model.license_accepted is not true)")
        if cfg.family == "yue2" and (cfg.model or {}).get("license_accepted") is not True:
            raise ValueError("YuE2's weights are non-commercial (CC BY-NC 4.0): accept that in the WebUI first "
                             "(model.license_accepted is not true)")
        parts = PurePosixPath(str(cfg.output_dir).replace("\\", "/")).parts
        if len(parts) != 2 or parts[0] != "output" or parts[1] in ("", ".", ".."):
            raise ValueError(f"output_dir must be output/<job name> for a run on this machine, not {cfg.output_dir!r}")
        variant = (cfg.model or {}).get("variant") or ""
        return {"ok": True, "job": parts[1], "family": cfg.family, "name": cfg.name, "steps": loop.steps,
                "dataset": cfg.dataset, "output_dir": str(cfg.output_dir), "files": len(files),
                "arch": f"{cfg.family}-{variant}" if variant else cfg.family,
                **({"finetune": True} if ft is not None else {})}
    except (ValueError, TypeError, OSError, yaml.YAMLError) as e:
        return {"ok": False, "error": str(e) or type(e).__name__}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rulzmusic.train", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", help="run config (YAML)")
    parser.add_argument("--encode-only", action="store_true", help="fill the cache and stop")
    parser.add_argument("--job-dir", help="run folder: status.json is written there and a STOP file there ends the "
                                          "run (the WebUI's contract)")
    parser.add_argument("--check", action="store_true",
                        help="only check the config (dataset folder, settings, licence flag) and print one JSON line; "
                             "nothing is created or started (what a run sent to a rented machine is checked with)")
    args = parser.parse_args(argv)
    if args.check:  # before the status writer: it would create the run folder
        answer = check_run_config(args.config)
        print(json.dumps(answer))
        return 0 if answer["ok"] else 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cap_cpu_threads()
    status: StatusWriter | None = None
    try:
        if args.job_dir:
            status = StatusWriter(args.job_dir, Path(args.job_dir).name, 0)
        written = run(RunConfig.from_yaml(args.config), encode_only=args.encode_only, status=status)
    except KeyboardInterrupt:
        log.error("interrupted")
        if status is not None and status.data["state"] not in ("done", "stopped", "failed"):
            status.finish("failed", "interrupted")
        return 130
    except Exception as e:  # ValueError / FileNotFoundError are mistakes in the setup: the message is enough
        log.error("%s", e, exc_info=not isinstance(e, (ValueError, FileNotFoundError)))
        if status is not None and status.data["state"] != "failed":
            status.finish("failed", str(e) or type(e).__name__)
        return 1
    log.info("done: %s", json.dumps(written, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
