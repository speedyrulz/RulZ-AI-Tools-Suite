"""Command line: encode a dataset folder into the cache, train a LoRA, export it.

    python -m rulzmusic.train config.yaml            encode (if needed), train, export
    python -m rulzmusic.train config.yaml --encode-only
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
    samples: {every: 250, at_start: true, seconds: 30, steps: 50, guidance: 7.0, seed: 42, prompts: []}
    rights: {source: own, note: ""}       # own | licensed | public-domain | other; written into the exports

Without a `samples` section no audio is rendered. Without `rights` the dataset's `.rulz_dataset.json` is read, then
"unknown" is recorded.

Hidden files and folders (a name starting with ".") never train, as in RulZ AI Trainer.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import logging
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

import torch
import yaml

from .core.cache import CacheManifest, atomic_write_bytes, is_valid, read_manifest, write_manifest
from .core.config import LoopConfig
from .core.loop import eval_mode, train
from .status import StatusWriter, rel_path, stop_requested

log = logging.getLogger("rulzmusic")

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus")
META_KEYS = ("caption", "bpm", "keyscale", "timesignature", "language", "custom_tag", "duration")


def scan_dataset(folder: str | Path) -> list[Path]:
    """Audio files under `folder`, recursively, sorted; hidden files and folders are skipped."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset folder {root} does not exist")
    found = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            found.append(p)
    return found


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
    A caption or lyrics file wins over the same field in the JSON."""
    item: dict[str, Any] = {"audio_path": str(audio)}
    base = audio.with_suffix("")  # every sidecar is "<name>" + its own ending: "song.v2.wav" has "song.v2.json"
    meta_file = Path(str(base) + ".json")
    if meta_file.is_file():
        meta = json.loads(_read_text(meta_file) or "{}")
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

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        missing = [k for k in ("family", "dataset", "output_dir") if not d.get(k)]
        if missing:
            raise ValueError(f"missing config keys: {', '.join(missing)}")
        if d.get("samples") is not None:
            SampleSettings.from_dict(d["samples"])  # refuse a bad section now, not after the encoding
        if d.get("rights") is not None:
            check_rights(d["rights"])
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


FILE_KEYS = ("dit_dir", "vae_dir", "text_encoder_dir", "hf_cache_dir")


def build_family(cfg: RunConfig):
    """The family and its trainable stage for a run (only ACE-Step 1.5 so far)."""
    if cfg.family != "acestep15":
        raise ValueError(f"unknown family {cfg.family!r}; this version trains acestep15 only")
    from .families import get_family
    from .families.acestep15.stage import AceStepSettings

    known = {f.name for f in dataclasses.fields(AceStepSettings)}
    unknown = sorted(set(cfg.model) - known - set(FILE_KEYS))
    if unknown:
        raise ValueError(f"unknown model keys: {', '.join(unknown)}")
    settings = AceStepSettings(**{k: (tuple(v) if k == "targets" else v) for k, v in cfg.model.items() if k in known})
    family = get_family("acestep15", settings=settings)
    family.configure(cfg.model)
    return family, family.stages["acoustic"]


def check_loop_for_family(family_name: str, loop: LoopConfig) -> None:
    """ACE-Step 1.5's decoder drops its attention masks (the official code sets them to None), so padded frames would
    be attended to: until that is handled, one item per micro-batch (use grad_accum for a larger batch)."""
    if family_name == "acestep15" and loop.batch_size != 1:
        raise ValueError("acestep15 trains with batch_size 1 (its decoder ignores attention masks, so padded clips "
                         "would leak into each other); raise grad_accum instead")


def _cache_name(audio: Path, dataset: Path) -> str:
    """Cache file of an audio file: its relative path with the extension, made filesystem-safe, plus a short hash of
    the exact relative POSIX path, so "song.wav" / "song.mp3" and "a/b.wav" / "a__b.wav" never share an entry."""
    posix = audio.relative_to(dataset).as_posix()
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", posix)[-100:]
    return f"{safe}-{hashlib.sha256(posix.encode('utf-8')).hexdigest()[:10]}.pt"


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


def default_sample_prompts(cfg: RunConfig, stage) -> list[dict]:
    """"in_style" (the first dataset item's caption and lyrics) and "instrumental" (its caption, no lyrics)."""
    files = scan_dataset(cfg.dataset)
    first = read_sidecars(files[0]) if files else {}
    caption_of = getattr(stage, "sample_caption", None)  # the stage may apply the item's custom tag
    caption = caption_of(first) if callable(caption_of) else first.get("caption", "")
    lyrics = "[Instrumental]" if _audio_source(cfg, stage) == "instrumental" else first.get("lyrics", "")
    return [{"name": "in_style", "caption": caption, "lyrics": lyrics},
            {"name": "instrumental", "caption": caption, "lyrics": "[Instrumental]"}]


class StopRequested(Exception):
    """The run's STOP file appeared before the training began: nothing was trained."""


def encode_dataset(cfg: RunConfig, family, stage, progress: Callable[[int, int], None] | None = None,
                   should_stop: Callable[[], bool] | None = None) -> list[dict]:
    """Encode every audio file into the cache folder (reusing valid entries) and return the cached items.
    `progress(done, total)` is called before the first file and after each one. `should_stop()` is asked before each
    file; when it returns True the encoders are released and StopRequested is raised (the entries written so far
    stay in the cache)."""
    dataset = Path(cfg.dataset)
    files = scan_dataset(dataset)
    if not files:
        raise ValueError(f"no audio files ({', '.join(AUDIO_EXTS)}) in {dataset}")
    instrumental = _audio_source(cfg, stage, family) == "instrumental"
    if instrumental:
        from .prep.stems import stem_path, stems_current

        missing = [audio.relative_to(dataset).as_posix() for audio in files if not stems_current(dataset, audio)]
        if missing:
            shown = ", ".join(missing[:5])
            more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            raise ValueError(
                f"{len(missing)} of {len(files)} song(s) have no current instrumental stem ({shown}{more}): "
                "run Prepare with Stems first"
            )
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
    items = []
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
        key = _item_key(source_audio, sidecars, settings)
        if target.is_file():
            try:
                entry = torch.load(target, map_location="cpu", weights_only=True)
            except Exception:  # a damaged entry is encoded again
                entry = None
            if isinstance(entry, dict) and entry.get("item_key") == key:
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
    try:
        return _run(cfg, encode_only, family_factory, status)
    except StopRequested:
        return _stopped_untrained(status)
    except Exception as e:
        if status is not None and status.data["state"] != "failed":
            status.finish("failed", str(e) or type(e).__name__)
        raise


def _stopped_untrained(status: StatusWriter | None) -> dict:
    """End a run whose STOP came before any training step: state `stopped`, nothing saved or exported."""
    log.info("stopped before any training step: no checkpoint saved and nothing exported")
    if status is not None:
        status.finish("stopped")
    return {"checkpoints": [], "stopped": True, "final_loss": None}


def _run(cfg: RunConfig, encode_only: bool, family_factory: Callable[[RunConfig], tuple[Any, Any]],
         status: StatusWriter | None) -> dict:
    loop_cfg = LoopConfig.from_dict({**cfg.train, "output_dir": str(Path(cfg.output_dir) / "checkpoints")})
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
    if status is not None:
        status.set_state("encoding")
    items = encode_dataset(cfg, family, stage, progress=None if status is None else status.encode_progress,
                           should_stop=stop_seen if status is not None else None)
    if encode_only:
        if status is not None:
            status.finish("done")
        return {"items": len(items)}
    if stop_seen():
        raise StopRequested("stopped after encoding")
    torch.manual_seed(loop_cfg.seed)  # seeds the LoRA initialisation the stage draws while loading
    nets = stage.load_trainable(cfg.model)
    out = Path(cfg.output_dir)
    job_root = status.job_dir if status is not None else out

    rendered: set[int] = set()  # steps that already have a sample set
    written_samples: list[str] = []

    def render_set(step: int, back_to: str) -> None:
        """One sample set at `step` (the nets are already in eval mode under no_grad)."""
        if step in rendered or stop_seen():
            return
        rendered.add(step)
        if status is not None:
            status.set_state("sampling")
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
        if status is not None:
            status.set_state(back_to)

    every_steps: list[tuple[int, Callable[[int], None]]] = []
    if samples is not None and not callable(getattr(stage, "render", None)):
        log.warning("this stage cannot render samples; the samples section is ignored")
        samples = None
    if samples is not None:
        if samples.at_start and cfg.resume_from is None:
            with eval_mode(nets):
                render_set(0, "training")
        if samples.every > 0:
            every_steps.append((samples.every, lambda step: render_set(step, "training")))

    def on_step(step: int, loss: float, lr: float) -> None:
        log.info("step %d/%d  loss %.4f  lr %.3g", step, loop_cfg.steps, loss, lr)
        if status is not None:
            status.step(step, loss, lr)

    if stop_seen():  # during the step-0 sample set, or while the model loaded
        raise StopRequested("stopped before training")

    def on_resume(step: int) -> None:
        if status is not None:  # a resumed run shows its restored step, not 0
            status.update(force=True, step=step, steps=loop_cfg.steps)

    if status is not None:
        status.set_state("training")
    result = train(stage, items, loop_cfg, nets=nets, resume_from=cfg.resume_from, on_step=on_step,
                   should_stop=None if status is None else (lambda: stop_requested(status.job_dir)),
                   every_steps=every_steps, on_checkpoint=None if status is None else status.add_checkpoint, on_resume=on_resume)
    stopped = result.stopped
    if samples is not None and not stopped and result.step not in rendered:
        with eval_mode(nets):
            render_set(result.step, "training")  # the state moves on to exporting just below
    if stop_seen():  # a STOP on the last step, in the final sample set or before the export ends the run as stopped
        stopped = True

    if status is not None:
        status.set_state("exporting")
    written: dict[str, Any] = {"checkpoints": [str(p) for p in result.checkpoints]}
    meta = {"trainer": "RulZ Music Trainer", "steps": result.step, "rights_source": rights["source"],
            "rights_note": rights["note"]}
    single = out / f"{cfg.name}.safetensors"
    stage.export(fmt="ace_peft", path=single, **meta)
    written["lora"] = str(single)
    exports = {"lora": rel_path(job_root, single)}
    if cfg.family == "acestep15":
        folder = out / f"{cfg.name}_peft"
        stage.export(fmt="peft_folder", path=folder, **meta)
        written["peft_folder"] = str(folder)
        exports["peft_folder"] = rel_path(job_root, folder)
    written["final_loss"] = result.losses[-1] if result.losses else None
    written["stopped"] = stopped
    if samples is not None:
        written["samples"] = written_samples
    if status is not None:
        status.update(force=True, exports=exports)
        status.finish("stopped" if stopped else "done")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rulzmusic.train", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("config", help="run config (YAML)")
    parser.add_argument("--encode-only", action="store_true", help="fill the cache and stop")
    parser.add_argument("--job-dir", help="run folder: status.json is written there and a STOP file there ends the "
                                          "run (the WebUI's contract)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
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
