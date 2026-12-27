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
    exclude: [sub/demo.wav]               # songs this run leaves out
    trim: {live.wav: [4.5, 180]}          # the part of a song that is used, in seconds (null: to its end)

Without a `samples` section no audio is rendered. Without a `probes` section the sample sets are the plain ones
(no held-out songs, no scores). With held-out songs the loss on up to four of them is measured a few times during the run
(rulzmusic.heldout). Without `rights` the dataset's `.rulz_dataset.json` is read, then
"unknown" is recorded. `exclude` and `trim` also come from that file when the config does not have them.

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
import io
import json
import logging
import re
import shutil
import sys
import time
import traceback
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import torch
import yaml

from . import heldout, remoterender
from .common.machine import cap_cpu_threads
from .core.cache import CacheManifest, atomic_write_bytes, is_valid, read_manifest, write_manifest
from .core.config import FinetuneConfig, LoopConfig
from .core.loop import DELTA_FILE, FineTuneRun, eval_mode, train
from .runsettings import (  # noqa: F401 - also read from here
    AUDIO_EXTS, META_KEYS, scan_dataset, _read_text, read_sidecars, RIGHTS_SOURCES, RIGHTS_DATASET_FILE,
    SampleSettings, check_rights, RunConfig, check_export_name, check_finetune_config, check_resume, loop_settings, FILE_KEYS,
    FAMILY_LOOP_DEFAULTS, check_loop_for_family, _cache_name, _item_key, is_cache_name,
    resolve_rights, run_songs, song_edits, trim_item)
from .status import StatusWriter, by_step, rel_path, stop_requested

log = logging.getLogger("rulzmusic")


def build_family(cfg: RunConfig):
    """The family and its trainable stage for a run."""
    from .families import family_module

    return family_module(cfg.family).build(cfg)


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
    probes on, the first *training* song: the held-out songs (`held_out`, else resolved here) are skipped. An excluded
    song is always skipped."""
    files = run_songs(cfg, held_out).training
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
                   should_stop: Callable[[], bool] | None = None, held_out: list[str] | None = None,
                   on_encoded: Callable[[float], None] | None = None,
                   held_items: dict[str, Any] | None = None) -> list[dict]:
    """Encode every training song into the cache folder (reusing valid entries) and return the cached items.
    `progress(done, total)` is called before the first file and after each one. `should_stop()` is asked before each
    file; when it returns True the encoders are released and StopRequested is raised (the entries written so far
    stay in the cache). With probes on, the held-out songs (`held_out`, else resolved here) are not among the
    items; excluded songs never are, and a folder with no training song left is refused. `on_encoded(seconds)` is called
    for each song that was really encoded, but not for the first: the stages load their encoders in it. The keys of
    `held_items` are the held-out songs whose loss is measured: they are encoded last, each into its value, and one that
    cannot be is taken out with a warning."""
    dataset = Path(cfg.dataset)
    if not scan_dataset(dataset):
        raise ValueError(f"no audio files ({', '.join(AUDIO_EXTS)}) in {dataset}")
    instrumental = _audio_source(cfg, stage, family) == "instrumental"
    songs = run_songs(cfg, held_out)
    songs.check()
    training = songs.training
    if songs.excluded or songs.trim:
        log.info("%d song(s) excluded, %d trimmed", len(songs.excluded), len(songs.trim))
    if instrumental:
        from .prep.stems import quiet_mono_stems, stem_path, stems_current

        # only the songs that will be encoded need a stem; a held-out song without one just has no reference
        missing = [audio.relative_to(dataset).as_posix() for audio in training if not stems_current(dataset, audio)]
        if missing:
            shown = ", ".join(missing[:5])
            more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            raise ValueError(
                f"{len(missing)} of {len(training)} song(s) have no current instrumental stem ({shown}{more}): "
                "run Prepare with Stems first"
            )
        no_stem = [rel for rel in songs.held_out if not stems_current(dataset, dataset / rel)]
        if no_stem:
            log.warning("held-out song(s) without a current instrumental stem: %s; their scores have no reference "
                        "and their loss is not measured", ", ".join(no_stem))
            for rel in no_stem:
                (held_items or {}).pop(rel, None)
        if getattr(getattr(family, "settings", None), "loudness_lufs", None) is None:  # a target evens the level out
            quiet = [audio.relative_to(dataset).as_posix() for audio in training if quiet_mono_stems(dataset, audio)]
            if quiet:
                log.warning("the stems of %d mono song(s) are 3 dB too quiet, made by an older version (%s): run "
                            "Prepare with Stems to make them again", len(quiet), ", ".join(quiet[:5]))
    files = training
    variant = getattr(getattr(family, "settings", None), "variant", "") or ""
    cache_dir = Path(cfg.cache_dir) if cfg.cache_dir else dataset / ".rulz_cache" / f"{cfg.family}-{variant}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected = CacheManifest(family=cfg.family, variant=variant, stage="acoustic",
                             fields={f.name: f.producer for f in stage.cache_fields()})
    ok, reasons = is_valid(read_manifest(cache_dir), expected)
    if not ok:
        stale = [p for p in cache_dir.glob("*.pt") if is_cache_name(p.name) and p.is_file()]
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
    loaded = False  # whether a song was encoded already, which loads the encoders

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            release = getattr(stage, "release_encoders", None)
            if callable(release):
                release()
            raise StopRequested("stopped while encoding")

    def entry_of(audio: Path, label: str) -> dict:
        """One song's cache entry: the one in the folder while it is current, else encoded now."""
        nonlocal timed, loaded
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
        trim_item(sidecars, songs.trim.get(audio.relative_to(dataset).as_posix()))
        key = _item_key(source_audio, sidecars, settings)
        if target.is_file():
            try:
                entry = torch.load(target, map_location="cpu", weights_only=True)
            except Exception:  # a damaged entry is encoded again
                entry = None
            if isinstance(entry, dict) and entry.get("item_key") == key and (
                    not callable(entry_current) or entry_current(entry, sidecars)):
                return entry
        log.info("encoding %s: %s", label, audio.name)
        t0 = time.perf_counter()
        # song_name is only for the stage's messages: the key above is made without it
        cached = {**stage.build_cache({**sidecars, "song_name": audio.relative_to(dataset).as_posix()}), "item_key": key}
        buf = io.BytesIO()
        torch.save(cached, buf)
        atomic_write_bytes(target, buf.getvalue())
        if on_encoded is not None and loaded:
            on_encoded(time.perf_counter() - t0)
        loaded = True
        return cached

    if progress is not None:
        progress(0, len(files))
    for i, audio in enumerate(files, 1):
        check_stop()
        items.append(entry_of(audio, f"{i}/{len(files)}"))
        if progress is not None:
            progress(i, len(files))
    if settings.get("section_crops"):
        log.info("section crops: %d of %d song(s) have lyric timings (the others pair every crop with their whole "
                 "lyrics; run Prepare with Time lyric lines)", timed, len(files))
    for rel in list(held_items or {}):
        check_stop()
        try:
            held_items[rel] = entry_of(dataset / rel, "a held-out song")
        except Exception as e:  # noqa: BLE001 - nothing trains on it: the run goes on without its loss
            log.warning("held-out song %s could not be encoded, so its loss is not measured (%s: %s)", rel,
                        type(e).__name__, e)
            del held_items[rel]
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
    state = None
    if cfg.resume_from is not None:
        path = probes.resume_state_path(cfg.resume_from)  # only the file inside the checkpoint being continued
        state = probes.read_state(path) if path is not None else None
    held = probes.resume_held_out(cfg.dataset, settings.held_out, state, cfg.exclude)
    if state is None:
        return settings, held, None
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


def _gpu(nets: dict, controller: Any = None) -> dict[str, Any]:
    """The GPU the run trains on, as status.json names it: `gpu` (torch's name) and `gpu_gb` (its memory, which tells
    two cards of one name apart). Nothing on the CPU, and what the driver does not say is left out."""
    out: dict[str, Any] = {}
    try:
        device = _training_device(nets) if controller is None else str(controller.device)
        if device.startswith("cuda"):
            out["gpu"] = torch.cuda.get_device_name(device)
            out["gpu_gb"] = round(torch.cuda.get_device_properties(device).total_memory / 2 ** 30, 1)
    except Exception:  # only a note in status.json: it must never stop a run
        pass
    return out


def _make_scorer(cfg: RunConfig, stage, family, nets: dict, settings, held_out: list[str], state: dict | None,
                 train_device: str | None = None):
    from .probes import Scorer, probe_prompts, prompts_from_state

    source = _audio_source(cfg, stage, family)
    root = Path(cfg.dataset)
    train_rels = [p.relative_to(root).as_posix() for p in run_songs(cfg, held_out).training]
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


def _save_probe_state(out: Path, scorer, settings, checkpoint: str | Path | None = None, curve: Any = None) -> None:
    """Write `probes_state.json`: inside `checkpoint` (what a resume reads), else next to the checkpoints. With the
    held-out loss `curve` measured so far."""
    from . import probes

    path = probes.checkpoint_state_path(checkpoint) if checkpoint is not None else probes.state_path(out)
    try:
        probes.write_state(path, {**scorer.state(settings), **({} if curve is None else {"held_loss": curve.state()})})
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
    check_export_name(cfg.name)  # it names the exports: refused now, not after the training
    check_resume(cfg)
    written_cfg = {k: v for k, v in dataclasses.asdict(cfg).items() if v is not None or k not in ("exclude", "trim")}
    atomic_write_bytes(Path(cfg.output_dir) / "run_config.json",
                       json.dumps(written_cfg, default=str, indent=2).encode("utf-8"))
    exclude, trim = song_edits(cfg.dataset, cfg.exclude, cfg.trim)
    cfg = dataclasses.replace(cfg, exclude=exclude, trim=trim)  # read once: a tick made during the run changes nothing
    loop_cfg = LoopConfig.from_dict(loop_settings(cfg, ft))
    check_loop_for_family(cfg.family, loop_cfg)
    samples = None if cfg.samples is None else SampleSettings.from_dict(cfg.samples)
    rights = resolve_rights(cfg)
    if status is not None:
        status.micro_batches = loop_cfg.grad_accum * loop_cfg.batch_size
        status.update(steps=loop_cfg.steps, excluded=exclude, trim=trim)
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
    earlier = (resume_state or {}).get("held_loss")
    held_items = dict.fromkeys(heldout.pick(held_out, earlier)) if probe_cfg is not None else {}
    items = encode_dataset(cfg, family, stage, progress=None if status is None else status.encode_progress,
                           should_stop=stop_seen if status is not None else None,
                           held_out=held_out if probe_cfg is not None else None,
                           on_encoded=None if status is None else lambda seconds: status.timed("encode_song", seconds),
                           held_items=held_items)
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
    if status is not None:
        status.update(**_gpu(nets, controller))
    out = Path(cfg.output_dir)
    job_root = status.job_dir if status is not None else out

    rendered: set[int] = set()  # steps that already have a sample set
    written_samples: list[str] = []
    scorer = None
    score_rows: list[dict] = []
    summaries: list[dict] = []
    curve = None  # the loss on the held-out songs
    if held_items:
        curve = heldout.HeldOutLoss(
            stage, held_items, loop_cfg, nets, _training_device(nets) if controller is None else str(controller.device),
            family=cfg.family, model=cfg.model, every=(loop_cfg.save_every,), sets_every=samples.every,
            continued=cfg.resume_from is not None, earlier=earlier, should_stop=stop_seen)
        if ft is not None and ft.resume:
            curve.note = ("This run trains on from a delta file and counts its steps from 0 again, so its curve is a new "
                          "one. Step 0 is the model without that file.")
        if status is not None:
            status.update(held_loss=curve.shown())
    if probe_cfg is not None:
        scorer = _make_scorer(cfg, stage, family, nets, probe_cfg, held_out, resume_state,
                              train_device=None if controller is None else str(controller.device))
        if status is not None:
            status.update(force=True, held_out=list(held_out))
        # a run that dies early can still be resumed with its held-out list
        _save_probe_state(out, scorer, probe_cfg, curve=curve)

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
                _save_probe_state(out, scorer, probe_cfg, curve=curve)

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
        prompts = plain_prompts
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
        prompts = plain_prompts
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
        asked = time.perf_counter()
        if remote is not None:
            if remote_guard("handing a set to the helper", hand_off, step):
                if curve is not None:
                    curve.set_took(time.perf_counter() - asked)
                return
            if stop_seen():
                return
        if status is not None:
            status.set_state("sampling")
        t0 = time.perf_counter()  # MT: perf_counter, monotonic ticks in ~16 ms on Windows
        before = len(written_samples)
        if scorer is not None:
            render_probe_set(step)
        else:
            render_sample_set(step)
        if status is not None and not stop_seen():  # a set cut short says nothing about a whole one
            status.timed("render_unit", time.perf_counter() - t0,
                         (len(written_samples) - before) * samples.seconds * samples.steps)
        if remote is not None and not stop_seen():
            remote.note_own(kind, time.perf_counter() - t0)
            if not remote.prepared and not remote.off_reason:
                write_prepare()
        if curve is not None:
            curve.set_took(time.perf_counter() - asked)
        if status is not None:
            status.set_state(back_to)

    every_steps: list[tuple[int, Callable[[int], None]]] = []
    if samples is not None and not callable(getattr(stage, "render", None)):
        log.warning("this stage cannot render samples; the samples section is ignored")
        samples = None
    # read once, before training: a song's sidecar edited (or the dataset folder gone) later must not end the run
    plain_prompts: list = []
    if samples is not None and scorer is None:
        plain_prompts = samples.prompts or default_sample_prompts(cfg, stage)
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

    last_checkpoint: list[Path] = []

    def check_held_out(step: int) -> None:
        """The held-out loss, when it is due at `step` (the nets are already in eval mode under no_grad)."""
        if step not in curve.due or stop_seen():
            return
        if status is not None:
            status.pause_steps()
        seconds = curve.measure(step)
        if status is not None:
            if seconds is not None:
                status.timed("held_out_check", seconds)
            status.update(force=True, held_loss=curve.shown())
        _save_probe_state(out, scorer, probe_cfg, curve=curve)
        if last_checkpoint and last_checkpoint[0].name == f"checkpoint-{step:06d}":  # saved before this point was there
            _save_probe_state(out, scorer, probe_cfg, checkpoint=last_checkpoint[0], curve=curve)

    if curve is not None:
        # step 0 is the model before training, also for a resumed run whose earlier curve does not carry on: its
        # checkpoint is loaded in train(), and a new LoRA adds nothing
        with eval_mode(nets):
            check_held_out(0)
        every_steps += [(n, check_held_out) for n in curve.every]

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
            status.update(force=True, step=step, steps=loop_cfg.steps,
                          resumed_from={"step": step, "checkpoint": str(cfg.resume_from)})
        if curve is not None:
            curve.begin(step)
            check_held_out(step)  # due here when the Stop came before this step's check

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
            _save_probe_state(out, scorer, probe_cfg, checkpoint=path, curve=curve)
            last_checkpoint[:] = [Path(path)]
        if status is not None:
            status.add_checkpoint(path)

    try:
        save_steps = set()
        if scorer is not None and samples is not None and ft is None:  # a fine-tune has no checkpoint to keep per probe set
            save_steps.add(loop_cfg.steps)
            if samples.every > 0:
                save_steps.update(range(samples.every, loop_cfg.steps + 1, samples.every))
        if curve is not None:
            curve.begin(0)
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
        if not scan_dataset(cfg.dataset):
            raise ValueError(f"no audio files ({', '.join(AUDIO_EXTS)}) in {cfg.dataset}")
        songs = run_songs(cfg)
        songs.check()
        ft = check_finetune_config(cfg)
        check_export_name(cfg.name)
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
                "dataset": cfg.dataset, "output_dir": str(cfg.output_dir), "files": len(songs.training) + len(songs.held_out),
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
