"""Compare job: render the same scenes with several diffusion models and measure how they differ.

A job with a ``compare`` block (see docs/CONTRACTS.md) renders every scene with every model, one
model at a time, through ComfyUI's executor. The first model is the baseline; every other clip is
compared with the baseline's clip of the same scene (SSIM, PSNR, LPIPS, motion, sharpness, audio
log-spectral distance). Clips (video, audio, three stills) go to ``<run dir>/compare/<tag>/`` and
``compare.json`` in the run dir is rewritten after every model.

This module must stay importable without torch or ComfyUI (the Windows runner uses
:func:`validate_compare` and :func:`clip_count`): everything heavy is imported inside functions.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import re
import shutil
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCHEMA = "mqo/1"
_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,40}")
_SHA_RE = re.compile(r"[0-9a-fA-F]{64}")
VIDEO_EXT = (".mp4", ".webm", ".mkv", ".mov")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")
AUDIO_EXT = (".flac", ".wav", ".mp3", ".ogg", ".opus")
FRAME_STD_MIN = 0.5 / 255.0  # a clip whose frames are all flatter than this is treated as blank


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"[:2000]


def _write_json_atomic(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --- the job block ---------------------------------------------------------------------------------
def _int(v, what: str, minimum: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        raise ValueError(f"compare.{what} must be an integer >= {minimum}, got {v!r}")
    return v


def _plain_name(v, what: str) -> str:
    if (not isinstance(v, str) or v in ("", ".", "..") or Path(v).name != v
            or any(c in v for c in "/\\\0") or any(ord(c) < 32 for c in v)):
        raise ValueError(f"{what} must be a plain file name, got {v!r}")
    return v


def _sets(sets, what: str) -> dict:
    """A checked copy of a ``set`` object: node id -> {input name: value}."""
    if sets is None:
        return {}
    if not isinstance(sets, dict):
        raise ValueError(f"{what}: set must be an object of node id -> inputs")
    for nid, ins in sets.items():
        if not isinstance(nid, str) or not nid or not isinstance(ins, dict) or not all(
                isinstance(k, str) and k for k in ins):
            raise ValueError(f"{what}: set[{nid!r}] must be an object of input name -> value")
        try:
            json.dumps(ins)
        except (TypeError, ValueError):
            raise ValueError(f"{what}: set[{nid!r}] holds a value that is not JSON") from None
    return copy.deepcopy(sets)


def validate_compare(job: dict) -> dict:
    """The normalised plan of ``job["compare"]``; raises ``ValueError`` for anything wrong.

    Plan keys: steps, seed, trial_steps, repeat_baseline_scene (or None), floor_scene (or None), floor_seed
    (an int; ``seed + 1`` unless given), lpips_every, models
    (tag, label, source, name, sha256, required, set) and scenes (id, prompt, set).
    """
    c = job.get("compare")
    if not isinstance(c, dict):
        raise ValueError("compare must be an object")
    if job.get("build") is not None or job.get("recipe") is not None:
        raise ValueError("a compare job cannot also have build or recipe")
    steps = _int(c.get("steps"), "steps", 1)
    seed = _int(c.get("seed", 0), "seed", -(2 ** 63))
    trial = c.get("trial_steps")
    trial_steps = 0 if trial is None else _int(trial, "trial_steps", 0)
    lpips_every = _int(c.get("lpips_every", 4), "lpips_every", 1)

    raw_models = c.get("models")
    if not isinstance(raw_models, list) or len(raw_models) < 2 or not all(isinstance(m, dict) for m in raw_models):
        raise ValueError("compare.models must be a list of at least 2 objects (the first is the baseline)")
    models, seen = [], set()
    for i, m in enumerate(raw_models):
        tag = m.get("tag")
        if not isinstance(tag, str) or not _ID_RE.fullmatch(tag):
            raise ValueError(f"model tag {tag!r} must match [A-Za-z0-9_-]{{1,40}}")
        if tag.casefold() in seen:
            raise ValueError(f"duplicate model tag {tag!r}")
        seen.add(tag.casefold())
        source = m.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"model {tag}: source must be a non-empty string")
        label = m.get("label", tag)
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"model {tag}: label must be a non-empty string")
        name = m.get("name")
        if name is not None:
            _plain_name(name, f"model {tag}: name")
        sha = m.get("sha256")
        if sha is not None and (not isinstance(sha, str) or not _SHA_RE.fullmatch(sha)):
            raise ValueError(f"model {tag}: sha256 must be 64 hex digits")
        required = m.get("required", True)
        if not isinstance(required, bool):
            raise ValueError(f"model {tag}: required must be true or false")
        models.append({"tag": tag, "label": label, "source": source, "name": name,
                       "sha256": sha.lower() if sha else None, "required": True if i == 0 else required,
                       "set": _sets(m.get("set"), f"model {tag}")})
    reserved = (models[0]["tag"] + "_repeat").casefold()
    if reserved in seen:
        raise ValueError(f"model tag {reserved!r} is reserved for the baseline repeat")
    reserved = (models[0]["tag"] + "_floor").casefold()
    if reserved in seen:
        raise ValueError(f"model tag {reserved!r} is reserved for the baseline different-seed floor")

    raw_scenes = c.get("scenes")
    if not isinstance(raw_scenes, list) or not raw_scenes or not all(isinstance(s, dict) for s in raw_scenes):
        raise ValueError("compare.scenes must be a non-empty list of objects")
    scenes, sseen = [], set()
    for s in raw_scenes:
        sid = s.get("id")
        if not isinstance(sid, str) or not _ID_RE.fullmatch(sid):
            raise ValueError(f"scene id {sid!r} must match [A-Za-z0-9_-]{{1,40}}")
        if sid.casefold() in sseen:
            raise ValueError(f"duplicate scene id {sid!r}")
        sseen.add(sid.casefold())
        prompt = s.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"scene {sid}: prompt must be a non-empty string")
        scenes.append({"id": sid, "prompt": prompt, "set": _sets(s.get("set"), f"scene {sid}")})

    repeat = c.get("repeat_baseline_scene")
    if repeat is not None:
        if not isinstance(repeat, str):
            raise ValueError("compare.repeat_baseline_scene must be a scene id")
        match = [s["id"] for s in scenes if s["id"].casefold() == repeat.casefold()]
        if not match:
            raise ValueError(f"compare.repeat_baseline_scene {repeat!r} is not a scene id")
        repeat = match[0]

    floor = c.get("floor_scene")
    if floor is not None:
        if not isinstance(floor, str):
            raise ValueError("compare.floor_scene must be a scene id")
        match = [s["id"] for s in scenes if s["id"].casefold() == floor.casefold()]
        if not match:
            raise ValueError(f"compare.floor_scene {floor!r} is not a scene id")
        floor = match[0]
    floor_seed = c.get("floor_seed")
    if floor_seed is not None:
        floor_seed = _int(floor_seed, "floor_seed", -(2 ** 63))
        if floor_seed == seed:
            raise ValueError("compare.floor_seed must differ from compare.seed")
    elif floor is not None:
        floor_seed = seed + 1

    if job.get("model") is not None:
        jm = job["model"]
        if not isinstance(jm, dict) or jm.get("source") != models[0]["source"]:
            raise ValueError("job.model must have the same source as the first compare model (or be left out)")
    return {"steps": steps, "seed": seed, "trial_steps": trial_steps, "repeat_baseline_scene": repeat,
            "floor_scene": floor, "floor_seed": floor_seed, "lpips_every": lpips_every, "models": models, "scenes": scenes}


def clip_count(plan: dict) -> int:
    """Clips a full run renders: models x scenes, plus the baseline repeat and the baseline floor clip."""
    return (len(plan["models"]) * len(plan["scenes"]) + (1 if plan.get("repeat_baseline_scene") else 0)
            + (1 if plan.get("floor_scene") else 0))


def repeat_tag(plan: dict) -> str:
    return plan["models"][0]["tag"] + "_repeat"


def floor_tag(plan: dict) -> str:
    return plan["models"][0]["tag"] + "_floor"


def plan_info(job: dict, plan: dict, job_dir) -> dict:
    """What a run would do (for ``pipeline.plan``): a summary, the step list and the workflow check."""
    wf_error = None
    wf_path = Path(job_dir) / job.get("workflow", "")
    if wf_path.is_file():
        try:
            check_workflow(plan, json.loads(wf_path.read_text(encoding="utf-8-sig")), job.get("model_node"))
        except Exception as e:
            wf_error = _err(e)
    n = clip_count(plan)
    steps = ["resolve and download every model and extra file (4 at a time), check the sha256 values"]
    if plan["trial_steps"]:
        steps.append(f"trial: render scene {plan['scenes'][0]['id']} with {plan['trial_steps']} steps per model, "
                     "check clip and metrics; stop when a required model fails")
    steps.append(f"render {n} clips ({len(plan['models'])} models x {len(plan['scenes'])} scenes"
                 + (f" + {repeat_tag(plan)}" if plan["repeat_baseline_scene"] else "")
                 + (f" + {floor_tag(plan)} (seed {plan['floor_seed']})" if plan.get("floor_scene") else "")
                 + f") at {plan['steps']} steps, metrics against {plan['models'][0]['tag']}, compare.json after each model")
    return {"models": [m["tag"] for m in plan["models"]], "scenes": [s["id"] for s in plan["scenes"]],
            "clips": n, "steps_per_clip": plan["steps"], "trial_steps": plan["trial_steps"],
            "workflow_error": wf_error, "steps": steps}


def apply_scene_set(workflow: dict, scene: dict) -> dict:
    """``workflow`` (modified in place) with the scene's ``set`` inputs applied; unknown node ids are errors."""
    for nid, ins in scene["set"].items():
        node = workflow.get(nid)
        if node is None:
            raise ValueError(f"scene {scene['id']}: set refers to node {nid!r}, which is not in the workflow")
        node.setdefault("inputs", {}).update(copy.deepcopy(ins))
    return workflow


def model_scene(model: dict, scene: dict) -> dict:
    """``scene`` as ``model`` renders it: the model's own ``set`` inputs win over the scene's."""
    if not model.get("set"):
        return scene
    sets = copy.deepcopy(scene["set"])
    for nid, ins in model["set"].items():
        sets.setdefault(nid, {}).update(copy.deepcopy(ins))
    return {**scene, "set": sets}


def check_workflow(plan: dict, workflow: dict, model_node=None) -> None:
    """Raise ``ValueError`` when a scene cannot be patched into ``workflow`` (before anything downloads)."""
    from . import calibrate

    for m in plan["models"]:
        for nid in m["set"]:
            if nid not in workflow:
                raise ValueError(f"model {m['tag']}: set refers to node {nid!r}, which is not in the workflow")
        for s in plan["scenes"]:
            wf = apply_scene_set(copy.deepcopy(workflow), model_scene(m, s))
            calibrate.patch_workflow(wf, prompt=s["prompt"], seed=plan["seed"], steps=plan["steps"],
                                     model_name="model.safetensors", model_node=model_node)


# --- metrics (pure functions on tensors) -------------------------------------------------------------
def psnr(a, b, data_range: float = 1.0, cap: float = 100.0) -> float:
    """PSNR in dB of two equally shaped tensors; identical inputs give ``cap``."""
    import torch

    mse = float(torch.mean((a.double() - b.double()) ** 2))
    if mse <= 0.0:
        return cap
    return min(cap, 10.0 * math.log10(data_range ** 2 / mse))


def laplacian_variance(img) -> float:
    """Variance of the Laplacian of the grey image (``[3, H, W]`` or ``[H, W]``): a sharpness score."""
    import torch

    gray = img if img.dim() == 2 else 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=gray.dtype, device=gray.device)
    lap = torch.nn.functional.conv2d(gray[None, None], k[None, None])
    return float(lap.var(unbiased=False))


def motion_energy(prev, cur) -> float:
    """Mean absolute difference between two consecutive frames."""
    return float((cur - prev).abs().mean())


def to_mono(x):
    """``[C, T]`` (or ``[T]``) -> ``[T]`` by averaging the channels."""
    return x if x.dim() == 1 else x.mean(dim=0)


def log_spectral_distance(a, b, floor_db: float = -80.0, n_ffts=(512, 1024, 2048)) -> float:
    """Log-spectral distance in dB of two mono signals of equal length (multi-resolution STFT).

    Magnitudes are scaled so a full-scale sine is 0 dB and floored at ``floor_db``; the distance is the
    root mean square over frequency of the dB difference, averaged over frames and resolutions.
    """
    import torch

    if a.shape != b.shape:
        raise ValueError(f"signals differ in length: {a.numel()} vs {b.numel()}")
    vals = []
    for n in n_ffts:
        if a.numel() <= n // 2:
            continue
        win = torch.hann_window(n, dtype=torch.float64)
        scale = float(win.sum()) / 2.0

        def db(x):
            spec = torch.stft(x.double(), n, hop_length=n // 4, window=win, return_complex=True)
            return (20.0 * torch.log10((spec.abs() / scale).clamp(min=1e-10))).clamp(min=floor_db)

        d = db(a) - db(b)
        vals.append(float(torch.sqrt((d ** 2).mean(dim=0)).mean()))
    if not vals:
        raise ValueError("audio is too short for the spectral comparison")
    return sum(vals) / len(vals)


def rms_ratio_db(a, b) -> float:
    """Level of ``b`` relative to ``a`` in dB (20 log10 of the RMS ratio); two silent signals give 0."""
    import torch

    ra = float(torch.sqrt(torch.mean(a.double() ** 2))) if a.numel() else 0.0
    rb = float(torch.sqrt(torch.mean(b.double() ** 2))) if b.numel() else 0.0
    return 20.0 * math.log10(max(rb, 1e-10) / max(ra, 1e-10))


def load_audio(path):
    """``(tensor [C, T] float32, sample_rate)`` read with PyAV (a ComfyUI dependency)."""
    import av
    import numpy as np
    import torch

    chunks, rate = [], None
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout=stream.layout.name, rate=stream.rate)
        rate = stream.rate
        for frame in container.decode(stream):
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray())
        for f in resampler.resample(None) or []:
            chunks.append(f.to_ndarray())
    if not chunks:
        return torch.zeros((1, 0), dtype=torch.float32), rate
    return torch.from_numpy(np.concatenate(chunks, axis=1).astype("float32")), rate


def audio_metrics(base_path, cand_path) -> dict:
    """Log-spectral distance, level ratio and durations of the candidate's audio against the baseline's."""
    a, ra = load_audio(base_path)
    b, rb = load_audio(cand_path)
    if ra != rb:
        raise ValueError(f"audio sample rates differ: {ra} vs {rb}")
    ma, mb = to_mono(a), to_mono(b)
    n = min(ma.numel(), mb.numel())
    out = {"sample_rate": ra, "duration_s": {"baseline": round(ma.numel() / ra, 3), "candidate": round(mb.numel() / ra, 3)},
           "length_mismatch": ma.numel() != mb.numel()}
    if n == 0:
        raise ValueError("an audio file is empty")
    ma, mb = ma[:n], mb[:n]
    out["lsd_db"] = round(log_spectral_distance(ma, mb), 4)
    out["rms_ratio_db"] = round(rms_ratio_db(ma, mb), 4)
    return out


def _ratio(num, den):
    return round(num / den, 6) if den else None


def video_stats(frames, device=None) -> dict:
    """Motion (mean frame-to-frame difference) and sharpness of one clip, from its PNG frames."""
    from .verify import load_png

    mot, sharp, prev = [], [], None
    for p in frames:
        x = load_png(p)
        x = x.to(device) if device is not None else x
        sharp.append(laplacian_variance(x))
        if prev is not None:
            mot.append(motion_energy(prev, x))
        prev = x
    return {"motion": round(sum(mot) / len(mot), 6) if mot else None,
            "sharpness": round(sum(sharp) / len(sharp), 6) if sharp else None}


def video_metrics(base_frames, cand_frames, *, lpips_fn=None, lpips_every: int = 4, device=None) -> dict:
    """Frame-by-frame SSIM, PSNR, LPIPS (every ``lpips_every``-th frame), motion and sharpness.

    Frames are read one pair at a time from PNG files. Raises ``ValueError`` when the clips differ in
    frame count or frame size.
    """
    from .verify import load_png, ssim

    base_frames, cand_frames = list(base_frames), list(cand_frames)
    if not base_frames or len(base_frames) != len(cand_frames):
        raise ValueError(f"frame counts differ or are zero: {len(base_frames)} vs {len(cand_frames)}")
    ss, ps, lp, mb, mc, sb, sc = [], [], [], [], [], [], []
    pa = pb = None
    for i, (fa, fb) in enumerate(zip(base_frames, cand_frames)):
        a, b = load_png(fa), load_png(fb)
        if a.shape != b.shape:
            raise ValueError(f"frame sizes differ at frame {i}: {tuple(a.shape)} vs {tuple(b.shape)}")
        if device is not None:
            a, b = a.to(device), b.to(device)
        ss.append(ssim(a, b))
        ps.append(psnr(a, b))
        sb.append(laplacian_variance(a))
        sc.append(laplacian_variance(b))
        if lpips_fn is not None and i % lpips_every == 0:
            lp.append(float(lpips_fn(a, b)))
        if pa is not None:
            mb.append(motion_energy(pa, a))
            mc.append(motion_energy(pb, b))
        pa, pb = a, b
    mean = lambda v: sum(v) / len(v) if v else None  # noqa: E731
    mot_a, mot_b, sh_a, sh_b = mean(mb), mean(mc), mean(sb), mean(sc)
    return {
        "frames": len(ss),
        "ssim": {"mean": round(mean(ss), 6), "min": round(min(ss), 6), "frames": [round(v, 4) for v in ss]},
        "psnr": {"mean": round(mean(ps), 4)},
        "lpips": {"mean": round(mean(lp), 6), "every": lpips_every, "frames": len(lp)} if lp else None,
        "motion": {"baseline": None if mot_a is None else round(mot_a, 6),
                   "candidate": None if mot_b is None else round(mot_b, 6),
                   "ratio": None if mot_a is None else _ratio(mot_b, mot_a)},
        "sharpness": {"baseline": round(sh_a, 6), "candidate": round(sh_b, 6), "ratio": _ratio(sh_b, sh_a)},
    }


def clip_metrics(base_frames, cand_frames, base_audio, cand_audio, *, lpips_fn=None, lpips_every: int = 4,
                 device=None) -> dict:
    """All metrics of one clip against the baseline's; a failing part is recorded as ``error`` (video)
    or ``audio.error``, never raised."""
    out: dict = {"error": None}
    try:
        out.update(video_metrics(base_frames, cand_frames, lpips_fn=lpips_fn, lpips_every=lpips_every, device=device))
    except Exception as e:
        out["error"] = _err(e)
    try:
        if base_audio is None or cand_audio is None:
            raise ValueError("a clip has no audio")
        out["audio"] = audio_metrics(base_audio, cand_audio)
    except Exception as e:
        out["audio"] = {"error": _err(e)}
    return out


def mean_metrics(per_scene: list[dict]) -> dict:
    """Mean over scenes of the headline numbers (``None`` unless every scene has one, as in verify)."""
    def pick(fn):
        vals = []
        for m in per_scene:
            try:
                v = fn(m)
            except (KeyError, TypeError):
                v = None
            if v is None:
                return None
            vals.append(v)
        return round(sum(vals) / len(vals), 6) if vals else None

    return {"ssim": pick(lambda m: m["ssim"]["mean"]), "lpips": pick(lambda m: m["lpips"]["mean"]),
            "psnr": pick(lambda m: m["psnr"]["mean"]), "lsd_db": pick(lambda m: m["audio"]["lsd_db"]),
            "rms_ratio_db": pick(lambda m: m["audio"]["rms_ratio_db"]),
            "motion_ratio": pick(lambda m: m["motion"]["ratio"]),
            "sharpness_ratio": pick(lambda m: m["sharpness"]["ratio"])}


def make_lpips(device=None):
    """:func:`mqo.verify.make_lpips`, which needs torch, so it is imported here."""
    from . import verify

    return verify.make_lpips(device)


# --- one clip's outputs ----------------------------------------------------------------------------------
def collect_clip(outputs: dict, prompt: dict, output_dir, temp_dir) -> dict:
    """``{"video": Path, "frames": [Path], "audio": Path | None}`` from a workflow's history outputs.

    Files are found by extension (video, image, audio); among several image nodes the one whose
    class_type is PreviewImage or SaveImage is preferred, else the one with the most frames.
    """
    roots = {"output": Path(output_dir), "temp": Path(temp_dir)}
    videos, audios, images = [], [], {}

    def path_of(entry):
        base = roots.get(entry.get("type", "output"))
        if base is None or not entry.get("filename"):
            return None
        p = base / (entry.get("subfolder") or "") / entry["filename"]
        if not p.is_file():
            raise RuntimeError(f"the workflow reported {entry['filename']} but the file is not there")
        return p

    for nid in sorted(outputs, key=lambda x: (len(str(x)), str(x))):
        out = outputs[nid] or {}
        for entry in (out.get("images") or []):
            p = path_of(entry) if isinstance(entry, dict) else None
            if p is None:
                continue
            ext = p.suffix.lower()
            if ext in VIDEO_EXT:
                videos.append(p)
            elif ext in IMAGE_EXT:
                images.setdefault(str(nid), []).append(p)
        for entry in (out.get("audio") or []):
            p = path_of(entry) if isinstance(entry, dict) else None
            if p is not None and p.suffix.lower() in AUDIO_EXT:
                audios.append(p)
    if not videos:
        raise RuntimeError("the workflow produced no video file (it needs a SaveVideo node)")
    if not images:
        raise RuntimeError("the workflow produced no frames (it needs a PreviewImage node)")
    preferred = [n for n in images if str((prompt.get(n) or {}).get("class_type")) in ("PreviewImage", "SaveImage")]
    pool = preferred or list(images)
    frames = images[max(pool, key=lambda n: len(images[n]))]
    flac = [p for p in audios if p.suffix.lower() == ".flac"]
    return {"video": videos[0], "frames": frames, "audio": (flac or audios or [None])[0]}


def check_clip(frames, audio) -> tuple[list[str], list[str]]:
    """``(errors, notes)`` for a rendered clip: frames exist, share a size, are not blank; audio is non-empty."""
    import numpy as np
    from PIL import Image

    errors, notes = [], []
    frames = [Path(f) for f in frames]
    if not frames or not all(f.is_file() for f in frames):
        errors.append("no frames were written")
    else:
        sizes, flat = set(), True
        for f in frames:
            with Image.open(f) as im:
                sizes.add(im.size)
                if flat and float(np.asarray(im.convert("RGB"), dtype=np.float32).std() / 255.0) > FRAME_STD_MIN:
                    flat = False
        if len(sizes) > 1:
            errors.append(f"frames have different sizes: {sorted(sizes)}")
        if flat:
            errors.append("every frame is constant (blank video)")
    if audio is None:
        errors.append("no audio was written")
    else:
        try:
            import torch

            x, _rate = load_audio(audio)
            if x.numel() == 0:
                errors.append("the audio is empty")
            elif not bool(torch.isfinite(x).all()):
                errors.append("the audio has NaN or infinite samples")
            elif float(x.abs().max()) == 0.0:
                notes.append("the audio is all zeros (silent)")
        except Exception as e:
            errors.append(f"the audio could not be read ({_err(e)})")
    return errors, notes


def _save_clip(clip: dict, dest_dir: Path, scene_id: str, hold_dir: Path) -> dict:
    """Move the clip's files: video and audio into ``dest_dir``, all frames into ``hold_dir``, three
    stills (first, middle, last frame) copied into ``dest_dir``. Returns names and the held frame paths."""
    dest_dir, hold_dir = Path(dest_dir), Path(hold_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)
    video = dest_dir / (scene_id + (Path(clip["video"]).suffix.lower() or ".mp4"))
    shutil.move(str(clip["video"]), video)
    audio = None
    if clip.get("audio") is not None:
        audio = dest_dir / (scene_id + Path(clip["audio"]).suffix.lower())
        shutil.move(str(clip["audio"]), audio)
    held = []
    for i, f in enumerate(clip["frames"]):
        dst = hold_dir / f"f{i:04d}{Path(f).suffix.lower()}"
        shutil.move(str(f), dst)
        held.append(dst)
    stills = []
    for idx in sorted({0, len(held) // 2, len(held) - 1}):
        name = f"{scene_id}_f{idx:03d}.png"
        if held[idx].suffix.lower() == ".png":
            shutil.copyfile(held[idx], dest_dir / name)
        else:
            from PIL import Image

            with Image.open(held[idx]) as im:
                im.convert("RGB").save(dest_dir / name)
        stills.append(name)
    return {"video": video.name, "audio": audio.name if audio else None, "stills": stills,
            "frames": held, "audio_path": audio, "n_frames": len(held)}


# --- downloading and checking files ------------------------------------------------------------------------
def resolve_compare_files(job: dict, plan: dict, models_root, job_dir=None) -> dict:
    """Download every model and extra file (4 at a time) and hash the models that name a sha256.

    Returns ``{"models": {tag: {"path", "bytes", "sha256_ok", "error"}}, "extra_files": [...]}``; a model
    that failed is reported in its entry (the caller decides what that means), an extra file raises.
    """
    from . import pipeline, sources
    from .inspect_model import file_sha256

    root = Path(models_root)
    fixed = pipeline._absolute_sources(job, job_dir) if job_dir is not None else job
    extras = list(fixed.get("extra_files", []))

    def src_abs(src):
        if job_dir is None:
            return src
        return pipeline._absolute_sources({"extra_files": [{"source": src}]}, job_dir)["extra_files"][0]["source"]

    wanted = []  # (kind, key, folder, source, name, expected sha)
    for m in plan["models"]:
        wanted.append(("model", m["tag"], "diffusion_models", src_abs(m["source"]), m["name"], m["sha256"]))
    for i, ef in enumerate(extras):
        folder = ef["comfy_folder"]
        if Path(folder).name != folder or folder in (".", ".."):
            raise ValueError("Invalid ComfyUI model folder")
        wanted.append(("extra", i, folder, ef["source"], ef.get("name"), None))
    targets = [(w[2], (w[4] or w[3].rsplit("/", 1)[-1]).casefold()) for w in wanted]
    if len(set(targets)) != len(targets):
        raise ValueError("two files would be downloaded to the same name in the same ComfyUI folder")

    def task(w):
        _kind, _key, folder, source, name, sha = w
        path = Path(sources.resolve_source(source, root / folder, name, models_root=root))
        return path, file_sha256(path) if sha else None

    results = {}
    with ThreadPoolExecutor(min(4, len(wanted))) as pool:
        futs = [(w, pool.submit(task, w)) for w in wanted]
        for w, fut in futs:
            try:
                results[(w[0], w[1])] = fut.result()
            except Exception as e:
                results[(w[0], w[1])] = e
    models = {}
    for m in plan["models"]:
        r = results[("model", m["tag"])]
        if isinstance(r, Exception):
            models[m["tag"]] = {"path": None, "bytes": None, "sha256_ok": None, "error": _err(r)}
        else:
            models[m["tag"]] = {"path": r[0], "bytes": r[0].stat().st_size, "error": None, "sha256": r[1],
                                "sha256_ok": None if r[1] is None else r[1] == m["sha256"]}
    extra_out = []
    for i, ef in enumerate(extras):
        r = results[("extra", i)]
        if isinstance(r, Exception):
            raise r
        extra_out.append({"comfy_folder": ef["comfy_folder"], "name": ef.get("name") or r[0].name, "path": r[0]})
    return {"models": models, "extra_files": extra_out}


# --- running through ComfyUI ---------------------------------------------------------------------------------
class ReleaseFailed(RuntimeError):
    """A model could not be freed: the next one must not be loaded on top of it, so the run stops."""


class Renderer:
    """Renders scene jobs through ComfyUI's executor with one loaded model at a time."""

    def __init__(self, workflow: dict, job: dict, work_dir, files: dict):
        from . import calibrate

        self._cal = calibrate
        self.workflow = workflow
        self.model_node = job.get("model_node")
        calibrate.register_job_files(files)
        self.extra_files = files.get("extra_files") or []
        self.runner = calibrate.WorkflowRunner(work_dir)
        self.output_dir = Path(work_dir) / "output"
        self.temp_dir = Path(work_dir) / "temp"

    def render(self, model_path, label: str, jobs: list[dict], on_clip) -> dict:
        """Render ``jobs`` (``key``, ``scene``, ``steps``, ``seed``) with ``model_path``; ``on_clip(job, clip, wall_s)``
        runs after each. The model is released before this returns, also on failure. If that fails, finished
        clips are still returned, with ``release_errors``; after a failed render :class:`ReleaseFailed` is raised."""
        import torch

        from . import comfy_env

        cal = self._cal
        model_path = Path(model_path)
        cal.register_job_files({"model": model_path, "extra_files": self.extra_files})
        col = cal.Collector([], timestep_samples=1, steps=max(j["steps"] for j in jobs))
        col.capture = []
        col.track_vram = True
        device = comfy_env.torch_device()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        cal.Probe.install()
        cal.Probe.active = col
        try:
            for job in jobs:
                scene = job["scene"]
                wf = apply_scene_set(copy.deepcopy(self.workflow), scene)
                wf, info = cal.patch_workflow(wf, prompt=scene["prompt"], seed=job["seed"], steps=job["steps"],
                                              model_name=model_path.name, model_node=self.model_node)
                t0 = time.monotonic()
                outputs = cal.execute_run(self.runner, col, wf, info["model_node"], f"compare {label} {scene['id']}")
                wall = time.monotonic() - t0
                clip = collect_clip(outputs, wf, self.output_dir, self.temp_dir)
                on_clip(job, clip, wall)
                del outputs
                gc.collect()
            stats = {"step_ms": col.baseline_step_ms(), "sampling_vram": col.vram_summary(),
                     "peak_vram_bytes": col.whole_peak(torch.cuda.max_memory_allocated(device))
                     if device.type == "cuda" else None}
        except BaseException as exc:
            # Also on failure: no two diffusion models may ever be in memory together.
            errors = cal.release_models(self.runner, col)
            if errors and isinstance(exc, Exception):
                raise ReleaseFailed(f"{_err(exc)}; then the model could not be freed: {'; '.join(errors)}") from exc
            raise
        stats["release_errors"] = cal.release_models(self.runner, col)
        return stats


class _LocalBackend:
    """The real environment: pipeline.prepare, ComfyUI, the job's device. Tests replace this."""

    def prepare(self, job, job_dir, plan) -> dict:
        from . import pipeline

        def resolver(job_, models_root, job_dir_):
            return resolve_compare_files(job_, plan, models_root, job_dir_)

        files, out_dir = pipeline.prepare(job, job_dir, init_nodes=True, files_resolver=resolver)
        return {"out_dir": out_dir, "models": files["models"], "extra_files": files["extra_files"]}

    def renderer(self, workflow, job, work_dir, prep):
        first = prep["models"][next(iter(prep["models"]))]["path"]
        return Renderer(workflow, job, work_dir, {"model": first, "extra_files": prep["extra_files"]})

    def metric_device(self):
        from . import comfy_env

        return comfy_env.torch_device()

    def make_lpips(self, device):
        return make_lpips(device)

    def env_info(self) -> dict:
        from . import comfy_env

        commit = gpu = tv = None
        try:
            import torch

            tv = torch.__version__
            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_name(0)
        except Exception:
            pass
        try:
            root = comfy_env.state()["root"]
            r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=15)
            commit = r.stdout.strip() or None if r.returncode == 0 else None
        except Exception:
            pass
        return {"comfy_commit": commit, "torch": tv, "gpu": gpu}


def _make_work_dir(job: dict, out_dir: Path) -> tuple[Path, Path]:
    """``(work dir, what to delete at the end)``: a dir we created, else a fresh folder inside the existing one."""
    given = (job.get("output") or {}).get("work_dir")
    base = Path(given) if given else out_dir / "comfy_tmp_compare"
    if not base.is_absolute():
        base = out_dir / base
    if not base.exists():
        base.mkdir(parents=True)
        return base, base
    sub = base / ("compare-" + uuid.uuid4().hex[:8])
    sub.mkdir()
    return sub, sub


def _new_entry(m: dict) -> dict:
    return {"tag": m["tag"], "label": m["label"], "source": m["source"], "required": m["required"], "bytes": None,
            "sha256_ok": None, "status": "pending", "error": None, "step_ms": None, "peak_vram_bytes": None,
            "sampling_vram": None, "scenes": {}, "mean": {}}


def run_compare(job: dict, job_dir, backend=None) -> Path:
    """Run a compare job; returns the run folder holding ``compare.json`` and ``compare/<tag>/``."""
    plan = validate_compare(job)
    job_dir = Path(job_dir)
    backend = backend or _LocalBackend()
    wf_path = job_dir / job["workflow"]
    workflow = json.loads(wf_path.read_text(encoding="utf-8-sig"))
    check_workflow(plan, workflow, job.get("model_node"))
    prep = backend.prepare(job, job_dir, plan)
    out_dir = Path(prep["out_dir"])
    _write_json_atomic(out_dir / "job.used.json", job)
    work, to_remove = _make_work_dir(job, out_dir)
    try:
        _Run(plan, job, workflow, backend, prep, out_dir, work).run()
    finally:
        shutil.rmtree(to_remove, ignore_errors=True)
    return out_dir


class _Run:
    def __init__(self, plan, job, workflow, backend, prep, out_dir: Path, work: Path):
        self.plan, self.job, self.workflow, self.backend, self.prep = plan, job, workflow, backend, prep
        self.out_dir, self.work = out_dir, work
        self.models = plan["models"]
        self.base_tag = self.models[0]["tag"]
        self.results = out_dir / "compare"
        self.entries = {m["tag"]: _new_entry(m) for m in self.models}
        self.base_clips: dict[str, dict] = {}
        self.renderer = None
        self._lpips = "unset"
        self.release_errors: list[str] = []
        self.device = None
        created = utc_now()
        env = backend.env_info()
        self.doc = {
            "schema": SCHEMA, "kind": "compare", "created": created, "updated": created,
            "comfy_commit": env.get("comfy_commit"), "torch": env.get("torch"), "gpu": env.get("gpu"),
            "settings": {"steps": plan["steps"], "seed": plan["seed"], "trial_steps": plan["trial_steps"],
                         "lpips_every": plan["lpips_every"],
                         "scenes": [{"id": s["id"], "prompt": s["prompt"]} for s in plan["scenes"]]},
            "status": "running", "error": None,
            "models": [self.entries[m["tag"]] for m in self.models],
            "repeat": None, "floor": None, "trial": None, "notes": [],
        }

    # -- bookkeeping
    def save(self) -> None:
        self.doc["updated"] = utc_now()
        _write_json_atomic(self.out_dir / "compare.json", self.doc)

    def say(self, msg: str) -> None:
        print(f"[mqo] compare {msg}", flush=True)

    def fail(self, msg: str) -> None:
        self.doc["status"] = "failed"
        self.doc["error"] = msg[:4000]
        self.save()
        raise RuntimeError(msg)

    def write_result(self, tag: str, entry: dict) -> None:
        """``result.json`` of one tag folder, written last (atomically): its presence means the folder is complete."""
        _write_json_atomic(self.results / tag / "result.json", {"schema": SCHEMA, "kind": "compare_result", **entry})

    def lpips(self):
        if self._lpips == "unset":
            if (self.job.get("verify") or {}).get("lpips", True) is False:
                fn, why = None, "lpips disabled in the job"
            else:
                fn, why = self.backend.make_lpips(self.device)
            if fn is None:
                self.doc["notes"].append(why)
            self._lpips = fn
        return self._lpips

    def rel(self, folder: str, name):
        return None if name is None else f"compare/{folder}/{name}"

    # -- the flow
    def run(self) -> None:
        plan = self.plan
        self.save()
        problems = []
        for m in self.models:
            info, e = self.prep["models"][m["tag"]], self.entries[m["tag"]]
            e["bytes"], e["sha256_ok"] = info.get("bytes"), info.get("sha256_ok")
            msg = info.get("error")
            if not msg and info.get("sha256_ok") is False:
                msg = f"sha256 does not match the one in the job: the file has {info.get('sha256')}, the job {m['sha256']}"
            if msg:
                e["status"], e["error"] = "failed", msg
                if m["required"]:
                    problems.append(f"{m['tag']}: {msg}")
        if problems:
            self.save()
            self.fail("required model file(s) not usable before rendering: " + "; ".join(problems))
        self.device = self.backend.metric_device()
        self.lpips()  # before any measured render, so its weights count the same in every model's VRAM peak
        self.renderer = self.backend.renderer(self.workflow, self.job, self.work, self.prep)
        if plan["trial_steps"] > 0:
            self.trial()
        for i, m in enumerate(self.models):
            e = self.entries[m["tag"]]
            if e["status"] == "failed":  # trial, download or sha256 failure of an optional model
                self.write_result(m["tag"], e)
                continue
            try:
                self.full(m, e)
                e["status"] = "done"
            except Exception as exc:
                e["status"], e["error"] = "failed", _err(exc)
                self.say(f"{m['tag']} failed: {e['error']}")
                if i == 0 or isinstance(exc, ReleaseFailed):
                    self.write_result(m["tag"], e)
                    self.save()
                    self.fail(f"{'the baseline ' if i == 0 else ''}{m['tag']} failed: {e['error']}")
            finally:
                if i:
                    shutil.rmtree(self.work / "frames" / m["tag"], ignore_errors=True)
            self.write_result(m["tag"], e)
            self.save()
            if self.release_errors and i + 1 < len(self.models):
                self.fail(f"{m['tag']} finished but could not be freed: " + "; ".join(self.release_errors))
        shutil.rmtree(self.work / "frames", ignore_errors=True)
        self.doc["status"] = "complete"
        failed = [t for t, e in self.entries.items() if e["status"] == "failed"]
        if failed:
            self.doc["notes"].append("models that failed (see their error): " + ", ".join(failed))
        self.save()
        self.say(f"done: {len(self.models) - len(failed)} of {len(self.models)} models rendered")

    # -- trial
    def trial(self) -> None:
        plan = self.plan
        scene, steps = plan["scenes"][0], plan["trial_steps"]
        root = self.work / "trial"
        trial = {"steps": steps, "scene": scene["id"], "status": "running", "models": {}}
        self.doc["trial"] = trial
        base = None
        failed_required = []
        try:
            for i, m in enumerate(self.models):
                tag, e = m["tag"], self.entries[m["tag"]]
                if e["status"] == "failed":
                    continue
                rec = {"status": "failed", "error": None, "seconds": None, "step_ms": None,
                       "peak_vram_bytes": None, "sampling_vram": None, "notes": []}
                trial["models"][tag] = rec
                t0 = time.monotonic()
                saved = []
                try:
                    self.say(f"{tag} {scene['id']} trial ({steps} steps)")
                    path = self.prep["models"][tag]["path"]
                    stats = self.renderer.render(
                        path, f"{tag} trial",
                        [{"key": tag, "scene": model_scene(m, scene), "steps": steps, "seed": plan["seed"]}],
                        lambda job, clip, wall: saved.append(
                            _save_clip(clip, root / tag, scene["id"], root / tag / "frames")))
                    rec.update(step_ms=stats.get("step_ms"), peak_vram_bytes=stats.get("peak_vram_bytes"),
                               sampling_vram=stats.get("sampling_vram"))
                    if stats.get("release_errors"):
                        raise ReleaseFailed("the model could not be freed: " + "; ".join(stats["release_errors"]))
                    clip = saved[0]
                    errors, notes = check_clip(clip["frames"], clip["audio_path"])
                    rec["notes"] += notes
                    if errors:
                        raise RuntimeError("; ".join(errors))
                    if i == 0:
                        base = clip
                    else:
                        mt = clip_metrics(base["frames"], clip["frames"], base["audio_path"], clip["audio_path"],
                                          lpips_fn=self.lpips(), lpips_every=plan["lpips_every"], device=self.device)
                        bad = mt.get("error") or (mt.get("audio") or {}).get("error")
                        if bad:
                            raise RuntimeError("metrics failed: " + bad)
                    rec["status"] = "passed"
                except Exception as exc:
                    rec["error"] = _err(exc)
                    self.say(f"{tag} trial failed: {rec['error']}")
                    if isinstance(exc, ReleaseFailed):
                        failed_required.append(f"{tag}: {rec['error']}")
                        break
                    if m["required"]:
                        failed_required.append(f"{tag}: {rec['error']}")
                    else:
                        e["status"], e["error"] = "failed", "trial failed: " + rec["error"]
                finally:
                    rec["seconds"] = round(time.monotonic() - t0, 2)
                    if i:
                        shutil.rmtree(root / tag, ignore_errors=True)
                    self.save()
                if i == 0 and rec["status"] != "passed":
                    break
            trial["status"] = "failed" if failed_required else "passed"
        finally:
            shutil.rmtree(root, ignore_errors=True)
        self.save()
        if failed_required:
            self.fail("trial failed for required model(s): " + "; ".join(failed_required))

    # -- full renders
    def full(self, m: dict, e: dict) -> None:
        plan, tag = self.plan, m["tag"]
        is_base = tag == self.base_tag
        rtag = repeat_tag(plan)
        ftag = floor_tag(plan)
        scenes = [model_scene(m, s) for s in plan["scenes"]]
        jobs = [{"key": s["id"], "scene": s, "steps": plan["steps"], "seed": plan["seed"]} for s in scenes]
        scene_by_id = {s["id"]: s for s in scenes}
        if is_base and plan["repeat_baseline_scene"]:
            jobs.append({"key": rtag, "scene": scene_by_id[plan["repeat_baseline_scene"]], "steps": plan["steps"],
                         "seed": plan["seed"]})
        if is_base and plan.get("floor_scene"):
            jobs.append({"key": ftag, "scene": scene_by_id[plan["floor_scene"]], "steps": plan["steps"],
                         "seed": plan["floor_seed"]})
        clips: dict[str, dict] = {}
        done = [0]

        def on_clip(job, clip, wall):
            key, scene = job["key"], job["scene"]
            folder = key if key in (rtag, ftag) else tag
            saved = _save_clip(clip, self.results / folder, scene["id"], self.work / "frames" / folder / scene["id"])
            saved["wall_s"] = round(wall, 2)
            clips[key] = saved
            done[0] += 1
            self.say(f"{folder} {scene['id']} rendered in {wall:.1f}s ({done[0]}/{len(jobs)})")

        self.say(f"{tag} start ({len(jobs)} clips)")
        stats = self.renderer.render(self.prep["models"][tag]["path"], tag, jobs, on_clip)  # model released here
        e.update(step_ms=stats.get("step_ms"), peak_vram_bytes=stats.get("peak_vram_bytes"),
                 sampling_vram=stats.get("sampling_vram"))
        self.release_errors = list(stats.get("release_errors") or [])
        try:
            from .verify import _offload_note

            note = _offload_note(m["label"], e["sampling_vram"])
            if note:
                self.doc["notes"].append(note)
        except Exception:
            pass
        lp = self.lpips()
        for key, saved in clips.items():
            if key in (rtag, ftag):
                continue
            rec = {"files": {k: self.rel(tag, saved[k]) for k in ("video", "audio")}, "wall_s": saved["wall_s"]}
            rec["files"]["stills"] = [self.rel(tag, s) for s in saved["stills"]]
            if is_base:
                rec["metrics"] = video_stats(saved["frames"], self.device)
                self.base_clips[key] = saved
            else:
                self.say(f"{tag} {key} metrics")
                base = self.base_clips[key]
                rec["metrics"] = clip_metrics(base["frames"], saved["frames"], base["audio_path"], saved["audio_path"],
                                              lpips_fn=lp, lpips_every=plan["lpips_every"], device=self.device)
            e["scenes"][key] = rec
        if not is_base:
            e["mean"] = mean_metrics([r["metrics"] for r in e["scenes"].values()])
        for xtag, label, doc_key, extra in ((rtag, " (repeat)", "repeat", {}),
                                            (ftag, " (different-seed floor)", "floor", {"seed": plan.get("floor_seed")})):
            if xtag not in clips:
                continue
            saved = clips[xtag]
            sid = next(j["scene"]["id"] for j in jobs if j["key"] == xtag)
            base = self.base_clips[sid]
            self.say(f"{xtag} {sid} metrics")
            met = clip_metrics(base["frames"], saved["frames"], base["audio_path"], saved["audio_path"],
                               lpips_fn=lp, lpips_every=plan["lpips_every"], device=self.device)
            rep = _new_entry({"tag": xtag, "label": m["label"] + label, "source": m["source"], "required": True})
            rep.update(status="done", bytes=e["bytes"], sha256_ok=e["sha256_ok"], step_ms=e["step_ms"],
                       peak_vram_bytes=e["peak_vram_bytes"], sampling_vram=e["sampling_vram"],
                       scenes={sid: {"files": {"video": self.rel(xtag, saved["video"]), "audio": self.rel(xtag, saved["audio"]),
                                               "stills": [self.rel(xtag, s) for s in saved["stills"]]},
                                     "wall_s": saved["wall_s"], "metrics": met}},
                       mean=mean_metrics([met]), **extra)
            self.doc[doc_key] = rep
            self.write_result(xtag, rep)
            shutil.rmtree(self.work / "frames" / xtag, ignore_errors=True)
