"""Verify a mixed model: render the workflow with the original and the mixed model, compare.

For each ``verify.seeds`` seed (with prompts taken in turn from ``calibration.prompts``) the
workflow runs once per model through ComfyUI's executor. The first image of the workflow's
output (the ``SaveImage``/``PreviewImage`` result) is copied to ``verify/<seed>_bf16.png`` and
``verify/<seed>_mix.png`` in the run folder. Workflows must load the diffusion model through a
node :func:`mqo.calibrate.find_model_loader` can patch. SSIM is computed in torch (Gaussian
window 11, sigma 1.5, mean over channels); LPIPS (alex) only when ``import lpips`` and its
weights are available, else ``null``. Peak VRAM is ``torch.cuda.max_memory_allocated`` over the whole
workflow (null on the CPU); ``sampling_vram`` is measured per model evaluation (see
:class:`mqo.calibrate.Collector`); step times come from the same ``apply_model`` probe calibration uses.
``job.verify.references`` adds all-int8 / all-w6a8 / all-nvfp4 models (built beforehand by :mod:`mqo.pipeline`),
rendered with the same seeds and compared with the original. ``job.verify.seed_floor`` makes the original
also render every prompt at ``seed + floor_seed_offset`` (``verify/<seed>_floor.png``), scored against the
original image of ``seed``: the score of a completely different but valid image (:func:`validate_floor`).
"""

from __future__ import annotations

import gc
import pickle
import shutil
from pathlib import Path

import torch

from . import SCHEMA, calibrate, comfy_env
from .inspect_model import read_json, utc_now, write_json


# --- image metrics ------------------------------------------------------------------------------
def _gaussian_kernel(size: int, sigma: float, channels: int, dtype, device) -> torch.Tensor:
    ax = torch.arange(size, dtype=torch.float64, device=device) - (size - 1) / 2.0
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :]).to(dtype)
    return k.expand(channels, 1, size, size).contiguous()


def ssim(a: torch.Tensor, b: torch.Tensor, data_range: float = 1.0) -> float:
    """Structural similarity of two ``[C, H, W]`` (or ``[H, W]``) images with values in [0, data_range]."""
    if a.shape != b.shape:
        raise ValueError(f"image shapes differ: {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.dim() == 2:
        a, b = a[None], b[None]
    a = a.detach().double()[None]
    b = b.detach().double()[None]
    c = a.shape[1]
    size = min(11, a.shape[-1], a.shape[-2])
    if size % 2 == 0:
        size -= 1
    k = _gaussian_kernel(size, 1.5, c, a.dtype, a.device)
    conv = lambda t: torch.nn.functional.conv2d(t, k, groups=c)  # noqa: E731
    mu_a, mu_b = conv(a), conv(b)
    saa = conv(a * a) - mu_a * mu_a
    sbb = conv(b * b) - mu_b * mu_b
    sab = conv(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (saa + sbb + c2))
    return float(m.mean())


def load_png(path) -> torch.Tensor:
    """``[3, H, W]`` float tensor in [0, 1]."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _lpips_net(lpips):
    """The LPIPS (alex) network. The package's own weights file has torch's old format, which torch 2.16 refuses
    unless told that the file is trusted; it is part of the installed package, like the code that is already running."""
    try:
        return lpips.LPIPS(net="alex", verbose=False)
    except pickle.UnpicklingError:
        net = lpips.LPIPS(net="alex", verbose=False, pretrained=False)  # the image network still has its weights
        path = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
        state = torch.load(path, map_location="cpu", weights_only=False)
        missing = [f"lin{i}.model.1.weight" for i in range(5) if f"lin{i}.model.1.weight" not in state]
        if missing:
            raise ValueError(f"{path.name} lacks {', '.join(missing)}")
        net.load_state_dict(state, strict=False)
        return net


def make_lpips(device=None):
    """An LPIPS callable ``f(a, b) -> float`` on ``[3, H, W]`` images in [0, 1], or ``(None, reason)``. ``device``: where
    it computes (default: where the images are, the CPU)."""
    try:
        import lpips  # type: ignore
    except Exception as e:  # not installed
        return None, f"lpips not available ({type(e).__name__})"
    try:
        net = _lpips_net(lpips).eval()
        if device is not None:
            net = net.to(device)
    except Exception as e:  # weights missing / no network
        return None, f"lpips could not be initialised ({type(e).__name__}: {e})"

    def f(a, b):
        with torch.no_grad():
            if device is not None:
                a, b = a.to(device), b.to(device)
            return float(net(a[None] * 2 - 1, b[None] * 2 - 1).mean())

    return f, None


# --- rendering ----------------------------------------------------------------------------------
def _first_image(runner_outputs: dict) -> Path:
    import folder_paths

    for nid in sorted(runner_outputs, key=lambda x: str(x)):
        for img in runner_outputs[nid].get("images", []) or []:
            base = folder_paths.get_output_directory() if img.get("type") == "output" else folder_paths.get_temp_directory()
            p = Path(base) / img.get("subfolder", "") / img["filename"]
            if p.is_file():
                return p
    raise RuntimeError("the workflow produced no image (it needs a SaveImage or PreviewImage node)")


DEFAULT_SEEDS = [11, 12, 13]
DEFAULT_FLOOR_OFFSET = 1000


def validate_floor(job: dict) -> dict | None:
    """``{"offset": int}`` when ``job.verify.seed_floor`` is on, else ``None``; ``ValueError`` for a bad setting.

    The offset (``verify.floor_seed_offset``, default 1000) must be a non-zero int (a bool is not), and no
    ``seed + offset`` may equal a verify seed. Needs no model, so the pipeline calls it before building anything.
    """
    ver = (job or {}).get("verify") or {}
    on = ver.get("seed_floor")
    if on is None or on is False:
        return None
    if on is not True:
        raise ValueError("verify.seed_floor must be true or false")
    offset = ver.get("floor_seed_offset", DEFAULT_FLOOR_OFFSET)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset == 0:
        raise ValueError(f"verify.floor_seed_offset must be a non-zero integer, not {offset!r}")
    seeds = list(ver.get("seeds") or DEFAULT_SEEDS)
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in seeds):
        raise ValueError("verify.seeds must be integers when verify.seed_floor is on")
    clash = sorted({x for x in seeds if x + offset in seeds})
    if clash:
        raise ValueError(f"verify.floor_seed_offset {offset} makes the floor seed of seed(s) {clash} equal to a verify seed")
    return {"offset": offset}


def _seed_items(seeds, prompts, tag: str, offset: int = 0) -> list[tuple]:
    """``[(seed, prompt, file name)]``: prompts in turn; a repeated seed keeps both images (``<seed>_<i>_<tag>.png``).
    With ``offset`` the seeds are shifted (the floor renders)."""
    items = []
    for i, seed in enumerate(seeds):
        name = f"{seed}_{tag}.png" if seeds.index(seed) == i else f"{seed}_{i}_{tag}.png"
        items.append((seed + offset, prompts[i % len(prompts)], name))
    return items


def _render_set(runner, workflow, job, model_path: Path, tag: str, items, steps, out_dir: Path, extra_files=()):
    """Render ``items`` = ``[(seed, prompt, output file name)]`` with one loaded model; PNGs go to ``out_dir/verify/``.
    ``extra_files``: the job's other files, which must still be found next to this set's model.

    Returns ``(images, step_ms, peak_vram, sampling_vram)``; ``images[i] = (prompt, path)`` for the i-th item."""
    calibrate.register_job_files({"model": model_path, "extra_files": extra_files})
    col = calibrate.Collector([], timestep_samples=1, steps=steps)
    col.capture = []
    col.track_vram = True
    device = comfy_env.torch_device()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    calibrate.Probe.install()
    calibrate.Probe.active = col
    images = {}
    ok = False
    try:
        for i, (seed, prompt, name) in enumerate(items):
            wf, info = calibrate.patch_workflow(workflow, prompt=prompt, seed=seed, steps=steps,
                                                model_name=model_path.name, model_node=job.get("model_node"))
            print(f"[mqo] verify {tag} seed={seed}", flush=True)
            outputs = calibrate.execute_run(runner, col, wf, info["model_node"], f"verify {tag} seed={seed}")
            src = _first_image(outputs)
            dst = out_dir / "verify" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            images[i] = (prompt, dst)
            del outputs
            gc.collect()
        peak = col.whole_peak(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        sampling = col.vram_summary()
        step_ms = col.baseline_step_ms()
        ok = True
    finally:
        # Also on failure: the model of this set must be gone before the next set loads its own,
        # so the original and the mixed model are never in memory together. Strict only when no
        # error is in flight.
        calibrate.release_models(runner, col, strict=ok)
    return images, step_ms, peak, sampling


def _offload_note(label: str, r) -> str | None:
    """A note when more than 1 % of a model's weights were not on the GPU while it sampled."""
    if not isinstance(r, dict):
        return None
    off, size = r.get("offloaded_bytes"), r.get("model_bytes")
    if off and size and off > 0.01 * size:
        return (f"{label}: about {off / 1e9:.1f} GB of the model ({off / size:.0%}) did not fit on the GPU, so part of "
                "its weights streamed from RAM; its sampling VRAM is not what holding it fully would need, "
                "and its step time includes the streaming")
    return None


def _scores(a_path, b_path, lp):
    a, b = load_png(a_path), load_png(b_path)
    return round(ssim(a, b), 6), (round(lp(a, b), 6) if lp is not None else None)


def _mean(vals, n):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 6) if vals and len(vals) == n else None


def run_verify(job: dict, job_dir, files: dict, recipe: dict, mixed_path, out_dir, *, baseline_step_ms=None,
               references=None) -> Path:
    """Write ``verify.json`` (and PNGs under ``verify/``) in ``out_dir``; returns its path.

    ``references``: ``[{"format", "path", "output_name", "layers"}]`` of already built reference models.
    Render order: original, each reference, mix; one set's model is released before the next loads.
    """
    references = list(references or [])
    out_dir, mixed_path = Path(out_dir), Path(mixed_path)
    cal = job.get("calibration") or {}
    ver = job.get("verify") or {}
    floor = validate_floor(job)  # before any model loads
    seeds = list(ver.get("seeds") or DEFAULT_SEEDS)
    prompts = list(cal.get("prompts") or ["a photo"])
    steps = int(cal.get("steps") or 8)
    workflow = read_json(Path(job_dir) / job["workflow"])
    comfy_env.ensure(init_nodes=True)
    calibrate.register_job_files(files)
    extras = files.get("extra_files") or []
    runner = calibrate.WorkflowRunner(out_dir / "comfy_tmp_verify")
    notes: list[str] = []

    base_items = _seed_items(seeds, prompts, "bf16")
    if floor:  # the original's own set also renders the floor images (same loaded model)
        base_items += _seed_items(seeds, prompts, "floor", floor["offset"])
    base_imgs, base_ms, base_peak, base_vram = _render_set(runner, workflow, job, Path(files["model"]), "bf16", base_items, steps, out_dir,
                                                        extra_files=extras)
    ref_runs = []
    for ref in references:
        ref_runs.append((ref, _render_set(runner, workflow, job, Path(ref["path"]), ref["format"],
                                          _seed_items(seeds, prompts, ref["format"]), steps, out_dir, extra_files=extras)))
    mix_imgs, mix_ms, mix_peak, mix_vram = _render_set(runner, workflow, job, mixed_path, "mix", _seed_items(seeds, prompts, "mix"), steps, out_dir,
                                                    extra_files=extras)

    lp, why = make_lpips() if ver.get("lpips", True) else (None, "lpips disabled in the job")
    if lp is None:
        notes.append(why)
    rel = lambda p: str(p.relative_to(out_dir)).replace("\\", "/")  # noqa: E731
    samples = []
    for i, seed in enumerate(seeds):
        prompt, pa = base_imgs[i]
        _, pb = mix_imgs[i]
        s_, l_ = _scores(pa, pb, lp)
        samples.append({"seed": seed, "prompt": prompt, "baseline": rel(pa), "mixed": rel(pb),
                        "ssim": s_, "lpips": l_})
    ss = [s["ssim"] for s in samples]
    lps = [s["lpips"] for s in samples if s["lpips"] is not None]
    floor_out = None
    if floor:
        fs = []
        for i, seed in enumerate(seeds):
            prompt, pa = base_imgs[i]
            _, pf = base_imgs[len(seeds) + i]
            s_, l_ = _scores(pa, pf, lp)
            fs.append({"seed": seed, "floor_seed": seed + floor["offset"], "prompt": prompt, "image": rel(pf),
                       "ssim": s_, "lpips": l_})
        floor_out = {"seed_offset": floor["offset"], "samples": fs,
                     "mean": {"ssim": _mean([x["ssim"] for x in fs], len(fs)), "lpips": _mean([x["lpips"] for x in fs], len(fs))}}
    ref_out = []
    for ref, (imgs, ms, peak, vram) in ref_runs:
        rs = []
        for i, seed in enumerate(seeds):
            prompt, pa = base_imgs[i]
            _, pr = imgs[i]
            s_, l_ = _scores(pa, pr, lp)
            rs.append({"seed": seed, "prompt": prompt, "image": rel(pr), "ssim": s_, "lpips": l_})
        ref_out.append({
            "format": ref["format"], "output_name": ref.get("output_name") or Path(ref["path"]).name,
            "model_bytes": Path(ref["path"]).stat().st_size, "layers": ref.get("layers") or {},
            "step_ms": ms, "peak_vram_bytes": peak, "sampling_vram": vram, "samples": rs,
            "mean": {"ssim": _mean([x["ssim"] for x in rs], len(rs)), "lpips": _mean([x["lpips"] for x in rs], len(rs))},
        })
        n = _offload_note(f"the all-{ref['format']} reference", vram)
        if n:
            notes.append(n)
    for label, v in (("the original model", base_vram), ("the mixed model", mix_vram)):
        n = _offload_note(label, v)
        if n:
            notes.append(n)
    result = {
        "schema": SCHEMA, "kind": "verify", "created": utc_now(),
        "recipe": {"output_name": recipe.get("output_name"), "mode": recipe.get("mode")},
        "model_bytes": mixed_path.stat().st_size,
        "original_bytes": Path(files["model"]).stat().st_size,
        "speed": {
            "baseline_step_ms": base_ms if base_ms is not None else baseline_step_ms,
            "mixed_step_ms": mix_ms,
            "peak_vram_bytes": {"bf16": base_peak, "mixed": mix_peak},
            "sampling_vram": {"bf16": base_vram, "mixed": mix_vram},
        },
        "references": ref_out,
        "samples": samples,
        "floor": floor_out,
        "mean": {"ssim": round(sum(ss) / len(ss), 6) if ss else None,
                 "lpips": round(sum(lps) / len(lps), 6) if len(lps) == len(samples) and lps else None},
        "notes": notes,
    }
    path = out_dir / "verify.json"
    write_json(path, result)
    return path
