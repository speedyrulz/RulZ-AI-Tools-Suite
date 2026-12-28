"""Measure, per layer, the error and speed of each format and write ``report.json``.

For every quantizable layer only that one weight is read from the safetensors file. The
reference output is ``x @ W.T`` in float32 on the captured calibration rows ``x``; each format's
output comes from :func:`mqo.formats.real_linear` (ComfyUI's quantized kernel) when running on a
CUDA device that supports it, otherwise from :func:`mqo.formats.emulated_linear`. The report's
``notes`` say which was used per format. A layer with no captured rows (workflow never called
it, or no calibration was run) is measured on synthetic N(0,1) rows and flagged
(``error_source: "synthetic"``). A format whose output is not finite (NaN or infinity) is not offered for
that layer, and a layer whose own inputs or weights are not finite stays at bf16; a note names them.

With ``measure.benchmark`` on CUDA, each format's matmul (including the activation rotation /
quantization the real op does) is timed with CUDA events at the layer's real tokens-per-call
from calibration (``bench_tokens``, capped at 16384), ``bench_iters`` iterations after 3 warm-up
runs. An nvfp4 timing is only taken on a GPU whose real kernel exists (SM 10+); elsewhere it is
``null``.

A complete ``calibration/sensitivity.json`` (the model-output test) is merged at the end: per layer
``error[fmt].model_mse``, ``model_group`` and ``model_status``, and the report's ``sensitivity``
block (:func:`mqo.sensitivity.merge_into_report`); a missing or incomplete one gives ``null``.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch

from . import SCHEMA, comfy_env, formats
from .calibrate import load_shard_full
from .inspect_model import file_sha256, list_layers, quantizable, read_json, utc_now, write_json

BENCH_WARMUP = 10   # the first nvfp4 calls include one-time kernel setup (seen on RTX 5060 Ti)
BENCH_REPEATS = 3   # timing = best of this many timed loops
BENCH_MAX_TOKENS = 16384


def _round(v, n=6):
    return None if v is None else round(float(v), n)


def _names(names: list, most: int = 5) -> str:
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def benchmark_layer(weight: torch.Tensor, qws: dict, tokens: int, iters: int, device) -> dict:
    """``{fmt: ms_per_call or None}`` for bf16 and the given quantized weights, on CUDA."""
    in_f = int(weight.shape[1])
    gen = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(tokens, in_f, device=device, dtype=torch.bfloat16, generator=gen)
    out = {}

    def time_fn(fn):
        for _ in range(BENCH_WARMUP):
            fn()
        torch.cuda.synchronize(device)
        best = None
        for _ in range(BENCH_REPEATS):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.cuda.synchronize(device)
            t = start.elapsed_time(end) / iters
            best = t if best is None else min(best, t)
        return best

    with torch.inference_mode():
        wb = weight.to(device=device, dtype=torch.bfloat16)
        out[formats.BF16] = time_fn(lambda: torch.nn.functional.linear(x, wb))
        del wb
        for fmt, qw in qws.items():
            if not formats.real_supported(fmt, device):
                out[fmt] = None
                continue
            wq = formats.to_quantized_tensor(qw, device, torch.bfloat16)
            out[fmt] = time_fn(lambda qw=qw, wq=wq: formats.real_linear(x, qw, wq))
            del wq
    return out


def _quantized_output(x, qw, real: bool, call, amax, n_out: int) -> torch.Tensor:
    """float32 ``[rows, out]`` output of the quantized layer on rows ``x``.

    nvfp4 quantizes the activation with one per-tensor scale per *call*. The captured rows are a
    subsample of their calls, so rows are grouped by call id and each group uses its call's full
    activation amax. int8's and w6a8's activation scales are per row, so they need no grouping.
    """
    fn = formats.real_linear if real else formats.emulated_linear
    if qw.fmt != formats.NVFP4 or call is None or amax is None:
        return fn(x, qw).float()
    # The weight is moved to x's device and unpacked once for all calls: that is most of the work.
    ready = ({"wq": formats.to_quantized_tensor(qw, x.device, x.dtype)} if real else
             {"weight": formats.dequantize(qw.to(x.device))})
    call = call.to(x.device)
    out = torch.empty((x.shape[0], n_out), dtype=torch.float32, device=x.device)
    for cid in torch.unique(call).tolist():
        idx = (call == cid).nonzero().flatten()
        out[idx] = fn(x.index_select(0, idx), qw, act_amax=float(amax[idx[0].item()]), **ready).float()
    return out


def _merge_sensitivity(job: dict, cal_dir: Path, out_layers: list, notes: list):
    """``(layers, sensitivity block or None)`` from ``calibration/sensitivity.json``.

    Merged only when the job has the test on and the file is complete; a file that cannot be read
    or merged gives ``None`` and a note, never an error.
    """
    from . import sensitivity

    path = Path(cal_dir) / sensitivity.FILE_NAME
    if not path.is_file():
        return out_layers, None
    try:
        cfg = sensitivity.validate_config(job)
    except ValueError as e:
        cfg = None
        notes.append(f"measure.sensitivity is invalid ({e})")
    if cfg is None:
        notes.append("calibration/sensitivity.json was ignored: the job does not have measure.sensitivity on, "
                     "so the report has no model scores")
        return out_layers, None
    try:
        sens = read_json(path)
        if not isinstance(sens, dict) or sens.get("kind") != "sensitivity" or sens.get("complete") is not True:
            notes.append("the model-output test did not complete (calibration/sensitivity.json is incomplete), "
                         "so the report has no model scores")
            return out_layers, None
        why = sensitivity.settings_mismatch(sens, cfg)
        if why:
            notes.append(f"calibration/sensitivity.json was made with other model-output test settings than the job "
                         f"({why}), so the report has no model scores; run calibration again to measure them")
            return out_layers, None
        return sensitivity.merge_into_report(out_layers, sens)
    except Exception as e:
        notes.append(f"the model-output test file could not be read or merged ({type(e).__name__}: {str(e)[:300]}); "
                     "the report has no model scores")
        return out_layers, None


def run_measure(job: dict, job_dir, files: dict, out_dir, *, progress=print) -> Path:
    """Build ``report.json`` in ``out_dir``; returns its path."""
    from safetensors import safe_open

    t0 = time.time()
    out_dir = Path(out_dir)
    model_path = Path(files["model"])
    meas = job.get("measure") or {}
    want = [f for f in (meas.get("formats") or [formats.INT8, formats.NVFP4]) if f in formats.QUANT_FORMATS]
    benchmark = bool(meas.get("benchmark", False))
    iters = int(meas.get("bench_iters", 20))

    insp = list_layers(model_path)
    layers = quantizable(insp)
    comfy_env.ensure()
    device = comfy_env.torch_device()
    on_cuda = device.type == "cuda"

    cal_dir = out_dir / "calibration"
    cal = read_json(cal_dir / "meta.json") if (cal_dir / "meta.json").is_file() else None
    cal_layers = (cal or {}).get("layers", {})
    unhooked_bytes = 0
    coverage = None
    if cal is not None:
        # a layer calibration never matched to an nn.Linear module is not offered quantized formats
        kept = []
        for l in layers:
            if l["name"] in cal_layers:
                kept.append(l)
            else:
                unhooked_bytes += l["bytes"][formats.BF16]
        coverage = cal.get("coverage") or {"matched": len(kept), "total": len(layers),
                                           "fraction": (len(kept) / len(layers)) if layers else 0.0}
        layers = kept
    notes = list(insp["notes"])
    if cal is None:
        notes.append("no calibration data: every layer was measured on synthetic N(0,1) inputs")
    else:
        notes.extend(cal.get("notes", []))

    real_used = {f: on_cuda and formats.real_supported(f, device) for f in want}
    for f in want:
        notes.append(f"{f} error measured with " + (
            "ComfyUI's real CUDA kernel" if real_used[f] else
            "CPU/eager emulation of the kernel's numerics (no matching CUDA kernel available)"))
    if benchmark and not on_cuda:
        notes.append("benchmark requested but no CUDA device: time_ms is null")
    if benchmark and on_cuda:
        for f in want:
            if not formats.real_supported(f, device):
                notes.append(f"{f} not timed: this GPU has no real {f} kernel")

    max_tokens = int((job.get("calibration") or {}).get("max_tokens_per_layer", 512))
    gen = torch.Generator().manual_seed(1234)
    out_layers = []
    broken, bad_formats = [], {}  # layers with a non-finite reference; {format: layers it breaks}
    n = len(layers)
    with safe_open(str(model_path), framework="pt", device="cpu") as sf:
        for i, layer in enumerate(layers):
            name = layer["name"]
            lm = cal_layers.get(name)
            shard = load_shard_full(cal_dir, lm) if lm else None
            source = "captured"
            call = amax = None
            if shard is None or shard["x"].shape[0] == 0:
                x = torch.randn(min(max_tokens, 256), layer["shape"][1], generator=gen).to(torch.bfloat16)
                source = "synthetic"
            else:
                x = shard["x"]
                call, amax = shard.get("call"), shard.get("amax")
            w = sf.get_tensor(name + ".weight")
            bias = sf.get_tensor(name + ".bias").to(device=device, dtype=torch.float32) if name + ".bias" in sf.keys() else None
            xd = x.to(device=device, dtype=torch.bfloat16)
            with torch.inference_mode():
                ref = xd.float() @ w.to(device=device, dtype=torch.float32).t()
                if bias is not None:
                    ref = ref + bias
            offered = list(layer["allowed"])
            if not bool(torch.isfinite(ref).all()):
                broken.append(name)
                offered = [formats.BF16]
            err = {formats.BF16: {"rel_mse": 0.0, "cosine": 1.0}}
            qws = {}
            for fmt in want:
                if fmt not in offered:
                    continue
                qw = formats.quantize_weight(w, fmt, device if fmt in formats.DEVICE_FORMATS else None)
                with torch.inference_mode():
                    out = _quantized_output(xd, qw, real_used[fmt], call, amax, ref.shape[1])
                    if bias is not None:
                        out = out + bias
                m = formats.error_metrics(ref, out)
                if not math.isfinite(m["rel_mse"]):  # not valid JSON, and no score at all: do not offer it
                    offered.remove(fmt)
                    bad_formats.setdefault(fmt, []).append(name)
                    continue
                qws[fmt] = qw
                err[fmt] = {"rel_mse": _round(m["rel_mse"], 9), "cosine": _round(m["cosine"], 7)}
            tokens = int((lm or {}).get("tokens_per_call") or xd.shape[0])
            times = None
            if benchmark and on_cuda:
                bench_tokens = max(16, min(tokens, BENCH_MAX_TOKENS))
                times = {k: _round(v, 5) for k, v in benchmark_layer(w, qws, bench_tokens, iters, device).items()}
                for fmt in offered:
                    times.setdefault(fmt, None)
            allowed = [formats.BF16] + [f for f in want if f in offered]
            cps = lm["calls_per_step"] if lm else (1 if cal is None else 0)
            entry = {
                "name": name, "block": layer["block"], "kind": layer["kind"], "shape": layer["shape"],
                "params": layer["params"],
                "calls_per_step": int(cps) if float(cps).is_integer() else round(float(cps), 4),
                "allowed": allowed,
                "bytes": {f: layer["bytes"][f] for f in allowed},
                "error": {f: err[f] for f in allowed},
                "time_ms": ({f: times.get(f) for f in allowed} if times is not None else None),
                "error_source": source, "rows": int(xd.shape[0]), "bench_tokens": tokens,
            }
            out_layers.append(entry)
            if progress and (i % 10 == 0 or i == n - 1):
                progress(f"[mqo] measured {i + 1}/{n} layers", flush=True)
            del w, xd, ref, qws

    if broken:
        notes.append(f"{len(broken)} of {n} layers have NaN or infinite values in their inputs or weights, so they were "
                     f"not measured and stay at bf16 ({_names(broken)}). The model or the workflow is probably "
                     "broken: check that it makes a normal image")
    for fmt, names in bad_formats.items():
        notes.append(f"{fmt} gave NaN or infinite values for {len(names)} layers and is not offered for them ({_names(names)})")
    if unhooked_bytes:
        notes.append(f"{len(quantizable(insp)) - len(layers)} layers were not matched to an nn.Linear module "
                     "during calibration and are kept at original precision (counted as non-quantizable)")
    synthetic = sum(1 for l in out_layers if l["error_source"] == "synthetic")
    if synthetic and cal is not None:
        notes.append(f"{synthetic} layers had no captured input and were measured on synthetic rows")
    out_layers, sens_summary = _merge_sensitivity(job, cal_dir, out_layers, notes)

    gpu = None
    cap = None
    if on_cuda:
        gpu = torch.cuda.get_device_name(device)
        cap = "{}.{}".format(*torch.cuda.get_device_capability(device))
    baseline_ms = _round((cal or {}).get("baseline_step_ms"), 3) if benchmark else None
    offloaded = (cal or {}).get("baseline_offloaded_bytes") if baseline_ms is not None else None  # old meta: absent
    offloaded = int(offloaded) if offloaded is not None else None
    if offloaded:
        # Compare with the model size ComfyUI itself reported (same measure as the offloaded bytes);
        # an old or hand-made meta has none, so fall back to the file size, which is close for bf16.
        size = (cal or {}).get("baseline_model_bytes") or model_path.stat().st_size
        if offloaded > 0.01 * size:
            notes.append(
                f"about {offloaded / 1e9:.1f} GB of the model ({offloaded / size:.0%}) was not resident on the GPU "
                "when read after each timed model call, so the baseline step time probably includes moving weights "
                "between RAM and VRAM; the estimate for a mix that fits in VRAM is probably pessimistic")
    v = comfy_env.versions()
    report = {
        "schema": SCHEMA, "kind": "report", "created": utc_now(),
        "job_name": job.get("name"),
        "model": {
            "name": model_path.name, "source": (job.get("model") or {}).get("source"),
            "sha256": file_sha256(model_path, out_dir / "model.sha256.json"),
            "arch": insp["arch"], "total_params": insp["total_params"], "orig_dtype": insp["orig_dtype"],
        },
        "run": {
            "target": job.get("target", "local"), "gpu": gpu, "compute_capability": cap,
            "torch": v["torch"], "comfy_version": v["comfy_version"], "comfy_kitchen": v["comfy_kitchen"],
            "duration_s": round(time.time() - t0, 1), "cost_usd": None,
        },
        "formats": [formats.BF16] + want,
        "non_quantizable_bytes": insp["non_quantizable_bytes"] + unhooked_bytes,
        "calibration_coverage": coverage,
        "baseline_step_ms": baseline_ms,
        "baseline_offloaded_bytes": offloaded,
        "layers": out_layers,
        "sensitivity": sens_summary,
        "notes": notes,
    }
    path = out_dir / "report.json"
    write_json(path, report)
    return path
