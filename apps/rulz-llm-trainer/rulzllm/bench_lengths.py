"""`python -m rulzllm.bench_lengths cfg.yaml [--lengths 512,1024,...] [--steps 3] [--data] [--out bench.json]`

A measurement (M4 contract section 5, plan 5.4 item 6), not a feature: how fast one card trains a sample of each length,
and what sample packing would gain on the config's data.

1. The config's model is loaded on ONE card (gpus.mode is forced to one, the first of gpus.devices; the CPU without
   CUDA) with the run's memory settings (keep_blocks auto is calibrated at data.max_tokens; a run
   calibrates at its longest training sample and may keep more layers; an out-of-
   memory step halves the kept layers and runs again, as a training step does). For each length: `warmup` untimed
   forward + backward passes (kernels compile per shape), then `--steps` timed ones of a synthetic sample with every
   token trained (rulzllm.model.memory.synthetic_step: batch 1, the same path as a training step's forward and backward,
   without the optimizer step). Timing is synchronized; the median of the timed passes is the length's time.
2. The times are fitted: seconds = a + b * tokens + c * tokens^2 (least squares; `a` is the fixed cost of one pass, `b`
   the per-token cost, `c` the attention's growth). Every coefficient must be >= 0: all subsets of the three
   terms are fitted, those with a negative coefficient are discarded and the smallest residual wins; `fit.terms` says
   which were kept.
3. `--data`: the config's data built with the model's tokenizer (no weights needed for this part). One epoch is
   predicted two ways from the fit: as trained now (every sample its own forward + backward at batch 1: a + b n + c n^2
   each; the length buckets decide which samples share an optimizer step, not what a sample costs, as nothing is
   padded) and packed (samples first-fit-decreasing into rows of data.max_tokens). A packed row costs a + b * (tokens in the
   row) + c * X, with X = sum of each sample's tokens^2 when attention is per sample (varlen / block-diagonal kernels:
   `seconds_packed_varlen`) or (tokens in the row)^2 for a dense masked pass (`seconds_packed_dense`). Both gains in
   percent are reported; the recommendation says which attention it needs (under 10 % it says not worth it). Not modelled: the optimizer step and the held-out passes (the same
   with or without packing).

The JSON (`--out`, also printed) has: ok, name, model, device, card, mode, base_format, kept_source, kept_blocks,
max_tokens, steps, warmup, lengths (asked), points [{length, status (ok | oom), seconds, seconds_all, tokens_per_s,
peak_gb, peak_reserved_gb, kept_blocks, overhead_share, loss, error}], fit {a, b, c, terms, points, max_rel_error},
overhead (per-length share of a pass that is the fixed cost `a`), data (or None), recommendation, seconds, note,
warnings. GiB figures; the GPU ones are None on the CPU.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import statistics
import sys
import time
from pathlib import Path

import torch

from rulzllm import checkpoint as ckptio
from rulzllm import config as rcfg
from rulzllm import train as T

log = logging.getLogger("rulzllm")

DEFAULT_LENGTHS = (512, 1024, 2048, 4096, 8192, 16384)
WORTH_IT_PERCENT = 10.0  # packing is recommended from this gain on
NOTE = ("measured: forward + backward at batch 1 of a synthetic sample with every token trained, the run's memory "
        "settings, no optimizer step; the epoch figures are predictions from the fit, not runs")


# ------------------------------------------------------------------------------------------------ pure functions
def parse_lengths(text: str) -> list[int]:
    """'512,1024,2k' -> [512, 1024, 2048]: sorted, no duplicates; k / K means 1024. ValueError for anything else."""
    out = set()
    for part in str(text).replace(" ", "").split(","):
        if not part:
            continue
        mult = 1
        if part[-1] in "kK":
            part, mult = part[:-1], 1024
        n = int(part) * mult
        if n < 2:
            raise ValueError(f"a length must be at least 2 tokens, got {n}")
        out.add(n)
    if not out:
        raise ValueError("no lengths given")
    return sorted(out)


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (the normal equations are tiny: 1 to 3 unknowns)."""
    n = len(rhs)
    m = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-300:
            raise ValueError("the lengths do not determine the fit (singular system)")
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for k in range(col, n + 1):
                m[r][k] -= f * m[col][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][k] * x[k] for k in range(i + 1, n))) / m[i][i]
    return x


def _lstsq(points: list[tuple[int, float]], powers: tuple[int, ...]) -> list[float]:
    """Least-squares coefficients of seconds = sum(coef[j] * n ** powers[j]), tokens scaled to thousands inside."""
    scale = 1000.0
    rows = [[(n / scale) ** p for p in powers] for n, _ in points]
    ys = [s for _, s in points]
    k = len(powers)
    ata = [[sum(r[i] * r[j] for r in rows) for j in range(k)] for i in range(k)]
    aty = [sum(r[i] * y for r, y in zip(rows, ys)) for i in range(k)]
    coef = _solve(ata, aty)
    return [c / scale ** p for c, p in zip(coef, powers)]


def predict(fit: dict, n: float) -> float:
    """Seconds of one forward + backward of an `n`-token sample by the fit (a + b n + c n^2)."""
    return fit["a"] + fit["b"] * n + fit["c"] * n * n


def fit_cost(points: list[tuple[int, float]]) -> dict:
    """Fit seconds = a + b * n + c * n^2 to (tokens, seconds) points with every coefficient >= 0: each non-empty subset
    of {a, b, c} is fitted by least squares, the fits with a negative coefficient are discarded, and the one with the
    smallest residual wins (fewer terms on a tie). So a negative intercept with real b and c keeps b and c (it is not
    thrown away for a constant). Needs 2 points or more. Returns {a, b, c, terms ("a+b+c", "b+c", "a", ...), points,
    max_rel_error}; a left-out term is 0.0."""
    from itertools import combinations

    pts = sorted({(int(n), float(s)) for n, s in points})
    if len(pts) < 2:
        raise ValueError("a fit needs at least two measured lengths")
    best = None  # (residual, powers, coef)
    for size in (1, 2, 3):
        for powers in combinations((0, 1, 2), size):
            if len(pts) < size:
                continue
            try:
                coef = _lstsq(pts, powers)
            except ValueError:
                continue
            if any(c < 0.0 for c in coef):
                continue
            cand = {"a": 0.0, "b": 0.0, "c": 0.0}
            for p, c in zip(powers, coef):
                cand["abc"[p]] = float(c)
            sse = sum((predict(cand, n) - s) ** 2 for n, s in pts)
            if best is None or sse < best[0] * (1 - 1e-9) - 1e-18:
                best = (sse, powers, cand)
    if best is None:
        raise ValueError("no fit with non-negative coefficients")
    out = dict(best[2])
    out["terms"] = "+".join("abc"[p] for p in best[1])
    out["points"] = len(pts)
    out["max_rel_error"] = max(abs(predict(out, n) - s) / s for n, s in pts if s > 0) if any(s > 0 for _, s in pts) \
        else 0.0
    return out


def overhead_share(fit: dict, n: int) -> float:
    """The part of an `n`-token pass that is the fixed cost `a` (0 to 1)."""
    total = predict(fit, n)
    return fit["a"] / total if total > 0 else 0.0


def epoch_seconds_now(lengths: list[int], fit: dict) -> float:
    """One epoch as trained now: every sample its own forward + backward (batch 1, nothing padded)."""
    return sum(predict(fit, n) for n in lengths)


def pack_rows(lengths: list[int], row_tokens: int) -> list[list[int]]:
    """Ideal packing: first-fit decreasing into rows of `row_tokens`; a sample longer than a row has a row of its own.
    Returns the rows, each the list of its samples' lengths."""
    cap = int(row_tokens)
    order = sorted((int(n) for n in lengths), reverse=True)
    if not order:
        return []
    smallest = order[-1]
    rows: list[list[int]] = []
    open_rows: list[list] = []  # [free tokens, index into rows]: rows that can still take a sample
    for n in order:
        placed = False
        for slot, (free, idx) in enumerate(open_rows):
            if n <= free:
                rows[idx].append(n)
                open_rows[slot][0] = free - n
                placed = True
                break
        if not placed:
            rows.append([n])
            open_rows.append([max(cap - n, 0), len(rows) - 1])
        open_rows = [r for r in open_rows if r[0] >= smallest]  # a row that cannot take even the smallest is closed
    return rows


def row_seconds(fit: dict, row: list[int], *, dense: bool = False) -> float:
    """A packed row: one pass over sum(n) tokens. varlen (default): attention per sample, a + b * sum(n) + c * sum(n^2)
    (kernels that skip the cross-sample work). dense: a masked pass over the whole row, a + b * sum(n) + c * sum(n)^2."""
    tokens = sum(row)
    attn = tokens * tokens if dense else sum(n * n for n in row)
    return fit["a"] + fit["b"] * tokens + fit["c"] * attn


def packing_gain(lengths: list[int], fit: dict, row_tokens: int) -> dict:
    """What packing `lengths` into rows of `row_tokens` would change in one epoch, from the fit: {samples, tokens,
    row_tokens, rows, seconds_now, seconds_packed_varlen, seconds_packed_dense, gain_percent_varlen,
    gain_percent_dense (positive: packing is faster), fill_percent (tokens in rows over rows * row_tokens), over_row
    (samples longer than a row), outside_measured (samples and rows longer than the longest measured pass: their time
    is extrapolated)}. varlen assumes per-sample attention (varlen / block-diagonal kernels); dense a plain masked
    pass over the row, whose attention costs about c * (sum n)^2. `fit` may carry "max_measured"."""
    rows = pack_rows(lengths, row_tokens)
    now = epoch_seconds_now(lengths, fit)
    varlen = sum(row_seconds(fit, r) for r in rows)
    dense = sum(row_seconds(fit, r, dense=True) for r in rows)
    longest = fit.get("max_measured")
    out_of_range = 0
    if longest:
        out_of_range = sum(1 for n in lengths if n > longest) + sum(1 for r in rows if sum(r) > longest)
    tokens = sum(lengths)

    def gain(x: float) -> float:
        return (now - x) / now * 100.0 if now > 0 else 0.0

    return {"samples": len(lengths), "tokens": tokens, "row_tokens": int(row_tokens), "rows": len(rows),
            "seconds_now": now, "seconds_packed_varlen": varlen, "seconds_packed_dense": dense,
            "gain_percent_varlen": gain(varlen), "gain_percent_dense": gain(dense),
            "fill_percent": tokens / (len(rows) * row_tokens) * 100.0 if rows and row_tokens > 0 else 0.0,
            "over_row": sum(1 for n in lengths if n > row_tokens), "outside_measured": out_of_range}


def recommendation(gain_varlen: float | None, gain_dense: float | None = None) -> str:
    """The one line, naming the attention it assumes: packing would save about N% here: worth it / not worth it
    (threshold WORTH_IT_PERCENT); "worth it only with per-sample (varlen) attention" when only the varlen estimate
    clears the threshold. gain_dense None: the varlen figure alone."""
    if gain_varlen is None:
        return "no data analysed (give --data): no recommendation on packing"
    t = f"threshold {WORTH_IT_PERCENT:.0f}%"
    if gain_dense is None:
        gain_dense = gain_varlen
    if gain_dense >= WORTH_IT_PERCENT:
        return (f"packing would save about {gain_dense:.0f}% with dense masked attention and {gain_varlen:.0f}% with "
                f"per-sample (varlen) attention here: worth it ({t})")
    if gain_varlen >= WORTH_IT_PERCENT:
        return (f"packing would save about {gain_varlen:.0f}% with per-sample (varlen) attention but only "
                f"{gain_dense:.0f}% with dense masked attention here: worth it only with per-sample (varlen) "
                f"attention ({t})")
    return (f"packing would save about {gain_varlen:.0f}% here (varlen {gain_varlen:.0f}%, dense "
            f"{gain_dense:.0f}%): not worth it ({t})")


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


# ------------------------------------------------------------------------------------------------ measurement
def _measure_length(trainer, length: int, steps: int, warmup: int) -> dict:
    """Warm-up then `steps` timed forward + backward passes of a synthetic `length`-token sample on the one card.
    Raises the out-of-memory error unchanged (measure_lengths handles it)."""
    from rulzllm.model.memory import synthetic_step

    dev = trainer.device
    cuda = dev.type == "cuda"
    for _ in range(max(warmup, 0)):
        synthetic_step(trainer.model, trainer.mem, length)
    if cuda:
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    times, loss = [], None
    for _ in range(max(steps, 1)):
        if cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        loss = synthetic_step(trainer.model, trainer.mem, length)
        if cuda:
            torch.cuda.synchronize(dev)
        times.append(time.perf_counter() - t0)
    seconds = _median(times)
    return {"length": int(length), "status": "ok", "seconds": seconds, "seconds_all": times,
            "tokens_per_s": length / seconds if seconds > 0 else None,
            "peak_gb": T._gb(torch.cuda.max_memory_allocated(dev)) if cuda else None,
            "peak_reserved_gb": T._gb(torch.cuda.max_memory_reserved(dev)) if cuda else None,
            "kept_blocks": trainer.card_kept(0), "loss": loss, "error": None}


def measure_lengths(trainer, lengths: list[int], steps: int, warmup: int) -> list[dict]:
    """One point per length (ascending). Out of GPU memory: the kept layers halve and the length runs again (as a
    training step's retry does); with none left to give up the point is {status: oom, error} and the longer lengths
    are not tried."""
    points: list[dict] = []
    for length in sorted(lengths):
        while True:
            before = trainer._oom_counts()
            what = None
            try:
                points.append(_measure_length(trainer, length, steps, warmup))
                log.info("Bench: %d tokens: %.3f s, %s tokens/s, %s kept layers", length, points[-1]["seconds"],
                         round(points[-1]["tokens_per_s"] or 0), points[-1]["kept_blocks"])
                break
            except Exception as e:  # noqa: BLE001  (out of memory is an answer; the rest raised)
                if not T.is_oom(e):
                    raise
                what = T._first_line(e)
                known = trainer._ran_out(e, before)
            trainer._free_after_oom()
            shrunk, _stuck = trainer._shrink_after_oom(known)
            if shrunk:
                log.warning("Bench: out of GPU memory at %d tokens (%s): again with %s", length, what,
                            trainer._kept_text(shrunk))
                continue
            points.append({"length": int(length), "status": "oom", "seconds": None, "seconds_all": [],
                           "tokens_per_s": None, "peak_gb": None, "peak_reserved_gb": None,
                           "kept_blocks": trainer.card_kept(0), "loss": None, "error": what})
            log.warning("Bench: out of GPU memory at %d tokens with every layer checkpointed: longer lengths skipped",
                        length)
            return points
    return points


def build_for_analysis(cfg, *, src=None):
    """The config's data (tokenizer only). bench() builds it before the model loads: a wrong path or data with nothing
    to train is an error at once, not after the lengths were timed."""
    build = T.build_data(cfg, None, write=False, src=src)
    if not build.train:
        raise T.TrainError("no training samples: every sample was refused or held out, nothing to analyse")
    return build


def analyse_data(cfg, fit: dict, build) -> dict:
    """The data side: the training samples' lengths and what packing would do, from `fit`."""
    from rulzllm.data.report import histogram, length_stats

    lengths = [len(s.input_ids) for s in build.train]
    row = int(cfg.data.max_tokens)
    out = packing_gain(lengths, fit, row)
    out.update(lengths=length_stats(lengths), histogram=histogram(lengths, row),
               held_out_samples=len(build.held_out), cache=build.report.get("cache"))
    return out


def bench(cfg, lengths=DEFAULT_LENGTHS, *, steps: int = 3, warmup: int = 1, with_data: bool = False,
          device: str | torch.device | None = None, dtype: torch.dtype | None = None, min_dim: int | None = None,
          devices: list | None = None) -> dict:
    """The whole measurement (module docstring); returns the JSON dict. The model loads on ONE card whatever
    gpus.mode says (the first card of gpus.devices, or `device` = --device; `devices` replaces them, for tests: the
    first is used). Nothing is written anywhere; every random generator is put back as it was. Errors other than out
    of memory are raised."""
    cfg = dataclasses.replace(cfg, gpus=dataclasses.replace(cfg.gpus, mode="one", devices=list(cfg.gpus.devices[:1])
                                                            or [0]))
    devs = T.resolve_devices(cfg, device, [list(devices)[0]] if devices else None)
    dev = devs[0]
    cuda = dev.type == "cuda"
    dtype = dtype or (torch.bfloat16 if cuda else torch.float32)
    lengths = sorted({int(n) for n in lengths})
    out = {"ok": True, "name": cfg.name, "model": cfg.model.path, "device": str(dev), "card": None, "mode": "one",
           "base_format": cfg.model.base_format, "kept_source": None, "kept_blocks": None,
           "max_tokens": int(cfg.data.max_tokens), "steps": int(steps), "warmup": int(warmup), "lengths": lengths,
           "points": [], "fit": None, "overhead": {}, "data": None, "recommendation": recommendation(None),
           "seconds": None, "note": NOTE, "warnings": []}
    if cuda:
        out["card"] = torch.cuda.get_device_name(dev)
    rng = ckptio.rng_state()
    t_start = time.perf_counter()
    trainer = None
    try:
        model_cfg, src = T.resolve_model(cfg.model)
        data = build_for_analysis(cfg, src=src) if with_data else None
        trainer = T.Trainer(cfg, Path(cfg.output_dir or "."), status=T._QuietStatus(), devices=[dev], dtype=dtype,
                            min_dim=min_dim, base={"skipped": "bench"}, model_cfg=model_cfg, source=src)
        trainer.total = 1  # (no data plan: only the schedule's length, never stepped)
        trainer.load_model()
        trainer.calibrate_kept()
        out.update(kept_source=trainer.kept_source)
        out["points"] = measure_lengths(trainer, lengths, steps, warmup)
        out["kept_blocks"] = trainer.card_kept(0)
    finally:
        if trainer is not None:
            trainer.release_model()
        T.free_cuda()
        ckptio.set_rng_state(rng)
    good = [(p["length"], p["seconds"]) for p in out["points"] if p["status"] == "ok"]
    kept = {p["kept_blocks"] for p in out["points"] if p["status"] == "ok"}
    if len(kept) > 1:
        out["warnings"].append(f"the kept-layer count changed between lengths ({sorted(kept)}): the longer lengths are "
                               f"slower for that too, which the fit reads as growth with length")
    if any(p["status"] == "oom" for p in out["points"]):
        out["warnings"].append("out of GPU memory at the longest length(s): they are not in the fit")
    if len(good) >= 2:
        fit = fit_cost(good)
        fit["max_measured"] = max(n for n, _ in good)
        out["fit"] = fit
        if fit["terms"] != "a+b+c":
            out["warnings"].append(f"fit uses {fit['terms']} only (the other terms came out negative or there are too few lengths)")
        for p in out["points"]:
            if p["status"] == "ok":
                p["overhead_share"] = overhead_share(fit, p["length"])
                out["overhead"][str(p["length"])] = p["overhead_share"]
        if data is not None:
            out["data"] = analyse_data(cfg, fit, data)
            out["recommendation"] = recommendation(out["data"]["gain_percent_varlen"],
                                                      out["data"]["gain_percent_dense"])
            if out["data"]["outside_measured"]:
                out["warnings"].append(f"{out['data']['outside_measured']} sample(s) or rows are longer than the "
                                       f"longest measured length ({fit['max_measured']}): extrapolated")
    else:
        out["warnings"].append("fewer than two lengths measured: no fit, no packing figure")
    out["seconds"] = round(time.perf_counter() - t_start, 1)
    return out


# ------------------------------------------------------------------------------------------------ output
def table(res: dict) -> str:
    """The short text table printed after the JSON."""
    lines = [f"{res['name']}: {res['model']} on {res['card'] or res['device']} ({res['base_format']}, "
             f"{res['steps']} timed pass(es) after {res['warmup']} warm-up)", "",
             f"{'tokens':>8} {'seconds':>9} {'tokens/s':>9} {'peak GB':>8} {'kept':>5} {'fixed share':>12}"]
    for p in res["points"]:
        if p["status"] != "ok":
            lines.append(f"{p['length']:>8} {'out of GPU memory':>40}")
            continue
        share = p.get("overhead_share")
        peak = "-" if p["peak_gb"] is None else f"{p['peak_gb']:.2f}"
        lines.append(f"{p['length']:>8} {p['seconds']:>9.3f} {p['tokens_per_s']:>9.0f} "
                     f"{peak:>8} {p['kept_blocks']:>5} "
                     f"{('%.1f%%' % (share * 100)) if share is not None else '-':>12}")
    f = res["fit"]
    if f:
        lines += ["", f"fit ({f['terms']}): seconds = {f['a']:.4g} + {f['b']:.4g} * tokens + {f['c']:.4g} * tokens^2 "
                      f"(worst point off by {f['max_rel_error'] * 100:.1f}%)"]
    d = res["data"]
    if d:
        lines += ["", f"data: {d['samples']} training samples, {d['tokens']} tokens, rows of {d['row_tokens']}: "
                      f"{d['rows']} rows ({d['fill_percent']:.0f}% full)",
                  f"one epoch: {d['seconds_now']:.0f} s as trained now, {d['seconds_packed_varlen']:.0f} s packed with "
                  f"per-sample (varlen) attention ({d['gain_percent_varlen']:.0f}%), "
                  f"{d['seconds_packed_dense']:.0f} s packed dense ({d['gain_percent_dense']:.0f}%)"]
    lines += ["", res["recommendation"]]
    lines += [f"warning: {w}" for w in res["warnings"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rulzllm.bench_lengths", description=(__doc__ or "").splitlines()[0])
    ap.add_argument("config", type=Path, help="run config (YAML)")
    ap.add_argument("--lengths", default=",".join(str(n) for n in DEFAULT_LENGTHS),
                    help="sample lengths in tokens, comma separated (2k = 2048)")
    ap.add_argument("--steps", type=int, default=3, help="timed forward + backward passes per length")
    ap.add_argument("--warmup", type=int, default=1, help="untimed passes per length before the timed ones")
    ap.add_argument("--data", action="store_true", help="also analyse the config's data: length histogram and what "
                                                        "packing would gain")
    ap.add_argument("--out", type=Path, default=None, help="write the JSON to this file too")
    ap.add_argument("--device", default=None, help="the card, cuda:N (default gpus.devices[0]; the CPU without CUDA)")
    a = ap.parse_args(argv)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        cfg = rcfg.load(a.config)
        res = bench(cfg, parse_lengths(a.lengths), steps=a.steps, warmup=a.warmup, with_data=a.data, device=a.device)
    except KeyboardInterrupt:
        print("bench: interrupted", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001  (an answer either way: the message, and the traceback for the unexpected)
        known = isinstance(e, T._known_errors() + (OSError, ValueError))
        if not known:
            log.error("%s: %s", type(e).__name__, e, exc_info=True)
        msg = str(e) if known and str(e) else f"{type(e).__name__}: {e}"
        print(f"bench failed: {msg}", file=sys.stderr)
        try:
            T._write_json(a.out, {"ok": False, "error": msg})
        except OSError:
            pass
        return 1
    if hasattr(sys.stdout, "reconfigure"):  # redirected on Windows it is the code page, which a model path may not fit
        sys.stdout.reconfigure(errors="backslashreplace")
    print(json.dumps(res))
    print(table(res), flush=True)
    try:  # after the print: a path that cannot be written must not cost the measurement
        T._write_json(a.out, res)
    except OSError as e:
        print(f"bench: could not write {a.out}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
