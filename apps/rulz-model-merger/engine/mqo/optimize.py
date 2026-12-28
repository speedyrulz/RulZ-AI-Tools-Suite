"""Pure-Python port of the dashboard's ``vram_target`` mix optimizer.

Headless machines can make a recipe from a report.json with the same result
as the dashboard (no pins). Behaviour follows dashboard/index.html
(scoreCandidates, getInitialUnpinnedFormat, computeAssignments,
computeEstimates, normalizeReport) including JS number semantics.
No torch, no third-party imports.

Two rules from docs/CONTRACTS.md ("Optimizer rules") are mirrored from the dashboard:

* The error score (``metric``): "layer" uses ``error[fmt].rel_mse``, "model" uses ``error[fmt].model_mse``,
  "auto" (default) means "model" when any layer has a model_mse, else "layer". Under "model" a layer is only
  moved to w6a8 or nvfp4 when that format and the starting format have a model_mse (bf16 needs none: it is 0);
  else it keeps its starting format. An explicit "model" on a report with no model_mse at all therefore
  moves nothing.
* Made-up inputs: a layer whose ``error_source`` is "synthetic" is never moved to w6a8 or nvfp4 unless
  ``allow_synthetic_nvfp4`` is true.

A layer can move to two smaller formats, w6a8 and nvfp4. Its path is one step (start to one of them) or two
(start to w6a8, later w6a8 to nvfp4, only when both are on the lower convex hull of cost against bytes saved).
w6a8 is only used where the report measured it (bytes and the active score). When a path uses w6a8, the search
also runs without it and the better mix is kept, so w6a8 never makes a mix worse than nvfp4 alone would.

A report made before 0.4.1 can list nvfp4 as allowed for a layer whose width ComfyUI reads to recognise the model.
It is taken out when the report is read (:mod:`mqo.width_layers`), as the dashboard's normalizeReport does.
"""

from __future__ import annotations

import functools
import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from .width_layers import loadable_formats

KNOWN_FORMATS = ("bf16", "int8_convrot", "w6a8", "nvfp4")
#: The formats the optimizer moves layers to, the larger first (the order of a layer's two steps).
_TARGETS = ("w6a8", "nvfp4")

__all__ = ["make_recipe", "assign", "estimate"]


def _is_num(x: Any) -> bool:
    """JS: typeof x === 'number' && isFinite(x)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _to_fixed(x: float, digits: int) -> float:
    """Number(x.toFixed(digits)): round half away from zero on the exact value."""
    q = Decimal(1).scaleb(-digits)
    return float(Decimal(x).quantize(q, rounding=ROUND_HALF_UP))


def _js_round(x: float) -> int:
    """Math.round: round half toward +infinity."""
    return int(math.floor(x + 0.5))


def _get(d: Any, key: str) -> Any:
    return d.get(key) if isinstance(d, dict) else None


def _norm_layers(report: Any) -> list[dict]:
    """Validated, normalised view of report['layers'] (the report is not mutated)."""
    layers = _get(report, "layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("report has no layers")
    out: list[dict] = []
    seen: set[str] = set()
    for i, l in enumerate(layers):
        name = _get(l, "name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"layer #{i + 1} has no name")
        if name in seen:
            raise ValueError(f"duplicate layer name {name!r}")
        seen.add(name)
        raw_allowed = l.get("allowed")
        if not isinstance(raw_allowed, list):
            raise ValueError(f"layer {name!r} has no allowed list")
        allowed: list[str] = []
        for a in raw_allowed:
            if isinstance(a, str) and a in KNOWN_FORMATS and a not in allowed:
                allowed.append(a)
        if not allowed:
            raise ValueError(f"layer {name!r} allows no known format")
        calls = l.get("calls_per_step")
        out.append({
            "name": name,
            "allowed": loadable_formats(name, allowed),
            "bytes": l.get("bytes") if isinstance(l.get("bytes"), dict) else {},
            "error": l.get("error") if isinstance(l.get("error"), dict) else {},
            "synthetic": l.get("error_source") == "synthetic",
            "time_ms": l.get("time_ms") if isinstance(l.get("time_ms"), dict) else None,
            "calls": float(calls) if _is_num(calls) else 1.0,
        })
    return out


_METRICS = ("auto", "layer", "model")


def _field(metric: str) -> str:
    return "model_mse" if metric == "model" else "rel_mse"


def _err(layer: dict, fmt: str, metric: str = "layer") -> float:
    """One score of one format (a missing value counts as 0; bf16 is 0)."""
    if fmt == "bf16":
        return 0.0
    e = layer["error"].get(fmt)
    field = _field(metric)
    if isinstance(e, dict) and _is_num(e.get(field)):
        return float(e[field])
    return 0.0


def _has_score(layer: dict, fmt: str, metric: str) -> bool:
    if fmt == "bf16":
        return True
    e = layer["error"].get(fmt)
    return isinstance(e, dict) and _is_num(e.get(_field(metric)))


def _resolve_metric(layers: list[dict], metric: Any) -> str:
    """"layer" or "model": 'auto' is "model" when any layer has a model_mse (dashboard resolveMetric)."""
    if metric is None:
        metric = "auto"
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {', '.join(_METRICS)}, not {metric!r}")
    if metric != "auto":
        return metric
    for l in layers:
        for e in l["error"].values():
            if isinstance(e, dict) and _is_num(e.get("model_mse")):
                return "model"
    return "layer"


def _check_allow(allow_synthetic_nvfp4: Any) -> bool:
    if not isinstance(allow_synthetic_nvfp4, bool):
        raise ValueError("allow_synthetic_nvfp4 must be true or false")
    return allow_synthetic_nvfp4


def _bytes(layer: dict, fmt: str) -> float:
    b = layer["bytes"].get(fmt)
    return float(b) if _is_num(b) else 0.0


def _start_format(layer: dict) -> str:
    allowed = layer["allowed"]
    if "int8_convrot" in allowed:
        return "int8_convrot"
    if "bf16" in allowed:
        return "bf16"
    return allowed[0]


def _non_quant(report: dict) -> float:
    v = report.get("non_quantizable_bytes")
    # JS: `x || 0` (NaN/0/null -> 0); non-numeric junk is treated as 0 here.
    return float(v) if _is_num(v) else 0.0


def _cmp(d: float) -> int:
    if d != d:  # NaN comparator result counts as 0 in JS
        return 0
    return -1 if d < 0 else (1 if d > 0 else 0)


def _validate_target(target_bytes: Any) -> float:
    if not _is_num(target_bytes) or target_bytes <= 0:
        raise ValueError("target_bytes must be a positive number")
    return float(target_bytes)


def _path(c: dict) -> list[str]:
    """The formats one layer goes through, in order (one or two of its targets)."""
    fmts = list(c["saved"])
    if len(fmts) == 1:
        return fmts
    a, b = fmts
    saved, cost = c["saved"], c["cost"]
    if saved[a] >= saved[b]:  # w6a8 is not larger than nvfp4 here: only the cheaper one (tie: nvfp4)
        return [a] if cost[a] < cost[b] else [b]
    s1 = cost[a] / saved[a]
    s2 = (cost[b] - cost[a]) / (_bytes(c["layer"], a) - _bytes(c["layer"], b))
    return [a, b] if s1 < s2 else [b]


def _steps(cands: list[dict], paths: list[list[str]]) -> list[dict]:
    """The paths as steps, in (layer order, step order)."""
    out: list[dict] = []
    for c, path in zip(cands, paths):
        prev = None
        for f in path:
            if prev is None:
                saved, cost = c["saved"][f], c["cost"][f]
            else:
                saved = _bytes(c["layer"], prev["to"]) - _bytes(c["layer"], f)
                cost = c["cost"][f] - c["cost"][prev["to"]]
            step = {"cand": c, "to": f, "saved": saved, "cost": cost, "score": cost / saved,
                    "before": prev, "after": None, "taken": False, "pos": 0}
            if prev is not None:
                prev["after"] = step
            out.append(step)
            prev = step
    return out


def _search(cands: list[dict], steps: list[dict], current: float, target: float,
            weight: float) -> tuple[dict, float, float]:
    """Takes the best-ranked steps until the size fits.

    Returns (format per moved layer, size in bytes, J = the summed cost of those formats).
    """
    if weight == 0:
        steps.sort(key=lambda s: s["score"])
    else:
        def order(a: dict, b: dict) -> int:
            if (a["cost"] <= 0) != (b["cost"] <= 0):
                return -1 if a["cost"] <= 0 else 1
            return _cmp(a["cost"] - b["cost"]) if a["cost"] <= 0 else _cmp(a["score"] - b["score"])
        steps.sort(key=functools.cmp_to_key(order))
    for i, s in enumerate(steps):
        s["pos"] = i

    # Always the first step in the list that is not taken and whose earlier step is. A second step can rank ahead
    # of its first one; it is then taken right after it.
    for s in steps:
        if current <= target:
            break
        if s["before"] is not None and not s["before"]["taken"]:
            continue
        s["taken"] = True
        current -= s["saved"]
        n = s["after"]
        if n is not None and n["pos"] < s["pos"] and current > target:
            n["taken"] = True
            current -= n["saved"]

    if weight > 0:
        # Give back, the most costly first, each layer's last step while the size still fits. Giving back a second
        # step makes the first one the layer's last, so it joins the queue. A step that does not fit never will
        # (the size only grows).
        def key(s: dict) -> tuple:
            return (-s["cost"], s["pos"])

        queue = sorted((s for s in steps if s["taken"] and s["cost"] > 0
                        and not (s["after"] is not None and s["after"]["taken"])), key=key)
        i = 0
        while i < len(queue):
            s = queue[i]
            i += 1
            if not current + s["saved"] <= target:
                continue
            s["taken"] = False
            current += s["saved"]
            p = s["before"]
            if p is not None and p["cost"] > 0:
                j = i
                while j < len(queue) and key(queue[j]) < key(p):
                    j += 1
                queue.insert(j, p)

    moved: dict[str, str] = {}
    for s in steps:
        if s["taken"] and not (s["after"] is not None and s["after"]["taken"]):
            moved[s["cand"]["layer"]["name"]] = s["to"]
    total = 0.0
    for c in cands:
        name = c["layer"]["name"]
        if name in moved:
            total += c["cost"][moved[name]]
    return moved, current, total


def _assign(report: dict, target_bytes: float, speed_weight: Any, metric: Any = "auto",
            allow_synthetic_nvfp4: Any = False) -> tuple[dict, float, str]:
    layers = _norm_layers(report)
    target = _validate_target(target_bytes)
    used = _resolve_metric(layers, metric)
    allow_synth = _check_allow(allow_synthetic_nvfp4)

    assignments: dict[str, str] = {}
    current = _non_quant(report)
    cands: list[dict] = []
    for l in layers:
        start = _start_format(l)
        assignments[l["name"]] = start
        start_bytes = _bytes(l, start)
        current += start_bytes
        fmts = [f for f in _TARGETS
                if f != start and f in l["allowed"] and start_bytes - _bytes(l, f) > 0
                # w6a8 needs real measurements: a missing size or score would make it look free
                and (f != "w6a8" or (_is_num(l["bytes"].get(f)) and _has_score(l, f, used)))]
        if not fmts or (l["synthetic"] and not allow_synth):
            continue
        if used == "model":
            fmts = [f for f in fmts if _has_score(l, f, used) and _has_score(l, start, used)]
            if not fmts:
                continue
        cands.append({"layer": l, "start": start,
                      "saved": {f: start_bytes - _bytes(l, f) for f in fmts},
                      "err": {f: max(0.0, _err(l, f, used) - _err(l, start, used)) for f in fmts}})

    # scoreCandidates
    tot_err = tot_time = 0.0
    missing = 0
    for c in cands:
        tot_err += max(c["err"].values())
        t = c["layer"]["time_ms"]
        if t is None or not _is_num(t.get(c["start"])) or not all(_is_num(t.get(f)) for f in c["saved"]):
            missing += 1
            c["time_saved"] = {f: 0.0 for f in c["saved"]}
        else:
            c["time_saved"] = {f: c["layer"]["calls"] * (float(t[c["start"]]) - float(t[f])) for f in c["saved"]}
            tot_time += max(abs(v) for v in c["time_saved"].values())
    sw = max(0.0, min(0.9, float(speed_weight))) if _is_num(speed_weight) else 0.0
    weight = 0.0 if (missing or not tot_time) else sw
    for c in cands:
        if weight == 0:
            c["cost"] = dict(c["err"])
        else:
            c["cost"] = {f: (1 - weight) * (c["err"][f] / tot_err if tot_err else 0.0)
                         - weight * (c["time_saved"][f] / tot_time if tot_time else 0.0) for f in c["saved"]}

    paths = [_path(c) for c in cands]
    moved, size, cost = _search(cands, _steps(cands, paths), current, target, weight)
    if any("w6a8" in p for p in paths):
        # Keep w6a8 only if it beats the mix without it (the two-format search, same costs).
        plain = [c for c in cands if "nvfp4" in c["saved"]]
        moved2, size2, cost2 = _search(plain, _steps(plain, [["nvfp4"]] * len(plain)), current, target, weight)
        if size2 <= target and (size > target or cost2 <= cost):
            moved = moved2
    assignments.update(moved)

    return assignments, weight, used


def assign(report: dict, target_bytes: float, speed_weight: float = 0.25, *, metric: str = "auto",
           allow_synthetic_nvfp4: bool = False) -> dict:
    """Format per layer for a vram_target mix (dashboard computeAssignments, no pins).

    metric: "auto" (default), "layer" or "model", see the module docstring. A bad value is a ValueError.
    """
    return _assign(report, target_bytes, speed_weight, metric, allow_synthetic_nvfp4)[0]


def estimate(report: dict, assignments: dict) -> dict:
    """Mix totals (dashboard computeEstimates).

    Returns bytes (rounded int), bf16_bytes, sum_rel_mse and sum_model_mse (unrounded; a missing
    score counts as 0), step_ms (unrounded, or None), counts.
    """
    layers = _norm_layers(report)
    non_quant = _non_quant(report)
    mix = bf16 = non_quant
    sum_mse = 0.0
    sum_model = 0.0
    time_saved = 0.0
    has_timing = True
    counts = {"bf16": 0, "int8_convrot": 0, "nvfp4": 0}
    for l in layers:
        fmt = assignments.get(l["name"]) or l["allowed"][0]
        counts[fmt] = counts.get(fmt, 0) + 1
        mix += _bytes(l, fmt)
        bf16 += _bytes(l, "bf16")
        sum_mse += _err(l, fmt, "layer")
        sum_model += _err(l, fmt, "model")
        if has_timing:
            t = l["time_ms"]
            if t is not None and _is_num(t.get("bf16")) and _is_num(t.get(fmt)):
                time_saved += l["calls"] * (float(t["bf16"]) - float(t[fmt]))
            else:
                has_timing = False
    base = report.get("baseline_step_ms")
    has_base = _is_num(base) and base > 0
    step = float(base) - time_saved if has_timing and has_base else None
    return {
        "bytes": _js_round(mix),
        "bf16_bytes": _js_round(bf16),
        "sum_rel_mse": sum_mse,
        "sum_model_mse": sum_model,
        "step_ms": step if step is not None and step > 0 else None,
        "counts": counts,
    }


def make_recipe(report: dict, *, target_bytes: float, speed_weight: float = 0.25,
                output_name: str, report_sha256: str | None = None, metric: str = "auto",
                allow_synthetic_nvfp4: bool = False) -> dict:
    """A recipe.json dict (docs/CONTRACTS.md) matching what the dashboard writes.

    params.speed_weight is the weight actually used (0 when timing is missing),
    as in the dashboard. params.metric is the score actually used ("layer" or "model", ``metric``
    "auto" resolved) and params.allow_synthetic_nvfp4 the made-up-input switch; estimate.sum_model_mse is
    only written when the model score was used. Every layer is listed with its format.
    """
    assignments, weight, used = _assign(report, target_bytes, speed_weight, metric, allow_synthetic_nvfp4)
    est = estimate(report, assignments)
    model = report.get("model") if isinstance(report.get("model"), dict) else {}
    name = model.get("name")
    rmodel: dict[str, Any] = {"name": name if isinstance(name, str) else ""}
    if isinstance(model.get("sha256"), str) and model["sha256"]:
        rmodel["sha256"] = model["sha256"]
    tb = float(target_bytes)
    recipe: dict[str, Any] = {"schema": "mqo/1", "kind": "recipe"}
    if report_sha256:
        recipe["report_sha256"] = report_sha256
    recipe["model"] = rmodel
    recipe["mode"] = "vram_target"
    recipe["params"] = {"target_bytes": _js_round(tb), "speed_weight": _to_fixed(weight, 4), "metric": used,
                        "allow_synthetic_nvfp4": allow_synthetic_nvfp4}
    recipe["default_format"] = "bf16"
    recipe["layers"] = dict(assignments)
    recipe["output_name"] = output_name
    recipe["estimate"] = {
        "bytes": est["bytes"],
        "step_ms": _to_fixed(est["step_ms"], 1) if est["step_ms"] is not None else None,
        "sum_rel_mse": _to_fixed(est["sum_rel_mse"], 5),
    }
    if used == "model":
        recipe["estimate"]["sum_model_mse"] = _to_fixed(est["sum_model_mse"], 5)
    return recipe
