"""The model-output test (``measure.sensitivity``): how much each target changes the whole model.

During calibration, with the models still loaded, the first ``runs`` calibration (prompt, seed)
runs are sampled once more. At ``steps`` evenly spaced sampling steps (first and last included),
on the conditional pass only, the normal model call is the reference (the raw output of the
model's ``diffusion_model``); then, per target and format, the model is evaluated again on the
same inputs with only that target's Linear layers quantized: forward hooks replace each module's
output with ``formats.real_linear`` (ComfyUI's kernel, when the GPU has it) or
``formats.emulated_linear``. ``rel_l2 = ||out - ref|| / ||ref||`` per output part, averaged over
the parts. The sampler always continues with the normal output, and the torch RNG state is
restored after every extra evaluation. At each sampled step the reference call is also repeated
once with nothing quantized: its ``rel_l2`` is the ``noise_floor`` (run-to-run nondeterminism).

Targets (``granularity``): ``group`` = the layer's ``block`` plus the first module name after it
(``blocks.5.attn``, ``double_blocks.0.img_mlp``), ``linear`` = every layer alone, ``block`` =
every layer of a block together. A layer whose name does not start with ``<block>.`` is a target
of its own (for every granularity). A target is tested in a format when its layers allow it
(:func:`target_layers`; w6a8 takes the layers that do and leaves the others).

Results go to ``calibration/sensitivity.json``, rewritten after each sampled step and marked
``complete`` only at the end; ``measure`` merges a complete file into ``report.json`` with
:func:`merge_into_report`. See docs/CONTRACTS.md.

Nothing here imports torch at module level (the dry-run imports this module).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from .width_layers import NVFP4, W6A8, reads_width

GRANULARITIES = ("group", "linear", "block")
DEFAULT_STEPS = 4
DEFAULT_RUNS = 1
FILE_NAME = "sensitivity.json"
_KEYS = ("enabled", "granularity", "steps", "runs")
_MAX_ERROR_NOTES = 20
SAY_EVERY_S = 10  # a line about how far the test is, at most this often


# --- configuration --------------------------------------------------------------------------------
def _calibration_shape(job: dict) -> tuple[int, int]:
    """``(steps, runs)`` of the calibration, with the same defaults ``run_calibration`` uses."""
    cal = job.get("calibration") or {}
    prompts = list(cal.get("prompts") or ["a photo"])
    seeds = list(cal.get("seeds") or [1])
    return int(cal.get("steps") or 8), max(len(prompts), len(seeds))


def _measure_formats(job: dict) -> list[str]:
    """The quantized formats of ``measure.formats``, built exactly like ``run_measure``'s list."""
    from . import formats

    meas = job.get("measure") or {}
    out = []
    for f in (meas.get("formats") or [formats.INT8, formats.NVFP4]):
        if f in formats.QUANT_FORMATS and f not in out:
            out.append(f)
    return out


def _int_in(value, lo: int, hi: int, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"measure.sensitivity.{what} must be an integer, got {value!r}")
    if not lo <= value <= hi:
        raise ValueError(f"measure.sensitivity.{what} must be between {lo} and {hi}, got {value}")
    return value


def validate_config(job: dict) -> dict | None:
    """The normalized test settings, or ``None`` when the test is off.

    Returns ``{"enabled": True, "granularity", "steps", "runs", "formats"}``. Off: no
    ``measure.sensitivity``, ``null``, ``false``, or ``enabled: false``. A block without
    ``enabled`` is on. Defaults: ``granularity "group"``, ``steps min(4, calibration.steps)``,
    ``runs 1``. Raises ``ValueError`` for anything invalid (unknown key, bad granularity, steps
    outside 1..calibration.steps, runs outside 1..number of calibration runs, no quantized format).
    """
    raw = (job.get("measure") or {}).get("sensitivity")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"measure.sensitivity must be an object, got {raw!r}")
    unknown = sorted(k for k in raw if k not in _KEYS)
    if unknown:
        raise ValueError(f"measure.sensitivity has unknown key(s) {unknown}; allowed: {list(_KEYS)}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"measure.sensitivity.enabled must be true or false, got {enabled!r}")
    if not enabled:
        return None
    gran = raw.get("granularity", "group")
    if gran not in GRANULARITIES:
        raise ValueError(f"measure.sensitivity.granularity must be one of {list(GRANULARITIES)}, got {gran!r}")
    total, n_runs = _calibration_shape(job)
    if total < 1:
        raise ValueError(f"calibration.steps must be at least 1 for the model-output test, got {total}")
    steps = _int_in(raw.get("steps", min(DEFAULT_STEPS, total)), 1, total, "steps")
    runs = _int_in(raw.get("runs", DEFAULT_RUNS), 1, n_runs, "runs")
    fmts = _measure_formats(job)
    if not fmts:
        raise ValueError("the model-output test needs at least one quantized format in measure.formats")
    return {"enabled": True, "granularity": gran, "steps": steps, "runs": runs, "formats": fmts}


# --- targets and steps ----------------------------------------------------------------------------
def _block_of(layer: dict) -> str:
    block = layer.get("block")
    if block is None:
        from .inspect_model import block_of

        block = block_of(layer["name"])
    return block


def target_name(name: str, block: str, granularity: str) -> str:
    """The target a layer belongs to (see the module docstring)."""
    if granularity == "linear" or not block or not name.startswith(block + "."):
        return name
    if granularity == "block":
        return block
    return block + "." + name[len(block) + 1:].split(".")[0]


def targets_for(layers, granularity: str) -> dict[str, list[str]]:
    """``{target name: [layer names]}`` in the order the layers are given (model order).

    ``layers`` are inspect/report-style dicts with ``name`` and ``block``.
    """
    if granularity not in GRANULARITIES:
        raise ValueError(f"unknown granularity {granularity!r}")
    out: dict[str, list[str]] = {}
    for l in layers:
        out.setdefault(target_name(l["name"], _block_of(l), granularity), []).append(l["name"])
    return out


def target_layers(layers, targets: dict, fmts) -> dict[str, dict[str, list[str]]]:
    """Per target, ``{format: the layers to quantize}`` for the formats the target is tested in.

    A format is tested when every layer of the target allows it (layers without ``allowed`` allow all).
    A layer that nvfp4 is kept from only because ComfyUI reads its width (:mod:`mqo.width_layers`) does
    not hold the others back: the target is tested in nvfp4 with that layer left as it is, which is also
    how a mix can use the target.
    w6a8 has stricter shape rules than the others and a mix holds it on a layer with no w6a8 score, so
    one layer that does not allow it (for whatever reason) never holds the others back: the target is
    tested in w6a8 with the layers that do, and not at all in w6a8 when none does.
    """
    allowed = {l["name"]: l.get("allowed") for l in layers}
    out: dict[str, dict[str, list[str]]] = {}
    for t, names in targets.items():
        out[t] = {}
        for f in fmts:
            use = [n for n in names if allowed.get(n) is None or f in allowed[n]]
            if use and (f == W6A8 or all(n in use or (f == NVFP4 and reads_width(n)) for n in names)):
                out[t][f] = use
    return out


def target_formats(layers, targets: dict, fmts) -> dict[str, list[str]]:
    """Per target, the formats it is tested in (see :func:`target_layers`)."""
    return {t: list(by_fmt) for t, by_fmt in target_layers(layers, targets, fmts).items()}


def plan_count(job: dict, layers) -> dict | None:
    """What the test would cost, for the dry-run; ``None`` when it is off.

    ``{"targets", "formats", "steps", "runs", "evaluations"}``. ``evaluations`` counts only
    (target, format) pairs that are tested (:func:`target_layers`), times steps and runs, so it is at
    most ``targets * formats * steps * runs``. Raises ``ValueError`` like :func:`validate_config`.
    """
    cfg = validate_config(job)
    if cfg is None:
        return None
    layers = list(layers)
    targets = targets_for(layers, cfg["granularity"])
    pairs = sum(len(f) for f in target_formats(layers, targets, cfg["formats"]).values())
    return {"targets": len(targets), "formats": len(cfg["formats"]), "steps": cfg["steps"],
            "runs": cfg["runs"], "evaluations": pairs * cfg["steps"] * cfg["runs"]}


def settings_mismatch(sens: dict, cfg: dict) -> str | None:
    """How a ``sensitivity.json`` differs from the settings ``cfg`` (from ``validate_config``), or ``None``.

    A standalone ``measure`` after the job's test settings changed must not merge the old scores.
    """
    diff = []
    if sens.get("granularity") != cfg["granularity"]:
        diff.append(f"granularity {sens.get('granularity')!r}, the job {cfg['granularity']!r}")
    fmts = sens.get("formats")
    if not isinstance(fmts, list) or sorted(map(str, fmts)) != sorted(cfg["formats"]):
        diff.append(f"formats {fmts}, the job {list(cfg['formats'])}")
    total = sens.get("total_steps")
    ok_total = isinstance(total, int) and not isinstance(total, bool) and total >= 1
    if not ok_total or sens.get("steps") != select_steps(total, cfg["steps"]):
        diff.append(f"sampled steps {sens.get('steps')}, the job {cfg['steps']}")
    runs = sens.get("runs")
    if not isinstance(runs, list) or len(runs) != cfg["runs"]:
        diff.append(f"{len(runs) if isinstance(runs, list) else '?'} run(s), the job {cfg['runs']}")
    return "; ".join(diff) or None


def select_steps(total: int, n: int) -> list[int]:
    """``n`` step indices spread evenly over ``total`` steps, first and last included (1 = first)."""
    total = max(1, int(total))
    n = max(1, min(int(n), total))
    if n == 1 or total == 1:
        return [0]
    return sorted({round(i * (total - 1) / (n - 1)) for i in range(n)})


# --- output parts ---------------------------------------------------------------------------------
def output_parts(out) -> list:
    """The tensors of a model output (a tensor, a nested tensor, or lists/tuples of them)."""
    import torch

    if isinstance(out, torch.Tensor):
        if getattr(out, "is_nested", False):
            return list(out.unbind())
        return [out]
    if hasattr(out, "tensors"):
        return [t for x in out.tensors for t in output_parts(x)]
    if isinstance(out, (list, tuple)):
        return [t for x in out for t in output_parts(x)]
    raise TypeError(f"unexpected model output type {type(out).__name__}")


def split_parts(parts, latent_shapes) -> list:
    """One packed tensor is split back into its latents when ``latent_shapes`` describes more than
    one latent whose sizes add up to it (MiniMax H3's ``[video | audio]``); else ``parts`` as is."""
    parts = list(parts)
    if len(parts) != 1 or not latent_shapes or len(latent_shapes) < 2:
        return parts
    try:
        sizes = [math.prod(int(d) for d in list(s)[1:]) for s in latent_shapes]
    except Exception:
        return parts
    flat = parts[0].reshape(parts[0].shape[0], -1)
    if sum(sizes) != flat.shape[1]:
        return parts
    return list(flat.split(sizes, dim=1))


def part_names(n: int) -> list[str]:
    if n == 1:
        return ["output"]
    if n == 2:
        return ["video", "audio"]
    return [f"part{i}" for i in range(n)]


def rel_l2(out, ref) -> float:
    """``||out - ref|| / ||ref||`` in float32 (``ref`` is already float32)."""
    o = out.detach().float()
    return float((o - ref).norm() / ref.norm().clamp_min(1e-12))


# --- aggregation ----------------------------------------------------------------------------------
def _sig(v, digits: int = 6):
    """Round to significant digits (small scores must not collapse to 0); a non-finite value is None
    (NaN / Infinity are not valid JSON)."""
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    if v == 0.0:
        return 0.0
    return float(f"{v:.{digits}g}")


def _finite_rels(r) -> bool:
    try:
        return bool(r) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in r)
    except TypeError:
        return False


def aggregate(raw, steps, n_parts: int) -> dict | None:
    """Report fields of one (group, format) from its evaluations ``[[run, step, [rel per part]], ...]``.

    ``rel_l2``: root mean square over (step, run) of the per-evaluation mean over parts;
    ``by_step``: mean over runs per sampled step (``None`` for a step without an evaluation);
    ``by_part``: root mean square over (step, run) per part. Evaluations with a non-finite value
    are left out; ``None`` when none is left.
    """
    raw = [e for e in (raw or []) if isinstance(e, (list, tuple)) and len(e) == 3 and _finite_rels(e[2])]
    if not raw:
        return None
    vals = [sum(r) / len(r) for _, _, r in raw]
    out = {"rel_l2": _sig(math.sqrt(sum(v * v for v in vals) / len(vals)))}
    by_step = []
    for s in steps:
        vs = [sum(r) / len(r) for _, st, r in raw if st == s]
        by_step.append(_sig(sum(vs) / len(vs)) if vs else None)
    out["by_step"] = by_step
    by_part = []
    for p in range(n_parts):
        vs = [r[p] for _, _, r in raw if p < len(r)]
        by_part.append(_sig(math.sqrt(sum(v * v for v in vs) / len(vs))) if vs else None)
    out["by_part"] = by_part
    return out


def noise_floor(raw, steps) -> dict | None:
    """``{"rel_l2", "by_step"}`` of the unquantized repeat evaluations, or ``None`` when there are none."""
    agg = aggregate(raw, steps, 0)
    return None if agg is None else {"rel_l2": agg["rel_l2"], "by_step": agg["by_step"]}


# --- the test --------------------------------------------------------------------------------------
class ZeroEffect(RuntimeError):
    """Every target measured at the first sampled step changed the output by exactly 0 in every format:
    quantized weights are not used. (One target with 0 change is a valid score.)"""


class _Ticket:
    """One measured model call: holds the forward hook that reads the raw ``diffusion_model`` output."""

    def __init__(self, step: int):
        self.step = step
        self.cond_or_uncond = None
        self.output = None
        self._handle = None

    def arm(self, dm) -> None:
        def hook(module, args, output):
            if self.output is None:
                self.output = output_parts(output)

        self._handle = dm.register_forward_hook(hook)

    def disarm(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class SampledCalls:
    """The model calls of a test that re-evaluates the model: at ``cfg["steps"]`` sampled steps of each
    run, the conditional pass only. :class:`mqo.calibrate.Probe` calls :meth:`before` / :meth:`after`;
    a subclass measures in ``_measure_step``. Also used by :mod:`mqo.depth`.
    """

    def __init__(self, cfg: dict, total_steps: int):
        self.cfg = cfg
        self.total_cfg = int(total_steps)
        self.total = None
        self.steps = None
        self.notes: list[str] = []
        self.run_info: list[dict] = []
        self.run_index = -1
        self.error: BaseException | None = None
        self.calls = 0
        self._done: set = set()
        self._seen_t: list = []
        self._sig_cache = None

    # -- bookkeeping
    def note(self, msg: str) -> None:
        if msg not in self.notes:
            self.notes.append(msg)

    def begin_run(self, index: int, seed=None, prompt=None) -> None:
        self.run_index = index
        self.run_info.append({"seed": seed, "prompt": prompt})
        self.calls = 0
        self._done = set()
        self._seen_t = []
        self._sig_cache = None

    # -- step selection
    def _step_of(self, t, topts: dict):
        try:
            tv = float(t.flatten()[0])
        except Exception:
            return None
        sig = topts.get("sample_sigmas") if isinstance(topts, dict) else None
        total = None
        if sig is not None and len(sig) > 1:
            if self._sig_cache is None or self._sig_cache[0] is not sig:
                self._sig_cache = (sig, sig.detach().float().cpu().flatten())
            s = self._sig_cache[1]
            idx, total = int((s - tv).abs().argmin()), len(s) - 1
        else:
            if not self._seen_t or abs(self._seen_t[-1] - tv) > 1e-6:
                self._seen_t.append(tv)
            idx, total = len(self._seen_t) - 1, self.total_cfg
        if self.total is None:
            self.total = int(total)
            self.steps = select_steps(self.total, self.cfg["steps"])
            if sig is None:
                self.note("the sampler gave no sample_sigmas: steps were counted by distinct timesteps")
        elif total != self.total:
            self.note(f"runs had different step counts ({self.total} and {total}); the first run's steps are used")
        return idx

    def before(self, model, x, t, args, kwargs):
        """Called before the normal model call; returns a ticket when this call is measured."""
        self.calls += 1
        if self.error is not None:
            return None
        try:
            return self._before(model, x, t, args, kwargs)
        except BaseException as e:
            self.error = e
            raise

    def _before(self, model, x, t, args, kwargs):
        topts = kwargs.get("transformer_options")
        if topts is None and len(args) > 3 and isinstance(args[3], dict):
            topts = args[3]
        topts = topts or {}
        step = self._step_of(t, topts)
        if step is None or step not in self.steps or step in self._done:
            return None
        cou = topts.get("cond_or_uncond")
        if cou is not None and 0 not in list(cou):
            return None  # the unconditional pass
        self._done.add(step)
        ticket = _Ticket(step)
        ticket.cond_or_uncond = list(cou) if cou is not None else None
        import torch

        dm = getattr(model, "diffusion_model", None)
        if isinstance(dm, torch.nn.Module):
            ticket.arm(dm)
        return ticket

    def after(self, model, orig, x, t, args, kwargs, out, ticket) -> None:
        """Measure every target at this step; raises (and keeps the error) on a test-level failure."""
        try:
            self._measure_step(model, orig, x, t, args, kwargs, out, ticket)
        except BaseException as e:
            self.error = e
            raise

    def _cond_rows(self, parts, cou) -> list:
        """Only the conditional rows of a batched cond+uncond call.

        With ``cond_or_uncond`` of length n > 1, batch dim 0 of every part holds n equal chunks in
        that order; the chunks whose entry is 0 are kept. A part whose batch size is not divisible
        by n is kept whole (with a note).
        """
        if not cou or len(cou) < 2:
            return list(parts)
        import torch

        n = len(cou)
        keep = [i for i, c in enumerate(cou) if c == 0]
        out = []
        for p in parts:
            b = int(p.shape[0]) if p.dim() else 0
            if b == 0 or b % n:
                self.note(f"a batched call (cond_or_uncond {list(cou)}) had an output part with batch size {b}, "
                          "not divisible into its passes; the whole part was compared")
                out.append(p)
                continue
            c = b // n
            rows = [p.narrow(0, i * c, c) for i in keep]
            out.append(rows[0] if len(rows) == 1 else torch.cat(rows, dim=0))
        return out


class SensitivityTest(SampledCalls):
    """State of one model-output test; :class:`mqo.calibrate.Probe` calls :meth:`before` / :meth:`after`.

    ``layers`` are the layers calibration matched to modules (inspect dicts); ``total_steps`` is
    ``calibration.steps``, used when the sampler gives no ``sample_sigmas``.
    """

    def __init__(self, cfg: dict, layers, total_steps: int, cal_dir=None):
        super().__init__(cfg, total_steps)
        self.said = time.perf_counter()  # when the last line about how far it is was printed
        self.layers = list(layers)
        self.targets = targets_for(self.layers, cfg["granularity"])
        self.formats = list(cfg["formats"])
        self.target_layers = target_layers(self.layers, self.targets, self.formats)
        self.target_fmts = {t: list(by_fmt) for t, by_fmt in self.target_layers.items()}
        self.cal_dir = Path(cal_dir) if cal_dir is not None else None
        self.groups = {t: {"name": t, "layers": list(names), "raw": {f: [] for f in self.target_fmts[t]},
                           "not_called": 0, "errors": 0, "fired": set()} for t, names in self.targets.items()}
        self._error_notes = 0
        self.parts = None
        self.output_modes: set = set()
        self.real_kernel: dict = {}
        self.evaluations = 0
        self.quantize_s = 0.0
        self.eval_s = 0.0
        self.t0 = time.time()
        self.measured = 0  # sampled (step, run) pairs measured
        self.floor_raw: list = []  # [[run, step, [rel per part]]] of the unquantized repeat evaluations
        self.sf = None
        self.keys: set = set()
        self._modules = None
        skipped = [(t, f) for t in self.targets for f in self.formats if f not in self.target_fmts[t]]
        if skipped:
            w6 = " (for w6a8: no layer of the target allows it)" if any(f == W6A8 for _, f in skipped) else ""
            self.note(f"{len(skipped)} (target, format) pairs were skipped because a layer of the target does not "
                      f"allow the format{w6} (first: {skipped[0][0]} / {skipped[0][1]})")

    # -- bookkeeping
    def _error_note(self, msg: str) -> None:
        self._error_notes += 1
        if self._error_notes <= _MAX_ERROR_NOTES:
            self.note(msg)
        elif self._error_notes == _MAX_ERROR_NOTES + 1:
            self.note("more target errors were not listed")

    # -- measuring
    def _module_map(self, dm) -> dict:
        import torch

        from .calibrate import map_module_names

        if self._modules is not None and self._modules[0]() is dm:
            return self._modules[1]
        import weakref

        linear = {n: m for n, m in dm.named_modules()
                  if n and isinstance(m, torch.nn.Linear) and isinstance(getattr(m, "weight", None), torch.Tensor)}
        mapping, _ = map_module_names(linear.keys(), [l["name"] for l in self.layers])
        found = {fname: linear[mn] for mn, fname in mapping.items()}
        self._modules = (weakref.ref(dm), found)
        return found

    def _measure_step(self, model, orig, x, t, args, kwargs, out, ticket) -> None:
        import torch

        from . import formats

        latent_shapes = kwargs.get("latent_shapes")
        if latent_shapes is None:
            latent_shapes = getattr(model, "latent_shapes", None)
        if ticket.output is not None:
            mode, ref_raw = "diffusion_model", ticket.output
        else:
            mode, ref_raw = "apply_model", output_parts(out)
            self.note("the raw diffusion_model output could not be read; the apply_model output (the denoised "
                      "prediction) was used as the reference")
        self.output_modes.add(mode)
        cou = ticket.cond_or_uncond
        with torch.inference_mode():
            ref = [p.detach().to(torch.float32, copy=True)
                   for p in self._cond_rows(split_parts(ref_raw, latent_shapes), cou)]
        del ref_raw
        if self.parts is None:
            self.parts = part_names(len(ref))
        elif len(self.parts) != len(ref):
            raise RuntimeError(f"the model output had {len(self.parts)} part(s) at one step and {len(ref)} at another")
        device = x.device
        for f in self.formats:
            self.real_kernel.setdefault(f, bool(x.is_cuda and formats.real_supported(f, device)))
        dm = getattr(model, "diffusion_model", None)
        modules = self._module_map(dm) if isinstance(dm, torch.nn.Module) else {}
        step = ticket.step
        # the noise floor: the reference call repeated with nothing quantized (run-to-run nondeterminism)
        try:
            _, parts = self._evaluate(model, orig, x, t, args, kwargs, dm, [], [], {}, {}, None, mode)
            parts = self._cond_rows(split_parts(parts, latent_shapes), cou)
            if len(parts) != len(ref):
                raise RuntimeError(f"the repeat had {len(parts)} part(s), the reference {len(ref)}")
            rel = [rel_l2(a, b) for a, b in zip(parts, ref)]
            del parts
            if not _finite_rels(rel):
                raise ValueError(f"non-finite rel_l2 {rel}")
            self.floor_raw.append([self.run_index, step, [_sig(r, 8) for r in rel]])
        except Exception as e:
            self.note(f"the noise floor could not be measured at step {step}: {type(e).__name__}: {str(e)[:300]}")
        first_step = self.measured == 0
        per_step = sum(len(f) for f in self.target_fmts.values())
        begun = self.measured * per_step
        first_rels: list = []  # every fired evaluation of the first measured step
        for name, layer_names in self.targets.items():
            fmts = self.target_fmts[name]
            if not fmts:
                continue
            if time.perf_counter() - self.said >= SAY_EVERY_S:
                self.said = time.perf_counter()
                print(f"[mqo] step: testing {begun}/{max(begun, per_step * self.cfg['steps'] * self.cfg['runs'])} evaluations",
                      flush=True)
            begun += len(fmts)
            group = self.groups[name]
            weights = None
            try:
                mods = {n: modules.get(n) for n in layer_names}
                if any(m is None for m in mods.values()):
                    raise RuntimeError("its layers were not found among the model's Linear modules")
                tq = time.perf_counter()
                weights = {}
                for n in layer_names:
                    w = self.sf.get_tensor(n + ".weight")
                    b = self.sf.get_tensor(n + ".bias").to(device=device, dtype=torch.float32) \
                        if (n + ".bias") in self.keys else None
                    weights[n] = (w, b)
                self.quantize_s += time.perf_counter() - tq
                for fmt in fmts:
                    tq = time.perf_counter()
                    use = self.target_layers[name][fmt]
                    qws = {n: formats.quantize_weight(weights[n][0], fmt, device).to(device) for n in use}
                    self.quantize_s += time.perf_counter() - tq
                    te = time.perf_counter()
                    try:
                        fired, parts = self._evaluate(model, orig, x, t, args, kwargs, dm, [mods[n] for n in use],
                                                      use, qws, weights, fmt, mode)
                        self.evaluations += 1
                        if not any(fired.values()):
                            if fmt == W6A8 and len(use) < len(layer_names):
                                continue  # only some layers were in this run: the other formats may run the rest
                            # no hook ran: the other formats would not run them either at this step
                            group["not_called"] += 1
                            break
                        group["fired"].update(n for n, c in fired.items() if c)
                        parts = self._cond_rows(split_parts(parts, latent_shapes), cou)
                        if len(parts) != len(ref):
                            raise RuntimeError(f"the quantized output had {len(parts)} part(s), the reference {len(ref)}")
                        rel = [rel_l2(a, b) for a, b in zip(parts, ref)]
                        del parts
                    finally:
                        self.eval_s += time.perf_counter() - te
                        del qws
                    if not _finite_rels(rel):
                        group["errors"] += 1
                        self._error_note(f"target {name} ({fmt}) gave a non-finite rel_l2 {rel} at step {step}; "
                                         "the value was not recorded")
                        continue
                    if first_step:
                        first_rels.extend(rel)
                    group["raw"][fmt].append([self.run_index, step, [_sig(r, 8) for r in rel]])
            except Exception as e:
                group["errors"] += 1
                self._error_note(f"target {name} failed at step {step}: {type(e).__name__}: {str(e)[:300]}")
            finally:
                del weights
        if first_step and first_rels and all(r == 0.0 for r in first_rels):
            raise ZeroEffect(
                "every target measured at the first sampled step changed the model output by exactly 0 in every "
                "format: the quantized weights are not being used (is the model compiled, or are its Linear calls "
                "fused past the module hooks?)")
        self.measured += 1
        self.write(complete=False)

    def _evaluate(self, model, orig, x, t, args, kwargs, dm, mods, layer_names, qws, weights, fmt, mode):
        """Call the model with the target's modules quantized; ``({layer: hook calls}, output parts)``.

        With no modules it is the reference call repeated (the noise floor). The global torch RNG
        (and the CUDA one of the input's device) is restored afterwards, so a model that draws
        random numbers gives the rest of the sampling run the same values as without the test.
        """
        import torch

        fired = {n: [0] for n in layer_names}
        cap = {"out": None}
        handles = []
        forced = []

        def capture(module, a, output):
            if cap["out"] is None:
                cap["out"] = output_parts(output)

        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(x.device) if getattr(x, "is_cuda", False) else None
        try:
            for mod, n in zip(mods, layer_names):
                handles.append(mod.register_forward_hook(_replace_hook(qws[n], weights[n][1], fmt, fired[n]),
                                                         with_kwargs=True))
                forced.append((mod, "comfy_force_forward" in mod.__dict__, mod.__dict__.get("comfy_force_forward")))
                mod.comfy_force_forward = True  # ComfyUI's fused paths would skip the module (and the hook)
            if mode == "diffusion_model":
                handles.append(dm.register_forward_hook(capture))
            out = orig(model, x, t, *args, **kwargs)
        finally:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, x.device)
            for h in handles:
                h.remove()
            for mod, had, value in reversed(forced):
                if had:
                    mod.comfy_force_forward = value
                else:
                    try:
                        del mod.comfy_force_forward
                    except AttributeError:
                        pass
        counts = {n: c[0] for n, c in fired.items()}
        if mode == "apply_model":
            parts = output_parts(out)
        else:
            parts = cap["out"]
            if parts is None and any(counts.values()):
                raise RuntimeError("the diffusion_model output was not seen in this evaluation")
        del out
        return counts, (parts or [])

    # -- results
    def group_entries(self, *, final: bool, with_raw: bool) -> list[dict]:
        steps = self.steps or []
        n_parts = len(self.parts or [])
        out = []
        for name, g in self.groups.items():
            measured = any(g["raw"][f] for f in g["raw"])
            if measured:
                status = "measured"
            elif g["errors"] or not self.target_fmts[name]:
                status = "failed"
            elif g["not_called"]:
                status = "not_called"
            else:
                status = "not_called" if final else "pending"
            e = {"name": name, "layers": g["layers"], "status": status}
            if measured:
                tested = {n for use in self.target_layers[name].values() for n in use}
                unfired = [n for n in g["layers"] if n in tested and n not in g["fired"]]
                if unfired:
                    # their modules never ran during the evaluations: the score is the other layers' only
                    e["not_called_layers"] = unfired
                for f in self.formats:
                    agg = aggregate(g["raw"].get(f), steps, n_parts)
                    if agg is not None:
                        e[f] = agg
            if with_raw:
                e["raw"] = {f: v for f, v in g["raw"].items() if v}
            out.append(e)
        return out

    def summary(self, *, final: bool = True, with_raw: bool = False) -> dict:
        if "apply_model" in self.output_modes:
            output = "apply_model"
        else:
            output = "diffusion_model"
        groups = self.group_entries(final=final, with_raw=with_raw)
        partial = [g for g in groups if g.get("not_called_layers")]
        if partial:
            self.note(f"{len(partial)} measured target(s) have layers whose modules never ran during the test "
                      f"(first: {partial[0]['not_called_layers'][0]} in {partial[0]['name']}); those layers get "
                      "model_status not_called and no model score")
        return {
            "granularity": self.cfg["granularity"], "formats": list(self.formats),
            "steps": list(self.steps or []), "total_steps": self.total,
            "runs": list(self.run_info), "parts": list(self.parts or []), "output": output,
            "real_kernel": dict(self.real_kernel), "evaluations": self.evaluations,
            "duration_s": round(time.time() - self.t0, 1),
            "quantize_s": round(self.quantize_s, 2), "eval_s": round(self.eval_s, 2),
            "noise_floor": noise_floor(self.floor_raw, list(self.steps or [])),
            "groups": groups,
            "notes": list(self.notes),
        }

    def write(self, *, complete: bool) -> None:
        if self.cal_dir is None:
            return
        from . import SCHEMA
        from .inspect_model import write_json

        doc = {"schema": SCHEMA, "kind": "sensitivity", "complete": bool(complete)}
        doc.update(self.summary(final=complete, with_raw=True))
        write_json(self.cal_dir / FILE_NAME, doc)


def _replace_hook(qw, bias, fmt: str, fired: list):
    """A forward hook that replaces a Linear module's output with the quantized layer's output."""
    import torch

    from . import formats

    cache: dict = {}
    in_features = int(qw.shape[1])

    def hook(module, args, kwargs, output):
        x = args[0] if args else kwargs.get("input", next(iter(kwargs.values()), None))
        if not isinstance(x, torch.Tensor) or not isinstance(output, torch.Tensor) or x.shape[-1] != in_features:
            return None
        fired[0] += 1
        if x.is_cuda and formats.real_supported(fmt, x.device):
            wq = cache.get(x.dtype)
            if wq is None:
                wq = cache[x.dtype] = formats.to_quantized_tensor(qw, x.device, x.dtype)
            y = formats.real_linear(x, qw, wq)
        else:
            y = formats.emulated_linear(x, qw)
        if bias is not None:
            y = y.float() + bias.to(device=y.device)
        y = y.to(output.dtype)
        if y.is_inference() and not torch.is_inference_mode_enabled():
            y = y.clone()  # ComfyUI adds residuals in place, which an inference tensor refuses
        return y

    return hook


# --- the calibration entry point ----------------------------------------------------------------
def run_in_calibration(cfg: dict, runner, run_specs, model_path, layers, cal_dir, total_steps: int) -> dict:
    """Run the test inside calibration; returns the summary written to ``calibration/sensitivity.json``.

    ``run_specs``: ``[{"workflow", "model_node", "seed", "prompt"}, ...]``, the patched calibration
    runs in order (the first ``cfg["runs"]`` are used). ``layers``: the layers calibration matched
    to modules. The caller has ``Probe`` installed with ``Probe.active = None``. Raises on any
    failure (the file then stays ``complete: false`` with the error in its notes); the caller keeps
    the calibration.
    """
    from safetensors import safe_open

    from .calibrate import Probe

    test = SensitivityTest(cfg, layers, total_steps, cal_dir)
    test.write(complete=False)
    try:
        with safe_open(str(model_path), framework="pt", device="cpu") as sf:
            test.sf, test.keys = sf, set(sf.keys())
            Probe.sensitivity = test
            try:
                specs = list(run_specs)[: cfg["runs"]]
                for i, spec in enumerate(specs):
                    print(f"[mqo] model-output test run {i + 1}/{len(specs)} seed={spec.get('seed')}", flush=True)
                    test.begin_run(i, spec.get("seed"), spec.get("prompt"))
                    try:
                        runner.run(spec["workflow"])
                    except Exception:
                        if test.error is not None:
                            raise test.error from None
                        raise
                    finally:
                        if spec.get("model_node") is not None:
                            runner.invalidate_downstream([spec["model_node"]])
                    if test.error is not None:
                        raise test.error
                    if test.calls == 0:
                        raise RuntimeError(f"model-output test run {i + 1}: the workflow ran but never evaluated the "
                                           "model (its result came from the executor cache)")
            finally:
                Probe.sensitivity = None
                test.sf = None
        if not test.measured:
            raise RuntimeError("no sampled step was measured (the sampler never reached a selected step "
                               "on a conditional pass)")
    except BaseException as e:
        test.note(f"the test stopped: {type(e).__name__}: {str(e)[:500]}")
        try:
            test.write(complete=False)
        except Exception:
            pass
        raise
    test.write(complete=True)
    return test.summary(final=True)


# --- merging into the report ----------------------------------------------------------------------
def merge_into_report(report_layers, sens: dict):
    """``(layers, summary)``: report layers with the model scores, and the report's ``sensitivity`` block.

    ``sens`` is a complete ``sensitivity.json``. Per layer of a group: ``model_group``,
    ``model_status``; for a ``measured`` group ``error.bf16.model_mse = 0`` and, per format the
    group has, ``error[fmt].model_mse = rel_l2[fmt]^2 * share`` with ``share`` = the layer's
    ``rel_mse[fmt]`` over the sum of its group's layers in the report (equal shares when that sum
    is 0). Layers a measured group lists in ``not_called_layers`` (their modules never ran during the
    test) get ``model_status: "not_called"``, no ``model_mse``, and no share. No non-finite number
    is emitted: a non-finite score is dropped, and the summary has NaN / Infinity replaced by None.
    The input layers are not changed.
    """
    layers = [dict(l, error={f: dict(e) for f, e in (l.get("error") or {}).items()}) for l in report_layers]
    by_name = {l["name"]: l for l in layers}
    fmts = list(sens.get("formats") or [])
    steps = list(sens.get("steps") or [])
    n_parts = len(sens.get("parts") or [])
    groups = []
    for g in sens.get("groups") or []:
        g = dict(g)
        raw = g.pop("raw", None)
        if raw and g.get("status") == "measured":
            for f in fmts:
                agg = aggregate(raw.get(f), steps, n_parts)
                if agg is not None:
                    g[f] = agg
        groups.append(g)
        unfired = set(g.get("not_called_layers") or [])
        present = [by_name[n] for n in g.get("layers") or [] if n in by_name]
        for l in present:
            l["model_group"] = g["name"]
            l["model_status"] = "not_called" if l["name"] in unfired else g.get("status")
        if g.get("status") != "measured":
            continue
        present = [l for l in present if l["name"] not in unfired]  # the score is only these layers'
        for l in present:
            if "bf16" in l["error"]:
                l["error"]["bf16"]["model_mse"] = 0.0
        for f in fmts:
            score = _sig((g.get(f) or {}).get("rel_l2"))
            if score is None:
                g.pop(f, None)  # no score, or a non-finite one
                continue
            have = [l for l in present if f in l["error"]]
            if not have:
                continue
            mses = [_sig(l["error"][f].get("rel_mse")) or 0.0 for l in have]  # non-finite counts as 0
            total = sum(mses)
            for l, m in zip(have, mses):
                share = (m / total) if total > 0 else 1.0 / len(have)
                mse = _sig(score * score * share)
                if mse is not None:
                    l["error"][f]["model_mse"] = mse
    summary = {k: v for k, v in sens.items() if k not in ("schema", "kind", "complete", "groups")}
    summary["groups"] = groups
    return layers, _scrub(summary)


def _scrub(obj):
    """A copy with every non-finite float replaced by None (NaN / Infinity are not valid JSON)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(v) for v in obj]
    return obj
