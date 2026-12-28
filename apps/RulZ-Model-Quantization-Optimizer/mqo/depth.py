"""The block-removal test (``python -m mqo depth``): which transformer blocks a model can do without.

The job's own workflow runs in-process. At ``steps`` sampled sampling steps, on the conditional pass
only (the step selection of :mod:`mqo.sensitivity`), the normal model call is the reference and the
whole model is evaluated again on the same inputs with blocks *skipped*: the block's ``forward``
returns its input, so its compute is not done, and the result equals the model without that block.
``rel_l2`` per output part compares the raw ``diffusion_model`` output with the reference.

A *stack* is an ``nn.ModuleList`` child of ``diffusion_model`` with a name in ``STACK_NAMES``. Per
sampled step one repeat with nothing skipped comes first: it gives the noise floor, the reference
time, and the structure and shapes of every block's real output, which the identity return has to
match. Phase 1 (``runs`` calibration runs) skips every block alone. Phase 2 (the next ``set_runs``
runs) skips growing sets of the least important blocks and the job's named ``sets``.

A block's ``balanced`` score is the mean, and ``careful`` the maximum, over the output parts of its
``rel_l2`` divided by the mean ``rel_l2`` of that part over all blocks. ``speedup`` is the median time
of the phase-2 repeats over the median time of the set.

The extra evaluations run with ComfyUI's compiler and CUDA graphs off (a recorded graph assumes that
every block runs) and with Qwen-Image 2.1's prefix K/V cache off (a skipped block would leave its
slot unfilled, and the cached values were computed with every block). The sampler always continues
with the normal output. ``<run dir>/depth.json`` is rewritten after each sampled step and marked
``complete`` only at the end.

Nothing here imports torch at module level (the dry-run imports this module).
"""

from __future__ import annotations

import contextlib
import os
import re
import statistics
import time
from pathlib import Path

from . import sensitivity as S
from .blocks import STACK_NAMES, cannot_prune

FILE_NAME = "depth.json"
RANKINGS = ("balanced", "careful")
DEFAULT_STEPS = 4
DEFAULT_MAX_DROP = 16
DEFAULT_PROTECT = {"blocks": [0]}
_KEYS = ("enabled", "steps", "runs", "set_runs", "max_drop", "stacks", "protect", "sets")
_SET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_AUTO_NAME = re.compile(r"(balanced|careful)-\d+")
_COMPILER_FLAGS = ("disable_comfy_compiler", "disable_cuda_graphs")
_MAX_ERROR_NOTES = 20


# --- configuration --------------------------------------------------------------------------------
def _int(value, lo: int, hi: int | None, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer, got {value!r}")
    if value < lo or (hi is not None and value > hi):
        limit = f"between {lo} and {hi}" if hi is not None else f"at least {lo}"
        raise ValueError(f"{what} must be {limit}, got {value}")
    return value


def _block_lists(raw, what: str) -> dict:
    """``{stack: sorted [index]}`` from a ``protect`` or ``drop`` object."""
    if not isinstance(raw, dict):
        raise ValueError(f"{what} must be an object of stack name -> block indices, got {raw!r}")
    out = {}
    for stack, indices in raw.items():
        if stack not in STACK_NAMES:
            raise ValueError(f"{what} has unknown stack {stack!r}; known: {list(STACK_NAMES)}")
        if not isinstance(indices, list):
            raise ValueError(f"{what}.{stack} must be a list of block indices, got {indices!r}")
        values = [_int(i, 0, None, f"{what}.{stack}") for i in indices]
        if len(set(values)) != len(values):
            raise ValueError(f"{what}.{stack} lists an index twice: {indices}")
        out[stack] = sorted(values)
    return out


def _named_sets(raw, tested) -> list[dict]:
    if not isinstance(raw, list):
        raise ValueError(f"depth.sets must be a list, got {raw!r}")
    out, seen = [], set()
    for i, entry in enumerate(raw):
        what = f"depth.sets[{i}]"
        if not isinstance(entry, dict) or set(entry) != {"name", "drop"}:
            raise ValueError(f"{what} must be an object with exactly 'name' and 'drop', got {entry!r}")
        name = entry["name"]
        if not isinstance(name, str) or not _SET_NAME.fullmatch(name) or _AUTO_NAME.fullmatch(name):
            raise ValueError(f"{what}.name must be letters, digits, '.', '_' or '-' and not balanced-N or "
                             f"careful-N, got {name!r}")
        if name in seen:
            raise ValueError(f"{what}.name {name!r} is used twice")
        seen.add(name)
        drop = {s: v for s, v in _block_lists(entry["drop"], f"{what}.drop").items() if v}
        if not drop:
            raise ValueError(f"{what}.drop drops no block")
        if tested is not None and set(drop) - set(tested):
            raise ValueError(f"{what}.drop uses a stack that is not in depth.stacks: {sorted(set(drop) - set(tested))}")
        out.append({"name": name, "drop": drop})
    return out


def validate_config(job: dict) -> dict | None:
    """The normalized ``depth`` block, or ``None`` without one (or ``null``, ``false``, ``enabled: false``).

    Defaults: ``steps min(4, calibration.steps)``, ``runs 1``, ``set_runs 1`` (0 = singles only),
    ``max_drop 16``, ``stacks null`` (every stack of the model), ``protect {"blocks": [0]}``,
    ``sets []``. Raises ``ValueError`` for anything invalid. Block indices are checked against the
    model once it is loaded.
    """
    raw = job.get("depth")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"depth must be an object, got {raw!r}")
    unknown = sorted(k for k in raw if k not in _KEYS)
    if unknown:
        raise ValueError(f"depth has unknown key(s) {unknown}; allowed: {list(_KEYS)}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"depth.enabled must be true or false, got {enabled!r}")
    if not enabled:
        return None
    total, n_runs = S._calibration_shape(job)
    if total < 1:
        raise ValueError(f"calibration.steps must be at least 1 for the block-removal test, got {total}")
    stacks = raw.get("stacks")
    if stacks is not None:
        if (not isinstance(stacks, list) or not stacks or any(s not in STACK_NAMES for s in stacks)
                or len(set(stacks)) != len(stacks)):
            raise ValueError(f"depth.stacks must be null or a list of different names from {list(STACK_NAMES)}, "
                             f"got {stacks!r}")
        stacks = list(stacks)
    cfg = {
        "enabled": True,
        "steps": _int(raw.get("steps", min(DEFAULT_STEPS, total)), 1, total, "depth.steps"),
        "runs": _int(raw.get("runs", 1), 1, n_runs, "depth.runs"),
        "set_runs": _int(raw.get("set_runs", 1), 0, n_runs, "depth.set_runs"),
        "max_drop": _int(raw.get("max_drop", DEFAULT_MAX_DROP), 0, None, "depth.max_drop"),
        "stacks": stacks,
        "protect": _block_lists(raw.get("protect", DEFAULT_PROTECT), "depth.protect"),
        "sets": _named_sets(raw.get("sets", []), stacks),
    }
    if cfg["sets"] and not cfg["set_runs"]:
        raise ValueError("depth.sets needs depth.set_runs of at least 1")
    return cfg


def command_config(job: dict) -> dict:
    """The settings of the ``depth`` command: a job without a ``depth`` block gets the defaults."""
    if job.get("depth") is None:
        job = dict(job, depth={})
    cfg = validate_config(job)
    if cfg is None:
        raise ValueError("the job's depth block is turned off (depth.enabled is false)")
    return cfg


def plan_count(cfg: dict, stack_counts: dict) -> dict:
    """What the test costs at most: ``{"singles", "sets", "evaluations"}``.

    ``stack_counts``: blocks per stack of the model. ``evaluations`` counts the extra model calls,
    the repeat of each sampled step included.
    """
    singles = sum(n for s, n in stack_counts.items() if cfg["stacks"] is None or s in cfg["stacks"])
    sets = 0
    if cfg["set_runs"]:
        sets = len(cfg["sets"]) + len(RANKINGS) * (min(cfg["max_drop"], singles) // 2)
    evaluations = cfg["steps"] * (cfg["runs"] * (1 + singles) + cfg["set_runs"] * (1 + sets))
    return {"singles": singles, "sets": sets, "evaluations": evaluations}


def set_run_indices(cfg: dict, n_runs: int) -> tuple[list[int], bool]:
    """``(calibration run indices of phase 2, whether phase-1 prompts/seeds are reused)``."""
    if cfg["runs"] + cfg["set_runs"] <= n_runs:
        return list(range(cfg["runs"], cfg["runs"] + cfg["set_runs"])), False
    return list(range(cfg["set_runs"])), True


# --- ranking and sets -----------------------------------------------------------------------------
def rank_scores(by_part: dict) -> dict:
    """``{key: (balanced, careful)}`` from ``{key: [rel_l2 per part]}``; see the module docstring."""
    rows = {k: v for k, v in by_part.items() if v and all(x is not None for x in v)}
    if not rows:
        return {}
    n = min(len(v) for v in rows.values())
    means = [sum(v[p] for v in rows.values()) / len(rows) for p in range(n)]
    out = {}
    for k, v in rows.items():
        norm = [v[p] / means[p] if means[p] > 0 else 0.0 for p in range(n)]
        out[k] = (sum(norm) / n, max(norm))
    return out


def build_sets(scores: dict, counts: dict, protected: set, max_drop: int, named: list, n_parts: int) -> list[dict]:
    """``[{"names", "keys"}]``: the sets phase 2 evaluates; a key is ``(stack, index)``.

    Per ranking the 2, 4, 6 ... ``max_drop`` lowest-scoring blocks over all stacks, leaving out
    protected blocks and the last block of a stack; then the named sets. Equal sets appear once
    with all their names. With one output part both rankings are the same: only ``balanced``.
    """
    order = {s: i for i, s in enumerate(counts)}
    found: dict[tuple, list] = {}

    def add(keys, name):
        found.setdefault(tuple(sorted(keys, key=lambda k: (order[k[0]], k[1]))), []).append(name)

    auto = []
    for col, ranking in enumerate(RANKINGS[: 1 if n_parts < 2 else 2]):
        dropped, left = [], dict(counts)
        for key in sorted(scores, key=lambda k: (scores[k][col], order[k[0]], k[1])):
            if len(dropped) >= max_drop:
                break
            if key not in protected and left[key[0]] > 1:
                dropped.append(key)
                left[key[0]] -= 1
        auto += [(n, col, dropped[:n], f"{ranking}-{n}") for n in range(2, len(dropped) + 1, 2)]
    for _, _, keys, name in sorted(auto, key=lambda a: a[:2]):
        add(keys, name)
    for s in named:
        add([(stack, i) for stack, indices in s["drop"].items() for i in indices], s["name"])
    return [{"names": names, "keys": keys} for keys, names in found.items()]


def _drop_dict(keys) -> dict:
    out: dict[str, list] = {}
    for stack, i in keys:
        out.setdefault(stack, []).append(i)
    return out


def model_stacks(dm, names=None) -> dict:
    """``{stack name: its ModuleList}`` of a diffusion model, direct children only, in model order."""
    import torch

    return {n: m for n, m in dm.named_children()
            if n in STACK_NAMES and isinstance(m, torch.nn.ModuleList) and len(m) and (names is None or n in names)}


# --- skipping --------------------------------------------------------------------------------------
def _hidden(args, kwargs) -> list:
    """The hidden states of a block call: ``[first, second]`` (``second`` only for double blocks)."""
    if "img" in kwargs:
        return [kwargs["img"], kwargs.get("txt")]
    if args:
        return [args[0], args[1] if len(args) > 1 else None]
    return [kwargs.get("x"), None]


def _identity(args, kwargs, signature):
    """What a skipped block returns: its hidden state(s) in the structure of its real output."""
    hidden = _hidden(args, kwargs)
    if signature is None:
        return hidden[0]
    kind, present = signature
    return kind(h if p else None for h, p in zip(hidden, present))


def _signature(block, args, kwargs, out):
    """The structure of a block's real output (``None`` = one tensor); raises when returning the input
    cannot stand in for it."""
    import torch

    signature, outputs = None, [out]
    if type(out) in (tuple, list) and len(out) == 2 and all(o is None or isinstance(o, torch.Tensor) for o in out):
        signature, outputs = (type(out), tuple(o is not None for o in out)), list(out)
    hidden = _hidden(args, kwargs)
    ok = signature is not None or isinstance(out, torch.Tensor)
    ok = ok and all(o is None or (isinstance(h, torch.Tensor) and h.shape == o.shape) for h, o in zip(hidden, outputs))
    if not ok:
        def shape(v):
            return list(v.shape) if isinstance(v, torch.Tensor) else type(v).__name__

        raise RuntimeError(f"blocks of type {type(block).__name__} are not supported: skipping one returns its "
                           f"input ({[shape(h) for h in hidden]}), which does not match its output "
                           f"({[shape(o) for o in outputs]})")
    return signature


@contextlib.contextmanager
def patched_forwards(replacements):
    """``[(module, forward)]`` set as instance attributes; always restored."""
    saved = []
    try:
        for module, forward in replacements:
            saved.append((module, "forward" in module.__dict__, module.__dict__.get("forward")))
            module.forward = forward
        yield
    finally:
        for module, had, value in reversed(saved):
            if had:
                module.forward = value
            else:
                del module.forward


@contextlib.contextmanager
def plain_evaluation(dm):
    """ComfyUI's compiler, its CUDA graphs and Qwen-Image 2.1's prefix cache off for one evaluation."""
    try:
        from comfy.cli_args import args as cli
    except ImportError:
        cli = None
    saved = []
    if cli is not None:
        for name in _COMPILER_FLAGS:
            saved.append((cli, name, hasattr(cli, name), getattr(cli, name, None), True))
    if getattr(dm, "prefix_cache_enabled", False):
        saved.append((dm, "prefix_cache_enabled", True, True, False))
    try:
        for obj, name, _, _, value in saved:
            setattr(obj, name, value)
        yield
    finally:
        for obj, name, had, old, _ in saved:
            if had:
                setattr(obj, name, old)
            else:
                delattr(obj, name)


def skip_forward(signature, fired: list):
    """The ``forward`` of a skipped block; ``fired[0]`` counts its calls."""
    def forward(*args, **kwargs):
        fired[0] += 1
        return _identity(args, kwargs, signature)

    return forward


def other_model_file(model, model_path) -> str | None:
    """Name of the file ComfyUI loaded ``model`` from when that is not ``model_path``, else None.

    ComfyUI's core loaders record the path on the ModelPatcher; a model without a readable one is None.
    """
    try:
        loaded = model.current_patcher.cached_patcher_init[1][0]
        if model_path is None or not isinstance(loaded, (str, os.PathLike)):
            return None
        return None if os.path.samefile(loaded, model_path) else os.path.basename(loaded)
    except Exception:
        return None


# --- the test --------------------------------------------------------------------------------------
class DepthTest(S.SampledCalls):
    """State of one block-removal test; :class:`mqo.calibrate.Probe` calls ``before`` / ``after``."""

    def __init__(self, cfg: dict, total_steps: int, out_path=None, model: dict | None = None, model_path=None):
        super().__init__(cfg, total_steps)
        self.model_path = model_path  # models loaded from another file (a high/low-noise pair) are not tested
        self.out_path = Path(out_path) if out_path is not None else None
        self.model = dict(model or {})
        self.phase = "singles"
        self.counts: dict = {}  # stack -> blocks, set from the first measured model
        self.protected: set = set()
        self.blocks: dict = {}  # (stack, index) -> {"raw": [[run, step, [rel per part]]]}
        self.sets: list | None = None
        self.parts = None
        self.floor_raw: list = []
        self.base_ms: dict = {"singles": [], "sets": []}
        self.measured: dict = {"singles": 0, "sets": 0}
        self.evaluations = 0
        self.t0 = time.time()
        self._error_notes = 0

    def begin_phase_run(self, phase: str, seed=None, prompt=None) -> None:
        self.phase = phase
        self.begin_run(len(self.run_info), seed, prompt)
        self.run_info[-1]["phase"] = phase

    def before(self, model, x, t, args, kwargs):
        other = other_model_file(model, self.model_path)
        if other is not None:
            self.note(f"the workflow also runs {other}, which was not tested")
            return None
        return super().before(model, x, t, args, kwargs)

    def _error_note(self, msg: str) -> None:
        self._error_notes += 1
        if self._error_notes <= _MAX_ERROR_NOTES:
            self.note(msg)
        elif self._error_notes == _MAX_ERROR_NOTES + 1:
            self.note("more evaluation errors were not listed")

    # -- the model
    def _stacks(self, dm) -> dict:
        """The stacks of ``dm``; on first sight every configured stack and index is checked."""
        import torch

        stacks = model_stacks(dm, self.cfg["stacks"]) if isinstance(dm, torch.nn.Module) else {}
        counts = {n: len(m) for n, m in stacks.items()}
        if self.counts:
            if counts != self.counts:
                raise RuntimeError(f"the workflow ran a model with other block stacks ({counts}) after {self.counts}")
            return stacks
        if not counts:
            raise ValueError("the model has no block stack to test (no ModuleList named "
                             f"{list(self.cfg['stacks'] or STACK_NAMES)})")
        missing = [s for s in (self.cfg["stacks"] or []) if s not in counts]
        if missing:
            raise ValueError(f"depth.stacks: the model has no {missing}; it has {counts}")

        def check(blocks: dict, what: str, optional=False):
            for stack, indices in blocks.items():
                if stack not in counts:
                    if optional or not indices:
                        continue
                    raise ValueError(f"{what}: the tested model has no stack {stack!r}; it has {counts}")
                bad = [i for i in indices if i >= counts[stack]]
                if bad:
                    raise ValueError(f"{what}: {stack} has {counts[stack]} blocks, there is no index {bad}")

        # the default protection is for models that have a "blocks" stack; the others ignore it
        check(self.cfg["protect"], "depth.protect", optional=self.cfg["protect"] == DEFAULT_PROTECT)
        for s in self.cfg["sets"]:
            check(s["drop"], f"depth.sets {s['name']!r}")
        self.counts = counts
        self.protected = {(s, i) for s, indices in self.cfg["protect"].items() for i in indices
                          if s in counts and i < counts[s]}
        self.blocks = {(s, i): {"raw": []} for s, n in counts.items() for i in range(n)}
        return stacks

    def start_sets(self) -> None:
        """Build the phase-2 sets from the phase-1 scores."""
        entries = self.block_entries()
        scores = {(e["stack"], e["index"]): (e["balanced"], e["careful"]) for e in entries if e["balanced"] is not None}
        unscored = len(entries) - len(scores)
        if unscored:
            self.note(f"{unscored} block(s) have no score (never called, or every evaluation failed) and are in no "
                      "balanced/careful set")
        self.sets = build_sets(scores, self.counts, self.protected, self.cfg["max_drop"], self.cfg["sets"],
                               len(self.parts or []))
        for s in self.sets:
            s.update(raw=[], ms=[])

    # -- measuring
    def _evaluate(self, model, orig, x, t, args, kwargs, dm, replacements, mode):
        """One extra model call with ``replacements`` as block forwards: ``(output parts, ms)``.

        The torch RNG (and the CUDA one of the input's device) is restored afterwards.
        """
        import torch

        captured: list = []

        def capture(module, a, output):
            if not captured:
                captured.append(S.output_parts(output))

        cuda = bool(getattr(x, "is_cuda", False))
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(x.device) if cuda else None
        handle = dm.register_forward_hook(capture) if mode == "diffusion_model" else None
        try:
            with plain_evaluation(dm), patched_forwards(replacements):
                if cuda:
                    torch.cuda.synchronize(x.device)
                started = time.perf_counter()
                out = orig(model, x, t, *args, **kwargs)
                if cuda:
                    torch.cuda.synchronize(x.device)
                ms = (time.perf_counter() - started) * 1000.0
        finally:
            if handle is not None:
                handle.remove()
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, x.device)
        self.evaluations += 1
        if mode == "apply_model":
            return S.output_parts(out), ms
        if not captured:
            raise RuntimeError("the diffusion_model output was not seen in this evaluation")
        return captured[0], ms

    def _measure_step(self, model, orig, x, t, args, kwargs, out, ticket) -> None:
        import torch

        from .calibrate import read_offload

        dm = getattr(model, "diffusion_model", None)
        stacks = self._stacks(dm)
        latent_shapes = kwargs.get("latent_shapes")
        if latent_shapes is None:
            latent_shapes = getattr(model, "latent_shapes", None)
        cou, step = ticket.cond_or_uncond, ticket.step
        if ticket.output is not None:
            mode, ref_raw = "diffusion_model", ticket.output
        else:
            mode, ref_raw = "apply_model", S.output_parts(out)
            self.note("the raw diffusion_model output could not be read; the apply_model output (the denoised "
                      "prediction) was used as the reference")
        with torch.inference_mode():
            ref = [p.detach().to(torch.float32, copy=True)
                   for p in self._cond_rows(S.split_parts(ref_raw, latent_shapes), cou)]
        del ref_raw
        if self.parts is None:
            self.parts = S.part_names(len(ref))
        elif len(self.parts) != len(ref):
            raise RuntimeError(f"the model output had {len(self.parts)} part(s) at one step and {len(ref)} at another")
        offload = read_offload(model)
        if offload is not None and offload[0] > 0:
            self.note("the model was partly offloaded: a skipped block's weights are still moved to the GPU, so the "
                      "speedup is a lower bound")
        if kwargs.get("ref_kv") is not None:
            self.note("the reference images' keys and values were computed once through every block, so with "
                      "references a skip only approximates the model without the block")
        if getattr(dm, "prefix_cache_enabled", False):
            self.note("the prefix K/V cache is off for the extra evaluations; the noise floor includes the difference "
                      "to the cached normal call")

        def compare(replacements):
            parts, ms = self._evaluate(model, orig, x, t, args, kwargs, dm, replacements, mode)
            parts = self._cond_rows(S.split_parts(parts, latent_shapes), cou)
            if len(parts) != len(ref):
                raise RuntimeError(f"the extra evaluation had {len(parts)} part(s), the reference {len(ref)}")
            return [S.rel_l2(a, b) for a, b in zip(parts, ref)], ms

        # the repeat: noise floor, reference time, and what every block really returns
        signatures: dict = {}

        def recorder(key, block):
            forward = block.forward

            def record(*a, **k):
                result = forward(*a, **k)
                signature = _signature(block, a, k, result)
                if signatures.setdefault(key, signature) != signature:
                    raise RuntimeError(f"blocks of type {type(block).__name__} are not supported: the structure of "
                                       "their output changes between calls")
                return result

            return record

        rel, ms = compare([(stacks[s][i], recorder((s, i), stacks[s][i])) for s, i in self.blocks])
        self.base_ms[self.phase].append(ms)
        if S._finite_rels(rel):
            self.floor_raw.append([self.run_index, step, [S._sig(r, 8) for r in rel]])
        else:
            self.note(f"the noise floor at step {step} was not finite and was not recorded")
        never = [k for k in self.blocks if k not in signatures]
        if never:
            self.note(f"{len(never)} block(s) are never called (first: {never[0][0]}.{never[0][1]}); they have no score")

        def measure(keys, record, label):
            fired = [0]
            replacements = []
            for s, i in keys:
                if (s, i) in signatures:  # a block the model never calls keeps its forward
                    replacements.append((stacks[s][i], skip_forward(signatures[(s, i)], fired)))
            try:
                rel, ms = compare(replacements)
            except Exception as e:
                self._error_note(f"{label} failed at step {step}: {type(e).__name__}: {str(e)[:300]}")
                return None
            if not S._finite_rels(rel):
                self._error_note(f"{label} gave a non-finite rel_l2 at step {step}; the value was not recorded")
                return None
            record["raw"].append([self.run_index, step, [S._sig(r, 8) for r in rel]])
            if "ms" in record:
                record["ms"].append(ms)
            return rel

        if self.phase == "singles":
            rels = [measure([k], self.blocks[k], f"block {k[0]}.{k[1]}") for k in self.blocks if k in signatures]
            if not self.measured["singles"]:
                if not any(rels):
                    raise RuntimeError("no single-block skip could be evaluated at the first sampled step: "
                                       + (self.notes[-1] if self.notes else "no block was called"))
                if all(v == 0.0 for r in rels if r for v in r):
                    raise S.ZeroEffect(
                        "every single-block skip at the first sampled step changed the model output by exactly 0: the "
                        "skips are not taking effect (is the model compiled or wrapped so block forwards are not used?)")
        else:
            for s in self.sets:
                measure(s["keys"], s, f"set {s['names'][0]}")
        self.measured[self.phase] += 1
        self.write(complete=False)

    # -- results
    def _aggregate(self, raw) -> dict:
        agg = S.aggregate(raw, list(self.steps or []), len(self.parts or []))
        return agg or {"rel_l2": None, "by_step": [None] * len(self.steps or []),
                       "by_part": [None] * len(self.parts or [])}

    def block_entries(self) -> list[dict]:
        entries = [{"stack": s, "index": i, **self._aggregate(b["raw"])} for (s, i), b in self.blocks.items()]
        scores = rank_scores({(e["stack"], e["index"]): e["by_part"] for e in entries if e["rel_l2"] is not None})
        for e in entries:
            balanced, careful = scores.get((e["stack"], e["index"]), (None, None))
            e["balanced"], e["careful"] = S._sig(balanced), S._sig(careful)
        return entries

    def document(self, *, complete: bool) -> dict:
        from . import SCHEMA
        from .inspect_model import utc_now

        def median(values):
            return S._sig(statistics.median(values)) if values else None

        base = self.base_ms["sets"]
        sets = []
        for s in self.sets or []:
            ms = median(s["ms"])
            sets.append({"names": s["names"], "size": len(s["keys"]), "drop": _drop_dict(s["keys"]),
                         **self._aggregate(s["raw"]), "eval_ms": ms,
                         "speedup": S._sig(statistics.median(base) / ms) if ms and base else None})
        floor = S.aggregate(self.floor_raw, list(self.steps or []), len(self.parts or []))
        return {
            "schema": SCHEMA, "kind": "depth", "complete": bool(complete), "created": utc_now(),
            "model": self.model, "stacks": dict(self.counts), "parts": list(self.parts or []),
            "steps": list(self.steps or []), "total_steps": self.total, "runs": list(self.run_info),
            "noise_floor": floor, "eval_ms": median(self.base_ms["singles"] + base),
            "blocks": self.block_entries(), "sets": sets, "protected": _drop_dict(sorted(self.protected)),
            "evaluations": self.evaluations, "duration_s": round(time.time() - self.t0, 1),
            "notes": list(self.notes),
        }

    def write(self, *, complete: bool) -> None:
        if self.out_path is None:
            return
        from .inspect_model import write_json

        write_json(self.out_path, self.document(complete=complete))


# --- running it ------------------------------------------------------------------------------------
def run_depth(job: dict, job_dir, files: dict, out_dir) -> Path:
    """Run the test after ``pipeline.prepare(job, job_dir, init_nodes=True)``; returns ``depth.json``.

    The models are freed at the end. After a failure the file holds what was measured, with
    ``complete: false`` and the error in its notes.
    """
    from . import comfy_env
    from .calibrate import Probe, WorkflowRunner, patch_workflow, register_job_files, release_models
    from .inspect_model import read_header, read_json

    cfg = command_config(job)
    cal = job.get("calibration") or {}
    prompts = list(cal.get("prompts") or ["a photo"])
    seeds = list(cal.get("seeds") or [1])
    total, n_runs = S._calibration_shape(job)
    model_path = Path(files["model"])
    header = read_header(model_path)[0]
    reason = cannot_prune((k for k in header if k != "__metadata__"), header.get("__metadata__") or {})
    if reason:  # before the model is loaded: the test would have no use
        raise ValueError(f"{model_path.name}: {reason}")
    workflow = read_json(Path(job_dir) / job["workflow"])
    out_dir = Path(out_dir)
    path = out_dir / FILE_NAME
    test = DepthTest(cfg, total, path, {"name": model_path.name, "source": (job.get("model") or {}).get("source")},
                     model_path)
    test.write(complete=False)  # never leave an earlier run's result behind

    runner = None

    def run(phase: str, index: int, label: str) -> None:
        prompt, seed = prompts[index % len(prompts)], seeds[index % len(seeds)]
        wf, info = patch_workflow(workflow, prompt=prompt, seed=seed, steps=total, model_name=model_path.name,
                                  model_node=job.get("model_node"))
        for n in info["notes"]:
            test.note(n)
        print(f"[mqo] block-removal test, {label} seed={seed}", flush=True)
        test.begin_phase_run(phase, seed, prompt)
        try:
            runner.run(wf)
        except Exception:
            if test.error is not None:
                raise test.error from None
            raise
        finally:
            if info["model_node"] is not None:
                runner.invalidate_downstream([info["model_node"]])
        if test.error is not None:
            raise test.error
        if test.calls == 0:
            raise RuntimeError(f"block-removal test, {label}: the workflow ran but never evaluated the model")

    def require(phase: str) -> None:
        if not test.measured[phase]:
            raise RuntimeError("no sampled step was measured (the sampler never reached a selected step on a "
                               "conditional pass)")

    try:
        comfy_env.ensure(init_nodes=True)
        register_job_files(files)
        runner = WorkflowRunner(out_dir / "comfy_tmp")
        Probe.install()
        Probe.sensitivity = test
        for i in range(cfg["runs"]):
            run("singles", i, f"single blocks, run {i + 1}/{cfg['runs']}")
        require("singles")
        if cfg["set_runs"]:
            test.start_sets()
            if test.sets:
                indices, reused = set_run_indices(cfg, n_runs)
                if reused:
                    test.note("the job has too few prompts/seeds to hold some out for the sets: the sets reuse the "
                              "single-block runs' prompts and seeds")
                print(f"[mqo] block-removal test: {len(test.sets)} set(s)", flush=True)
                for n, i in enumerate(indices):
                    run("sets", i, f"sets, run {n + 1}/{len(indices)}")
                require("sets")
    except BaseException as e:
        test.note(f"the test stopped: {type(e).__name__}: {str(e)[:500]}")
        try:
            test.write(complete=False)
        except Exception:
            pass
        raise
    finally:
        release_models(runner)
    test.write(complete=True)
    return path


# --- the command ------------------------------------------------------------------------------------
def header_stack_counts(model_path) -> dict:
    """Blocks per stack from a safetensors header, without loading the model."""
    from .calibrate import KNOWN_PREFIXES
    from .inspect_model import read_header

    pattern = re.compile(rf"(?:{'|'.join(re.escape(p) for p in KNOWN_PREFIXES if p)})?({'|'.join(STACK_NAMES)})\.(\d+)\.")
    counts: dict = {}
    for key in read_header(model_path)[0]:
        m = pattern.match(key)
        if m:
            counts[m[1]] = max(counts.get(m[1], 0), int(m[2]) + 1)
    return counts


def dry_run(job: dict, job_dir) -> dict:
    """The plan of the ``depth`` command; block counts only when the model is a local file."""
    from . import pipeline

    cfg = command_config(job)
    source = (job.get("model") or {}).get("source") or ""
    counts = None
    if source and source != "local" and not source.startswith(pipeline._REMOTE_PREFIXES):
        path = pipeline._local_input(source, job_dir)
        if path.is_file():
            try:
                counts = header_stack_counts(path) or None
            except Exception:  # the dry-run never fails on a header it cannot read
                counts = None
    indices, reused = set_run_indices(cfg, S._calibration_shape(job)[1])
    return {"depth": cfg, "run_dir": str(pipeline.run_dir_for(job, job_dir)), "model_source": source or None,
            "stacks": counts, "plan": plan_count(cfg, counts) if counts else None,
            "set_runs": indices, "set_runs_reused": reused}


def format_table(doc: dict) -> str:
    """The blocks from least to most important, then the sets."""
    parts = doc.get("parts") or []

    def num(v, spec=".4g"):
        return "-" if v is None else format(v, spec)

    def scores(e):
        by_part = e.get("by_part") or [None] * len(parts)
        return "".join(f"{num(v):>12}" for v in by_part)

    head = "".join(f"{p:>12}" for p in parts)
    lines = [f"Blocks, least important first (rel_l2 per output part; noise floor "
             f"{num((doc.get('noise_floor') or {}).get('rel_l2'))})",
             f"{'block':<32}{'balanced':>10}{'careful':>10}{head}"]
    protected = doc.get("protected") or {}
    blocks = sorted(doc.get("blocks") or [],
                    key=lambda e: (e["balanced"] is None, e["balanced"] or 0.0, e["stack"], e["index"]))
    for e in blocks:
        name = f"{e['stack']}.{e['index']}" + (" (protected)" if e["index"] in protected.get(e["stack"], []) else "")
        lines.append(f"{name:<32}{num(e['balanced'], '.3f'):>10}{num(e['careful'], '.3f'):>10}{scores(e)}")
    if doc.get("sets"):
        lines += ["", f"Sets (eval_ms of the full model: {num(doc.get('eval_ms'), '.1f')})",
                  f"{'set':<32}{'size':>5}{head}{'eval_ms':>10}{'speedup':>9}  blocks"]
        for s in doc["sets"]:
            blocks = "; ".join(f"{stack} {','.join(map(str, v))}" for stack, v in s["drop"].items())
            lines.append(f"{','.join(s['names']):<32}{s['size']:>5}{scores(s)}{num(s['eval_ms'], '.1f'):>10}"
                         f"{num(s['speedup'], '.2f'):>9}  {blocks}")
    for note in doc.get("notes") or []:
        lines.append(f"note: {note}")
    return "\n".join(lines)


def cmd_depth(args) -> int:
    import json

    from . import pipeline
    from .inspect_model import read_json

    job, job_dir = pipeline.load_job(args.job)
    if args.dry_run:
        print(json.dumps(dry_run(job, job_dir), indent=2))
        return 0
    command_config(job)  # a bad depth block fails before any download
    files, out_dir = pipeline.prepare(job, job_dir, init_nodes=True)
    path = run_depth(job, job_dir, files, out_dir)
    print(format_table(read_json(path)))
    print(f"wrote {path}")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("depth", help="test which transformer blocks of the job's model can be removed")
    p.add_argument("job")
    p.add_argument("--dry-run", action="store_true", help="print the plan without loading a model")
    p.set_defaults(fn=cmd_depth)
