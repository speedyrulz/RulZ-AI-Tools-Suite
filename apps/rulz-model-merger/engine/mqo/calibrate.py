"""Calibration: run the job's ComfyUI workflow in-process and capture layer inputs.

Steps
-----
1. The API-format workflow (``job["workflow"]``) is patched per run by :func:`patch_workflow`:

   * **Prompt text**: starting from every ``positive`` input (and ``conditioning`` or ``cond1`` of
     a ``*Guider`` node), links are followed upstream until a node with an input named as in
     ``TEXT_KEYS`` (``text``, ``prompt``, ``clip_l``, ``t5xxl``, ...) is found; those inputs are
     replaced, also when another node computes their text. ``negative`` inputs on the way are not
     followed, and at a node with conditioning inputs only those are (not its mask or image).
     If no sampler-style node exists, every ``*TextEncode*`` node with a literal ``text`` that
     is not reachable from a ``negative`` input is replaced.
   * **Seed**: every literal integer input named ``seed`` or ``noise_seed``.
   * **Steps**: every literal integer input named ``steps``.
   * **Model**: the node ``job["model_node"]``, or else the first node (by id) whose class name
     looks like a UNET / checkpoint / diffusion-model loader and that has a string input named
     ``unet_name``, ``ckpt_name``, ``diffusion_model_name`` or ``model_name``. That input is set
     to the file name of the job's model, whose folder is added to ComfyUI's search path.

   Run ``i`` uses ``prompts[i % len(prompts)]`` and ``seeds[i % len(seeds)]``; there are
   ``max(len(prompts), len(seeds))`` runs.
2. A :class:`Probe` wraps ``comfy.model_base.BaseModel.apply_model`` (every sampler goes through
   it). On the first call it forward-pre-hooks every module of that model's ``diffusion_model``
   that matches a quantizable layer of the job's model file (module names are mapped to
   state-dict key names by trying the usual ComfyUI prefixes). A model matching under half of
   the file's layers is ignored.
3. A *group* is one model-evaluation point: all calls (CFG branches, batches) with the same
   timestep value. ``timestep_samples`` groups per sampling pass, spread evenly over the
   ``steps`` of the run, are *capture groups*. In a capture group each hooked layer stores a
   random subsample of the rows of its input into a per-(layer, capture group) reservoir of
   ``ceil(max_tokens_per_layer / timestep_samples)`` rows, so the total per layer never exceeds
   about ``max_tokens_per_layer`` rows. Rows are kept in bf16 on the CPU. Memory is bounded by
   layers * max_tokens_per_layer * in_features * 2 bytes.
4. Per layer the number of calls and tokens per call are counted always; ``calls_per_step`` is
   calls divided by groups. ``baseline_step_ms`` is the mean wall time of groups that were not
   capture groups (the very first group, which includes warm-up, is skipped when others exist).
   When every group is a capture group (``timestep_samples >= steps``) there is nothing to
   average, so with ``job["measure"]["benchmark"]`` on, one extra *timing run* follows the
   calibration runs (first prompt and seed, models still loaded): the forward hooks are removed
   and nothing is captured, so it changes no layer stat, ``calls``, ``groups_total``,
   ``calls_per_step`` or shard, and its groups (first one dropped) give the baseline. If it fails
   the calibration is kept, the baseline stays null and a note says so.
   Each model evaluation also reads ComfyUI's ModelPatcher (after the timed section) to record how
   many bytes of the model were not resident on the GPU; ``baseline_offloaded_bytes`` is the
   maximum over the groups the baseline came from (null if unknown). A partly offloaded model
   streams weights between RAM and VRAM, so its step time includes transfer time.
5. Shards are written to ``<out_dir>/calibration/``: ``shards/NNNN.pt`` (``{"name", "x", "bucket"}``,
   x is ``[rows, in_features]`` bf16) and ``meta.json``.
6. With ``measure.sensitivity`` on, the model-output test (:mod:`mqo.sensitivity`) runs last, models
   still loaded, capture hooks removed, ``meta.json`` rewritten with the baseline first. It writes
   ``calibration/sensitivity.json``; any failure is a note and never loses the calibration.
"""

from __future__ import annotations

import asyncio
import copy
import gc
import math
import re
import sys
import time
import uuid
import weakref
from pathlib import Path

import torch

from . import comfy_env
from .inspect_model import natural_key, read_json, utc_now, write_json

TEXT_KEYS = ("text", "prompt", "text_g", "text_l",  # below: Flux, SD3, HiDream, Kandinsky 5, HunyuanDiT, Lumina 2
             "clip_l", "clip_g", "t5xxl", "llama", "qwen25_7b", "bert", "mt5xl", "user_prompt")
# Inputs the walk to the prompt text never follows: they lead to a model file, not to a prompt.
_NOT_TEXT = ("model", "clip", "vae")
# Inputs that carry a conditioning: positive, negative_A, conditioning_to, cond1 (but not a switch's ``condition``).
_COND_KEY = re.compile(r"(positive|negative|cond(?!ition(?!ing)))", re.I)
SEED_KEYS = ("seed", "noise_seed")
LOADER_KEYS = ("unet_name", "ckpt_name", "diffusion_model_name", "model_name")
_LOADER_CLASS = re.compile(r"(unet|checkpoint|diffusion_?model)\w*loader|loader\w*(unet|checkpoint|diffusion)", re.I)
KNOWN_PREFIXES = ("", "diffusion_model.", "model.diffusion_model.", "model.", "transformer.", "unet.")


def _is_link(v) -> bool:
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], (str, int)) and isinstance(v[1], int)


# --- workflow patching --------------------------------------------------------------------------
def find_model_loader(workflow: dict, model_node=None) -> tuple[str, str]:
    """``(node_id, input_key)`` of the node that loads the diffusion model."""
    if model_node is not None:
        nid = str(model_node)
        node = workflow.get(nid)
        if node is None:
            raise ValueError(f"model_node {nid!r} is not in the workflow")
        for k in LOADER_KEYS:
            if isinstance(node.get("inputs", {}).get(k), str):
                return nid, k
        raise ValueError(f"node {nid} ({node.get('class_type')}) has no string input among {LOADER_KEYS}")
    for nid in sorted(workflow, key=natural_key):
        node = workflow[nid]
        if not _LOADER_CLASS.search(str(node.get("class_type", ""))):
            continue
        for k in LOADER_KEYS:
            if isinstance(node.get("inputs", {}).get(k), str):
                return nid, k
    raise ValueError("no model loader node found in the workflow; set job.model_node")


def _prompt_entry(node: dict):
    """The positive conditioning link of a sampler or guider, or ``None``."""
    ins = node.get("inputs", {})
    if _is_link(ins.get("positive")):
        return ins["positive"]
    if "guider" in str(node.get("class_type", "")).lower():
        for k in ("conditioning", "cond1"):  # cond1: DualCFGGuider, whose cond2 is the reference one
            if _is_link(ins.get(k)):
                return ins[k]
    return None


def _walk_inputs(ins: dict, side: str, wide: bool) -> list[str]:
    """The nodes the prompt walk goes to from a node: only its conditioning inputs when it has any, so a mask or
    control image made by a text-driven detector is not followed. ``wide`` follows every input. A node that carries
    both conditionings (ControlNetApplyAdvanced) is left on the side the walk is on, and an input named exactly
    ``positive`` goes before extra ones (``positive_pose`` of WanAnimate2ToVideo). Same rule as ``walkInputs`` in the
    Model Merger's grid/template.ts."""
    links = [(k.lower(), str(v[0])) for k, v in ins.items() if _is_link(v) and k not in _NOT_TEXT]
    other = "negative"
    if side == "negative":  # without a negative input the node gives its positive conditioning on both outputs
        other = "positive" if any(k.startswith("negative") for k, _ in links) else None
    mine = [(k, n) for k, n in links if other is None or not k.startswith(other)]
    main = [(k, n) for k, n in mine if k == side]
    cond = [] if wide else main or [(k, n) for k, n in mine if _COND_KEY.match(k)]
    return [n for _, n in cond or mine]


def _trace_text_inputs(workflow: dict, starts, side="positive") -> list[tuple[str, str]]:
    """The prompt inputs (a string or a link) of every text encoder upstream of the ``starts`` links, nearest first."""
    for wide in (False, True):
        queue, seen, found = [str(link[0]) for link in starts], set(), []
        while queue:
            nid = queue.pop(0)
            node = workflow.get(nid)
            if nid in seen or not node:
                continue
            seen.add(nid)
            if side == "negative" and node.get("class_type") == "ConditioningZeroOut":
                continue
            ins = node.get("inputs", {})
            texts = [k for k in TEXT_KEYS if isinstance(ins.get(k), str) or _is_link(ins.get(k))]
            if texts:
                found += [(nid, k) for k in texts]
            else:
                queue += _walk_inputs(ins, side, wide)
        if found:
            return found
    return []


def _text_place(workflow: dict, nid: str, key: str) -> tuple[str, str]:
    """Where the prompt of encoder input ``key`` is written: into a plain text box that only this encoder reads, else
    into the input itself (a link there is replaced)."""
    v = workflow[nid]["inputs"][key]
    if _is_link(v):
        src = str(v[0])
        box = workflow.get(src, {}).get("inputs", {})
        readers = {n for n, node in workflow.items()
                   for w in node.get("inputs", {}).values() if _is_link(w) and str(w[0]) == src}
        if len(box) == 1 and readers == {nid}:
            k, text = next(iter(box.items()))
            if k in TEXT_KEYS and isinstance(text, str):
                return src, k
    return nid, key


def patch_workflow(workflow: dict, *, prompt: str | None = None, seed: int | None = None,
                   steps: int | None = None, model_name: str | None = None, model_node=None):
    """Return ``(patched_copy, info)``; see the module docstring for the heuristics."""
    wf = copy.deepcopy(workflow)
    info = {"model_node": None, "text_inputs": [], "seed_inputs": [], "steps_inputs": [], "notes": []}
    if model_name is not None:
        nid, key = find_model_loader(wf, model_node)
        wf[nid]["inputs"][key] = model_name
        info["model_node"] = nid
        info["model_input"] = key
    if prompt is not None:
        entries = [(node, link) for node in wf.values() if (link := _prompt_entry(node))]
        # Nodes on the way (ControlNetApplyAdvanced) have a positive input too; a sampler or guider also has a model.
        samplers = [e for e in entries if _is_link(e[0]["inputs"].get("model"))]
        found = _trace_text_inputs(wf, [link for _, link in samplers or entries])
        if not found:
            starts = [n["inputs"]["negative"] for n in wf.values() if _is_link(n.get("inputs", {}).get("negative"))]
            negative = set(_trace_text_inputs(wf, starts, "negative"))
            for nid in sorted(wf, key=natural_key):
                ins = wf[nid].get("inputs", {})
                if "textencode" in str(wf[nid].get("class_type", "")).lower() and isinstance(ins.get("text"), str):
                    if (nid, "text") not in negative:
                        found.append((nid, "text"))
            if found:
                info["notes"].append("no sampler positive input found; replaced every non-negative text encoder")
        if not found:
            raise ValueError("no prompt text input could be located in the workflow")
        found = list(dict.fromkeys(_text_place(wf, nid, k) for nid, k in found))
        for nid, k in found:
            wf[nid]["inputs"][k] = prompt
        info["text_inputs"] = found
    for nid, node in wf.items():
        ins = node.get("inputs", {})
        for k in SEED_KEYS:
            if seed is not None and isinstance(ins.get(k), int) and not isinstance(ins.get(k), bool):
                ins[k] = int(seed)
                info["seed_inputs"].append((nid, k))
        if steps is not None and isinstance(ins.get("steps"), int) and not isinstance(ins.get("steps"), bool):
            ins["steps"] = int(steps)
            info["steps_inputs"].append((nid, "steps"))
    return wf, info


def register_job_files(files: dict) -> None:
    """Make ComfyUI search the folders holding the job's model and extra files, and find exactly these files.

    ComfyUI takes the first folder that has the name, so a folder moves to the front when another file with the same
    name would be loaded. ``ValueError`` when no order of the folders finds every file.
    """
    model = Path(files["model"])
    wanted = [("diffusion_models", model, model.name), ("checkpoints", model, model.name)]
    for ef in files.get("extra_files", []):
        wanted.append((ef["comfy_folder"], Path(ef["path"]), str(ef.get("name") or Path(ef["path"]).name)))
    for folder, path, _ in wanted:
        comfy_env.register_folder(folder, path.parent)
    for _ in wanted:  # moving one folder can hide a file of another, which then moves in the next round
        hidden = [(folder, path) for folder, path, _ in wanted if comfy_env.loaded_instead(folder, path.name, path)]
        if not hidden:
            return
        for folder, path in hidden:
            comfy_env.register_folder(folder, path.parent, first=True)
    for folder, path, name in wanted:
        other = comfy_env.loaded_instead(folder, path.name, path)
        # a name with a sub-folder can still be exact where the bare file name is not
        if other and (name == path.name or comfy_env.loaded_instead(folder, name, path)):
            raise ValueError(f"ComfyUI would load {other} instead of {path}: several files have the name "
                             f"{path.name}. Rename one of them, or move it out of the ComfyUI model folders.")


def rejection_message(error, node_errors, custom_nodes_loaded: bool) -> str:
    """ComfyUI's reason for refusing a workflow; a missing node type says how to get it."""
    if isinstance(error, dict) and error.get("type") == "missing_node_type":
        extra = error.get("extra_info") or {}
        cls = extra.get("class_type") or "?"
        title = extra.get("node_title") or cls
        nid = extra.get("node_id") or "?"
        if not custom_nodes_loaded:
            return (f"workflow rejected by ComfyUI: node {nid} ({title}, class {cls}) comes from a custom node pack, "
                    "and custom nodes are not loaded. Turn on 'Load my custom nodes' on the Server page "
                    "and measure again, or remove that node from the workflow.")
        return (f"workflow rejected by ComfyUI: node {nid} ({title}, class {cls}) is not installed in this ComfyUI "
                "(or its node pack failed to load). Install the node pack, or remove that node from the workflow.")
    if isinstance(error, dict) and error.get("type") == "prompt_outputs_failed_validation" and isinstance(node_errors, dict):
        messages = []
        file_inputs = {"lora_name", "unet_name", "vae_name", "clip_name", "ckpt_name", "tiny_vae", "model_name", "image"}
        for nid in sorted(node_errors, key=str):
            node = node_errors[nid]
            if not isinstance(node, dict):
                continue
            for problem in node.get("errors", []):
                extra = problem.get("extra_info") or {}
                name = extra.get("input_name") or "?"
                prefix = f"node {nid} ({node.get('class_type') or '?'}): "
                if problem.get("type") == "value_not_in_list" and (name.endswith("_name") or name in file_inputs):
                    messages.append(prefix + f"{name} '{extra.get('received_value')}' is not on this machine")
                else:
                    messages.append(prefix + f"{name}: {problem.get('details') or problem.get('message') or ''}")
        if messages:
            return "workflow rejected by ComfyUI: " + "; ".join(messages)
    return f"workflow rejected by ComfyUI: {error} {node_errors}"


# --- running a workflow in-process ---------------------------------------------------------------
class WorkflowRunner:
    """Runs API-format prompts with ComfyUI's own executor, without a server."""

    def __init__(self, work_dir):
        comfy_env.ensure(init_nodes=True)
        import execution
        import folder_paths

        self.work_dir = Path(work_dir)
        (self.work_dir / "output").mkdir(parents=True, exist_ok=True)
        (self.work_dir / "temp").mkdir(parents=True, exist_ok=True)
        folder_paths.set_output_directory(str(self.work_dir / "output"))
        folder_paths.set_temp_directory(str(self.work_dir / "temp"))
        self._execution = execution
        self.executor = execution.PromptExecutor(
            comfy_env._server, cache_type=execution.CacheType.CLASSIC,
            cache_args={"lru": 0, "ram": 0, "ram_inactive": 0},
        )

    def run(self, prompt: dict) -> dict:
        """Execute; returns the history outputs. Raises ``RuntimeError`` on failure."""
        pid = str(uuid.uuid4())
        valid, error, outputs, node_errors = asyncio.run(self._execution.validate_prompt(pid, prompt, None))
        if not valid:
            raise RuntimeError(rejection_message(error, node_errors, comfy_env.state().get("custom_nodes", False)))
        self._last_prompt = prompt
        self._last_pid = pid
        res = self.executor.execute(prompt, pid, {}, outputs)
        # ComfyUI since 2026-12 returns a PromptRun holding the result; older ones keep it on the executor
        state = res if hasattr(res, "success") else self.executor
        if not state.success:
            msgs = [d for (e, d) in state.status_messages if e == "execution_error"]
            detail = msgs[-1] if msgs else "unknown error"
            raise RuntimeError(f"workflow failed: {detail}")
        return (getattr(state, "history_result", None) or {}).get("outputs", {})

    def reset(self) -> None:
        self.executor.reset()

    def release(self) -> None:
        """Drop everything the executor keeps alive (node output caches, last history result)."""
        self.executor.reset()
        self._last_prompt = None
        if hasattr(self.executor, "history_result"):
            self.executor.history_result = {}

    def invalidate_downstream(self, loader_ids) -> int:
        """Forget the cached outputs of every node fed (directly or not) by one of ``loader_ids``.

        The loaders themselves, and everything that does not depend on them (the text encoder and
        its conditioning), stay cached, so the next run reuses the loaded model and encoder but
        really executes the sampler again, even if its patched inputs equal an earlier run's.
        Returns how many cache entries were dropped.
        """
        prompt = getattr(self, "_last_prompt", None)
        if not prompt:
            return 0
        consumers: dict[str, set] = {}
        for nid, node in prompt.items():
            for v in (node.get("inputs") or {}).values():
                if _is_link(v):
                    consumers.setdefault(str(v[0]), set()).add(str(nid))
        down, stack = set(), [str(x) for x in loader_ids]
        while stack:
            for c in consumers.get(stack.pop(), ()):
                if c not in down:
                    down.add(c)
                    stack.append(c)
        # ComfyUI since 2026-12 binds cache keys per prompt through a context variable that is only
        # set inside the executor's own event loop; bind it to the last prompt while dropping entries
        # (the binding stays readable until the next prompt binds). Older ComfyUI has no such variable.
        token = var = None
        try:
            from comfy_execution.utils import current_prompt_id as var

            token = var.set(getattr(self, "_last_pid", None))
        except Exception:
            var = None
        dropped = 0
        try:
            for cache in self.executor.caches.all:
                if not getattr(cache, "initialized", False):
                    continue
                keys = getattr(cache, "cache_key_set", None)
                if keys is None:
                    continue
                for nid in down:
                    try:
                        key = keys.get_data_key(nid)
                    except Exception:
                        continue
                    if cache.cache.pop(key, None) is not None:
                        dropped += 1
        finally:
            if var is not None and token is not None:
                var.reset(token)
        return dropped


def execute_run(runner, collector, workflow: dict, model_node, label: str) -> dict:
    """Run one patched workflow; the sampler must really run, and the loaded model is kept.

    Raises ``RuntimeError`` if the run evaluated the model zero times (a result served from the
    executor cache would otherwise be recorded as if it had been captured).
    """
    before = collector.groups_seen
    collector.begin_run()
    try:
        outputs = runner.run(workflow)
    finally:
        collector.end_run()
    if model_node is not None:
        runner.invalidate_downstream([model_node])
    if collector.groups_seen == before:
        raise RuntimeError(
            f"{label}: the workflow ran but never evaluated the model (its result came from the executor "
            "cache), so nothing was captured. Check that the sampler is connected to the model loader.")
    return outputs


def release_models(runner=None, collector=None, *, strict: bool = False) -> list[str]:
    """Free every model this process loaded and return the list of steps that failed.

    Order matters: the sampling probe and hooks go first, then the executor's references, then
    the collection, then ComfyUI's own unload and cache flush, then a last collection, then a
    check that ComfyUI no longer lists a loaded model. Every step is guarded and every failure
    is printed as one warning line, so clean-up never masks the exception that led here.

    With ``strict`` (use it when no exception is in flight) a failed step, or a model still
    listed by ComfyUI, raises ``RuntimeError``: the next stage would load a second copy.
    """
    errors: list[str] = []

    def step(name, fn):
        try:
            fn()
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")
            print(f"mqo: warning: releasing models: {name} failed: {type(e).__name__}: {e}",
                  file=sys.stderr, flush=True)

    def unload():
        import comfy.model_management as mm

        mm.unload_all_models()

    def empty_cache():
        import comfy.model_management as mm

        mm.soft_empty_cache()

    def nothing_left():
        import comfy.model_management as mm

        n = len(mm.current_loaded_models)
        if n:
            raise RuntimeError(f"{n} model(s) are still loaded in comfy.model_management")

    step("remove the sampling probe", Probe.uninstall)
    if collector is not None:
        step("remove the hooks", collector.close)
    if runner is not None:
        step("drop the executor caches", runner.release)
    step("garbage collection", gc.collect)
    step("unload models", unload)
    step("empty the device cache", empty_cache)
    step("second garbage collection", gc.collect)
    step("check that no model is loaded", nothing_left)
    if strict and errors:
        raise RuntimeError("could not free all models before the next stage: " + "; ".join(errors))
    return errors


# --- reservoirs and hooks -----------------------------------------------------------------------
class Reservoir:
    """Row-uniform sample of up to ``cap`` rows from a stream of batches (Algorithm R).

    Row ``g`` (0-based over the whole stream) goes to slot ``g`` while the buffer is not full,
    afterwards to slot ``r = floor(U * (g + 1))`` if ``r < cap``. Several rows of one batch
    that pick the same slot are resolved in stream order (the last wins), exactly as if the
    rows had arrived one by one. Every row also keeps the id of the call it came from and that
    call's full-activation amax.
    """

    def __init__(self, cap: int, width: int, gen: torch.Generator):
        self.cap, self.width, self.gen = cap, width, gen
        self.buf = torch.empty((cap, width), dtype=torch.bfloat16)
        self.call = torch.zeros(cap, dtype=torch.int64)
        self.amax = torch.zeros(cap, dtype=torch.float32)
        self.filled = 0
        self.seen = 0

    def plan(self, n: int) -> dict:
        """Account for ``n`` new rows; returns ``{slot: row index in the batch}`` to write."""
        if n <= 0:
            return {}
        g = self.seen + torch.arange(n, dtype=torch.float64)
        r = (torch.rand(n, generator=self.gen, dtype=torch.float64) * (g + 1)).long()
        fill = g < self.cap
        slots = torch.where(fill, g.long(), r)
        accepted = (fill | (r < self.cap)).nonzero().flatten().tolist()
        out = {}
        slot_list = slots.tolist()
        for j in accepted:  # stream order: later rows overwrite earlier ones
            out[slot_list[j]] = j
        self.seen += n
        self.filled = min(self.cap, self.seen)
        return out

    def add(self, rows: torch.Tensor, call: int = 0, amax: float = 0.0) -> None:
        for slot, j in self.plan(rows.shape[0]).items():
            self.buf[slot] = rows[j]
            self.call[slot] = call
            self.amax[slot] = amax

    def data(self) -> torch.Tensor:
        return self.buf[: self.filled]


class LayerStats:
    def __init__(self, name: str, in_features: int):
        self.name = name
        self.in_features = in_features
        self.calls = 0
        self.tokens_sum = 0
        self.token_samples: list[int] = []
        self.buckets: dict[int, Reservoir] = {}


def capture_groups(steps: int, samples: int) -> list[int]:
    """Group indices (0-based within a sampling pass) to capture: ``samples`` spread over ``steps``."""
    steps, samples = max(1, int(steps)), max(1, int(samples))
    if samples >= steps:
        return list(range(steps))
    if samples == 1:
        return [steps // 2]
    return sorted({round(i * (steps - 1) / (samples - 1)) for i in range(samples)})


def map_module_names(module_names, file_names) -> tuple[dict, str]:
    """Map module names to state-dict layer names; returns ``(mapping, prefix_used)``."""
    wanted = set(file_names)
    best, best_p = {}, ""
    for p in KNOWN_PREFIXES:
        m = {mn: p + mn for mn in module_names if (p + mn) in wanted}
        if len(m) > len(best):
            best, best_p = m, p
    return best, best_p


class Collector:
    """Gathers input rows, call counts and step timings from hooked modules."""

    def __init__(self, layer_names, *, max_tokens_per_layer: int = 512, timestep_samples: int = 4,
                 steps: int = 8, seed: int = 0, min_fraction: float = 0.5):
        self.layer_names = list(layer_names)
        self.min_fraction = float(min_fraction)
        self.max_tokens = int(max_tokens_per_layer)
        self.samples = max(1, int(timestep_samples))
        self.cap_bucket = max(1, math.ceil(self.max_tokens / self.samples))
        self.capture = capture_groups(steps, self.samples)
        self.gen = torch.Generator().manual_seed(int(seed))
        self.stats: dict[str, LayerStats] = {}
        self.handles: list = []
        self.attached: dict[int, object] = {}  # id -> weakref
        self._seen: dict[int, object] = {}  # id -> weakref
        self._bucket = 0
        self.ignored_models = 0
        self.unmapped_hits = 0
        self.mapped_prefix = None
        # timing / grouping state
        self.run_index = -1
        self._key = None
        self._group_idx = -1
        self._group_ms = 0.0
        self._group_capturing = False
        self._t_start = 0.0
        self.group_log: list[dict] = []  # {"run", "idx", "ms", "captured"}
        self.groups_total = 0
        self.capturing = False
        # offload reading of the group in progress, and the timing-only run (see begin_timing_run)
        self._group_off = None
        self._group_size = None
        self._group_off_unknown = False
        self.hooks_enabled = True
        self.timing_only = False
        self.timing_log: list[dict] = []
        self.timing_groups = 0
        # sampling VRAM (opt-in, used by verify; calibration never resets the CUDA peak counter)
        self.track_vram = False
        self._whole_peak = 0  # max of the peaks read before each reset (the true whole-workflow peak)
        self._ev_start = 0
        self._ev_n = 0
        self._ev_peak = 0
        self._ev_working = 0
        self._ev_weights = 0
        self._ev_diff = 0
        self._ev_model = 0
        self._ev_off = 0
        self._ev_unknown = False
        self._ev_failed = False

    @property
    def groups_seen(self) -> int:
        """Groups of every kind, including the timing run's (``groups_total`` excludes those)."""
        return self.groups_total + self.timing_groups

    # -- attaching hooks
    def attach(self, model: torch.nn.Module, min_fraction: float | None = None) -> int:
        """Hook the ``nn.Linear`` modules of ``model`` that match layers of the job's model file.

        Returns how many were hooked; a model matching fewer than ``min_fraction`` of the file's
        layers is left alone. Module names are mapped to state-dict names by trying the usual
        ComfyUI prefixes and taking the best match.
        """
        min_fraction = self.min_fraction if min_fraction is None else min_fraction
        linear = {}
        for n, m in model.named_modules():
            w = getattr(m, "weight", None)
            if n and isinstance(m, torch.nn.Linear) and isinstance(w, torch.Tensor) and w.dim() == 2:
                linear[n] = m
        mapping, prefix = map_module_names(linear.keys(), self.layer_names)
        if not self.layer_names or not mapping or len(mapping) < min_fraction * len(self.layer_names):
            self.ignored_models += 1
            return 0
        self.mapped_prefix = prefix
        self.attached[id(model)] = weakref.ref(model)
        for mn, fname in mapping.items():
            st = self.stats.get(fname)
            if st is None:
                st = self.stats[fname] = LayerStats(fname, int(linear[mn].weight.shape[1]))
            h = linear[mn].register_forward_pre_hook(self._make_hook(st), with_kwargs=True)
            self.handles.append(h)
        return len(mapping)

    def maybe_attach(self, model: torch.nn.Module) -> int:
        """Attach once per model object (a model that does not match is not retried).

        Only weak references are kept, so a model ComfyUI unloads can be freed.
        """
        if not self.hooks_enabled:
            return 0
        key = id(model)
        if key in self._seen:
            return 0
        self._seen[key] = weakref.ref(model, lambda _r, k=key: self._seen.pop(k, None))
        return self.attach(model)

    def _make_hook(self, st: LayerStats):
        def hook(module, args, kwargs):
            x = args[0] if args else next(iter(kwargs.values()), None)
            if not isinstance(x, torch.Tensor) or x.dim() < 2 or x.shape[-1] != st.in_features:
                return None
            n = x.numel() // st.in_features
            st.calls += 1
            st.tokens_sum += n
            if len(st.token_samples) < 64:
                st.token_samples.append(n)
            if not self.capturing or n == 0:
                return None
            b = self._bucket
            res = st.buckets.get(b)
            if res is None:
                res = st.buckets[b] = Reservoir(self.cap_bucket, st.in_features, self.gen)
            with torch.inference_mode():
                x2 = x.detach().reshape(n, st.in_features)
                amax = float(x2.abs().amax())  # the whole call's activation amax (nvfp4 tensor scale)
                plan = res.plan(n)
                if plan:
                    srcs = sorted(set(plan.values()))
                    pos = {j: i for i, j in enumerate(srcs)}
                    rows = x2.index_select(0, torch.tensor(srcs, device=x2.device)).to(torch.bfloat16).cpu()
                    for slot, j in plan.items():
                        res.buf[slot] = rows[pos[j]]
                        res.call[slot] = st.calls
                        res.amax[slot] = amax
            return None

        return hook

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.attached.clear()
        self._seen.clear()

    def begin_timing_run(self) -> None:
        """Switch to the timing-only run: hooks removed, no capture, groups go to ``timing_log``.

        ``_seen`` / ``attached`` are kept and ``hooks_enabled`` goes off, so ``maybe_attach`` cannot
        hook the model again. Layer stats, ``groups_total`` and the shards stay as they are.
        """
        self._finalize_group()
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.hooks_enabled = False
        self.timing_only = True
        self.capturing = False

    def note_offload(self, offloaded, model_bytes) -> None:
        """Record a ModelPatcher reading for the group in progress (maximum over its calls).

        ``offloaded=None`` is an unreadable call: the whole group's reading becomes unknown.
        """
        if self._key is None:
            return
        if offloaded is None:
            self._group_off_unknown = True
            return
        self._group_off = offloaded if self._group_off is None else max(self._group_off, offloaded)
        if model_bytes is not None:
            self._group_size = model_bytes if self._group_size is None else max(self._group_size, model_bytes)

    # -- group bookkeeping
    def begin_run(self) -> None:
        self._finalize_group()
        self.run_index += 1
        self._key = None
        self._group_idx = -1

    def end_run(self) -> None:
        self._finalize_group()
        self._key = None

    def _finalize_group(self) -> None:
        if self._key is not None:
            entry = {"run": self.run_index, "idx": self._group_idx, "ms": self._group_ms,
                     "captured": self._group_capturing,
                     "offloaded": None if self._group_off_unknown else self._group_off,
                     "model_bytes": self._group_size}
            if self.timing_only:
                self.timing_log.append(entry)
                self.timing_groups += 1
            else:
                self.group_log.append(entry)
                self.groups_total += 1
        self._key = None
        self._group_off = None
        self._group_size = None
        self._group_off_unknown = False
        self._group_ms = 0.0
        self.capturing = False
        self._group_capturing = False

    def call_start(self, t_value) -> None:
        if self._key is None or t_value != self._key:
            prev = self._key
            self._finalize_group()
            if (isinstance(prev, (int, float)) and isinstance(t_value, (int, float))
                    and t_value > prev + 1e-9):  # prev is a ("call", n) tuple after a None timestep
                self._group_idx = 0  # timesteps went up: a new sampling pass
            else:
                self._group_idx += 1
            # a call without a timestep is a group of its own; groups_seen also advances in the
            # timing run, so the key is unique in both modes
            self._key = t_value if t_value is not None else ("call", self.groups_seen)
            self._group_ms = 0.0
        if not self.timing_only and self._group_idx in self.capture:
            self.capturing = True
            self._group_capturing = True
            self._bucket = self.capture.index(self._group_idx)
        self._t_start = time.perf_counter()

    def call_end(self) -> None:
        self._group_ms += (time.perf_counter() - self._t_start) * 1000.0

    # -- sampling VRAM (plain ints in, so it can be tested without CUDA)
    def vram_begin(self, prev_peak: int, start_alloc: int) -> None:
        """Before an evaluation: ``prev_peak`` is the CUDA peak read just before it was reset."""
        self._whole_peak = max(self._whole_peak, int(prev_peak))
        self._ev_start = int(start_alloc)

    def vram_end(self, peak: int, loaded: int | None, size: int | None, counted: bool = True) -> None:
        """After an evaluation: its peak, and the patcher's ``loaded_size``/``model_size`` (None: unreadable).

        An evaluation that raised (``counted=False``) only contributes to the whole-workflow peak.
        """
        peak = int(peak)
        self._whole_peak = max(self._whole_peak, peak)
        if not counted:
            return
        working = max(0, peak - self._ev_start)
        self._ev_n += 1
        self._ev_peak = max(self._ev_peak, peak)
        self._ev_working = max(self._ev_working, working)
        if loaded is None or size is None:
            self._ev_unknown = True
            return
        loaded, size = int(loaded), int(size)
        self._ev_weights = max(self._ev_weights, loaded)
        self._ev_diff = max(self._ev_diff, loaded + working)
        self._ev_model = max(self._ev_model, size)
        self._ev_off = max(self._ev_off, max(0, size - loaded))

    def vram_failed(self) -> None:
        """An evaluation could not be measured: the sampling record would be incomplete, so drop it."""
        self._ev_failed = True

    def whole_peak(self, final_peak: int | None) -> int:
        """The whole-workflow peak: the running maximum folded with the counter's current value."""
        return max(self._whole_peak, int(final_peak or 0))

    def vram_summary(self) -> dict | None:
        """The sampling-VRAM record for verify.json, or None when no evaluation, or not every one, was measured."""
        if not self._ev_n or self._ev_failed:
            return None
        k = not self._ev_unknown
        return {"peak_bytes": self._ev_peak, "working_bytes": self._ev_working,
                "weights_bytes": self._ev_weights if k else None,
                "diffusion_bytes": self._ev_diff if k else None,
                "model_bytes": self._ev_model if k else None,
                "offloaded_bytes": self._ev_off if k else None}

    # -- results
    def _baseline_groups(self) -> list[dict]:
        """The groups the baseline is averaged from: the timing run's, else the uncaptured ones."""
        self._finalize_group()
        if self.timing_log:
            groups = list(self.timing_log)
            return groups[1:] if len(groups) > 1 else groups  # the first group carries warm-up
        groups = [g for g in self.group_log if not g["captured"]]
        if len(groups) > 1 and self.group_log and not self.group_log[0]["captured"]:
            groups = groups[1:]  # the first group carries warm-up / lazy loading
        return groups

    def baseline_step_ms(self) -> float | None:
        groups = self._baseline_groups()
        return sum(g["ms"] for g in groups) / len(groups) if groups else None

    def baseline_offload(self) -> tuple[int | None, int | None]:
        """``(offloaded_bytes, model_bytes)``: the maximum over the baseline's groups.

        The offloaded value is None (unknown) if any of those groups has no reading: a known zero
        must not hide a group that may have been streaming.
        """
        groups = self._baseline_groups()
        off = [g.get("offloaded") for g in groups]
        size = [g["model_bytes"] for g in groups if g.get("model_bytes") is not None]
        known = bool(off) and all(o is not None for o in off)
        return (max(off) if known else None), (max(size) if size else None)

    def finish(self, shard_dir: Path) -> dict:
        """Write shards and return the per-layer meta."""
        self._finalize_group()
        shard_dir = Path(shard_dir)
        (shard_dir / "shards").mkdir(parents=True, exist_ok=True)
        layers = {}
        groups = max(1, self.groups_total)
        for i, name in enumerate(sorted(self.stats, key=natural_key)):
            st = self.stats[name]
            xs, bs, cs, ams = [], [], [], []
            for b in sorted(st.buckets):
                r = st.buckets[b]
                d = r.data()
                xs.append(d)
                bs.append(torch.full((d.shape[0],), b, dtype=torch.int16))
                cs.append(r.call[: r.filled] + b * 1_000_000_000)  # unique across buckets
                ams.append(r.amax[: r.filled])
            fname = None
            rows = 0
            if xs:
                x = torch.cat(xs, 0)
                rows = int(x.shape[0])
                fname = f"shards/{i:04d}.pt"
                torch.save({"name": name, "x": x.contiguous(), "bucket": torch.cat(bs, 0),
                            "call": torch.cat(cs, 0), "amax": torch.cat(ams, 0)}, shard_dir / fname)
            toks = sorted(st.token_samples)
            layers[name] = {
                "file": fname, "rows": rows, "in_features": st.in_features, "calls": st.calls,
                "calls_per_step": (st.calls / groups) if st.calls else 0,
                "tokens_per_call": toks[len(toks) // 2] if toks else 0,
            }
        return layers


def read_offload(model) -> tuple[int, int] | None:
    """``(offloaded_bytes, model_bytes)`` of the ModelPatcher running ``model``, or None if unknown.

    Same arithmetic as ComfyUI's ``LoadedModel.model_offloaded_memory``: ``model_size()`` minus
    ``loaded_size()`` (dynamic patchers override ``loaded_size`` to add their VBAR-resident
    bytes). Both are cheap reads of cached numbers and change no state. The two are not exactly
    the same measure (``model_size`` is the size of every module's tensors, ``loaded_size`` counts
    the weights placed on the load device), hence the result is clamped at zero; it is an
    estimate of how much is streamed, not an exact count. Fails soft: any problem gives None.
    """
    r = read_sizes(model)
    return None if r is None else (max(0, r[1] - r[0]), r[1])


def read_sizes(model) -> tuple[int, int] | None:
    """``(loaded_bytes, model_bytes)`` of the ModelPatcher running ``model``, or None if unknown."""
    try:
        patcher = getattr(model, "current_patcher", None)
        if patcher is None:
            return None
        size = int(patcher.model_size())
        loaded = int(patcher.loaded_size())
        if size <= 0:
            return None
        return loaded, size
    except Exception:
        return None


def _vram_before(col, device) -> bool:
    """Fold the CUDA peak so far into the collector, reset it, note the allocation. Never raises."""
    try:
        prev = int(torch.cuda.max_memory_allocated(device))
        col.vram_begin(prev, int(torch.cuda.memory_allocated(device)))  # kept before the counter is cleared
        torch.cuda.reset_peak_memory_stats(device)
        return True
    except Exception:
        col.vram_failed()
        return False


def _vram_after(col, model, device, ok: bool) -> None:
    """Record the finished evaluation (peak, patcher sizes). Never raises, so it cannot mask an error."""
    try:
        peak = int(torch.cuda.max_memory_allocated(device))
        r = read_sizes(model) if ok else None
        col.vram_end(peak, r[0] if r else None, r[1] if r else None, counted=ok)
    except Exception:
        col.vram_failed()


class Probe:
    """Wraps ``BaseModel.apply_model`` so a :class:`Collector` sees every model evaluation.

    With no active collector, ``sensitivity`` (a :class:`mqo.sensitivity.SensitivityTest`) may be
    set: its ``before`` runs ahead of the normal call (it arms the hook that reads the raw
    ``diffusion_model`` output of a call it will measure), its ``after`` runs after it with the
    model, the inputs, the output and the unwrapped ``apply_model``. The normal output is always
    what is returned.
    """

    active: Collector | None = None
    sensitivity = None
    _orig = None

    @classmethod
    def install(cls) -> None:
        import comfy.model_base as mb

        if cls._orig is not None:
            return
        orig = mb.BaseModel.apply_model
        cls._orig = orig

        def apply_model(self, x, t, *args, **kwargs):
            col = Probe.active
            if col is None:
                sens = Probe.sensitivity
                if sens is None:
                    return orig(self, x, t, *args, **kwargs)
                ticket = sens.before(self, x, t, args, kwargs)
                try:
                    out = orig(self, x, t, *args, **kwargs)
                finally:
                    if ticket is not None:
                        ticket.disarm()
                if ticket is not None:
                    sens.after(self, orig, x, t, args, kwargs, out, ticket)
                return out
            dm = getattr(self, "diffusion_model", None)
            if isinstance(dm, torch.nn.Module):
                col.maybe_attach(dm)
            tv = None
            try:
                tv = round(float(t.flatten()[0]), 6)
            except Exception:
                pass
            col.call_start(tv)
            armed = False
            if x.is_cuda:
                torch.cuda.synchronize(x.device)
                armed = col.track_vram and _vram_before(col, x.device)  # before the timed section
                col._t_start = time.perf_counter()
            ok = False
            try:
                out = orig(self, x, t, *args, **kwargs)
                ok = True
                return out
            finally:
                if x.is_cuda:
                    torch.cuda.synchronize(x.device)
                col.call_end()
                reading = read_offload(self)  # after call_end: not part of the timed section
                col.note_offload(*reading) if reading is not None else col.note_offload(None, None)
                if armed:
                    _vram_after(col, self, x.device, ok)

        mb.BaseModel.apply_model = apply_model

    @classmethod
    def uninstall(cls) -> None:
        if cls._orig is None:
            return
        import comfy.model_base as mb

        mb.BaseModel.apply_model = cls._orig
        cls._orig = None
        cls.active = None
        cls.sensitivity = None


# --- the calibration run -----------------------------------------------------------------------
def run_calibration(job: dict, job_dir, files: dict, out_dir, layers: list[dict]) -> dict:
    """Run the workflow for every calibration prompt/seed and write ``<out_dir>/calibration``.

    Args:
        job: the job dict (``workflow``, ``calibration``, ``model_node``).
        job_dir: folder of the job file (the workflow path is relative to it).
        files: ``{"model": Path, "extra_files": [...]}`` from ``mqo.sources.resolve_job_files``.
        out_dir: the run folder.
        layers: quantizable layers (inspect result) whose inputs to capture.

    Returns:
        The meta dict that is also written to ``calibration/meta.json``.
    """
    cal = job.get("calibration") or {}
    prompts = list(cal.get("prompts") or ["a photo"])
    seeds = list(cal.get("seeds") or [1])
    steps = int(cal.get("steps") or 8)
    from . import sensitivity

    sens_cfg = sensitivity.validate_config(job)  # ValueError before any model loads
    workflow = read_json(Path(job_dir) / job["workflow"])
    out_dir = Path(out_dir)
    cal_dir = out_dir / "calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    stale = cal_dir / sensitivity.FILE_NAME
    if stale.exists():
        stale.unlink()  # measure must never merge an earlier run's model-output test

    comfy_env.ensure(init_nodes=True)
    register_job_files(files)
    runner = WorkflowRunner(out_dir / "comfy_tmp")
    collector = Collector(
        [l["name"] for l in layers], max_tokens_per_layer=int(cal.get("max_tokens_per_layer", 512)),
        timestep_samples=int(cal.get("timestep_samples", 4)), steps=steps, seed=int(seeds[0]),
        min_fraction=0.0 if cal.get("allow_low_coverage") else 0.5,
    )
    Probe.install()
    Probe.active = collector
    notes: list[str] = []
    runs = []
    t0 = time.time()
    layer_meta: dict = {}

    def build_meta(baseline, off_bytes, model_bytes, release_errors=()) -> dict:
        """The calibration meta as far as known now (``notes`` is not changed)."""
        n = list(notes)
        n.extend(f"after calibration, releasing models reported: {e}" for e in release_errors)
        if collector.ignored_models:
            n.append(f"{collector.ignored_models} diffusion model(s) matched under half of the file's layers and were not hooked")
        missing = [l["name"] for l in layers if l["name"] not in layer_meta]
        if missing:
            n.append(f"{len(missing)} layers were never matched to a module of the loaded model (first: {missing[0]})")
        never = [k for k, m in layer_meta.items() if m["calls"] == 0]
        if never:
            n.append(f"{len(never)} hooked layers were never called by the workflow")
        coverage = {"matched": len(layer_meta), "total": len(layers),
                    "fraction": (len(layer_meta) / len(layers)) if layers else 0.0}
        n.append(f"hook coverage: {coverage['matched']} of {coverage['total']} quantizable layers matched to nn.Linear modules")
        return {
            "schema": "mqo/1", "kind": "calibration", "created": utc_now(),
            "steps": steps, "timestep_samples": collector.samples, "capture_groups": collector.capture,
            "max_tokens_per_layer": collector.max_tokens, "groups_total": collector.groups_total,
            "baseline_step_ms": baseline, "baseline_offloaded_bytes": off_bytes, "baseline_model_bytes": model_bytes,
            "name_prefix": collector.mapped_prefix, "runs": runs,
            "duration_s": time.time() - t0, "coverage": coverage, "layers": layer_meta, "notes": n,
        }

    try:
        n_runs = max(len(prompts), len(seeds))
        for i in range(n_runs):
            prompt, seed = prompts[i % len(prompts)], seeds[i % len(seeds)]
            wf, info = patch_workflow(workflow, prompt=prompt, seed=seed, steps=steps,
                                      model_name=Path(files["model"]).name, model_node=job.get("model_node"))
            for n in info["notes"]:
                if n not in notes:
                    notes.append(n)
            print(f"[mqo] calibration run {i + 1}/{n_runs} seed={seed}", flush=True)
            execute_run(runner, collector, wf, info["model_node"], f"calibration run {i + 1}/{n_runs}")
            runs.append({"seed": seed, "prompt": prompt, "text_inputs": info["text_inputs"]})
            # No runner.reset(): the executor cache keeps the loaded model and text encoder for
            # the next run, so there is one copy of each. The run's own garbage (reference
            # cycles inside ComfyUI) is collected now, not whenever the interpreter gets to it.
            gc.collect()
        layer_meta = collector.finish(cal_dir)  # captured data is on disk before the timing run
        for st in collector.stats.values():
            st.buckets.clear()  # the reservoirs are in the shards now; do not hold them during the timing run
        baseline = collector.baseline_step_ms()
        # A valid meta.json goes to disk first (baseline fields null): a crash or a RAM-guard exit during
        # the timing run must not lose a finished calibration. It is rewritten below.
        write_json(cal_dir / "meta.json", build_meta(None, None, None))
        refused = (not cal.get("allow_low_coverage")
                   and ((len(layer_meta) / len(layers)) if layers else 0.0) < 0.5)  # raised below anyway
        if bool((job.get("measure") or {}).get("benchmark")) and runs and baseline is None and not refused:
            print("[mqo] timing run (every group was captured, so no uncaptured group to time)", flush=True)
            try:
                wf, info = patch_workflow(workflow, prompt=prompts[0], seed=seeds[0], steps=steps,
                                          model_name=Path(files["model"]).name, model_node=job.get("model_node"))
                collector.begin_timing_run()
                execute_run(runner, collector, wf, info["model_node"], "timing run")
                gc.collect()
                baseline = collector.baseline_step_ms()
                notes.append("baseline step time comes from one extra run without activation capture "
                             "(every calibration group was a capture group)")
            except Exception as e:
                collector.timing_log.clear()
                baseline = None
                msg = f"timing run failed: {type(e).__name__}: {e}; no baseline step time"
                notes.append(msg)
                print(f"[mqo] warning: {msg}", file=sys.stderr, flush=True)
        off_bytes, model_bytes = collector.baseline_offload() if baseline is not None else (None, None)
        if sens_cfg is not None and runs and not refused:
            # The test is long: the baseline from the timing run goes to disk before it starts.
            write_json(cal_dir / "meta.json", build_meta(baseline, off_bytes, model_bytes))
            for h in collector.handles:  # layer stats are final; no capture hooks during the test
                h.remove()
            collector.handles.clear()
            collector.hooks_enabled = False
            Probe.active = None
            print(f"[mqo] model-output test: {sens_cfg['granularity']} targets, formats {sens_cfg['formats']}, "
                  f"{sens_cfg['steps']} step(s) x {sens_cfg['runs']} run(s)", flush=True)
            try:
                specs = []
                for i in range(sens_cfg["runs"]):
                    prompt, seed = prompts[i % len(prompts)], seeds[i % len(seeds)]
                    wf, info = patch_workflow(workflow, prompt=prompt, seed=seed, steps=steps,
                                              model_name=Path(files["model"]).name, model_node=job.get("model_node"))
                    specs.append({"workflow": wf, "model_node": info["model_node"], "seed": seed, "prompt": prompt})
                matched = [l for l in layers if l["name"] in layer_meta]
                sensitivity.run_in_calibration(sens_cfg, runner, specs, files["model"], matched, cal_dir, steps)
            except Exception as e:
                msg = (f"model-output test failed: {type(e).__name__}: {str(e)[:500]}; "
                       "the report has no model scores")
                notes.append(msg)
                print(f"[mqo] warning: {msg}", file=sys.stderr, flush=True)
            gc.collect()
    finally:
        # Never strict here: a model left over must not throw the finished calibration away before
        # meta.json is written, and measure reads one layer at a time. It is recorded as a note;
        # verify, which does load a second model, is strict.
        release_errors = release_models(runner, collector)
        del runner
    meta = build_meta(baseline, off_bytes, model_bytes, release_errors)
    coverage = meta["coverage"]
    write_json(cal_dir / "meta.json", meta)
    if coverage["fraction"] < 0.5 and not cal.get("allow_low_coverage"):
        raise RuntimeError(
            f"calibration hooked only {coverage['matched']} of {coverage['total']} quantizable layers "
            f"({coverage['fraction']:.0%}): the loaded model's module names do not match the file's layer "
            "names (or it is not built from nn.Linear). Set calibration.allow_low_coverage to proceed anyway."
        )
    return meta


def load_shard_full(cal_dir, layer_meta: dict):
    """The shard dict (``x``, ``bucket``, ``call``, ``amax``) of one layer, or ``None``."""
    if not layer_meta or not layer_meta.get("file"):
        return None
    return torch.load(Path(cal_dir) / layer_meta["file"], map_location="cpu", weights_only=True)


def load_shard(cal_dir, layer_meta: dict):
    """``x`` rows (``[N, in]`` bf16) of one layer from a calibration folder, or ``None``."""
    d = load_shard_full(cal_dir, layer_meta)
    return None if d is None else d["x"]
