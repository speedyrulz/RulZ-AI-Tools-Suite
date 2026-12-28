"""Reading and patching an API-format ComfyUI workflow. Standard library only: the engine (:mod:`mqo.calibrate`,
which describes the heuristics) and the app's guided New job (:mod:`mqo.app.guide`) share it."""

from __future__ import annotations

import copy
import re

# Sources that are not a path on this PC (used by :mod:`mqo.pipeline`).
_REMOTE_PREFIXES = ("hf:", "hf-bucket:", "civitai:", "http://", "https://")


def tidy_source(value):
    """A file or download address without what a copy and paste leaves around it: spaces, line ends and quotes."""
    return value.strip().strip('"').strip() if isinstance(value, str) else value


def tidy_sources(job: dict) -> dict:
    """A copy of the job with every ``source`` in it (model, extra and input files, compared models) tidied."""
    def item(x):
        return dict(x, source=tidy_source(x["source"])) if isinstance(x, dict) and "source" in x else x

    def items(x):
        return [item(i) for i in x] if isinstance(x, list) else x

    out = dict(job)
    if "model" in out:
        out["model"] = item(out["model"])
    for key in ("extra_files", "input_files"):
        if key in out:
            out[key] = items(out[key])
    if isinstance(out.get("compare"), dict) and "models" in out["compare"]:
        out["compare"] = dict(out["compare"], models=items(out["compare"]["models"]))
    return out

TEXT_KEYS = ("text", "prompt", "text_g", "text_l",  # below: Flux, SD3, HiDream, Kandinsky 5, HunyuanDiT, Lumina 2
             "clip_l", "clip_g", "t5xxl", "llama", "qwen25_7b", "bert", "mt5xl", "user_prompt")
# Inputs the walk to the prompt text never follows: they lead to a model file, not to a prompt.
_NOT_TEXT = ("model", "clip", "vae")
# Inputs that carry a conditioning: positive, negative_A, conditioning_to, cond1 (but not a switch's ``condition``).
_COND_KEY = re.compile(r"(positive|negative|cond(?!ition(?!ing)))", re.I)
SEED_KEYS = ("seed", "noise_seed")
LOADER_KEYS = ("unet_name", "ckpt_name", "diffusion_model_name", "model_name")
_LOADER_CLASS = re.compile(r"(unet|checkpoint|diffusion_?model)\w*loader|loader\w*(unet|checkpoint|diffusion)", re.I)


def natural_key(name: str):
    """The same as :func:`mqo.inspect_model.natural_key`, which cannot be imported without torch."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]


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
