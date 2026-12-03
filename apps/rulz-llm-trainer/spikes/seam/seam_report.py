"""Per-family evidence for _research/llm-trainer-m0/seam.md. CPU only, tiny random models, no downloads.

Rerun (from apps/rulz-llm-trainer):
  CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 .venv/Scripts/python spikes/seam/seam_report.py
Writes spikes/seam/seam_report.json and prints a short summary.
"""
from __future__ import annotations

import importlib
import json
import os
import pathlib
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import checks as C  # noqa: E402
import families as F  # noqa: E402
from layerseam import (DeviceMover, LayerSeam, SeamOwner, _describe, expert_params, find_decoder,  # noqa: E402
                       foreign_tensors, kernel_state, linear_names, plain_tensor_attributes, resolved_kernel_functions,
                       tail_modules)
from rulzllm.common.checkpointing import set_kept_blocks  # noqa: E402


def _shape_expr(shape, seq, batch=2):
    out = []
    for d in shape:
        out.append("S" if d == seq else ("B" if d == batch and len(shape) > 1 and out == [] else str(d)))
    return "[" + ", ".join(out) + "]"


def _summarize(desc, seq):
    """Compact text for a _describe() tree, with S for the sequence length."""
    if isinstance(desc, dict):
        if "tensor" in desc:
            return f"{desc['dtype']}{_shape_expr(desc['tensor'], seq)}{' grad' if desc['grad'] else ''}"
        if "tuple" in desc:
            return "(" + ", ".join(_summarize(x, seq) for x in desc["tuple"]) + ")"
        if "list" in desc:
            return "[" + ", ".join(_summarize(x, seq) for x in desc["list"]) + "]"
        if "mapping" in desc:
            inner = ", ".join(f"{k}: {_summarize(v, seq)}" for k, v in desc["items"].items())
            return f"{desc['mapping']}{{{inner}}}"
        if "object" in desc:
            return desc["object"]
    return repr(desc)


def _ids(desc, out=None):
    out = [] if out is None else out
    if isinstance(desc, dict):
        if "tensor" in desc:
            out.append(desc["id"])
        for k in ("tuple", "list"):
            for x in desc.get(k, []):
                _ids(x, out)
        if "mapping" in desc:
            out.append(("mapping", desc["id"]))
    return out


def layer_inputs(fam, seq, pad):
    model = F.build(fam)
    seam = LayerSeam(model).enable_checkpointing()
    n = len(seam.layers)
    mover = DeviceMover(seam, ["cpu"] * n, transform=lambda t, d: t, record=True).install()
    with torch.no_grad():
        model(**F.batch(seq=seq, pad=pad))
    rows = []
    per_kw_ids: dict[str, list] = {}
    for rec in mover.seen:
        if not rec["module"].startswith("layer"):
            continue
        args = [_summarize(a, seq) for a in rec["args"]["tuple"]]
        kwargs = {k: _summarize(v, seq) for k, v in rec["kwargs"]["items"].items()}
        for k, v in rec["kwargs"]["items"].items():
            per_kw_ids.setdefault(k, []).append(tuple(map(str, _ids(v))))
        rows.append({"layer": rec["module"], "args": args, "kwargs": kwargs})
    shared = sorted(k for k, ids in per_kw_ids.items() if ids and ids[0] and len(set(ids)) == 1 and len(ids) == n)
    per_layer = sorted(k for k, ids in per_kw_ids.items() if ids and ids[0] and len(set(ids)) > 1)
    tails = [{"module": r["module"], "args": [_summarize(a, seq) for a in r["args"]["tuple"]]}
             for r in mover.seen if not r["module"].startswith("layer")]
    return {"layers": rows, "shared_kwargs_same_object_every_layer": shared,
            "kwargs_differing_between_layers": per_layer, "tail": tails}


def grad_checks(fam):
    b = F.batch()
    ref = F.build(fam)
    C.step(ref, b)
    g0 = C.grads(ref)
    out = {}
    model, seam = C.seam_model(fam)
    C.step(model, b)
    out["all_checkpointed"] = {"max_rel_diff": C.max_diff(g0, C.grads(model))[0], "runs": dict(seam.runs),
                               "zero_grad_tensors": C.zero_grads(C.grads(model)),
                               "trainable_tensors": len(C.trainable(model))}
    model, seam = C.seam_model(fam)
    n = len(seam.layers)
    set_kept_blocks(seam.decoder, [n - 1])
    C.step(model, b)
    out["last_layer_kept"] = {"max_rel_diff": C.max_diff(g0, C.grads(model))[0], "runs": dict(seam.runs)}
    model, seam = C.seam_model(fam, SeamOwner(save_attention=True))
    C.step(model, b)
    out["save_attention"] = {"max_rel_diff": C.max_diff(g0, C.grads(model))[0]}
    rec = C.RecordingOffload()
    model, seam = C.seam_model(fam, SeamOwner(activation_offload=rec))
    C.step(model, b)
    out["offload_packed"] = [_shape_expr(list(t.shape), F.SEQ) + (" grad" if t.requires_grad else "")
                             for t in rec.packed]
    out["offload_packed_count"] = len(rec.packed)
    model, seam = C.seam_model(fam)
    DeviceMover(seam, ["cpu"] * n, transform=lambda t, d: t.clone()).install()
    C.step(model, b)
    out["device_hook_clone_all_inputs"] = {"max_rel_diff": C.max_diff(g0, C.grads(model))[0]}
    # module hooks under transformers' own checkpointing
    m2 = F.build(fam)
    _, layers, _ = find_decoder(m2)
    counts = [0] * len(layers)
    for i, layer in enumerate(layers):
        layer.register_forward_pre_hook(lambda m, a, i=i: counts.__setitem__(i, counts[i] + 1))
    with C.hf_default_checkpointing(m2):
        C.step(m2, b)
    out["module_prehook_calls_per_layer_under_hf_checkpointing"] = counts
    return out


def structure(fam):
    f = F.FAMILIES[fam]
    model = F.build(fam)
    decoder, layers, path = find_decoder(model)
    types = getattr(model.config, "layer_types", None)
    by_type = {}
    for i, layer in enumerate(layers):
        t = types[i] if types else "decoder"
        key = t
        if fam == "gemma4_e2b":
            key = f"{t}/{model.config.kv_sharing_modes[i] or 'none'}"
        if key not in by_type:
            by_type[key] = {"first_layer": i, "class": type(layer).__name__,
                            "linear": linear_names(layer), "experts_3d": expert_params(layer),
                            "children": [f"{n}: {type(m).__name__}" for n, m in layer.named_children()]}
    mod = importlib.import_module(type(model).__module__)
    out = {
        "repo": f.repo, "causal_lm": type(model).__name__, "decoder": type(decoder).__name__,
        "layers_path": path, "layer_count_tiny": len(layers),
        "layer_types_tiny": types, "tail": [f"{n}: {type(m).__name__}" for n, m in tail_modules(model, decoder)],
        "layers_by_type": by_type,
        "plain_tensor_attributes": plain_tensor_attributes(model),
        "mtp_modules": [n for n, _ in model.named_modules() if "mtp" in n],
        "experts_implementation_default": getattr(model.config, "_experts_implementation", None),
        "kernel_state_fresh": kernel_state(model),
        "resolved_kernel_functions": resolved_kernel_functions(mod),
        "keys_to_ignore_on_load_unexpected": getattr(type(model), "_keys_to_ignore_on_load_unexpected", None),
        "no_split_modules": getattr(type(model), "_no_split_modules", None),
    }
    calls = C.capture_layer_calls(model, F.batch())
    out["foreign_tensors_per_layer"] = [len(foreign_tensors(layers[i], a, k)) for i, (a, k) in enumerate(calls)]
    if f.moe:
        out["experts_hit_per_layer"] = C.experts_hit(model, F.batch())
        b = F.batch()
        ge = {}
        for impl in ("eager", "grouped_mm"):
            m = F.build(fam, experts_implementation=impl)
            C.step(m, b)
            ge[impl] = C.grads(m)
        out["eager_vs_grouped_mm_max_rel_diff"] = C.max_diff(ge["eager"], ge["grouped_mm"])
    return out


def real_shapes(fam):
    """Linear names/shapes and 3D expert weights of one layer per type at the REAL size (model built on the meta
    device from the real text config: no memory, no weights)."""
    import transformers
    from transformers import AutoConfig

    f = F.FAMILIES[fam]
    d = {k: v for k, v in F.real_text_config(f).items() if k not in F._DROP}
    cfg = AutoConfig.for_model(f.model_type, **d)
    cls = getattr(transformers, f.causal_lm)
    with torch.device("meta"):
        model = cls(cfg)
    _, layers, _ = find_decoder(model)
    types = getattr(cfg, "layer_types", None)
    out = {"num_hidden_layers": cfg.num_hidden_layers, "hidden_size": cfg.hidden_size,
           "vocab_size": cfg.vocab_size, "by_type": {}}
    if types:
        out["layer_type_counts"] = {t: types.count(t) for t in sorted(set(types))}
    kv = getattr(cfg, "kv_sharing_modes", None) if hasattr(type(cfg), "kv_sharing_modes") else None
    for i, layer in enumerate(layers):
        key = types[i] if types else "decoder"
        if kv is not None:
            key = f"{key}/{kv[i] or 'none'}"
        if key not in out["by_type"]:
            out["by_type"][key] = {"first_layer": i, "linear": linear_names(layer), "experts_3d": expert_params(layer),
                                   "other_params": [(n, list(p.shape)) for n, p in layer.named_parameters()
                                                    if not any(n == ln + ".weight" or n == ln + ".bias"
                                                               for ln, _ in linear_names(layer))
                                                    and p.dim() < 3]}
    out["total_params_b"] = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)
    return out


def kv_dict_lifetime(fam):
    """Gemma 4: is the KVSharingDict (with the 'store' layers' K/V) still alive after the forward returns, i.e.
    held by the checkpointed layers' partials until their backward?"""
    import gc
    import weakref

    model, seam = C.seam_model(fam)
    refs = []
    seam.on_enter = lambda i, fn, args: refs.append(weakref.ref(fn.keywords["shared_kv_states"])) if not refs else None
    out = model(**F.batch())
    gc.collect()
    d = refs[0]()
    alive_before_backward = d is not None
    keys = sorted(d.keys()) if d is not None else []
    del d
    out.loss.backward()
    del out
    gc.collect()
    return {"alive_after_forward": alive_before_backward, "stored_keys": keys,
            "alive_after_backward": refs[0]() is not None}


def main():
    report = {"versions": {"torch": torch.__version__}}
    import transformers

    report["versions"]["transformers"] = transformers.__version__
    for fam in F.FAMILIES:
        print("==", fam, flush=True)
        r = structure(fam)
        r["inputs_padded"] = layer_inputs(fam, F.SEQ, pad=10)
        r["inputs_unpadded"] = layer_inputs(fam, F.SEQ, pad=0)
        r["grads"] = grad_checks(fam)
        r["real_size"] = real_shapes(fam)
        if fam.startswith("gemma4"):
            r["kv_sharing_dict_lifetime"] = kv_dict_lifetime(fam)
        report[fam] = r
        g = r["grads"]
        print("  grads all/kept/sac/mover:", g["all_checkpointed"]["max_rel_diff"], g["last_layer_kept"]["max_rel_diff"],
              g["save_attention"]["max_rel_diff"], g["device_hook_clone_all_inputs"]["max_rel_diff"])
        print("  packed:", g["offload_packed"])
        print("  foreign:", r["foreign_tensors_per_layer"], "plain attrs:", r["plain_tensor_attributes"])
    (HERE / "seam_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
