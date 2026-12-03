"""Part 2 of M0.3: which adapter kinds survive llama.cpp's convert_lora_to_gguf.py, and do they give HF+PEFT's
next-token log-probs in llama.cpp?

For each kind: build the adapter folder on a tiny base, run the converter (`--base <hf folder>`), list the tensors in
(safetensors) and out (GGUF, gguf-py), find adapter modules that have no tensor pair in the GGUF (silent drops), and,
when it converted and a CPU llama-perplexity exists, compare log-probs with HF+PEFT at 45 positions.

Run:  CUDA_VISIBLE_DEVICES=-1 python kinds.py [--only lora,rslora] [--no-logits]
Writes _work/kinds_results.json (read by test_gguf_kinds.py and the results doc).
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

import numpy as np
import torch
from peft import LoKrConfig, LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open

from common import (DENSE_TARGETS, WORK, build_model, save_base, tiny_dense_config, tiny_moe_config, write_json)
from gguf_tools import convert_base, convert_lora, gguf_kv, gguf_tensors
from llama_logits import compare, find_binary, hf_logprobs, run_llama
from llm_lora import export_peft, inject_lora, randomize

RESULTS = WORK / "kinds_results.json"
RANK, ALPHA = 8, 16.0
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
GGUF_NAME = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
             "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}


# ------------------------------------------------------------------ bases

def base_folder(kind: str) -> Path:
    """dense (untied), dense_tied, moe: HF folder + f32 GGUF under _work/bases/ (built once)."""
    folder = WORK / "bases" / kind
    gguf = WORK / "bases" / f"{kind}.gguf"
    if not (folder / "config.json").is_file() or not gguf.is_file():
        cfg = {"dense": lambda: tiny_dense_config(tie=False), "dense_tied": lambda: tiny_dense_config(tie=True),
               "moe": tiny_moe_config}[kind]()
        save_base(build_model(cfg), folder)
        r = convert_base(folder, gguf)
        if not r.ok:
            raise RuntimeError(f"base {kind} did not convert:\n{r.log_tail}")
    return folder


def load_base(kind: str):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(base_folder(kind), dtype=torch.float32).eval()


# ------------------------------------------------------------------ adapter makers (each returns the PEFT folder)

@torch.no_grad()
def _perturb(pm, std: float = 0.2, seed: int = 0) -> None:
    """Random nonzero values in every trainable adapter tensor (so the adapter changes outputs)."""
    g = torch.Generator().manual_seed(seed)
    for n, p in pm.named_parameters():
        if p.requires_grad:
            p.add_(torch.randn(p.shape, generator=g) * std)


def _peft_kind(base_kind: str, config, out: Path, std: float = 0.2) -> Path:
    pm = get_peft_model(load_base(base_kind), config)
    _perturb(pm, std)
    pm.save_pretrained(out)
    return out


def make_ours(out: Path, rslora: bool, plain_scale: bool) -> Path:
    model = load_base("dense")
    inj = inject_lora(model, RANK, ALPHA, DENSE_TARGETS, rslora=rslora)
    randomize(inj, seed=11)
    return export_peft(inj, out, model=model, base_model_name_or_path=str(base_folder("dense")),
                       plain_scale=plain_scale)


def make_pissa(out: Path) -> Path:
    """PiSSA init (changes the base weights), perturbed as if trained, saved through PEFT's conversion to a plain
    LoRA (rank 2r) on the ORIGINAL base."""
    cfg = LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=list(DENSE_TARGETS), init_lora_weights="pissa",
                     task_type="CAUSAL_LM")
    pm = get_peft_model(load_base("dense"), cfg)
    init_dir = out.parent / (out.name + "_init")
    pm.peft_config["default"].init_lora_weights = True
    pm.save_pretrained(init_dir)
    pm.peft_config["default"].init_lora_weights = "pissa"
    _perturb(pm, 0.05, seed=5)
    pm.eval()
    pm.save_pretrained(out, path_initial_model_for_weight_conversion=str(init_dir))
    # the trained PiSSA model's own logits, for the check that the conversion is exact in HF
    ids = torch.randint(0, 151643, (1, 24), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        torch.save({"ids": ids, "logits": pm(input_ids=ids).logits.float()}, out / "_pissa_reference.pt")
    return out


_MOE_EXPERTS = LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=ATTN,
                          target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
                          task_type="CAUSAL_LM")

MAKERS = {
    "lora": lambda o: make_ours(o, rslora=False, plain_scale=False),
    "rslora": lambda o: make_ours(o, rslora=True, plain_scale=False),
    "rslora_plain_scale": lambda o: make_ours(o, rslora=True, plain_scale=True),
    "peft_lora": lambda o: _peft_kind("dense", LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=list(DENSE_TARGETS),
                                                          task_type="CAUSAL_LM"), o),
    "dora": lambda o: _peft_kind("dense", LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=list(DENSE_TARGETS),
                                                     use_dora=True, task_type="CAUSAL_LM"), o),
    "lokr": lambda o: _peft_kind("dense", LoKrConfig(r=RANK, alpha=ALPHA, target_modules=list(DENSE_TARGETS),
                                                     task_type="CAUSAL_LM"), o),
    "pissa": make_pissa,
    "lm_head_embed": lambda o: _peft_kind("dense", LoraConfig(
        r=RANK, lora_alpha=ALPHA, target_modules=list(DENSE_TARGETS) + ["lm_head", "embed_tokens"],
        task_type="CAUSAL_LM"), o),
    "lm_head_embed_tied": lambda o: _peft_kind("dense_tied", LoraConfig(
        r=RANK, lora_alpha=ALPHA, target_modules=list(DENSE_TARGETS) + ["lm_head", "embed_tokens"],
        task_type="CAUSAL_LM"), o),
    "moe_attn": lambda o: _peft_kind("moe", LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=ATTN,
                                                       task_type="CAUSAL_LM"), o),
    "embed_tied": lambda o: _peft_kind("dense_tied", LoraConfig(
        r=RANK, lora_alpha=ALPHA, target_modules=list(DENSE_TARGETS) + ["embed_tokens"], task_type="CAUSAL_LM"), o),
    "moe_attn": lambda o: _peft_kind("moe", LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=ATTN,
                                                       task_type="CAUSAL_LM"), o),
    "moe_experts": lambda o: _peft_kind("moe", _MOE_EXPERTS, o, std=0.05),
    "moe_experts_own_writer": lambda o: _peft_kind("moe", _MOE_EXPERTS, o, std=0.05),
}
BASE_OF = {"lm_head_embed_tied": "dense_tied", "embed_tied": "dense_tied", "moe_attn": "moe", "moe_experts": "moe",
           "moe_experts_own_writer": "moe"}


# ------------------------------------------------------------------ inspection

def adapter_tensors(folder: Path) -> dict[str, tuple[int, ...]]:
    with safe_open(str(folder / "adapter_model.safetensors"), "pt") as f:
        return {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}


def adapter_modules(keys) -> set[str]:
    """Module stems of the adapter's tensors (prefix and the per-kind suffix removed). PEFT's full copies of a
    targeted embedding / lm_head (".base_layer.weight", written with save_embedding_layers) are not adapter modules."""
    out = set()
    for k in keys:
        if k.endswith(".base_layer.weight"):
            continue
        stem = k.removeprefix("base_model.model.")
        stem = re.sub(r"\.(lora_A|lora_B|lora_embedding_A|lora_embedding_B|lora_magnitude_vector|lokr_w1|lokr_w2|"
                      r"lokr_w1_a|lokr_w1_b|lokr_w2_a|lokr_w2_b|lokr_t2)(\.weight)?$", "", stem)
        out.add(stem)
    return out


def expected_gguf(stem: str, param_of: dict | None = None) -> list[str]:
    """GGUF base tensor names a module should become (Qwen3 / Qwen3-MoE naming). param_of maps a PEFT
    target_parameters stem (".experts" / ".experts.base_layer") to the parameter it adapts."""
    if param_of and stem in param_of:
        stem = stem.split(".experts", 1)[0] + ".experts." + param_of[stem]
    if stem.endswith("lm_head"):
        return ["output.weight"]
    if stem.endswith("embed_tokens"):
        return ["token_embd.weight"]
    m = re.search(r"layers\.(\d+)\.", stem)
    if not m:
        return [stem]
    b, last = m.group(1), stem.rsplit(".", 1)[-1]
    if stem.endswith("experts.gate_up_proj"):
        return [f"blk.{b}.ffn_gate_exps.weight", f"blk.{b}.ffn_up_exps.weight"]
    if stem.endswith("experts.down_proj"):
        return [f"blk.{b}.ffn_down_exps.weight"]
    return [f"blk.{b}.{GGUF_NAME.get(last, last)}.weight"]


def inspect(folder: Path, gguf: Path | None, param_of: dict | None = None) -> dict:
    tin = adapter_tensors(folder)
    mods = adapter_modules(tin)
    res = {"tensors_in": len(tin), "modules_in": len(mods), "sample_keys_in": sorted(tin)[:4],
           "full_base_copies_in_adapter": sorted(k for k in tin if k.endswith(".base_layer.weight")),
           "adapter_file_mb": round((folder / "adapter_model.safetensors").stat().st_size / 2**20, 2)}
    if gguf is None or not gguf.is_file():
        return res
    tout = gguf_tensors(gguf)
    pairs = {n.rsplit(".", 1)[0] for n in tout if n.endswith((".lora_a", ".lora_b"))}
    dropped = sorted(s for s in mods if not all(e in pairs for e in expected_gguf(s, param_of)))
    res.update({"tensors_out": len(tout), "lora_pairs_out": len(pairs), "dropped_modules": dropped,
                "other_tensors_out": sorted(n for n in tout if not n.endswith((".lora_a", ".lora_b"))),
                "gguf_lora_alpha": gguf_kv(gguf, "adapter.lora.alpha"),
                "sample_names_out": sorted(tout)[:4]})
    return res


# ------------------------------------------------------------------ the matrix

def hf_model_for(kind: str, folder: Path):
    base = load_base(BASE_OF.get(kind, "dense"))
    return PeftModel.from_pretrained(base, str(folder)).eval()


def run_kind(kind: str, logits_check: bool = True) -> dict:
    root = WORK / "kinds"
    root.mkdir(parents=True, exist_ok=True)
    folder = root / kind
    res: dict = {"kind": kind, "base": BASE_OF.get(kind, "dense")}
    try:
        MAKERS[kind](folder)
    except Exception as e:  # noqa: BLE001  (PEFT itself refuses the kind)
        res.update({"made": False, "make_error": f"{type(e).__name__}: {e}"[:600]})
        return res
    res["made"] = True
    res["adapter_config"] = {k: v for k, v in json.loads((folder / "adapter_config.json").read_text("utf-8")).items()
                             if k in ("peft_type", "r", "lora_alpha", "alpha", "use_rslora", "use_dora",
                                      "target_modules", "target_parameters", "rank_pattern", "alpha_pattern")}
    if kind == "pissa":  # the converted plain LoRA on the original base == the trained PiSSA model (in HF)
        ref = torch.load(folder / "_pissa_reference.pt", weights_only=True)
        with torch.no_grad():
            got = hf_model_for(kind, folder)(input_ids=ref["ids"]).logits.float()
        res["pissa_conversion_max_abs_diff_hf"] = (got - ref["logits"]).abs().max().item()
    gguf = root / f"{kind}.gguf"
    param_of = None
    if kind == "moe_experts_own_writer":  # converter for the rest, gguf-py for the experts (expert_gguf.py)
        from expert_gguf import convert_with_experts, expert_param_names

        pm = hf_model_for(kind, folder)
        param_of = expert_param_names(pm)
        cfg = pm.base_model.model.config
        conv, extra = convert_with_experts(folder, base_folder("moe"), gguf, pm, cfg.num_experts,
                                           cfg.moe_intermediate_size)
        res["expert_param_of_saved_stem"] = param_of
        res.update(extra)
    else:
        conv = convert_lora(folder, base_folder(res["base"]), gguf)
    res.update({"converts": conv.ok, "returncode": conv.returncode,
                "converter_log_tail": conv.log_tail[-1500:] if not conv.ok else conv.log_tail[-400:]})
    res.update(inspect(folder, gguf if conv.ok else None, param_of))
    binary = find_binary()
    if conv.ok and logits_check and binary is not None:
        hf = hf_model_for(kind, folder)
        base_gguf = WORK / "bases" / f"{res['base']}.gguf"
        try:
            ll = run_llama(binary, base_gguf, gguf)
        except RuntimeError as e:  # converted, but llama.cpp refuses to load it
            res["loads_in_llama"] = False
            res["llama_error"] = " | ".join(ln for ln in str(e).splitlines()
                                            if " E " in ln or "ASSERT" in ln or "failed" in ln)[:1200]
            return res
        res["loads_in_llama"] = True
        hf_lp = hf_logprobs(hf, ll)
        res["logits"] = compare(hf_lp, ll)
        base_lp = hf_logprobs(load_base(res["base"]), ll)  # how much the adapter moves HF's log-probs
        top = np.argsort(-hf_lp, -1)[..., :10]
        res["logits"]["adapter_effect_max_abs_topk"] = float(np.abs(
            np.take_along_axis(hf_lp, top, -1) - np.take_along_axis(base_lp, top, -1)).max())
        res["logits"]["binary"] = str(binary)
        if kind == "moe_experts_own_writer":  # the same check without the expert tensors must fail clearly
            ll_ne = run_llama(binary, base_gguf, root / f"{kind}_nonexpert.gguf")
            res["logits_without_expert_tensors"] = compare(hf_logprobs(hf, ll_ne), ll_ne)
    elif conv.ok and binary is None:
        res["logits"] = "skipped: no CPU llama-perplexity binary"
    return res


def base_noise_floor() -> dict:
    binary = find_binary()
    out = {}
    if binary is None:
        return {"skipped": "no CPU llama-perplexity binary"}
    for kind in ("dense", "dense_tied", "moe"):
        base_folder(kind)
        ll = run_llama(binary, WORK / "bases" / f"{kind}.gguf")
        out[kind] = compare(hf_logprobs(load_base(kind), ll), ll)
        ll_def = run_llama(binary, WORK / "bases" / f"{kind}.gguf", exact=False)
        out[kind + " (llama defaults: FA auto, f16 KV)"] = compare(hf_logprobs(load_base(kind), ll_def), ll_def)
    return out


def main(only=None, logits_check: bool = True) -> dict:
    data = json.loads(RESULTS.read_text("utf-8")) if RESULTS.exists() and only else {}
    data.setdefault("kinds", {})
    if not only:
        data["base_noise_floor"] = base_noise_floor()
    for kind in (only or MAKERS):
        print(f"== {kind}", flush=True)
        data["kinds"][kind] = run_kind(kind, logits_check)
        r = data["kinds"][kind]
        print(json.dumps({k: r.get(k) for k in ("made", "converts", "dropped_modules", "logits")}, default=str)[:900])
        write_json(RESULTS, data)  # after every kind, so a crash keeps what was measured
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--no-logits", action="store_true")
    a = ap.parse_args()
    main([k for k in a.only.split(",") if k] or None, not a.no_logits)
