"""Do the real (multimodal) checkpoint layouts load into the text-only CausalLM classes the seam uses?

The Gemma 4 and Qwen3.6 repos ship `...ForConditionalGeneration` checkpoints (text weights under
`model.language_model.*`). This builds a tiny ForConditionalGeneration from each real config (text and vision towers
shrunk), saves it, loads it into the text CausalLM class with output_loading_info and records missing / unexpected
keys, then checks the text weights arrived unchanged. CPU only, no downloads.

Rerun (from apps/rulz-llm-trainer):
  CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 .venv/Scripts/python spikes/seam/multimodal_keys.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import families as F  # noqa: E402

CASES = {  # family key -> (multimodal model_type, ForConditionalGeneration class)
    "gemma4": ("gemma4", "Gemma4ForConditionalGeneration"),
    "gemma4_26b_a4b": ("gemma4", "Gemma4ForConditionalGeneration"),
    "gemma4_unified": ("gemma4_unified", "Gemma4UnifiedForConditionalGeneration"),
    "qwen36_27b": ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
    "qwen36_35b_a3b": ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
}


def _tiny_vision(model_type: str, v: dict) -> dict:
    v = {k: x for k, x in v.items() if k not in F._DROP and not k.startswith("_")}
    if model_type.startswith("qwen3_5"):
        v.update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                 deepstack_visual_indexes=[])
    elif model_type == "gemma4":
        v.update(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                 num_key_value_heads=2, head_dim=16, global_head_dim=16)
    return v


def check(fam_key: str) -> dict:
    import transformers
    from transformers import AutoConfig

    fam = F.FAMILIES[fam_key]
    mm_type, mm_cls = CASES[fam_key]
    real = json.loads((F.CONFIGS / fam.config_file).read_text(encoding="utf-8"))
    text = F.tiny_config(fam).to_dict()
    for k in ("model_type", "architectures", "transformers_version", "dtype", "torch_dtype"):
        text.pop(k, None)
    kw = {"text_config": text}
    if real.get("vision_config"):
        kw["vision_config"] = _tiny_vision(mm_type, real["vision_config"])
    for k in ("image_token_id", "video_token_id", "audio_token_id", "boi_token_id", "eoi_token_id", "boa_token_id",
              "eoa_token_id", "vision_start_token_id", "vision_end_token_id"):
        if isinstance(real.get(k), int):
            kw[k] = min(real[k], F.VOCAB - 1)
    if mm_type == "gemma4":
        kw["audio_config"] = None
    out: dict = {"multimodal_class": mm_cls}
    try:
        cfg = AutoConfig.for_model(mm_type, **kw)
        torch.manual_seed(0)
        mm = getattr(transformers, mm_cls)(cfg).float()
    except Exception as e:
        out["error"] = f"could not build tiny {mm_cls}: {type(e).__name__}: {str(e)[:300]}"
        return out
    from layerseam import find_decoder, tail_modules

    dec, _, path = find_decoder(mm)
    out["seam_on_multimodal_class"] = {"layers_path": path, "decoder": type(dec).__name__,
                                       "tail": [n for n, _ in tail_modules(mm, dec)]}
    with tempfile.TemporaryDirectory() as d:
        mm.save_pretrained(d)
        from safetensors import safe_open

        with safe_open(os.path.join(d, "model.safetensors"), "pt") as f:
            saved = list(f.keys())
        out["saved_key_example"] = next(k for k in saved if ".layers.0." in k and "language_model" in k)
        cls = getattr(transformers, fam.causal_lm)
        mm_sd = {k: v for k, v in mm.state_dict().items()}
        for label, extra in (("plain", {}), ("key_mapping", {"key_mapping": {r"^model\.language_model\.": "model."}})):
            r: dict = {}
            try:
                lm, info = cls.from_pretrained(d, use_kernels=False, dtype=torch.float32, output_loading_info=True,
                                               **extra)
            except Exception as e:
                r["error"] = f"{fam.causal_lm}.from_pretrained failed: {type(e).__name__}: {str(e)[:300]}"
                out[label] = r
                continue
            r["missing_keys_count"] = len(info.get("missing_keys", []))
            r["missing_keys_sample"] = sorted(info.get("missing_keys", []))[:5]
            r["unexpected_keys_count"] = len(info.get("unexpected_keys", []))
            r["unexpected_keys_sample"] = sorted(info.get("unexpected_keys", []))[:5]
            mism = []
            for k, v in lm.state_dict().items():
                src = "model.language_model." + k[len("model."):] if k.startswith("model.") else k
                if src not in mm_sd:
                    mism.append(f"{k}: no source {src}")
                elif not torch.equal(mm_sd[src].float(), v.float()):
                    mism.append(f"{k}: values differ")
            r["text_weights_equal"] = not mism
            r["mismatches_count"] = len(mism)
            r["tied_lm_head"] = lm.lm_head.weight is lm.model.embed_tokens.weight
            out[label] = r
    return out


def main():
    res = {k: check(k) for k in CASES}
    text = json.dumps(res, indent=1)
    print(text)
    (HERE / "multimodal_keys.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
