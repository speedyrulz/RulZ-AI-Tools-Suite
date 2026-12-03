"""Shared helpers for the export tests (not a test file itself: no test_ functions, no pytest import needed).

`make_peft_adapter` builds a REAL PEFT LoRA folder with the peft library on the tiny model, with a non-zero lora_B so
the adapter changes the logits. `llama` finds llama.cpp the way the code under test does.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from rulzllm.export.gguf import find_llama_cpp

DENSE_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def make_peft_adapter(model_dir: Path, out: Path, *, rank: int = 4, alpha: int = 8, seed: int = 1,
                      targets=None, b_std: float = 0.05, **lora_kwargs) -> Path:
    """Save a PEFT adapter for the tiny model in `model_dir` to `out` (random A and B, B non-zero)."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
    cfg = LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets or DENSE_TARGETS, lora_dropout=0.0,
                     task_type="CAUSAL_LM", **lora_kwargs)
    pm = get_peft_model(model, cfg)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * b_std)
    pm.save_pretrained(str(out))
    return out


def edit_adapter_config(folder: Path, **changes) -> None:
    f = folder / "adapter_config.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d.update(changes)
    f.write_text(json.dumps(d, indent=2), encoding="utf-8")


def llama():
    return find_llama_cpp()


def have_converters() -> bool:
    lc = llama()
    return lc.convert_lora is not None and lc.convert_hf is not None


def have_perplexity() -> bool:
    return llama().find_binary("llama-perplexity") is not None


# --- a tiny base with the REAL Qwen3 tokenizer (llama.cpp's converter only knows real BPE pre-tokenizers) ------------

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json")


def real_tokenizer_dir() -> Path | None:
    """Folder with the real Qwen3 tokenizer files: env RULZ_QWEN3_TOKENIZER, the M0 spike's download, or None."""
    import os

    here = Path(__file__).resolve().parents[1]
    for cand in (os.environ.get("RULZ_QWEN3_TOKENIZER"), here / "spikes" / "export" / "_work" / "hf" / "qwen3-0.6b"):
        if cand and all((Path(cand) / f).is_file() for f in TOKENIZER_FILES) and (Path(cand) / "config.json").is_file():
            return Path(cand)
    return None


def build_real_tok_base(out: Path, tokenizer_dir: Path, *, tie: bool = False, seed: int = 0) -> Path:
    """A random 2-layer Qwen3 (hidden 256, real vocab 151936, peaky logits) saved in fp32 with the real tokenizer."""
    import shutil

    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(str(tokenizer_dir))
    cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 256, 512, 2
    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 4, 2, 64
    cfg.max_position_embeddings, cfg.tie_word_embeddings, cfg.initializer_range = 4096, tie, 0.08
    cfg.layer_types, cfg.max_window_layers, cfg.dtype = ["full_attention"] * 2, 2, "float32"
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("norm.weight"):
                p.add_(torch.randn_like(p) * 0.1)
    model.save_pretrained(out, safe_serialization=True)
    for f in TOKENIZER_FILES:
        shutil.copy2(tokenizer_dir / f, out / f)
    return out


def write_fake_llama(folder: Path, *, convert_ok: bool = True, binary: bool = False) -> Path:
    """A fake llama.cpp checkout: converter scripts that just write a stub GGUF (or fail), optionally a fake exe."""
    folder.mkdir(parents=True, exist_ok=True)
    body = ("import sys\nout = sys.argv[sys.argv.index('--outfile') + 1]\n"
            + ("open(out, 'wb').write(b'GGUF-stub')\n" if convert_ok else "sys.stderr.write('boom')\nsys.exit(3)\n"))
    for name in ("convert_lora_to_gguf.py", "convert_hf_to_gguf.py"):
        (folder / name).write_text(body, encoding="utf-8")
    if binary:
        (folder / "llama-perplexity.exe").write_bytes(b"")
    return folder


def keep_only_lora_factors(folder: Path) -> Path:
    """Rewrite adapter_model.safetensors with only the lora_A / lora_B tensors (what save_peft exports; PEFT itself
    also writes full copies of lm_head / embeddings when those are targeted)."""
    from safetensors.torch import load_file, save_file

    f = folder / "adapter_model.safetensors"
    t = {k: v.contiguous() for k, v in load_file(str(f)).items() if ".lora_A." in k or ".lora_B." in k}
    save_file(t, str(f), metadata={"format": "pt"})
    return folder
