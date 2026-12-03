"""Shared helpers for the M0.3 export spike: paths, the tiny Qwen3 models, the real tokenizer, small utilities.

Everything heavy (tokenizer files, tiny model folders, GGUF files) lives under spikes/export/_work/ (gitignored).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1]  # apps/rulz-llm-trainer
WORK = HERE / "_work"
LLAMA_CPP = Path(os.environ.get("RULZ_LLAMA_CPP", r"C:\coding\llama.cpp"))

if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

TOKENIZER_REPO = "Qwen/Qwen3-0.6B"
TOKENIZER_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                   "merges.txt")
MOE_REPO = "Qwen/Qwen3-30B-A3B"

DENSE_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def fetch_tokenizer() -> Path:
    """The real Qwen3 tokenizer files (and the 0.6B / 30B-A3B config.json, kept for reference), downloaded once into
    _work/hf/ (not the global HF cache: HF_HOME on this PC points into a ComfyUI models folder)."""
    from huggingface_hub import hf_hub_download

    dst = WORK / "hf" / "qwen3-0.6b"
    if all((dst / f).is_file() for f in TOKENIZER_FILES):
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    for f in TOKENIZER_FILES:
        hf_hub_download(TOKENIZER_REPO, f, local_dir=dst)
    moe = WORK / "hf" / "qwen3-30b-a3b"
    moe.mkdir(parents=True, exist_ok=True)
    hf_hub_download(MOE_REPO, "config.json", local_dir=moe)
    return dst


def tiny_dense_config(tie: bool = False, hidden: int = 256, layers: int = 2):
    """A shrunk Qwen3-0.6B config: real vocab (151936) and rope settings, tiny width. hidden=256 keeps every Linear's
    in_features a multiple of 256 except none smaller, so int8_convrot (group 256) really rotates; head_dim 64."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(fetch_tokenizer())
    cfg.hidden_size = hidden
    cfg.intermediate_size = 2 * hidden  # 512: down_proj in=512 (multiple of 256 too)
    cfg.num_hidden_layers = layers
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 64
    cfg.max_position_embeddings = 4096
    cfg.tie_word_embeddings = tie
    cfg.initializer_range = 0.08  # peakier logits than 0.02: a wrong adapter scale moves the distribution visibly
    cfg.layer_types = ["full_attention"] * layers
    cfg.max_window_layers = layers
    cfg.dtype = "float32"
    return cfg


def tiny_moe_config(hidden: int = 256, layers: int = 2):
    """A shrunk Qwen3-30B-A3B config (qwen3_moe): 8 experts of width 192, top-2, real vocab."""
    from transformers import AutoConfig

    fetch_tokenizer()
    cfg = AutoConfig.from_pretrained(WORK / "hf" / "qwen3-30b-a3b")
    cfg.hidden_size = hidden
    cfg.intermediate_size = 2 * hidden
    cfg.moe_intermediate_size = 192  # gate_up out 384, down in 192: no two expert tensors share a shape
    cfg.num_experts = 8
    cfg.num_experts_per_tok = 2
    cfg.num_hidden_layers = layers
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 64
    cfg.max_position_embeddings = 4096
    cfg.tie_word_embeddings = False
    cfg.initializer_range = 0.08
    cfg.decoder_sparse_step = 1
    cfg.mlp_only_layers = []
    cfg.layer_types = ["full_attention"] * layers
    cfg.max_window_layers = layers
    cfg.dtype = "float32"
    return cfg


def build_model(cfg, seed: int = 0):
    """A random model for `cfg` in fp32, eval mode, with RMSNorm weights jittered so the norms are not identity."""
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("norm.weight"):
                p.add_(torch.randn_like(p) * 0.1)
    return model.eval()


def save_base(model, folder: Path) -> Path:
    """save_pretrained + the real tokenizer files (what convert_hf_to_gguf.py and --base need)."""
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    model.save_pretrained(folder, safe_serialization=True)
    tok = fetch_tokenizer()
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"):
        shutil.copy2(tok / f, folder / f)
    return folder


def sample_ids(n: int = 24, seed: int = 1, vocab: int = 151643) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (2, n), generator=g)


def logits(model, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=ids).logits.float()


def read_json(p) -> dict:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def write_json(p, obj) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
