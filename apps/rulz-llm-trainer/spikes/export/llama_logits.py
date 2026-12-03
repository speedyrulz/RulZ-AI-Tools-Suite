"""Compare llama.cpp's next-token log-probabilities (base GGUF + optional LoRA GGUF) with Hugging Face (+ PEFT).

How: `llama-perplexity --kl-divergence-base FILE` (the CPU build; no llama-server is needed) writes, per chunk of
n_ctx tokens, the exact token ids it evaluated and the full-vocabulary log-softmax at positions n_ctx/2 .. n_ctx-2,
stored as uint16 steps of (max - min) / 65535 with min clamped to max - 16 nats. We feed the same token ids to the HF
model and compare at the same positions. Default: 3 chunks of 32 tokens = 45 next-token distributions.

Precision of the file itself: one uint16 step is at most 16 / 65535 = 2.4e-4 nats, so rounding adds up to 1.2e-4 nats;
log-probs more than 16 nats below the top are clamped (v = 0) and are excluded from the comparison.

CLI (rerun by hand):
    CUDA_VISIBLE_DEVICES=-1 python llama_logits.py --hf-base <hf folder> --base-gguf <base.gguf>
        [--peft <adapter folder> --lora-gguf <adapter.gguf>] [--binary <llama-perplexity.exe>] [--llama-defaults]
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from common import LLAMA_CPP

TEXT = (
    "The quick brown fox jumps over the lazy dog while the farmer counts his sheep in the evening light. "
    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))  # prints 5\n"
    "In 1969 the first humans walked on the Moon, and millions watched the grainy pictures on television. "
    "Reverse engineering starts with reading the import table, then the strings, then the entry point. "
)


def find_binary(name: str = "llama-perplexity") -> Path | None:
    """A CPU build of `name` (env RULZ_LLAMA_PERPLEXITY wins). The CUDA build is never picked automatically."""
    env = os.environ.get("RULZ_LLAMA_PERPLEXITY")
    if env:
        return Path(env) if Path(env).is_file() else None
    for sub in ("build/bin/Release", "build/bin", "build-cpu/bin/Release", "build-cpu/bin"):
        for ext in (".exe", ""):
            p = LLAMA_CPP / sub / f"{name}{ext}"
            if p.is_file():
                return p
    found = shutil.which(name)
    return Path(found) if found else None


@dataclass
class LlamaLogprobs:
    n_ctx: int
    first: int
    tokens: np.ndarray  # [n_chunk, n_ctx] int32: exactly what llama.cpp evaluated (before its BOS substitution)
    logp: np.ndarray  # [n_chunk, n_pos, n_vocab] float32 log-softmax; NaN where clamped (> 16 nats below the max)
    step: np.ndarray  # [n_chunk, n_pos] the uint16 step size (nats)


def read_logits_file(path: Path) -> LlamaLogprobs:
    raw = Path(path).read_bytes()
    if raw[:8] != b"_logits_":
        raise ValueError(f"{path}: not a llama-perplexity logits file")
    n_ctx, n_vocab, n_chunk = struct.unpack_from("<iii", raw, 8)
    off = 20
    tokens = np.frombuffer(raw, dtype=np.int32, count=n_chunk * n_ctx, offset=off).reshape(n_chunk, n_ctx)
    off += 4 * n_chunk * n_ctx
    first = n_ctx // 2
    n_pos = n_ctx - 1 - first
    nv = 2 * ((n_vocab + 1) // 2) + 4
    rows = np.frombuffer(raw, dtype=np.uint16, count=n_chunk * n_pos * nv, offset=off).reshape(n_chunk, n_pos, nv)
    head = rows[..., :4].copy().view(np.float32)  # [.., 2]: scale, min_log_prob
    scale, min_lp = head[..., 0], head[..., 1]
    v = rows[..., 4:4 + n_vocab].astype(np.float32)
    logp = min_lp[..., None] + scale[..., None] * v
    logp[v == 0] = np.nan
    return LlamaLogprobs(n_ctx, first, tokens.copy(), logp, scale)


def run_llama(binary: Path, model_gguf: Path, lora_gguf: Path | None = None, *, n_ctx: int = 32, chunks: int = 3,
              threads: int = 8, text: str = TEXT, lora_scale: float = 1.0, exact: bool = True,
              timeout: int = 600) -> LlamaLogprobs:
    """exact: flash attention off and an f32 KV cache. llama.cpp's defaults (flash attention auto, f16 cache) put
    the CPU noise floor at ~6e-3 nats on the tiny base instead of ~1e-4 (measured; the CPU FA path rounds to f16)."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        text_file, out = td / "prompt.txt", td / "logits.bin"
        text_file.write_text(text * 2, encoding="utf-8")  # >= 2 * n_ctx tokens
        cmd = [str(binary), "-m", str(model_gguf), "-f", str(text_file), "-c", str(n_ctx), "-b", str(n_ctx),
               "--chunks", str(chunks), "-t", str(threads), "--kl-divergence-base", str(out), "--seed", "0"]
        if exact:
            cmd += ["-fa", "off", "-ctk", "f32", "-ctv", "f32"]
        if lora_gguf is not None:
            cmd += ["--lora-scaled", f"{lora_gguf}:{lora_scale}"] if lora_scale != 1.0 else ["--lora", str(lora_gguf)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                           timeout=timeout)
        if p.returncode != 0 or not out.is_file():
            raise RuntimeError(f"llama-perplexity failed ({p.returncode}):\n{(p.stdout + p.stderr)[-3000:]}")
        return read_logits_file(out)


def hf_logprobs(model, ll: LlamaLogprobs, bos_id: int | None = None) -> np.ndarray:
    """HF log-softmax at the positions llama.cpp saved, from the same token ids ([n_chunk, n_pos, vocab])."""
    ids = torch.from_numpy(ll.tokens.astype(np.int64))
    if bos_id is not None:  # llama.cpp puts BOS at each chunk's first position when the vocab adds one
        ids[:, 0] = bos_id
    with torch.no_grad():
        lg = model(input_ids=ids).logits.float()
    n_pos = ll.n_ctx - 1 - ll.first
    lp = torch.log_softmax(lg[:, ll.first:ll.first + n_pos], dim=-1)
    return lp.numpy()


def compare(hf: np.ndarray, ll: LlamaLogprobs, k: int = 10) -> dict:
    """Metrics over every saved position: the HF top-k tokens' |log-prob difference| (max and mean), the mean
    KL(HF || llama) over the tokens llama.cpp did not clamp, and top-1 agreement."""
    lp = ll.logp
    n_vocab = min(hf.shape[-1], lp.shape[-1])
    hf, lp = hf[..., :n_vocab], lp[..., :n_vocab]
    top = np.argsort(-hf, axis=-1)[..., :k]
    hf_top = np.take_along_axis(hf, top, -1)
    ll_top = np.take_along_axis(lp, top, -1)
    diff = np.abs(hf_top - ll_top)
    valid = ~np.isnan(lp)
    p = np.exp(hf)
    kl_terms = np.where(valid, p * (hf - np.nan_to_num(lp)), 0.0)
    kl = kl_terms.sum(-1)
    top1_ll = np.argmax(np.nan_to_num(lp, nan=-1e9), -1)
    return {
        "positions": int(np.prod(hf.shape[:-1])),
        "topk": k,
        "max_abs_topk_logprob_diff": float(np.nanmax(diff)),
        "mean_abs_topk_logprob_diff": float(np.nanmean(diff)),
        "topk_clamped_entries": int(np.isnan(ll_top).sum()),
        "mean_kl_hf_vs_llama": float(kl.mean()),
        "max_kl_hf_vs_llama": float(kl.max()),
        "top1_agreement": float((top1_ll == top[..., 0]).mean()),
        "max_step_nats": float(ll.step.max()),
    }


def compare_models(binary: Path, hf_model, model_gguf: Path, lora_gguf: Path | None = None, **kw) -> dict:
    ll = run_llama(binary, model_gguf, lora_gguf, **kw)
    return compare(hf_logprobs(hf_model, ll), ll)


def _main() -> None:
    from transformers import AutoModelForCausalLM

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-base", required=True, type=Path)
    ap.add_argument("--base-gguf", required=True, type=Path)
    ap.add_argument("--peft", type=Path)
    ap.add_argument("--lora-gguf", type=Path)
    ap.add_argument("--binary", type=Path, default=None)
    ap.add_argument("--n-ctx", type=int, default=32)
    ap.add_argument("--chunks", type=int, default=3)
    ap.add_argument("--llama-defaults", action="store_true", help="flash attention auto + f16 KV cache (not exact)")
    a = ap.parse_args()
    binary = a.binary or find_binary()
    if binary is None:
        raise SystemExit("no llama-perplexity binary found; pass --binary")
    model = AutoModelForCausalLM.from_pretrained(a.hf_base, dtype=torch.float32).eval()
    if a.peft:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(a.peft)).eval()
    res = compare_models(binary, model, a.base_gguf, a.lora_gguf, n_ctx=a.n_ctx, chunks=a.chunks,
                         exact=not a.llama_defaults)
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    _main()
