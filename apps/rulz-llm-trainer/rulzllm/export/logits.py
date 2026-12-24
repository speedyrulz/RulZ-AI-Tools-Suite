"""The logits check: does llama.cpp, with the exported GGUF adapter, compute what Hugging Face + PEFT computes?

The adapter was trained on an int8 (or 4-bit) base, but llama.cpp runs the full-precision base, so the reference is
HF + PEFT on the UNQUANTIZED base on the CPU (contract 4.3). Three numbers, each the largest |delta log p| over HF's
top-10 tokens at every position llama.cpp saved:

- G: base-only gap, llama.cpp base GGUF against HF base. The noise floor of the two implementations.
- gap: llama.cpp base + adapter GGUF against HF + PEFT.
- effect: HF with the adapter against HF without it. How much the adapter changes the model.

Pass when gap <= 2 x G and effect >= 100 x G (relative, so it holds for real models). G has a floor of half a step of
llama-perplexity's uint16 log-prob file (it stores values in steps of up to 16/65535 nats): a G below that
resolution is noise, and rounding alone can make a measured G luckily small. The floor is explicit: the result has
`g_floor_applied` and `resolution`, a line is logged when it applies, and a gap between 2 x G and 2 x G_effective
(which the floor alone lets through) gets `verdict: "pass (at measurement resolution)"`; `passed` stays True.

How llama.cpp's numbers are read: `llama-perplexity --kl-divergence-base FILE` writes the token ids it evaluated and
the log-softmax of every position in the second half of each chunk (the M0 spike `spikes/export/llama_logits.py`,
copied here and improved). Exact mode: `-fa off -ctk f32 -ctv f32`, otherwise the CPU flash-attention path rounds to
f16 and the noise floor rises about 50 times.
"""
from __future__ import annotations

import ctypes
import os
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .gguf import ExportError, base_gguf, find_llama_cpp, own_process_group, weight_files
from .streamed import load_streamed

GAP_FACTOR = 2.0       # pass when gap <= GAP_FACTOR * G
EFFECT_FACTOR = 100.0  # and effect >= EFFECT_FACTOR * G
TOP_K = 10
CLAMP_NATS = 16.0      # llama-perplexity clamps log-probs more than this below the maximum (stored as NaN here)
RAM_HEADROOM = 1.25    # fp32 weights x this: activations, the adapter, Python
RAM_STREAMED = 2 << 30 # one layer at a time: this on top (Python, activations, the log-probs, a weight being cast)

DEFAULT_PROMPTS = (
    "The quick brown fox jumps over the lazy dog while the farmer counts his sheep in the evening light. ",
    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))  # prints 5\n",
    "In 1969 the first humans walked on the Moon, and millions watched the grainy pictures on television. ",
    "Reverse engineering starts with reading the import table, then the strings, then the entry point. ",
)


# ---------------------------------------------------------------------------------------------------------------
# RAM
# ---------------------------------------------------------------------------------------------------------------

def free_ram_bytes() -> int:
    """Available physical RAM now (psutil when installed, else the OS calls). Tests monkeypatch this."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    if sys.platform == "win32":
        class _Mem(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ave", ctypes.c_ulonglong)]

        m = _Mem()
        m.length = ctypes.sizeof(_Mem)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return int(m.avail)
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise ExportError("cannot read the free RAM on this system")


def fp32_param_bytes(base_path: Path) -> int:
    """4 bytes per parameter of the base's safetensors files, counted from the headers (no tensor is read)."""
    import json

    total = 0
    for p in weight_files(base_path):
        with open(p, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n).decode("utf-8"))
        for k, v in header.items():
            if k != "__metadata__":
                total += int(np.prod(v["shape"], dtype=np.int64)) * 4
    return total


def require_ram(base_path: Path, held: int | None = None) -> int:
    """Refuse (ExportError) when the free RAM is too little for the HF side; return the bytes needed. `held`: the most
    fp32 bytes a streamed base holds at once (streamed.load_streamed); None: the whole base in fp32 on the CPU."""
    if held is None:
        need, what = int(fp32_param_bytes(base_path) * RAM_HEADROOM), "the base in fp32 on the CPU"
    else:
        need, what = int(held * RAM_HEADROOM) + RAM_STREAMED, "the base in fp32 on the CPU, one layer at a time"
    have = free_ram_bytes()
    if have < need:
        raise ExportError(f"The logits check needs about {need / 2**30:.1f} GiB of free RAM ({what}) "
                          f"and only {have / 2**30:.1f} GiB is free. Close other programs, run the check "
                          f"on a machine with more RAM, or skip it (--gguf without --check).")
    return need


# ---------------------------------------------------------------------------------------------------------------
# llama.cpp side
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class LlamaLogprobs:
    n_ctx: int
    first: int
    tokens: np.ndarray  # [n_chunk, n_ctx] int32: exactly what llama.cpp evaluated (before its BOS substitution)
    logp: np.ndarray    # [n_chunk, n_pos, n_vocab] float32 log-softmax; NaN where clamped (> 16 nats below the max)
    step: np.ndarray    # [n_chunk, n_pos] the uint16 step size (nats)


def read_logits_file(path: Path) -> LlamaLogprobs:
    """Read llama-perplexity's `--kl-divergence-base` file."""
    raw = Path(path).read_bytes()
    if raw[:8] != b"_logits_":
        raise ExportError(f"{path}: not a llama-perplexity logits file")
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


def run_llama(binary: Path, model_gguf: Path, lora_gguf: Path | None, text: str, *, n_ctx: int, chunks: int,
              threads: int, timeout: int = 1800) -> LlamaLogprobs:
    """Run llama-perplexity in exact mode on `text` (CPU only), with the GGUF adapter when given."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        text_file, out = td / "prompt.txt", td / "logits.bin"
        text_file.write_text(text, encoding="utf-8")
        cmd = [str(binary), "-m", str(model_gguf), "-f", str(text_file), "-c", str(n_ctx), "-b", str(n_ctx),
               "--chunks", str(chunks), "-t", str(threads), "--kl-divergence-base", str(out), "--seed", "0",
               "-fa", "off", "-ctk", "f32", "-ctv", "f32",
               "-ngl", "0", "--device", "none"]  # never a GPU, also on Vulkan / HIP / SYCL builds
        if lora_gguf is not None:
            cmd += ["--lora", str(lora_gguf)]
        # No repacking: on some CPUs llama.cpp copies the whole model into its own layout, all of it in RAM. Without, it
        # maps the GGUF, which the system can page out. By environment (the name newer and older builds know), because a
        # build without the option refuses the flag.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", LLAMA_ARG_REPACK="0", LLAMA_ARG_NO_REPACK="1")
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                               timeout=timeout, **own_process_group())
        except subprocess.TimeoutExpired as e:
            raise ExportError(f"llama-perplexity did not finish within {timeout} s") from e
        if p.returncode != 0 or not out.is_file():
            raise ExportError(f"llama-perplexity failed ({p.returncode}):\n{(p.stdout + p.stderr)[-3000:]}")
        return read_logits_file(out)


_GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # bytes of a scalar, by type id
_GGUF_STRING, _GGUF_ARRAY, _GGUF_BOOL, _GGUF_U32 = 8, 9, 7, 4


def _gguf_scalars(gguf_path, wanted) -> dict:
    """The u32 and bool values of the `wanted` keys that a little-endian GGUF (version 2 or 3) has, read from its
    header alone. gguf.GGUFReader builds Python objects for every token of the vocabulary first (8 s for Qwen3's).
    Raises ValueError (or struct.error, UnicodeDecodeError) for anything this reader does not know."""
    import mmap
    import struct

    out = {}
    with open(gguf_path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        magic, version, _tensors, count = struct.unpack_from("<4sIQQ", m, 0)
        if magic != b"GGUF" or version not in (2, 3):
            raise ValueError(f"not a little-endian GGUF 2 or 3 ({magic!r}, version {version})")
        pos = 24

        def number(fmt: str) -> int:
            nonlocal pos
            (v,) = struct.unpack_from(fmt, m, pos)
            pos += struct.calcsize(fmt)
            return v

        for _ in range(count):
            n = number("<Q")
            key = m[pos:pos + n].decode("utf-8")
            pos += n
            kind = number("<I")
            if key in wanted:
                if kind not in (_GGUF_BOOL, _GGUF_U32):
                    raise ValueError(f"{key} has type {kind}")
                out[key] = bool(number("<B")) if kind == _GGUF_BOOL else number("<I")
                if len(out) == len(wanted):
                    break
                continue
            items = 1
            if kind == _GGUF_ARRAY:
                kind, items = number("<I"), number("<Q")
            if kind == _GGUF_STRING:
                for _i in range(items):
                    pos += 8 + struct.unpack_from("<Q", m, pos)[0]
            elif kind in _GGUF_SIZES:
                pos += items * _GGUF_SIZES[kind]
            else:
                raise ValueError(f"{key} has type {kind}")
    return out


def _gguf_bos_id(gguf_path: Path) -> int | None:
    """The BOS id llama.cpp puts at every chunk's first position, or None when the vocab does not add one."""
    import struct

    add_key, bos_key = "tokenizer.ggml.add_bos_token", "tokenizer.ggml.bos_token_id"
    try:
        found = _gguf_scalars(gguf_path, (add_key, bos_key))
        return int(found[bos_key]) if found.get(add_key) and bos_key in found else None
    except (ValueError, struct.error):  # (gguf's own reader knows more kinds of file)
        pass
    from gguf import GGUFReader

    r = GGUFReader(str(gguf_path))
    add = r.fields.get(add_key)
    bos = r.fields.get(bos_key)
    if add is None or bos is None or not bool(add.contents()):
        return None
    return int(bos.contents())


# ---------------------------------------------------------------------------------------------------------------
# HF side and the numbers
# ---------------------------------------------------------------------------------------------------------------

def hf_logprobs(model, ll: LlamaLogprobs, bos_id: int | None) -> np.ndarray:
    """HF log-softmax at the positions llama.cpp saved, from the same token ids ([n_chunk, n_pos, vocab])."""
    import torch

    ids = torch.from_numpy(ll.tokens.astype(np.int64))
    if bos_id is not None:
        ids[:, 0] = bos_id
    with torch.no_grad():
        lg = model(input_ids=ids).logits.float()
    if bool(torch.isnan(lg).any()):
        raise ExportError("the Hugging Face model gave NaN logits: nothing to compare llama.cpp with")
    n_pos = ll.n_ctx - 1 - ll.first
    return torch.log_softmax(lg[:, ll.first:ll.first + n_pos], dim=-1).numpy()


def max_topk_gap(hf: np.ndarray, other: np.ndarray, k: int = TOP_K) -> float:
    """max |hf - other| over HF's top-k tokens at every position; a NaN in `other` at a top-k token (clamped by
    llama.cpp) counts as CLAMP_NATS."""
    v = min(hf.shape[-1], other.shape[-1])
    hf, other = hf[..., :v], other[..., :v]
    top = np.argsort(-hf, axis=-1)[..., :k]
    diff = np.abs(np.take_along_axis(hf, top, -1) - np.take_along_axis(other, top, -1))
    # NaN at one of HF's top tokens means llama.cpp put it more than 16 nats down (clamped): a gap of at least the
    # clamp, never a skipped entry.
    diff = np.where(np.isnan(diff), CLAMP_NATS, diff)
    return float(diff.max())


def judge(g: float, gap: float, effect: float, resolution: float) -> dict:
    """The verdict from the three numbers and the log-prob file's resolution (its largest uint16 step, in nats)."""
    g_eff = max(g, resolution / 2.0)
    floor = g_eff > g
    gap_limit, effect_min = GAP_FACTOR * g_eff, EFFECT_FACTOR * g_eff
    passed = bool(gap <= gap_limit and effect >= effect_min)
    if not passed:
        verdict = "fail"
    elif floor and gap > GAP_FACTOR * g:
        verdict = "pass (at measurement resolution)"
    else:
        verdict = "pass"
    return {"passed": passed, "verdict": verdict, "G": g, "G_effective": g_eff, "g_floor_applied": floor,
            "resolution": resolution, "gap": gap, "effect": effect, "gap_limit": gap_limit,
            "effect_min": effect_min, "gap_over_G": gap / g_eff, "effect_over_G": effect / g_eff}


def _prompt_text(prompts, tokenizer, need_tokens: int) -> str:
    """The prompts joined, repeated until the tokenizer counts at least `need_tokens` (llama.cpp needs n_chunk
    full chunks)."""
    text = "\n\n".join(prompts)
    n = len(tokenizer(text, add_special_tokens=False)["input_ids"]) or 1
    reps = max(1, -(-need_tokens // n))
    return "\n\n".join([text] * (reps + 1))  # +1: a margin for BOS and token-boundary differences


def logits_check(base_path, peft_dir, gguf_adapter, *, llama_cpp_dir=None, prompts=None, cache_dir=None,
                 appdata=None, n_ctx: int = 32, chunks: int = 3, threads: int | None = None,
                 log=print) -> dict:
    """Compare llama.cpp (base GGUF + `gguf_adapter`) with HF + PEFT on the unquantized base at `base_path`.

    Returns {passed, verdict, g_floor_applied, resolution, gap, G, G_effective, effect, gap_limit, effect_min,
    gap_over_G, effect_over_G, positions, prompts, mode, base_gguf, adapter_gguf, llama_perplexity}. Raises
    ExportError when llama-perplexity or a converter is missing, or the free RAM is too little for the HF side
    (checked before anything is converted)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_path, peft_dir, gguf_adapter = Path(base_path), Path(peft_dir), Path(gguf_adapter)
    prompts = tuple(prompts) if prompts else DEFAULT_PROMPTS
    lc = find_llama_cpp(llama_cpp_dir, appdata=appdata)
    binary = lc.find_binary("llama-perplexity")
    if binary is None:
        raise ExportError(f"llama-perplexity not found.\n{lc.report()}")
    streamed = load_streamed(base_path)  # (its weights stay in the checkpoint's files until a layer runs)
    need = require_ram(base_path, None if streamed is None else streamed[1])
    log(f"logits check: needs about {need / 2**30:.2f} GiB RAM, using {binary}")
    threads = threads or max(1, (os.cpu_count() or 2) // 2)

    base = base_gguf(base_path, llama_cpp_dir=llama_cpp_dir, cache_dir=cache_dir, appdata=appdata)
    bos_id = _gguf_bos_id(base)
    tokenizer = AutoTokenizer.from_pretrained(str(base_path))
    text = _prompt_text(prompts, tokenizer, 2 * n_ctx * chunks)

    log("logits check: llama.cpp, base only")
    ll_base = run_llama(binary, base, None, text, n_ctx=n_ctx, chunks=chunks, threads=threads)
    log("logits check: llama.cpp, base + adapter")
    ll_lora = run_llama(binary, base, gguf_adapter, text, n_ctx=n_ctx, chunks=chunks, threads=threads)
    if not np.array_equal(ll_base.tokens, ll_lora.tokens):
        raise ExportError("llama.cpp evaluated different tokens with and without the adapter (unexpected)")

    log("logits check: Hugging Face on the CPU (fp32)")
    from peft import PeftModel

    if streamed is not None:
        model = streamed[0]
    else:
        model = AutoModelForCausalLM.from_pretrained(str(base_path), dtype=torch.float32, use_kernels=False).eval()
    hf_base = hf_logprobs(model, ll_base, bos_id)
    model = PeftModel.from_pretrained(model, str(peft_dir)).eval()
    hf_lora = hf_logprobs(model, ll_lora, bos_id)

    g = max_topk_gap(hf_base, ll_base.logp)
    gap = max_topk_gap(hf_lora, ll_lora.logp)
    effect = max_topk_gap(hf_lora, hf_base)
    res = judge(g, gap, effect, float(max(ll_base.step.max(), ll_lora.step.max())))
    if res["g_floor_applied"]:
        log(f"logits check: measured G {g:.2e} is below the log-prob file's resolution; using "
            f"{res['G_effective']:.2e} (half a step) as G")
    return {
        **res,
        "positions": int(np.prod(hf_lora.shape[:-1])),
        "prompts": list(prompts),
        "mode": "exact: -fa off -ctk f32 -ctv f32",
        "base_gguf": str(base),
        "adapter_gguf": str(gguf_adapter),
        "llama_perplexity": str(binary),
    }
