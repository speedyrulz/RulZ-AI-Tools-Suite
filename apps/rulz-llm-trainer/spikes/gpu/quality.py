"""M0.6: how much does a quantized base cost in held-out loss? bf16 vs int8 (W8A8) vs 4-bit (nvfp4 storage, dequantized
on the fly) on a small real model, before any training and after a short LoRA run.

Per base format (same seed, same data order, same LoRA init): load the model, quantize the decoder Linears, held-out
loss of the base model (assistant/response tokens only), attach LoRA (rank 16 on every Linear of every layer), train
`--steps` steps with plain AdamW, held-out loss again. Output: JSON + a markdown table with the loss gap of int8 and
4-bit against bf16 before and after training.

Defaults: model Qwen/Qwen3-0.6B (Apache-2.0, about 1.2 GB of bf16 weights); data databricks/databricks-dolly-15k
(CC BY-SA 3.0; one 13 MB jsonl file; a measurement only, nothing is redistributed), formatted as ChatML text, loss on
the response tokens only.

Run:  python quality.py --out results/quality.json
Dry:  CUDA_VISIBLE_DEVICES=-1 python quality.py --dry-run   (tiny random Qwen3 model, synthetic data, CPU)
"""
from __future__ import annotations

import _common

_common.preselect_gpu()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

import families as fam  # noqa: E402
import lossheads  # noqa: E402
from _common import GIB, cleanup, md_table, say, sync, write_json  # noqa: E402

FORMATS = ["bf16", "int8", "4bit"]
LICENCE = {"databricks/databricks-dolly-15k": "CC BY-SA 3.0", "Qwen/Qwen3-0.6B": "Apache-2.0"}


# ------------------------------------------------------------------------------------------------ data


class ByteTokenizer:
    """Dry-run tokenizer: UTF-8 bytes as ids (vocab 256)."""
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


class HFTokenizer:
    def __init__(self, tok):
        self.tok = tok
        self.vocab_size = len(tok)

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]


def load_pairs(path: str | None, dry_run: bool, seed: int) -> tuple[list[tuple[str, str]], dict]:
    """(prompt, response) pairs in a seeded shuffled order, plus the data's provenance."""
    if dry_run:
        rng = random.Random(seed)
        pairs = []
        for _ in range(400):
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            pairs.append((f"Add {a} and {b}.", f"The sum of {a} and {b} is {a + b}."))
        return pairs, {"dataset": "synthetic arithmetic (dry run)", "licence": "n/a"}
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset")
        prov = {"dataset": "databricks/databricks-dolly-15k", "licence": LICENCE["databricks/databricks-dolly-15k"]}
    else:
        prov = {"dataset": str(path), "licence": "unknown (user supplied)"}
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            prompt = row["instruction"] + (("\n\n" + row["context"]) if row.get("context") else "")
            resp = row["response"].strip()
            if prompt.strip() and resp:
                pairs.append((prompt.strip(), resp))
    random.Random(seed).shuffle(pairs)
    return pairs, prov


def encode_sample(tok, prompt: str, response: str, max_len: int) -> tuple[list[int], list[int]] | None:
    """ChatML text -> (input ids, labels); labels are -100 on the prompt part. Over-long samples are cut at max_len
    (the response end then is missing, which both evaluation and training see the same way)."""
    p = tok.encode(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n")
    r = tok.encode(f"{response}<|im_end|>")
    ids = (p + r)[:max_len]
    labels = ([lossheads.IGNORE] * len(p) + r)[:max_len]
    if sum(1 for x in labels if x != lossheads.IGNORE) < 2:
        return None
    return ids, labels


def build_sets(tok, pairs, n_eval: int, n_train: int, max_len: int):
    enc = (encode_sample(tok, p, r, max_len) for p, r in pairs)
    samples = [s for s in enc if s is not None]
    if len(samples) < n_eval + n_train:
        raise SystemExit(f"only {len(samples)} usable samples, need {n_eval + n_train}")
    return samples[:n_eval], samples[n_eval:n_eval + n_train]


def collate(batch, device):
    n = max(len(i) for i, _ in batch)
    ids = torch.zeros(len(batch), n, dtype=torch.long)
    lab = torch.full((len(batch), n), lossheads.IGNORE, dtype=torch.long)
    att = torch.zeros(len(batch), n, dtype=torch.long)
    for j, (i, l) in enumerate(batch):
        ids[j, :len(i)] = torch.tensor(i)
        lab[j, :len(l)] = torch.tensor(l)
        att[j, :len(i)] = 1
    return ids.to(device), lab.to(device), att.to(device)


# ------------------------------------------------------------------------------------------------ model


def load_model(args, device):
    from transformers import AutoModelForCausalLM

    if args.dry_run:
        d, _ = fam.tiny_config_dict("qwen3")
        tc = fam.text_config(d)
        torch.manual_seed(args.seed)
        model = AutoModelForCausalLM.from_config(tc, dtype=torch.bfloat16)
        return model.to(device), tc
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, use_kernels=False)
    tc = model.config.get_text_config()
    return model.to(device), tc


def prepare(model, base_format: str, args) -> dict:
    """Quantize the decoder layers' Linears (embeddings and lm_head stay bf16)."""
    from rulzllm.common import quant

    layers = model.base_model.layers
    info = fam.quantize_layer(layers, base_format, next(model.parameters()).device, args.quant_min_dim)
    if base_format == "int8":
        quant.configure_int8(layers, True, args.int8_backward)
    for p in model.parameters():
        p.requires_grad_(False)
    return info


def hidden_and_loss(model, ids, labels, att, chunk: int, reduction: str):
    """Chunked cross-entropy of the next-token labels through the model's own lm_head weight."""
    h = model.base_model(input_ids=ids, attention_mask=att).last_hidden_state
    h = h[:, :-1].reshape(-1, h.shape[-1])
    y = labels[:, 1:].reshape(-1)
    return lossheads.chunked_ce_loss(h, model.get_output_embeddings().weight, y, chunk, reduction=reduction), \
        int((y != lossheads.IGNORE).sum())


@torch.no_grad()
def eval_loss(model, samples, device, batch: int, chunk: int) -> dict:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(samples), batch):
        ids, lab, att = collate(samples[i:i + batch], device)
        loss, cnt = hidden_and_loss(model, ids, lab, att, chunk, "sum")
        tot += float(loss)
        n += cnt
    return {"loss": tot / max(n, 1), "tokens": n, "ppl": math.exp(min(tot / max(n, 1), 50))}


def train(model, injected, train_set, args, device) -> dict:
    from rulzllm.common import lora

    params = list(lora.lora_parameters(injected))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warm = min(args.warmup_steps, max(1, args.steps // 4))

    def lr_at(step: int) -> float:
        if step < warm:
            return args.lr * (step + 1) / warm
        t = (step - warm) / max(1, args.steps - warm)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

    model.train()
    curve, t0 = [], time.perf_counter()
    for step in range(args.steps):
        batch = train_set[(step * args.batch_size) % len(train_set):][:args.batch_size]
        if len(batch) < args.batch_size:
            batch = train_set[:args.batch_size]
        ids, lab, att = collate(batch, device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss, cnt = hidden_and_loss(model, ids, lab, att, args.ce_chunk, "mean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % args.log_every == 0 or step == args.steps - 1:
            curve.append({"step": step, "loss": float(loss.detach()), "lr": lr_at(step)})
            say(f"    step {step:4d}/{args.steps} loss {float(loss.detach()):.4f} lr {lr_at(step):.2e}")
    sync(device)
    return {"curve": curve, "seconds": time.perf_counter() - t0, "final_train_loss": curve[-1]["loss"],
            "lora_params": sum(p.numel() for p in params)}


def run_format(fmt: str, args, device, eval_set, train_set) -> dict:
    from rulzllm.common import lora

    say(f"== base format {fmt}")
    rec: dict = {"format": fmt}
    model, tc = load_model(args, device)
    rec["quantized"] = prepare(model, fmt, args)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rec["before"] = eval_loss(model, eval_set, device, args.eval_batch, args.ce_chunk)
    say(f"   held-out loss before training: {rec['before']['loss']:.4f} (ppl {rec['before']['ppl']:.2f}, "
        f"{rec['before']['tokens']} tokens)")
    torch.manual_seed(args.seed)  # the same LoRA init for every format
    layers = model.base_model.layers
    names, _ = fam.lora_target_names(layers, args.rank)
    injected = lora.inject_lora(layers, args.rank, float(args.alpha), [], names=names)
    rec["lora_wrapped"] = len(names)
    rec["train"] = train(model, injected, train_set, args, device)
    rec["after"] = eval_loss(model, eval_set, device, args.eval_batch, args.ce_chunk)
    say(f"   held-out loss after {args.steps} steps: {rec['after']['loss']:.4f} (ppl {rec['after']['ppl']:.2f})")
    if device.type == "cuda":
        rec["peak_alloc_gib"] = torch.cuda.max_memory_allocated(device) / GIB
    del model, injected
    cleanup(device)
    return rec


def summarize(results: dict) -> str:
    by = {r["format"]: r for r in results["formats"]}
    base = by.get("bf16")
    rows = []
    for fmt in FORMATS:
        r = by.get(fmt)
        if r is None:
            continue
        gb = None if base is None else r["before"]["loss"] - base["before"]["loss"]
        ga = None if base is None else r["after"]["loss"] - base["after"]["loss"]
        rows.append([fmt, r["before"]["loss"], gb, r["after"]["loss"], ga, r["before"]["loss"] - r["after"]["loss"],
                     r["train"]["final_train_loss"], round(r["train"]["seconds"], 1), r.get("peak_alloc_gib")])
    return md_table(["base", "held-out loss before", "gap vs bf16", "held-out loss after", "gap vs bf16",
                     "LoRA gain", "final train loss", "train s", "peak GiB"], rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="repo id or local folder (under 2 GB of weights)")
    ap.add_argument("--dataset-file", default=None, help="jsonl with instruction/context/response (default: dolly)")
    ap.add_argument("--formats", nargs="+", default=FORMATS, choices=FORMATS)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--eval-samples", type=int, default=256)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--ce-chunk", type=int, default=4096)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--quant-min-dim", type=int, default=1024)
    ap.add_argument("--int8-backward", choices=["bf16", "int8"], default="bf16")
    ap.add_argument("--min-free-gib", type=float, default=6.0, help="refuse to start with less free GPU memory")
    ap.add_argument("--gpu", type=int, default=None, help="PCI-bus-order index of the card (nvidia-smi index)")
    ap.add_argument("--out", default=str(_common.HERE / "results" / "quality.json"))
    ap.add_argument("--dry-run", action="store_true", help="tiny random model + synthetic data on the CPU")
    args = ap.parse_args(argv)

    device = _common.pick_device(args.dry_run)
    if args.dry_run:
        args.steps, args.batch_size, args.max_len, args.rank, args.alpha = 20, 4, 128, 8, 16.0
        args.eval_samples, args.eval_batch, args.quant_min_dim, args.log_every = 32, 8, 32, 5
        args.lr, args.warmup_steps, args.ce_chunk = 2e-3, 4, 64
        args.out = str(Path(args.out).with_name("quality.dry-run.json"))
    else:
        _common.require_free_memory(device, args.min_free_gib)
    say(f"device {device}; versions {json.dumps(_common.versions())}")
    gpu = _common.gpu_info(device)
    say(f"gpu {json.dumps({k: v for k, v in gpu.items() if k != 'arch_list'})}")

    pairs, prov = load_pairs(args.dataset_file, args.dry_run, args.seed)
    if args.dry_run:
        tok = ByteTokenizer()
    else:
        from transformers import AutoTokenizer

        tok = HFTokenizer(AutoTokenizer.from_pretrained(args.model))
    eval_set, train_set = build_sets(tok, pairs, args.eval_samples, args.steps * args.batch_size, args.max_len)
    say(f"data: {prov['dataset']} ({prov['licence']}); {len(eval_set)} held-out and {len(train_set)} training samples, "
        f"max {args.max_len} tokens; held-out response tokens {sum(sum(1 for x in l if x >= 0) for _, l in eval_set)}")

    results: dict = {"script": "quality.py", "dry_run": bool(args.dry_run), "model": args.model if not args.dry_run
                     else "tiny random qwen3", "model_licence": LICENCE.get(args.model, "see model card"),
                     "data": prov, "args": vars(args), "versions": _common.versions(), "gpu": gpu, "formats": []}
    for fmt in args.formats:
        results["formats"].append(run_format(fmt, args, device, eval_set, train_set))
        write_json(args.out, results)
    table = summarize(results)
    results["table_markdown"] = table
    write_json(args.out, results)
    md_path = Path(args.out).with_suffix(".md")
    md_path.write_text(f"## Quality of quantized bases ({results['model']}, {args.steps} LoRA steps rank {args.rank}"
                       f"{', DRY RUN: not a measurement' if args.dry_run else ''})\n\n{table}\n", encoding="utf-8")
    say(f"wrote {args.out} and {md_path}")
    print(table, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
