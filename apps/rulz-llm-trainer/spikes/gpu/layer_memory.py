"""M0.5: GPU memory of ONE decoder layer's LoRA training step at real shapes, the loss head on its own, and a
whole-model estimate (one card and a two-card split) built from those measurements.

Per target config (config.json only, random weights) and per base format (bf16 | int8 | 4bit):
  * one layer of each kind (full attention, linear attention / sliding attention; MoE with the real expert count),
    LoRA rank 16 on every Linear of the layer (routed experts and the router frozen),
  * batch 1, bf16 activations, sequence lengths 4096 8192 16384 24576, the allocator capped (--cap-gib, default 15),
  * a step = forward under non-reentrant checkpoint with the checkpointed input offloaded to pinned RAM
    (rulzllm.common.actoffload, CUDA only), then recompute + backward; peaks read around each phase,
  * the loss head: embedding + final norm + lm_head + chunked cross-entropy (and Liger's fused one when it runs).
Then `estimate`: whole-model peak per card, pinned RAM for the offloaded inputs, one table per config.

Run:    python layer_memory.py --config qwen3-8b qwen3.6-27b --out-dir results/layer_memory
Offline: python layer_memory.py --estimate-only results/layer_memory   (re-runs the estimate from saved JSON)
Dry:    CUDA_VISIBLE_DEVICES=-1 python layer_memory.py --dry-run         (tiny CPU shapes; memory numbers are None)
"""
from __future__ import annotations

import _common

_common.preselect_gpu()

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402

import families as fam  # noqa: E402
import lossheads  # noqa: E402
from _common import GIB, cleanup, gib, md_table, say, sync, write_json  # noqa: E402

DEFAULT_LENS = [4096, 8192, 16384, 24576]
BASE_FORMATS = ["bf16", "int8", "4bit"]
LORA_STATE_BYTES_PER_PARAM = 16  # fp32 param 4 + fp32 grad 4 + AdamW exp_avg 4 + exp_avg_sq 4
DEFAULT_CONTEXT_BYTES = int(0.6 * GIB)  # used only when the context could not be measured (plan: roughly 0.6-1 GB)


# ------------------------------------------------------------------------------------------------ memory probes


class Mem:
    """Allocator readings; every method returns None on the CPU (a dry run has no GPU memory to read)."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"

    def alloc(self):
        return torch.cuda.memory_allocated(self.device) if self.cuda else None

    def reserved(self):
        return torch.cuda.memory_reserved(self.device) if self.cuda else None

    def reset(self):
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_alloc(self):
        return torch.cuda.max_memory_allocated(self.device) if self.cuda else None

    def peak_reserved(self):
        return torch.cuda.max_memory_reserved(self.device) if self.cuda else None


def _sub(a, b):
    return None if a is None or b is None else a - b


def _smi_used_mib(index: int) -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            i, used = [s.strip() for s in line.split(",")]
            if int(i) == index:
                return int(used)
    except Exception:  # noqa: BLE001
        pass
    return None


def smi_used_before_init() -> int | None:
    """nvidia-smi's used MiB on the selected card; call it before this process touches the card with torch (any
    torch.cuda call that needs the device creates the context)."""
    import os

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    idx = int(vis.split(",")[0]) if vis.split(",")[0].strip().isdigit() else 0
    return _smi_used_mib(idx)


def measure_context(device, before_mib: int | None) -> dict:
    """What the CUDA context costs on this card: nvidia-smi's used memory before and after this process runs its first
    kernels (bf16 matmul, int8 matmul, sdpa: cuBLAS and kernel modules load), minus what torch's allocator holds.
    Other programs allocating at the same moment add noise (the plan notes other programs hold VRAM on the 5060 Ti),
    so the values are returned for the report and the default is used when nvidia-smi cannot be read."""
    mem = Mem(device)
    if not mem.cuda:
        return {"measured": False, "context_bytes": DEFAULT_CONTEXT_BYTES, "source": "dry-run default"}
    import os

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    idx = int(vis.split(",")[0]) if vis.split(",")[0].strip().isdigit() else 0
    before = before_mib
    a = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    (a @ a).sum().item()
    ai = torch.randint(-5, 5, (32, 32), device=device, dtype=torch.int8)
    torch._int_mm(ai, ai.t().contiguous().t())
    q = torch.randn(1, 4, 128, 64, device=device, dtype=torch.bfloat16)
    nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True).sum().item()
    sync(device)
    after = _smi_used_mib(idx)
    reserved = mem.reserved()
    out = {"torch_reserved_after_init_bytes": reserved, "smi_used_before_mib": before, "smi_used_after_mib": after}
    if before is not None and after is not None and after > before:
        out.update(measured=True, context_bytes=int((after - before) * (1 << 20) - (reserved or 0)),
                   source="nvidia-smi before/after first kernels")
    else:
        out.update(measured=False, context_bytes=DEFAULT_CONTEXT_BYTES, source="default (nvidia-smi unusable)")
    return out


# ------------------------------------------------------------------------------------------------ one layer step


class _Owner:
    """What checkpointing.checkpointed() reads off its owner."""

    def __init__(self, offload):
        self.activation_offload = offload
        self.save_attention = False


def layer_step(layer: nn.Module, kwargs: dict, seq_len: int, hidden: int, device, owner: _Owner, mem: Mem) -> dict:
    """One forward + recompute + backward of `layer` at `seq_len` tokens; returns the readings (bytes, seconds).
    The checkpointed input is a non-leaf, so once it is offloaded and the local name is dropped its GPU copy is
    freed, as it would be between two layers of the real model."""
    from rulzllm.common.checkpointing import checkpointed

    out: dict = {"seq_len": seq_len}
    dtype = torch.bfloat16
    leaf = torch.zeros(1, device=device, requires_grad=True)
    base_alloc, base_res = mem.alloc(), mem.reserved()
    base_x = torch.randn(1, seq_len, hidden, device=device, dtype=dtype)
    g = torch.randn(1, seq_len, hidden, device=device, dtype=dtype)
    x = base_x + leaf.to(dtype)
    del base_x

    def fn(h):
        return layer(h, **kwargs)

    stage = "forward"
    try:
        sync(device)
        mem.reset()
        t0 = time.perf_counter()
        y = checkpointed(owner, fn, x)
        del x
        sync(device)
        out["time_fwd_s"] = time.perf_counter() - t0
        out["peak_fwd_alloc"], out["peak_fwd_reserved"] = mem.peak_alloc(), mem.peak_reserved()
        out["alloc_after_fwd"] = mem.alloc()
        stage = "backward"
        mem.reset()
        t1 = time.perf_counter()
        y.backward(g)
        sync(device)
        out["time_bwd_s"] = time.perf_counter() - t1
        out["peak_bwd_alloc"], out["peak_bwd_reserved"] = mem.peak_alloc(), mem.peak_reserved()
    except torch.cuda.OutOfMemoryError as e:
        out["oom"] = True
        out["oom_stage"] = stage
        out["oom_message"] = str(e).splitlines()[0][:240]
        return out
    out["oom"] = False
    out["base_alloc"], out["base_reserved"] = base_alloc, base_res
    out["peak_fwd_extra"] = _sub(out["peak_fwd_alloc"], base_alloc)
    out["peak_bwd_extra"] = _sub(out["peak_bwd_alloc"], base_alloc)
    out["peak_fwd_extra_reserved"] = _sub(out["peak_fwd_reserved"], base_res)
    out["peak_bwd_extra_reserved"] = _sub(out["peak_bwd_reserved"], base_res)
    out["ckpt_input_bytes"] = seq_len * hidden * 2
    out["offloaded_bytes"] = owner.activation_offload.take_bytes() if owner.activation_offload is not None else 0
    grads = [p.grad for p in layer.parameters() if p.requires_grad and p.grad is not None]
    out["lora_params_with_grad"] = len(grads)
    out["grad_is_finite"] = bool(all(torch.isfinite(g_).all().item() for g_ in grads)) and bool(grads)
    return out


def measure_layer(tc, plan_entry: dict, base_format: str, lens: list[int], device, args, mem: Mem,
                  tile_mlp: int = 0) -> dict:
    """Build one layer of the kind, quantize it, attach LoRA, run the steps. Returns the kind's record."""
    from rulzllm.common.actoffload import ActivationOffload

    rec: dict = {"kind": plan_entry["kind"], "index": plan_entry["index"], "count": plan_entry["count"]}
    t0 = time.perf_counter()
    try:
        layer = fam.build_layer(tc, plan_entry["index"], device)
        qinfo = fam.quantize_layer(layer, base_format, device, args.quant_min_dim)
        if base_format == "int8":
            from rulzllm.common import quant

            quant.configure_int8(layer, True, args.int8_backward)
        li = fam.attach_lora(layer, args.lora_rank)
        tiled = fam.apply_tiled_mlp(layer, tile_mlp)
    except torch.cuda.OutOfMemoryError as e:
        rec.update(build_oom=True, oom_message=str(e).splitlines()[0][:240])
        cleanup(device)
        return rec
    sync(device)
    lora_ids = {id(p) for p in layer.parameters() if p.requires_grad}
    rec.update(tile_mlp=tile_mlp, tiled_modules=tiled, build_oom=False, build_seconds=round(time.perf_counter() - t0, 2), quantized=qinfo,
               lora_wrapped=li["n_wrapped"], lora_skipped_small=li["skipped"], lora_params=li["lora_params"],
               weights_base_bytes=fam.tensor_bytes(layer, lora_ids), alloc_with_layer=mem.alloc(), steps={},
               shared_bytes={})
    owner = _Owner(ActivationOffload() if mem.cuda else None)
    rotary = fam.build_rotary(tc, device)
    hidden = int(tc.hidden_size)
    layer.train()
    # warm-up at a small length so kernel compilation / library loading is not in the timings or the peaks
    warm = fam.make_inputs(tc, plan_entry["kind"], min(512, lens[0]), device, rotary)
    warm_res = layer_step(layer, warm.kwargs, min(512, lens[0]), hidden, device, owner, mem)
    rec["warmup_oom"] = warm_res.get("oom", False)
    del warm
    for p in layer.parameters():
        p.grad = None
    oom_seen = False
    for L in lens:
        if oom_seen:
            rec["steps"][str(L)] = {"seq_len": L, "oom": True, "skipped": "an earlier length ran out of memory"}
            continue
        say(f"  {base_format:5s} tile={tile_mlp:<5d} kind={plan_entry['kind']:17s} L={L}")
        try:
            shared = fam.make_inputs(tc, plan_entry["kind"], L, device, rotary)
        except torch.cuda.OutOfMemoryError as e:
            rec["steps"][str(L)] = {"seq_len": L, "oom": True, "oom_stage": "mask/rotary build",
                                    "oom_message": str(e).splitlines()[0][:240]}
            oom_seen = True
            cleanup(device)
            continue
        rec["shared_bytes"][str(L)] = shared.bytes
        runs = []
        for _ in range(max(1, args.iters)):
            r = layer_step(layer, shared.kwargs, L, hidden, device, owner, mem)
            for p in layer.parameters():
                p.grad = None
            runs.append(r)
            if r.get("oom"):
                break
        del shared
        ok = [r for r in runs if not r.get("oom")]
        if not ok:
            runs[-1]["tile_mlp"] = tile_mlp
            rec["steps"][str(L)] = runs[-1]
            oom_seen = True
        else:
            best = dict(ok[-1])
            for k in ("peak_fwd_extra", "peak_bwd_extra", "peak_fwd_extra_reserved", "peak_bwd_extra_reserved",
                      "peak_fwd_alloc", "peak_bwd_alloc"):
                vals = [r[k] for r in ok if r.get(k) is not None]
                best[k] = max(vals) if vals else None
            best["time_fwd_s"] = statistics.median(r["time_fwd_s"] for r in ok)
            best["time_bwd_s"] = statistics.median(r["time_bwd_s"] for r in ok)
            best["iters"] = len(ok)
            best["tile_mlp"] = tile_mlp
            if len(ok) < len(runs):  # a later iteration ran out of memory: the length does not fit
                best["oom"], best["oom_stage"] = True, runs[-1].get("oom_stage")
                oom_seen = True
            rec["steps"][str(L)] = best
        cleanup(device)
    del layer, owner, rotary
    cleanup(device)
    return rec


# ------------------------------------------------------------------------------------------------ the loss head


def measure_head(info: dict, lens: list[int], device, args, mem: Mem) -> dict:
    """Embedding + final norm + lm_head + cross-entropy at each length, for each loss implementation that runs."""
    V, H = info["vocab"], info["hidden"]
    rec: dict = {"info": info, "ce_chunk": args.ce_chunk, "impl": {}}
    impls = ["chunked"]
    use_liger, why = lossheads.liger_available()
    if args.loss_impl in ("both", "liger"):
        if use_liger:
            impls.append("liger")
        else:
            rec["liger_skipped"] = why
    if args.loss_impl == "liger" and "liger" in impls:
        impls.remove("chunked")
    try:
        emb = nn.Embedding(V, H, device=device, dtype=torch.bfloat16)
        emb.weight.requires_grad_(False)
        head_w = emb.weight if info["tied"] else torch.randn(V, H, device=device, dtype=torch.bfloat16) * 0.02
        norm = nn.RMSNorm(H, eps=1e-6, device=device, dtype=torch.bfloat16)
        norm.weight.requires_grad_(False)
    except torch.cuda.OutOfMemoryError as e:
        rec["build_oom"] = str(e).splitlines()[0][:240]
        cleanup(device)
        return rec
    rec["weights_bytes"] = sum(t.numel() * t.element_size() for t in
                               ({id(emb.weight): emb.weight, id(head_w): head_w, id(norm.weight): norm.weight}).values())
    rec["embedding_bytes"] = emb.weight.numel() * 2
    for name in impls:
        rec["impl"][name] = {}
        oom_seen = False
        for L in lens:
            if oom_seen:
                rec["impl"][name][str(L)] = {"seq_len": L, "oom": True, "skipped": "earlier length ran out of memory"}
                continue
            say(f"  head {name:7s} L={L}")
            res = _head_step(emb, head_w, norm, info, L, name, args.ce_chunk, device, mem)
            rec["impl"][name][str(L)] = res
            oom_seen = bool(res.get("oom"))
            cleanup(device)
    del emb, head_w, norm
    cleanup(device)
    return rec


def _head_step(emb, head_w, norm, info, L, impl, chunk, device, mem: Mem) -> dict:
    V, H = info["vocab"], info["hidden"]
    out: dict = {"seq_len": L}
    stage = "forward"
    try:
        leaf = torch.zeros(1, device=device, requires_grad=True)
        base_alloc, base_res = mem.alloc(), mem.reserved()
        with torch.no_grad():
            ids = torch.randint(0, V, (L,), device=device)
            labels = torch.randint(0, V, (L,), device=device)
            h0 = emb(ids)
        x = h0 + leaf.to(h0.dtype)
        del h0
        sync(device)
        mem.reset()
        t0 = time.perf_counter()
        xn = norm(x)
        if impl == "liger":
            loss = lossheads.liger_ce_loss(xn, head_w, labels, info["softcap"], info["logit_scale"])
        else:
            loss = lossheads.chunked_ce_loss(xn, head_w, labels, chunk, info["softcap"], info["logit_scale"])
        sync(device)
        out["time_fwd_s"] = time.perf_counter() - t0
        out["peak_fwd_alloc"], out["peak_fwd_reserved"] = mem.peak_alloc(), mem.peak_reserved()
        stage = "backward"
        mem.reset()
        t1 = time.perf_counter()
        loss.backward()
        sync(device)
        out["time_bwd_s"] = time.perf_counter() - t1
        out["peak_bwd_alloc"], out["peak_bwd_reserved"] = mem.peak_alloc(), mem.peak_reserved()
        out["loss"] = float(loss.detach().float().cpu())
        out["loss_finite"] = bool(torch.isfinite(loss).item())
        out["oom"] = False
        out["peak_extra"] = _sub(max(out["peak_fwd_alloc"], out["peak_bwd_alloc"]) if mem.cuda else None, base_alloc)
        out["peak_extra_reserved"] = _sub(max(out["peak_fwd_reserved"], out["peak_bwd_reserved"]) if mem.cuda
                                          else None, base_res)
    except torch.cuda.OutOfMemoryError as e:
        out.update(oom=True, oom_stage=stage, oom_message=str(e).splitlines()[0][:240])
    return out


# ------------------------------------------------------------------------------------------------ estimate


def _pick(d: dict, key: str, reserved: bool):
    v = d.get(key + ("_reserved" if reserved else ""))
    return v


def _layer_extra(step: dict, reserved: bool) -> float | None:
    """Transient memory of one layer: the larger of its forward and backward extras."""
    vals = [_pick(step, "peak_fwd_extra", reserved), _pick(step, "peak_bwd_extra", reserved)]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def estimate_config(m: dict, cap_gib: float, card_gibs: tuple[float, float], reserved: bool = False,
                    head_impl: str = "chunked") -> dict:
    """Whole-model peak per card from one config's measurements (`m` = measure_config's record), per base format
    and sequence length, for one card and for the best contiguous two-card split.

    card peak = CUDA context + frozen weights of its layers + LoRA params, grads and AdamW state (16 bytes per LoRA
    param) + resident shared inputs (masks, rotary tables) + [card 0 only: embedding and lm_head] + the transient
    peak: max over (the worst layer's forward/backward extra on that card, [card 0: the loss head's extra]). The
    layer and the loss head never run at once (the forward goes up through the layers, then the head, then the backward
    comes down), so the transient is a max; `conservative` adds them instead (the brief's formula).
    """
    kinds = m["kinds"]
    n_layers = m["n_layers"]
    layer_kind = m["layer_kinds"]
    ctx = m["context"]["context_bytes"]
    head = m["head"]
    hid = head["info"]["hidden"]
    cap = cap_gib * GIB
    res: dict = {"cap_gib": cap_gib, "card_gibs": list(card_gibs), "reserved_based": reserved, "head_impl": head_impl,
                 "context_bytes": ctx, "formats": {}}
    by_kind = {k["kind"]: k for k in kinds}
    for fmt in m["formats"]:
        fres: dict = {"seq_lens": {}, "tile_mlp": m.get("variants", {}).get(fmt, {}).get("tile_mlp", 0)}
        res["formats"][fmt] = fres
        if any(by_kind[k]["per_format"].get(fmt, {}).get("build_oom") for k in by_kind):
            fres["error"] = "a layer of this format did not build within the memory cap"
            continue
        for L in m["seq_lens"]:
            Ls = str(L)
            entry: dict = {"seq_len": L}
            fres["seq_lens"][Ls] = entry
            per_kind = {}
            bad = None
            for k, rec in by_kind.items():
                pf = rec["per_format"].get(fmt)
                step = (pf or {}).get("steps", {}).get(Ls)
                if step is None or step.get("oom"):
                    bad = f"layer kind {k} ran out of memory or was not measured at {L} tokens"
                    break
                per_kind[k] = {"static": pf["weights_base_bytes"] + LORA_STATE_BYTES_PER_PARAM * pf["lora_params"],
                               "extra": _layer_extra(step, reserved) or 0, "shared": pf["shared_bytes"].get(Ls, 0)}
            h_step = head.get("impl", {}).get(head_impl, {}).get(Ls)
            if bad is None and (h_step is None or h_step.get("oom")):
                bad = f"the loss head ({head_impl}) ran out of memory or was not measured at {L} tokens"
            if bad:
                entry.update(fits_one_card=False, fits_two_cards=False, not_measurable=bad)
                continue
            head_static = head["weights_bytes"]
            head_extra = (h_step.get("peak_extra_reserved" if reserved else "peak_extra")) or 0
            ckpt = L * hid * 2
            entry["pinned_ram_bytes"] = n_layers * ckpt
            entry["ckpt_input_bytes"] = ckpt

            def card_peak(layer_idx: list[int], has_head: bool) -> dict:
                kinds_here = {layer_kind[i] for i in layer_idx}
                static = sum(per_kind[layer_kind[i]]["static"] for i in layer_idx)
                shared = sum(per_kind[k]["shared"] for k in kinds_here)
                layer_x = max([per_kind[k]["extra"] for k in kinds_here], default=0)
                transient = max(layer_x, head_extra if has_head else 0)
                parts = {"context": ctx, "layer_weights_and_lora_state": static, "shared_inputs": shared,
                         "embedding_and_lm_head": head_static if has_head else 0,
                         "transient_layer": layer_x, "transient_head": head_extra if has_head else 0}
                peak = ctx + static + shared + (head_static if has_head else 0) + transient
                conservative = ctx + static + shared + (head_static if has_head else 0) + layer_x + (
                    head_extra if has_head else 0)
                return {"layers": len(layer_idx), "peak_bytes": peak, "conservative_bytes": conservative,
                        "parts": parts}

            all_idx = list(range(n_layers))
            one = card_peak(all_idx, True)
            entry["one_card"] = one
            entry["fits_one_card"] = one["peak_bytes"] <= card_gibs[0] * GIB
            best = None
            for k0 in range(0, n_layers + 1):
                c0, c1 = card_peak(all_idx[:k0], True), card_peak(all_idx[k0:], False)
                worst = max(c0["peak_bytes"] / (card_gibs[0] * GIB), c1["peak_bytes"] / (card_gibs[1] * GIB))
                if best is None or worst < best[0]:
                    best = (worst, k0, c0, c1)
            worst, k0, c0, c1 = best
            entry["two_cards"] = {"layers_on_card0": k0, "layers_on_card1": n_layers - k0, "card0": c0, "card1": c1,
                                  "worst_utilisation": worst}
            entry["fits_two_cards"] = worst <= 1.0
    return res


def estimate_table(m: dict, est: dict) -> str:
    rows = []
    for fmt, fres in est["formats"].items():
        if "error" in fres:
            rows.append([fmt, fres.get("tile_mlp", 0), "-", fres["error"], "", "", "", "", ""])
            continue
        for Ls, e in fres["seq_lens"].items():
            if "not_measurable" in e:
                rows.append([fmt, fres.get("tile_mlp", 0), Ls, e["not_measurable"], "", "", "", "", ""])
                continue
            one, two = e["one_card"], e["two_cards"]
            rows.append([fmt, fres.get("tile_mlp", 0), Ls, f"{gib(one['peak_bytes'])}", "yes" if e["fits_one_card"] else "no",
                         f"{gib(two['card0']['peak_bytes'])} / {gib(two['card1']['peak_bytes'])}",
                         f"{two['layers_on_card0']}+{two['layers_on_card1']}", "yes" if e["fits_two_cards"] else "no",
                         f"{gib(e['pinned_ram_bytes'])}"])
    head = ["base", "tile MLP", "tokens", "1-card peak GiB", "fits", "2-card peak GiB (card0 / card1)", "layers", "fits",
            "pinned RAM GiB"]
    cap, cg = est["cap_gib"], est["card_gibs"]
    title = (f"### {m['config']}  ({m['n_layers']} layers, {', '.join(f'{k['kind']} x{k['count']}' for k in m['kinds'])};"
             f" fits = peak <= {cg[0]} / {cg[1]} GiB per card, allocator cap {cap} GiB, "
             f"{'reserved' if est['reserved_based'] else 'allocated'}-based, loss head {est['head_impl']})")
    if m.get("dry_run"):
        title += "  **DRY RUN: CPU, tiny shapes, memory numbers are not measurements**"
    return title + "\n\n" + md_table(head, rows) + "\n"


def layer_table(m: dict) -> str:
    rows = []
    for k in m["kinds"]:
        for fmt, pf in k["per_format"].items():
            if pf.get("build_oom"):
                rows.append([k["kind"], fmt, pf.get("tile_mlp", 0), "build OOM", "", "", "", "", ""])
                continue
            for Ls, s in pf["steps"].items():
                rows.append([k["kind"], fmt, pf.get("tile_mlp", 0), gib(pf["weights_base_bytes"]), pf["lora_params"], Ls,
                             "OOM" if s.get("oom") else gib(s.get("peak_fwd_extra")),
                             "OOM" if s.get("oom") else gib(s.get("peak_bwd_extra")),
                             None if s.get("oom") else round(s.get("time_fwd_s", 0) + s.get("time_bwd_s", 0), 3)])
    return md_table(["layer kind", "base", "tile MLP", "weights GiB", "LoRA params", "tokens", "fwd extra GiB", "bwd extra GiB",
                     "step s"], rows) + "\n"


# ------------------------------------------------------------------------------------------------ driver


def measure_config(label: str, cfg: dict, formats: list[str], lens: list[int], device, args, mem: Mem,
                   context: dict, out_path: Path | None) -> dict:
    tc = fam.text_config(cfg)
    info = fam.head_info(cfg, tc)
    plan = fam.kind_plan(tc)
    tiles = list(dict.fromkeys(args.tile_mlp or [0]))
    variants = {(f if t == 0 else f"{f}@tile{t}"): {"base": f, "tile_mlp": t} for f in formats for t in tiles}
    m: dict = {"config": label, "model_type": tc.model_type, "n_layers": int(tc.num_hidden_layers),
               "layer_kinds": fam.layer_kinds(tc), "formats": list(variants), "variants": variants,
               "seq_lens": lens, "context": context,
               "lora_rank": args.lora_rank, "dry_run": bool(args.dry_run), "cap_gib": args.cap_gib,
               "moe": {"num_experts": getattr(tc, "num_experts", None),
                       "top_k": getattr(tc, "num_experts_per_tok", None) or getattr(tc, "top_k_experts", None)},
               "kinds": [{**p, "per_format": {}} for p in plan], "head": None}
    say(f"== {label}: {m['n_layers']} layers, kinds {[(p['kind'], p['count']) for p in plan]}, "
        f"hidden {tc.hidden_size}, vocab {info['vocab']}")
    m["head"] = measure_head(info, lens, device, args, mem)
    if out_path:
        write_json(out_path, m)
    for key, v in variants.items():
        for kinds in m["kinds"]:
            say(f" -- layer kind {kinds['kind']} (layer {kinds['index']}) in {v['base']}, tile_mlp {v['tile_mlp']}")
            kinds["per_format"][key] = measure_layer(tc, kinds, v["base"], lens, device, args, mem, v["tile_mlp"])
            if out_path:
                write_json(out_path, m)
    return m


def finish_config(m: dict, args, out_dir: Path) -> None:
    cards = (args.card_gib[0], args.card_gib[-1])
    measured = m["head"].get("impl", {})
    want = "liger" if args.loss_impl in ("liger", "both") else "chunked"
    impl = want if want in measured else ("chunked" if "chunked" in measured else next(iter(measured), want))
    est = estimate_config(m, args.cap_gib, cards, reserved=args.reserved, head_impl=impl)
    m["estimate"] = est
    tag = m["config"].replace("/", "__").replace(":", "_")
    write_json(out_dir / f"{tag}.json", m)
    md = [f"## {m['config']}\n", "### Measured layer steps (extra = peak above what was resident before the step)\n",
          layer_table(m), estimate_table(m, est)]
    (out_dir / f"{tag}.md").write_text("\n".join(md), encoding="utf-8")
    say(f"wrote {out_dir / (tag + '.json')} and .md")
    print("\n".join(md), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", default=None,
                    help=f"aliases {sorted(fam.ALIASES)}, repo ids or config.json paths (default: the six targets)")
    ap.add_argument("--base-format", nargs="+", default=BASE_FORMATS, choices=BASE_FORMATS)
    ap.add_argument("--seq-lens", nargs="+", type=int, default=None, help=f"default {DEFAULT_LENS}")
    ap.add_argument("--cap-gib", type=float, default=15.0, help="allocator cap (set_per_process_memory_fraction)")
    ap.add_argument("--min-free-gib", type=float, default=None, help="refuse to start with less free (default: cap)")
    ap.add_argument("--card-gib", nargs="+", type=float, default=None,
                    help="usable GiB per card for the estimate (one value for both, or two; default: the cap)")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--quant-min-dim", type=int, default=1024, help="Linears with a smaller side are left in bf16")
    ap.add_argument("--int8-backward", choices=["bf16", "int8"], default="bf16")
    ap.add_argument("--loss-impl", choices=["chunked", "liger", "both"], default="liger",
                    help="liger (default; falls back to chunked where Liger cannot run), chunked, or both; the "
                         "estimate uses liger when it was measured")
    ap.add_argument("--ce-chunk", type=int, default=1024,
                    help="tokens per chunk of the chunked loss (4096 ran out of memory on 16 GB: one chunk's "
                         "backward needs several fp32 chunk-sized tensors)")
    ap.add_argument("--tile-mlp", nargs="+", type=int, default=[0],
                    help="tile sizes in tokens for the MLP / MoE block (0 = untiled); several values measure each")
    ap.add_argument("--iters", type=int, default=2, help="timed steps per length (median time, max peak)")
    ap.add_argument("--reserved", action="store_true", help="estimate from allocator-reserved peaks instead of allocated")
    ap.add_argument("--gpu", type=int, default=None, help="PCI-bus-order index of the card (nvidia-smi index)")
    ap.add_argument("--out-dir", default=str(_common.HERE / "results" / "layer_memory"))
    ap.add_argument("--estimate-only", metavar="DIR", default=None, help="re-run the estimate from saved JSON in DIR")
    ap.add_argument("--dry-run", action="store_true", help="tiny shapes on the CPU (CUDA_VISIBLE_DEVICES=-1)")
    args = ap.parse_args(argv)
    args.card_gib = args.card_gib or [args.cap_gib]
    out_dir = Path(args.out_dir)

    if args.estimate_only:
        for p in sorted(Path(args.estimate_only).glob("*.json")):
            m = json.loads(p.read_text(encoding="utf-8"))
            if "kinds" in m and "head" in m:
                finish_config(m, args, out_dir)
        return 0

    smi_before = None if args.dry_run else smi_used_before_init()  # before torch creates the CUDA context
    device = _common.pick_device(args.dry_run)
    mem = Mem(device)
    if args.dry_run:
        lens = args.seq_lens or [64, 128]
        configs = [fam.tiny_config_dict(k) for k in (args.config or list(fam.TINY))]
        args.ce_chunk = min(args.ce_chunk, 32)
        args.loss_impl = "chunked"
        args.quant_min_dim = min(args.quant_min_dim, 32)
        args.lora_rank = min(args.lora_rank, 8)
        args.iters = 1
        out_dir = out_dir / "dry-run"
    else:
        lens = sorted(args.seq_lens or DEFAULT_LENS)
        configs = [fam.load_config_dict(c) for c in (args.config or fam.TARGETS)]
        _common.require_free_memory(device, args.min_free_gib if args.min_free_gib is not None else args.cap_gib)
    say(f"device {device}; versions {json.dumps(_common.versions())}")
    gpu = _common.gpu_info(device)
    say(f"gpu {json.dumps({k: v for k, v in gpu.items() if k != 'arch_list'})}")
    context = measure_context(device, smi_before)  # first kernels; before the cap so the cap does not bite
    _common.set_memory_cap(device, args.cap_gib)
    context["gpu"] = gpu
    say(f"CUDA context: {context['context_bytes'] / GIB:.3f} GiB ({context['source']})")
    out_dir.mkdir(parents=True, exist_ok=True)
    for cfg, label in configs:
        out_path = out_dir / f"{label.replace('/', '__')}.partial.json"
        try:
            m = measure_config(label, cfg, args.base_format, lens, device, args, mem, context, out_path)
        except Exception as e:  # noqa: BLE001  (one config failing must not lose the others)
            import traceback

            traceback.print_exc()
            write_json(out_dir / f"{label.replace('/', '__')}.error.json",
                       {"config": label, "error": f"{type(e).__name__}: {e}"})
            cleanup(device)
            continue
        finish_config(m, args, out_dir)
        out_path.unlink(missing_ok=True)
        cleanup(device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
