"""M0.8: a short single-card health check of this Windows PC (and any other machine): one line per check,
PASS / FAIL / SKIP with the reason, results also written as JSON. Target runtime: under 10 minutes.

Checks:
  1  environment      torch / CUDA / the card (name, UUID, capability) and that the build ships kernels for it
  2  cuda basics      bf16 matmul, int8 matmul (torch._int_mm), sdpa, pinned-RAM copies both ways (activation offload)
  3  triton           triton-windows compiles and runs a tiny kernel
  4  int8 W8A8        quant.py's fused triton path matches its eager path (activation quantization, rescale, forward,
                      fused int8 backward) and the bf16 reference within quantization error
  5  gated deltanet   flash-linear-attention's chunk_gated_delta_rule forward + backward vs the torch reference, and a
                      tiny Qwen3.6-style linear-attention layer forward + backward vs the same layer on the CPU
  6  liger            Liger's fused linear cross-entropy vs the plain one (loss and gradient), with and without soft-cap
  7  lora 50 steps    50 LoRA steps of a tiny random Qwen3 (bf16 base, then int8 W8A8 base): the loss goes down

Run (card 1 = the RTX 4060 Ti by PCI bus order on this PC):
    python windows_check.py --gpu 0        # RTX 5060 Ti
    python windows_check.py --gpu 1        # RTX 4060 Ti
Dry:  CUDA_VISIBLE_DEVICES=-1 python windows_check.py --dry-run   (CPU; GPU-only checks are SKIP)
Exit code 1 when any check FAILs.
"""
from __future__ import annotations

import _common

_common.preselect_gpu()

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import torch  # noqa: E402

import families as fam  # noqa: E402
import lossheads  # noqa: E402
from _common import cleanup, say, write_json  # noqa: E402

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


class Skip(Exception):
    """Raised by a check that cannot run here (the reason is the message)."""


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """Max absolute difference over the scale of b."""
    a, b = a.float(), b.float()
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-6))


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))


# ------------------------------------------------------------------------------------------------ checks


def check_environment(ctx) -> str:
    if ctx.cpu:
        raise Skip("dry-run: no CUDA device")
    info = _common.gpu_info(ctx.device)
    ctx.results["gpu"] = info
    cap = info["capability"]
    arches = info["arch_list"]
    n_cap = int(cap[3:])

    def _compatible(a: str) -> bool:  # binary-compatible within a major version: sm_X.m runs on sm_X.n for m <= n
        if not a.startswith("sm_"):
            return False
        n = int(a[3:])
        return n // 10 == n_cap // 10 and n % 10 <= n_cap % 10

    ok = f"compute_{cap[3:]}" in arches or any(_compatible(a) for a in arches)
    msg = (f"{info['name']} uuid={info['uuid']} {cap}, {info['total_gib']} GiB ({info['free_gib_at_start']} free), "
           f"torch {torch.__version__} cuda {torch.version.cuda}, arch list {' '.join(arches)}")
    if not ok:
        raise AssertionError(f"this torch build has no kernels for {cap}: {msg}")
    return msg


def check_cuda_basics(ctx) -> str:
    if ctx.cpu:
        raise Skip("dry-run: no CUDA device")
    d = ctx.device
    a = torch.randn(512, 512, device=d, dtype=torch.bfloat16)
    ref = (a.float() @ a.float()).bfloat16()
    assert _rel(a @ a, ref) < 2e-2, "bf16 matmul differs from the fp32 reference"
    ai = torch.randint(-8, 8, (64, 64), device=d, dtype=torch.int8)
    bi = torch.randint(-8, 8, (64, 64), device=d, dtype=torch.int8)  # [N, K] row-major, as quant.py stores it
    got = torch._int_mm(ai, bi.t())
    assert torch.equal(got.cpu(), ai.cpu().int() @ bi.cpu().int().t()), "int8 matmul result is wrong"
    q = torch.randn(1, 8, 256, 64, device=d, dtype=torch.bfloat16)
    o = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
    assert torch.isfinite(o).all(), "sdpa gave non-finite output"
    src = torch.randn(1 << 20, device=d, dtype=torch.bfloat16)
    pinned = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
    pinned.copy_(src, non_blocking=True)
    torch.cuda.synchronize(d)
    assert torch.equal(pinned.cpu(), src.cpu()), "device -> pinned copy differs"
    back = pinned.to(d, non_blocking=True)
    torch.cuda.synchronize(d)
    assert torch.equal(back, src), "pinned -> device copy differs"
    return "bf16 matmul, int8 _int_mm, sdpa, pinned copies both ways ok"


def check_triton(ctx) -> str:
    if ctx.cpu:
        raise Skip("dry-run: no CUDA device")
    try:
        import triton
        import triton.language as tl
    except Exception as e:  # noqa: BLE001
        raise Skip(f"triton does not import ({type(e).__name__}: {e})")

    @triton.jit
    def add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        tl.store(o_ptr + i, tl.load(x_ptr + i, mask=m) + tl.load(y_ptr + i, mask=m), mask=m)

    n = 100_000
    x = torch.randn(n, device=ctx.device)
    y = torch.randn(n, device=ctx.device)
    o = torch.empty_like(x)
    add_kernel[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
    torch.cuda.synchronize(ctx.device)
    assert torch.allclose(o, x + y), "triton kernel result differs"
    return f"triton {triton.__version__}: compiled and ran a vector-add kernel"


def check_int8_w8a8(ctx) -> str:
    if ctx.cpu:
        raise Skip("dry-run: the W8A8 path needs a CUDA tensor (CPU dequantizes)")
    from rulzllm.common import quant

    d = ctx.device
    torch.manual_seed(0)
    w = (torch.randn(2048, 2048, device=d) * 0.02).bfloat16()
    qw = quant.quantize_weight(w, "int8")
    x = torch.randn(512, 2048, device=d, dtype=torch.bfloat16)
    notes = []
    ref = (x.float() @ w.float().t()).bfloat16()
    # eager path first (always available)
    saved = quant.USE_TRITON, quant.USE_TRITON_INT8_GRAD
    quant.USE_TRITON = quant.USE_TRITON_INT8_GRAD = False
    try:
        eager = quant.w8a8_forward(x, qw, None)
    finally:
        quant.USE_TRITON, quant.USE_TRITON_INT8_GRAD = saved
    assert _rel(eager, ref) < 0.05, f"eager W8A8 differs from the bf16 reference by {_rel(eager, ref):.3f}"
    notes.append(f"eager vs bf16 ref rel {_rel(eager, ref):.4f}")
    if not quant.HAS_TRITON or not quant.USE_TRITON:
        raise Skip("quant.py's triton kernels are off here (" + ("triton missing" if not quant.HAS_TRITON else
                   "disabled after a launch failure") + "); eager path ok: " + "; ".join(notes))
    q1, s1 = quant._quantize_act_int8_triton(x)
    q2, s2 = quant._quantize_act_int8_eager(x)
    diff = (q1.int() - q2.int()).abs()
    assert int(diff.max()) <= 1 and float((diff > 0).float().mean()) < 1e-3, "fused activation quantization differs"
    assert torch.allclose(s1, s2, rtol=1e-4), "fused activation scales differ"
    y = torch._int_mm(q2, qw.qdata.t())
    r1 = quant._rescale_triton(y, s2, qw.scale.t(), torch.bfloat16)
    r2 = quant._rescale_eager(y, s2, qw.scale.t(), torch.bfloat16)
    assert _rel(r1, r2) < 1e-2, "fused rescale differs from the eager one"
    fused = quant.w8a8_forward(x, qw, None)
    assert quant.USE_TRITON, "the triton path disabled itself during the forward (see the log)"
    assert _rel(fused, eager) < 1e-2, f"fused forward differs from eager by {_rel(fused, eager):.4f}"
    notes.append(f"fused vs eager forward rel {_rel(fused, eager):.5f}")
    # backward: the fused int8 backward kernel against torch._int_mm + rescale
    ql = quant.QuantLinear(qw, None, torch.bfloat16, int8_matmul=True, int8_backward="int8")
    xs = x.clone().requires_grad_(True)
    g = torch.randn(512, 2048, device=d, dtype=torch.bfloat16)
    ql(xs).backward(g)
    grad_fused = xs.grad.clone()
    quant.USE_TRITON_INT8_GRAD = False
    try:
        xs.grad = None
        ql(xs).backward(g)
        grad_eager = xs.grad.clone()
    finally:
        quant.USE_TRITON_INT8_GRAD = saved[1]
    assert _rel(grad_fused, grad_eager) < 1e-2, "fused int8 backward differs from the unfused one"
    notes.append(f"backward fused vs unfused rel {_rel(grad_fused, grad_eager):.5f}")
    return "; ".join(notes)


def check_gated_deltanet(ctx) -> str:
    notes = []
    if not ctx.cpu:
        try:
            import fla.ops.gated_delta_rule as fla_gdr
        except Exception as e:  # noqa: BLE001
            raise Skip(f"flash-linear-attention does not import ({type(e).__name__}: {e})")
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    d = ctx.device
    # (a) the kernel itself against the torch reference on the CPU in fp32 (the HF wrapper runs its torch path there)
    if not ctx.cpu:
        B, T, H, HV, K, V = 1, 512, 2, 4, 128, 128
        g0 = torch.Generator().manual_seed(0)
        mk = lambda *s: (torch.randn(*s, generator=g0) * 0.5)  # noqa: E731
        q, k, v = mk(B, T, H, K), mk(B, T, H, K), mk(B, T, HV, V)
        gg = -torch.nn.functional.softplus(mk(B, T, HV)) * 0.1
        beta = torch.sigmoid(mk(B, T, HV))
        dout = mk(B, T, HV, V)
        ins_cpu = [t.clone().requires_grad_(True) for t in (q, k, v, gg, beta)]
        ref_o, _ = mq.torch_chunk_gated_delta_rule(*ins_cpu[:3], g=ins_cpu[3], beta=ins_cpu[4],
                                                   use_qk_l2norm_in_kernel=True)
        ref_o.backward(dout)
        ins_gpu = [t.to(d, torch.bfloat16).requires_grad_(True) for t in (q, k, v)] + [
            gg.to(d).requires_grad_(True), beta.to(d, torch.bfloat16).requires_grad_(True)]
        o, _ = fla_gdr.chunk_gated_delta_rule(ins_gpu[0], ins_gpu[1], ins_gpu[2], g=ins_gpu[3], beta=ins_gpu[4],
                                              use_qk_l2norm_in_kernel=True)
        o.backward(dout.to(d, torch.bfloat16))
        torch.cuda.synchronize(d)
        errs = {"out": _rel(o.cpu(), ref_o.detach())}
        for name, a, b in zip("q k v g beta".split(), ins_gpu, ins_cpu):
            errs["d" + name] = _rel(a.grad.cpu(), b.grad)
        assert errs["out"] < 0.05, f"fla forward differs from the torch reference: {errs}"
        assert all(e < 0.15 for e in errs.values()), f"fla backward differs from the torch reference: {errs}"
        notes.append("fla kernel vs torch ref rel " + " ".join(f"{k}={v:.3f}" for k, v in errs.items()))
    # (b) a tiny Qwen3.6-style linear-attention layer, forward + backward, vs the same layer in fp32 on the CPU
    cfg, _ = fam.tiny_config_dict("qwen3_5")
    tcd = cfg["text_config"]
    tcd.update(hidden_size=512, linear_key_head_dim=128, linear_num_key_heads=2, linear_num_value_heads=4,
               linear_value_head_dim=128, intermediate_size=1024)
    tc = fam.text_config(cfg)
    T = 256 if not ctx.cpu else 64
    torch.manual_seed(1)
    layer = fam.build_layer(tc, 0, d)  # layer 0 is linear_attention
    assert layer.block_type == "linear_attention"
    rot = fam.build_rotary(tc, d)
    inp = fam.make_inputs(tc, "linear_attention", T, d, rot)
    x = (torch.randn(1, T, 512, device=d) * 0.5).bfloat16().requires_grad_(True)
    y = layer(x, **inp.kwargs)
    gout = torch.randn_like(y)
    y.backward(gout)
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all(), "layer output or gradient not finite"
    notes.append(f"layer fwd+bwd on {d.type} ok")
    if not ctx.cpu:
        cpu_layer = copy.deepcopy(layer).cpu().float()
        cinp = fam.make_inputs(tc, "linear_attention", T, torch.device("cpu"), fam.build_rotary(tc, torch.device("cpu")),
                               dtype=torch.float32)
        xc = x.detach().cpu().float().requires_grad_(True)
        yc = cpu_layer(xc, **cinp.kwargs)
        yc.backward(gout.cpu().float())
        e_out, e_grad = _rel(y.detach().cpu(), yc.detach()), _rel(x.grad.cpu(), xc.grad)
        assert e_out < 0.06 and e_grad < 0.2, f"layer differs from the CPU torch reference: out {e_out:.3f} grad {e_grad:.3f}"
        notes.append(f"layer vs CPU torch rel out={e_out:.3f} dx={e_grad:.3f}")
    else:
        notes.append("(fla kernel comparison needs CUDA: skipped in the dry run, torch fallback exercised)")
    return "; ".join(notes)


def check_liger(ctx) -> str:
    ok, why = lossheads.liger_available()
    if ctx.cpu:
        raise Skip("dry-run: " + why)
    if not ok:
        raise Skip(why)
    d = ctx.device
    torch.manual_seed(0)
    N, H, V = 1024, 512, 4096
    w = (torch.randn(V, H, device=d) * 0.05).bfloat16()
    labels = torch.randint(0, V, (N,), device=d)
    labels[:7] = lossheads.IGNORE
    notes = []
    for softcap in (None, 30.0):
        h0 = (torch.randn(N, H, device=d) * 0.5).bfloat16()
        h1 = h0.clone().requires_grad_(True)
        h2 = h0.clone().requires_grad_(True)
        ref = lossheads.full_ce_loss(h1, w, labels, softcap)
        ref.backward()
        got = lossheads.liger_ce_loss(h2, w, labels, softcap)
        got.backward()
        torch.cuda.synchronize(d)
        assert abs(float(got) - float(ref)) / abs(float(ref)) < 1e-2, f"loss {float(got)} vs {float(ref)} (softcap {softcap})"
        assert _cos(h2.grad, h1.grad) > 0.99, f"gradient direction differs (softcap {softcap}): {_cos(h2.grad, h1.grad)}"
        notes.append(f"softcap={softcap}: loss {float(got):.4f} vs {float(ref):.4f}, grad cos {_cos(h2.grad, h1.grad):.5f}")
    return "liger fused linear CE ok; " + "; ".join(notes)


def check_lora_steps(ctx) -> str:
    from transformers import AutoModelForCausalLM

    from rulzllm.common import lora, quant

    d = ctx.device
    notes = []
    for fmt in ("bf16", "int8"):
        cfg, _ = fam.tiny_config_dict("qwen3")
        tc = fam.text_config(cfg)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(tc, dtype=torch.bfloat16).to(d)
        for p in model.parameters():
            p.requires_grad_(False)
        layers = model.base_model.layers
        if fmt == "int8":
            fam.quantize_layer(layers, "int8", d, 32)
            quant.configure_int8(layers, True, "bf16")
        names, _ = fam.lora_target_names(layers, 8)
        inj = lora.inject_lora(layers, 8, 16.0, [], names=names)
        params = list(lora.lora_parameters(inj))
        opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=0.0)
        gen = torch.Generator().manual_seed(0)
        ids = torch.randint(3, tc.vocab_size, (4, 48), generator=gen).to(d)
        labels = ids.clone()
        model.train()
        losses = []
        for _ in range(50):
            h = model.base_model(input_ids=ids).last_hidden_state[:, :-1].reshape(-1, tc.hidden_size)
            loss = lossheads.chunked_ce_loss(h, model.get_output_embeddings().weight, labels[:, 1:].reshape(-1), 64)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
        a, b = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
        assert all(map(lambda v: v == v and abs(v) < 1e6, losses)), f"non-finite loss in {fmt} run: {losses[-5:]}"
        assert b < a * 0.9, f"{fmt}: loss did not go down: first 5 mean {a:.3f}, last 5 mean {b:.3f}"
        notes.append(f"{fmt}: {a:.3f} -> {b:.3f} ({len(params)} LoRA tensors)")
        del model, inj, opt
        cleanup(d)
    return "50 LoRA steps of a tiny random Qwen3, loss down: " + "; ".join(notes)


CHECKS = [("environment", check_environment), ("cuda basics", check_cuda_basics), ("triton", check_triton),
          ("int8 W8A8 fused vs eager", check_int8_w8a8), ("gated deltanet (fla)", check_gated_deltanet),
          ("liger fused cross-entropy", check_liger), ("lora 50 steps", check_lora_steps)]


class Ctx:
    def __init__(self, device, cpu: bool):
        self.device, self.cpu, self.results = device, cpu, {}


def run(ctx: Ctx, only: list[str] | None = None) -> list[dict]:
    out = []
    for name, fn in CHECKS:
        if only and not any(o.lower() in name.lower() for o in only):
            continue
        t0 = time.perf_counter()
        try:
            detail, status = fn(ctx), PASS
        except Skip as e:
            detail, status = str(e), SKIP
        except Exception as e:  # noqa: BLE001
            status = FAIL
            detail = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        secs = round(time.perf_counter() - t0, 2)
        line = f"[{status}] {name}: {detail}  ({secs}s)"
        print(line, flush=True)
        out.append({"check": name, "status": status, "detail": detail, "seconds": secs})
        cleanup(ctx.device)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=None, help="PCI-bus-order index of the card (nvidia-smi index)")
    ap.add_argument("--only", nargs="+", default=None, help="run only checks whose name contains one of these")
    ap.add_argument("--min-free-gib", type=float, default=3.0, help="refuse to start with less free GPU memory")
    ap.add_argument("--out", default=str(_common.HERE / "results" / "windows_check.json"))
    ap.add_argument("--dry-run", action="store_true", help="CPU only; checks that need CUDA are SKIP")
    args = ap.parse_args(argv)
    device = _common.pick_device(args.dry_run)
    if not args.dry_run:
        _common.require_free_memory(device, args.min_free_gib)
    else:
        args.out = args.out.replace(".json", ".dry-run.json")
    say(f"windows_check on {device}; versions {json.dumps(_common.versions())}")
    ctx = Ctx(device, args.dry_run)
    t0 = time.perf_counter()
    results = run(ctx, args.only)
    summary = {s: sum(1 for r in results if r["status"] == s) for s in (PASS, FAIL, SKIP)}
    say(f"summary {summary} in {time.perf_counter() - t0:.1f}s")
    write_json(args.out, {"script": "windows_check.py", "dry_run": bool(args.dry_run), "versions": _common.versions(),
                          "gpu": ctx.results.get("gpu", _common.gpu_info(device)), "summary": summary,
                          "checks": results})
    return 1 if summary[FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
