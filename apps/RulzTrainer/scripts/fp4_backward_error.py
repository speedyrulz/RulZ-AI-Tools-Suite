"""Where the fp4 backward's grad_x error comes from, on the CPU (no GPU used): grad_x = grad_out @ W with
  (a) only grad_out quantized to NVFP4 with stochastic rounding (as the fp4 backward does it),
  (b) only W^T requantized to nearest along N (the weight the FP4 tensor cores take),
  (c) both (what the fp4 backward computes, up to its bf16 output rounding),
each as the relative Frobenius error against the exact bf16 backward grad_out @ dequantize(W).

    venv\\Scripts\\python.exe scripts\\fp4_backward_error.py [--tokens 4096] [--seeds 3] [--grad gauss,t3,spread]

The weights are synthetic: Student-t (5 degrees of freedom) values scaled to std 0.02, quantized to NVFP4 like a base
model file (round to nearest); grad_out is synthetic too (--grad: gauss = iid normal; t3 = Student-t with 3 degrees
of freedom, heavy tails; spread = normal with a log-normal scale per token, sigma 1). Shapes are Krea 2's block
Linears (krea2/model.py: dim 6144, kv 1536, ff 16384). The stochastic quantizer is written here in PyTorch after
quant._nvfp4_quant_act_kernel (STOCHASTIC): block scales rounded up to the next e4m3 value, values to one of their two
e2m1 neighbours with probability by distance.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SHAPES = {"to_q / to_gate / to_out (6144 -> 6144)": (6144, 6144), "to_k / to_v (6144 -> 1536)": (1536, 6144),
          "ff gate / up (6144 -> 16384)": (16384, 6144), "ff down (16384 -> 6144)": (6144, 16384)}


def quantize_sr(Q, torch, x, gen):
    """NVFP4 with stochastic rounding of a [M, N] tensor, 16-blocks along N; returns the dequantized fp32 values."""
    x = x.float()
    m, n = x.shape
    g = x.abs().amax().clamp(min=1e-12) / (Q.F8_E4M3_MAX * Q.F4_E2M1_MAX)
    x3 = x.reshape(m, n // 16, 16)
    scaled = (x3.abs().amax(-1) / Q.F4_E2M1_MAX / g).clamp(max=Q.F8_E4M3_MAX)
    sf = scaled.to(torch.float8_e4m3fn).float()
    step = torch.exp2(torch.floor(torch.log2(sf)) - 3.0).clamp(min=2.0 ** -9)
    sf = torch.where(sf < scaled, sf + step, sf).to(torch.float8_e4m3fn).float()  # rounded up: nothing clips
    total = g * sf
    v = torch.where(total.unsqueeze(-1) == 0, torch.zeros_like(x3),
                    (x3 / torch.where(total == 0, torch.ones_like(total), total).unsqueeze(-1)).clamp(-6, 6))
    a = v.abs()
    grid = Q.E2M1_VALUES.float()
    lo_code = (a.unsqueeze(-1) >= grid[1:]).sum(-1)
    hi_code = (lo_code + 1).clamp(max=7)
    lo, hi = grid[lo_code], grid[hi_code]
    span = hi - lo
    p = torch.where(span > 0, (a - lo) / torch.where(span > 0, span, torch.ones_like(span)), torch.zeros_like(a))
    r = torch.rand(a.shape, generator=gen)
    val = torch.where(r < p, hi, lo) * torch.sign(v)
    return (val * total.unsqueeze(-1)).reshape(m, n)


def make_grad(torch, kind: str, m: int, n: int, gen):
    if kind == "gauss":
        return torch.randn(m, n, generator=gen)
    if kind == "t3":
        z = torch.randn(m, n, generator=gen)
        u =torch.randn(m, n, 3, generator=gen).pow(2).sum(-1)  # chi-square with 3 degrees of freedom
        return z / (u / 3.0).sqrt()
    if kind == "spread":
        return torch.randn(m, n, generator=gen) * torch.exp(torch.randn(m, 1, generator=gen))
    raise ValueError(kind)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--seeds", type=int, default=3, help="stochastic-rounding draws averaged")
    ap.add_argument("--grad", default="gauss,t3,spread")
    ap.add_argument("--shapes", default="", help="only shapes whose name contains this text")
    args = ap.parse_args(argv)

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rulztrainer import quant as Q

    torch.set_grad_enabled(False)
    print(f"tokens {args.tokens}, {args.seeds} stochastic draws; relative error of grad_x vs the exact bf16 backward")
    print(f"{'layer':40s} {'grad':7s} {'(a) grad SR':>12s} {'(b) W^T RTN':>12s} {'(c) both':>10s} "
          f"{'sqrt(a2+b2)':>12s}")
    for name, (n, k) in SHAPES.items():
        if args.shapes and args.shapes not in name:
            continue
        gen = torch.Generator().manual_seed(0)
        t = torch.distributions.StudentT(5.0)
        torch.manual_seed(0)
        w = t.sample((n, k))
        w = w / w.std() * 0.02
        qw = Q.quantize_weight(w, "nvfp4")
        del w
        w_ref = qw.dequantize(torch.bfloat16).float()  # the exact backward's weight
        wt_q, wt_s, wt_g = Q._nvfp4_weight_t_eager(qw, torch.bfloat16)
        wt = Q._dequantize_nvfp4_eager(wt_q, wt_s, wt_g, (k, n), torch.float32)  # W^T as the FP4 cores see it
        w_err = ((wt.t() - w_ref).norm() / w_ref.norm()).item()
        for kind in [s for s in args.grad.split(",") if s]:
            g = make_grad(torch, kind, args.tokens, n, gen).to(torch.bfloat16).float()
            exact = g @ w_ref
            en = exact.norm()
            b = (((g @ wt.t()) - exact).norm() / en).item()
            a_s, c_s = [], []
            for s in range(args.seeds):
                gq = quantize_sr(Q, torch, g, torch.Generator().manual_seed(1000 + s))
                a_s.append((((gq @ w_ref) - exact).norm() / en).item())
                c_s.append((((gq @ wt.t()) - exact).norm() / en).item())
            a, c = sum(a_s) / len(a_s), sum(c_s) / len(c_s)
            print(f"{name:40s} {kind:7s} {a * 100:11.2f}% {b * 100:11.2f}% {c * 100:9.2f}% "
                  f"{(a * a + b * b) ** 0.5 * 100:11.2f}%")
        print(f"{'':40s} (W^T requantization alone changes the weight by {w_err * 100:.2f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
