"""Sweep for the fused int8 backward GEMM (_i8_grad_mm_kernel) and the fp4 backward's W^T requantization, on the
Linear shapes of Krea 2's DiT blocks. Needs a CUDA GPU and triton; refuses otherwise. Changes nothing in the trainer.

    venv\\Scripts\\python.exe scripts\\bench_i8_grad.py [--device cuda:0] [--tokens 1024,2048,3072,4096,4157]
                                                       [--quick] [--skip-int8] [--skip-fp4] [--top 5] [--sweep-k-major]
                                                       [--skip-layout] [--layout-tokens 256,512,1024,1536,2048,4096]
                                                       [--prefetch-ab]
    (only the weight layout A/B: --skip-int8 --skip-fp4)

int8 part, per shape (M tokens x N out x K in, grad_x [M, K] = g8 [M, N] @ q [N, K]), on the weight as stored ([N, K],
n-major for the MMA), or with --sweep-k-major on its transposed [K, N] copy (the autotuner keeps a pick per layout):
  - today's autotuned pick (the configs in quant._int8_grad_configs, keyed on next_power_of_2(M), N, K and the layout)
    and its time;
  - every config of a wider set (BM/BK/BN tiles incl. 64x256 and 256x64, 4/8 warps, 2-5 stages, GROUP_M 8; then
    GROUP_M 4 and 16 for the best few), each checked bit for bit against today's output (a config that differs is
    reported and never ranked);
  - the best config, its gain, and the total ms over one training step's backward (every block's layers once).
layout part (RULZ_INT8_GRAD_KMAJOR), per shape and --layout-tokens M: the GEMM on the stored weight against the k-major
  path the trainer runs (the triton transpose, then the GEMM on the copy), each through its own autotuned pick; the
  copy alone (and torch's .t().contiguous() beside it), the GEMM on the copy without it, the outputs checked bit for
  bit; then per shape the M from which the k-major path stays faster, and one step's totals against the default's pick.
  Every config is compiled as the trainer compiles it (with or without triton's prefetch pass: see --prefetch-ab).
--prefetch-ab, per shape: today's configs compiled with triton's prefetch pass and without it (the trainer leaves it out
  on triton 3.8+, quant.install_prefetch_skip; RULZ_TRITON_PREFETCH=1 keeps it), the fastest of each (what the
  autotuner would pick), each config's two outputs checked bit for bit, and one step's total both ways. Runs whatever
  --skip-int8 says; RTX 30 / 40 (sm_8x) are the GPUs it is for: elsewhere triton does not run the pass. It times the
  weight as stored.
fp4 part, per Krea 2 weight (out x in): W^T requantized as the fp4 backward needs it, today's unfused path (dequantize,
  transpose, quantize) against the fused kernel (with its scale pass, and with the scale kept), bit-equality checked,
  plus a small tile sweep of the fused kernel; on a GPU with FP4 tensor cores also the whole fp4 grad_x, old vs new,
  checked bit for bit with the same stochastic-rounding seeds.
Split-N (several programs summing one output tile) is not in the sweep: it needs another kernel.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

# Krea 2 DiT block Linears (out N, in K) and how many of each one block has; 28 blocks (krea2/model.py defaults:
# dim 128 x 48 = 6144, 12 kv heads -> 1536, intermediate 16384). Only transformer_blocks.* are quantized.
KREA2_LAYERS = {(6144, 6144): 3,  # attn.to_q, attn.to_gate, attn.to_out.0
                (1536, 6144): 2,  # attn.to_k, attn.to_v
                (16384, 6144): 2,  # ff.gate, ff.up
                (6144, 16384): 1}  # ff.down
KREA2_BLOCKS = 28


def _wide_configs(quick: bool):
    tiles = [(64, 64), (64, 128), (64, 256), (128, 64), (128, 128), (128, 256), (256, 64), (256, 128)]
    bns = [32, 64, 128]
    warps = [4, 8]
    stages = [3, 4] if quick else [2, 3, 4, 5]
    for (bm, bk), bn, w, s in itertools.product(tiles, bns, warps, stages):
        yield dict(BM=bm, BK=bk, BN=bn, GROUP_M=8, num_warps=w, num_stages=s)


def _cfg_key(c: dict) -> str:
    return (f"BM{c['BM']} BK{c['BK']} BN{c['BN']} G{c['GROUP_M']} w{c['num_warps']} s{c['num_stages']}")


def _autotune_pick(kernel, key) -> dict | None:
    """The config today's autotuner chose for `key` (triton keeps it in .cache); None when this triton hides it."""
    cache = getattr(kernel, "cache", None)
    cfg = None
    if isinstance(cache, dict):  # newer triton appends the arguments' dtypes to the key
        cfg = next((v for kk, v in cache.items() if tuple(kk[: len(key)]) == key), None)
    if cfg is None:
        cfg = getattr(kernel, "best_config", None)
    if cfg is None:
        return None
    try:
        return dict(cfg.kwargs, num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    except AttributeError:
        return None


def bench_int8(Q, torch, triton, device, tokens, quick: bool, top: int, k_major: bool = False) -> None:
    from triton.testing import do_bench

    kernel = Q._i8_grad_mm_kernel
    raw = getattr(kernel, "fn", None)  # the JIT function under the autotuner: launched with an explicit config
    if raw is None:
        print("This triton's autotuner has no .fn: cannot launch single configs; int8 sweep skipped.")
        return
    print(f"\n== int8 backward GEMM (_i8_grad_mm_kernel), bf16 grad, "
          f"{'k-major copy of the weight' if k_major else 'weight as stored'} ==")
    totals_today, totals_best = {}, {}
    winners: dict[tuple, dict] = {}
    for m in tokens:
        for (n, k), count in KREA2_LAYERS.items():
            torch.manual_seed(0)
            g = torch.randn(m, n, device=device, dtype=torch.bfloat16)
            g_i8, g_scale = Q.quantize_act_int8(g)
            q = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=device)
            if k_major:  # the [K, N] copy, read with N's stride 1 (the layout the trainer's k-major path launches)
                q_op = Q._transpose_i8_triton(q)
                sqn, sqk = 1, q_op.stride(0)
            else:
                q_op, sqn, sqk = q, q.stride(0), 1
            # autotunes this layout on first call
            ref = Q._int8_grad_mm_triton(g_i8, g_scale, q, torch.bfloat16, k_major=k_major)
            if k_major and not Q.USE_INT8_GRAD_KMAJOR:
                print("The k-major path failed (see the warning above); int8 sweep stopped.")
                return
            # through the wrapper (allocation and Python included); replaced below by the pick's raw launch time
            t_today = do_bench(lambda: Q._int8_grad_mm_triton(g_i8, g_scale, q, torch.bfloat16, k_major=k_major))
            pick = _autotune_pick(kernel, (triton.next_power_of_2(m), n, k, sqk)) or {}
            gs = g_scale.reshape(-1).contiguous()
            out = torch.empty((m, k), dtype=torch.bfloat16, device=device)

            def run(c):
                grid = (triton.cdiv(m, c["BM"]) * triton.cdiv(k, c["BK"]),)
                raw[grid](g_i8, q_op, gs, out, m, n, k, triton.next_power_of_2(m), g_i8.stride(0), sqn, sqk,
                          out.stride(0), NO_PREFETCH=Q.INT8_GRAD_NO_PREFETCH, **c)

            results, wrong, failed = [], [], 0

            def trial(c):
                nonlocal failed
                try:
                    out.zero_()
                    run(c)
                    torch.cuda.synchronize(device)
                except Exception:  # noqa: BLE001  (out of shared memory / registers for this tile)
                    failed += 1
                    return
                if not torch.equal(out, ref):
                    wrong.append(_cfg_key(c))
                    return
                results.append((do_bench(lambda: run(c)), c))

            todays = [dict(c.kwargs, num_warps=c.num_warps, num_stages=c.num_stages)
                      for c in getattr(kernel, "configs", [])]
            tried = set()
            for c in todays + list(_wide_configs(quick)):  # today's set always in, --quick or not
                if _cfg_key(c) not in tried:
                    tried.add(_cfg_key(c))
                    trial(c)
            how = "wrapper"
            if pick:  # today's pick timed the same way as the candidates (raw launch into the same output)
                t_raw = next((t for t, c in results if _cfg_key(c) == _cfg_key(pick)), None)
                if t_raw is not None:
                    t_today, how = t_raw, "raw"
            results.sort(key=lambda r: r[0])
            for _, c in results[:top]:  # the tile's raster order: GROUP_M 4 and 16 for the best few
                for gm in (4, 16):
                    if _cfg_key(dict(c, GROUP_M=gm)) not in tried:
                        tried.add(_cfg_key(dict(c, GROUP_M=gm)))
                        trial(dict(c, GROUP_M=gm))
            results.sort(key=lambda r: r[0])
            best_t, best_c = results[0] if results else (float("nan"), {})
            winners[(m, n, k)] = best_c
            totals_today[m] = totals_today.get(m, 0.0) + t_today * count * KREA2_BLOCKS
            totals_best[m] = totals_best.get(m, 0.0) + best_t * count * KREA2_BLOCKS
            print(f"M={m:5d} N={n:5d} K={k:5d}: today {t_today:7.3f} ms {how} ({_cfg_key(pick) if pick else 'pick unknown'})"
                  f" | best {best_t:7.3f} ms ({_cfg_key(best_c) if best_c else '-'}) {t_today / best_t:5.2f}x"
                  f" | {len(results)} ok, {len(wrong)} NOT bit-identical, {failed} did not launch")
            for w in wrong:
                print(f"    differs from today's output: {w}")
    print("\nOne step's int8 grad_x GEMMs (every Krea 2 block layer once):")
    for m in tokens:
        print(f"  M={m:5d}: today {totals_today[m]:8.1f} ms, best per shape {totals_best[m]:8.1f} ms "
              f"(saves {totals_today[m] - totals_best[m]:.1f} ms)")
    print("\nBest config per shape (for quant._int8_grad_configs):")
    for (m, n, k), c in winners.items():
        print(f"  M={m} N={n} K={k}: {_cfg_key(c) if c else '-'}")


def bench_layout(Q, torch, device, tokens) -> None:
    """The int8 grad GEMM on the weight as stored vs on its k-major copy (RULZ_INT8_GRAD_KMAJOR), copy included."""
    from triton.testing import do_bench

    if not hasattr(Q, "_transpose_i8_triton"):
        print("\nlayout part skipped: quant has no k-major copy (triton did not import there)")
        return
    cap = torch.cuda.get_device_capability(device)
    print(f"\n== int8 backward GEMM: weight as stored vs k-major copy, bf16 grad (compute capability {cap[0]}.{cap[1]};"
          f" the default copies on 8.x from M >= {Q.INT8_GRAD_KMAJOR_MIN_M}) ==")
    print("ms per call. stored: the GEMM on the [N, K] weight. k-major: the triton transpose plus the GEMM on the "
          "[K, N] copy, what the trainer runs. copy: the transpose alone (torch's .t().contiguous() beside it). "
          "GEMM only: on a copy made beforehand.")
    all_ok = True
    totals: dict[int, list] = {}  # M -> [stored, k-major, the default's pick] in ms over one step
    per_shape: dict[tuple, list] = {}  # (N, K) -> [(M, stored ms, k-major ms)]
    for m in tokens:
        for (n, k), count in KREA2_LAYERS.items():
            torch.manual_seed(0)
            g_i8, g_scale = Q.quantize_act_int8(torch.randn(m, n, device=device, dtype=torch.bfloat16))
            q = torch.randint(-128, 128, (n, k), dtype=torch.int8, device=device)
            gs = g_scale.reshape(-1).contiguous()
            out = torch.empty((m, k), dtype=torch.bfloat16, device=device)
            stored = Q._int8_grad_mm_triton(g_i8, g_scale, q, torch.bfloat16, k_major=False)  # each layout autotunes
            kmaj = Q._int8_grad_mm_triton(g_i8, g_scale, q, torch.bfloat16, k_major=True)  # on its first call
            if not Q.USE_INT8_GRAD_KMAJOR:
                print("The k-major path failed (see the warning above); layout part stopped.")
                return
            q_t = Q._transpose_i8_triton(q)
            ok = torch.equal(stored, kmaj) and torch.equal(q_t, q.t().contiguous())
            all_ok &= ok

            def k_major_path():
                qt = Q._transpose_i8_triton(q)
                Q._int8_grad_mm_launch(g_i8, gs, qt, out, m, n, k, 1, qt.stride(0))

            t_s = do_bench(lambda: Q._int8_grad_mm_launch(g_i8, gs, q, out, m, n, k, q.stride(0), 1))
            t_k = do_bench(k_major_path)
            t_copy = do_bench(lambda: Q._transpose_i8_triton(q))
            t_torch = do_bench(lambda: q.t().contiguous())
            t_gemm = do_bench(lambda: Q._int8_grad_mm_launch(g_i8, gs, q_t, out, m, n, k, 1, q_t.stride(0)))
            default = Q.int8_grad_k_major(m, device)
            tot = totals.setdefault(m, [0.0, 0.0, 0.0])
            for i, t in enumerate((t_s, t_k, t_k if default else t_s)):
                tot[i] += t * count * KREA2_BLOCKS
            per_shape.setdefault((n, k), []).append((m, t_s, t_k))
            print(f"M={m:5d} N={n:5d} K={k:5d}: stored {t_s:7.3f} | k-major {t_k:7.3f} {t_s / t_k:5.2f}x | copy "
                  f"{t_copy:6.3f} (torch {t_torch:6.3f}) | GEMM only {t_gemm:7.3f} | default: "
                  f"{'k-major' if default else 'stored'} | {'bit-identical' if ok else 'DIFFERS'}")
    print("\nOne step's int8 grad_x GEMMs (every Krea 2 block layer once), ms:")
    for m, (t_s, t_k, t_d) in totals.items():
        print(f"  M={m:5d}: stored {t_s:8.1f}, k-major {t_k:8.1f} ({t_s / t_k:.2f}x), the default here {t_d:8.1f}")
    print("Per shape, the k-major path (copy included) is faster from:")
    for (n, k), rows in per_shape.items():
        rows.sort()
        start = None  # the smallest M from which every larger M in the list is faster k-major
        for m, t_s, t_k in reversed(rows):
            if t_k >= t_s:
                break
            start = m
        print(f"  N={n:5d} K={k:5d}: {f'M >= {start}' if start is not None else 'never, in the M values tried'}")
    print("(the default's threshold is quant.INT8_GRAD_KMAJOR_MIN_M; RULZ_INT8_GRAD_KMAJOR=1 or 0 forces a layout)")
    print("layout: " + ("every k-major result bit-identical to the stored layout's" if all_ok
                        else "SOME RESULTS DIFFER (see above)"))


def bench_prefetch_ab(Q, torch, triton, device, tokens) -> None:
    """Today's int8 grad configs compiled with triton's prefetch pass and without it, in this process: the hook is
    switched with quant.install_prefetch_skip(force=True) / remove_prefetch_skip(), and NO_PREFETCH (part of the
    kernel's cache key) follows it, so each setting compiles its own binary."""
    from triton.testing import do_bench

    raw = getattr(Q._i8_grad_mm_kernel, "fn", None)
    if raw is None:
        print("\nThis triton's autotuner has no .fn: cannot launch single configs; prefetch A/B skipped.")
        return
    print(f"\n== int8 backward GEMM, triton's prefetch pass on / off "
          f"(the trainer at import: {Q.PREFETCH_SKIP_STATE}) ==")
    state = Q.install_prefetch_skip(force=True)
    if state != "installed":
        print(f"The pass cannot be left out on this triton ({state}); prefetch A/B skipped.")
        Q.install_prefetch_skip()
        return
    configs = [dict(c.kwargs, num_warps=c.num_warps, num_stages=c.num_stages) for c in Q._int8_grad_configs()]
    totals = {}
    all_same = True
    try:
        for m in tokens:
            for (n, k), count in KREA2_LAYERS.items():
                torch.manual_seed(0)
                g = torch.randn(m, n, device=device, dtype=torch.bfloat16)
                g_i8, g_scale = Q.quantize_act_int8(g)
                q = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=device)
                gs = g_scale.reshape(-1).contiguous()
                out = torch.empty((m, k), dtype=torch.bfloat16, device=device)
                best, outs = {}, {}
                for no_prefetch in (False, True):
                    if no_prefetch:
                        Q.install_prefetch_skip(force=True)
                    else:
                        Q.remove_prefetch_skip()

                    def run(c, no_prefetch=no_prefetch):
                        grid = (triton.cdiv(m, c["BM"]) * triton.cdiv(k, c["BK"]),)
                        raw[grid](g_i8, q, gs, out, m, n, k, triton.next_power_of_2(m), g_i8.stride(0), q.stride(0),
                                  1, out.stride(0), NO_PREFETCH=no_prefetch, **c)

                    times = []
                    for c in configs:
                        try:
                            out.zero_()
                            run(c)
                            torch.cuda.synchronize(device)
                        except Exception:  # noqa: BLE001  (a tile this GPU cannot hold)
                            continue
                        outs[(no_prefetch, _cfg_key(c))] = out.clone()
                        times.append((do_bench(lambda c=c: run(c)), c))
                    best[no_prefetch] = min(times, key=lambda r: r[0]) if times else (float("nan"), {})
                differ = [key for (npf, key), o in outs.items()
                          if not npf and (True, key) in outs and not torch.equal(o, outs[(True, key)])]
                all_same &= not differ
                (t_on, c_on), (t_off, c_off) = best[False], best[True]
                for npf, t in ((False, t_on), (True, t_off)):
                    totals[(m, npf)] = totals.get((m, npf), 0.0) + t * count * KREA2_BLOCKS
                print(f"M={m:5d} N={n:5d} K={k:5d}: with the pass {t_on:7.3f} ms ({_cfg_key(c_on) if c_on else '-'})"
                      f" | without {t_off:7.3f} ms ({_cfg_key(c_off) if c_off else '-'}) {t_on / t_off:5.2f}x"
                      f" | {'bit-identical' if not differ else 'DIFFERS: ' + ', '.join(differ)}")
    finally:
        Q.install_prefetch_skip()  # back to what the trainer does at import (RULZ_TRITON_PREFETCH included)
    print("\nOne step's int8 grad_x GEMMs (every Krea 2 block layer once, fastest of today's configs):")
    for m in tokens:
        on, off = totals[(m, False)], totals[(m, True)]
        print(f"  M={m:5d}: with the pass {on:8.1f} ms, without {off:8.1f} ms (saves {on - off:.1f} ms)")
    print("prefetch A/B: " + ("every config's output bit-identical both ways" if all_same
                              else "SOME OUTPUTS DIFFER (see above)"))


def _same_wt(torch, a, b) -> bool:
    return (torch.equal(a[0], b[0]) and torch.equal(a[1].view(torch.uint8), b[1].view(torch.uint8))
            and torch.equal(a[2], b[2]))


def bench_fp4(Q, torch, device, tokens) -> None:
    from triton.testing import do_bench

    if not hasattr(Q, "_nvfp4_weight_t_triton"):
        print("\nfp4 part skipped: quant has no fused W^T kernel (triton did not import there)")
        return
    print("\n== fp4 backward: W^T requantized (bf16 grad) ==")
    all_ok = True
    tot_old = tot_new = tot_kept_g = 0.0
    for (n, k), count in KREA2_LAYERS.items():
        torch.manual_seed(0)
        qw = Q.quantize_weight((torch.randn(n, k, device=device) * 0.02).to(torch.bfloat16), "nvfp4")
        old = Q._nvfp4_weight_t_unfused(qw, torch.bfloat16)
        new = Q._nvfp4_weight_t_triton(qw, torch.bfloat16)
        kept_g = Q._nvfp4_weight_t_triton(qw, torch.bfloat16, new[2])
        ok = _same_wt(torch, old, new) and _same_wt(torch, old, kept_g)
        all_ok &= ok
        t_old = do_bench(lambda: Q._nvfp4_weight_t_unfused(qw, torch.bfloat16))
        t_new = do_bench(lambda: Q._nvfp4_weight_t_triton(qw, torch.bfloat16))
        t_kg = do_bench(lambda: Q._nvfp4_weight_t_triton(qw, torch.bfloat16, new[2]))
        tot_old += t_old * count * KREA2_BLOCKS
        tot_new += t_new * count * KREA2_BLOCKS
        tot_kept_g += t_kg * count * KREA2_BLOCKS
        sweep = []
        for bk, groups, w in itertools.product((32, 64, 128), (4, 8, 16), (4, 8)):
            try:
                o = Q._nvfp4_weight_t_triton(qw, torch.bfloat16, new[2], block_k=bk, groups=groups, num_warps=w)
                torch.cuda.synchronize(device)
            except Exception:  # noqa: BLE001
                continue
            if not _same_wt(torch, old, o):
                print(f"    NOT bit-identical: block_k={bk} groups={groups} warps={w}")
                all_ok = False
                continue
            sweep.append((do_bench(lambda: Q._nvfp4_weight_t_triton(qw, torch.bfloat16, new[2], block_k=bk,
                                                                    groups=groups, num_warps=w)), bk, groups, w))
        sweep.sort()
        best = (f"best tile {sweep[0][0]:.3f} ms (block_k={sweep[0][1]} groups={sweep[0][2]} warps={sweep[0][3]})"
                if sweep else "no tile ran")
        print(f"W {n:5d} x {k:5d}: unfused {t_old:7.3f} ms | fused {t_new:7.3f} ms | fused, scale kept {t_kg:7.3f} ms"
              f" | {'bit-identical' if ok else 'DIFFERS'} | {best}")
    print(f"One step (every Krea 2 block layer once): unfused {tot_old:.1f} ms, fused {tot_new:.1f} ms, fused with the "
          f"kept scale (what training runs after the first step) {tot_kept_g:.1f} ms")

    if not Q.fp4_tensor_cores(device):
        print("No FP4 tensor cores on this GPU: the whole fp4 grad_x is not timed.")
    else:
        print("\n== fp4 grad_x (whole nvfp4_backward_fp4), old W^T path vs fused, bf16 ==")
        for m in tokens:
            for (n, k), count in KREA2_LAYERS.items():
                torch.manual_seed(1)
                qw = Q.quantize_weight((torch.randn(n, k, device=device) * 0.02).to(torch.bfloat16), "nvfp4")
                g = torch.randn(m, n, device=device, dtype=torch.bfloat16)
                outs, times = [], []
                for fused in (False, True):
                    Q.USE_TRITON_NVFP4_WT = fused
                    Q._SR_CALLS = itertools.count(1)  # the same stochastic-rounding seeds for both
                    outs.append(Q.nvfp4_backward_fp4(g, qw))
                    times.append(do_bench(lambda: Q.nvfp4_backward_fp4(g, qw)))
                Q.USE_TRITON_NVFP4_WT = True
                ok = torch.equal(outs[0], outs[1])
                all_ok &= ok
                print(f"M={m:5d} W {n:5d} x {k:5d}: old {times[0]:7.3f} ms, fused {times[1]:7.3f} ms "
                      f"({times[0] / times[1]:.2f}x) | {'bit-identical' if ok else 'DIFFERS'}")
    print("\nfp4 W^T: " + ("every result bit-identical to today's path" if all_ok else "SOME RESULTS DIFFER (see above)"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tokens", default="1024,2048,3072,4096,4157", help="M values (tokens per step), comma-separated")
    ap.add_argument("--quick", action="store_true", help="fewer pipeline stages in the int8 sweep (3, 4)")
    ap.add_argument("--top", type=int, default=5, help="best configs also tried with GROUP_M 4 and 16")
    ap.add_argument("--sweep-k-major", action="store_true", help="sweep the int8 configs on the k-major weight copy")
    ap.add_argument("--layout-tokens", default="256,512,1024,1536,2048,4096,4157",
                    help="M values for the stored vs k-major weight A/B, comma-separated")
    ap.add_argument("--skip-int8", action="store_true")
    ap.add_argument("--skip-layout", action="store_true")
    ap.add_argument("--skip-fp4", action="store_true")
    ap.add_argument("--prefetch-ab", action="store_true",
                    help="also time today's int8 configs with and without triton's prefetch pass (RTX 30 / 40)")
    args = ap.parse_args(argv)

    import torch

    if not torch.cuda.is_available():
        print("bench_i8_grad: needs a CUDA GPU (none visible); nothing run.", file=sys.stderr)
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rulztrainer import quant as Q

    if not Q.HAS_TRITON:
        print("bench_i8_grad: triton did not import; nothing to sweep.", file=sys.stderr)
        return 2
    import triton

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    tokens = [int(t) for t in args.tokens.split(",") if t.strip()]
    print(f"{torch.cuda.get_device_name(device)}, torch {torch.__version__}, triton {triton.__version__}, "
          f"prefetch pass: {Q.PREFETCH_SKIP_STATE}")
    if not args.skip_int8:
        bench_int8(Q, torch, triton, device, tokens, args.quick, args.top, args.sweep_k_major)
    if not args.skip_layout:
        bench_layout(Q, torch, device, [int(t) for t in args.layout_tokens.split(",") if t.strip()])
    if args.prefetch_ab:
        bench_prefetch_ab(Q, torch, triton, device, tokens)
    if not args.skip_fp4:
        bench_fp4(Q, torch, device, tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
