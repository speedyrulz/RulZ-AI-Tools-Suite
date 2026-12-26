"""Automagic v5 optimizer, ported from ai-toolkit (https://github.com/ostris/ai-toolkit),
toolkit/optimizers/automagic5.py at commit e933faf (21 Dec 2026; before 4.170.0, bc9db99).
Copyright (c) 2024 Ostris, LLC. MIT License.

Upstream marks it experimental and under active development ("expect breaking changes and bugs").

RulzTrainer uses it with fused=False so gradient clipping and gradient accumulation still apply. Departures from
upstream: the notes go to the log instead of stdout; the step takes the two gain hooks of this package's Automagic 3
(update_gain and _element_gain, which Keel 5 sets: optimizers/keel.py) and a sign mask on the final direction
(_sign_mask); since 4.161.0 the fused Triton kernels apply all three (constexpr switches, off by default, so a step
with none set runs upstream's kernels), where they first ran only the unfused PyTorch path. With none set the step is
upstream's. The unfused path blends each matrix's new direction in by multiplying (as the fused path does): upstream's
add_(..., alpha=<0-dim tensor>) read that tensor back to the host, two GPU syncs per matrix per step. Under
TRITON_INTERPRET=1 the kernels also take CPU tensors (tests/interp_automagic5.py checks them that way).

Since 4.162.0 the step runs the tensors of one shape, dtype, param group and device together (step, _update_batch):
the unfused maths on stacked tensors (batched matrix products for the power iteration and the Householder reflections,
each tensor's own norms, factored moments, int8 scale and lr), with the results copied back by torch._foreach_copy_.
A LoRA's hundreds of small tensors then cost a few hundred launches a step, not about 160 each (the fused kernels
still launch 8 kernels and about 110 small operations per tensor). Tensors over BATCH_MAX_NUMEL elements, a shape
that only one tensor has, and bf16 with 4-bit Kahan remainders (packed per tensor) keep the per-tensor step (fused
where Triton runs). A batch's stochastic rounding draws differ from one tensor at a time's; the maths is the same.
The vote's lr nudge is three foreach launches per pool instead of two per tensor.

Upstream's defaults at that commit are beta1 0.9 (momentum), beta2 0.99 and one vote pool per param group. Here beta1
defaults to 0 and beta2 to 0.999, the step as it was at bc9db99; build_optimizer passes 0.99 with a beta1 above 0
(automagic_momentum), which is then upstream's step but for the next paragraph. Momentum takes the recent moves' buffer
over: they become an average of about 1 / (1 - beta1) steps, not 64, so Keel 5, whose history gate reads the long one
and whose cautious mask covers one step's update, is never given it.

One part of e933faf is left out: it seeds each matrix's tracked directions with the whole first gradient on step 0, so
that element [0, 0] does not get a first step of a few times the average. Where the gradient is close to rank 1 (a
LoRA on a modulation layer at batch size 1) that rotates all of it onto one element, and the factored scaling then
blows the rounding noise in the rest up to the size of the step: measured on 16 x 512 matrices, the first step's cosine
with the gradient fell from about 0.6 to 0, and stayed at 0 for as long as the gradient kept its direction. The spike
itself made no measurable difference to training.

Since 4.168.0 a subclass may gate the step by each element's own history (`history`, Keel 5's keel_history; the maths
is at _history_scale): off here, and off it is the step above, bitwise. pool_rates() names every vote pool with its lr
and its share of the weights (the Monitor's per-pool rates).

Since 4.160.0 the unfused path draws its stochastic rounding (the int8 recent moves, the bf16 Kahan remainder, a
low-precision weight's write-back) from a generator of its own, seeded from `seed` (the run's seed; default
torch.initial_seed()), not from PyTorch's global random stream: an Automagic 5 run then leaves the trainer's own
random draws (timesteps, noise) exactly where any other optimizer's run with the same seed has them, so optimizer
races compare like with like. The fused Triton kernels already used a counter of their own. A subclass may also
mask the final update against the gradient's sign (_sign_mask, Keel 5's cautious mask).

As upstream, a tensor of 2 or more dimensions is factored as shape[0] rows x everything else: an OFT or BOFT stack of
b x b blocks (lora.mark_block_stack) gets one row and one column statistic for the whole stack, not one per block as
under Automagic 3.
"""

import logging
import math
import os
from typing import Optional

import torch

from .automagic3 import Automagic3

log = logging.getLogger("rulztrainer")

# RulzTrainer: the history gate opens fully where an element's recent moves reach this many times what noise leaves there
HISTORY_Z0 = 3.0

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    try:

        @triton.jit
        def _am5_prep_and_dot_kernel(
            raw_grad_ptr,
            move_i8_ptr,
            move_scale_ptr,
            out_grad_ptr,
            out_stats_ptr,  # [grad_sq_sum, dot, m_sq]
            numel,
            COMPUTE_DOT: tl.constexpr,
            BLOCK: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < numel

            g = tl.load(raw_grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            # Plain finite fp32 check avoids float("inf") quirks across Triton versions
            g = tl.where(tl.abs(g) <= 3.4028234663852886e38, g, 0.0)
            tl.store(out_grad_ptr + offs, g, mask=mask)

            g_sq = tl.sum(g * g, axis=0)
            tl.atomic_add(out_stats_ptr + 0, g_sq)

            if COMPUTE_DOT:
                m_scale = tl.load(move_scale_ptr)
                m = (
                    tl.load(move_i8_ptr + offs, mask=mask, other=0).to(tl.float32)
                    * m_scale
                )
                tl.atomic_add(out_stats_ptr + 1, tl.sum(g * m, axis=0))
                tl.atomic_add(out_stats_ptr + 2, tl.sum(m * m, axis=0))

        @triton.jit
        def _am5_scale_left_hh_kernel(
            mat_ptr,
            hu_scaled_ptr,
            proj_col_ptr,
            stats_ptr,  # stats[0] = grad_sq_sum
            rows,
            cols,
            numel_f,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_mask = rm < rows
            n_mask = cn < cols
            mask = m_mask[:, None] & n_mask[None, :]
            offs = rm.to(tl.int64)[:, None] * cols + cn.to(tl.int64)[None, :]

            grad_sq = tl.load(stats_ptr)
            grad_rms = tl.sqrt(grad_sq / numel_f)
            inv_rms = 1.0 / tl.maximum(grad_rms, 1e-30)

            x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
            hu_s = tl.load(hu_scaled_ptr + rm, mask=m_mask, other=0.0)
            pc = tl.load(proj_col_ptr + cn, mask=n_mask, other=0.0)
            x = (x - hu_s[:, None] * pc[None, :]) * inv_rms
            tl.store(mat_ptr + offs, x, mask=mask)

        @triton.jit
        def _am5_right_hh_and_sq_kernel(
            mat_ptr,
            proj_row_ptr,
            hv_scaled_ptr,
            row_sq_ptr,
            col_sq_ptr,
            rows,
            cols,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_mask = rm < rows
            n_mask = cn < cols
            mask = m_mask[:, None] & n_mask[None, :]
            offs = rm.to(tl.int64)[:, None] * cols + cn.to(tl.int64)[None, :]

            x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
            pr = tl.load(proj_row_ptr + rm, mask=m_mask, other=0.0)
            hv_s = tl.load(hv_scaled_ptr + cn, mask=n_mask, other=0.0)
            x = x - pr[:, None] * hv_s[None, :]
            tl.store(mat_ptr + offs, x, mask=mask)

            sq = tl.where(mask, x * x, 0.0)
            tl.atomic_add(row_sq_ptr + rm, tl.sum(sq, axis=1), mask=m_mask)
            tl.atomic_add(col_sq_ptr + cn, tl.sum(sq, axis=0), mask=n_mask)

        @triton.jit
        def _am5_adafactor_and_proj_col_kernel(
            mat_ptr,
            r_ptr,
            c_ptr,
            hu_ptr,
            proj_col_ptr,
            rows,
            cols,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_mask = rm < rows
            n_mask = cn < cols
            mask = m_mask[:, None] & n_mask[None, :]
            offs = rm.to(tl.int64)[:, None] * cols + cn.to(tl.int64)[None, :]

            x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
            rv = tl.load(r_ptr + rm, mask=m_mask, other=0.0)
            cv = tl.load(c_ptr + cn, mask=n_mask, other=0.0)
            hu = tl.load(hu_ptr + rm, mask=m_mask, other=0.0)
            x = x * rv[:, None] * cv[None, :]
            tl.store(mat_ptr + offs, x, mask=mask)

            pc = tl.sum(tl.where(mask, x * hu[:, None], 0.0), axis=0)
            tl.atomic_add(proj_col_ptr + cn, pc, mask=n_mask)

        @triton.jit
        def _am5_left_hh_and_proj_row_kernel(
            mat_ptr,
            hu_scaled_ptr,
            proj_col_ptr,
            hv_ptr,
            proj_row_ptr,
            rows,
            cols,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_mask = rm < rows
            n_mask = cn < cols
            mask = m_mask[:, None] & n_mask[None, :]
            offs = rm.to(tl.int64)[:, None] * cols + cn.to(tl.int64)[None, :]

            x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
            hu_s = tl.load(hu_scaled_ptr + rm, mask=m_mask, other=0.0)
            pc = tl.load(proj_col_ptr + cn, mask=n_mask, other=0.0)
            hv = tl.load(hv_ptr + cn, mask=n_mask, other=0.0)
            x = x - hu_s[:, None] * pc[None, :]
            tl.store(mat_ptr + offs, x, mask=mask)

            pr = tl.sum(tl.where(mask, x * hv[None, :], 0.0), axis=1)
            tl.atomic_add(proj_row_ptr + rm, pr, mask=m_mask)

        @triton.jit
        def _am5_right_hh_and_u_sq_kernel(
            mat_ptr,
            proj_row_ptr,
            hv_scaled_ptr,
            u_sq_ptr,
            raw_grad_ptr,  # RulzTrainer: the sign mask's reference (p.grad); unused without SIGN_MASK
            counts_ptr,  # RulzTrainer: out [kept, seen] for the sign mask; unused without SIGN_MASK
            rows,
            cols,
            BLOCK_M: tl.constexpr,
            BLOCK_N: tl.constexpr,
            SIGN_MASK: tl.constexpr = False,
        ):
            pid_m = tl.program_id(0)
            pid_n = tl.program_id(1)
            rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_mask = rm < rows
            n_mask = cn < cols
            mask = m_mask[:, None] & n_mask[None, :]
            offs = rm.to(tl.int64)[:, None] * cols + cn.to(tl.int64)[None, :]

            x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
            pr = tl.load(proj_row_ptr + rm, mask=m_mask, other=0.0)
            hv_s = tl.load(hv_scaled_ptr + cn, mask=n_mask, other=0.0)
            x = x - pr[:, None] * hv_s[None, :]
            if SIGN_MASK:  # RulzTrainer: zero the final direction where it disagrees with the raw gradient's sign
                g = tl.load(raw_grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                keep = (x * g) > 0.0
                x = tl.where(keep, x, 0.0)
                kept = tl.sum(tl.sum(tl.where(mask & keep, 1.0, 0.0), axis=1), axis=0)
                seen = tl.sum(tl.sum(tl.where(mask & (g != 0.0), 1.0, 0.0), axis=1), axis=0)
                tl.atomic_add(counts_ptr + 0, kept)
                tl.atomic_add(counts_ptr + 1, seen)
            tl.store(mat_ptr + offs, x, mask=mask)

            sq = tl.where(mask, x * x, 0.0)
            tile_sum = tl.sum(tl.sum(sq, axis=1), axis=0)
            tl.atomic_add(u_sq_ptr, tile_sum)

        @triton.jit
        def _am5_weight_and_move_kernel(
            p_ptr,
            rem_ptr,  # bf16 Kahan remainder (int8 or int16); unused when KAHAN_BITS == 0
            upd_ptr,  # in: unnormalized update; out: new_move fp32
            move_i8_ptr,
            move_scale_ptr,
            lr_ptr,
            stats_ptr,  # stats[0] = grad_sq_sum
            u_sq_ptr,
            max_abs_i32_ptr,  # out: non-negative fp32 max_abs stored as int32 bits
            wd,
            move_decay,
            seed,
            numel,
            numel_f,
            HAS_WD: tl.constexpr,
            DTYPE_CODE: tl.constexpr,  # 0=fp32, 1=bf16, 2=fp16
            KAHAN_BITS: tl.constexpr,  # 0=off, 8=int8 (fp24), 16=int16 (fp32)
            BLOCK: tl.constexpr,
            gain_ptr=None,  # RulzTrainer: _element_gain (fp32, one value or one per element); unused at GAIN_MODE 0
            update_gain=1.0,  # RulzTrainer: update_gain, on the weight step only (not the recent moves)
            GAIN_MODE: tl.constexpr = 0,  # 0 = none, 1 = one value, 2 = one per element
            HAS_UG: tl.constexpr = False,
            hist_sum_ptr=None,  # RulzTrainer: the history gate's element sum (out, for the log); unused without HIST
            hist_c=0.0,  # its strength this step
            hist_inv=0.0,  # 1 / (HISTORY_Z0 x the recent moves' noise level)
            HIST: tl.constexpr = False,
            USE_MOMENTUM: tl.constexpr = False,  # step along the recent moves (beta1 > 0), not the update
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < numel

            grad_sq = tl.load(stats_ptr)
            has_grad = tl.where(grad_sq > 0.0, 1.0, 0.0)
            u_sq = tl.load(u_sq_ptr)
            u_rms = tl.maximum(tl.sqrt(u_sq / numel_f), 1e-30)
            u_scale = has_grad / u_rms

            u = tl.load(upd_ptr + offs, mask=mask, other=0.0) * u_scale
            if GAIN_MODE == 1:
                u = u * tl.load(gain_ptr)
            elif GAIN_MODE == 2:
                u = u * tl.load(gain_ptr + offs, mask=mask, other=0.0)
            lr = tl.load(lr_ptr)

            m_scale = tl.load(move_scale_ptr)
            m_old = (
                tl.load(move_i8_ptr + offs, mask=mask, other=0).to(tl.float32)
                * m_scale
            )
            m_new = move_decay * m_old + (1.0 - move_decay) * u
            u_step = m_new if USE_MOMENTUM else u
            if HAS_UG:
                u_step = u_step * update_gain
            if HIST:  # RulzTrainer: a step size only (the recent moves above keep the ungated update)
                a = tl.minimum(tl.abs(m_new) * hist_inv, 1.0)
                h = (1.0 - hist_c) + hist_c * a * a
                u_step = u_step * h
                tl.atomic_add(hist_sum_ptr, tl.sum(tl.where(mask, h, 0.0), axis=0))

            p_val = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if DTYPE_CODE == 1 and KAHAN_BITS == 16:
                rem = tl.load(rem_ptr + offs, mask=mask, other=0).to(tl.int32)
                p_i32 = p_val.to(tl.int32, bitcast=True)
                rem = tl.where((p_i32 & 0x7FFFFFFF) == 0, 0, rem)
                p_val = (p_i32 + rem).to(tl.float32, bitcast=True)
            elif DTYPE_CODE == 1 and KAHAN_BITS == 8:
                rem = tl.load(rem_ptr + offs, mask=mask, other=0).to(tl.int32)
                p_i32 = p_val.to(tl.int32, bitcast=True)
                rem = tl.where((p_i32 & 0x7FFFFFFF) == 0, 0, rem)
                p_val = (p_i32 + (rem << 8)).to(tl.float32, bitcast=True)

            upd_w = u_step + wd * p_val if HAS_WD else u_step
            new_p = p_val - lr * upd_w

            if DTYPE_CODE == 0:
                tl.store(p_ptr + offs, new_p, mask=mask)
            elif DTYPE_CODE == 1:
                if KAHAN_BITS == 16:
                    bits = new_p.to(tl.uint32, bitcast=True)
                    bf16_bits = (bits + 0x8000) & 0xFFFF0000
                    rem_out = (
                        bits.to(tl.int32, bitcast=True)
                        - bf16_bits.to(tl.int32, bitcast=True)
                    ).to(tl.int16)
                    tl.store(
                        p_ptr + offs,
                        bf16_bits.to(tl.float32, bitcast=True).to(tl.bfloat16),
                        mask=mask,
                    )
                    tl.store(rem_ptr + offs, rem_out, mask=mask)
                elif KAHAN_BITS == 8:
                    bits = new_p.to(tl.uint32, bitcast=True)
                    rnd = tl.randint(seed, offs).to(tl.uint32) & 0xFF
                    bits_24 = (bits + rnd) & 0xFFFFFF00
                    bf16_bits = (bits_24 + 0x8000) & 0xFFFF0000
                    rem_out = (
                        (
                            bits_24.to(tl.int32, bitcast=True)
                            - bf16_bits.to(tl.int32, bitcast=True)
                        )
                        >> 8
                    ).to(tl.int8)
                    tl.store(
                        p_ptr + offs,
                        bf16_bits.to(tl.float32, bitcast=True).to(tl.bfloat16),
                        mask=mask,
                    )
                    tl.store(rem_ptr + offs, rem_out, mask=mask)
                else:
                    bits = new_p.to(tl.uint32, bitcast=True)
                    rnd = tl.randint(seed, offs).to(tl.uint32) & 0xFFFF
                    bits = (bits + rnd) & 0xFFFF0000
                    tl.store(
                        p_ptr + offs,
                        bits.to(tl.float32, bitcast=True).to(tl.bfloat16),
                        mask=mask,
                    )
            else:
                bits = new_p.to(tl.uint32, bitcast=True)
                rnd = tl.randint(seed, offs).to(tl.uint32) & 0x1FFF
                bits = (bits + rnd) & 0xFFFFE000
                tl.store(
                    p_ptr + offs,
                    bits.to(tl.float32, bitcast=True).to(tl.float16),
                    mask=mask,
                )

            tl.store(upd_ptr + offs, m_new, mask=mask)

            # Non-negative fp32 has identical ordering as int32; int32 atomic_max works on all Triton versions
            blk_max = tl.max(tl.where(mask, tl.abs(m_new), 0.0), axis=0)
            tl.atomic_max(max_abs_i32_ptr, blk_max.to(tl.int32, bitcast=True))

        @triton.jit
        def _am5_weight_and_move_k4_kernel(
            p_ptr,
            rem_u8_ptr,  # packed 4-bit signed remainders: low nibble = even idx, high = odd
            upd_ptr,  # in: unnormalized update; out: new_move fp32
            move_i8_ptr,
            move_scale_ptr,
            lr_ptr,
            stats_ptr,  # stats[0] = grad_sq_sum
            u_sq_ptr,
            max_abs_i32_ptr,
            wd,
            move_decay,
            seed,
            numel,
            numel_f,
            HAS_WD: tl.constexpr,
            HALF_BLOCK: tl.constexpr,  # bytes per block; processes 2 * HALF_BLOCK elements
            gain_ptr=None,  # RulzTrainer: as _am5_weight_and_move_kernel's
            update_gain=1.0,
            GAIN_MODE: tl.constexpr = 0,
            HAS_UG: tl.constexpr = False,
            hist_sum_ptr=None,
            hist_c=0.0,
            hist_inv=0.0,
            HIST: tl.constexpr = False,
            USE_MOMENTUM: tl.constexpr = False,  # step along the recent moves (beta1 > 0), not the update
        ):
            pid = tl.program_id(0)
            pair_offs = pid * HALF_BLOCK + tl.arange(0, HALF_BLOCK)
            e_offs = pair_offs * 2
            o_offs = e_offs + 1
            mask_e = e_offs < numel
            mask_o = o_offs < numel

            grad_sq = tl.load(stats_ptr)
            has_grad = tl.where(grad_sq > 0.0, 1.0, 0.0)
            u_sq = tl.load(u_sq_ptr)
            u_rms = tl.maximum(tl.sqrt(u_sq / numel_f), 1e-30)
            u_scale = has_grad / u_rms
            lr = tl.load(lr_ptr)
            m_scale = tl.load(move_scale_ptr)

            packed = tl.load(rem_u8_ptr + pair_offs, mask=mask_e, other=0).to(tl.int32)
            rem_e = ((packed & 0xF) ^ 8) - 8
            rem_o = (((packed >> 4) & 0xF) ^ 8) - 8

            # Even elements
            u_e = tl.load(upd_ptr + e_offs, mask=mask_e, other=0.0) * u_scale
            if GAIN_MODE == 1:
                u_e = u_e * tl.load(gain_ptr)
            elif GAIN_MODE == 2:
                u_e = u_e * tl.load(gain_ptr + e_offs, mask=mask_e, other=0.0)
            m_old_e = tl.load(move_i8_ptr + e_offs, mask=mask_e, other=0).to(tl.float32) * m_scale
            m_new_e = move_decay * m_old_e + (1.0 - move_decay) * u_e
            s_e = m_new_e if USE_MOMENTUM else u_e
            if HAS_UG:
                s_e = s_e * update_gain
            if HIST:
                a_e = tl.minimum(tl.abs(m_new_e) * hist_inv, 1.0)
                h_e = (1.0 - hist_c) + hist_c * a_e * a_e
                s_e = s_e * h_e
                tl.atomic_add(hist_sum_ptr, tl.sum(tl.where(mask_e, h_e, 0.0), axis=0))
            p_e = tl.load(p_ptr + e_offs, mask=mask_e, other=0.0).to(tl.float32)
            pe_i32 = p_e.to(tl.int32, bitcast=True)
            rem_e = tl.where((pe_i32 & 0x7FFFFFFF) == 0, 0, rem_e)
            p_e = (pe_i32 + (rem_e << 12)).to(tl.float32, bitcast=True)
            new_e = p_e - lr * (s_e + wd * p_e if HAS_WD else s_e)
            b_e = new_e.to(tl.uint32, bitcast=True)
            b20_e = (b_e + (tl.randint(seed, e_offs).to(tl.uint32) & 0xFFF)) & 0xFFFFF000
            bf16_e = (b20_e + 0x8000) & 0xFFFF0000
            nib_e = ((b20_e.to(tl.int32, bitcast=True) - bf16_e.to(tl.int32, bitcast=True)) >> 12) & 0xF
            tl.store(p_ptr + e_offs, bf16_e.to(tl.float32, bitcast=True).to(tl.bfloat16), mask=mask_e)

            # Odd elements
            u_o = tl.load(upd_ptr + o_offs, mask=mask_o, other=0.0) * u_scale
            if GAIN_MODE == 1:
                u_o = u_o * tl.load(gain_ptr)
            elif GAIN_MODE == 2:
                u_o = u_o * tl.load(gain_ptr + o_offs, mask=mask_o, other=0.0)
            m_old_o = tl.load(move_i8_ptr + o_offs, mask=mask_o, other=0).to(tl.float32) * m_scale
            m_new_o = move_decay * m_old_o + (1.0 - move_decay) * u_o
            s_o = m_new_o if USE_MOMENTUM else u_o
            if HAS_UG:
                s_o = s_o * update_gain
            if HIST:
                a_o = tl.minimum(tl.abs(m_new_o) * hist_inv, 1.0)
                h_o = (1.0 - hist_c) + hist_c * a_o * a_o
                s_o = s_o * h_o
                tl.atomic_add(hist_sum_ptr, tl.sum(tl.where(mask_o, h_o, 0.0), axis=0))
            p_o = tl.load(p_ptr + o_offs, mask=mask_o, other=0.0).to(tl.float32)
            po_i32 = p_o.to(tl.int32, bitcast=True)
            rem_o = tl.where((po_i32 & 0x7FFFFFFF) == 0, 0, rem_o)
            p_o = (po_i32 + (rem_o << 12)).to(tl.float32, bitcast=True)
            new_o = p_o - lr * (s_o + wd * p_o if HAS_WD else s_o)
            b_o = new_o.to(tl.uint32, bitcast=True)
            b20_o = (b_o + (tl.randint(seed, o_offs).to(tl.uint32) & 0xFFF)) & 0xFFFFF000
            bf16_o = (b20_o + 0x8000) & 0xFFFF0000
            nib_o = ((b20_o.to(tl.int32, bitcast=True) - bf16_o.to(tl.int32, bitcast=True)) >> 12) & 0xF
            tl.store(p_ptr + o_offs, bf16_o.to(tl.float32, bitcast=True).to(tl.bfloat16), mask=mask_o)

            packed_out = (nib_e | (tl.where(mask_o, nib_o, 0) << 4)).to(tl.uint8)
            tl.store(rem_u8_ptr + pair_offs, packed_out, mask=mask_e)

            tl.store(upd_ptr + e_offs, m_new_e, mask=mask_e)
            tl.store(upd_ptr + o_offs, m_new_o, mask=mask_o)

            max_e = tl.max(tl.where(mask_e, tl.abs(m_new_e), 0.0), axis=0)
            max_o = tl.max(tl.where(mask_o, tl.abs(m_new_o), 0.0), axis=0)
            tl.atomic_max(max_abs_i32_ptr, tl.maximum(max_e, max_o).to(tl.int32, bitcast=True))

        @triton.jit
        def _am5_quantize_move_sr_kernel(
            move_fp32_ptr,
            move_i8_ptr,
            max_abs_i32_ptr,
            move_scale_ptr,
            seed,
            numel,
            BLOCK: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < numel

            max_abs = tl.load(max_abs_i32_ptr).to(tl.float32, bitcast=True)
            scale = tl.maximum(max_abs, 1e-12) / 127.0
            if pid == 0:
                tl.store(move_scale_ptr, scale)

            m = tl.load(move_fp32_ptr + offs, mask=mask, other=0.0)
            q = tl.floor(m / scale + tl.rand(seed, offs))
            q = tl.minimum(tl.maximum(q, -127.0), 127.0)
            tl.store(move_i8_ptr + offs, q.to(tl.int8), mask=mask)

    except Exception:
        _HAS_TRITON = False


# Cached per-device probe result: None=untested, True=all kernels verified, False=fallback to eager
_TRITON_DEVICE_OK: dict = {}
# RulzTrainer: triton's interpreter runs the kernels on CPU tensors (the tests' way to check them without a GPU)
_TRITON_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def _kernel_device(t: torch.Tensor) -> bool:
    return t.is_cuda or (_TRITON_INTERPRET and t.device.type == "cpu")


def _probe_triton_device(device: torch.device) -> bool:
    """Compile and run every Triton kernel on tiny dummy tensors before touching real weights."""
    if not _HAS_TRITON:
        return False
    cached = _TRITON_DEVICE_OK.get(device)
    if cached is not None:
        return cached
    try:
        rows, cols = 4, 4
        numel = rows * cols
        work = torch.ones((rows, cols), dtype=torch.float32, device=device)
        move_i8 = torch.zeros((rows, cols), dtype=torch.int8, device=device)
        move_scale = torch.ones(1, dtype=torch.float32, device=device)
        stats = torch.zeros(3, dtype=torch.float32, device=device)
        vec = torch.ones(rows, dtype=torch.float32, device=device)
        row_sq = torch.zeros(rows, dtype=torch.float32, device=device)
        col_sq = torch.zeros(cols, dtype=torch.float32, device=device)
        u_sq = torch.zeros(1, dtype=torch.float32, device=device)
        lr = torch.tensor(1e-4, dtype=torch.float32, device=device)
        max_abs_i32 = torch.zeros(1, dtype=torch.int32, device=device)

        for dt in (torch.float32, torch.bfloat16, torch.float16):
            g_dummy = torch.ones((rows, cols), dtype=dt, device=device)
            for compute_dot in (False, True):
                stats.zero_()
                _am5_prep_and_dot_kernel[(1,)](
                    g_dummy, move_i8, move_scale, work, stats, numel,
                    COMPUTE_DOT=compute_dot, BLOCK=1024,
                )
        _am5_scale_left_hh_kernel[(1, 1)](
            work, vec, vec, stats, rows, cols, float(numel), 32, 128
        )
        _am5_right_hh_and_sq_kernel[(1, 1)](
            work, vec, vec, row_sq, col_sq, rows, cols, 32, 128
        )
        _am5_adafactor_and_proj_col_kernel[(1, 1)](
            work, vec, vec, vec, col_sq, rows, cols, 32, 128
        )
        _am5_left_hh_and_proj_row_kernel[(1, 1)](
            work, vec, col_sq, vec, row_sq, rows, cols, 32, 128
        )
        counts = torch.zeros(2, dtype=torch.float32, device=device)
        for sign_mask in (False, True):  # (RulzTrainer: Keel 5's cautious mask on the final direction)
            _am5_right_hh_and_u_sq_kernel[(1, 1)](
                work, row_sq, vec, u_sq, work, counts, rows, cols, 32, 128, SIGN_MASK=sign_mask
            )
        rem_i8 = torch.zeros((rows, cols), dtype=torch.int8, device=device)
        rem_i16 = torch.zeros((rows, cols), dtype=torch.int16, device=device)
        for dtype_code, dt in ((0, torch.float32), (1, torch.bfloat16), (2, torch.float16)):
            p_dummy = torch.ones((rows, cols), dtype=dt, device=device)
            kahan_modes = (
                ((0, rem_i8), (8, rem_i8), (16, rem_i16))
                if dtype_code == 1
                else ((0, rem_i8),)
            )
            for kahan_bits, rem_dummy in kahan_modes:
                for has_wd, momentum in ((False, False), (True, False), (False, True), (True, True)):
                    max_abs_i32.zero_()
                    _am5_weight_and_move_kernel[(1,)](
                        p_dummy, rem_dummy, work, move_i8, move_scale, lr, stats, u_sq,
                        max_abs_i32, 0.01 if has_wd else 0.0, 0.9 if momentum else 63.0 / 64.0, 12345,
                        numel, float(numel), HAS_WD=has_wd, DTYPE_CODE=dtype_code,
                        KAHAN_BITS=kahan_bits, BLOCK=1024, USE_MOMENTUM=momentum,
                    )
                    assert torch.isfinite(p_dummy.float()).all()
        # RulzTrainer: Keel 5's gains, on the weights a LoRA trains in (bf16, int8 Kahan) and fp32
        gain_one = torch.ones((), dtype=torch.float32, device=device)
        gain_all = torch.ones((rows, cols), dtype=torch.float32, device=device)
        hist_sum = torch.zeros(1, dtype=torch.float32, device=device)
        for dtype_code, dt, kahan_bits, rem_dummy in ((1, torch.bfloat16, 8, rem_i8), (0, torch.float32, 0, rem_i8)):
            p_dummy = torch.ones((rows, cols), dtype=dt, device=device)
            for hist, gain_mode, gain in ((False, 0, None), (False, 1, gain_one), (False, 2, gain_all), (True, 0, None),
                                          (True, 2, gain_all)):
                for has_ug in (False, True):
                    if gain_mode == 0 and not has_ug and not hist:
                        continue
                    max_abs_i32.zero_()
                    _am5_weight_and_move_kernel[(1,)](
                        p_dummy, rem_dummy, work, move_i8, move_scale, lr, stats, u_sq,
                        max_abs_i32, 0.0, 63.0 / 64.0, 12345,
                        numel, float(numel), HAS_WD=False, DTYPE_CODE=dtype_code,
                        KAHAN_BITS=kahan_bits, BLOCK=1024,
                        gain_ptr=gain, update_gain=0.5, GAIN_MODE=gain_mode, HAS_UG=has_ug,
                        hist_sum_ptr=hist_sum if hist else None, hist_c=0.5, hist_inv=1.0, HIST=hist,
                    )
                    assert torch.isfinite(p_dummy.float()).all()
        rem_u8 = torch.zeros(((numel + 1) // 2,), dtype=torch.uint8, device=device)
        p_bf16_dummy = torch.ones((rows, cols), dtype=torch.bfloat16, device=device)
        for has_wd, gain_mode, gain, momentum in ((False, 0, None, False), (True, 0, None, False),
                                                  (False, 2, gain_all, False), (False, 0, None, True),
                                                  (True, 0, None, True)):
            max_abs_i32.zero_()
            _am5_weight_and_move_k4_kernel[(1,)](
                p_bf16_dummy, rem_u8, work, move_i8, move_scale, lr, stats, u_sq,
                max_abs_i32, 0.01 if has_wd else 0.0, 0.9 if momentum else 63.0 / 64.0, 12345,
                numel, float(numel), HAS_WD=has_wd, HALF_BLOCK=512,
                gain_ptr=gain, update_gain=0.5, GAIN_MODE=gain_mode, HAS_UG=gain_mode != 0,
                hist_sum_ptr=hist_sum if gain_mode else None, hist_c=0.5, hist_inv=1.0, HIST=gain_mode != 0,
                USE_MOMENTUM=momentum,
            )
            assert torch.isfinite(p_bf16_dummy.float()).all()
        _am5_quantize_move_sr_kernel[(1,)](
            work, move_i8, max_abs_i32, move_scale, 67890, numel, BLOCK=1024
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        _TRITON_DEVICE_OK[device] = True
        return True
    except Exception as e:
        log.info(
            f"Automagic5: Triton kernel probe failed ({type(e).__name__}: {e}); "
            "falling back to unfused PyTorch."
        )
        _TRITON_DEVICE_OK[device] = False
        return False


class Automagic5(Automagic3):
    """
    Automagic v5: Householder-rotated Adafactor + pooled cosine-SNR lr control.

    Fixes both failure modes of v3/v4 without hand-tuned rails or offsets:

    1. Coherent-mode isolation (fixes v3's finetune lr collapse).
       Per-element normalization amplifies a rank-1 coherent gradient mode
       across a (rows, cols) matrix by sqrt(rows * cols), causing residual
       writers / heads / modulations to bounce and pin the shared lr. v5 tracks
       each matrix's dominant left/right gradient directions with a 1-step EMA
       power iteration, reflects them in-place via Householder onto row 0 /
       col 0 before Adafactor's factored second moment, reflects back, and
       normalizes each tensor's update to unit RMS.

    2. Pooled raw-gradient cosine-SNR lr controller (fixes v4's explosion).
       With beta1 above 0 the average below runs over about 1 / (1 - beta1)
       steps and is itself the step (un-renormalized momentum).
       Each element keeps a 64-step EMA of its unit updates (``recent_move``),
       stored as per-tensor symmetric int8 with unbiased stochastic rounding
       (1 byte/param, matching v3's memory footprint). Before updating
       ``recent_move``, each step accumulates the group-wide cosine between
       the raw gradient and ``recent_move``:

           group_cos = sum(raw_grad * recent_move) / sqrt(sum(raw_grad^2) * sum(recent_move^2))

       Raw gradients weight tensors by true loss impact and ignore flat/
       loss-invariant drift (e.g. softmax row shifts); normalizing by the
       step's own norms makes it invariant to 100x loss-weight spikes.
       An 8-step EMA SNR (``mean / sqrt(mean_sq)``, strictly in [-1, 1] with
       zero bias on pure noise) multiplicatively nudges the shared group lr:

           lr *= exp(snr * lr_rate)

    Uses fused Triton kernels on CUDA when Triton is installed, falling back
    automatically to identical eager PyTorch ops otherwise.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-6,
        min_lr: float = 1e-8,
        max_lr: float = 1e3,
        beta1: float = 0.0,
        beta2: float = 0.999,
        eps: float = 1e-30,
        weight_decay: float = 0.0,
        move_decay: float = 63.0 / 64.0,
        snr_decay: float = 7.0 / 8.0,
        lr_rate: float = 1.0 / 32.0,
        dir_decay: float = 0.9,
        kahan: bool = True,
        kahan_bits: int = 8,
        auto_pools: bool = True,
        fused: bool = True,
        use_triton: bool = True,
        seed: Optional[int] = None,
        batch: bool = True,
    ):
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"beta1 ({beta1}) must be in [0, 1)")
        if not 0.0 <= move_decay < 1.0:
            raise ValueError(f"move_decay ({move_decay}) must be in [0, 1)")
        if not 0.0 <= snr_decay < 1.0:
            raise ValueError(f"snr_decay ({snr_decay}) must be in [0, 1)")
        if lr_rate <= 0.0:
            raise ValueError(f"lr_rate ({lr_rate}) must be > 0")
        if not 0.0 <= dir_decay < 1.0:
            raise ValueError(f"dir_decay ({dir_decay}) must be in [0, 1)")
        kahan_bits = 0 if not kahan else int(kahan_bits)
        if kahan_bits not in (0, 4, 8, 16):
            raise ValueError(f"kahan_bits ({kahan_bits}) must be 0, 4, 8, or 16")
        self.beta1 = float(beta1)
        self.use_momentum = self.beta1 > 0.0
        # With momentum the one int8 buffer is both the step and what the lr controller compares the gradient with
        self.move_decay = self.beta1 if self.use_momentum else float(move_decay)
        self.snr_decay = float(snr_decay)
        self.lr_rate = float(lr_rate)
        self.dir_decay = float(dir_decay)
        self.kahan_bits = kahan_bits
        self.auto_pools = bool(auto_pools)
        self.use_triton = bool(use_triton) and _HAS_TRITON
        self._rng_counter = 1
        # The unfused path's own random stream (RulzTrainer): never the global one (module docstring)
        self._seed = (int(seed) if seed is not None else torch.initial_seed()) & 0x7FFFFFFFFFFF
        self._gens: dict = {}
        # RulzTrainer: step the tensors of one shape together (step, _update_batch)
        self.batch = bool(batch)
        self._pool_idx_cache: dict = {}
        super().__init__(
            params,
            lr=lr,
            min_lr=min_lr,
            max_lr=max_lr,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            fused=fused,
            batch=batch,
        )

    # ------------------------------------------------------------------ the history gate (RulzTrainer)

    history = 0.0  # its strength, 0 (off, so the step is upstream's) to 1: a subclass's switch (Keel 5's keel_history)

    def _history_age(self, state: dict) -> float:
        """The steps the tensor's recent moves hold, the one being taken included: its step count, unless a lookahead
        pull shrank the moves (_shrink_history)."""
        return float(state.get("move_age", state["step"])) + 1.0

    def _history_scale(self, age: float) -> tuple:
        """(c, inv) of the history gate for a tensor whose recent moves hold `age` steps:

            gate = (1 - c) + c a^2,  a = min(1, |recent move| x inv)

        The recent moves are an average of the unit-RMS updates, so for an element whose updates are only noise they
        settle at noise = sqrt((1 - d) / (1 + d) (1 - d^(2 age))), d = move_decay (0.089 once full), and for one that
        keeps moving one way near its update's own size. inv = 1 / (HISTORY_Z0 noise): the gate is fully open from 3
        times the noise level (an element whose mean update is about a quarter of its size), about 1 - 0.9 c on pure
        noise. c is `history` after a warm-up: 0 for the average's window (64 steps), rising to full over the next."""
        d = self.move_decay
        window = 1.0 / (1.0 - d)
        c = self.history * min(1.0, max(0.0, age / window - 1.0))
        noise = math.sqrt((1.0 - d) / (1.0 + d) * (1.0 - d ** (2.0 * age)))
        return c, 1.0 / (HISTORY_Z0 * noise)

    def _shrink_history(self, state: dict, keep: float) -> None:
        """The recent moves were scaled by `keep` (a lookahead pull took that much of the path back): the gate then
        counts them as the average of as many steps as reach that share of full, so it warms up again."""
        d = self.move_decay
        if d <= 0.0:
            return
        filled = max(0.0, keep) * (1.0 - d ** float(state.get("move_age", state["step"])))
        state["move_age"] = math.log(max(1e-12, 1.0 - filled)) / math.log(d)

    def _note_history(self, gate_sum: torch.Tensor, count: int) -> None:
        """The history gate's sum over `count` elements stepped with it (on the device), for a subclass's log."""

    @staticmethod
    def _advance(state: dict) -> None:
        state["step"] = state["step"] + 1
        if "move_age" in state:
            state["move_age"] = state["move_age"] + 1.0

    # ------------------------------------------------------------------ utils

    def _gen(self, device: torch.device, step: int) -> torch.Generator:
        """The unfused path's generator on `device`, made on first use and seeded from the seed, the device and the
        step it was made at (so a resumed run does not replay the rounding of the run's first steps)."""
        device = torch.device(device)
        g = self._gens.get(device)
        if g is None:
            g = torch.Generator(device=device)
            idx = device.index if device.index is not None else 0
            g.manual_seed((self._seed * 1_000_003 + int(step) * 7_919 + idx) & 0x7FFFFFFFFFFFFFFF)
            self._gens[device] = g
        return g

    def _sign_mask(self, p: torch.Tensor) -> bool:
        """Whether to zero the elements of p's final update whose sign disagrees with p.grad's (a subclass's switch:
        Keel 5's cautious mask). Off here, so the step is upstream's."""
        return False

    def _note_sign_mask(self, kept: torch.Tensor, seen: torch.Tensor) -> None:
        """The mask's counts for one tensor (elements kept, elements with a gradient), for a subclass's log."""

    @staticmethod
    def _apply_sign_mask_(update: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Zero update's elements whose sign disagrees with ref's (the raw gradient); [kept, seen] as fp32."""
        keep = (update * ref.to(torch.float32)) > 0.0
        update.mul_(keep)
        return torch.stack((keep.sum(), (ref != 0).sum())).to(torch.float32)

    @staticmethod
    def _sr_copy_(dst: torch.Tensor, src_fp32: torch.Tensor, g: torch.Generator) -> None:
        """Automagic 3's _stochastic_copy_ with the noise from `g` (src_fp32 is mutated)."""
        if dst.dtype in (torch.bfloat16, torch.float16):
            drop = 16 if dst.dtype == torch.bfloat16 else 13
            as_int = src_fp32.view(torch.int32)
            as_int.add_(torch.randint(0, 1 << drop, as_int.shape, device=as_int.device, dtype=torch.int32,
                                      generator=g))
            as_int.bitwise_and_(-(1 << drop))
            dst.copy_(src_fp32)
            return
        finfo = torch.finfo(dst.dtype)
        absv = src_fp32.abs().clamp_(min=finfo.tiny)
        ulp = torch.exp2(torch.floor(torch.log2(absv))).mul_(finfo.eps)
        noise = torch.rand(src_fp32.shape, device=src_fp32.device, dtype=src_fp32.dtype, generator=g)
        dst.copy_(src_fp32.add_(noise.sub_(0.5).mul_(ulp)).to(dst.dtype))

    def _next_seed(self) -> int:
        self._rng_counter = (self._rng_counter + 1) & 0x7FFFFFFF
        return ((self._rng_counter * 0x9E3779B1) ^ (self._rng_counter >> 13)) & 0x7FFFFFFF

    def _build_pools(self) -> list:
        # Partition each param_group into static vote pools: (group, params, role, total_numel)
        pools = []
        for gi, group in enumerate(self.param_groups):
            params = list(group["params"])
            if not params:
                continue
            if not self.auto_pools:
                pools.append((group, params, f"group_{gi}", sum(p.numel() for p in params)))
                continue
            vecs = [p for p in params if p.dim() < 2]
            mats = [p for p in params if p.dim() >= 2]
            if vecs:
                pools.append((group, vecs, "1d", sum(p.numel() for p in vecs)))
            m = len(mats)
            if m == 0:
                continue
            if m <= 6:
                for p in mats:
                    pools.append((group, [p], "heads", p.numel()))
                continue
            total_numel = sum(p.numel() for p in mats)
            if total_numel < 100_000_000:
                k = 2
            elif total_numel < 2_000_000_000:
                k = 4
            else:
                k = 6
            k = min(k, max(2, m // 4))
            # Dedicated tail pool isolates hot readout blocks (~6-12% of depth)
            tail = min(m // k, max(1, round(m / (2 * k + 4))))
            body = m - tail
            body_k = k - 1
            for i in range(body_k):
                lo = (body * i) // body_k
                hi = (body * (i + 1)) // body_k
                if hi > lo:
                    chunk = mats[lo:hi]
                    role = "early" if (body_k >= 2 and i == 0) else "mid"
                    pools.append((group, chunk, role, sum(p.numel() for p in chunk)))
            tail_chunk = mats[body:]
            pools.append((group, tail_chunk, "late", sum(p.numel() for p in tail_chunk)))
        return pools

    def _rebuild_group_index(self) -> None:
        super()._rebuild_group_index()
        self._pools = self._build_pools()
        self._param_pool_index = {}
        for pi, (_, pool_params, _, _) in enumerate(self._pools):
            for p in pool_params:
                self._param_pool_index[p] = pi
        n = len(self._pools)
        self._group_dot = [None] * n
        self._group_denom = [None] * n
        self._group_sig_mean = [None] * n
        self._group_sig_sq = [None] * n
        self._pool_idx_cache = {}

    def _get_kahan_rem(self, p: torch.Tensor, state: dict):
        # Transient bf16 Kahan remainder (never saved/restored); lazily initialized on first update
        if self.kahan_bits == 0 or p.dtype != torch.bfloat16:
            return None
        if self.kahan_bits == 4:
            want_shape, want_dtype = ((p.numel() + 1) // 2,), torch.uint8
        elif self.kahan_bits == 8:
            want_shape, want_dtype = p.shape, torch.int8
        else:
            want_shape, want_dtype = p.shape, torch.int16
        rem = state.get("kahan_rem")
        if (
            not isinstance(rem, torch.Tensor)
            or rem.shape != want_shape
            or rem.dtype != want_dtype
            or rem.device != p.device
        ):
            rem = torch.zeros(want_shape, dtype=want_dtype, device=p.device)
            state["kahan_rem"] = rem
        return rem

    def _lr_sharers(self, p: torch.Tensor, group: dict) -> list:
        pi = self._param_pool_index.get(p)
        return self._pools[pi][1] if pi is not None else []

    def _init_state(self, p: torch.Tensor, group: dict) -> None:
        state = self.state[p]
        state["step"] = 0
        shared = self._shared_lr(p, group)  # (a late parameter starts at its pool's adapted lr: Automagic3._shared_lr)
        state["lr"] = shared if shared is not None else torch.tensor(
            min(max(float(group["lr"]), group["min_lr"]), group["max_lr"]),
            dtype=torch.float32,
            device=p.device,
        )
        state["recent_move"] = torch.zeros(p.shape, dtype=torch.int8, device=p.device)
        state["move_scale"] = torch.tensor(1.0, dtype=torch.float32, device=p.device)
        if p.dim() >= 2:
            rows = p.shape[0]
            cols = p.numel() // rows
            state["exp_avg_sq_row"] = torch.zeros(
                rows, dtype=torch.float32, device=p.device
            )
            state["exp_avg_sq_col"] = torch.zeros(
                cols, dtype=torch.float32, device=p.device
            )
            if rows >= 2 and cols >= 2:
                u = torch.zeros(rows, dtype=torch.float32, device=p.device)
                u[0] = 1.0
                v = torch.zeros(cols, dtype=torch.float32, device=p.device)
                v[0] = 1.0
                state["dom_u"] = u
                state["dom_v"] = v
        else:
            state["exp_avg_sq"] = torch.zeros(
                p.shape, dtype=torch.float32, device=p.device
            )

    @staticmethod
    def _householder_vec(target_dir: torch.Tensor):
        # Symmetric orthogonal reflector mapping target_dir -> +/- e_0; sync-free
        h = target_dir.clone()
        h0 = h[0]
        h[0] = h0 + torch.where(h0 >= 0.0, torch.ones_like(h0), -torch.ones_like(h0))
        beta = 2.0 / torch.dot(h, h).clamp(min=1e-30)
        return h, beta

    @staticmethod
    def _reflect_inplace_(
        mat: torch.Tensor,
        hu: torch.Tensor,
        bu: torch.Tensor,
        hv: torch.Tensor,
        bv: torch.Tensor,
    ) -> None:
        proj_col = torch.mv(mat.t(), hu)
        mat.addr_(hu * (-bu), proj_col)
        proj_row = torch.mv(mat, hv)
        mat.addr_(proj_row, hv * (-bv))

    @staticmethod
    def _quantize_int8_sr_(
        dst_i8: torch.Tensor, scale_t: torch.Tensor, src_fp32: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        # Unbiased stochastic rounding into symmetric int8; mutates src_fp32 in place
        scale = src_fp32.abs().max().clamp(min=1e-12) / 127.0
        scale_t.copy_(scale)
        noise = (torch.rand(src_fp32.shape, device=src_fp32.device, dtype=src_fp32.dtype, generator=generator)
                 if generator is not None else torch.rand_like(src_fp32))
        src_fp32.div_(scale).add_(noise).floor_().clamp_(
            -127.0, 127.0
        )
        dst_i8.copy_(src_fp32.to(torch.int8))

    def _accum_group_stats(
        self, gi: int, dot: torch.Tensor, grad_sq: torch.Tensor, m_sq: torch.Tensor
    ) -> None:
        # Per-tensor Cauchy-Schwarz bound avoids cross-term inflation from tiny high-grad norms/heads
        bound = (grad_sq * m_sq).sqrt()
        if self._group_dot[gi] is None:
            self._group_dot[gi] = dot
            self._group_denom[gi] = bound
        else:
            acc = self._group_dot[gi]
            dev = acc.device
            acc.add_(dot if dot.device == dev else dot.to(dev))
            self._group_denom[gi].add_(
                bound if bound.device == dev else bound.to(dev)
            )

    # -------------------------------------------------------------- per-param

    def _update_param_triton(
        self, p: torch.Tensor, state: dict, group: dict, gi,
        gain: Optional[torch.Tensor] = None, update_gain: Optional[float] = None, sign_mask: bool = False,
    ) -> None:
        # RulzTrainer: gain, update_gain and sign_mask are the unfused path's (Keel 5's hooks), applied in the kernels
        raw_grad = p.grad
        if not raw_grad.is_contiguous():
            raw_grad = raw_grad.contiguous()

        numel = p.numel()
        dev = p.device
        step = state["step"]
        compute_dot = step >= 1 and gi is not None

        # Single reusable fp32 working buffer (holds grad -> update -> new_move)
        work = torch.empty(p.shape, dtype=torch.float32, device=dev)
        stats = torch.zeros(3, dtype=torch.float32, device=dev)

        BLOCK_1D = 1024
        grid_1d = (triton.cdiv(numel, BLOCK_1D),)
        _am5_prep_and_dot_kernel[grid_1d](
            raw_grad,
            state["recent_move"],
            state["move_scale"],
            work,
            stats,
            numel,
            COMPUTE_DOT=compute_dot,
            BLOCK=BLOCK_1D,
        )

        grad_sq_sum = stats[0]
        has_grad = (grad_sq_sum > 0.0).to(torch.float32)

        beta2 = group["beta2"]
        eps = group["eps"]
        # Stage state updates into locals so a mid-step Triton failure cannot corrupt state
        new_dom_u = None
        new_dom_v = None
        new_row = None
        new_col = None
        new_v = None

        if p.dim() >= 2:
            rows = p.shape[0]
            cols = numel // rows
            mat = work.view(rows, cols)
            if rows >= 2 and cols >= 2:
                dom_u = state["dom_u"]
                dom_v = state["dom_v"]
                # Direction of mat @ dom_v is invariant to positive scalar grad_rms
                new_u = torch.mv(mat, dom_v)
                new_v_vec = torch.mv(mat.t(), dom_u)
                grad_rms = (grad_sq_sum / float(numel)).sqrt()
                inv_rms = 1.0 / grad_rms.clamp(min=1e-30)
                new_u.mul_(inv_rms)
                new_v_vec.mul_(inv_rms)
                new_u.mul_(torch.where(torch.dot(new_u, dom_u) >= 0.0, 1.0, -1.0))
                new_v_vec.mul_(torch.where(torch.dot(new_v_vec, dom_v) >= 0.0, 1.0, -1.0))
                u_norm = new_u.norm()
                v_norm = new_v_vec.norm()
                dir_alpha = 1.0 - self.dir_decay  # (step 0 too: the module docstring says why)
                u_w = dir_alpha * (u_norm > 1e-12).to(torch.float32)
                v_w = dir_alpha * (v_norm > 1e-12).to(torch.float32)
                new_dom_u = dom_u * (1.0 - u_w) + (new_u / u_norm.clamp(min=1e-12)) * u_w
                new_dom_u.div_(new_dom_u.norm().clamp(min=1e-12))
                new_dom_v = dom_v * (1.0 - v_w) + (new_v_vec / v_norm.clamp(min=1e-12)) * v_w
                new_dom_v.div_(new_dom_v.norm().clamp(min=1e-12))

                hu, bu = self._householder_vec(new_dom_u)
                hv, bv = self._householder_vec(new_dom_v)
                hu_scaled = hu * bu
                hv_scaled = hv * bv

                BM, BN = 32, 128
                grid_2d = (triton.cdiv(rows, BM), triton.cdiv(cols, BN))

                # Forward left HH fused with 1/grad_rms scaling
                proj_col = torch.mv(mat.t(), hu)
                _am5_scale_left_hh_kernel[grid_2d](
                    mat, hu_scaled, proj_col, stats, rows, cols, float(numel), BM, BN
                )

                # Forward right HH fused with row/col squared-sum reductions
                proj_row = torch.mv(mat, hv)
                row_sq = torch.zeros(rows, dtype=torch.float32, device=dev)
                col_sq = torch.zeros(cols, dtype=torch.float32, device=dev)
                _am5_right_hh_and_sq_kernel[grid_2d](
                    mat, proj_row, hv_scaled, row_sq, col_sq, rows, cols, BM, BN
                )

                row_sq.div_(cols).add_(eps)
                col_sq.div_(rows).add_(eps)
                new_row = state["exp_avg_sq_row"].mul(beta2).add_(row_sq, alpha=1.0 - beta2)
                new_col = state["exp_avg_sq_col"].mul(beta2).add_(col_sq, alpha=1.0 - beta2)
                r = (new_row / new_row.mean(dim=-1, keepdim=True)).rsqrt_()
                c = new_col.rsqrt()

                # Adafactor scaling fused with backward left-HH projection
                proj_col2 = torch.zeros(cols, dtype=torch.float32, device=dev)
                _am5_adafactor_and_proj_col_kernel[grid_2d](
                    mat, r, c, hu, proj_col2, rows, cols, BM, BN
                )

                # Backward left HH fused with backward right-HH projection
                proj_row2 = torch.zeros(rows, dtype=torch.float32, device=dev)
                _am5_left_hh_and_proj_row_kernel[grid_2d](
                    mat, hu_scaled, proj_col2, hv, proj_row2, rows, cols, BM, BN
                )

                # Backward right HH fused with update squared-norm reduction (and the sign mask)
                u_sq = torch.zeros(1, dtype=torch.float32, device=dev)
                counts = torch.zeros(2, dtype=torch.float32, device=dev) if sign_mask else u_sq
                _am5_right_hh_and_u_sq_kernel[grid_2d](
                    mat, proj_row2, hv_scaled, u_sq, raw_grad, counts, rows, cols, BM, BN,
                    SIGN_MASK=sign_mask,
                )
                if sign_mask:
                    masked = counts
            else:
                grad_rms = (grad_sq_sum / float(numel)).sqrt()
                work.div_(grad_rms.clamp(min=1e-30))
                r_sq = (
                    torch.linalg.vector_norm(mat, dim=-1).square_().div_(cols).add_(eps)
                )
                c_sq = (
                    torch.linalg.vector_norm(mat, dim=-2).square_().div_(rows).add_(eps)
                )
                new_row = state["exp_avg_sq_row"].mul(beta2).add_(r_sq, alpha=1.0 - beta2)
                new_col = state["exp_avg_sq_col"].mul(beta2).add_(c_sq, alpha=1.0 - beta2)
                r = (new_row / new_row.mean(dim=-1, keepdim=True)).rsqrt_().unsqueeze(-1)
                c = new_col.rsqrt().unsqueeze(-2)
                mat.mul_(r).mul_(c)
                if sign_mask:
                    masked = self._apply_sign_mask_(work, raw_grad)
                u_sq = (work * work).sum().view(1)
        else:
            grad_rms = (grad_sq_sum / float(numel)).sqrt()
            work.div_(grad_rms.clamp(min=1e-30))
            new_v = state["exp_avg_sq"].mul(beta2).addcmul_(work, work, value=1.0 - beta2)
            work.mul_(new_v.add(eps).rsqrt_())
            if sign_mask:
                masked = self._apply_sign_mask_(work, raw_grad)
            u_sq = (work * work).sum().view(1)

        dtype_code = (
            0
            if p.dtype == torch.float32
            else (1 if p.dtype == torch.bfloat16 else 2)
        )
        rem = self._get_kahan_rem(p, state)
        kahan_bits = self.kahan_bits if rem is not None else 0
        wd = float(group["weight_decay"])
        max_abs_i32 = torch.zeros(1, dtype=torch.int32, device=dev)
        gain_mode = 0
        if gain is not None:
            gain = gain.detach().to(dev, torch.float32)
            if gain.numel() == 1:
                gain_mode, gain = 1, gain.reshape(())
            elif gain.shape == p.shape:
                gain_mode, gain = 2, gain.contiguous()
            else:
                gain_mode, gain = 2, gain.expand(p.shape).contiguous()
        gains = dict(gain_ptr=gain, update_gain=float(update_gain) if update_gain is not None else 1.0,
                     GAIN_MODE=gain_mode, HAS_UG=update_gain is not None, USE_MOMENTUM=self.use_momentum)
        hist_c, hist_inv = self._history_scale(self._history_age(state)) if self.history > 0.0 else (0.0, 0.0)
        hist_sum = None
        if hist_c > 0.0:
            hist_sum = torch.zeros(1, dtype=torch.float32, device=dev)
            gains.update(hist_sum_ptr=hist_sum, hist_c=hist_c, hist_inv=hist_inv, HIST=True)
        if kahan_bits == 4:
            _am5_weight_and_move_k4_kernel[grid_1d](
                p,
                rem,
                work,
                state["recent_move"],
                state["move_scale"],
                state["lr"],
                stats,
                u_sq,
                max_abs_i32,
                wd,
                self.move_decay,
                self._next_seed(),
                numel,
                float(numel),
                HAS_WD=(wd != 0.0),
                HALF_BLOCK=BLOCK_1D // 2,
                **gains,
            )
        else:
            rem_ptr = rem if rem is not None else state["recent_move"]
            _am5_weight_and_move_kernel[grid_1d](
                p,
                rem_ptr,
                work,
                state["recent_move"],
                state["move_scale"],
                state["lr"],
                stats,
                u_sq,
                max_abs_i32,
                wd,
                self.move_decay,
                self._next_seed(),
                numel,
                float(numel),
                HAS_WD=(wd != 0.0),
                DTYPE_CODE=dtype_code,
                KAHAN_BITS=kahan_bits,
                BLOCK=BLOCK_1D,
                **gains,
            )
        _am5_quantize_move_sr_kernel[grid_1d](
            work,
            state["recent_move"],
            max_abs_i32,
            state["move_scale"],
            self._next_seed(),
            numel,
            BLOCK=BLOCK_1D,
        )

        # Commit staged optimizer state and group stats only after all Triton kernels succeed
        if new_dom_u is not None:
            state["dom_u"].copy_(new_dom_u)
            state["dom_v"].copy_(new_dom_v)
        if new_row is not None:
            state["exp_avg_sq_row"].copy_(new_row)
            state["exp_avg_sq_col"].copy_(new_col)
        if new_v is not None:
            state["exp_avg_sq"].copy_(new_v)
        if compute_dot:
            self._accum_group_stats(
                gi, stats[1].clone(), grad_sq_sum.clone(), stats[2] * has_grad
            )
        if sign_mask:
            self._note_sign_mask(masked[0], masked[1])
        if hist_sum is not None:
            self._note_history(hist_sum[0], numel)

        self._advance(state)
        p.grad = None

    @torch.no_grad()
    def _update_param(self, p: torch.Tensor, group: dict) -> None:
        if p.grad is None:
            return
        state = self.state[p]
        if len(state) == 0:
            self._init_state(p, group)

        if p.grad.is_sparse:
            raise RuntimeError("Automagic5 does not support sparse gradients.")

        pi = self._param_pool_index.get(p)
        # A subclass's gains (Keel 5): None unless set
        gain = self._element_gain(p)
        update_gain = self.update_gain

        sign_mask = self._sign_mask(p)

        if (
            self.use_triton
            and _kernel_device(p)
            and p.is_contiguous()
            and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and _probe_triton_device(p.device)
        ):
            try:
                self._update_param_triton(p, state, group, pi, gain, update_gain, sign_mask)
                return
            except Exception as e:
                log.warning(
                    f"Automagic5: Triton kernel failed ({type(e).__name__}: {e}); "
                    "falling back to unfused PyTorch."
                )
                self.use_triton = False
                _TRITON_DEVICE_OK[p.device] = False

        grad = p.grad
        if grad.dtype != torch.float32:
            grad = grad.to(torch.float32, memory_format=torch.contiguous_format)
        else:
            grad = grad.contiguous().clone()
        grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

        step = state["step"]
        recent_move = state["recent_move"].to(torch.float32).mul_(state["move_scale"])
        grad_sq_sum = (grad * grad).sum()
        has_grad = (grad_sq_sum > 0.0).to(torch.float32)

        # Accumulate pooled raw_grad . recent_move cosine terms before updating recent_move
        if step >= 1 and pi is not None:
            dot = (grad * recent_move).sum()
            m_sq = (recent_move * recent_move).sum() * has_grad
            self._accum_group_stats(pi, dot, grad_sq_sum.clone(), m_sq)

        beta2 = group["beta2"]
        eps = group["eps"]
        grad_rms = (grad_sq_sum / grad.numel()).sqrt()
        grad.div_(grad_rms.clamp(min=1e-30))

        if p.dim() >= 2:
            rows = p.shape[0]
            cols = p.numel() // rows
            mat = grad.view(rows, cols)
            has_rot = rows >= 2 and cols >= 2
            if has_rot:
                dom_u = state["dom_u"]
                dom_v = state["dom_v"]
                new_u = torch.mv(mat, dom_v)
                new_v = torch.mv(mat.t(), dom_u)
                new_u.mul_(torch.where(torch.dot(new_u, dom_u) >= 0.0, 1.0, -1.0))
                new_v.mul_(torch.where(torch.dot(new_v, dom_v) >= 0.0, 1.0, -1.0))
                u_norm = new_u.norm()
                v_norm = new_v.norm()
                dir_alpha = 1.0 - self.dir_decay  # (step 0 too: the module docstring says why)
                u_w = dir_alpha * (u_norm > 1e-12).to(torch.float32)
                v_w = dir_alpha * (v_norm > 1e-12).to(torch.float32)
                # (RulzTrainer: u_w and v_w multiply, as in the fused path; upstream's alpha=u_w read each 0-dim
                # tensor back to the host, two GPU syncs per matrix per step)
                dom_u.mul_(1.0 - u_w).add_(new_u.div_(u_norm.clamp(min=1e-12)).mul_(u_w))
                dom_u.div_(dom_u.norm().clamp(min=1e-12))
                dom_v.mul_(1.0 - v_w).add_(new_v.div_(v_norm.clamp(min=1e-12)).mul_(v_w))
                dom_v.div_(dom_v.norm().clamp(min=1e-12))

                hu, bu = self._householder_vec(dom_u)
                hv, bv = self._householder_vec(dom_v)
                self._reflect_inplace_(mat, hu, bu, hv, bv)

            r_sq = (
                torch.linalg.vector_norm(mat, dim=-1)
                .square_()
                .div_(cols)
                .add_(eps)
            )
            c_sq = (
                torch.linalg.vector_norm(mat, dim=-2)
                .square_()
                .div_(rows)
                .add_(eps)
            )
            row = state["exp_avg_sq_row"].mul_(beta2).add_(r_sq, alpha=1.0 - beta2)
            col = state["exp_avg_sq_col"].mul_(beta2).add_(c_sq, alpha=1.0 - beta2)
            r = (row / row.mean(dim=-1, keepdim=True)).rsqrt_().unsqueeze(-1)
            c = col.rsqrt().unsqueeze(-2)
            mat.mul_(r).mul_(c)

            if has_rot:
                self._reflect_inplace_(mat, hu, bu, hv, bv)
            update = grad
        else:
            v = state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            update = grad.mul_(v.add(eps).rsqrt_())

        if sign_mask:  # (a subclass's cautious mask on the final direction, before the unit-RMS scaling)
            kept_seen = self._apply_sign_mask_(update, p.grad)
            self._note_sign_mask(kept_seen[0], kept_seen[1])

        u_rms = self._rms(update).clamp(min=1e-30)
        update.mul_(has_grad / u_rms)
        if gain is not None:  # before recent_move, so the lr controller sees the gated update
            update.mul_(gain)

        recent_move.mul_(self.move_decay).add_(update, alpha=1.0 - self.move_decay)
        if self.use_momentum:  # step along the average (a copy: the rounding below changes it in place)
            update = recent_move.clone()
        if self.history > 0.0:  # a step size only too: the recent moves and the vote keep the ungated update
            hist_c, hist_inv = self._history_scale(self._history_age(state))
            if hist_c > 0.0:
                gate = recent_move.abs().mul_(hist_inv).clamp_(max=1.0).square_().mul_(hist_c).add_(1.0 - hist_c)
                update.mul_(gate)
                self._note_history(gate.sum(), gate.numel())
        g = self._gen(p.device, step)
        self._quantize_int8_sr_(state["recent_move"], state["move_scale"], recent_move, g)
        if update_gain is not None:  # after recent_move: a step size only, as Automagic 3 applies it after the vote
            update.mul_(update_gain)

        self._advance(state)
        lr_t = state["lr"]
        wd = group["weight_decay"]

        if p.dtype == torch.float32:
            if wd != 0.0:
                update.add_(p, alpha=wd)
            p.addcmul_(update, lr_t, value=-1.0)
        elif p.dtype == torch.bfloat16 and self.kahan_bits > 0:
            rem = self._get_kahan_rem(p, state)
            p_bits = p.to(torch.float32).view(torch.int32)
            # A leftover remainder at a weight of exactly 0 is dropped: a negative one would wrap the bits into a NaN
            # that rounds back to 0 every step
            nz = (p_bits & 0x7FFFFFFF) != 0
            if self.kahan_bits == 16:
                new_p_fp32 = (p_bits + rem.to(torch.int32).mul_(nz)).view(torch.float32)
            elif self.kahan_bits == 8:
                new_p_fp32 = (p_bits + (rem.to(torch.int32) << 8).mul_(nz)).view(torch.float32)
            else:
                packed = rem.to(torch.int32)
                lo = ((packed & 0xF) ^ 8) - 8
                hi = (((packed >> 4) & 0xF) ^ 8) - 8
                rem_flat = torch.stack((lo, hi), dim=-1).reshape(-1)[: p.numel()].view_as(p)
                new_p_fp32 = (p_bits + (rem_flat << 12).mul_(nz)).view(torch.float32)
            if wd != 0.0:
                update.add_(new_p_fp32, alpha=wd)
            new_p_fp32.addcmul_(update, lr_t, value=-1.0)
            bits = new_p_fp32.view(torch.int32)
            if self.kahan_bits == 16:
                bf16_bits = (bits + 0x8000) & (-65536)
                rem.copy_((bits - bf16_bits).to(torch.int16))
            elif self.kahan_bits == 8:
                rnd = torch.randint(
                    0, 256, bits.shape, device=bits.device, dtype=torch.int32, generator=g
                )
                bits_24 = (bits + rnd) & (-256)
                bf16_bits = (bits_24 + 0x8000) & (-65536)
                rem.copy_(((bits_24 - bf16_bits) >> 8).to(torch.int8))
            else:
                rnd = torch.randint(
                    0, 4096, bits.shape, device=bits.device, dtype=torch.int32, generator=g
                )
                bits_20 = (bits + rnd) & (-4096)
                bf16_bits = (bits_20 + 0x8000) & (-65536)
                rem_i4 = ((bits_20 - bf16_bits) >> 12).reshape(-1) & 0xF
                if rem_i4.numel() & 1:
                    rem_i4 = torch.cat((rem_i4, rem_i4.new_zeros(1)))
                rem.copy_((rem_i4[0::2] | (rem_i4[1::2] << 4)).to(torch.uint8))
            p.copy_(bf16_bits.view(torch.float32).to(torch.bfloat16))
        else:
            new_p_fp32 = p.to(torch.float32)
            if wd != 0.0:
                update.add_(new_p_fp32, alpha=wd)
            new_p_fp32.addcmul_(update, lr_t, value=-1.0)
            self._sr_copy_(p, new_p_fp32, g)

        p.grad = None

    # ---------------------------------------------------- batched step (RulzTrainer)
    # (Automagic 3's step does the grouping and the chunking: BATCH_MAX_NUMEL, BATCH_CHUNK_NUMEL)

    def _batchable(self, p: torch.Tensor) -> bool:
        # (4-bit Kahan remainders are packed per tensor)
        return super()._batchable(p) and not (p.dtype == torch.bfloat16 and self.kahan_bits == 4)

    def _batch_key(self, p: torch.Tensor, group: dict):
        """The key a tensor batches under: its shape, dtype, group and device, whether the vote runs for it this
        step, and whether a subclass masks its final direction."""
        pi = self._param_pool_index.get(p)
        return (id(group), tuple(p.shape), p.dtype, p.device, self.state[p]["step"] >= 1 and pi is not None,
                self._sign_mask(p))

    def _pool_index_tensor(self, ps: list, device) -> tuple:
        """(the pools of ps in order of first appearance, each tensor's place among them on `device`), cached."""
        key = (tuple(id(p) for p in ps), device)
        hit = self._pool_idx_cache.get(key)
        if hit is None:
            order, local = [], []
            for p in ps:
                pi = self._param_pool_index[p]
                if pi not in order:
                    order.append(pi)
                local.append(order.index(pi))
            hit = (order, torch.tensor(local, dtype=torch.long, device=device))
            self._pool_idx_cache[key] = hit
        return hit

    def _accum_group_sums(self, gi: int, dot: torch.Tensor, bound: torch.Tensor) -> None:
        """_accum_group_stats for sums already taken over several tensors (each tensor's own bound summed)."""
        if self._group_dot[gi] is None:
            self._group_dot[gi] = dot
            self._group_denom[gi] = bound
        else:
            dev = self._group_dot[gi].device
            self._group_dot[gi].add_(dot if dot.device == dev else dot.to(dev))
            self._group_denom[gi].add_(bound if bound.device == dev else bound.to(dev))

    @torch.no_grad()
    def _update_batch(self, ps: list, group: dict, key) -> None:
        """_update_param's unfused step for tensors of one shape, dtype, device and group, stacked: the same maths
        per tensor (each tensor's own norms, directions, factored moments, int8 scale and lr), with every operation
        run once for the batch. Results go back with torch._foreach_copy_."""
        compute_dot, sign_mask = key[4], key[5]
        n = len(ps)
        p0 = ps[0]
        dev, dtype = p0.device, p0.dtype
        states = [self.state[p] for p in ps]
        dims = tuple(range(1, p0.dim() + 1))
        bshape = (n,) + (1,) * p0.dim()
        numel = p0.numel()
        step = states[0]["step"]

        gains = [self._element_gain(p) for p in ps]
        update_gain = self.update_gain

        raw = torch.stack([p.grad for p in ps])
        grad = raw.to(torch.float32, copy=sign_mask)  # (raw is the batch's own stack: the mask keeps it)
        grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

        recent_move = torch.stack([st["recent_move"] for st in states]).to(torch.float32)
        recent_move.mul_(torch.stack([st["move_scale"] for st in states]).view(bshape))
        grad_sq_sum = (grad * grad).sum(dims)
        has_grad = (grad_sq_sum > 0.0).to(torch.float32)

        if compute_dot:
            dot = (grad * recent_move).sum(dims)
            m_sq = (recent_move * recent_move).sum(dims).mul_(has_grad)
            bound = (grad_sq_sum * m_sq).sqrt_()
            order, local = self._pool_index_tensor(ps, dev)
            if len(order) == 1:
                self._accum_group_sums(order[0], dot.sum(), bound.sum())
            else:
                sums = torch.zeros(2, len(order), dtype=torch.float32, device=dev)
                sums[0].index_add_(0, local, dot)
                sums[1].index_add_(0, local, bound)
                for j, pi in enumerate(order):
                    self._accum_group_sums(pi, sums[0, j], sums[1, j])

        beta2 = group["beta2"]
        eps = group["eps"]
        grad_rms = (grad_sq_sum / numel).sqrt_()
        grad.div_(grad_rms.clamp(min=1e-30).view(bshape))

        if p0.dim() >= 2:
            rows = p0.shape[0]
            cols = numel // rows
            mat = grad.view(n, rows, cols)
            has_rot = rows >= 2 and cols >= 2
            if has_rot:
                dom_u = torch.stack([st["dom_u"] for st in states])
                dom_v = torch.stack([st["dom_v"] for st in states])
                new_u = torch.bmm(mat, dom_v.unsqueeze(-1)).squeeze(-1)
                new_v = torch.bmm(mat.transpose(1, 2), dom_u.unsqueeze(-1)).squeeze(-1)
                new_u.mul_(torch.where((new_u * dom_u).sum(-1, keepdim=True) >= 0.0, 1.0, -1.0))
                new_v.mul_(torch.where((new_v * dom_v).sum(-1, keepdim=True) >= 0.0, 1.0, -1.0))
                u_norm = new_u.norm(dim=-1, keepdim=True)
                v_norm = new_v.norm(dim=-1, keepdim=True)
                dir_alpha = 1.0 - self.dir_decay
                u_w = (u_norm > 1e-12).to(torch.float32).mul_(dir_alpha)
                v_w = (v_norm > 1e-12).to(torch.float32).mul_(dir_alpha)
                dom_u.mul_(1.0 - u_w).add_(new_u.div_(u_norm.clamp(min=1e-12)).mul_(u_w))
                dom_u.div_(dom_u.norm(dim=-1, keepdim=True).clamp(min=1e-12))
                dom_v.mul_(1.0 - v_w).add_(new_v.div_(v_norm.clamp(min=1e-12)).mul_(v_w))
                dom_v.div_(dom_v.norm(dim=-1, keepdim=True).clamp(min=1e-12))

                hu, bu = self._householder_batch(dom_u)
                hv, bv = self._householder_batch(dom_v)
                self._reflect_batch_(mat, hu, bu, hv, bv)

            r_sq = torch.linalg.vector_norm(mat, dim=-1).square_().div_(cols).add_(eps)
            c_sq = torch.linalg.vector_norm(mat, dim=-2).square_().div_(rows).add_(eps)
            row = torch.stack([st["exp_avg_sq_row"] for st in states]).mul_(beta2).add_(r_sq, alpha=1.0 - beta2)
            col = torch.stack([st["exp_avg_sq_col"] for st in states]).mul_(beta2).add_(c_sq, alpha=1.0 - beta2)
            r = (row / row.mean(dim=-1, keepdim=True)).rsqrt_().unsqueeze(-1)
            c = col.rsqrt().unsqueeze(-2)
            mat.mul_(r).mul_(c)

            if has_rot:
                self._reflect_batch_(mat, hu, bu, hv, bv)
            update = grad
        else:
            v = torch.stack([st["exp_avg_sq"] for st in states]).mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            update = grad.mul_(v.add(eps).rsqrt_())

        if sign_mask:  # (a subclass's cautious mask on the final direction, before the unit-RMS scaling)
            kept_seen = self._apply_sign_mask_(update, raw)
            self._note_sign_mask(kept_seen[0], kept_seen[1])

        u_rms = update.norm(2, dim=dims).div_(numel ** 0.5).clamp_(min=1e-30)
        update.mul_((has_grad / u_rms).view(bshape))
        if any(g is not None for g in gains):  # before recent_move, so the lr controller sees the gated update
            one = torch.ones((), dtype=torch.float32, device=dev)
            update.mul_(torch.stack([(g if g is not None else one).to(dev, torch.float32).expand(p0.shape)
                                     for g in gains]))

        recent_move.mul_(self.move_decay).add_(update, alpha=1.0 - self.move_decay)
        if self.use_momentum:  # step along the average (a copy: the rounding below changes it in place)
            update = recent_move.clone()
        gate = None
        if self.history > 0.0:  # (each tensor's own warm-up and noise level; one pair of numbers when they agree)
            scales = [self._history_scale(self._history_age(st)) for st in states]
            on = [c > 0.0 for c, _ in scales]
            if any(on):
                hist_c, hist_inv = scales[0]
                if any(x != scales[0] for x in scales):
                    both = torch.tensor(scales, dtype=torch.float32, device=dev)
                    hist_c, hist_inv = both[:, 0].view(bshape), both[:, 1].view(bshape)
                gate = recent_move.abs().mul_(hist_inv).clamp_(max=1.0).square_().mul_(hist_c).add_(1.0 - hist_c)
                warming = numel * (n - sum(on))  # (their gate is 1: not part of the logged mean)
                self._note_history(gate.sum() - warming, gate.numel() - warming)
        g = self._gen(dev, step)
        scale = recent_move.abs().amax(dim=dims).clamp_(min=1e-12).div_(127.0)
        noise = torch.rand(recent_move.shape, device=dev, dtype=torch.float32, generator=g)
        recent_move.div_(scale.view(bshape)).add_(noise).floor_().clamp_(-127.0, 127.0)
        if gate is not None:  # a step size only: the recent moves and the vote keep the ungated update
            update.mul_(gate)
            del gate
        if update_gain is not None:  # after recent_move: a step size only, as Automagic 3 applies it after the vote
            update.mul_(update_gain)

        lr_t = torch.stack([st["lr"] for st in states]).view(bshape)
        wd = group["weight_decay"]
        pw = torch.stack(ps)
        rems = None
        if dtype == torch.float32:
            if wd != 0.0:
                update.add_(pw, alpha=wd)
            new_p = pw.addcmul_(update, lr_t, value=-1.0)
        elif dtype == torch.bfloat16 and self.kahan_bits > 0:
            rems = [self._get_kahan_rem(p, st) for p, st in zip(ps, states)]
            rem = torch.stack(rems)
            p_bits = pw.to(torch.float32).view(torch.int32)
            nz = (p_bits & 0x7FFFFFFF) != 0  # (as in _update_param: no remainder on a weight of exactly 0)
            if self.kahan_bits == 16:
                new_p_fp32 = (p_bits + rem.to(torch.int32).mul_(nz)).view(torch.float32)
            else:
                new_p_fp32 = (p_bits + (rem.to(torch.int32) << 8).mul_(nz)).view(torch.float32)
            if wd != 0.0:
                update.add_(new_p_fp32, alpha=wd)
            new_p_fp32.addcmul_(update, lr_t, value=-1.0)
            bits = new_p_fp32.view(torch.int32)
            if self.kahan_bits == 16:
                bf16_bits = (bits + 0x8000) & (-65536)
                rem = (bits - bf16_bits).to(torch.int16)
            else:
                rnd = torch.randint(0, 256, bits.shape, device=dev, dtype=torch.int32, generator=g)
                bits_24 = (bits + rnd) & (-256)
                bf16_bits = (bits_24 + 0x8000) & (-65536)
                rem = ((bits_24 - bf16_bits) >> 8).to(torch.int8)
            new_p = bf16_bits.view(torch.float32).to(torch.bfloat16)
        else:
            new_p_fp32 = pw.to(torch.float32)
            if wd != 0.0:
                update.add_(new_p_fp32, alpha=wd)
            new_p_fp32.addcmul_(update, lr_t, value=-1.0)
            new_p = torch.empty_like(pw)
            self._sr_copy_(new_p, new_p_fp32, g)

        torch._foreach_copy_(ps, list(new_p.unbind(0)))
        torch._foreach_copy_([st["recent_move"] for st in states], list(recent_move.to(torch.int8).unbind(0)))
        torch._foreach_copy_([st["move_scale"] for st in states], list(scale.unbind(0)))
        if rems is not None:
            torch._foreach_copy_(rems, list(rem.unbind(0)))
        if p0.dim() >= 2:
            torch._foreach_copy_([st["exp_avg_sq_row"] for st in states], list(row.unbind(0)))
            torch._foreach_copy_([st["exp_avg_sq_col"] for st in states], list(col.unbind(0)))
            if has_rot:
                torch._foreach_copy_([st["dom_u"] for st in states], list(dom_u.unbind(0)))
                torch._foreach_copy_([st["dom_v"] for st in states], list(dom_v.unbind(0)))
        else:
            torch._foreach_copy_([st["exp_avg_sq"] for st in states], list(v.unbind(0)))
        for p, st in zip(ps, states):
            self._advance(st)
            p.grad = None

    @staticmethod
    def _householder_batch(target_dir: torch.Tensor):
        """_householder_vec for a batch of directions (one per row): (h, beta) with beta shaped (n, 1)."""
        h = target_dir.clone()
        h0 = h[:, 0]
        h[:, 0] = h0 + torch.where(h0 >= 0.0, 1.0, -1.0)
        beta = 2.0 / (h * h).sum(-1, keepdim=True).clamp(min=1e-30)
        return h, beta

    @staticmethod
    def _reflect_batch_(mat, hu, bu, hv, bv) -> None:
        """_reflect_inplace_ for a batch of matrices (n, rows, cols)."""
        proj_col = torch.bmm(mat.transpose(1, 2), hu.unsqueeze(-1))  # (n, cols, 1)
        mat.baddbmm_((hu * (-bu)).unsqueeze(-1), proj_col.transpose(1, 2))
        proj_row = torch.bmm(mat, hv.unsqueeze(-1))  # (n, rows, 1)
        mat.baddbmm_(proj_row, (hv * (-bv)).unsqueeze(1))

    # ----------------------------------------------------------- optimizer API

    @torch.no_grad()
    def unify_pool_lrs(self) -> None:
        """Give every vote pool one rate again, the median of its tensors' (RulzTrainer): a relay race hands over another
        optimizer's state tensor by tensor, and that one's pools may be split differently (automagic_depth_rates)."""
        for _, pool_params, _, _ in self._pools:
            lrs = [st["lr"] for p in pool_params if (st := self.state.get(p)) and "lr" in st]
            if lrs:
                med = torch.stack([t.to(lrs[0].device) for t in lrs]).median()
                for t in lrs:
                    t.copy_(med)

    def _apply_group_votes(self) -> None:
        for pi, (group, pool_params, _, _) in enumerate(self._pools):
            dot = self._group_dot[pi]
            if dot is None:
                continue
            denom = self._group_denom[pi].clamp(min=1e-30)
            obs = dot / denom
            if self._group_sig_mean[pi] is None:
                self._group_sig_mean[pi] = obs.clone()
                self._group_sig_sq[pi] = (obs * obs).clone()
            else:
                self._group_sig_mean[pi].mul_(self.snr_decay).add_(
                    obs, alpha=1.0 - self.snr_decay
                )
                self._group_sig_sq[pi].mul_(self.snr_decay).add_(
                    obs * obs, alpha=1.0 - self.snr_decay
                )
            snr = self._group_sig_mean[pi] / self._group_sig_sq[pi].sqrt().clamp(
                min=1e-30
            )
            factor = torch.exp(snr * self.lr_rate)
            by_dev: dict = {}  # (RulzTrainer: each device's lrs in three foreach launches, not two per tensor)
            for p in pool_params:
                st = self.state.get(p)
                if st is not None and "lr" in st:
                    by_dev.setdefault(st["lr"].device, []).append(st["lr"])
            for dev, lrs in by_dev.items():
                f = factor if factor.device == dev else factor.to(dev)
                torch._foreach_mul_(lrs, f)
                torch._foreach_clamp_min_(lrs, group["min_lr"])
                torch._foreach_clamp_max_(lrs, group["max_lr"])
            self._group_dot[pi] = None
            self._group_denom[pi] = None

    def _pool_lrs(self) -> list:
        """Every vote pool's lr, in one read per device."""
        out = [float(group["lr"]) for group, _, _, _ in self._pools]
        by_dev: dict = {}
        for pi, (_, pool_params, _, _) in enumerate(self._pools):
            for p in pool_params:
                st = self.state.get(p)
                if st is not None and "lr" in st:
                    by_dev.setdefault(st["lr"].device, []).append((pi, st["lr"]))
                    break
        for found in by_dev.values():
            for (pi, _), v in zip(found, torch.stack([t for _, t in found]).tolist()):
                out[pi] = v
        return out

    def get_learning_rates(self) -> list:
        by_group = {id(g): [0.0, 0] for g in self.param_groups}
        for (group, _, _, n), lr in zip(self._pools, self._pool_lrs()):
            acc = by_group.get(id(group))
            if acc is not None:
                acc[0] += lr * n
                acc[1] += n
        return [
            by_group[id(g)][0] / by_group[id(g)][1]
            if by_group[id(g)][1] > 0
            else float(g["lr"])
            for g in self.param_groups
        ]

    def get_avg_learning_rate(self) -> float:
        weighted, total = 0.0, 0
        for (_, _, _, n), lr in zip(self._pools, self._pool_lrs()):
            weighted += lr * n
            total += n
        if total > 0:
            return weighted / total
        lrs = [float(g["lr"]) for g in self.param_groups]
        return sum(lrs) / len(lrs) if lrs else float(self.defaults["lr"])

    def pool_rates(self) -> list:
        """RulzTrainer: one {"label", "lr", "share", "group"} per vote pool, in order: where in its param group the pool
        sits ("layers 0-88%", by the count of the group's matrices), its lr, its share of the trained weights and its
        param group's index. A group with one pool is named by the group alone."""
        total = max(1, sum(n for _, _, _, n in self._pools))
        index = {id(g): gi for gi, g in enumerate(self.param_groups)}
        pools_of: dict = {}
        mats: dict = {}
        for group, params, role, _ in self._pools:
            pools_of[id(group)] = pools_of.get(id(group), 0) + 1
            if role != "1d":
                mats[id(group)] = mats.get(id(group), 0) + len(params)
        out, seen = [], {}
        for (group, params, role, n), lr in zip(self._pools, self._pool_lrs()):
            gid = id(group)
            lo = seen.get(gid, 0)
            if pools_of[gid] == 1:
                part = ""
            elif role == "1d":
                part = "vectors"
            else:
                hi = seen[gid] = lo + len(params)
                m = mats[gid]
                part = (f"tensor {hi} of {m}" if role == "heads"
                        else f"{'layers' if self.depth_ordered else 'tensors'} {100 * lo / m:.0f}-{100 * hi / m:.0f}%")
            out.append({"label": self._rate_label(index[gid], part), "lr": lr, "share": n / total, "group": index[gid]})
        return out

    def get_additional_logs(self) -> dict:
        if len(self._pools) <= 1:
            return {}
        by_role = {}
        for (_, _, role, n), lr in zip(self._pools, self._pool_lrs()):
            acc = by_role.setdefault(role, [0.0, 0])
            acc[0] += lr * n
            acc[1] += n
        return {
            f"lr/{role}": weighted / total
            for role, (weighted, total) in by_role.items()
            if total > 0
        }

    def state_dict(self):
        sd = super().state_dict()
        # Omit transient bf16 Kahan remainder without mutating live self.state
        sd["state"] = {
            k: {sk: sv for sk, sv in v.items() if sk != "kahan_rem"}
            if isinstance(v, dict)
            else v
            for k, v in sd["state"].items()
        }
        return sd

    def load_state_dict(self, state_dict):
        # Capture exact fp32 scalars before base load_state_dict casts fp state to param.dtype
        saved_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        param_saved_state = {}
        for sg, g in zip(saved_groups, self.param_groups):
            for old_id, p in zip(sg.get("params", ()), g["params"]):
                if old_id in saved_state:
                    param_saved_state[p] = saved_state[old_id]

        # Call base Optimizer directly so Automagic3 does not allocate unused sign_history
        torch.optim.Optimizer.load_state_dict(self, state_dict)
        for group in self.param_groups:
            for k, v in self.defaults.items():
                group[k] = v
        self._rebuild_group_index()

        # Sync each vote pool to the geometric median of its saved LRs
        pool_med = {}
        for pi, (group, pool_params, _, _) in enumerate(self._pools):
            lrs = []
            for p in pool_params:
                orig = param_saved_state.get(p)
                lr_src = orig.get("lr") if isinstance(orig, dict) else None
                if not isinstance(lr_src, torch.Tensor):
                    st = self.state.get(p)
                    lr_src = st.get("lr") if st is not None else None
                if isinstance(lr_src, torch.Tensor):
                    lrs.append(lr_src)
            if lrs:
                dev = lrs[0].device
                spread = torch.stack([t.to(torch.float32).to(dev) for t in lrs])
                lo, hi = float(spread.min()), float(spread.max())
                if hi > lo * 1.001:  # (saved with separate rates by depth, or by Automagic 4: they become one)
                    log.info("Automagic 5: the saved learning rates of %d tensors (%.2e to %.2e) go on as one, their "
                             "median; automagic_depth_rates keeps early and late layers apart", len(lrs), lo, hi)
                pool_med[pi] = (
                    torch.stack([t.to(torch.float32).to(dev) for t in lrs])
                    .log_()
                    .median()
                    .exp_()
                    .clamp_(min=group["min_lr"], max=group["max_lr"])  # (RulzTrainer: a lowered max_lr at once)
                )

        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                orig = param_saved_state.get(p) or {}
                # Drop legacy v3/v4 keys and transient Kahan remainder on resume
                for old_key in ("sign_history", "hist_idx", "hist_fill", "sens_ref", "kahan_rem"):
                    st.pop(old_key, None)

                med = pool_med.get(self._param_pool_index.get(p))
                if isinstance(st.get("lr"), torch.Tensor):
                    st["lr"] = st["lr"].to(torch.float32)
                    if med is not None:
                        st["lr"].copy_(med.to(st["lr"].device))
                else:
                    st["lr"] = torch.tensor(
                        min(max(float(group["lr"]), group["min_lr"]), group["max_lr"]),
                        dtype=torch.float32,
                        device=p.device,
                    )
                if not isinstance(st.get("step"), int):
                    st["step"] = 0

                # Restore fp32 / int8 dtypes (preserving fp32 move_scale from saved_state)
                rm = st.get("recent_move")
                ms = orig.get("move_scale", st.get("move_scale"))
                if (
                    isinstance(rm, torch.Tensor)
                    and rm.shape == p.shape
                    and isinstance(ms, torch.Tensor)
                ):
                    st["recent_move"] = rm.to(torch.int8)
                    st["move_scale"] = ms.to(
                        device=p.device, dtype=torch.float32
                    ).clone()
                else:
                    st["recent_move"] = torch.zeros(
                        p.shape, dtype=torch.int8, device=p.device
                    )
                    st["move_scale"] = torch.tensor(
                        1.0, dtype=torch.float32, device=p.device
                    )
                    st["move_age"] = 0.0  # (RulzTrainer: empty moves behind a step count that is not 0)

                if p.dim() >= 2:
                    rows = p.shape[0]
                    cols = p.numel() // rows
                    er = st.get("exp_avg_sq_row")
                    ec = st.get("exp_avg_sq_col")
                    st["exp_avg_sq_row"] = (
                        er.to(torch.float32)
                        if isinstance(er, torch.Tensor) and er.shape == (rows,)
                        else torch.zeros(rows, dtype=torch.float32, device=p.device)
                    )
                    st["exp_avg_sq_col"] = (
                        ec.to(torch.float32)
                        if isinstance(ec, torch.Tensor) and ec.shape == (cols,)
                        else torch.zeros(cols, dtype=torch.float32, device=p.device)
                    )
                    if rows >= 2 and cols >= 2:
                        du = st.get("dom_u")
                        dv = st.get("dom_v")
                        if (
                            isinstance(du, torch.Tensor)
                            and du.shape == (rows,)
                            and isinstance(dv, torch.Tensor)
                            and dv.shape == (cols,)
                        ):
                            st["dom_u"] = du.to(torch.float32)
                            st["dom_v"] = dv.to(torch.float32)
                        else:
                            u = torch.zeros(rows, dtype=torch.float32, device=p.device)
                            u[0] = 1.0
                            v = torch.zeros(cols, dtype=torch.float32, device=p.device)
                            v[0] = 1.0
                            st["dom_u"] = u
                            st["dom_v"] = v
                else:
                    ea = st.get("exp_avg_sq")
                    st["exp_avg_sq"] = (
                        ea.to(torch.float32)
                        if isinstance(ea, torch.Tensor) and ea.shape == p.shape
                        else torch.zeros(p.shape, dtype=torch.float32, device=p.device)
                    )
        self._rebuild_group_index()
