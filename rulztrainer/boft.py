"""BOFT (network_type "boft"): butterfly orthogonal fine-tuning, as ComfyUI's LyCORIS BOFT weight adapter reads it
(comfy/weight_adapter/boft.py, `calculate_weight`; Liu et al., "Parameter-Efficient Orthogonal Finetuning via
Butterfly Factorization", ICLR 2024; LyCORIS' ButterflyOFTModule, HF PEFT's BOFT).

Like OFT it rotates a layer's output channels instead of adding to the weight, but in `m` stages. The tensor is
oft_blocks [m, n, b, b]: m butterfly stages of n blocks of size b, n * b = out_features. Stage i is a block-diagonal
rotation of the channels after a perfect-shuffle permutation P_i, so each stage mixes channels across twice the span
of the one before and the product of the m stages reaches channels 2**(m - 1) blocks apart that one OFT layer
cannot. Per stage Q = blocks - blocks^T (skew-symmetric) and R = (I + Q)(I - Q)^-1 (Cayley, orthogonal); the cap
(COFT, the file's .alpha when > 0) is on the Frobenius norm of the whole Q tensor (all stages and blocks together).
Stage i = 0 .. m - 1 is applied in order, stage 0 first, to the channels viewed (-1, 2, k) with k = 2**i * b / 2,
swapped to (-1, k, 2), cut into n rows of b: out_i = R[i, blk] @ v_blk; the permutation is then undone. ComfyUI's
boft.py applies R (OFT's oft.py applies R^T). The strength s blends each stage on its own: R_i -> s R_i + (1 - s) I.
The bias is not rotated by the merge (ComfyUI's normal loader patches the weight only; its bypass loader, which
rotates the bias too, differs there and only there).

`boft_merged_weight` reproduces boft.py's calculate_weight on a weight, the reference the tests check the training
forward against. This module imports nothing of lora.py (lora.py imports it).
"""
from __future__ import annotations

import torch

DEFAULT_STAGES = 2


def boft_shape(out_features: int, block: int, stages: int = DEFAULT_STAGES) -> tuple[int, int, int]:
    """(m, n, b) of a BOFT layer: m stages of n blocks of size b with n * b = out_features. b is the largest EVEN
    divisor of out_features that is <= block and leaves n divisible by 2**(m - 1) (stage i pairs blocks 2**i apart);
    m starts at `stages` and is lowered until such a b exists. An odd out_features has no even divisor (ValueError)."""
    out_features, block, stages = int(out_features), int(block), max(1, int(stages))
    for m in range(stages, 0, -1):
        need = 2 ** (m - 1)
        for b in range(min(block, out_features), 1, -1):
            if b % 2 == 0 and out_features % b == 0 and (out_features // b) % need == 0:
                return m, out_features // b, b
    raise ValueError(f"BOFT needs an even number of output channels (a block size of 2 or more that divides it), "
                     f"got {out_features}")


def boft_rotation(blocks: torch.Tensor, constraint: float = 0.0) -> torch.Tensor:
    """The orthogonal blocks R [m, n, b, b] (fp32) from oft_blocks [m, n, b, b], as boft.py computes them:
    Q = blocks - blocks^T, its Frobenius norm over the whole tensor capped at `constraint` when that is > 0,
    R = (I + Q)(I - Q)^-1."""
    q = blocks.float() - blocks.float().transpose(-1, -2)
    if constraint > 0:
        norm = q.norm() + 1e-8
        q = torch.where(norm > constraint, q * (constraint / norm), q)
    eye = torch.eye(q.shape[-1], device=q.device, dtype=q.dtype)
    # (I + Q)(I - Q)^-1 = (I - Q)^-1 (I + Q), the two commute; solve_ex without its host-side error check (I - Q with
    # Q skew-symmetric is never singular), as oft_rotation does
    return torch.linalg.solve_ex(eye - q, eye + q, check_errors=False)[0]


def _stage(z: torch.Tensor, rot: torch.Tensor, k: int) -> torch.Tensor:
    """One stage on the last axis of z [..., out]: P^T R P z, where rot is [n, b, b] (a stage's R, minus I when only
    the change is wanted) and k the stage's span (2**i * b / 2)."""
    n, b = rot.shape[0], rot.shape[1]
    lead = z.shape[:-1]
    t = z.reshape(*lead, -1, 2, k).transpose(-1, -2).reshape(*lead, n, b)
    u = torch.einsum("nij,...nj->...ni", rot, t)
    return u.reshape(*lead, -1, k, 2).transpose(-1, -2).reshape(z.shape)


def boft_delta(yb: torch.Tensor, blocks: torch.Tensor, constraint: float = 0.0, strength: float = 1.0) -> torch.Tensor:
    """The change BOFT makes to a layer's bias-free output yb [..., out]: the rotated output minus yb. Stage i adds
    s * P^T (R_i - I) P z to the running change d, on z = yb + d (so the stages compose in order, each blended with
    the identity by s). The einsums run in yb's dtype, the rotations in fp32."""
    rot = boft_rotation(blocks, constraint)
    eye = torch.eye(rot.shape[-1], device=rot.device, dtype=rot.dtype)
    rot = (rot - eye).to(yb.dtype)
    if strength != 1.0:
        rot = rot * strength
    b = rot.shape[-1]
    d = None
    for i in range(rot.shape[0]):
        z = yb if d is None else yb + d
        step = _stage(z, rot[i], 2 ** i * (b // 2))
        d = step if d is None else d + step
    return d


def boft_merged_weight(weight: torch.Tensor, blocks: torch.Tensor, alpha: float | None = 0.0,
                       strength: float = 1.0) -> torch.Tensor:
    """ComfyUI's boft.py calculate_weight for one layer: the weight [out, ...] with every stage applied to its rows
    (stage 0 first; alpha > 0 caps the whole Q tensor's norm; strength blends each stage with the identity), in fp32
    like the weight adapter, returned as weight + (rotated - weight)."""
    blocks = blocks.float()
    boft_m, _block_num, boft_b = blocks.shape[:3]
    eye = torch.eye(boft_b, dtype=blocks.dtype, device=blocks.device)
    q = blocks - blocks.transpose(-1, -2)
    normed_q = q
    if alpha is not None and alpha > 0:
        q_norm = torch.norm(q) + 1e-8
        if q_norm > alpha:
            normed_q = q * alpha / q_norm
    r = ((eye + normed_q).float() @ (eye - normed_q).float().inverse()).to(weight)
    inp = org = weight
    r_b = boft_b // 2
    for i in range(boft_m):
        bi = r[i]
        g = 2
        k = 2 ** i * r_b
        if strength != 1:
            bi = bi * strength + (1 - strength) * eye.to(weight)
        inp = inp.unflatten(0, (-1, g, k)).transpose(1, 2).flatten(0, 2).unflatten(0, (-1, boft_b))
        inp = torch.einsum("b i j, b j ...-> b i ...", bi, inp)
        inp = inp.flatten(0, 1).unflatten(0, (-1, k, g)).transpose(1, 2).flatten(0, 2)
    return weight + (inp - org)
