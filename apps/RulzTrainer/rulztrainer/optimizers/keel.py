"""Keel: Automagic for character LoRAs (docs/keel-optimizer.md). Milestones 1 to 5 of that design: the LoRA
gauge preconditioner, the cautious mask, the noise-band normalisation, the cross-photo consensus gate, the
probe-gated lookahead and the face-token gain, plus the body share and the magnitude vote of the face-and-body
versions (optimizer: keel5_fb / keel3_fb, the same classes with body_weight and consensus_mode="magnitude"). With
every switch off each is its base exactly (test_keel asserts it bitwise).

The mechanisms live in _KeelMixin; Keel5 (optimizer: keel5 / keel5_fb) is the mixin on Automagic 5 and Keel3
(optimizer: keel3 / keel3_fb) the same mixin on Automagic 3. Everything below applies to both. The first Keel, on
Automagic 4, was removed in RulZ AI Trainer 4.159.0 with Automagic 4 itself (ostris took Automagic 4 out of
ai-toolkit's UI as "not working right"); a saved config naming keel / keel_fb / automagic4 loads as keel5 / keel5_fb
/ automagic5 (TrainConfig.upgrade).

On Automagic 5 two of the mechanisms do less than on Automagic 3. Automagic 5 divides each tensor's gradient by its
own RMS before anything else, so the band normalisation's per-step scale cancels there; what remains is the scale
between the micro-batches of one step that span bands, and the band weights, which act on the step size. And
Automagic 5's step is not sign-preserving (it rotates the gradient's dominant direction before Adafactor's scaling
and back), so since 4.160.0 Keel 5's cautious mask runs twice: on the preconditioned gradient against the raw one,
as on Automagic 3, and again on Automagic 5's final update direction against the step's gradient (before its
unit-RMS scaling, so the kept elements carry the step), which restores the guarantee that no element steps against
its gradient. A lookahead pull also shrinks Automagic 5's recent moves by the pull and drops its bf16 rounding
remainder.

Gauge preconditioner (keel_gauge)
---------------------------------
A LoRA's delta is B A (lora_up [out, r] times lora_down [r, in]), and (B S)(S^-1 A) is the same delta for any
invertible r x r S. Adam-style steps are not invariant to that reparameterisation, so one factor tends to take
most of the update while the other barely moves (LoRA-RITE, ICLR 2025). Riemannian preconditioned LoRA (Zhang &
Pilanci, ICML 2024; the scaled gradient of Tong et al. 2021) restores the invariance with two r x r solves per
layer, before the gradient enters the optimizer's moments:

    g_up   <- g_up   (A A^T + delta I)^-1
    g_down <- (B^T B + delta I)^-1 g_down

The paper reports better quality and stability on a 6-image SD 1.5 fine-tune with AdamW after it, and that equal
rates for both factors then suffice (no LoRA+, which Automagic ignores anyway). delta = keel_gauge_eps times the
larger of the two Grams' mean diagonal: lora_up starts at zero, so its Gram is 0 for a while and the solve for
lora_down would otherwise divide by nothing; with the floor the small factor's preconditioner is about the
identity until that factor has grown, and the proper scaling takes over from there. The solves run on the
accumulated gradient in step(), after the trainer's gradient clipping, so the second moment and the sensitivity
reference see the preconditioned gradient (as the paper's scaled AdamW does).

Cautious mask (keel_cautious)
-----------------------------
Cautious optimizers (Liang et al., ICLR 2026) zero the update where its sign disagrees with the gradient's, so
the step keeps a non-negative inner product with the gradient. Every scaling in Automagic 3's step is positive
(the second-moment normalisation, the trust-region clip), so its update's sign is the
gradient's sign and the mask would never fire on its own; what can flip a sign is the gauge preconditioner,
which mixes the r directions of a factor. The mask is therefore applied to the preconditioned gradient against
the raw one: an element whose preconditioned gradient points the other way is zeroed, which is the mask on the
update too (those elements also leave the second moment, where they would have counted at the raw sign). No
rescale by the surviving share: the normalised step does not depend on the gradient's scale. The share that
survives is logged every 250 steps (cautious_share()); well under 1 means the preconditioner is fighting the
gradient (raise keel_gauge_eps).

The accumulation hook
---------------------
Keel takes every micro-batch's gradient as it lands (a post-accumulate-grad hook on each parameter, armed by
zero_grad() and disarmed by step(), so a backward outside a step, or another optimizer's step on the same
tensors in a race, is left alone): the gradient leaves p.grad for an fp32 sum in p._accum_grad (Automagic 3's
stochastic low-precision sum for a parameter that is not fp32), so the next backward produces the next
micro-batch's gradient on its own and the hook can look at each one: its noise band (below) and its signs (the
consensus gate). gather() writes the sum back to p.grad; the trainer calls it after the step's last backward,
before the replica reduce and gradient clipping, and step() does it itself otherwise. A data-parallel replica's
parameters are not the optimizer's, so its micro-batches never reach the hook: the reduce hands their sum to
take_replica(primary_param, grad), which scales it by the step's band (when the step sits in one band: paired
sigma) and counts it as one vote. A loop that hands the optimizer the step's sum directly (the parallel race's
collect_grads) never fires the hook: the bands then act per step, the gate is 1 (logged once).

Noise-band normalisation (keel_bands, keel_band_weights)
--------------------------------------------------------
Gradient power varies a lot with the noise level sigma (Min-SNR; Addressing Negative Transfer in Diffusion
Models; EDM2's learned per-level weights), and one second moment per weight is set by the loudest band, usually
not the one where the face forms (sigma 0.2 to 0.5 at 1 MP): the quiet bands take small steps. Keel keeps, per
weight tensor and per band of logit(sigma) (keel_bands equal bands over [-4, 4], the ends taking what lies
beyond), a running mean of the gradient's power (its mean square), plus the overall one; each micro-batch's
gradient is scaled by sqrt(overall / band) in the hook before it enters the sum (a loop without the hook scales
the step's sum by its one band), so the gradient enters the second moment at the tensor's usual scale whatever
its band and every band's step is sized alike. A band is trusted after BAND_MIN_OBS steps that saw it (until
then the scale is 1), the lift is capped at GAIN_MAX, and a micro-batch whose images span several bands
(batch_size > 1 with keel_pair_sigma off) is left alone. keel_band_weights then multiplies the step's update
(not the decay) by the band's weight (the base's update_gain): "" = 1 everywhere, "identity" = a hump over the
face bands, or one number per band; the mean of the step's micro-batches' weights when they differ. The trainer
calls observe(sigma) right before each micro-batch's backward (the CPU sigma: no sync); without those calls the
bands do nothing. The per-band gradient RMS relative to the overall, averaged over the tensors, is logged every
250 steps: the measured imbalance the mechanism answers.

Consensus gate (keel_consensus, keel_consensus_power)
-----------------------------------------------------
A character LoRA should learn what is true in every photo (the face, the eyes, the hair line, the build) and
not what varies between them (the outfit, the background, the light). The AND-mask (Parascandolo et al., ICLR
2021) and SAND-mask show that moving a weight only where the per-example gradients agree in sign suppresses the
per-example shortcuts and keeps the shared mechanism. The hook adds sign(g_k) of every gradient of the step
(the DOP pass's included) into an int8 buffer per tensor (1 B/weight for the step; up to 127 gradients). With
K gradients seen, a = |agree| / K in [0, 1] and the gate is floor + (1 - floor) a^power, floor = 1 -
keel_consensus (0 = off, 1 = a hard AND-mask that keeps only the unanimous elements). It multiplies the update
after the sensitivity balance and before the sign history, so the vote sees the gated magnitude (an element
the photos disagree on carries little vote weight, like a dead one). It needs two or more gradients per step
(gradient_accumulation >= 2, or the DOP pass); with one, a = 1 everywhere and the gate is 1. Paired sigma
matters here: sign disagreement between micro-batches at different noise levels is mostly the noise level,
not the content. The mean gate is logged every 250 steps.

consensus_mode picks how the gradients vote. "sign" is the above: one vote each, 1 B/weight. "magnitude": the hook
sums |g_k| as well (an fp32 buffer per tensor for the step, 4 B/weight), gather() turns the two sums into
a = |sum g_k| / sum |g_k| per element (the same a when every gradient has the same size, nearly 1 where one
gradient dwarfs the rest) and the gate is the same function of it. The sign vote gives a micro-batch that has
little to say about a weight (a face crop, for the weights serving the body: a tiny gradient of random sign) the
same say as one that has a lot, so in a step mixing crops and full shots the body-serving elements are pushed
toward the floor by the crops; the magnitude vote lets each gradient weigh in by its size. A replica's sum joins
the sums through take_replica before gather() (the step loop reduces the replicas first, then gathers), so the
ratio is exact; a reduce after gather() carries the ratio forward instead, with the sum of sizes behind it
recovered as |S| / a (exact unless S cancelled to exactly 0). The face-and-body version's default; plain Keel's is
the sign vote.

History gate (keel_history, Keel 5 only)
----------------------------------------
The consensus gate compares the gradients of one step, so at gradient accumulation 1 (without the DOP pass) it does
nothing. The history gate asks the same question over the last steps instead: Automagic 5 already keeps, per weight,
an average of its recent updates over about 64 steps (recent_move, 1 B/weight), so an element the photos agree on
has a large average and one that flips from photo to photo has an average near what noise leaves there. The step of
each element is multiplied by (1 - c) + c a^2, a = min(1, |recent move| / (3 x noise level)), c = keel_history (0 =
off, the default; Automagic5._history_scale has the maths): full from 3 times the noise level, about 1 - 0.9 c on
pure noise. It needs no memory of its own.

A new weight has no history yet, so the gate waits for the average's window (64 steps) and rises to full strength
over the next 64, again after a lookahead pull (which takes the recent moves back with it). It is a step size only,
after the recent moves: they keep the ungated update, so an element that starts to agree shows it there at full size
and its gate opens (a gate before them would hold a shrunken element down), and the lr controller's vote does not
see it. It asks how consistent an element is, not whether this step agrees with its past: shrinking only the steps
against the past would push every weight along its own average. Nothing is rescaled, so a run with it on also takes
smaller steps overall (the mean gate is logged every 250 steps). With the consensus gate active too, the two
multiply. Automagic 3 keeps no such average, so keel3 has no history gate.

Probe-gated lookahead (keel_lookahead, keel_lookahead_pullback, keel_lookahead_lr, keel_lookahead_lr_to,
keel_lookahead_grace)
--------------------------------------------------------------------------------------------------------
The likeness probes with the held-out judge are the one signal nothing trains on. Lookahead (Zhang et al. 2019)
keeps slow weights and pulls the fast weights toward them; here the probe decides. Keel keeps an anchor copy of
every trained tensor (state["anchor"], fp32, with the anchor's score mirrored per tensor as state["anchor_score"]
so both ride the state dict, the park and the relay) and the trainer calls on_probe(score, band, ema) after each
probe decision with the controller's smoothed decision score, its noise band and the weight average the probe
scored (or, for a probe rendered on the probe GPU from an older copy, that copy): the first probe sets the anchor;
a score above the anchor's by more than the band accepts (the anchor becomes the weights that scored: the
average's shadow when lora_ema is on, the raw weights otherwise, the older copy for an async probe); any other
probe is a miss, and after more than keel_lookahead_grace misses in a row the weights are pulled: raw <- anchor +
(1 - pullback) (raw - anchor), the shadow the same way, and every lr mirror times keel_lookahead_lr (or set to
keel_lookahead_lr_to when > 0, clamped to the rails); the second moments and the sign histories stay. No pull while
the score rose since the previous probe (a slow climb is never pulled; an oscillating run is damped to its best),
and a pull starts the miss count over. One fp32 copy of the LoRA; off by default until raced.

The scores may come from the held-out photos' subject score instead of the probes (the trainer's choice, keel_
lookahead_holdout), and the trainer may change the timestep sampling at a pull (keel_lookahead_switch1 / 2). A change
of stage calls start_stage(): the progress mark (the anchor's own score unless a stage cleared it), the misses and the
last score start over, the next score sets the mark and a score above mark + band is progress (no miss) even when it
is below the anchor's. The anchor stays the pull target and is replaced only by a score above anchor + band. on_probe's
lr_to gives one pull its own lr, and rise_band widens what "rising" means; drop_anchor() forgets the anchor. no_pull
(the trainer's minimum steps of a timestep type) turns the pull that would have come into a "hold" that keeps the misses,
and pull_back() is the same pull on the trainer's word (its maximum steps of a type), whatever the score.

Face-token gain (keel_face_gain, keel_face_gain_max, keel_face_gain_beta)
-------------------------------------------------------------------------
Weights whose gradient mostly flows through the face's tokens take a larger step, weights serving the background a
smaller one; a positive scalar on the diffusion update, so the step still descends the diffusion loss and cannot be
gamed toward features that fool a face recognizer. The LoRA layers' face tap (lora.arm_face_tap, armed by the
trainer per micro-batch with each sample's face token mask from its region map) hands face_energy(lora_up, e_face,
e_total) the squared norm of lora_up's gradient from the face tokens and from all tokens of the samples with a face;
summed over the step's micro-batches, share = e_face / e_total per tensor, and gain = clamp((share / median share
over the reported tensors) ** keel_face_gain, 1 / keel_face_gain_max, keel_face_gain_max), EMA'd with
keel_face_gain_beta into state["face_gain"] (a 0-dim fp32, the pair's lora_down the same), multiplied into the
update through _element_gain with the consensus gate. Tensors without a report keep their gain; a step without one
changes nothing. Off by default until raced.

Body share (body_weight: the face-and-body version)
---------------------------------------------------
With body_weight > 0 the tap also reports the energy from the body's tokens (the person's cells outside the face
box: lora.body_token_mask, which needs the region maps' person masks) over the samples with a face or a body, and
the gain combines the two regions' ratios against their own medians as a weighted geometric mean,
gain = exp(face_gain (log r_face + body_weight log r_body) / (1 + body_weight)), clamped as before; a step whose
samples report no face energy (person-only photos) moves the gain by the body ratio alone, and the other way
round. The regions are normalised apart because the body covers many more tokens than the face and would set a
pooled share by area alone. optimizer: keel_fb is Keel with body_weight (keel_body_weight, 1) and the magnitude
vote: the same code, raceable as its own row.

Pairs: build_optimizer passes the (lora_down, lora_up) pairs of the injected LoRA layers; LoKr, LoHa, GLoRA, OFT,
BOFT and a fine-tune have none, and the step is then the base's. A race switching a wrapper to LoKr leaves its LoRA
tensors empty, which the step skips.
"""

import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..config import KEEL_BAND_LOGIT_RANGE, keel_band_edges
from .automagic3 import Automagic3
from .automagic5 import Automagic5

log = logging.getLogger("rulztrainer")

GAUGE_FLOOR = 1e-12  # absolute floor of delta (both Grams zero: nothing to divide by, and nothing to scale)
GAUGE_CHUNK_BYTES = 256 * 1024 * 1024  # fp32 factors, gradients and results held during a gauge chunk
LOG_EVERY = 250  # steps between the periodic log lines (cautious share, band statistics, consensus gate)
# the history gate's mean of min(1, |z| / 3)^2 over pure noise (z a standard normal): what is left of c there
NOISE_GATE = 0.11
BAND_MIN_OBS = 8  # a band is normalised on its own statistics after this many steps that saw it
BAND_WINDOW = 10  # the band statistics: a running mean until this many observations, an EMA of that window after
GAIN_MAX = 10.0  # the band scale stays within [1/GAIN_MAX, GAIN_MAX] (a 100x quieter band is lifted at most 10x)
TINY = 1e-30  # the floor under a sum of gradient sizes (fp32 normal): a ratio of two sums never divides by 0
CONSENSUS_MODES = ("sign", "magnitude")


def band_of(sigma: float, bands: int) -> int:
    """The band of a noise level: `bands` equal bands over logit(sigma) in [-KEEL_BAND_LOGIT_RANGE, +range], the
    first and last taking what lies beyond."""
    s = min(max(float(sigma), 1e-6), 1.0 - 1e-6)
    logit = math.log(s / (1.0 - s))
    r = KEEL_BAND_LOGIT_RANGE
    return min(max(int(math.floor((logit + r) / (2.0 * r) * bands)), 0), bands - 1)


def gauge_precondition(g_down: torch.Tensor, g_up: torch.Tensor, down: torch.Tensor, up: torch.Tensor,
                       eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """The r x r preconditioner of a LoRA pair's gradients, in fp32: (g_down (B^T B + d I)^-1-scaled, g_up (A A^T +
    d I)^-1-scaled) with d = eps x the larger mean diagonal of the two Grams (plus GAUGE_FLOOR). With eps -> 0 the
    delta weight's first-order change is invariant to B A = (B S)(S^-1 A) (test_keel checks it)."""
    A = down.detach().to(torch.float32)
    B = up.detach().to(torch.float32)
    gd = g_down.to(torch.float32)
    gu = g_up.to(torch.float32)
    r = A.shape[0]
    m_up = A @ A.T  # [r, r]: scales g_up
    m_down = B.T @ B  # [r, r]: scales g_down
    delta = torch.maximum(m_up.diagonal().mean(), m_down.diagonal().mean()) * eps + GAUGE_FLOOR
    eye = torch.eye(r, device=A.device, dtype=torch.float32)
    # solve_ex without its error check: solve checked the result on the host, two GPU syncs per LoRA pair and step
    # (M + delta I is positive definite, never singular; a NaN gradient stays NaN for the caller's nan_to_num_)
    new_up = torch.linalg.solve_ex(m_up + delta * eye, gu.T, check_errors=False)[0].T  # g_up M^-1, M symmetric
    new_down = torch.linalg.solve_ex(m_down + delta * eye, gd, check_errors=False)[0]
    return new_down, new_up


def batched_gauge_precondition(pairs, eps, cautious):
    """Precondition compatible pairs together, limiting the large fp32 stacks to a chunk at a time."""
    groups = {}
    for down, up in pairs:
        for p in (down, up):
            acc = getattr(p, "_accum_grad", None)
            if acc is not None:
                p.grad = acc
                del p._accum_grad
        if down.grad is None or up.grad is None or down.numel() == 0 or up.numel() == 0:
            continue
        key = (down.device, down.shape, up.shape, down.grad.dtype, up.grad.dtype)
        groups.setdefault(key, []).append((down, up))

    counts = {}
    for group in groups.values():
        down, up = group[0]
        chunk_size = max(1, GAUGE_CHUNK_BYTES // (3 * 4 * (down.numel() + up.numel())))
        for start in range(0, len(group), chunk_size):
            chunk = group[start:start + chunk_size]
            a = torch.stack([d.detach() for d, _ in chunk]).float()
            b = torch.stack([u.detach() for _, u in chunk]).float()
            gd = torch.stack([d.grad for d, _ in chunk]).float()
            gu = torch.stack([u.grad for _, u in chunk]).float()
            m_up = torch.bmm(a, a.transpose(1, 2))
            m_down = torch.bmm(b.transpose(1, 2), b)
            delta = torch.maximum(m_up.diagonal(dim1=1, dim2=2).mean(dim=1),
                                  m_down.diagonal(dim1=1, dim2=2).mean(dim=1))[:, None, None] * eps + GAUGE_FLOOR
            eye = torch.eye(a.shape[1], device=a.device, dtype=torch.float32)
            inv_up = torch.linalg.inv_ex(m_up + delta * eye, check_errors=False)[0]
            inv_down = torch.linalg.inv_ex(m_down + delta * eye, check_errors=False)[0]
            new_down = torch.bmm(inv_down, gd)
            new_up = torch.bmm(gu, inv_up)
            masks = []
            for new, raw in ((new_down, gd), (new_up, gu)):
                new.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                if cautious:
                    mask = new.mul(raw).gt(0.0)
                    new.mul_(mask)
                    masks.append(mask.reshape(-1))
            if cautious:
                mask = torch.cat(masks)
                k = mask.sum(dtype=torch.float64)
                if a.device in counts:
                    counts[a.device][0].add_(k)
                    counts[a.device][1] += mask.numel()
                else:
                    counts[a.device] = [k, mask.numel()]
            for i, (down, up) in enumerate(chunk):
                down.grad = new_down[i].to(down.grad.dtype)
                up.grad = new_up[i].to(up.grad.dtype)

    kept = seen = None
    for device, (k, n) in counts.items():
        count = torch.tensor(float(n), dtype=torch.float64, device=device)
        if kept is None:
            kept, seen = k, count
        else:
            kept.add_(k.to(kept.device))
            seen.add_(count.to(seen.device))
    return kept, seen


def _add_share(acc, kept: torch.Tensor, seen: torch.Tensor):
    """One step's kept / seen added to the running (sum of shares, steps with any seen) pair, on the counts' device:
    the periodic log reads it back once per line, not once per step."""
    seen = seen.to(torch.float32)
    has = (seen > 0).to(torch.float32)
    share = kept.to(torch.float32) / seen.clamp(min=1.0) * has
    if acc is None:
        return torch.stack((share, has))
    return acc.add_(torch.stack((share, has)).to(acc.device))


def _read_shares(acc):
    """(mean share, steps) of an _add_share pair; (None, 0) for none. Syncs."""
    if acc is None:
        return None, 0
    total, steps = (float(x) for x in acc.tolist())
    steps = int(round(steps))
    return (total / steps if steps else None), steps


def consensus_gate(agree: torch.Tensor, votes: int, consensus: float, power: float) -> torch.Tensor:
    """floor + (1 - floor) (|agree| / votes)^power in fp32, floor = 1 - consensus (the magnitude vote passes its
    ratio |sum g| / sum |g| with votes 1). A new tensor: `agree` is left as it is."""
    a = agree.abs().to(torch.float32).div_(float(votes))
    if power != 1.0:
        a.pow_(power)
    floor = 1.0 - consensus
    return a.mul_(1.0 - floor).add_(floor)


class _KeelMixin:
    """Keel's mechanisms, independent of the lr controller under them: Keel5 (below) puts them on Automagic 5, Keel3
    on Automagic 3. The base supplies the step, the vote and the lr; this adds the gauge preconditioner, the cautious
    mask, the noise bands and the consensus gate (module docstring). It needs from the base: update_gain,
    _element_gain(p, i0, i1), _group_lr, _refresh_group_lrs() and the accumulation hook's _make_accum_hook().

    Parameters (beyond the base optimizer's)
    ---------------------------------
    pairs : [(lora_down, lora_up)]
        The LoRA pairs among the optimizer's parameters (lora.lora_pairs); empty = no preconditioning.
    gauge : bool
        The r x r preconditioner on every pair's gradient.
    gauge_eps : float > 0
        delta as a fraction of the larger Gram's mean diagonal (0.01).
    cautious : bool
        Zero a preconditioned gradient element whose sign disagrees with the raw gradient's.
    bands : int >= 1
        Noise bands over logit(sigma) for the band normalisation; 1 = off. Fed by observe(sigma).
    band_weights : [float] or None
        A multiplier on the step's update per band (config.keel_band_weights resolves the setting); None = 1.
    consensus : float in [0, 1]
        The consensus gate's strength: 0 = off, 1 = a hard AND-mask. Needs the accumulation hook.
    consensus_power : float > 0
        The exponent on the agreement share.
    consensus_mode : "sign" | "magnitude"
        How the step's gradients vote: one vote each by sign, or each weighted by its size (|sum g| / sum |g|).
    lookahead : bool
        The probe-gated lookahead (fed by on_probe).
    lookahead_pullback : float in (0, 1]
        How far a pull moves the weights toward the anchor.
    lookahead_lr : float in (0, 1]
        The lr multiplier at a pull (used when lookahead_lr_to is 0).
    lookahead_lr_to : float >= 0
        An absolute lr for every pull (clamped to [min_lr, max_lr]); 0 = multiply by lookahead_lr.
    lookahead_lock : bool
        Lower each group's max_lr to the post-pull lr for the rest of the run (persisted across resume).
    lookahead_grace : int >= 0
        Misses before a pull.
    face_gain : float >= 0
        The exponent on (face share / median share); 0 = off.
    face_gain_max : float >= 1
        The gain stays within [1 / max, max].
    face_gain_beta : float in [0, 1)
        The EMA of the gain over steps.
    body_weight : float >= 0
        The body tokens' weight against the face's in the gain (the face-and-body version; 0 = face only).
    """

    _BASE_NAME = "Automagic"  # the lr controller under the mixin (for the log lines; each class names its own)

    def __init__(self, params, *args, pairs: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
                 gauge: bool = True, gauge_eps: float = 0.01, cautious: bool = True, bands: int = 8,
                 band_weights: Optional[Sequence[float]] = None, consensus: float = 0.5,
                 consensus_power: float = 2.0, consensus_mode: str = "sign", lookahead: bool = False,
                 lookahead_pullback: float = 0.5, lookahead_lr: float = 0.7, lookahead_lr_to: float = 0.0,
                 lookahead_lock: bool = False, lookahead_grace: int = 2,
                 face_gain: float = 0.0, face_gain_max: float = 2.0, face_gain_beta: float = 0.9,
                 body_weight: float = 0.0, **kwargs):
        if not gauge_eps > 0.0:
            raise ValueError(f"gauge_eps ({gauge_eps}) must be above 0")
        if int(bands) < 1:
            raise ValueError(f"bands ({bands}) must be at least 1")
        if band_weights is not None:
            band_weights = [float(w) for w in band_weights]
            if len(band_weights) != int(bands) or any(not w > 0.0 for w in band_weights):
                raise ValueError(f"band_weights must be {int(bands)} numbers above 0, got {band_weights}")
        if not 0.0 <= consensus <= 1.0:
            raise ValueError(f"consensus ({consensus}) must be within [0, 1]")
        if not consensus_power > 0.0:
            raise ValueError(f"consensus_power ({consensus_power}) must be above 0")
        if consensus_mode not in CONSENSUS_MODES:
            raise ValueError(f"consensus_mode ({consensus_mode!r}) must be one of {', '.join(CONSENSUS_MODES)}")
        if not 0.0 < lookahead_pullback <= 1.0:
            raise ValueError(f"lookahead_pullback ({lookahead_pullback}) must be within (0, 1]")
        if not 0.0 < lookahead_lr <= 1.0:
            raise ValueError(f"lookahead_lr ({lookahead_lr}) must be within (0, 1]")
        if not lookahead_lr_to >= 0.0:
            raise ValueError(f"lookahead_lr_to ({lookahead_lr_to}) must be 0 or above")
        if int(lookahead_grace) < 0:
            raise ValueError(f"lookahead_grace ({lookahead_grace}) must be 0 or more")
        if not face_gain >= 0.0:
            raise ValueError(f"face_gain ({face_gain}) must be 0 (off) or above")
        if not face_gain_max >= 1.0:
            raise ValueError(f"face_gain_max ({face_gain_max}) must be 1 or more")
        if not 0.0 <= face_gain_beta < 1.0:
            raise ValueError(f"face_gain_beta ({face_gain_beta}) must be within [0, 1)")
        if not body_weight >= 0.0:
            raise ValueError(f"body_weight ({body_weight}) must be 0 (face only) or above")
        # Read by the hook (registered by the parent's constructor for low-precision parameters), so before it.
        self.gauge = bool(gauge)
        self.gauge_eps = float(gauge_eps)
        self.cautious = bool(cautious)
        self.bands = int(bands)
        self.band_weights: Optional[List[float]] = band_weights if self.bands > 1 else None
        self.consensus = float(consensus)
        self.consensus_power = float(consensus_power)
        self.consensus_mode = str(consensus_mode)
        self.lookahead = bool(lookahead)
        self.lookahead_pullback = float(lookahead_pullback)
        self.lookahead_lr = float(lookahead_lr)
        self.lookahead_lr_to = float(lookahead_lr_to)
        self.lookahead_lock = bool(lookahead_lock)
        self.lookahead_grace = int(lookahead_grace)
        self._misses = 0  # probes since the last accept or pull that did not beat the anchor
        self._last_score: Optional[float] = None  # the previous probe's score (no pull while it rises)
        self._mark: Optional[float] = None  # the progress mark; None = the anchor's own score (see on_probe)
        self._mark_pending = False  # start_stage() cleared the mark: the next score sets it
        self.face_gain = float(face_gain)
        self.face_gain_max = float(face_gain_max)
        self.face_gain_beta = float(face_gain_beta)
        self.body_weight = float(body_weight)
        self._face_e: Dict[torch.Tensor, list] = {}  # per lora_up: [face, total, body or None] energy of the step
        self._face_seen = False  # a face report has arrived at some step
        self._body_sum: Optional[torch.Tensor] = None  # the body energy reported so far (read at the periodic log)
        self._body_seen = False  # some body energy has arrived (else a one-time note: maps without a person)
        self._armed = False  # the hook takes gradients between zero_grad() and step() only
        self._cur_band: Optional[int] = None  # the band of the micro-batch about to be backpropagated
        self._step_bands: List[int] = []  # the bands observed since zero_grad() (one per micro-batch image)
        self._hooked = False  # whether the hook took a gradient this step
        self._agree: Dict[torch.Tensor, torch.Tensor] = {}  # param -> int8 sign sums of the step's gradients
        self._votes: Dict[torch.Tensor, int] = {}  # param -> gradients seen this step
        self._mag: Dict[torch.Tensor, torch.Tensor] = {}  # param -> fp32 sum of |g| of the step (the magnitude
        #                                                    vote), until gather() folds it into the ratio in _agree
        self._pw: Dict[torch.Tensor, torch.Tensor] = {}  # param -> [bands] fp32 power sums of the step's gradients
        self._cnt: Dict[torch.Tensor, List[int]] = {}  # param -> gradients seen per band this step
        self._band_gain: Dict[torch.Tensor, torch.Tensor] = {}  # param -> [bands] fp32 scale per band (statistics)
        super().__init__(params, *args, **kwargs)
        self._register_hooks([p for g in self.param_groups for p in g["params"]])
        self.pairs: List[Tuple[torch.Tensor, torch.Tensor]] = self._check_pairs(pairs)
        self._pair_down: Dict[torch.Tensor, torch.Tensor] = {up: down for down, up in self.pairs}
        self._kept: Optional[torch.Tensor] = None  # the last step's cautious counts (kept, seen), no sync
        self._seen: Optional[torch.Tensor] = None
        self._share_acc = None  # (sum of the shares, steps with one) since the last log line, on the device: no sync
        self._gate_sum: Dict[torch.device, torch.Tensor] = {}  # the gate's element sum since the last log line
        self._gate_n = 0
        self._gate_votes = 0  # gradients per step, summed over the gated steps since the last log line
        self._gate_steps = 0
        self._steps = 0
        self._mixed_warned = False
        self._noted: set = set()  # one-time notes already logged
        if self.gauge and not self.pairs:
            log.info("Keel: no LoRA pairs (a LoKr / LoHa / GLoRA / OFT / BOFT adapter or a fine-tune): the gauge preconditioner has nothing "
                     "to do and the step is %s's", self._BASE_NAME)
        elif self.gauge:
            log.info("Keel: gauge preconditioner on %d LoRA pairs (eps %g)%s", len(self.pairs), self.gauge_eps,
                     ", cautious mask" if self.cautious else "")
        if self.bands > 1:
            edges = keel_band_edges(self.bands)
            log.info("Keel: %d noise bands (sigma edges %s)%s", self.bands,
                     " ".join(f"{e:.3g}" for e in edges),
                     f", update weights {self.band_weights}" if self.band_weights else "")
        if self.consensus > 0.0:
            log.info("Keel: consensus gate %g (power %g, %s vote): floor %g on the elements the step's gradients "
                     "disagree on", self.consensus, self.consensus_power, self.consensus_mode, 1.0 - self.consensus)
        if self.lookahead:
            lr_desc = f"lr to {self.lookahead_lr_to:g}" if self.lookahead_lr_to > 0.0 else f"lr x{self.lookahead_lr:g}"
            lock_desc = ", pull lowers Max lr" if self.lookahead_lock else ""
            log.info("Keel: probe-gated lookahead (pull-back %g, %s at a pull%s, %d probes of grace)",
                     self.lookahead_pullback, lr_desc, lock_desc, self.lookahead_grace)
        if self.face_gain > 0.0:
            log.info("Keel: %s (exponent %g, within [%.3g, %g], EMA %g) on %d LoRA pairs",
                     f"face-and-body token gain (body weight {self.body_weight:g})" if self.body_weight > 0.0
                     else "face-token gain", self.face_gain, 1.0 / self.face_gain_max, self.face_gain_max,
                     self.face_gain_beta, len(self.pairs))

    def _check_pairs(self, pairs) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        mine = {id(p) for g in self.param_groups for p in g["params"]}
        out = []
        for pair in pairs or ():
            down, up = pair
            if id(down) not in mine or id(up) not in mine:
                raise ValueError("Keel: a LoRA pair's tensors are not among the optimizer's parameters")
            if down.dim() != 2 or up.dim() != 2 or (down.numel() and up.numel() and down.shape[0] != up.shape[1]):
                raise ValueError(f"Keel: a LoRA pair must be down [r, in] and up [out, r], got {tuple(down.shape)} "
                                 f"and {tuple(up.shape)}")
            out.append((down, up))
        return out

    def _note(self, key: str, msg: str, *args) -> None:
        if key not in self._noted:
            self._noted.add(key)
            log.info(msg, *args)

    def _init_state(self, p: torch.Tensor, group: dict) -> None:
        super()._init_state(p, group)
        for other in group["params"]:
            if other is p:
                continue
            ost = self.state.get(other)
            if ost:
                lk = ost.get("locked_max_lr")
                if isinstance(lk, torch.Tensor):
                    self.state[p]["locked_max_lr"] = lk.detach().to(p.device, torch.float32, copy=True)
                break

    def _ensure_state(self, gi: int, group: dict, p: torch.Tensor) -> dict:
        """p's state, initialised as the parent's step would (which then finds it ready)."""
        st = self.state[p]
        if len(st) == 0:
            self._init_state(p, group)
            if self._group_lr[gi] is None:
                self._group_lr[gi] = st["lr"]
        return st

    # ------------------------------------------------------------------ the accumulation hook

    def _register_hooks(self, params) -> None:
        # The parent registered the hook for the low-precision parameters (through _make_accum_hook); the fp32 ones
        # (every LoRA parameter) get it here. Fused mode has its own hooks and never reaches this class in the trainer.
        if self.fused:
            return
        for p in params:
            if p.requires_grad and p.dtype == torch.float32:
                self._hook_handles.append(p.register_post_accumulate_grad_hook(self._make_accum_hook()))

    def add_param_group(self, param_group: dict) -> None:
        super().add_param_group(param_group)
        if hasattr(self, "_hook_handles"):  # after construction (torch's constructor adds the first groups through here)
            self._register_hooks(param_group["params"])

    def _make_accum_hook(self):
        def _hook(p: torch.Tensor) -> None:
            if p.grad is not None and self._armed:
                self._take(p)

        return _hook

    @torch.no_grad()
    def _take(self, p: torch.Tensor) -> None:
        """One gradient of the step for p, off p.grad: its band's power and scale, its signs, then into the sum."""
        g = p.grad
        p.grad = None
        self._hooked = True
        b = self._cur_band
        if self.bands > 1 and b is not None:
            g32 = g if g.dtype == torch.float32 else g.to(torch.float32)
            pw = self._pw.get(p)
            if pw is None:
                pw = self._pw[p] = torch.zeros(self.bands, dtype=torch.float32, device=g.device)
                self._cnt[p] = [0] * self.bands
            pw[b].add_(g32.square().mean())  # the raw power, before the scale
            self._cnt[p][b] += 1
            gain = self._band_gain.get(p)
            if gain is not None:
                g = g32 * gain[b]
        if self.consensus > 0.0:
            self._vote(p, g)
        acc = getattr(p, "_accum_grad", None)
        if p.dtype == torch.float32:
            if acc is None:
                p._accum_grad = g if g.dtype == torch.float32 else g.to(torch.float32)  # the hook owns it now
            else:
                acc.add_(g)
        elif acc is None:  # Automagic 3's stochastic low-precision sum
            p._accum_grad = g if g.dtype == p.dtype else self._stochastic_round(g, p.dtype)
        else:
            self._stochastic_copy_(acc, acc.to(torch.float32).add_(g.to(torch.float32)))

    def _vote(self, p: torch.Tensor, g: torch.Tensor) -> None:
        self._votes[p] = self._votes.get(p, 0) + 1
        if self.consensus_mode == "magnitude":  # the sizes; the signed sum is the accumulated gradient itself
            a = g.abs() if g.dtype == torch.float32 else g.abs().to(torch.float32)
            mag = self._mag.get(p)
            if mag is None:
                self._mag[p] = a
            else:
                mag.add_(a)
            return
        s = g.sign().to(torch.int8)
        agree = self._agree.get(p)
        if agree is None:
            self._agree[p] = s
        else:
            if agree.dtype == torch.int8 and self._votes[p] > 127:  # the 128th vote could pass int8's 127: widen
                agree = self._agree[p] = agree.to(torch.int16)  # (gradient accumulation 128, or 64 with DOP)
            agree.add_(s)

    @torch.no_grad()
    def _vote_replica(self, p: torch.Tensor, g: torch.Tensor) -> None:
        """The magnitude vote of a replica's sum, after gather(): the ratio so far (the primary's, with any earlier
        replica's sum already added to p.grad by the reduce) is carried forward to |S + g| / (M + |g|), M the sum of
        sizes behind it, recovered as |S| / ratio (exact unless a sum cancelled to exactly 0, where it reads 0)."""
        self._votes[p] = self._votes.get(p, 0) + 1
        a = g.abs().to(torch.float32)
        ratio, s = self._agree.get(p), p.grad
        if ratio is None or s is None or s.shape != g.shape or ratio.dtype != torch.float32:
            self._agree[p] = a / a.clamp(min=TINY)  # the first vote: 1 where it has a gradient
            return
        s32 = s.to(torch.float32)
        mag = torch.where(ratio > 0.0, s32.abs() / ratio.clamp(min=TINY), torch.zeros_like(ratio))
        self._agree[p] = (s32 + g.to(torch.float32)).abs_().div_(mag.add_(a).clamp_(min=TINY))

    @torch.no_grad()
    def take_replica(self, p: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """A data-parallel replica's gradient of the step for p (its micro-batches' sum; the replica's parameters are
        not the optimizer's, so the hook never saw them), before the reduce adds it to the primary's: scaled by the
        step's band when the step's observations sit in one band (paired sigma; a replica's share of a step that
        spans bands joins unscaled), and one vote. The trainer passes it to DataParallelLoRA.reduce_grads."""
        if not self._armed:
            return g
        bands = self._step_bands
        if self.bands > 1 and bands and all(b == bands[0] for b in bands):
            gain = self._band_gain.get(p)
            if gain is not None:
                g = g * gain[bands[0]]
        if self.consensus > 0.0:
            if self.consensus_mode == "magnitude" and p in self._agree and p not in self._mag:
                self._vote_replica(p, g)  # gather() has folded the sums already: carry the ratio forward
            else:
                self._vote(p, g)
        return g

    @torch.no_grad()
    def gather(self) -> None:
        """The step's accumulated gradient back on p.grad, added to what a replica reduce has put there (and, with
        the magnitude vote, the step's sums turned into the agreement ratio |sum g| / sum |g| per element). The
        trainer calls it after the step's last backward and the replica reduce, before gradient clipping; step()
        calls it itself otherwise."""
        for group in self.param_groups:
            for p in group["params"]:
                acc = getattr(p, "_accum_grad", None)
                if acc is not None:
                    if p.grad is None:
                        p.grad = acc
                    else:  # the replicas' sums, reduced before the gather
                        p.grad.add_(acc)
                    del p._accum_grad
                mag = self._mag.pop(p, None)
                if mag is not None and p.grad is not None:
                    self._agree[p] = p.grad.abs().to(torch.float32).div_(mag.clamp_(min=TINY))

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A new step: the trainer zeroes before its first micro-batch (and before an out-of-memory retry, whose
        # partial sums must go).
        self._armed = True
        self._cur_band = None
        self._step_bands = []
        self._hooked = False
        self._agree.clear()
        self._votes.clear()
        self._mag.clear()
        self._pw.clear()
        self._cnt.clear()
        self._face_e.clear()  # (an out-of-memory retry re-runs the micro-batches whose energies were reported)
        for group in self.param_groups:
            for p in group["params"]:
                if hasattr(p, "_accum_grad"):
                    del p._accum_grad
        super().zero_grad(set_to_none=set_to_none)

    def disarm(self) -> None:
        """A step that never reaches step() (left out for non-finite gradients): its sums go and the gradient hooks
        stop taking gradients until the next zero_grad, so an optimizer built on the same tensors after the run (the
        reward stage's) gets its gradients on p.grad."""
        self.zero_grad(set_to_none=True)
        self._armed = False

    # ------------------------------------------------------------------ the trainer's feed

    def observe(self, sigma, hook: bool = True) -> None:
        """The noise level(s) of the micro-batch about to be backpropagated (a tensor of any shape, or a number;
        the CPU tensor avoids a sync); the trainer calls it before every backward of the step (the DOP pass
        included), after zero_grad(). hook=False for a micro-batch of a data-parallel replica, whose gradient
        reaches take_replica instead of the hook: it counts toward the step's bands (the band weight, the one-band
        check) and nothing else. Nothing without bands."""
        if self.bands <= 1:
            return
        vals = sigma.detach().flatten().tolist() if torch.is_tensor(sigma) else [float(sigma)]
        bands = [band_of(v, self.bands) for v in vals]
        self._step_bands.extend(bands)
        if hook:
            self._cur_band = bands[0] if bands and all(b == bands[0] for b in bands) else None

    # ------------------------------------------------------------------ the noise bands

    def _gain_from(self, ms: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        """[T, bands] scale per band from stacked statistics [T, bands + 1]: sqrt(overall / band) where the band is
        trusted, 1 elsewhere, within [1/GAIN_MAX, GAIN_MAX]."""
        B = self.bands
        ms_b, ms_all = ms[:, :B], ms[:, B:]
        return torch.where((n[:, :B] >= BAND_MIN_OBS) & (ms_b > 0.0), (ms_all / ms_b.clamp(min=1e-38)).sqrt(),
                           torch.ones_like(ms_b)).clamp_(1.0 / GAIN_MAX, GAIN_MAX)

    @torch.no_grad()
    def _bands_step(self) -> None:
        """At step(): the band weight as this step's update gain; the band statistics updated with the step's
        observations (the hook's per-gradient power sums, or, without the hook, the accumulated gradient in the
        step's one band, which is scaled here as the hook would have); the scale per band for the next step."""
        bands = self._step_bands
        self._step_bands = []
        self._cur_band = None
        self.update_gain = None
        if self.bands <= 1:
            return
        if bands and self.band_weights is not None:
            w = sum(self.band_weights[b] for b in bands) / len(bands)
            if w != 1.0:
                self.update_gain = w
        B = self.bands
        hooked = bool(self._pw)
        one = None
        if not hooked:
            if not bands:
                return
            one = bands[0]
            if any(x != one for x in bands):
                if not self._mixed_warned:
                    log.info("Keel: a step's gradient spans %d noise bands and reached the optimizer as one sum "
                             "(keel_pair_sigma off, or batch_size > 1 drawing a sigma per image, in a loop that "
                             "sums the micro-batches itself): band normalisation acts only on steps within one "
                             "band; the band weight is averaged", len(set(bands)))
                    self._mixed_warned = True
                return
        self._refresh_group_lrs()
        by_dev: dict = {}  # device -> (params, grads, states): the vector work runs per device
        for gi, group in enumerate(self.param_groups):
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                g = p.grad
                if g is None or p.numel() == 0 or (hooked and p not in self._pw):
                    continue
                st = self._ensure_state(gi, group, p)
                ms = st.get("band_ms")
                if not isinstance(ms, torch.Tensor) or ms.numel() != B + 1:
                    st["band_ms"] = torch.zeros(B + 1, dtype=torch.float32, device=p.device)  # [bands + overall]
                    st["band_n"] = torch.zeros(B + 1, dtype=torch.float32, device=p.device)
                entry = by_dev.setdefault(g.device, ([], [], []))
                entry[0].append(p)
                entry[1].append(g)
                entry[2].append(st)
        for dev, (ps, gs, sts) in by_dev.items():
            ms = torch.stack([st["band_ms"] for st in sts])  # [T, B + 1]
            n = torch.stack([st["band_n"] for st in sts])
            if hooked:
                pw = torch.stack([self._pw[p] for p in ps])  # [T, B] the step's power sums per band
                cnt = torch.tensor([self._cnt[p] for p in ps], dtype=torch.float32, device=dev)
            else:
                power = torch.stack(torch._foreach_norm(gs)).to(torch.float32).square_()  # [T] mean square
                power.div_(torch.tensor([float(p.numel()) for p in ps], device=dev))
                pw = torch.zeros(len(ps), B, dtype=torch.float32, device=dev)
                cnt = torch.zeros_like(pw)
                pw[:, one] = power
                cnt[:, one] = 1.0
                # the scale from the statistics before this step's observation, as the hook applies per gradient
                torch._foreach_mul_(gs, list(self._gain_from(ms, n)[:, one].unbind(0)))
            seen = cnt > 0.0
            mean_b = pw / cnt.clamp(min=1.0)
            n_b = n[:, :B]
            n_b.add_(seen.to(torch.float32))
            ms[:, :B].add_(torch.where(seen, mean_b - ms[:, :B], torch.zeros_like(mean_b))
                           / n_b.clamp(min=1.0, max=float(BAND_WINDOW)))
            tot = cnt.sum(1)
            any_ = tot > 0.0
            mean_all = pw.sum(1) / tot.clamp(min=1.0)
            n[:, B].add_(any_.to(torch.float32))
            ms[:, B].add_(torch.where(any_, mean_all - ms[:, B], torch.zeros_like(mean_all))
                          / n[:, B].clamp(min=1.0, max=float(BAND_WINDOW)))
            torch._foreach_copy_([st["band_ms"] for st in sts], list(ms.unbind(0)))
            torch._foreach_copy_([st["band_n"] for st in sts], list(n.unbind(0)))
            for p, row in zip(ps, self._gain_from(ms, n).unbind(0)):
                self._band_gain[p] = row

    def _refresh_band_gains(self) -> None:
        """The scale per band of every tensor with statistics (after a state load)."""
        self._band_gain.clear()
        if self.bands <= 1:
            return
        for p, st in self.state.items():
            ms, n = st.get("band_ms"), st.get("band_n")
            if isinstance(ms, torch.Tensor) and isinstance(n, torch.Tensor) and ms.numel() == self.bands + 1:
                self._band_gain[p] = self._gain_from(ms.unsqueeze(0), n.unsqueeze(0))[0]

    def band_stats(self) -> Optional[Tuple[List[float], List[int]]]:
        """(the per-band gradient RMS relative to the tensor's overall, averaged over the tensors that saw the band;
        the steps seen per band), or None before any observation. Reads the statistics back from the GPU."""
        rows = [st for st in self.state.values() if isinstance(st.get("band_ms"), torch.Tensor)
                and st["band_ms"].numel() == self.bands + 1]
        if not rows:
            return None
        ms = torch.stack([st["band_ms"].detach().cpu() for st in rows])
        n = torch.stack([st["band_n"].detach().cpu() for st in rows])
        B = self.bands
        seen = (n[:, :B] > 0) & (ms[:, :B] > 0) & (ms[:, B:] > 0)
        rel = torch.where(seen, (ms[:, :B] / ms[:, B:].clamp(min=1e-38)).sqrt(), torch.zeros_like(ms[:, :B]))
        cnt = seen.sum(0).clamp(min=1)
        return (rel.sum(0) / cnt).tolist(), n[:, :B].max(0).values.to(torch.int64).tolist()

    # ------------------------------------------------------------------ the consensus gate

    def _element_gain(self, p: torch.Tensor, i0: int = 0, i1: Optional[int] = None) -> Optional[torch.Tensor]:
        """The consensus gate on p's update (rows i0:i1), times the face-token gain (a 0-dim tensor when there is no
        gate), or None for neither."""
        gate = None
        agree = self._agree.get(p)
        if agree is not None and self._votes.get(p, 0) >= 2:
            gate = consensus_gate(agree if i1 is None else agree[i0:i1],
                                  1 if self.consensus_mode == "magnitude" else self._votes[p], self.consensus,
                                  self.consensus_power)
            acc = self._gate_sum.get(gate.device)
            s = gate.sum()
            self._gate_sum[gate.device] = s if acc is None else acc.add_(s)
            self._gate_n += gate.numel()
        fg = None
        if self.face_gain > 0.0:
            st = self.state.get(p)
            fg = st.get("face_gain") if st else None
        if fg is None:
            return gate
        return fg if gate is None else gate.mul_(fg)

    def gate_mean(self) -> Optional[float]:
        """The consensus gate's mean over the elements gated since the last log line (None: none). Syncs."""
        if not self._gate_n:
            return None
        return sum(float(t) for t in self._gate_sum.values()) / self._gate_n

    def _consensus_step_notes(self) -> None:
        if self.consensus <= 0.0:
            return
        votes = max(self._votes.values(), default=0)
        if votes >= 2:
            self._gate_votes += votes
            self._gate_steps += 1
        elif self._hooked or self._agree:
            self._note("votes", "Keel: the consensus gate needs two or more gradients per step (gradient_accumulation "
                       ">= 2, or the DOP pass); with one gradient the gate is 1")
        elif any(p.grad is not None for g in self.param_groups for p in g["params"]):
            self._note("hook", "Keel: the consensus gate sees no per-micro-batch gradients in this loop (the parallel "
                       "race and a replica reduce hand the optimizer the step's sum): the gate is 1")

    # ------------------------------------------------------------------ the face-token gain

    def face_energy(self, p: torch.Tensor, e_face: torch.Tensor, e_total: torch.Tensor,
                    e_body: Optional[torch.Tensor] = None) -> None:
        """The face tap's report for one micro-batch (lora.arm_face_tap): for `p` (a lora_up weight) the squared norm
        of its gradient from the face tokens and from all tokens of the samples with a face (or a body, when the tap
        is armed with body masks, which then also report `e_body`, the body tokens' part), 0-dim tensors (no sync).
        Summed over the step's micro-batches; a backward outside a step is ignored."""
        if self.face_gain <= 0.0 or not self._armed:
            return
        acc = self._face_e.get(p)
        eb = e_body.detach().to(torch.float32) if e_body is not None else None
        if acc is None:
            self._face_e[p] = [e_face.detach().to(torch.float32), e_total.detach().to(torch.float32), eb]
        else:
            acc[0] = acc[0] + e_face.detach().to(acc[0].device, torch.float32)
            acc[1] = acc[1] + e_total.detach().to(acc[1].device, torch.float32)
            if eb is not None:
                acc[2] = eb.to(acc[1].device) if acc[2] is None else acc[2] + eb.to(acc[2].device)

    @staticmethod
    def _median(x: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
        """The median of x over the live entries (torch's: the lower middle of an even count), at least GAUGE_FLOOR;
        NaN with none live (the gains are then never written: the caller keeps the old ones where live is False)."""
        return torch.where(live, x, torch.full_like(x, float("nan"))).nanmedian().clamp(min=GAUGE_FLOOR)

    @torch.no_grad()
    def _face_step(self) -> None:
        """Before the step: each reported tensor's face share, its gain against the median share of the step's
        reported tensors (torch's median: the lower middle of an even count), clamped, EMA'd into state["face_gain"]
        (the pair's lora_down the same). With body_weight and body reports, the body share the same way against its
        own median and the two ratios' weighted geometric mean (a region without energy in any report this step is
        left out of the mean). Tensors without a report, or whose report had no energy, keep their gain. No sync."""
        if self.face_gain <= 0.0 or not self._face_e:
            return
        self._face_seen = True
        ups = list(self._face_e)
        dev = self._face_e[ups[0]][1].device
        ef = torch.stack([self._face_e[p][0].to(dev) for p in ups])
        et = torch.stack([self._face_e[p][1].to(dev) for p in ups])
        live = (et > 0.0) & torch.isfinite(et) & torch.isfinite(ef)  # (non-finite: never EMA'd into the gain)
        et_safe = et.clamp(min=GAUGE_FLOOR)
        share = ef / et_safe
        bodies = [self._face_e[p][2] for p in ups]
        if self.body_weight > 0.0 and any(b is not None for b in bodies):
            eb = torch.stack([b.to(dev) if b is not None else torch.zeros((), dtype=torch.float32, device=dev)
                              for b in bodies])
            tot = eb.sum()
            self._body_sum = tot if self._body_sum is None else self._body_sum + tot.to(self._body_sum.device)
            share_b = eb / et_safe
            lf = (share / self._median(share, live)).clamp_(min=GAUGE_FLOOR).log_()
            lb = (share_b / self._median(share_b, live)).clamp_(min=GAUGE_FLOOR).log_()
            wf = (ef.sum() > 0.0).to(torch.float32)
            wb = (eb.sum() > 0.0).to(torch.float32) * self.body_weight
            lg = (wf * lf + wb * lb) / (wf + wb).clamp(min=GAUGE_FLOOR)
            gain = lg.mul_(self.face_gain).exp_().clamp_(1.0 / self.face_gain_max, self.face_gain_max)
            gain.nan_to_num_(nan=1.0, posinf=self.face_gain_max, neginf=1.0 / self.face_gain_max)  # (never, by the
            live = live & ((wf + wb) > 0.0)  # clamps above; a NaN median comes with live all False)
        else:
            med = self._median(share, live)
            gain = (share / med).pow(self.face_gain).clamp_(1.0 / self.face_gain_max, self.face_gain_max)
        todo: Dict[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = {}
        for p, g, ok in zip(ups, gain, live):
            todo[p] = (g, ok)
            down = self._pair_down.get(p)
            if down is not None:
                todo[down] = (g, ok)
        beta = self.face_gain_beta
        for gi, group in enumerate(self.param_groups):
            for t in group["params"]:
                got = todo.get(t)
                if got is None:
                    continue
                g, ok = got
                st = self._ensure_state(gi, group, t)
                fg = st.get("face_gain")
                if fg is None:
                    fg = st["face_gain"] = torch.ones((), dtype=torch.float32, device=t.device)
                new = fg * beta + g.to(fg.device) * (1.0 - beta)
                fg.copy_(torch.where(ok.to(fg.device), new, fg))

    def face_gain_stats(self) -> Optional[Tuple[float, float, float, int]]:
        """(min, median, max, tensors) of the face-token gain over the lora_up tensors that have one (None: none).
        Syncs."""
        downs = set(self._pair_down.values())
        vals = [st["face_gain"] for p, st in self.state.items() if p not in downs and "face_gain" in st]
        if not vals:
            return None
        t = torch.stack([v.to(vals[0].device) for v in vals])
        return float(t.min()), float(t.median()), float(t.max()), len(vals)

    # ------------------------------------------------------------------ the probe-gated lookahead

    @property
    def anchor_score(self) -> Optional[float]:
        """The anchor's probe score, read from the state (None: no anchor). Syncs."""
        for st in self.state.values():
            s = st.get("anchor_score")
            if isinstance(s, torch.Tensor):
                return float(s)
        return None

    @property
    def mark(self) -> Optional[float]:
        """The progress mark (None: it is the anchor's own score, as it is unless a stage change cleared it)."""
        return self._mark

    @mark.setter
    def mark(self, value: Optional[float]) -> None:
        self._mark = None if value is None else float(value)

    @property
    def mark_pending(self) -> bool:
        """True after start_stage() until the next score has set the mark."""
        return self._mark_pending

    @mark_pending.setter
    def mark_pending(self, value: bool) -> None:
        self._mark_pending = bool(value)

    @property
    def stall(self) -> dict:
        """The miss count and the last score, for a training state saved while the trainer holds a pull back (its
        minimum steps of a timestep type): load_state_dict starts both over, and the trainer sets them again."""
        return {"misses": int(self._misses), "last": self._last_score}

    @stall.setter
    def stall(self, value: dict) -> None:
        last = value.get("last")
        self._misses = max(0, int(value.get("misses") or 0))
        self._last_score = None if last is None else float(last)

    def start_stage(self) -> None:
        """A new stage begins (the trainer changed the timestep sampling): the mark, the misses and the last score are
        cleared; the next score sets the mark, and a score above mark + band counts as progress (no miss) even when
        it is below the anchor's. The anchor is kept: it stays the pull target and is replaced only by a score above
        anchor + band."""
        self._mark = None
        self._mark_pending = True
        self._misses = 0
        self._last_score = None

    @torch.no_grad()
    def drop_anchor(self) -> None:
        """Forget the anchor (its tensors, score, the mark and the misses): the next score sets a new one. The
        trainer calls it when the scores come from another source, or a new scale starts."""
        for st in self.state.values():
            st.pop("anchor", None)
            st.pop("anchor_score", None)
        self._mark = None
        self._mark_pending = False
        self._misses = 0
        self._last_score = None

    @torch.no_grad()
    def on_probe(self, score, band: float, ema=None, weights: Optional[dict] = None, rise_band: float = 0.0,
                 lr_to: Optional[float] = None, no_pull: bool = False) -> Optional[str]:
        """After a likeness probe's decision: `score` the controller's smoothed decision score (None: the probe found
        no face, and nothing happens), `band` its noise band, `ema` the weight average the probe scored (a LoraEMA:
        its shadow is the weights that scored and follows a pull; None for the raw weights), `weights` the weights
        that scored when they are neither ({param: tensor}: a probe rendered elsewhere from an older copy, which a
        pull leaves alone). `rise_band`: "rising" needs the score above the last one by more than this (0: any
        rise). `lr_to`: an absolute lr for this pull, if it happens, instead of keel_lookahead_lr_to /
        keel_lookahead_lr (same clamping and lock handling); None or 0 keeps the settings. `no_pull`: everything goes
        on as usual (anchor, accept, mark, progress, the miss count) but where the weights would be pulled the answer
        is "hold" and the misses are kept, so the first miss after no_pull ends (and not rising) pulls at once (the
        trainer's minimum steps per timestep type). Returns what happened:
        "anchor" (the first), "accept" (a new anchor), "mark" (the first score after start_stage(): it sets the
        progress mark), "progress" (below the anchor's, but above the mark by more than the band: the mark rises, the
        misses start over, no pull), "rising" (no gain, but up since the previous probe: no pull), "hold" (a miss
        within the grace), "pull", or None with the lookahead off. The mark is the anchor's own score unless a stage
        change cleared it, so without start_stage() "progress" and "mark" never happen."""
        if not self.lookahead or score is None:
            return None
        score, band = float(score), float(band)
        last, self._last_score = self._last_score, score
        anchored = self.anchor_score
        if anchored is None:
            self._set_anchor(score, ema, weights)
            self._mark, self._mark_pending = None, False
            log.info("Keel lookahead: anchor set at %.1f%% (optimizer step %d)", score, self._steps)
            return "anchor"
        if score > anchored + band:
            self._set_anchor(score, ema, weights)
            self._mark, self._mark_pending = None, False
            self._misses = 0
            log.info("Keel lookahead: accept, anchor %.1f%% -> %.1f%% (optimizer step %d)", anchored, score,
                     self._steps)
            return "accept"
        if self._mark_pending:
            self._mark, self._mark_pending = score, False
            self._misses = 0
            log.info("Keel lookahead: progress mark set at %.1f%% (anchor %.1f%%, optimizer step %d)", score,
                     anchored, self._steps)
            return "mark"
        if self._mark is not None and score > self._mark + band:
            log.info("Keel lookahead: progress, mark %.1f%% -> %.1f%% (anchor %.1f%%, optimizer step %d)",
                     self._mark, score, anchored, self._steps)
            self._mark = score
            self._misses = 0
            return "progress"
        self._misses += 1
        if last is not None and score > last + float(rise_band):
            return "rising"
        if self._misses <= self.lookahead_grace:
            return "hold"
        if no_pull:
            log.info("Keel lookahead: a pull is due (%d probes without a gain, score %.1f%%) but waits for the "
                     "minimum steps of this timestep type", self._misses, score)
            return "hold"  # (the misses stay: the next miss after the minimum pulls)
        self._pull_back(ema, lr_to, f"after {self._misses} probes without a gain (score {score:.1f}%)")
        return "pull"

    @torch.no_grad()
    def pull_back(self, ema=None, lr_to: Optional[float] = None, why: str = "the trainer asked for it") -> bool:
        """Pull the weights toward the anchor now, whatever the score (the trainer's maximum steps of a timestep
        type): the same pull as on_probe's, by keel_lookahead_pullback (the average's shadow with it), the rate set
        (`lr_to`, else the settings', with the lock). Returns True when there was an anchor to pull toward; without
        one the weights stay, and the rate is still set. The misses and the mark start over."""
        anchored = self.anchor_score
        self._pull_back(ema, lr_to, why, anchored is not None)
        return anchored is not None

    @torch.no_grad()
    def _pull_back(self, ema, lr_to: Optional[float], why: str, weights: bool = True) -> None:
        """The pull itself (on_probe's and pull_back's): the weights (when `weights`; else only the rate is set), the
        log line, and the misses and the mark started over."""
        to = float(lr_to) if lr_to is not None and float(lr_to) > 0.0 else self.lookahead_lr_to
        locked = self._pull(ema, to, weights)
        lr_desc = f"lr to {to:g}" if to > 0.0 else f"lr x{self.lookahead_lr:g}"
        if locked:
            val_str = f"{locked[0]:g}" if len(set(locked)) == 1 else "/".join(f"{v:g}" for v in locked)
            lr_desc = f"{lr_desc}, Max lr now {val_str}"
        anchored = self.anchor_score
        if weights:
            log.info("Keel lookahead: pull toward the anchor (%.1f%%) %s: weights %.0f%% of the way back, %s "
                     "(optimizer step %d)", anchored if anchored is not None else float("nan"), why,
                     100.0 * self.lookahead_pullback, lr_desc, self._steps)
        else:
            log.info("Keel lookahead: no anchor to pull toward yet (%s): the weights stay, %s (optimizer step %d)",
                     why, lr_desc, self._steps)
        self._misses = 0
        self._mark = None  # after a pull the anchor's score is the reference again

    @torch.no_grad()
    def _set_anchor(self, score: float, ema, weights: Optional[dict] = None) -> None:
        shadow = dict(zip(ema.params, ema.shadow)) if ema is not None else {}
        if weights:
            shadow = {**shadow, **weights}
        self._refresh_group_lrs()
        for gi, group in enumerate(self.param_groups):
            for p in group["params"]:
                if not p.requires_grad or p.numel() == 0:
                    continue
                st = self._ensure_state(gi, group, p)
                src = shadow.get(p, p)
                a = st.get("anchor")
                if isinstance(a, torch.Tensor) and a.shape == p.shape and a.dtype == torch.float32:
                    a.copy_(src)
                else:
                    st["anchor"] = src.detach().to(p.device, torch.float32, copy=True)
                st["anchor_score"] = torch.tensor(score, dtype=torch.float32, device=p.device)

    @torch.no_grad()
    def _pull(self, ema, lr_to: Optional[float] = None, weights: bool = True) -> List[float]:
        """Move every anchored tensor toward its anchor and set the rates (`weights` False, with no anchor: only the
        rates, on every tensor that has state). Returns the locked Max lr per group (empty without the lock)."""
        pull = self.lookahead_pullback
        lr_to = self.lookahead_lr_to if lr_to is None else float(lr_to)
        shadow = dict(zip(ema.params, ema.shadow)) if ema is not None else {}
        locked_vals: List[float] = []
        for group in self.param_groups:
            lo, hi = float(group["min_lr"]), float(group["max_lr"])
            target = min(max(lr_to, lo), hi) if lr_to > 0.0 else 0.0
            top_lr: Optional[torch.Tensor] = None  # the group's highest rate after the pull (Automagic 5: a rate per pool)
            for p in group["params"]:
                st = self.state.get(p)
                a = st.get("anchor") if st else None
                if weights and not isinstance(a, torch.Tensor):
                    continue
                if not weights and not st:
                    continue
                if weights:
                    p.copy_(torch.lerp(p.detach().to(torch.float32), a, pull))
                    # Automagic 5's step memory (since 4.160.0): its recent moves describe the path the pull just
                    # took back, so they shrink with it (cleared by a full pull), and the bf16 rounding remainder
                    # belonged to the weights before the pull (it is transient: the next step starts a new one)
                    ms = st.get("move_scale")
                    if isinstance(ms, torch.Tensor):
                        ms.mul_(1.0 - pull)
                        self._shrink_history(st, 1.0 - pull)  # (Keel 5's history gate warms up again)
                    st.pop("kahan_rem", None)
                    s = shadow.get(p)
                    if s is not None:
                        s.lerp_(a.to(s.device), pull)  # (the average may be in system memory: LoraEMA ema_on_cpu)
                lr = st.get("lr")
                if isinstance(lr, torch.Tensor):
                    if lr_to > 0.0:
                        lr.fill_(target)
                    else:
                        lr.mul_(self.lookahead_lr).clamp_(min=lo, max=hi)
                    top_lr = lr if top_lr is None else torch.maximum(top_lr, lr.to(top_lr.device))
            if self.lookahead_lock and top_lr is not None:
                locked = min(target if lr_to > 0.0 else float(top_lr), hi)
                group["max_lr"] = locked
                locked_vals.append(locked)
                for p in group["params"]:
                    st = self.state.get(p)
                    if not st:
                        continue
                    cur_lock = st.get("locked_max_lr")
                    if isinstance(cur_lock, torch.Tensor) and cur_lock.dim() == 0 and cur_lock.dtype == torch.float32:
                        cur_lock.fill_(locked)
                    else:
                        st["locked_max_lr"] = torch.tensor(locked, dtype=torch.float32, device=p.device)
        return locked_vals

    # ------------------------------------------------------------------ the preconditioner

    @torch.no_grad()
    def precondition(self) -> None:
        """The gauge preconditioner (and the cautious mask) on every pair's accumulated gradient, in place. step()
        calls it; calling it earlier (after the trainer's clipping) is the same, as step() then finds the gradients
        already done (a flag, cleared by step())."""
        if getattr(self, "_preconditioned", False) or not self.gauge or not self.pairs:
            return
        self._preconditioned = True
        self._kept, self._seen = batched_gauge_precondition(self.pairs, self.gauge_eps, self.cautious)

    def cautious_share(self) -> Optional[float]:
        """The share of the preconditioned elements the cautious mask kept on the last step (None: no pair had a
        gradient, or the mask is off). Reads the counts back from the GPU."""
        if self._kept is None or self._seen is None:
            return None
        seen = float(self._seen)
        return float(self._kept) / seen if seen > 0 else None

    # ------------------------------------------------------------------ the periodic log

    def _log_periodic(self) -> None:
        if self.cautious and self._kept is not None:
            self._share_acc = _add_share(self._share_acc, self._kept, self._seen)
        if self._steps % LOG_EVERY:
            return
        mean, steps = _read_shares(self._share_acc)
        self._share_acc = None
        if steps:
            log.info("Keel: the cautious mask kept %.1f%% of the gauge-preconditioned gradient elements over the last "
                     "%d steps", 100.0 * mean, steps)
        if self.bands > 1:
            stats = self.band_stats()
            if stats is not None:
                rel, counts = stats
                log.info("Keel bands: gradient RMS per band relative to the tensor's overall (mean over tensors) %s; "
                         "steps seen per band %s", " ".join(f"{r:.2f}" if c else "-" for r, c in zip(rel, counts)),
                         " ".join(str(c) for c in counts))
        mean = self.gate_mean()
        if mean is not None:
            log.info("Keel: consensus gate mean %.3f over the last %d steps (%.1f gradients per step)", mean,
                     self._gate_steps, self._gate_votes / max(1, self._gate_steps))
        if self.face_gain > 0.0:
            stats = self.face_gain_stats()
            if stats is not None:
                lo, med, hi, n = stats
                log.info("Keel: face-token gain over %d LoRA pairs: min %.2f median %.2f max %.2f", n, lo, med, hi)
                if self.body_weight > 0.0 and not self._body_seen:
                    if self._body_sum is not None and float(self._body_sum) > 0.0:
                        self._body_seen = True
                    else:
                        self._note("body", "Keel: the body share has had no body energy yet (region maps without a "
                                   "person: cached before person masks were needed? set recache, or check "
                                   "body_backend): the gain follows the face alone")
            elif not self._face_seen:
                self._note("face", "Keel: the face-token gain has had no report (no region maps with a face%s, or a "
                           "loop without the face tap: a replica, the parallel race): the gain is 1",
                           " or a person" if self.body_weight > 0.0 else "")
        self._gate_sum.clear()
        self._gate_n = 0
        self._gate_votes = 0
        self._gate_steps = 0

    # ------------------------------------------------------------------ optimizer API

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:  # the closure makes the gradients: before the preconditioner, as in the parent
            with torch.enable_grad():
                loss = closure()
        self.gather()
        self._bands_step()
        self._face_step()
        self.precondition()
        self._preconditioned = False
        self._consensus_step_notes()
        try:
            super().step()
        finally:
            self.update_gain = None
            self._armed = False
            self._hooked = False
            self._agree.clear()
            self._votes.clear()
            self._mag.clear()
            self._pw.clear()
            self._cnt.clear()
            self._face_e.clear()
        self._steps += 1
        self._log_periodic()
        return loss

    def load_state_dict(self, state_dict):
        # The parent casts every fp state tensor to the param dtype: the band statistics, the anchor and the locked
        # max_lr come back from the saved fp32 values. The band statistics start fresh when their geometry no longer
        # matches (keel_bands changed on resume); the anchor is dropped when its shape does not match or the lookahead
        # is off.
        exact = {k: self._saved_fp32(state_dict, k)
                 for k in ("band_ms", "band_n", "anchor", "anchor_score", "face_gain", "locked_max_lr")}
        super().load_state_dict(state_dict)
        self._misses = 0
        self._last_score = None
        self._mark, self._mark_pending = None, False  # the trainer restores them from its own state key
        self._face_e.clear()
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if st is None:
                    continue
                if "band_ms" in st:
                    ms, n = exact["band_ms"].get(p), exact["band_n"].get(p)
                    if (ms is not None and n is not None and ms.numel() == self.bands + 1
                            and n.numel() == self.bands + 1):
                        st["band_ms"], st["band_n"] = ms, n
                    else:
                        st.pop("band_ms", None)
                        st.pop("band_n", None)
                if "anchor" in st or "anchor_score" in st:
                    a, s = exact["anchor"].get(p), exact["anchor_score"].get(p)
                    if self.lookahead and a is not None and s is not None and a.shape == p.shape:
                        st["anchor"], st["anchor_score"] = a, s
                    else:
                        st.pop("anchor", None)
                        st.pop("anchor_score", None)
                if "face_gain" in st:
                    fg = exact["face_gain"].get(p)
                    if self.face_gain > 0.0 and fg is not None and fg.dim() == 0:
                        st["face_gain"] = fg
                    else:
                        st.pop("face_gain", None)
                if "locked_max_lr" in st:
                    lk = exact["locked_max_lr"].get(p)
                    if lk is not None and lk.dim() == 0:
                        st["locked_max_lr"] = lk
                    else:
                        st.pop("locked_max_lr", None)
        self.sync_lock()
        self._refresh_band_gains()

    @torch.no_grad()
    def sync_lock(self) -> None:
        """Make each group's max_lr agree with the lock in its state (Pull lowers Max lr): the constructor's ceiling,
        lowered to the smallest locked_max_lr the group's params carry, with the lr mirrors clamped to it in place.
        With the lock off a saved lock is dropped (constructor settings win on a resume). Called after a load and
        after a race relay copied another optimizer's state in."""
        ceiling = float(self.defaults["max_lr"])
        for group in self.param_groups:
            group["max_lr"] = ceiling
            locks = []
            for p in group["params"]:
                st = self.state.get(p)
                if not st or "locked_max_lr" not in st:
                    continue
                if not self.lookahead_lock:
                    st.pop("locked_max_lr", None)
                    continue
                locks.append(float(st["locked_max_lr"]))
            if not locks:
                continue
            lo = float(group["min_lr"])
            locked = max(min(min(locks), ceiling), lo)
            group["max_lr"] = locked
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                st["locked_max_lr"] = torch.tensor(locked, dtype=torch.float32, device=p.device)
                lr = st.get("lr")
                if isinstance(lr, torch.Tensor):
                    lr.clamp_(min=lo, max=locked)


class Keel3(_KeelMixin, Automagic3):
    """Keel on Automagic 3 (optimizer: keel3, and keel3_fb with the body share and the magnitude vote): the same
    mechanisms on Automagic 3's lr controller, whose vote is the extremes-only one (all H signs agree: up, perfect
    alternation: down), with no sensitivity balance and no vote bound. Parameters: _KeelMixin's, beyond Automagic
    3's. With every switch off it is Automagic 3 exactly (test_keel asserts it bitwise).

    Automagic 3 keeps one lr mirror per parameter, all nudged alike; the group lr this class tracks (_group_lr) is
    the first mirror's, re-read at every step, so a state that was loaded, moved by a race or copied by a relay is
    seen, and a parameter that joins late starts at the group's adapted lr."""

    _BASE_NAME = "Automagic 3"

    def _rebuild_group_index(self) -> None:
        super()._rebuild_group_index()
        self._group_lr: List[Optional[torch.Tensor]] = [None] * len(self.param_groups)

    def add_param_group(self, param_group: dict) -> None:
        super().add_param_group(param_group)
        if hasattr(self, "_group_lr"):  # after construction: size the per-group lists for the new group
            self._rebuild_group_index()
            self._refresh_group_lrs()

    def _refresh_group_lrs(self) -> None:
        # The first mirror of each group is its lr.
        for gi, group in enumerate(self.param_groups):
            cur = None
            for p in group["params"]:
                st = self.state.get(p)
                if st and "lr" in st:
                    cur = st["lr"]
                    break
            if cur is not None and cur is not self._group_lr[gi]:
                self._unify_lrs(group, cur)
            self._group_lr[gi] = cur

    def _unify_lrs(self, group: dict, first: torch.Tensor) -> None:
        # The mirrors were replaced since the last step (a load, a race move, a relay): one value again, their median.
        mirrors = [st["lr"] for p in group["params"] if (st := self.state.get(p)) and "lr" in st]
        if len(mirrors) < 2:
            return
        dev = first.device
        med = torch.stack([t if t.device == dev else t.to(dev) for t in mirrors]).median()
        by_dev: dict = {}
        for t in mirrors:
            by_dev.setdefault(t.device, []).append(t)
        for d, ts in by_dev.items():
            torch._foreach_copy_(ts, [med if med.device == d else med.to(d)] * len(ts))

    def _init_state(self, p: torch.Tensor, group: dict) -> None:
        super()._init_state(p, group)
        gi = self._param_group_index.get(p)
        if gi is None:
            return
        if self._group_lr[gi] is None:
            self._refresh_group_lrs()
        cur = self._group_lr[gi]
        if cur is not None:  # a parameter joining late starts at the group's adapted lr, not the configured one
            st = self.state[p]
            st["lr"] = cur.detach().to(p.device, torch.float32, copy=True).clamp_(min=group["min_lr"],
                                                                                max=group["max_lr"])

    def step(self, closure=None):
        self._refresh_group_lrs()  # the mirrors may have been replaced since the last step (a race relay)
        return super().step(closure)

    def load_state_dict(self, state_dict):
        # A state saved by the removed Automagic 4 / Keel carries a sensitivity reference nothing reads now: drop it.
        super().load_state_dict(state_dict)
        for st in self.state.values():
            st.pop("sens_ref", None)


def _median_into(mirrors: List[torch.Tensor]) -> None:
    """Every mirror set to the median of their values, in place (per device, without a host sync)."""
    if len(mirrors) < 2:
        return
    dev = mirrors[0].device
    med = torch.stack([t if t.device == dev else t.to(dev) for t in mirrors]).median()
    by_dev: dict = {}
    for t in mirrors:
        by_dev.setdefault(t.device, []).append(t)
    for d, ts in by_dev.items():
        torch._foreach_copy_(ts, [med if med.device == d else med.to(d)] * len(ts))


class Keel5(_KeelMixin, Automagic5):
    """Keel on Automagic 5 (optimizer: keel5, and keel5_fb with the body share and the magnitude vote): the same
    mechanisms on Automagic 5's step (a Householder-rotated Adafactor normalised to unit RMS per tensor) and its lr
    controller (the pooled cosine between the raw gradient and each element's recent moves, an lr per vote pool).
    Parameters: _KeelMixin's, beyond Automagic 5's. With every switch off it is Automagic 5 exactly (test_keel
    asserts it bitwise). The consensus gate and the face-token gain multiply the unit-RMS update before it enters the
    recent moves, so the controller sees the gated step; the band weight multiplies it after (a step size only).
    `history` (keel_history) is the history gate, Automagic 5's own hook and after the recent moves too: 0 = off.

    Automagic 5 keeps one lr per vote pool (a param group split into its 1-D tensors and depth chunks of its
    matrices), mirrored on every parameter of the pool. The mixin's group lr (_group_lr) is the group's first mirror,
    used for the bookkeeping only; a pool whose mirrors were replaced since the last step (a load, a race move, a
    relay) is set to one value again, their median, and a parameter that joins late starts at its pool's lr."""

    _BASE_NAME = "Automagic 5"

    def __init__(self, params, *args, history: float = 0.0, **kwargs):
        if not 0.0 <= history <= 1.0:
            raise ValueError(f"history ({history}) must be within [0, 1]")
        self.history = float(history)
        self._hist_sum: Dict[torch.device, torch.Tensor] = {}  # the history gate's element sum since the last log line
        self._hist_n = 0
        super().__init__(params, *args, **kwargs)
        if self.history > 0.0:
            window = round(1.0 / (1.0 - self.move_decay))
            log.info("Keel: history gate %g: elements whose recent moves look like noise step at %.2f of their size; "
                     "off for the first %d steps, full strength from step %d", self.history,
                     1.0 - self.history + self.history * NOISE_GATE, window, 2 * window)

    def _note_history(self, gate_sum: torch.Tensor, count: int) -> None:
        acc = self._hist_sum.get(gate_sum.device)
        self._hist_sum[gate_sum.device] = gate_sum.detach().clone() if acc is None else acc.add_(gate_sum)
        self._hist_n += count

    def history_mean(self) -> Optional[float]:
        """The history gate's mean over the elements stepped with it since the last log line (None: none yet). Reads
        it back from the GPU."""
        if not self._hist_n:
            return None
        return sum(float(t) for t in self._hist_sum.values()) / self._hist_n

    def _rebuild_group_index(self) -> None:
        super()._rebuild_group_index()
        self._group_lr: List[Optional[torch.Tensor]] = [None] * len(self.param_groups)
        self._pool_first: List[Optional[torch.Tensor]] = [None] * len(self._pools)

    def add_param_group(self, param_group: dict) -> None:
        super().add_param_group(param_group)
        if hasattr(self, "_group_lr"):  # after construction: the pools and the per-group lists for the new group
            self._rebuild_group_index()
            self._refresh_group_lrs()

    @staticmethod
    def _first_lr(params, state) -> Optional[torch.Tensor]:
        for p in params:
            st = state.get(p)
            if st and "lr" in st:
                return st["lr"]
        return None

    def _refresh_group_lrs(self) -> None:
        for pi, (_, pool_params, _, _) in enumerate(self._pools):
            cur = self._first_lr(pool_params, self.state)
            if cur is not None and cur is not self._pool_first[pi]:
                _median_into([st["lr"] for p in pool_params if (st := self.state.get(p)) and "lr" in st])
            self._pool_first[pi] = cur
        for gi, group in enumerate(self.param_groups):
            self._group_lr[gi] = self._first_lr(group["params"], self.state)

    def _init_state(self, p: torch.Tensor, group: dict) -> None:
        super()._init_state(p, group)
        pi = self._param_pool_index.get(p)
        if pi is None:
            return
        cur = None
        for q in self._pools[pi][1]:  # a parameter joining late starts at its pool's adapted lr
            st = self.state.get(q)
            if q is not p and st and "lr" in st:
                cur = st["lr"]
                break
        if cur is not None:
            self.state[p]["lr"] = cur.detach().to(p.device, torch.float32, copy=True).clamp_(min=group["min_lr"],
                                                                                            max=group["max_lr"])

    def _sign_mask(self, p: torch.Tensor) -> bool:
        # The cautious mask (since 4.160.0) also on Automagic 5's final update: its Householder rotation can flip an
        # element's sign after the gauge-level mask, so the mask is applied again where the direction is final
        return self.cautious

    def _note_sign_mask(self, kept: torch.Tensor, seen: torch.Tensor) -> None:
        if self._final_kept is None:
            self._final_kept, self._final_seen = kept.to(torch.float32), seen.to(torch.float32)
        else:
            self._final_kept += kept.to(self._final_kept.device, torch.float32)
            self._final_seen += seen.to(self._final_seen.device, torch.float32)

    def final_mask_share(self) -> Optional[float]:
        """The share of the elements with a gradient that the final-update cautious mask kept on the last step
        (None: the mask is off or nothing had a gradient). Reads the counts back from the GPU."""
        kept, seen = getattr(self, "_final_kept", None), getattr(self, "_final_seen", None)
        if kept is None or seen is None:
            return None
        seen_f = float(seen)
        return float(kept) / seen_f if seen_f > 0 else None

    def _log_periodic(self) -> None:
        if self.cautious:
            if self._final_kept is not None:
                self._final_acc = _add_share(getattr(self, "_final_acc", None), self._final_kept, self._final_seen)
            if self._steps % LOG_EVERY == 0:
                mean, steps = _read_shares(getattr(self, "_final_acc", None))
                self._final_acc = None
                if steps:
                    log.info("Keel: the cautious mask kept %.1f%% of Automagic 5's final update elements over the "
                             "last %d steps", 100.0 * mean, steps)
        if self._steps % LOG_EVERY == 0:
            mean = self.history_mean()
            if mean is not None:
                log.info("Keel: history gate mean %.3f (1 = every element at its full step) since the last such line",
                         mean)
            self._hist_sum.clear()
            self._hist_n = 0
        super()._log_periodic()

    def step(self, closure=None):
        self._refresh_group_lrs()  # the mirrors may have been replaced since the last step (a race relay)
        self._final_kept = self._final_seen = None  # this step's final-update mask counts
        return super().step(closure)
