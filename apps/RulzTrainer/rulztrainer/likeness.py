"""Likeness probes and controller for character LoRAs.

Every `probe_every` steps the trainer renders one headshot and/or one full-body probe image (fixed seeds, small
size, turbo LoRA) and scores it against the face / body references. The controller smooths those scores
(EMA) and acts on them:

  * best checkpoint + early stop   keep `<job>_best.safetensors` at the best smoothed combined score and stop
                                   after `likeness_patience` probes without improvement
  * resolution step-up             with `resolution_step_up`, train the lowest selected resolution first; after
                                   `step_up_patience` probes without a new per-stage best move to the next
                                   resolution, and after `step_up_stop_patience` such probes at the highest
                                   one stop training (replaces `likeness_patience` in that mode). With
                                   `step_up_holdout` the held-out photos' subject score (regionsweep.py) decides both
                                   instead, and the probes only take over if those sweeps fail
  * bounded lr multiplier          hill-climb a factor on the inner optimizer's lr (works with AdamW-style
                                   optimizers through the scheduler and with Automagic 3/4 through their lr tensors)
  * face / body curriculum         when the face lags the body (or vice versa), sample close-up dataset images
                                   more often and shift the timestep distribution toward lower (detail) or
                                   higher (structure) noise

Scores. The face score is an ArcFace cosine (a stranger ~10-25, the references against each other ~60-80); the
body score a DINOv2 cosine of the body window (bodysim.body_window; a stranger ~80, the references ~85-90) or a
proportion match (every human ~80, the references ~90-96). Raw, they live on different scales: a 0.7 / 0.3 average
is really ~93% face, and "the face lags the body" is always true. With `likeness_normalize` (the default) each score
is first mapped onto one scale, 0 = what a stranger scores (the step-0 probe: the base model without the LoRA,
rendered with at least `probe_floor_seeds` seeds, or a default) and 100 = what a typical reference scores against
the others (reference_ceiling: the median of each reference's best match, or a default), capped at 100. Each scale
is then stretched (`face_scale_span` / `body_scale_span`, 1.35: its 100 sits 1.35x as far above the stranger as the
references do) and curved (`face_scale_curve` / `body_scale_curve`, 1.5: the score is the position on that scale
raised to this power), so the references' own level reads about 64 on both and the score still has room to grow past
it. Both raw scores saturate near the references' level: an ArcFace cosine because a decent likeness already reaches
it, a DINOv2 cosine because a probe that copies the photos' outfit and setting matches them better than the
references, in their varied outfits, match each other. With the face alone stretched (until v2.1.3) the body read 100
while the face, for pictures that looked equally close, read 50-60. The combined score, the noise band, the curriculum, the lr control and the best / stop / race decisions all run on those.

Anchored body score. body_score "anchored" (bodyanchor.py) is measured from the base model toward the references
already: 0 = the step-0 probe's body renders, 100 = the references' mean, linear. Its scale is that, as it is (floor
0, ceiling 100, no span, no curve): it does not saturate, and a probe in one fixed outfit and scene stays well below the
references' mean, so curving it would squash the differences between runs.

Gold face score. A run that trains against ArcFace (the reward stage, the identity loss on its arcface backend,
identity alignment) can raise the ArcFace score without raising the likeness: the score it is judged by is the one it
optimizes. With `face_gold` the probes also score each face with AdaFace (adaface.py; or FaceNet), which nothing trains on, on its
own scale (its own step-0 floor and reference ceiling, the face's span and curve). With `face_gold_select` (the
default) the gold face takes the ArcFace face's place in the combined score that picks the best checkpoint, stops
early, steps up the resolution and ranks a race (and in the per-seed scores paired race drops use); the lr control
and the curriculum keep ArcFace. The records keep both, so their gap shows when ArcFace runs ahead.

The controller never touches the loss; it only steers sampling, lr and when to stop.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import clarity

log = logging.getLogger("rulztrainer")


def combine(face, body, face_weight: float, body_weight: float):
    parts = [(v, w) for v, w in ((face, face_weight), (body, body_weight)) if v is not None and w > 0]
    if not parts:
        return None
    return sum(v * w for v, w in parts) / sum(w for _, w in parts)


# the raw-score scale each probe kind is normalized on: floor = a stranger's score (replaced by the step-0 probe when
# there is one), ceiling = the references' own self-similarity (replaced by the measured one when there are 2+ refs)
FLOOR_DEFAULT = {"face": 20.0, "body": 80.0, "gold": 15.0}
# body: a window's references ~85-90, proportions ~90-96; gold (FaceNet VGGFace2): the same person ~60-80
CEILING_DEFAULT = {"face": 75.0, "body": 90.0, "gold": 70.0}
MIN_SPAN = {"face": 10.0, "body": 8.0, "gold": 10.0}  # the ceiling stays at least this far above the floor (raw points)
# ... and at least this share of the way from the floor to a perfect 100: a body ceiling (the references' typical best
# match among themselves) that sits barely above the base model's step-0 score is no measure of a likeness, and a few
# points of copied outfit then read 100 (a real run: floor 73.3, ceiling 81.3)
MIN_ROOM_SHARE = {"face": 0.0, "body": 0.5, "gold": 0.0}
# matching the references better than a typical one of them does is no more likeness (a probe that copies one photo
# reads higher), so the scale stops at 100
NORM_MAX = 100.0
# both raw scores saturate (see the module docstring): each scale is stretched by its SPAN_DEFAULT and curved by its
# CURVE_DEFAULT (config: face_scale_span / _curve, body_scale_span / _curve; 1 and 1 give the plain linear scale)
FACE_SPAN_DEFAULT = BODY_SPAN_DEFAULT = 1.35
FACE_CURVE_DEFAULT = BODY_CURVE_DEFAULT = 1.5
ANCHORED_BODY_SCALE = (0.0, 100.0)  # body_score anchored: (floor, ceiling) by construction, linear


def anchored_body(cfg) -> bool:
    return getattr(cfg, "body_score", "") == "anchored"


def body_shape(cfg) -> tuple[float, float]:
    """(span, curve) of the body scale: body_scale_span / _curve, or 1 and 1 for the anchored body score."""
    if anchored_body(cfg):
        return 1.0, 1.0
    return (float(getattr(cfg, "body_scale_span", BODY_SPAN_DEFAULT)),
            float(getattr(cfg, "body_scale_curve", BODY_CURVE_DEFAULT)))


def reference_ceiling(embs, usable=None) -> float | None:
    """The references' typical best match, the 100 of the normalized scale: each reference's best cosine against
    the others (the statistic a probe is scored with), the median over the usable ones (all of them when fewer than
    two are usable). The median, not the mean: hard references (a face turned away, one cut off by the frame) pulled
    the mean below what a clean probe of the same person scores, and on a real run a typical probe read 108%."""
    import numpy as np

    e = np.asarray(embs, dtype=np.float32)
    if e.ndim != 2 or len(e) < 2:
        return None
    sims = e @ e.T
    np.fill_diagonal(sims, -np.inf)
    best = sims.max(axis=1)
    if usable is not None:
        keep = np.asarray(usable, dtype=bool)
        if int(keep.sum()) >= 2:
            best = best[keep]
    return float(np.median(best))


def mean_of(values) -> float | None:
    """The mean of the scored values (None: unscored), None when there are none."""
    vals = [v for v in values or [] if v is not None]
    return sum(vals) / len(vals) if vals else None


def combine_seeds(face: list, body: list, face_weight: float, body_weight: float) -> list:
    """Each seed's face and body combined (a probe without one kind of prompt counts the other kind alone)."""
    n = max(len(face), len(body))
    return [combine(face[k] if k < len(face) else None, body[k] if k < len(body) else None, face_weight, body_weight)
            for k in range(n)]


def probe_seed_count(cfg, step: int) -> int:
    """Seeds a probe renders: probe_seeds, and at least probe_floor_seeds for the step-0 probe that sets the zero of
    the normalized scale. A seed's luck does not stay paired across a run (on a real run the two probe seeds' gap
    flipped sign once the LoRA learned), so more seeds at step 0 steady the zero; later probes keep probe_seeds
    (the same first seeds)."""
    n = max(1, int(getattr(cfg, "probe_seeds", 1) or 1))
    if step == 0 and getattr(cfg, "likeness_normalize", True):
        n = max(n, int(getattr(cfg, "probe_floor_seeds", 0) or 0))
    return n


def normalize(value, floor: float, ceiling: float, curve: float = 1.0):
    """A raw score as a percent of the way from `floor` (0) to `ceiling` (100), raised to `curve` (above 1: a slower
    start, so a score that saturates early reads lower), clipped to 0..NORM_MAX."""
    if value is None:
        return None
    t = max(0.0, (value - floor) / (ceiling - floor))
    return min(NORM_MAX, 100.0 * t ** curve)


@dataclass
class ProbeRecord:
    step: int
    face: float | None
    body: float | None
    combined: float | None
    face_ema: float | None
    body_ema: float | None
    combined_ema: float | None
    lr_factor: float
    face_bias: float
    best: float | None
    best_step: int | None
    since_improve: int
    images: list[str] = field(default_factory=list)
    stage: int = 0  # resolution stage index (resolution_step_up)
    stage_best: float | None = None
    stage_since_improve: int = 0
    # normalized scores (likeness_normalize): 0 = a stranger, 100 = the references; combined* are on this scale too
    face_norm: float | None = None
    body_norm: float | None = None
    face_norm_ema: float | None = None
    body_norm_ema: float | None = None
    scale: dict = field(default_factory=dict)  # {"face": [floor, ceiling], "body": [...], "curve": {...}} raw points
    # each seed's own score, in seed order (None: that render went unscored), raw and normalized; combined_seeds is
    # each seed's face and body combined, unsmoothed: what paired race decisions and likeness_stats work on
    face_seeds: list = field(default_factory=list)
    body_seeds: list = field(default_factory=list)
    face_norm_seeds: list = field(default_factory=list)
    body_norm_seeds: list = field(default_factory=list)
    combined_seeds: list = field(default_factory=list)
    # the held-out gold face score (face_gold), raw and normalized, smoothed and per seed; gold_select: it replaced
    # ArcFace in combined / combined_ema / combined_seeds, and arc_combined_ema is the ArcFace one
    gold: float | None = None
    gold_ema: float | None = None
    gold_norm: float | None = None
    gold_norm_ema: float | None = None
    gold_seeds: list = field(default_factory=list)
    gold_norm_seeds: list = field(default_factory=list)
    gold_select: bool = False
    arc_combined_ema: float | None = None
    gold_name: str = ""  # the gold recognizer: adaface / facenet ("" with no gold, and in records before 3.14.0: FaceNet)
    # what the face and body scores measured (face_model's InsightFace pack, body_score), so a reader of the run's scale
    # (the ComfyUI likeness nodes) applies it only to the same kind of score; "" with no such score, and in records
    # before 3.19.0 (buffalo_l, body unknown)
    face_model: str = ""
    body_score: str = ""
    # the copy check (copy_check, copycheck.py), logged only: the highest SSCD match of this probe's renders among the
    # training photos, that photo, and the photos' own typical best match among themselves
    copy: float | None = None
    copy_of: str = ""
    copy_baseline: float | None = None
    # the body probe's framing: its renders, and how many of them showed no measurable body (the body scorer found
    # nothing from shoulders to hips: a head-and-shoulders picture where a body was asked for)
    body_probes: int = 0
    body_missing: int = 0
    # likeness_framing: `body` counts the renders that lost their body as zero; this is what the body scorer measured
    # on the renders that do show one (None: nothing was lost and nothing capped, the two are the same)
    body_measured: float | None = None
    # the prompt check (promptcheck.tally): per checked prompt how many renders kept its frame and how many drifted
    # from the step-0 probe's, and the kept / drift share of the prompt that drifted most ({}: nothing was checked)
    prompt_check: dict = field(default_factory=dict)
    best_held: bool = False  # likeness_best_min_kept kept this probe from setting a new best
    # logged only (after the ai-toolkit fork's identity eval): each raw score's place between the step-0 floor (0) and
    # the references' own level (1), unclipped and unstretched; above 1 the probe matches the references better than
    # they match each other, which the capped normalized score hides (a memorization watch, beside the copy check)
    face_over: float | None = None
    body_over: float | None = None
    gold_over: float | None = None
    # where this probe's pictures were rendered once remote render is on ("instance", or "<host> <gpu>" of the helper
    # on the user's PC); "" without it and in records before it
    rendered_on: str = ""
    # clarity (clarity.py): how sharp the probe pictures are, logged only and never read by a decision. The step mean of
    # the index per kind (None: nothing measured, and in records before 4.106.0), the index per picture in seed order
    # ({"face": [index | None], "body": [...]}) and [raw Laplacian variance, contrast, area] per picture
    face_clarity: float | None = None
    body_clarity: float | None = None
    clarity_seeds: dict | None = None
    clarity_detail: dict | None = None


# what a training state keeps of the controller (ceilings and shapes come back from the references and the config)
RESUME_FIELDS = ("floor", "face_ema", "body_ema", "gold_ema", "has_gold", "combined_ema", "arc_combined_ema",
                 "prev_combined", "best", "best_step", "since_improve", "progress", "lr_factor", "face_bias",
                 "n_probes", "last_step", "last_seeds", "stage", "stage_best", "stage_since_improve", "face_best",
                 "face_drop_count", "id_loss_vetoed", "part_best", "check_ref", "last_drift", "last_kept",
                 "body_ref_share")


class LikenessController:
    def __init__(self, cfg, face_ceiling: float | None = None, body_ceiling: float | None = None,
                 gold_ceiling: float | None = None):
        """face_ceiling / body_ceiling / gold_ceiling: the references' self-similarity in raw percent (None: the
        default)."""
        self.cfg = cfg
        self.normalize = bool(getattr(cfg, "likeness_normalize", True))
        self.anchored_body = anchored_body(cfg)
        if self.anchored_body:  # its scale is fixed by construction (the module docstring)
            body_ceiling = ANCHORED_BODY_SCALE[1]
        self.ceiling = {"face": face_ceiling if face_ceiling is not None else CEILING_DEFAULT["face"],
                        "body": body_ceiling if body_ceiling is not None else CEILING_DEFAULT["body"],
                        "gold": gold_ceiling if gold_ceiling is not None else CEILING_DEFAULT["gold"]}
        self.floor = {"face": None, "body": None, "gold": None}  # None: the default, until a step-0 probe sets it
        span, curve = body_shape(cfg)
        self.span = {"face": float(getattr(cfg, "face_scale_span", FACE_SPAN_DEFAULT)), "body": span}
        self.curve = {"face": float(getattr(cfg, "face_scale_curve", FACE_CURVE_DEFAULT)), "body": curve}
        self.face_ema = None
        self.body_ema = None
        self.gold_ema = None
        self.has_gold = False  # a probe brought gold scores (the face scorer has the held-out recognizer)
        self.combined_ema = None
        self.arc_combined_ema = None  # the combined score with the ArcFace face (= combined_ema without gold)
        self.prev_combined = None
        self.best = None
        self.best_step = None
        self.since_improve = 0
        self.progress = None  # the smoothed score of the latest probe that counted as progress (beat it by the band)
        self.lr_factor = 1.0
        self.face_bias = 0.0
        self.stopped = False
        self.hold_stops = False  # the trainer holds the early stops back (Keel's lookahead has a timestep switch to
        #                          come): the counts go on, but they end nothing; nothing else here changes
        self.count_after = -1  # a probe of this step or earlier (one that comes in late, from before a timestep
        #                        switch) is recorded, but is no count toward an early stop
        self.n_probes = 0
        self.last_step: int | None = None  # the step of the latest probe (the configuration's own, in a race)
        self.last_clarity: dict | None = None  # the latest probe's clarity fields and step (clarity.py; logged only)
        self.last_seeds: list = []  # the latest probe's combined score per seed (normalized, unsmoothed)
        # resolution step-up: stage index into cfg.training_sides(), per-stage best and stall counter
        self.step_up = bool(getattr(cfg, "resolution_step_up", False))
        self.n_stages = len(cfg.training_sides()) if hasattr(cfg, "training_sides") else 1
        self.stage = 0
        self.stage_best = None
        self.stage_since_improve = 0
        self.pulls_step_up = False  # set by the trainer: Keel's lookahead pulls step up the resolution
        #                             (keel_lookahead_step_up), so a stall here steps up nothing (the stop at the
        #                             highest stage is unchanged)
        self.sweeps_step_up = False  # set by the trainer: the held-out sweeps step up the resolution and stop the run
        #                              at the highest (step_up_holdout), so a stall here does neither; the counts go on,
        #                              and decide again if the sweeps fail
        # identity-loss guard: face EMA best and consecutive probes far below it
        self.face_best = None
        self.face_drop_count = 0
        self.id_loss_vetoed = False
        # best face / body checkpoints (likeness_track_best_face / _body): {kind: (smoothed score, step)}
        self.part_best: dict[str, tuple[float, int]] = {}
        # the prompt check: the step-0 probe's verdicts per checked prompt (the reference later probes are compared
        # with), and the latest probe's drift and kept share (None: nothing counted)
        self.check_ref: dict = {}
        self.last_drift: float | None = None
        self.last_kept: float | None = None
        # likeness_framing: the share of the body probe's renders that showed a measurable body at the first probe
        # that had any (later probes are counted against it), None until then
        self.framing = bool(getattr(cfg, "likeness_framing", True))
        self.body_ref_share: float | None = None

    def prompt_check(self, step: int, seeds: dict | None) -> dict:
        """The prompt check of one probe from its renders' frames (seeds["frames"], promptcheck.frame_of per render):
        the step-0 probe becomes the reference, every later one is counted against it. {} without frames."""
        from . import promptcheck

        frames = (seeds or {}).get("frames") or {}
        if not frames:
            self.last_drift = self.last_kept = None
            return {}
        specs = promptcheck.checks(self.cfg)
        if step == 0 and not self.check_ref:
            self.check_ref = promptcheck.reference(specs, frames)
            check = promptcheck.tally(specs, frames, None, base=True)
        else:
            check = promptcheck.tally(specs, frames, self.check_ref or None)
        self.last_drift, self.last_kept = check.get("drift_share"), check.get("kept_share")
        return check

    def enter_stage(self, stage: int) -> None:
        """Start a resolution stage: the next probe becomes that stage's baseline."""
        self.stage = max(0, min(stage, self.n_stages - 1))
        self.stage_best = None
        self.stage_since_improve = 0

    @property
    def gold_select(self) -> bool:
        """The gold face replaces ArcFace's in the decisions (face_gold_select, once probes bring gold scores)."""
        return self.has_gold and bool(getattr(self.cfg, "face_gold_select", True))

    def kinds(self) -> tuple[str, ...]:
        return ("face", "body", "gold") if self.has_gold else ("face", "body")

    def _shape(self, kind: str) -> tuple[float, float]:
        """(span, curve) of a kind's scale: the gold face is shaped like ArcFace's face."""
        k = "face" if kind == "gold" else kind
        return self.span[k], self.curve[k]

    @property
    def last_stage(self) -> bool:
        return self.stage >= self.n_stages - 1

    def _ema(self, prev, value):
        if value is None:
            return prev
        if prev is None:
            return value
        a = self.cfg.probe_ema
        return a * prev + (1 - a) * value

    def scale(self, kind: str) -> tuple[float, float]:
        """(floor, ceiling) in raw points for "face" / "body": the ceiling at least MIN_SPAN above the floor (the body's
        also at least halfway to 100, MIN_ROOM_SHARE), then the span stretched (face_scale_span / body_scale_span)."""
        if kind == "body" and self.anchored_body:
            return ANCHORED_BODY_SCALE
        floor = self.floor[kind] if self.floor[kind] is not None else FLOOR_DEFAULT[kind]
        least = max(MIN_SPAN[kind], MIN_ROOM_SHARE[kind] * (100.0 - floor))
        return floor, floor + (max(self.ceiling[kind], floor + least) - floor) * self._shape(kind)[0]

    def over(self, kind: str, value):
        """A raw score's place from the step-0 floor (0) to the references' own level (1): unclipped, before the
        span's stretch and without the least span the scale keeps above the floor, so a probe past the references
        reads above 1 even where the scale itself gave them more room. None without likeness_normalize or a score, and
        when the references' own level is not above the floor."""
        if value is None or not self.normalize:
            return None
        if kind == "body" and self.anchored_body:  # its 100 is the references' mean by construction
            lo, top = ANCHORED_BODY_SCALE
        else:
            lo = self.floor[kind] if self.floor[kind] is not None else FLOOR_DEFAULT[kind]
            top = self.ceiling[kind]
        return (value - lo) / (top - lo) if top > lo else None

    def norm(self, kind: str, value):
        """A raw score on the normalized scale (the raw score itself with likeness_normalize off)."""
        if value is None or not self.normalize:
            return value
        return normalize(value, *self.scale(kind), self._shape(kind)[1])

    def scale_record(self) -> dict:
        """The scale as the probe records keep it ({"face": [floor, ceiling], "body": [...], "curve": {...},
        "span": {...}}): the ceiling is the stretched one, the span what stretched it."""
        return {**{k: list(self.scale(k)) for k in self.kinds()},
                "curve": {k: self._shape(k)[1] for k in self.kinds()}, "span": {k: self._shape(k)[0] for k in self.kinds()}}

    def _set_floors(self, face, body, gold=None) -> None:
        """The step-0 probe (the base model, no LoRA) is what a stranger scores: the floor of each scale, so step 0
        reads 0 by construction. A ceiling at or below it (a base model that already resembles the references, or
        a body self-similarity dragged down by the references' varied poses) is raised to floor + MIN_SPAN by
        scale(), never the floor lowered."""
        for kind, value in (("face", face), ("body", body), ("gold", gold)):
            if value is not None and self.floor[kind] is None:
                self.floor[kind] = float(value)

    def describe_scale(self) -> str:
        parts = []
        for kind in self.kinds():
            lo, hi = self.scale(kind)
            src = "step-0 probe" if self.floor[kind] is not None else "default"
            if kind == "body" and self.anchored_body:
                src = "anchored: the step-0 probe's renders to the references' mean"
            parts.append(f"{'gold face' if kind == 'gold' else kind} {lo:.1f} -> {hi:.1f} (floor: {src}"
                         + (f", curve x{self._shape(kind)[1]:g}" if self._shape(kind)[1] != 1.0 else "") + ")")
        body = ("body 100 = the references' mean" if self.anchored_body
                else "body 100 = a typical reference's best match among the others")
        return "; ".join(parts) + f" (raw percent: 0 = a stranger; {body}, the face scale reaches past it)"

    def seed_scores(self, seeds: dict | None) -> dict:
        """A probe's per-seed raw scores ({"face": [...], "body": [...]}, seed order, None = unscored) as the record
        keeps them: raw, normalized, and each seed's face and body combined (the seeds a probe without one kind of
        prompt renders count with the other kind alone). With a "gold" list its seeds are kept too, and with
        gold_select the gold face is the one combined. The normalized body seeds count lost body renders as the
        smoothed score does (framed_seeds); the raw ones stay as measured. A face the scorer did not find stays
        unscored: the smoothed face score leaves such a render out too."""
        cfg = self.cfg
        face = list((seeds or {}).get("face") or [])
        body = list((seeds or {}).get("body") or [])
        gold = list((seeds or {}).get("gold") or [])
        face_n = [self.norm("face", v) for v in face]
        body_n = [self.norm("body", v) for v in self.framed_seeds(body)]
        gold_n = [self.norm("gold", v) for v in gold]
        comb = combine_seeds(gold_n if self.gold_select else face_n, body_n, cfg.face_weight, cfg.body_weight)
        out = {"face_seeds": face, "body_seeds": body, "face_norm_seeds": face_n, "body_norm_seeds": body_n,
               "combined_seeds": comb}
        if self.has_gold:
            out.update(gold_seeds=gold, gold_norm_seeds=gold_n)
        return out

    def framed_body(self, body, renders: list):
        """likeness_framing: the body score with the renders that lost their body counted as zero. `body` is the mean
        over the renders the body scorer could measure, `renders` their raw scores (None: no measurable body, a
        head-and-shoulders picture where a body was asked for). A lost render counts as the scale's zero, against the
        share that showed a body at the first probe (so a prompt or a scorer that only ever measures some of its
        renders is not marked down for that), and one render's score stops at the scale's top (matching the
        references better than they match each other is a copy, not more likeness). Without it the few renders that
        still show a body, or a smoothed score left over from when some did, can set a best checkpoint. Returns
        `body` itself when the setting is off, when there are no per-render scores, and while nothing was lost."""
        if not self.framing or not renders:
            return body
        measured = [float(v) for v in renders if v is not None]
        share = len(measured) / len(renders)
        if self.body_ref_share is None:
            if not measured:
                return body  # the body scorer has not measured a render yet: nothing to count against
            self.body_ref_share = share
        floor, top = self.scale("body") if self.normalize else (0.0, 100.0)
        if not measured:
            return floor
        rel = min(1.0, share / self.body_ref_share)
        if rel >= 1.0 and max(measured) <= top:
            return body
        mean = sum(min(v, top) for v in measured) / len(measured)
        return floor + (mean - floor) * rel

    def framed_seeds(self, renders: list) -> list:
        """The body probe's renders one by one (raw, seed order) as framed_body counts them, so the per-seed scores
        that paired race drops and likeness_stats read agree with the smoothed one: the mean over the scored renders
        is framed_body's score. Before, a render without a body left its seed to the face alone, and a racer whose
        body probe had turned into portraits read higher per seed than one that kept its body.

        One render stops at the scale's top. While no more renders were lost than at the first probe that measured
        one (or framing is off, or no probe has measured a body yet), a render without a body stays unscored, as
        framed_body then leaves the body score as measured. Once renders were lost, those without a body share what
        framed_body still credits them: each is the scale's zero when every render showed a body at that first probe
        (the usual case); when that probe already missed some, the ones lost beyond its share make up the zeros.
        Reads body_ref_share and never sets it (framed_body does, in update)."""
        renders = list(renders or [])
        if not self.framing or not renders or self.body_ref_share is None:
            return renders
        floor, top = self.scale("body") if self.normalize else (0.0, 100.0)
        n, m = len(renders), sum(1 for v in renders if v is not None)
        if not m:
            return [floor] * n
        capped = [None if v is None else min(float(v), top) for v in renders]
        rel = min(1.0, m / n / self.body_ref_share)
        if rel >= 1.0:
            return capped
        mean = sum(v for v in capped if v is not None) / m
        # (n - m) lost renders at this value bring the mean over all n to framed_body's floor + (mean - floor) * rel
        lost = floor + (mean - floor) * (rel * n - m) / (n - m)
        return [lost if v is None else v for v in capped]

    def update(self, step: int, face: float | None, body: float | None, images: list[str] | None = None,
               seeds: dict | None = None, hold: bool = False):
        """Feed one probe result (seeds: its per-seed raw scores, {"face": [...], "body": [...]} and "gold" with the
        held-out recognizer, kept in the record and in last_seeds). hold: this probe cannot set a new best, as when its
        own prompt check is under likeness_best_min_kept (per-person likeness: some person's is). Returns (record,
        actions) where actions may contain
        save_best (bool), save_best_face / save_best_body (bool: the smoothed face / body score beat its best by
        the noise band and its checkpoint is kept), stop (bool), lr_ratio (float, new/old), face_bias (float),
        step_up (int),
        id_loss_veto (bool: the face EMA fell more than 2 noise bands below its best for two probes in a row
        while the identity loss is on)."""
        cfg = self.cfg
        actions: dict = {}
        self.n_probes += 1
        self.last_step = step
        if seeds and "gold" in seeds:
            self.has_gold = True
        gold = mean_of((seeds or {}).get("gold"))
        if self.normalize and step == 0:
            self._set_floors(face, body, gold)
        # likeness_framing: from here on `body` counts the renders that lost their body as zero
        body_renders = list((seeds or {}).get("body") or [])
        body_missing = sum(1 for v in body_renders if v is None)
        body_measured, body = body, self.framed_body(body, body_renders)
        # after framed_body: the first probe that measures a body sets the share the per-seed scores count against
        per_seed = self.seed_scores(seeds)
        self.last_seeds = per_seed["combined_seeds"]
        self.face_ema = self._ema(self.face_ema, face)
        self.body_ema = self._ema(self.body_ema, body)
        self.gold_ema = self._ema(self.gold_ema, gold)
        face_arc, body_n = self.norm("face", self.face_ema), self.norm("body", self.body_ema)
        gold_n = self.norm("gold", self.gold_ema) if self.has_gold else None
        arc_comb = combine(face_arc, body_n, cfg.face_weight, cfg.body_weight)
        self.arc_combined_ema = arc_comb
        # the face the decisions read (best, stop, step-up, race, the identity-loss guard, the best face checkpoint):
        # the held-out gold one when it is in charge, else ArcFace's
        face_n, sel_raw = (gold_n, gold) if self.gold_select else (face_arc, face)
        comb = combine(face_n, body_n, cfg.face_weight, cfg.body_weight)
        self.combined_ema = comb
        band = cfg.likeness_noise_band
        if face_n is not None and sel_raw is not None:
            if self.face_best is None or face_n > self.face_best:
                self.face_best = face_n
            if face_n < self.face_best - 2 * band:
                self.face_drop_count += 1
            else:
                self.face_drop_count = 0
            if (getattr(cfg, "id_loss_weight", 0.0) > 0 and not self.id_loss_vetoed
                    and self.face_drop_count >= 2):
                self.id_loss_vetoed = True
                actions["id_loss_veto"] = True
        # the prompt check: a probe whose renders have left their prompts' frame cannot set a new best
        # (likeness_best_min_kept), so a best never rests on a body score from the few renders that still show one
        check = self.prompt_check(step, seeds)
        min_kept = float(getattr(cfg, "likeness_best_min_kept", 0.0) or 0.0)
        held = bool(hold) or (min_kept > 0 and self.last_kept is not None and self.last_kept < min_kept)
        # a new best must beat the old one by the noise band, or with likeness_best_any_rise by any amount
        best_margin = 0.0 if getattr(cfg, "likeness_best_any_rise", False) else band
        best_held = False
        for kind, value in (("face", face_n), ("body", body_n)):
            prev = self.part_best.get(kind)
            if value is not None and (prev is None or value > prev[0] + best_margin):
                if held:
                    best_held = True
                    continue
                self.part_best[kind] = (value, step)
                if getattr(cfg, f"likeness_track_best_{kind}", False):
                    actions[f"save_best_{kind}"] = True
        if comb is not None:
            if (self.best is None or comb > self.best + best_margin) and held:
                best_held = True
            elif self.best is None or comb > self.best + best_margin:
                self.best, self.best_step = comb, step
                actions["save_best"] = cfg.likeness_track_best
            if self.progress is None or comb > self.progress + band:  # progress always needs the band
                self.progress, self.since_improve = comb, 0
            elif step > self.count_after:
                self.since_improve += 1
                if (not self.step_up and cfg.likeness_patience > 0 and self.since_improve >= cfg.likeness_patience
                        and not self.hold_stops):
                    self.stopped = True
                    actions["stop"] = True
            if self.step_up:
                if self.stage_best is None or comb > self.stage_best + band:
                    self.stage_best, self.stage_since_improve = comb, 0
                elif not self.last_stage or step > self.count_after:  # (a step-up is no early stop)
                    self.stage_since_improve += 1
                    if getattr(self, "sweeps_step_up", False):
                        pass  # (step_up_holdout: the held-out sweeps decide both)
                    elif (not self.last_stage and self.stage_since_improve >= cfg.step_up_patience
                            and not getattr(self, "pulls_step_up", False)):
                        actions["step_up"] = self.stage + 1
                    elif (self.last_stage and self.stage_since_improve >= cfg.step_up_stop_patience
                          and not self.hold_stops):
                        self.stopped = True
                        actions["stop"] = True
        if arc_comb is not None:  # the lr control reads ArcFace's combined score, gold or not
            if cfg.likeness_lr_control and self.prev_combined is not None:
                delta = arc_comb - self.prev_combined
                new = self.lr_factor
                if delta > band:
                    new = min(cfg.likeness_lr_max, self.lr_factor * (1 + cfg.likeness_lr_step))
                elif delta < -band:
                    new = max(cfg.likeness_lr_min, self.lr_factor * (1 - cfg.likeness_lr_step))
                if abs(new - self.lr_factor) > 1e-12:
                    actions["lr_ratio"] = new / self.lr_factor
                    self.lr_factor = new
            self.prev_combined = arc_comb
        body_cur = body_n  # the body the curriculum reads
        if not self.framing and cfg.likeness_curriculum_framing > 0 and body_renders and body_missing:
            # (with likeness_framing on the body score already counts them: nothing more to do here)
            # framing: renders without a measurable body count against it, so a body probe that has turned into
            # portraits pulls the curriculum towards the full-body photos instead of leaving it on a stale score
            body_cur = (body_n or 0.0) * (1.0 - cfg.likeness_curriculum_framing * body_missing / len(body_renders))
        if cfg.likeness_curriculum and face_arc is not None and body_cur is not None:
            gap = body_cur - face_arc  # > 0: the face lags the body (both on the normalized scale; ArcFace's face)
            bias = max(-1.0, min(1.0, gap / 20.0)) * cfg.likeness_curriculum_strength
            if abs(bias - self.face_bias) > 0.02:
                self.face_bias = bias
                actions["face_bias"] = bias
        sel_kind = "gold" if self.gold_select else "face"
        rec = ProbeRecord(step, face, body,
                          combine(self.norm(sel_kind, sel_raw), self.norm("body", body), cfg.face_weight,
                                  cfg.body_weight),
                          self.face_ema, self.body_ema, comb, self.lr_factor, self.face_bias, self.best,
                          self.best_step, self.since_improve, list(images or []), self.stage, self.stage_best,
                          self.stage_since_improve, self.norm("face", face), self.norm("body", body), face_arc,
                          body_n, self.scale_record() if self.normalize else {}, **per_seed,
                          body_probes=len(body_renders), body_missing=body_missing,
                          body_measured=None if body_measured == body else body_measured, prompt_check=check,
                          best_held=best_held)
        if self.has_gold:
            rec.gold, rec.gold_ema, rec.gold_norm = gold, self.gold_ema, self.norm("gold", gold)
            rec.gold_norm_ema, rec.gold_select, rec.arc_combined_ema = gold_n, self.gold_select, arc_comb
        try:  # logged only: nothing here reads it again, and it never breaks a probe
            fields = clarity.record_fields(seeds)
        except Exception as e:  # noqa: BLE001
            log.debug("Clarity: %s", e)
            fields = {}
        for name, value in fields.items():
            setattr(rec, name, value)
        self.last_clarity = {"step": step, **{f: getattr(rec, f) for f in clarity.FIELDS}}  # (a race's table shows it)
        rec.face_over, rec.body_over = self.over("face", face), self.over("body", body_measured)
        rec.gold_over = self.over("gold", gold) if self.has_gold else None
        past = [f"{k} {v:.2f}x" for k, v in (("face", rec.face_over), ("body", rec.body_over),
                                              ("gold face", rec.gold_over)) if v is not None and v > 1.0]
        if past and step > 0:
            log.info("Probe step %d past the references' own level (%s): it matches them better than they match each "
                     "other, a memorization watch (logged only)", step, ", ".join(past))
        if "step_up" in actions:
            self.enter_stage(actions["step_up"])
        return rec, actions

    def resume_state(self) -> dict:
        """Everything a resumed run needs to carry on deciding as this one would (state() is the Monitor's view)."""
        return {k: getattr(self, k) for k in RESUME_FIELDS}

    def load_resume_state(self, saved: dict) -> None:
        for k in RESUME_FIELDS:
            if k in saved:
                setattr(self, k, saved[k])
        self.stage = min(self.stage, self.n_stages - 1)

    def note_saved_best(self, score: float, step: int, kind: str = "") -> None:
        """A best checkpoint already on disk ("", "face" or "body"), which may be newer than the training state: only
        a higher score replaces it."""
        if kind:
            if kind not in self.part_best or score > self.part_best[kind][0]:
                self.part_best[kind] = (score, step)
        elif self.best is None or score > self.best:
            self.best, self.best_step = score, step

    def state(self) -> dict:
        return {"best": self.best, "best_step": self.best_step, "since_improve": self.since_improve,
                "lr_factor": self.lr_factor, "face_bias": self.face_bias, "stopped": self.stopped,
                "face_ema": self.face_ema, "body_ema": self.body_ema, "combined_ema": self.combined_ema,
                "n_probes": self.n_probes, "stage": self.stage, "n_stages": self.n_stages,
                "stage_best": self.stage_best, "stage_since_improve": self.stage_since_improve,
                "id_loss_vetoed": self.id_loss_vetoed, "normalize": self.normalize,
                "part_best": {k: {"score": v, "step": s} for k, (v, s) in self.part_best.items()},
                "face_norm_ema": self.norm("face", self.face_ema), "body_norm_ema": self.norm("body", self.body_ema),
                "gold_ema": self.gold_ema, "gold_norm_ema": self.norm("gold", self.gold_ema) if self.has_gold else None,
                "gold_select": self.gold_select, "arc_combined_ema": self.arc_combined_ema,
                "scale": self.scale_record() if self.normalize else {}}


def append_record(job_dir: Path, rec: ProbeRecord) -> None:
    with open(job_dir / "likeness.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(rec)) + "\n")


# ---------------------------------------------------------------- lr factor on any optimizer


def apply_lr_ratio(optimizer, scheduler, ratio: float) -> None:
    """Multiply the effective learning rate by `ratio`, for schedulers (base lrs) and Automagic 3/4 (lr tensors)."""
    if hasattr(optimizer, "get_avg_learning_rate"):  # Automagic 3/4: adaptive per-param lr tensors (group mirrors)
        for group in optimizer.param_groups:
            for p in group["params"]:
                st = optimizer.state.get(p)
                if st is not None and "lr" in st:
                    st["lr"].mul_(ratio).clamp_(min=group["min_lr"], max=group["max_lr"])
        return
    if scheduler is not None and hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [b * ratio for b in scheduler.base_lrs]
    for group in optimizer.param_groups:
        group["lr"] = group["lr"] * ratio
        if "initial_lr" in group:
            group["initial_lr"] = group["initial_lr"] * ratio


# ---------------------------------------------------------------- curriculum


def face_area_fractions(face_scorer, items, cache_path: Path, progress=None, recache: bool = False) -> dict[str, float]:
    """Largest-face area as a fraction of each item's (cropped) source image, keyed by item.key.

    Uses the shared faces.json analysis cache (source-pixel boxes), so crop items are classified correctly."""
    from .regions import analyze_faces, face_fraction

    analysis = analyze_faces(items, face_scorer, cache_path, progress, recache)
    return {it.key: face_fraction(analysis.get(str(it.image.resolve())), it.src_box) for it in items}


def curriculum_weights(items, fractions: dict[str, float], face_bias: float, threshold: float = 0.03,
                       min_w: float = 0.2, max_w: float = 2.0) -> dict[str, float]:
    """Sampling weight per image (keyed by str(path)). face_bias > 0 favours face-heavy images."""
    out = {}
    for it in items:
        frac = fractions.get(it.key, fractions.get(str(it.image.resolve()), 0.0))
        face_heavy = frac >= threshold
        w = 1.0 + face_bias if face_heavy else 1.0 - face_bias
        out[it.key] = max(min_w, min(max_w, w))
    return out


def timestep_logit_shift(face_bias: float, scale: float = 0.5) -> float:
    """Shift for the logit-normal / sigmoid timestep mean: negative = lower sigma = more detail (face) work."""
    return -face_bias * scale


def classify_counts(fractions: dict[str, float], threshold: float = 0.03) -> tuple[int, int]:
    n_face = sum(1 for v in fractions.values() if v >= threshold)
    return n_face, len(fractions) - n_face


def probe_body_size(size: int) -> tuple[int, int]:
    """Full-body probes are portrait 2:3 with the face probe's pixel count (size x size), in multiples of 16: a probe
    size equal to the sample size then renders and decodes in the samples' memory (1024 -> 832 x 1248, not 1536 tall)."""
    w = max(256, int(size * math.sqrt(2 / 3)) // 16 * 16)
    h = int(math.ceil(w * 1.5 / 16) * 16)
    return w, h
