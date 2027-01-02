"""Configuration race: several configurations of one run train in turn, and the likeness probes pick the winner.

Each configuration (a race_configs row: a name plus the settings it changes from the run's own) trains probe_every
steps and is probed, then the next one does. Once every configuration still in the race has been probed (a round),
the one with the lowest smoothed combined probe score is dropped; race_warmup_probes rounds pass before the first
drop. The last one left keeps training until `steps`, counted in its own steps, so the race adds the others' steps
on top of a normal run (estimate_steps).

race_drop_margin (default 7.5 points, 0 = off) is a minimum gap: the round's lowest leaves only when its smoothed
combined score is at least that far below the round leader's. Training noise alone moves identical settings apart: in
a test race of two identical rows (same initialisation, image order and noise; Krea 2, 8 probe seeds, run on two
seeds) the smoothed scores were up to 7.0 points apart in the middle of the run (step 600 of 2000) and 1.3 to 2.1
points apart at the end, and a paired test on the probe seeds would have dropped one of them on both seeds (p 0.003),
because the noise moves all probe seeds together and the test cannot see it. Two identical rows on one recipe is a
small sample, and with more rows the gap between the best and the worst of equal rows is larger, so 7.5 is a floor,
not a guarantee. A round whose gap is too small drops nobody; after race_max_close_rounds such rounds in a row, or
once the lowest has trained `steps` of its own, the lowest leaves anyway (too close to call), so the race still ends.
A round in which someone leaves for another reason (drift, patience, by hand) starts the row of close calls again.

race_drop_confidence (0 = off) adds a paired test on top of the margin: the configurations are probed on the same
seeds, so the lowest leaves only when its per-seed scores also sit below the round leader's with that confidence (a
one-sided paired t-test over the rounds since the last drop, at most POOL_ROUNDS of them, after the warm-up;
likeness_stats.paired). It checks that the probe seeds agree on the gap; the margin is what covers training noise.
A round that fails either check is too close to call, with the same close-call limit.

race_patience_drop drops a configuration instead once its own probes have not improved for race_patience in a row,
while the others race on: a setting that learns slowly but ends higher is not cut for being behind early. With it, or
with race_drop_lowest off (every configuration trains all the steps unless patience ends it), the winner is the one
whose best smoothed score was the highest at any point; its best checkpoint becomes <job>_best.safetensors.

The comparison is kept fair: every configuration starts from the same LoRA initialisation for its shape, sees the
same images in the same order with the same noise (its own copies of the run's random streams), and is probed at the
same own step count with the same probe seeds. A row that sets its own `seed` opts out of that on purpose: its own
initialisation, image order and noise (seed twins, the ingredients of a seed soup, soup.py). The model, quantization, GPUs, dataset, resolutions and the probes
themselves are shared; RACE_KEYS lists what a configuration may change.

The trainer keeps one set of LoRA wrappers over the union of every configuration's layers. Switching parks the
outgoing configuration's weights, optimizer state and weight average on the CPU and puts the next one's in: its
weights (any rank), scale, dropout and enabled layers (swap_in / swap_out).

race_follow (a relay) drops nobody: after each round every configuration continues from that round's winner (the
highest smoothed score): its LoRA weights, optimizer state, weight average and likeness history, while keeping its
own settings, seed, image order and noise. With seed rows, every round tries a few random paths from the best LoRA so
far and keeps the one that probed best. Every configuration trains `steps` of its own (n x one run); the last round's
winner is the run's LoRA. The configurations must share the LoRA's shape (no rank, alpha, layer or network rows).
race_pick lets you choose that winner instead: at the end of each round the run waits (race_pick_minutes at most,
0 = until you pick) for the Monitor's pick (RACE_PICK in the job folder), then everyone continues from the racer you
picked; with no pick in time, or a stop, the highest score leads as without it (RaceSchedule.choose).

With race_parallel (data parallel, 2+ GPUs) the configurations train side by side instead: a "wave" of one
configuration per GPU runs the same steps at the same time, each on its GPU's own model copy, and is probed at the
end of its turn as before; an odd one left over trains alone, split over the GPUs when its step has batches enough
(gradient_accumulation 2 or more) and the split is faster than one GPU, else on the first GPU. Each configuration
then owns its parameters (build_master), so any model copy can host it: the copies' wrappers carry (attach) a
configuration's weights while it trains there."""
from __future__ import annotations

import dataclasses
import json
import math
import re
import zlib
from types import SimpleNamespace

import torch
from torch import nn

from . import combined as CB
from . import nora as nora_mod

# what a race configuration may change, by group (the WebUI lists them); everything else is shared by the race
RACE_KEYS: dict[str, tuple[str, ...]] = {
    "LR & optimizer": (
        "learning_rate", "optimizer", "weight_decay", "lr_alpha_scale", "lr_scheduler", "warmup_steps",
        "weight_noise", "weight_noise_mode", "weight_noise_bound_norm",
        "warmup_fraction", "lr_min_factor", "lr_cycles", "adam_beta1",
        "adam_beta2", "adam_eps", "max_grad_norm", "lora_plus_ratio", "oftlora_oft_lr_ratio", "combined_lokr_lr_ratio", "lora_ema", "automagic_min_lr",
        "automagic_max_lr", "automagic_lr_reset", "automagic_lr_reset_to", "automagic_taper",
        "automagic_taper_to", "automagic_polarity_history",
        "automagic_clip_threshold", "automagic_groups", "automagic_depth_rates", "automagic_momentum", "keel_gauge", "keel_gauge_eps", "keel_cautious", "keel_pair_sigma", "keel_bands",
        "keel_band_weights", "keel_consensus", "keel_consensus_power", "keel_consensus_mode", "keel_history", "keel_lookahead",
        "keel_lookahead_pullback", "keel_lookahead_lr", "keel_lookahead_lr_to", "keel_lookahead_lock", "keel_lookahead_grace", "keel_face_gain", "keel_face_gain_max",
        "keel_face_gain_beta", "keel_body_weight", "hull_rho", "hull_betas", "hull_state_dtype", "hull_clip",
        "hull_factor_cap", "hull_safety_cap", "hull_gain_max", "hull_ns_iters", "hull_damping", "hull_regions",
        "hull_gain_body", "hull_gain_background", "hull_ring_cells", "hull_face_safe", "hull_retreat"),
    "Timesteps & loss": (
        "timestep_sampling", "logit_mean", "logit_std", "sigmoid_scale", "timestep_shift", "resolution_shift", "clean_share",
        "logsnr_mean", "logsnr_std", "timestep_buckets",
        "mgit_first_step_chance", "mgit_feature_weight", "mgit_feature_cutoff",
        "loss_weighting", "loss_type", "signal_correction_noise",
        "sigma_min", "sigma_max", "content_power", "element_boost", "element_boost_weight", "element_boost_areas",
        "element_boost_cycle_on", "element_boost_cycle_off", "element_boost_until_epochs", "element_boost_until_steps",
        "region_weights", "face_loss_weight", "body_loss_weight",
        "background_loss_weight", "face_margin", "region_feather_cells", "region_prior_weight", "id_loss_weight",
        "id_loss_sigma_max", "id_loss_every", "id_loss_margin_cells", "id_loss_min_face_cells", "id_loss_random_ref",
        "attn_localize", "attn_localize_weight", "id_align", "id_align_weight", "body_align", "body_align_weight",
        "likeness_curriculum", "likeness_curriculum_strength", "likeness_lr_control", "likeness_lr_min",
        "likeness_lr_max", "likeness_lr_step", "loss_watch", "per_image_lr", "loss_watch_buckets",
        "loss_watch_beta", "loss_watch_high", "loss_watch_fence", "loss_watch_low", "loss_watch_improve_tol",
        "loss_watch_healthy_mult", "loss_watch_exclude_after"),
    "LoRA rank & layers": (
        "lora_rank", "lora_alpha", "lora_targets", "lora_blocks", "train_text_embedder", "lora_dropout",
        "module_dropout", "network_type", "lokr_factor", "oft_block_size", "oft_constraint", "oft_scaled_lr", "boft_stages", "dora"),
    # eva: one pass over the union of the EVA rows' layers; a row's lora_down starts as the first `rank` directions
    # (eva_rho is the run's, and must be 1.0 in a race; eva_whiten is each row's own)
    "LoRA start": ("lora_init", "eva_batches", "eva_tau", "eva_whiten"),
    "Data & augmentation": ("caption_dropout", "cep_gamma", "flip_augment", "crop_augment", "crop_augment_weight", "look_warmup",
                            "look_warmup_start", "look_warmup_epochs"),
    # read at every step: the run needs isolation on (the pairs and DOP captions are prepared once for everyone)
    "LoRA Isolation": ("dop_weight", "dop_every"),
    "Self-training": ("selftrain", "selftrain_at", "selftrain_images", "selftrain_min_likeness", "selftrain_share",
                      "selftrain_weight", "copy_check", "copy_max"),
    # a row's own seed gives it its own LoRA initialisation, image order and noise: seed twins for a seed soup
    "Seed": ("seed",),
    # the frozen quantized layers' backward (fp4 / int8 grad_x: faster, approximate): set on the model as a
    # configuration takes its turn
    "Quantized backward": ("int8_backward", "nvfp4_backward", "fused_lora"),
}
ALLOWED = {k for keys in RACE_KEYS.values() for k in keys}
# what a relay (race_follow) cannot change: the winner's weights must fit every configuration's LoRA as they are
SHAPE_KEYS = tuple(k for k in RACE_KEYS["LoRA rank & layers"] if k not in ("lora_dropout", "module_dropout"))  # (oftlora_oft_lr_ratio and
#                                                                          combined_lokr_lr_ratio, rates, sit under LR & optimizer)
REGION_KEYS = ("face_loss_weight", "body_loss_weight", "background_loss_weight", "face_margin", "region_feather_cells",
               "hull_regions", "hull_ring_cells")
NAME_RE = re.compile(r"[A-Za-z0-9_.+-]{1,40}")


# ---------------------------------------------------------------- configurations


def _value(text: str):
    """A setting's value as typed in a row: numbers (2e-4 too), true/false, [a, b] lists, else the text."""
    s = text.strip()
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [_value(x) for x in _split(inner)] if inner else []
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        return s[1:-1]
    low = s.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    for conv in (int, float):
        try:
            return conv(s)
        except ValueError:
            pass
    return s


def _split(text: str) -> list[str]:
    """Split on commas outside brackets and quotes."""
    parts, depth, cur, quote = [], 0, "", ""
    for ch in text:
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0 and not quote:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return parts


def parse_overrides(text: str) -> dict:
    """"learning_rate=2e-4, lora_targets=[q, k, v]" -> {"learning_rate": 0.0002, "lora_targets": ["q", "k", "v"]}."""
    out = {}
    for part in _split(text or ""):
        if not part.strip():
            continue
        key, sep, val = part.partition("=")
        if not sep:
            raise ValueError(f"'{part.strip()}' is not setting=value")
        out[key.strip()] = _value(val)
    return out


def format_overrides(overrides: dict) -> str:
    def fmt(v):
        if isinstance(v, list):
            return "[" + ", ".join(fmt(x) for x in v) + "]"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, float):
            short = f"{v:g}"  # six digits: the editor reads the text back, so a longer number is written in full
            return short if float(short) == v else repr(v)
        return f'"{v}"' if isinstance(v, str) and re.search(r"[,\[\]\s]", v) else str(v)

    return ", ".join(f"{k}={fmt(v)}" for k, v in overrides.items())


def _coerce(base, key: str, value):
    """Match the type of the setting's default (an int where a float is expected, a single name for a list,
    a number where a text is expected)."""
    default = getattr(base, key)
    if isinstance(default, bool):
        return bool(value)
    if isinstance(default, float) and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(default, int) and isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(default, list) and isinstance(value, str):
        return [value]
    if isinstance(default, str) and isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)  # lora_blocks=12, selftrain_at=0.4: a text that reads as a number
    return value


def row_overrides(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "name"}


def row_check(text: str) -> tuple[str, bool]:
    """The race editor's check of one row's settings text, as the classic page shows it under the row (and the new
    UI's draft serves it per row): (the text, whether the row can be read). Unreadable text: "Cannot read this: ...";
    settings a race shares (not in ALLOWED): "A race shares these, so a configuration cannot change them: ..."; else
    what the row changes, or "The page's own settings". Only unreadable text makes a row that cannot be read: a shared
    setting is reported, and the run-start check (validate) refuses it."""
    try:
        over = parse_overrides(text or "")
    except ValueError as e:
        return f"Cannot read this: {e}", False
    bad = [k for k in over if k not in ALLOWED]
    return (f"A race shares these, so a configuration cannot change them: {', '.join(bad)}" if bad else
            f"Changes {', '.join(over)}" if over else "The page's own settings"), True


def variant_configs(cfg) -> list[tuple[str, object, dict]]:
    """(name, TrainConfig, overrides) for every race row: the run's settings with the row's changes, race off."""
    base = dataclasses.replace(cfg, race=False, race_configs=[])
    out = []
    for i, row in enumerate(cfg.race_configs):
        name = str(row.get("name") or f"c{i + 1}")
        over = {k: _coerce(base, k, v) for k, v in row_overrides(row).items()}
        out.append((name, dataclasses.replace(base, **over), over))
    return out


def validate(cfg) -> None:
    """Checks a race config before training; raises ValueError with what to change."""
    rows = cfg.race_configs or []
    if len(rows) < 2:
        raise ValueError("race needs at least 2 configurations (race_configs)")
    if cfg.probe_every <= 0 or not (cfg.face_refs or cfg.body_refs):
        raise ValueError("race needs likeness probes: set probe_every > 0 and face_refs and/or body_refs")
    if cfg.resolution_step_up:
        raise ValueError("race and resolution_step_up cannot be combined")
    if str(cfg.network_type) == "psoft" or any(str(_value(str(r.get("network_type", "")))) == "psoft"
                                               for r in rows if isinstance(r, dict)):
        raise ValueError("PSOFT does not run in a race (its basis comes from a SVD of each layer, which a race's "
                         "configurations cannot share): race PSOFT as separate runs")
    if cfg.resume_state or cfg.resume_from:
        raise ValueError("a race starts fresh: clear resume_state / resume_from (resume a raced run from its "
                         "winner's config, <job>_winner.yaml)")
    if cfg.race_warmup_probes < 0:
        raise ValueError("race_warmup_probes must be 0 or more")
    if not 0.0 <= float(getattr(cfg, "race_drop_confidence", 0.0)) < 1.0:
        raise ValueError("race_drop_confidence must be 0 (off) or a confidence below 1, such as 0.9")
    if float(getattr(cfg, "race_drop_margin", 7.5)) < 0:
        raise ValueError("race_drop_margin must be 0 (off) or more points, such as 7.5")
    if int(getattr(cfg, "race_max_close_rounds", 3)) < 0:
        raise ValueError("race_max_close_rounds must be 0 or more")
    if getattr(cfg, "race_patience_drop", False) and int(cfg.race_patience) < 1:
        raise ValueError("race_patience must be 1 or more (probes without improvement before a configuration leaves)")
    follow = bool(getattr(cfg, "race_follow", False))
    if float(getattr(cfg, "race_pick_minutes", 30.0) or 0.0) < 0:
        raise ValueError("race_pick_minutes must be 0 (wait until you pick) or more")
    if follow and float(getattr(cfg, "race_drop_drift", 0.0) or 0.0) > 0:
        raise ValueError("a relay race (race_follow) keeps every configuration to the last round: set race_drop_drift "
                         "to 0")
    if follow:
        if getattr(cfg, "race_parallel", False):
            raise ValueError("a relay race (race_follow) takes turns on the GPUs: turn race_parallel off")
        shaped = sorted({k for r in rows if isinstance(r, dict) for k in r if k in SHAPE_KEYS})
        if shaped:
            raise ValueError(f"in a relay race (race_follow) every configuration continues from the round's winner, "
                             f"so they must share the LoRA's shape: remove {', '.join(shaped)} from the rows")
        if cfg.steps % cfg.probe_every:
            raise ValueError(f"in a relay race every configuration trains to the last step and is probed there: make "
                             f"steps ({cfg.steps}) a multiple of probe_every ({cfg.probe_every})")
    if getattr(cfg, "race_parallel", False):
        from .multigpu import parse_devices

        if cfg.multi_gpu != "data_parallel" or len(parse_devices(cfg.devices, cfg.device)) < 2:
            raise ValueError("race_parallel (one configuration per GPU) needs multi_gpu: data_parallel with at "
                             "least two devices")
        if any(float(r.get("id_loss_weight", cfg.id_loss_weight) or 0) > 0 for r in rows if isinstance(r, dict)) \
                or cfg.id_loss_weight > 0:
            raise ValueError("race_parallel does not support the identity loss: set id_loss_weight to 0 or turn "
                             "race_parallel off")
        if cfg.selftrain or any(_value(str(r.get("selftrain", ""))) is True for r in rows if isinstance(r, dict)):
            raise ValueError("race_parallel does not support self-training: turn selftrain off or race_parallel "
                             "off")
        # (each row is validated with race off, so the check in validate_element_boost misses a row's own setting)
        if cfg.element_boost or any(_value(str(r.get("element_boost", ""))) is True for r in rows
                                    if isinstance(r, dict)):
            raise ValueError("element_boost does not run in a race_parallel race: turn race_parallel off, or "
                             "element_boost off in the base settings and the rows")
    names = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"race configuration {i + 1} must be a mapping of settings")
        name = str(row.get("name") or f"c{i + 1}")
        if not NAME_RE.fullmatch(name):
            raise ValueError(f"race configuration name '{name}' must be 1-40 letters, digits or _ . + -")
        names.append(name)
        bad = sorted(k for k in row_overrides(row) if k not in ALLOWED)
        if "merge_loras" in bad:  # (one model under every configuration: what is merged into it is the race's)
            raise ValueError(f"race configuration '{name}' changes merge_loras: the LoRAs merged into the model are "
                             "the race's own, the same for every configuration (set them in the base settings)")
        if bad:
            raise ValueError(f"race configuration '{name}' changes settings a race shares: {', '.join(bad)} "
                             f"(a configuration may change: {', '.join(sorted(ALLOWED))})")
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"race configuration names must be unique: {', '.join(dup)}")
    for name, vcfg, _ in variant_configs(cfg):
        try:
            vcfg.validate()
            if vcfg.optimizer.lower() == "hull":  # (a row's validate() has the race switch off)
                vcfg.validate_hull_race()
        except ValueError as e:
            raise ValueError(f"race configuration '{name}': {e}") from e
        if vcfg.network_type == "delora":  # a race parks each configuration's weights and switches kinds on shared layers
            raise ValueError(f"race configuration '{name}': delora cannot be raced (its layers hold a fixed column "
                             "norm buffer and save through a converted view): run it on its own")
        if vcfg.optimizer.lower() == "prodigyplus":  # (a row's validate() has the race switch off: it is said here)
            raise ValueError(f"race configuration '{name}': optimizer prodigyplus cannot be raced (a race parks and "
                             "swaps each configuration's weights, which would leave its Schedule-Free average behind): "
                             "race the others, then train the winner's settings with prodigyplus")
    if follow and len({nora_mod.wants_nora(v) for _, v, _ in variant_configs(cfg)}) > 1:
        raise ValueError("a relay race (race_follow) continues every configuration from the round's winner, and the "
                         "raw lora_down of lora_init: nora means something else without it: give every row lora_init: "
                         "nora, or none of them")
    drop_lowest = getattr(cfg, "race_drop_lowest", True) and not follow
    if not drop_lowest and cfg.steps % cfg.probe_every:
        raise ValueError(f"without dropping the lowest every configuration trains to the last step and is probed "
                         f"there: make steps ({cfg.steps}) a multiple of probe_every ({cfg.probe_every})")
    est = estimate_steps(len(rows), cfg.race_warmup_probes, cfg.probe_every, cfg.steps, drop_lowest)
    if est["drop_lowest"] and cfg.steps < est["race_own_steps"]:
        raise ValueError(f"the race needs at least {est['race_own_steps']} steps ({len(rows)} configurations, "
                         f"{cfg.race_warmup_probes} warm-up probes, a probe every {cfg.probe_every} steps); raise "
                         f"steps or lower the others")


def estimate_steps(n: int, warmup: int, probe_every: int, steps: int, drop_lowest: bool = True) -> dict:
    """Training steps a race costs. Rounds: `warmup` with all n configurations, then n, n-1, ..., 2 (a drop after
    each). race_own_steps: each survivor's own steps when the winner is found; total: every configuration's steps
    plus the winner's remaining ones; probes: probe renders during the race. Without drop_lowest every configuration
    may train all the steps: the most it can cost (patience drops make it less)."""
    if not drop_lowest:
        probes = n * max(1, math.ceil(steps / max(1, probe_every)))
        return {"rounds": math.ceil(steps / max(1, probe_every)), "race_steps": n * steps, "race_own_steps": steps,
                "total": n * steps, "probes": probes, "ratio": float(n), "drop_lowest": False}
    rounds = warmup + n - 1
    race = probe_every * (warmup * n + n * (n + 1) // 2 - 1)
    own = rounds * probe_every
    total = race + max(0, steps - own)
    return {"rounds": rounds, "race_steps": race, "race_own_steps": own, "total": total,
            "probes": warmup * n + n * (n + 1) // 2 - 1, "ratio": total / max(1, steps), "drop_lowest": True}


# ---------------------------------------------------------------- schedule

POOL_ROUNDS = 4  # a paired drop test pools the per-seed scores of at most this many rounds (since the last drop)


class RaceSchedule:
    """Who trains next and who is dropped. Pure bookkeeping (no torch).

    drop_lowest: each round (after the warm-up) the lowest score leaves. patience > 0: a configuration leaves as soon
    as its own probes have not improved for that many in a row (the likeness controller's count), whatever the others
    do, so a slow starter is not cut for being behind. Without drop_lowest a configuration that reaches total_steps
    of its own leaves as finished. The last one in the race trains on to the end; with patience or without
    drop_lowest the winner is decided at the end of the run: the best score any configuration reached (champion)."""

    def __init__(self, names: list[str], warmup: int, drop_lowest: bool = True, patience: int = 0,
                 total_steps: int | None = None, follow: bool = False, rising: bool = False,
                 confidence: float = 0.0, max_close: int = 3, drift: float = 0.0, drift_probes: int = 2,
                 pick: bool = False, margin: float = 0.0):
        self.names = list(names)
        # drift > 0 (race_drop_drift): a configuration whose probes have left their prompts' frame (the prompt check's
        # drift share at or above it) for drift_probes of its own probes in a row leaves at the end of that round,
        # after the warm-up. When every one left is over it, the least drifted stays. It cannot win afterwards
        # (decide), whatever its best score was: it is out for what its LoRA does, not for being behind
        self.drift = 0.0 if follow else max(0.0, float(drift))
        self.drift_probes = max(1, int(drift_probes))
        self.drift_last: dict[int, float | None] = {}  # each configuration's latest drift share
        self.drift_run: dict[int, int] = {}  # its probes in a row at or above the threshold
        self.drifted: set[int] = set()  # left for drift
        # confidence > 0: the lowest is dropped only when a paired test on the shared probe seeds puts it below the
        # round leader with this confidence; max_close undecided rounds in a row (or its steps used up) drop it anyway
        self.confidence = max(0.0, float(confidence))
        self.max_close = max(0, int(max_close))
        # margin > 0 (race_drop_margin): the lowest is dropped only when its smoothed score is at least this many
        # points below the round leader's (identical settings drift apart by training noise alone); a relay has none
        self.margin = 0.0 if follow else max(0.0, float(margin))
        self.seeds: dict[int, dict[int, list]] = {}  # index -> {round: its probe's combined score per seed}
        self.close = 0  # rounds in a row too close to call (a round anyone left in starts the row again)
        self.last_drop_round = 0
        self.warmup = int(warmup)
        # follow (a relay): nobody leaves until every one has trained total_steps; each round names a leader that
        # the others continue from, and the last round's leader wins
        self.follow = bool(follow)
        self.drop_lowest = bool(drop_lowest) and not self.follow
        self.patience = 0 if self.follow else max(0, int(patience))
        # rising: a configuration out of patience stays while its smoothed score is still going up from its last
        # probe (coming back after a dip, not yet above its best)
        self.rising = bool(rising) and self.patience > 0
        self.last: dict[int, float | None] = {}  # each configuration's previous probe score
        self.spared: dict[int, int] = {}  # this round's: index -> probes without improvement it stayed on with
        self.leader: int | None = None  # the latest round's winner (follow)
        # pick (a relay only): each round's leader is chosen by hand. A round ends with `awaiting` set to the highest
        # score (the suggestion) and nobody continuing from anyone yet; choose() names the leader and, in the last
        # round, leaves the others (finished)
        self.pick = bool(pick) and self.follow
        self.awaiting: int | None = None
        self.total_steps = total_steps
        self.alive = list(range(len(names)))
        self.round = 1
        self.pending = list(self.alive)  # still to train and probe this round, in order
        self.members = list(self.alive)  # in the race when this round began
        self.scores: dict[int, float | None] = {}
        self.history: list[dict] = []  # per round: {"round", "scores": {name: score}, "steps": {name: the step the
        #                                score was probed at}, "dropped": name | None, "left": {name: why}}
        self.steps: dict[int, int | None] = {}
        self.dropped: dict[int, int] = {}  # index -> round it was dropped after
        self.manual: set[int] = set()  # the ones dropped by hand (drop), not by a round's lowest score
        self.stale: set[int] = set()  # left after `patience` probes without improvement
        self.finished: set[int] = set()  # left having trained total_steps (without drop_lowest)
        self.left: dict[int, str] = {}  # this round's: index -> "patience" | "finished"
        self.just_dropped: list[int] = []  # who left with the last record() call, in order
        self.best: dict[int, float | None] = {}  # each configuration's best smoothed score so far
        self.best_step: dict[int, int | None] = {}
        self.champion: int | None = None  # the winner, once decided (decide())

    @property
    def keeps_all(self) -> bool:
        """The winner is the best score reached by anyone, decided at the end (not the last one left)."""
        return not self.follow and (self.patience > 0 or not self.drop_lowest)

    @property
    def done(self) -> bool:
        return len(self.alive) <= 1

    @property
    def current(self) -> int:
        """The configuration that trains now (the winner once the race is over)."""
        return self.pending[0] if self.pending else self.alive[0]

    def wave(self, slots: int) -> list[int]:
        """The configurations that train at the same time now: the first `slots` of those still to be probed this
        round (one per GPU). A round with an odd number left ends with a wave of one."""
        return [] if self.done else list(self.pending[:max(1, int(slots))])

    def record(self, idx: int, score: float | None, step: int | None = None, best: float | None = None,
               best_step: int | None = None, since_improve: int | None = None, seeds: list | None = None,
               drift: float | None = None) -> int | None:
        """The probe score of `idx` after its turn this round (best / best_step / since_improve: its controller's;
        seeds: that probe's combined score per seed, for race_drop_confidence; drift: that probe's drift share from
        the prompt check, None when it counted nothing). Returns the configuration dropped as the round's lowest
        when this probe ended a round with a drop; just_dropped lists everyone who left with this call (patience,
        finished, drift, lowest). A missing score (no face found) counts as the lowest; on a tie the later one goes.
        The last one in the race never leaves."""
        if self.done or not self.pending or idx != self.pending[0]:
            raise ValueError(f"configuration {idx} is not the one training now")
        self.pending.pop(0)
        self.scores[idx] = score
        self.drift_last[idx] = drift
        if self.drift > 0 and drift is not None:  # a probe that counted nothing neither adds to the run nor ends it
            self.drift_run[idx] = self.drift_run.get(idx, 0) + 1 if drift >= self.drift else 0
        if seeds:
            self.seeds.setdefault(idx, {})[self.round] = list(seeds)
        self.steps[idx] = step
        self.just_dropped = []
        if best is not None:
            self.best[idx], self.best_step[idx] = best, best_step
        why = None
        trained_all = not self.drop_lowest and self.total_steps and step is not None and step >= self.total_steps
        prev, self.last[idx] = self.last.get(idx), score
        if self.follow:
            pass  # a relay keeps everyone until the last round
        elif self.patience and since_improve is not None and since_improve >= self.patience:
            if not (self.rising and score is not None and prev is not None and score > prev):
                why = "patience"
            elif trained_all:  # still rising, but its steps are used up: nobody trains past them
                why = "finished"
            else:
                self.spared[idx] = since_improve
        elif trained_all:
            why = "finished"
        if why and len(self.alive) > 1:
            self.alive.remove(idx)
            self.dropped[idx] = self.round
            (self.stale if why == "patience" else self.finished).add(idx)
            self.left[idx] = why
            self.just_dropped.append(idx)
        if self.pending and not self.done:
            return None
        drift_stay = self._drift_drops()
        entry = {"round": self.round, "scores": {self.names[i]: self.scores.get(i) for i in self.members},
                 "steps": {self.names[i]: self.steps.get(i) for i in self.members}, "dropped": None,
                 "left": {self.names[i]: w for i, w in self.left.items()}}
        if self.spared:
            entry["spared"] = {self.names[i]: n for i, n in self.spared.items()}
        if self.drift > 0:
            entry["drift"] = {self.names[i]: self.drift_last.get(i) for i in self.members}
        if drift_stay is not None:
            entry["drift_stay"] = self.names[drift_stay]
        drift_round = any(w == "drift" for w in self.left.values()) or drift_stay is not None
        dropped = None
        if any(r == self.round for r in self.dropped.values()):
            self.close = 0  # someone left this round (drift, patience, by hand): the row of close calls starts again

        def key(i):
            s = self.scores.get(i)
            return (-math.inf if s is None else s, -i)

        if self.follow:  # the round's highest score leads (a tie keeps the leader, else the earlier row wins)
            self.leader = max(self.alive, key=lambda i: (key(i)[0], i == self.leader, -i))
            entry["leader"] = self.names[self.leader]
            final = bool(self.total_steps) and all((self.steps.get(i) or 0) >= self.total_steps for i in self.alive)
            if final:
                entry["final"] = True
            if self.pick:  # the leader waits for choose(); so do the last round's departures
                entry["suggested"] = self.names[self.leader]
                self.awaiting = self.leader
            elif final:
                self._relay_final(self.round)
        elif self.drop_lowest and self.round > self.warmup and not self.done and not drift_round:
            # (a round that dropped for drift, or kept its least drifted, drops nobody for the score as well)
            lowest = min(self.alive, key=key)
            if self._drop_verdict(lowest, key, entry):
                dropped = lowest
                self.alive.remove(dropped)
                self.dropped[dropped] = self.round
                entry["dropped"] = self.names[dropped]
                self.just_dropped.append(dropped)
                self.close, self.last_drop_round = 0, self.round
            else:
                self.close += 1
        self.history.append(entry)
        self.round += 1
        self.scores, self.steps, self.left, self.spared = {}, {}, {}, {}
        self.pending = [] if self.done else list(self.alive)
        self.members = list(self.alive)
        return dropped

    def _relay_final(self, rnd: int) -> None:
        """A relay's last round (rnd): everyone but the leader has trained all its steps and leaves (finished)."""
        for i in [i for i in self.alive if i != self.leader]:
            self.alive.remove(i)
            self.dropped[i] = rnd
            self.finished.add(i)
            self.just_dropped.append(i)

    def choose(self, idx: int | None, how: str = "you") -> int:
        """A relay with pick: name the leader of the round that just ended (idx None: the suggested one, the highest
        score). how says why for the log: "you" (picked on the Monitor), "waited" (no pick in time), "stopped" (the run
        was stopped while waiting). In the last round the others leave (finished) and the leader wins; just_dropped
        lists them. Returns the leader."""
        if self.awaiting is None:
            raise ValueError("no relay round is waiting for a pick")
        if idx is None:
            idx = self.awaiting
        if idx not in self.alive:
            raise ValueError(f"configuration {idx} is not in the race")
        entry = self.history[-1]
        self.leader = idx
        entry["leader"] = self.names[idx]
        entry["picked"] = how
        self.awaiting = None
        self.just_dropped = []
        if entry.get("final"):
            self._relay_final(entry["round"])
            self.pending = []
            self.members = list(self.alive)
        return idx

    def _drift_drops(self) -> int | None:
        """At the end of a round, after the warm-up: everyone whose probes were at or over the drift threshold for
        drift_probes in a row leaves (left: "drift"). When that is everyone still racing, the least drifted stays
        (a tie: the higher score, then the earlier row) and is returned; else None."""
        if self.drift <= 0 or self.round <= self.warmup or len(self.alive) <= 1:
            return None
        over = [i for i in self.alive if self.drift_run.get(i, 0) >= self.drift_probes]
        if not over:
            return None
        stay = None
        if len(over) == len(self.alive):
            def least(i):
                d, s = self.drift_last.get(i), self.scores.get(i)
                return (1.0 if d is None else d, -(-math.inf if s is None else s), i)

            stay = min(over, key=least)
            over.remove(stay)
        for i in over:
            self.alive.remove(i)
            self.dropped[i] = self.round
            self.drifted.add(i)
            self.left[i] = "drift"
            self.just_dropped.append(i)
        return stay

    def paired_test(self, leader: int, lowest: int) -> dict:
        """leader's per-seed scores minus lowest's, pooled over the rounds since the last drop (after the warm-up, at
        most POOL_ROUNDS): likeness_stats.paired's n, diff, sd_diff, rho and one-sided p (leader above lowest)."""
        from .likeness_stats import paired

        first = max(self.warmup + 1, self.last_drop_round + 1, self.round - POOL_ROUNDS + 1)
        a, b = [], []
        for r in range(first, self.round + 1):
            sa, sb = self.seeds.get(leader, {}).get(r), self.seeds.get(lowest, {}).get(r)
            if sa and sb:
                n = min(len(sa), len(sb))
                a += sa[:n]
                b += sb[:n]
        return paired(a, b)

    def _drop_verdict(self, lowest: int, key, entry: dict) -> bool:
        """Does the round's lowest leave? Always without race_drop_margin and race_drop_confidence. Otherwise when
        its smoothed score is at least the margin below the round leader's and (with confidence) the paired test
        puts it below the leader too; else when max_close rounds in a row were too close to call, or when it has
        trained total_steps of its own. The numbers and the reason go into the round's entry."""
        if self.margin <= 0 and self.confidence <= 0:
            return True
        leader = max((i for i in self.alive if i != lowest), key=key)
        sl, sw = self.scores.get(leader), self.scores.get(lowest)
        gap = None if sl is None or sw is None else sl - sw
        gap_ok = self.margin <= 0 or (gap is not None and gap >= self.margin) or (sw is None and sl is not None)
        test = {"lowest": self.names[lowest], "vs": self.names[leader], "n": None, "diff": None, "p": None,
                "gap": gap, "margin": self.margin}
        p_ok = True
        if self.confidence > 0:
            st = self.paired_test(leader, lowest)
            test.update(n=st["n"], diff=st["diff"], p=st["p"])
            p_ok = st["p"] is not None and st["p"] < 1.0 - self.confidence
        if gap_ok and p_ok:
            test["why"] = "paired" if self.confidence > 0 else "margin"
        elif self.total_steps and (self.steps.get(lowest) or 0) >= self.total_steps:
            test["why"] = "steps"
        elif self.close + 1 > self.max_close:
            test["why"] = "close"
        else:
            entry["close"] = test
            return False
        entry["test"] = test
        return True

    def decide(self, bests: dict[int, float | None] | None = None) -> int:
        """The winner: the last one left, or with keeps_all the highest best score any configuration reached (bests:
        the controllers' final ones, which include the last one's training after the race; a tie goes to the one
        left in the race). One that left for drift or was dropped by hand cannot win on an earlier best: the drop
        says what its LoRA does (or what you saw in it), whatever its score was. Only when that is everyone with a
        score does the pool fall back to all of them."""
        if bests:
            self.best.update({i: b for i, b in bests.items() if b is not None})
        if not self.keeps_all or not self.best:
            self.champion = self.alive[0]
            return self.champion
        last = self.alive[0] if self.alive else None
        out = self.drifted | self.manual
        pool = {i: b for i, b in self.best.items() if i not in out} or self.best
        self.champion = max(pool, key=lambda i: (pool[i], i == last, -i))
        return self.champion

    def drop(self, idx: int) -> None:
        """Take a configuration out of the race at any time, probed this round or not (a manual drop). The race goes
        on without it: a round it was the last one of to be probed ends here, with this drop standing in for the
        round's own (nobody else is dropped for that round); one left makes it the winner. A relay's last round ends
        the race as in record: just_dropped lists the others, who leave with it (with pick, after choose)."""
        if self.done or idx not in self.alive:
            raise ValueError(f"configuration {idx} is not in the race")
        self.alive.remove(idx)
        if idx in self.pending:
            self.pending.remove(idx)
        self.scores.pop(idx, None)
        self.steps.pop(idx, None)
        self.dropped[idx] = self.round
        self.manual.add(idx)
        self.just_dropped = []
        if self.done:
            self.pending = []
            return
        if not self.pending:
            here = [i for i in self.members if i in self.alive or i in self.left]  # (left: out earlier this round)
            entry = {"round": self.round, "scores": {self.names[i]: self.scores.get(i) for i in here},
                     "steps": {self.names[i]: self.steps.get(i) for i in here},
                     "dropped": self.names[idx], "manual": True}
            if self.left:
                entry["left"] = {self.names[i]: w for i, w in self.left.items()}
            final = self.follow and bool(self.total_steps) and all((self.steps.get(i) or 0) >= self.total_steps
                                                                   for i in self.alive)
            if self.follow:  # the round still names its leader (nobody continues from it: weights stay as they are)
                self.leader = max(self.alive, key=lambda i: (-math.inf if self.scores.get(i) is None
                                                             else self.scores[i], -i))
                entry["leader"] = self.names[self.leader]
            if final:
                entry["final"] = True
                if self.pick:
                    entry["suggested"] = self.names[self.leader]
                    self.awaiting = self.leader
                else:
                    self._relay_final(self.round)
            self.close = 0  # this drop stood in for the round's own: nobody was too close to call
            self.history.append(entry)
            self.round += 1
            self.scores, self.steps, self.left, self.spared = {}, {}, {}, {}
            self.pending = [] if self.done else list(self.alive)
            self.members = list(self.alive)

    def state(self) -> dict:
        if self.champion is not None:
            winner = self.names[self.champion]
        else:
            winner = self.names[self.alive[0]] if self.done and not self.keeps_all else None
        return {"names": self.names, "warmup": self.warmup, "round": self.round, "alive": [self.names[i] for i in
                self.alive], "dropped": {self.names[i]: r for i, r in self.dropped.items()},
                "manual": [self.names[i] for i in sorted(self.manual)],
                "stale": [self.names[i] for i in sorted(self.stale)],
                "finished": [self.names[i] for i in sorted(self.finished)],
                "drifted": [self.names[i] for i in sorted(self.drifted)],
                "drift": self.drift, "drift_probes": self.drift_probes,
                "drift_last": {self.names[i]: d for i, d in self.drift_last.items()},
                "drift_run": {self.names[i]: n for i, n in self.drift_run.items()},
                "drop_lowest": self.drop_lowest, "patience": self.patience, "rising": self.rising,
                "follow": self.follow, "confidence": self.confidence, "margin": self.margin,
                "max_close": self.max_close, "close": self.close,
                "leader": self.names[self.leader] if self.leader is not None else None,
                "pick": self.pick,
                "awaiting": self.names[self.awaiting] if self.awaiting is not None else None,
                "best": {self.names[i]: b for i, b in self.best.items()},
                "best_step": {self.names[i]: s for i, s in self.best_step.items()},
                "last": self.names[self.alive[0]] if self.done and self.alive else None,
                "history": self.history, "winner": winner}


# ---------------------------------------------------------------- one configuration's LoRA and state


class Variant:
    """One configuration of a race: its settings, its LoRA (parked on the CPU while another one trains) and the
    per-run state the trainer swaps in when it trains."""

    def __init__(self, idx: int, name: str, cfg, overrides: dict, names: list[str]):
        self.idx, self.name, self.cfg, self.overrides = idx, name, cfg, overrides
        self.names = list(names)  # its LoRA modules (a subset of the trainer's wrappers)
        self.rank, self.alpha, self.dropout = int(cfg.lora_rank), float(cfg.lora_alpha), float(cfg.lora_dropout)
        self.kind, self.factor = str(getattr(cfg, "network_type", "lora")), int(getattr(cfg, "lokr_factor", 8))
        self.block, self.constraint = int(getattr(cfg, "oft_block_size", 32)), float(getattr(cfg, "oft_constraint", 0))
        self.stages = int(getattr(cfg, "boft_stages", 2))
        self.nora = nora_mod.wants_nora(cfg)  # lora_init: nora (nora.py): the row's layers compute with Norm(lora_down)
        self.dora = bool(getattr(cfg, "dora", False)) and self.kind not in ("oft", "boft", "hra") + CB.COMBINED_KINDS
        #                                                                          (DoRA: LoRA, LoKr, LoHa and GLoRA only)
        self.weights: dict[str, dict[str, torch.Tensor]] = {}  # {module: {part: CPU fp32 tensor}} while parked
        self.started = False  # optimizer, scheduler and the rest are built on its first turn
        self.state: dict = {}  # the trainer's per-run state (optimizer, scheduler, ema, step, losses, ...)
        self.offloaded: list = []  # optimizer state tensors parked on the CPU: (param, key, device)
        self.alive = True
        self.master: dict = {}  # race_parallel: {module: view over the configuration's own Parameters} (build_master)
        self.wrappers: dict = {}  # the trainer's shared wrappers (init_lora): a converted kind's views save through their frozen layer

    @property
    def scale(self) -> float:
        from .lora import SCALED_KINDS

        return self.alpha / self.rank if self.kind in SCALED_KINDS else 1.0

    @property
    def label(self) -> str:
        from .lora import adapter_label

        return adapter_label(self.kind, self.rank, self.alpha, self.factor, self.block, self.dora, self.constraint,
                             self.stages)

    def _ns(self, parts: dict, name: str | None = None, **extra) -> SimpleNamespace:
        """A module-like view of the configuration's adapter on one layer (for save_lora and the optimizer). A kind
        whose file is a plain LoRA of its weight change (HRA) carries the layer's frozen module as `base`."""
        from .lora import CONVERTED_KINDS

        if self.kind in CONVERTED_KINDS and name in self.wrappers:
            extra["base"] = self.wrappers[name].base
        return SimpleNamespace(kind=self.kind, alpha=self.alpha, rank=self.rank, factor=self.factor,
                               block=self.block, stages=self.stages, constraint=self.constraint, dora=self.dora,
                               trainable=True, nora=self.nora,
                               adapter_params=lambda parts=parts: parts, **extra)

    def init_lora(self, wrappers: dict, seed: int) -> None:
        """Fresh adapter weights as LoRALinear.init_parts makes them (a LoRA / LoKr: the first factor
        kaiming-uniform, the second zero; OFT and BOFT: zero; OFT + LoRA: both; DoRA's magnitude: the layer's own norm). Seeded per module name,
        so every configuration with the same shapes starts from the same weights."""
        self.wrappers = wrappers
        for name in self.names:
            m = wrappers[name]
            g = torch.Generator().manual_seed((seed * 1_000_003 + zlib.crc32(name.encode())) % (2**63))
            self.weights[name] = m.init_parts(self.kind, self.rank, self.factor, self.block, self.dora, generator=g,
                                              stages=self.stages)

    def view(self, use_average: bool = False) -> dict:
        """Module-like views of the parked weights (or of its weight average) for lora.save_lora."""
        ema = self.state.get("ema") if use_average else None
        avg = dict(zip(ema.keys, ema.shadow)) if ema is not None else {}
        out = {}
        for name in self.names:
            parts = {part: avg.get(f"{name}.{part}", t) for part, t in self.weights[name].items()}
            out[name] = self._ns(parts, name)
        return out

    @property
    def n_weights(self) -> int:
        return sum(t.numel() for parts in self.weights.values() for t in parts.values())

    def build_master(self, device="cpu") -> None:
        """race_parallel: the configuration's own trainable parameters, in place of the shared wrappers'. `weights`
        then holds the same Parameters (saving, parking and swap_in read them); `master` has module-like views that
        the optimizer, the weight average and save_lora take like the wrappers."""
        from .lora import mark_block_stack

        self.master = {}
        for name in self.names:
            parts = {part: nn.Parameter(t.detach().clone().to(device)) for part, t in self.weights[name].items()}
            if "oft_blocks" in parts:
                mark_block_stack(parts["oft_blocks"])  # (Muon: a stack of matrices, not a convolution weight)
            self.weights[name] = parts
            view = self._ns(parts, name, multiplier=1.0)
            if self.kind == "lora" or CB.has_part(self.kind, "lora"):  # (a combined kind's LoRA part: Keel's pairs and the groups)
                view.lora_down, view.lora_up = (SimpleNamespace(weight=parts["lora_down"]),
                                                SimpleNamespace(weight=parts["lora_up"]))
            self.master[name] = view

    @torch.no_grad()
    def move_master(self, device) -> None:
        """Move the parameters, the optimizer state and the weight average to `device` (the GPU the configuration
        trains on, or the CPU while it waits). The Parameter objects stay, so the optimizer keeps pointing at them."""
        for parts in self.weights.values():
            for p in parts.values():
                p.data = p.data.to(device)
                p.grad = None
        opt = self.state.get("optimizer")
        if opt is not None:
            move_optimizer(opt, device)
        move_average(self.state.get("ema"), to_cpu=False)  # the shadow follows its parameters


def _dropout_module(p: float) -> nn.Module:
    return nn.Dropout(p) if p > 0 else nn.Identity()


@torch.no_grad()
def swap_in(v: Variant, wrappers: dict) -> None:
    """Make `v` the trained LoRA: its weights on each layer's device, its rank / alpha / dropout, and every layer it
    does not train switched off (its weights freed)."""
    for name, m in wrappers.items():
        dev = m.lora_down.weight.device  # the adapter's own device (a swapped block's frozen weight is in RAM)
        if name in v.weights:
            dora, block, stages = getattr(v, "dora", False), getattr(v, "block", m.block), getattr(v, "stages", m.stages)
            m.rank = v.rank  # (before a kind switch: HRA's fresh vectors are sized by the rank)
            if (m.kind, m.dora, m.block, m.stages) != (v.kind, dora, block, stages):
                m.set_kind(v.kind, dora=dora, block=block, stages=stages)
            m.nora = getattr(v, "nora", False)  # (the wrappers are shared: the last row's flag must not stay)
            params = m.adapter_params()
            for part, t in v.weights[name].items():
                params[part].data = t.detach().to(dev)  # the same storage when already there (race_parallel)
            m.rank, m.alpha, m.factor, m.scale = v.rank, v.alpha, v.factor, v.scale
            m.constraint = getattr(v, "constraint", 0.0)
            m.stages = stages
            p = getattr(m.dropout, "p", 0.0)
            if p != v.dropout:
                m.dropout = _dropout_module(v.dropout)
            m.trainable = True
        else:
            m.trainable = False
            m.nora = False
            for p in m.adapter_params().values():
                p.data = torch.empty((0,) * p.dim() if p.dim() else (0,), device=dev)


def configure_backward(cfg, models) -> None:
    """The quantized layers' backward (int8_backward, nvfp4_backward, fused_lora) a configuration trains with, on each
    model."""
    from . import lora as L
    from . import quant as Q

    for m in models:
        Q.configure_int8(m, cfg.int8_matmul, cfg.int8_backward)
        Q.configure_nvfp4(m, cfg.nvfp4_matmul, cfg.nvfp4_backward)
        L.configure_fused_lora(m, getattr(cfg, "fused_lora", False))
        L.configure_nvfp4_fused_lora(m, getattr(cfg, "nvfp4_fused_lora", False))


@torch.no_grad()
def swap_out(v: Variant, wrappers: dict) -> None:
    """Park `v`'s current weights on the CPU."""
    for name in v.names:
        m = wrappers[name]
        v.weights[name] = {part: p.detach().to("cpu", copy=True) for part, p in m.adapter_params().items()}


@torch.no_grad()
def attach(v: Variant, wrappers: dict) -> None:
    """Make the wrappers of one model copy carry `v`'s weights again (race_parallel, after an optimizer step or an
    event that loaded other weights): the same storage as the configuration's parameters on the copy's own device,
    a copy on another. So nothing may copy into the wrappers' tensors in place: a render binds others (swap_in). The
    layers' settings (kind, rank, scale, enabled layers) are those swap_in already set."""
    for name in v.names:
        m = wrappers[name]
        dev = m.lora_down.weight.device
        params = m.adapter_params()
        for part, t in v.weights[name].items():
            params[part].data = t.detach().to(dev)


@torch.no_grad()
def collect_grads(v: Variant, replicas: list[dict]) -> None:
    """Move the gradients that backward left on the wrappers of the model copies `v` trained on into its own
    parameters (summed over the copies, losses were already scaled by the step's batch count) and clear them."""
    for name in v.names:
        for part, master in v.weights[name].items():
            total = None
            for wrappers in replicas:
                p = wrappers[name].adapter_params()[part]
                if p.grad is None:
                    continue
                g = p.grad.to(master.device)
                total = g if total is None else total.add_(g)
                p.grad = None
            master.grad = total


@torch.no_grad()
def move_optimizer(opt, device) -> None:
    """Every tensor of an optimizer's state to `device` (a parked configuration's state sits on the CPU)."""
    for st in opt.state.values():
        for k, t in list(st.items()):
            if torch.is_tensor(t) and t.device != torch.device(device):
                st[k] = t.to(device)


def offload_optimizer(opt) -> list:
    """Move an optimizer's GPU state tensors to the CPU; returns what moved (for onload_optimizer)."""
    moved = []
    for p, st in opt.state.items():
        for k, t in list(st.items()):
            if torch.is_tensor(t) and t.device.type == "cuda":
                st[k] = t.to("cpu")
                moved.append((p, k, t.device))
    return moved


def onload_optimizer(opt, moved: list) -> None:
    for p, k, dev in moved:
        opt.state[p][k] = opt.state[p][k].to(dev)


def seed_rows(seeds, prefix: str = "seed") -> list[dict]:
    """Race rows that differ only in their seed: [{"name": "seed1", "seed": 1}, ...] (duplicates dropped)."""
    out = []
    for s in seeds:
        s = int(s)
        if all(r["seed"] != s for r in out):
            out.append({"name": f"{prefix}{s}", "seed": s})
    return out


def parse_seeds(text: str) -> list[int]:
    """"1, 2, 3" or "1-4" or "7 9 11-12" -> the seeds, in order."""
    out = []
    for part in re.split(r"[,\s]+", (text or "").strip()):
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        if sep and lo:
            a, b = int(lo), int(hi)
            if b < a or b - a > 63:
                raise ValueError(f"'{part}' is not a seed range (low-high, at most 64 seeds)")
            out.extend(range(a, b + 1))
        else:
            out.append(int(part))
    return out


@torch.no_grad()
def follow_leader(win: Variant, v: Variant) -> list[str]:
    """A relay race: `v` continues from the round's winner `win`, both parked (weights, optimizer state and weight
    average on the CPU). v takes win's LoRA weights, optimizer state (when the optimizers are of one kind; else v's
    starts over), weight average and likeness history, and keeps its own settings, seed, image order, noise,
    learning-rate schedule and likeness lr factor and curriculum bias (they belong to its own settings and optimizer).
    The trainer's LoRA wrappers are shared, so both optimizers key their state by the same parameters. Returns notes
    on what could not be carried over."""
    import copy

    notes = []
    v.weights = {name: {part: t.detach().clone() for part, t in parts.items()} for name, parts in win.weights.items()}
    wo, vo = win.state.get("optimizer"), v.state.get("optimizer")
    if vo is not None:
        vo.state.clear()
        v.offloaded = []
        if wo is not None and type(wo) is type(vo):
            for p, st in wo.state.items():
                vo.state[p] = {k: t.detach().clone() if torch.is_tensor(t) else copy.deepcopy(t) for k, t in st.items()}
            v.offloaded = list(win.offloaded)
            if hasattr(vo, "unify_pool_lrs"):  # Automagic 5: the winner may keep separate rates by depth, v one
                vo.unify_pool_lrs()
        else:
            notes.append(f"{v.name}'s optimizer ({type(vo).__name__}) starts over: {win.name} uses "
                         f"{type(wo).__name__ if wo is not None else 'none'}")
        if hasattr(vo, "sync_lock"):  # Keel's Pull lowers Max lr: the ceiling follows the state now held
            vo.sync_lock()
    we, ve = win.state.get("ema"), v.state.get("ema")
    if ve is not None:
        if we is not None:
            ve.shadow = [s.detach().clone() for s in we.shadow]
            ve.images, ve.updates = we.images, we.updates
        else:  # the average starts over from the winner's weights
            flat = {f"{name}.{part}": t for name, parts in v.weights.items() for part, t in parts.items()}
            ve.shadow = [flat[k].float().clone() for k in ve.keys]
            ve.images = ve.updates = 0
    wc, vc = win.state.get("controller"), v.state.get("controller")
    if wc is not None and vc is not None:
        c = copy.deepcopy(wc, {id(wc.cfg): vc.cfg})
        c.lr_factor, c.face_bias = vc.lr_factor, vc.face_bias
        c.last_clarity = copy.deepcopy(getattr(vc, "last_clarity", None))  # (its own latest probe's, for the race table; not the leader's)
        v.state["controller"] = c
    return notes


def move_average(ema, to_cpu: bool) -> None:
    """Park a LoraEMA's shadow on the CPU, or bring it back to its weights' devices."""
    if ema is None or getattr(ema, "on_cpu", False):  # (an average kept in system memory has nothing to park)
        return
    ema.shadow = [s.to("cpu") if to_cpu else s.to(p.device) for s, p in zip(ema.shadow, ema.params)]


def region_key(cfg) -> tuple:
    """The settings baked into the cached region weight maps: configurations that differ here need their own maps."""
    # (a configuration with Element boost needs maps with parts: it must not share a folder with one without)
    return tuple(getattr(cfg, k) for k in REGION_KEYS) + (("element_boost",) if cfg.element_boost else ())


def region_dir(cfg) -> str:
    """Folder name (inside the cache) for the region maps of these region settings."""
    return f"regions_{zlib.crc32(repr(region_key(cfg)).encode()):08x}"


def variant_items(items: list, cfg, maps_dir=None) -> list:
    """A configuration's share of the race's dataset items: its crop kinds only, no flipped latents unless it flips,
    and its own region maps (maps_dir) when its region weights differ from the run's."""
    mode = (cfg.crop_augment or "none").lower()
    kinds = {"image", "pair"} | ({"face_crop"} if "face" in mode else set()) | ({"bust_crop"} if "bust" in mode
                                                                                 else set())
    out = []
    for it in items:
        if it.category not in kinds:
            continue
        changes = {}
        if not cfg.flip_augment and it.latent_flip_path is not None:
            changes["latent_flip_path"] = None
        if maps_dir is not None and it.region_path is not None:
            changes["region_path"] = maps_dir / it.region_path.name
        out.append(dataclasses.replace(it, **changes) if changes else it)
    return out


@dataclasses.dataclass
class RaceRun:
    """A race in progress: its configurations, schedule, the trainer's LoRA wrappers and the one training now."""
    variants: list
    schedule: RaceSchedule
    wrappers: dict
    base_cfg: object
    estimate: dict
    active: Variant | None = None
    best_saved: dict = dataclasses.field(default_factory=dict)  # relay: the best scores saved so far, by kind

    @property
    def running(self) -> bool:
        return not self.schedule.done


def _gap(t: dict) -> str:
    return "n/a" if t.get("diff") is None else f"{t['diff']:.1f} points"


def _score_gap(t: dict) -> str:
    return "n/a" if t.get("gap") is None else f"{t['gap']:.1f} points"


def _margin(t: dict) -> str:
    return f"{t.get('margin') or 0:.4g} points"


def _p(t: dict) -> str:
    return "n/a (under 3 seeds)" if t.get("p") is None else f"{t['p']:.2f}"


def describe_round(entry: dict, schedule: RaceSchedule) -> str:
    """A round for the log: "2: a 41.0%, b 38.5% -> b is out" (with who left on patience or finished their steps)."""
    fmt = ", ".join(f"{n} {'n/a' if s is None else f'{s:.1f}%'}" for n, s in entry["scores"].items())
    why = {"patience": f"out after {schedule.patience} probes without improvement", "finished": "finished its steps",
           "drift": f"out: its probes left their prompts' frame {getattr(schedule, 'drift_probes', 2)} probes in a row "
                    f"(drift at or over {100 * getattr(schedule, 'drift', 0.0):.0f}%)"}
    parts = [f"{n} {why[w]}" for n, w in (entry.get("left") or {}).items()]
    if entry.get("drift_stay"):
        parts.append(f"{entry['drift_stay']} stays although over the drift limit: the least drifted of those left")
    parts += [f"{n} stays: {k} probes without improvement but rising again" for n, k in
              (entry.get("spared") or {}).items()]
    picked, sug = entry.get("picked"), entry.get("suggested")
    how = {"you": " (your pick" + ("" if sug == entry.get("leader") else f"; {sug} scored highest") + ")",
           "waited": " (highest score: no pick in time)",
           "stopped": " (highest score: stopped while waiting for a pick)"}.get(picked, "")
    if sug and not picked:
        parts.append(f"waiting for your pick ({sug} scored highest)")
    elif entry.get("leader") and entry.get("final"):
        parts.append(f"{entry['leader']} wins the last round{how}")
    elif entry.get("leader"):
        parts.append(f"{entry['leader']} leads{how}: everyone continues from its LoRA")
    if entry.get("dropped"):
        how = "by hand" if entry.get("manual") else "lowest"
        t = entry.get("test")
        if t:
            paired = f"p {_p(t)} over {t['n']} paired seeds" if schedule.confidence > 0 else ""
            tail = f", {paired}" if paired else ""
            how += {"margin": f", {_score_gap(t)} below {t['vs']}",
                    "paired": (f", {_score_gap(t)} below {t['vs']} (margin {_margin(t)}); " if schedule.margin > 0
                               else ", ") + f"below {t['vs']} by {_gap(t)} over {t['n']} paired seeds, p {_p(t)}",
                    "steps": f", its steps used up (vs {t['vs']}: {_score_gap(t)} below, margin {_margin(t)}{tail})",
                    "close": f", still too close to call after {schedule.max_close} rounds (vs {t['vs']}: "
                             f"{_score_gap(t)} below, margin {_margin(t)}{tail})"}[t["why"]]
        parts.append(f"{entry['dropped']} is out ({how})")
    elif entry.get("close"):
        t = entry["close"]
        need = f"a gap of {_margin(t)}" if schedule.margin > 0 else ""
        if schedule.confidence > 0:
            need += (" and " if need else "") + f"p below {1 - schedule.confidence:.2g}"
        seen = f"{t['lowest']} is {_score_gap(t)} below {t['vs']}"
        if schedule.confidence > 0:
            seen += f" (seeds {_gap(t)} over {t['n']} paired seeds, p {_p(t)})"
        parts.append(f"too close to call: {seen}, needs {need}; nobody is dropped")
    elif schedule.drop_lowest and entry["round"] <= schedule.warmup:
        parts.append("warm-up: nobody is dropped")
    return f"{entry['round']}: {fmt}" + (f" -> {'; '.join(parts)}" if parts else "")


def noise_note(margin: float) -> str:
    """The warning that goes into the race report and the log: gaps under the margin are training noise."""
    seen = ("identical settings trained twice ended up to about 2 points apart and were up to 7 points apart "
            "mid-run in a test race.")
    if margin <= 0:
        return f"race_drop_margin is 0, so any gap drops a row, but {seen}"
    return f"Gaps under race_drop_margin ({margin:.4g} points) are treated as noise: {seen}"


def write_report(path, schedule: RaceSchedule, variants: list[Variant], extra: dict | None = None) -> None:
    rows = [{"name": v.name, "settings": format_overrides(v.overrides), "dropped_after_round":
             schedule.dropped.get(v.idx)} for v in variants]
    sharp = (extra or {}).get("clarity")  # clarity.py (logged only): each row's latest Clarity and a "softer" mark
    if isinstance(sharp, dict):
        for row in rows:
            mine = (sharp.get("rows") or {}).get(row["name"])
            if mine:
                row["clarity_face"], row["clarity_body"], row["clarity_step"] = mine["face"], mine["body"], mine["step"]
            softer = {kind: (by_step.get(str(mine["step"])) or {}).get(row["name"]) for kind, by_step in
                      (sharp.get("soft") or {}).items()} if mine else {}
            if any(softer.values()):
                row["softer"] = {kind: pct for kind, pct in softer.items() if pct}  # percent below the crispest row
    from .atomic import writing

    note = {"noise_note": noise_note(schedule.margin)} if schedule.drop_lowest else {}
    with writing(path) as tmp:  # a kill mid-write must not leave a torn report
        tmp.write_text(json.dumps({**schedule.state(), **note, "configs": rows, **(extra or {})}, indent=2),
                       encoding="utf-8")
