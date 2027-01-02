"""Training configuration (dataclass + YAML round trip)."""
from __future__ import annotations

import dataclasses
import functools
import math
import re
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path

import yaml

from . import capabilities as _capabilities
from . import combined as _combined
from . import promptcheck as _promptcheck
from . import samplesigmas as _samplesigmas
from .capabilities import FRAME_KEYS, VIDEO_FAMILIES
from .caption_text import decode_caption, encode_like, read_caption_text
from .triggers import run_trigger


def quick_yaml(text: str):
    """yaml.safe_load for lists that open many config files: read by libyaml (about ten times as fast) where PyYAML has
    it. What libyaml refuses, and a text with a tab (it is laxer on those), is left to the usual reader."""
    loader = getattr(yaml, "CSafeLoader", None)
    if loader is not None and "\t" not in text:
        try:
            return yaml.load(text, Loader=loader)
        except yaml.YAMLError:
            pass
    return yaml.safe_load(text)


def read_config_text(path: str | Path) -> str:
    """A config file's text whatever an editor saved it as (since 4.156.0): UTF-8 with or without a byte-order mark,
    UTF-16 (Notepad's "Unicode", PowerShell's > and Set-Content) or the Windows ANSI code page, read as caption files
    are (caption_text.decode_caption). Plain UTF-8 stopped on the last two with a UnicodeDecodeError."""
    return read_caption_text(path)

MODEL_PRESETS = {
    "MOSS-Image-Base": "OpenMOSS-Team/MOSS-Image-Base",
    "MOSS-Image-SFT": "OpenMOSS-Team/MOSS-Image-SFT",
    "FIBO-2.0-dev": "briaai/Fibo-2.0-dev",
    "FIBO-2.0-edit-turbo": "briaai/Fibo-2.0-edit-turbo",
    "Krea-2-Raw": "krea/Krea-2-Raw",
    "Krea-2-Turbo": "krea/Krea-2-Turbo",
    "Qwen-Image-2.1": "Qwen/Qwen-Image-2.1",
    "Qwen-Image-2.1-Turbo": "Qwen/Qwen-Image-2.1-Turbo",
    "FLUX-3-Klein-Base": "black-forest-labs/flux-3-image-klein-base",
    "FLUX-3-Klein": "black-forest-labs/flux-3-image-klein",
    "FLUX-2-Klein-9B-Base": "black-forest-labs/FLUX.2-klein-base-9B",
    "FLUX-2-Klein-9B": "black-forest-labs/FLUX.2-klein-9B",
    "FLUX-2-Klein-4B-Base": "black-forest-labs/FLUX.2-klein-base-4B",  # Apache 2.0, not gated
    "FLUX-2-Klein-4B": "black-forest-labs/FLUX.2-klein-4B",
    "Z-Image-Turbo": "Tongyi-MAI/Z-Image-Turbo",  # Apache 2.0, not gated
    "Z-Image": "Tongyi-MAI/Z-Image",
    "Anima": "circlestone-labs/Anima",  # CircleStone Labs Non-Commercial License; the repo holds split single files, not a diffusers folder
    "Anima-2.9B": "Gazingstars123/Anima-2.9B",  # community: Anima Base expanded to 40 blocks (not affiliated with CircleStone Labs)
    "MiniMax-H3-FL2VA": "MiniMaxAI/MiniMax-H3",  # one repository holds both: transformer/ (FL2VA), transformer_ref/
    "MiniMax-H3-Ref2VA": "MiniMaxAI/MiniMax-H3#ref2va",
}
ARCH_NAMES = ("moss_image", "fibo2", "krea2", "qwen_image21", "flux3_klein", "flux2_klein", "flux2_klein4b",
              "minimax_h3")
OPTIMIZERS = ("adamw", "adamw8bit", "adafactor", "automagic3", "automagic5", "keel5", "keel5_fb", "keel3",
              "keel3_fb", "hull", "muon", "normuon", "came", "prodigyplus")
# Optimizers removed from RulZ AI Trainer, and what a saved config naming one loads as (TrainConfig.upgrade): Automagic
# 4 and the first Keel on it went in 4.159.0 (ostris took Automagic 4 out of ai-toolkit's UI as "not working right"
# when he published Automagic 5); Automagic 5 and Keel 5 on it replace them.
REMOVED_OPTIMIZERS = {"automagic4": "automagic5", "keel": "keel5", "keel_fb": "keel5_fb"}
# Settings that only Automagic 4 read: a saved config that has them loads without them (TrainConfig.upgrade).
REMOVED_KEYS = ("automagic_sensitivity_quantile", "automagic_vote", "automagic_max_lr_change", "automagic_compile_slabs")
SCHEDULE_FREE = ("prodigyplus",)  # Prodigy + Schedule-Free (optimizers/prodigy_plus.py): finds its own rate (the learning
#                                   rate field is a multiplier, 1.0) and trains on weights that are not the ones to
#                                   save: saves, samples and probes use its average (trainer._averaged, schedulefree.py)
# Its Optimizer args (prodigyplus_args), "key=value key=value" with Python literals (trainer.build_optimizer).
# Fizgig's recipe (4 Dec 2026; its requester trained with it for a year): d0 1e-5 (the package's 1e-6 starts slowly),
# OrthoGrad, Adam-atan2 (eps=None, which also does the job of gradient clipping) and weight decay scaled by the rate
# (the Weight decay field, 0.01; weight_decay_by_lr is the package's default). The factored second moment,
# Schedule-Free and stochastic rounding are the package's defaults. use_bias_correction is NOT in it: Fizgig's own run
# (Krea 2, 312 steps) showed it holds Prodigy's rate at d0 (1e-5, against Muon's 2.8e-4), so Fizgig took it out of its
# defaults (4 Dec 2026, 908643ab) and documents use_bias_correction=True as an opt-in warm-up.
PRODIGYPLUS_DEFAULT_ARGS = "d0=1e-5 use_orthograd=True eps=None"
# What the args may name: the constructor's keywords (tests check this list against it) minus the ones the trainer
# owns: lr (the learning rate field, locked to 1.0), fused_back_pass (the trainer steps once per step) and
# weight_decay (its own field).
PRODIGYPLUS_KEYS = ("betas", "beta3", "weight_decay_by_lr", "d0", "d_coef", "d_limiter", "prodigy_steps",
                    "schedulefree_c", "eps", "split_groups", "split_groups_mean", "factored", "factored_fp32",
                    "use_bias_correction", "use_stableadamw", "use_schedulefree", "use_speed",
                    "stochastic_rounding", "use_cautious", "use_grams", "use_adopt", "use_orthograd", "orthograd_per_row",
                    "use_focus")
_PRODIGYPLUS_OWNED = {"lr": "the learning rate field (locked to 1.0)", "weight_decay": "the Weight decay field",
                      "fused_back_pass": "nothing the trainer sets (it steps once per step)"}


def parse_prodigyplus_args(text: str) -> dict:
    """prodigyplus_args as keyword arguments: "key=value" words separated by spaces, each value a Python literal (True,
    1e-5, None, 0.9,0.99 for a pair). ValueError says which word is wrong; names it does not take are refused."""
    import ast

    out: dict = {}
    for word in str(text or "").split():
        key, eq, raw = word.partition("=")
        if not eq or not key:
            raise ValueError(f"prodigyplus_args: {word!r} is not key=value")
        if key not in PRODIGYPLUS_KEYS:
            what = f"is set by {_PRODIGYPLUS_OWNED[key]}" if key in _PRODIGYPLUS_OWNED else "is not an option"
            raise ValueError(f"prodigyplus_args: {key} {what}; the options are {', '.join(PRODIGYPLUS_KEYS)}")
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            raise ValueError(f"prodigyplus_args: {word!r}: the value is not a number, True, False or None "
                             "(a pair is 0.9,0.99)") from None
        out[key] = value
    return out
# Layer groups Muon's authors, Moonshot and OneTrainer keep on AdamW (embedders, modulation, text projection, final
# layer): RulZ AI Trainer's muon / normuon orthogonalize them too and warn when they are trained.
MUON_EDGE_TARGETS = ("embed", "modulation", "text_in")
AUTOMAGIC = ("automagic3", "automagic5", "keel5", "keel5_fb", "keel3", "keel3_fb")  # self-tuning lr: no schedule, no
#                                                                                   LoRA+, no per-image lr
KEEL = ("keel5", "keel5_fb", "keel3", "keel3_fb")  # Keel and its face-and-body version, on Automagic 5 (keel5, keel5_fb)
#                             or Automagic 3 (keel3, keel3_fb): one mixin (optimizers/keel.py), the _fb names with the
#                             body share in the token gain and the magnitude vote in the consensus gate
KEEL_FB = ("keel5_fb", "keel3_fb")  # the face-and-body versions
KEEL_ON_A3 = ("keel3", "keel3_fb")  # Keel on Automagic 3
KEEL_ON_A5 = ("keel5", "keel5_fb")  # Keel on Automagic 5: the history gate (keel_history) reads its recent moves
ON_A5 = ("automagic5", "keel5", "keel5_fb")  # Automagic 5's step: no sign history (automagic_polarity_history) and no
#                                              trust-region clip (automagic_clip_threshold)
KEEL_CONSENSUS_MODES = ("auto", "sign", "magnitude")
DELORA_REFUSED_OPTIMIZERS = {}  # optimizer -> why it is refused with network_type delora (see config.validate_delora)


def effective_optimizer(cfg):
    """The optimizer and rate a run trains with, and why when that is not the one picked: isolation (DOP) trains an
    Automagic or Keel pick with AdamW, as Fizgig 9.7.6 does, since DOP's pull-back every other step flips each
    weight's update and Automagic reads that as overshooting, lowering its rate to the floor. AdamW takes the
    learning rate when it is an AdamW-sized one (above 1e-6, at most 1e-3), else 2e-4."""
    name, lr = cfg.optimizer.lower(), cfg.learning_rate
    if (cfg.isolation and float(getattr(cfg, "dop_weight", 0) or 0) > 0 and name in AUTOMAGIC
            and not getattr(cfg, "isolation_keep_optimizer", False)):  # (the opt-in keeps the pick: untested)
        lr = lr if 1e-6 < lr <= 1e-3 else 2e-4
        return "adamw", lr, (f"Isolation with {name}: training with AdamW at {lr:g} instead, because DOP's "
                             "every-other-step pull-back drives Automagic's rate to its floor")
    return name, lr, None


SELF_SETTING_RATE = AUTOMAGIC + ("hull",) + SCHEDULE_FREE  # the learning_rate field is not the rate their weights get
#                                   (Hull's step is hull_rho; prodigyplus's 1.0 multiplies the rate it finds)
ROTATION_KINDS = ("oft", "boft")  # lora.ROTATION_KINDS (config stays free of torch): rotate, add nothing
ALPHA_LR_WARN_FACTOR = 3.0  # the alpha = rank equivalent this many times above or below the recommendation draws a warning


ALPHA_SCALED_KINDS = ("lora", "loha", "glora")  # lora.SCALED_KINDS (config does not import lora at load)
KIND_LABELS = {"lora": "LoRA", "loha": "LoHa", "glora": "GLoRA"}


def alpha_scaled_lora(cfg) -> bool:
    """Whether alpha / rank scales this run's updates: a plain LoRA, LoHa or GLoRA (DoRA included). A full fine-tune
    has no adapter; LoKr, OFT, BOFT, DeLoRA, PSOFT and HRA train at scale 1 whatever lora_alpha says (lora.py: scale =
    alpha / rank for lora.SCALED_KINDS only). A combined kind (OFT + LoRA, LoRA + LoKr, OFT + LoRA + LoKr) scales its
    LoRA part by alpha / rank, but is not here on purpose: lr_alpha_scale's one rate factor would also scale the other
    parts' rates, so it does nothing for them; OFT + LoKr has no alpha at all."""
    return cfg.network_type in ALPHA_SCALED_KINDS and not cfg.finetune and cfg.lora_rank > 0


def alpha_differs(cfg) -> bool:
    return alpha_scaled_lora(cfg) and abs(float(cfg.lora_alpha) - float(cfg.lora_rank)) > 1e-9


def alpha_lr_factor(cfg) -> float:
    """rank / alpha when lr_alpha_scale is on and it applies, else 1. It applies to a plain LoRA whose alpha differs
    from its rank, trained by an optimizer that takes the rate as set (after effective_optimizer's swap: isolation
    trains an Automagic / Keel pick with AdamW). Automagic, Keel and Hull set their own rate, so it is 1 for them."""
    if not getattr(cfg, "lr_alpha_scale", False) or not alpha_differs(cfg) or float(cfg.lora_alpha) <= 0:
        return 1.0
    if effective_optimizer(cfg)[0] in SELF_SETTING_RATE:
        return 1.0
    return float(cfg.lora_rank) / float(cfg.lora_alpha)


def trained_optimizer(cfg):
    """(optimizer name, learning rate, weight decay) the optimizer is built with: effective_optimizer's, then with
    lr_alpha_scale's factor f = rank / alpha applied (lr x f, weight decay / f). cfg itself is not changed: the
    learning_rate field stays the value the user entered. effective_optimizer picks first, because it replaces a
    rate outside (1e-6, 1e-3] and the scaled rate may be above that."""
    name, lr, _ = effective_optimizer(cfg)
    f = alpha_lr_factor(cfg)
    return name, float(lr) * f, float(cfg.weight_decay) / f


def lr_at_alpha_rank(cfg) -> float | None:
    """The learning rate this run acts like at alpha = rank (RulZ AI Trainer's convention, scale 1):
    learning_rate x alpha / rank. LoRA's update is scaled by alpha / rank, so alpha only changes the effective rate.
    With lr_alpha_scale on (and applying) the run trains at learning_rate x rank / alpha, so it acts like
    learning_rate itself. None where it does not apply: a fine-tune, LoKr / OFT / BOFT, and an optimizer that sets its own
    rate (Automagic, Keel, Hull), whose learning_rate field is not the rate the weights get."""
    name, lr, _ = effective_optimizer(cfg)  # (isolation trains an Automagic / Keel pick with AdamW at its own rate)
    if not alpha_scaled_lora(cfg) or name in SELF_SETTING_RATE:
        return None
    if alpha_lr_factor(cfg) != 1.0:  # the entered rate IS the alpha = rank rate
        return float(lr)
    return float(lr) * float(cfg.lora_alpha) / float(cfg.lora_rank)


def alpha_scale_reason(cfg) -> str:
    """Why lr_alpha_scale does nothing for this config (the WebUI greys the checkbox with it), "" when it applies."""
    if cfg.network_type == "oftlora":
        return ("OFT + LoRA scales only its LoRA half by alpha / rank, and one learning rate trains both halves: "
                "scaling it would move the rotation too (set the rotation's rate with oftlora_oft_lr_ratio instead).")
    if _combined.is_combined(cfg.network_type):
        name = _combined.display_name(cfg.network_type)
        if not _combined.has_part(cfg.network_type, "lora"):
            return f"{name} has no LoRA part, so it has no alpha scale: alpha and rank do nothing for it."
        others = " and ".join(("the rotation" if p == "oft" else "the LoKr factors")
                              for p in _combined.parts_of(cfg.network_type) if p != "lora")
        rates = " and ".join(("the rotation's rate with oftlora_oft_lr_ratio" if p == "oft" else
                              "LoKr's with combined_lokr_lr_ratio")
                             for p in _combined.parts_of(cfg.network_type) if p != "lora")
        return (f"{name} scales only its LoRA part by alpha / rank, and one learning rate trains all of its parts: "
                f"scaling it would move {others} too (set {rates} instead).")
    if cfg.network_type not in ALPHA_SCALED_KINDS or cfg.finetune:
        return ("Only a plain LoRA, LoHa or GLoRA has an alpha scale (a fine-tune, LoKr, OFT, BOFT, DeLoRA, PSOFT and "
                "HRA "
                "train at scale 1).")
    if not alpha_differs(cfg):
        return "Alpha equals rank, so there is nothing to scale."
    name = effective_optimizer(cfg)[0]
    if name in SELF_SETTING_RATE:
        return f"{name} sets its own rate, so the learning rate field is not scaled."
    return ""


def weight_noise_reason(cfg) -> str:
    """Why weight_noise does nothing for this config (the WebUI greys its controls with it), "" when it applies."""
    if cfg.finetune:
        return "A fine-tune trains the model's own weights, not a LoRA, so there is no adapter to add noise to."
    if cfg.network_type == "delora":
        return ""  # A and B get the noise; lambda (one number per layer) is left alone (weightnoise.SKIPPED_PARTS)
    if cfg.network_type in ROTATION_KINDS:
        return (f"{cfg.network_type.upper()} trains rotation generators (skew-symmetric blocks), not plain weights, "
                "so noise is not added to them.")
    if cfg.network_type == "hra":
        return "HRA trains reflection vectors, not plain weights, so noise is not added to them."
    return ""


def module_dropout_reason(cfg) -> str:
    """Why module_dropout does nothing for this config (the WebUI greys its control with it), "" when it applies."""
    if cfg.finetune:
        return "A fine-tune trains the model's own weights, not a LoRA, so there are no LoRA modules to skip."
    return ""


def alpha_lr_warning(equivalent: float, recommended: float | None) -> str | None:
    """A sentence when the alpha = rank equivalent is more than 3x above or below the recommended rate, else None."""
    if not recommended or recommended <= 0 or equivalent <= 0:
        return None
    ratio = equivalent / recommended
    if ratio > ALPHA_LR_WARN_FACTOR:
        return f"That is {ratio:.1f}x above the recommended {recommended:.1e}."
    if ratio < 1 / ALPHA_LR_WARN_FACTOR:
        return f"That is {1 / ratio:.1f}x below the recommended {recommended:.1e}."
    return None


def alpha_lr_note(cfg, recommended: float | None = None) -> tuple[str, bool] | None:
    """The alpha-aware learning-rate readout as (text, warn), or None when alpha equals rank or alpha does not apply.
    warn is True when the equivalent rate is far from `recommended` (the per-model recommendation, if there is one)."""
    if not alpha_differs(cfg):
        if getattr(cfg, "lr_alpha_scale", False) and alpha_scaled_lora(cfg):
            return "Scale LR to alpha = rank does nothing: alpha equals rank.", False
        return None
    rank, alpha = int(cfg.lora_rank), float(cfg.lora_alpha)
    scale = f"{KIND_LABELS.get(cfg.network_type, 'LoRA')} alpha {alpha:g} at rank {rank} scales each update by {alpha:g}/{rank}"
    eq = lr_at_alpha_rank(cfg)
    if eq is None:
        extra = " Scale LR to alpha = rank does nothing here." if getattr(cfg, "lr_alpha_scale", False) else ""
        return (f"{scale}. {effective_optimizer(cfg)[0]} sets its own rate, so the learning rate field is not the rate "
                f"the weights get and no alpha = rank equivalent is given; alpha still scales its updates.{extra}", False)
    name, lr, swapped = effective_optimizer(cfg)
    f = alpha_lr_factor(cfg)
    if f != 1.0:
        _, trained, wd = trained_optimizer(cfg)
        who = "AdamW's learning rate (isolation)" if swapped else "learning rate"
        text = (f"{scale}. Scale LR to alpha = rank is on: the {who} {float(lr):.1e} x {rank}/{alpha:g} trains at "
                f"{trained:.1e}, with weight decay {float(cfg.weight_decay):g} / {f:g} = {wd:.2e}, so it acts like "
                f"{eq:.1e} at alpha = rank (RulZ AI Trainer's convention).")
        warning = alpha_lr_warning(eq, recommended)
        return (f"{text} {warning}" if warning else text), warning is not None
    rate = f"AdamW's learning rate {float(lr):.1e} (isolation)" if swapped else f"learning rate {float(lr):.1e}"
    text = f"{scale}: {rate} acts like {eq:.1e} at alpha = rank (RulZ AI Trainer's convention)."
    warning = alpha_lr_warning(eq, recommended)
    return (f"{text} {warning}" if warning else text), warning is not None


def _saved_alpha_cfg(c: dict):
    """A stand-in with the fields the alpha helpers read, from a saved config (a dict, keys may be missing), or None."""
    from types import SimpleNamespace

    try:
        return SimpleNamespace(network_type=str(c.get("network_type") or "lora"), finetune=bool(c.get("finetune")),
                               lora_rank=int(c.get("lora_rank") or 0), lora_alpha=float(c.get("lora_alpha") or 0),
                               optimizer=str(c.get("optimizer") or "adamw8bit"),
                               learning_rate=float(c.get("learning_rate") or 0), isolation=bool(c.get("isolation")),
                               weight_decay=float(c["weight_decay"]) if c.get("weight_decay") is not None
                               else TrainConfig.weight_decay,
                               lr_alpha_scale=bool(c.get("lr_alpha_scale")),  # (a saved config without it: off)
                               dop_weight=float(c["dop_weight"]) if c.get("dop_weight") is not None
                               else TrainConfig.dop_weight)  # (a saved config without it trained at the default)
    except (TypeError, ValueError):
        return None


def alpha_equivalent_text(c: dict) -> str:
    """For a saved config (a dict, keys may be missing): "acts like lr 1.9e-05 at alpha = rank" when it is a LoRA whose
    alpha differs from its rank and the optimizer takes the learning rate as given, else an empty string."""
    cfg = _saved_alpha_cfg(c)
    if cfg is None:
        return ""
    eq = lr_at_alpha_rank(cfg) if alpha_differs(cfg) else None
    return f"acts like lr {eq:.1e} at alpha = rank" if eq is not None else ""


def alpha_trained_text(c: dict) -> str:
    """For a saved config: "trains at 1.6e-03 (scaled x16 to alpha = rank)" when lr_alpha_scale was on and applied,
    else an empty string."""
    cfg = _saved_alpha_cfg(c)
    if cfg is None or alpha_lr_factor(cfg) == 1.0:
        return ""
    return f"trains at {trained_optimizer(cfg)[1]:.1e} (scaled x{alpha_lr_factor(cfg):g} to alpha = rank)"


KEEL_BAND_LOGIT_RANGE = 4.0  # Keel's noise bands span logit(sigma) in [-range, range] (sigma 0.018 to 0.982)


def keel_band_edges(bands: int) -> list[float]:
    """The sigma edges of Keel's noise bands: bands + 1 values from 0 to 1 (equal bands in logit sigma over
    [-KEEL_BAND_LOGIT_RANGE, +range], the ends open)."""
    r = KEEL_BAND_LOGIT_RANGE
    inner = [1.0 / (1.0 + math.exp(-(-r + 2.0 * r * k / bands))) for k in range(1, bands)]
    return [0.0] + inner + [1.0]


def keel_band_weights(spec: str, bands: int) -> list[float] | None:
    """keel_band_weights resolved to one multiplier per band: None (flat: "" or a single band), the identity hump
    (0.5 + 0.8 exp(-((c + 0.7) / 1.5)^2) at each band's logit centre c: about 1.3 over sigma 0.12 to 0.5, 0.5 at the
    ends), the subject plateau (0.6 + 0.7 exp(-(c / 2.2)^4): about 1.2 to 1.3 over sigma 0.18 to 0.82, where the
    face's detail and the body's silhouette form alike, 0.6 at the ends), or the listed numbers. Raises ValueError on
    a bad spec."""
    s = (spec or "").strip().lower()
    if bands <= 1 or s in ("", "flat"):
        return None
    if s in ("identity", "subject"):
        r = KEEL_BAND_LOGIT_RANGE
        centres = [-r + 2.0 * r * (k + 0.5) / bands for k in range(bands)]
        if s == "identity":
            return [round(0.5 + 0.8 * math.exp(-((c + 0.7) / 1.5) ** 2), 3) for c in centres]
        return [round(0.6 + 0.7 * math.exp(-((c / 2.2) ** 4)), 3) for c in centres]
    try:
        vals = [float(x) for x in s.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        raise ValueError(f"keel_band_weights must be empty, identity, subject or {bands} comma-separated numbers, "
                         f"got {spec!r}")
    if len(vals) != bands:
        raise ValueError(f"keel_band_weights lists {len(vals)} numbers for keel_bands {bands}")
    if any(not v > 0.0 for v in vals):
        raise ValueError("keel_band_weights must all be above 0")
    return vals


def keel_consensus_mode(spec: str, optimizer: str) -> str:
    """keel_consensus_mode resolved for an optimizer: auto = sign for keel5 / keel3, magnitude for keel5_fb / keel3_fb. Raises ValueError
    on a bad spec."""
    s = (spec or "auto").strip().lower()
    if s not in KEEL_CONSENSUS_MODES:
        raise ValueError(f"keel_consensus_mode must be auto, sign or magnitude, got {spec!r}")
    if s == "auto":
        return "magnitude" if (optimizer or "").lower() in KEEL_FB else "sign"
    return s


def family_named_in(text: str) -> str | None:
    """The model family a path, repo id or file name names (krea/Krea-2-Turbo: krea2), or None when it names none."""
    return _family_in((text or "").lower())


@functools.lru_cache(maxsize=2048)
def _family_in(hint: str) -> str | None:
    """family_named_in of a lower-case text. Kept: one config check asks for the same few names a dozen times, and the
    Train page's look at what goes together checks hundreds of configs after every change."""
    if "qwen-image" in hint or "qwen_image" in hint or "qwenimage" in hint:
        return "qwen_image21"
    # Tongyi-MAI/Z-Image-Turbo, z_image_turbo_bf16, zimage_turbo_...: the last path part only, so a FLUX.2 Klein file
    # in a folder named "zimage" stays Klein
    if re.search(r"(?<![a-z0-9])z[-_ ]?image", re.split(r"[\\/]", hint.rstrip("\\/"))[-1]):
        return "zimage"
    # circlestone-labs/Anima, anima-base-v1.0.safetensors, Gazingstars123/Anima-2.9B, anima-turbo-v1.2: the word "anima"
    # in the last path part, not followed by a letter (animagine, animal, animate), so a name that holds another family's
    # word before this one is not Anima
    if re.search(r"(?<![a-z0-9])anima(?![a-z])", re.split(r"[\\/]", hint.rstrip("\\/"))[-1]):
        return "anima"
    # ostris/ostris_mgit_preview, ostris_mgit_preview.safetensors, ostris-mgit, "ostris mgit": the last path part only (a
    # folder named after it holds the model's own files, whose names say nothing)
    if re.search(r"(?<![a-z0-9])ostris[-_ ]?mgit(?![a-z])", re.split(r"[\\/]", hint.rstrip("\\/"))[-1]):
        return "ostris_mgit"
    if any(s in hint for s in ("flux-3", "flux3", "flux_3", "flux.3")):
        return "flux3_klein"
    if any(s in hint for s in ("flux-2", "flux2", "flux_2", "flux.2")):
        # Klein 4B: black-forest-labs/FLUX.2-klein-base-4B, flux-2-klein-4b.safetensors, Comfy-Org/Flux-2-Klein-4B.
        # Only the last path part counts: a 9B file in a folder named "4b" stays 9B
        name = re.split(r"[\\/]", hint.rstrip("\\/"))[-1]
        if re.search(r"(?<![0-9a-z])4b(?![0-9a-z])", name):
            return "flux2_klein4b"
        return "flux2_klein"
    if "p-h3" in hint or "p_h3" in hint:  # PrunaAI/P-H3-Image, p-h3-image_bf16.safetensors (before "minimax")
        return "p_h3_image"
    # MiniMaxAI/MiniMax-H3-Image, minimax_h3_image_pruned_bf16.safetensors (before "minimax"), ostris' versioned
    # adapter for it, minimax_h3_image_training_adapter_v1.safetensors, and Fizgig's (fizgig_minimax_h3_image_training_
    # adapter.safetensors, ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter). Not the unversioned adapter of that
    # name: circlestone-labs' MiniMax-H3-Image-Training-Adapter is an image adapter for H3 itself
    if "minimax-h3-image" in hint or "minimax_h3_image" in hint:
        if "adapter" not in hint or "minimax_h3_image_training_adapter_v" in hint or "fizgig" in hint:
            return "minimax_h3_image"
    # Wan-AI/Wan2.2-TI2V-5B(-Diffusers), wan2.2_ti2v_5B_fp16.safetensors: the last path part only, with "ti2v" or a
    # word "5b" in it, so a 14B file (wan2.2_t2v_14B_a5b3) or a 5B folder's other files are not the 5B by name
    wan_name = re.split(r"[\\/]", hint.rstrip("\\/"))[-1]
    # Wan-AI/Wan2.2-T2V-A14B-Diffusers, Wan2.2-I2V-A14B, wan2.2_t2v_high_noise_14B_fp16.safetensors, ..._low_noise_...:
    # "a14b" or a "high_noise" / "low_noise" expert file, with t2v or i2v (the last path part only; a plain
    # wan2.2_t2v_14B name says neither and names no family)
    if re.search(r"wan[-_ ]?2[._-]?2", wan_name) and (
            re.search(r"(?<![0-9a-z])a14b(?![0-9a-z])", wan_name) or re.search(r"(?:high|low)[-_ ]?noise", wan_name)):
        if re.search(r"(?<![0-9a-z])i2v", wan_name):
            return "wan22_14b_i2v"
        if re.search(r"(?<![0-9a-z])t2v", wan_name):
            return "wan22_14b"
    if re.search(r"wan[-_ ]?2[._-]?2", wan_name) and re.search(r"ti2v|(?<![0-9a-z])5b(?![0-9a-z])", wan_name):
        return "wan22_5b"
    if re.search(r"(^|[^a-z0-9])pan[-_ ]?2", hint):  # IFM/PAN2, PAN2_nvfp4.safetensors, pan2_int8.safetensors
        return "pan2"
    # Lightricks/LTX-2.5-Diffusers, ltx-2.5-22b-distilled-lora-450-bf16.safetensors, ltx25 (before LTX-2.3's ltx2)
    if re.search(r"(?<![a-z0-9])ltx[-_ .]?2[-_ .]?5(?![0-9])", re.split(r"[\\/]", hint.rstrip("\\/"))[-1]):
        return "ltx25"
    # Lightricks/LTX-2.3, ltx-2.3-22b-dev.safetensors, ltx2: the last path part only (a word "ltx" with 2)
    if re.search(r"(?<![a-z0-9])ltx[-_ .]?2", re.split(r"[\\/]", hint.rstrip("\\/"))[-1]):
        return "ltx2"
    # SDXL and its fine-tune families (sd_xl_base_1.0.safetensors, Illustrious-XL, ponyDiffusionV6XL, noobaiXL): all the
    # SDXL architecture. After the families above, so a name that holds one of them wins; a word, not a substring
    # ("ponytail"), for the short one
    if any(s in hint for s in ("sdxl", "sd_xl", "sd-xl", "stable-diffusion-xl", "stable_diffusion_xl",
                               "illustrious", "noobai")) or re.search(r"(^|[^a-z0-9])pony(?!tail)", hint):
        return "sdxl"
    # Ideogram 4.6: ideogram-ai/Ideogram-4.6-dev(-Comfy), ideogram_4.6_bf16.safetensors, ideogram4.6, ideogram-4-6: the
    # version "4.6" (or 4-6, 4_6) right after the word, and not Ideogram 4's "4-fp8" / "4_int8..."; before the plain rule
    if re.search(r"ideogram[-_ ]?4[._-]?6(?![0-9])", hint):
        return "ideogram46"
    for word, family in (("ideogram", "ideogram4"), ("minimax", "minimax_h3"), ("fibo", "fibo2"), ("krea", "krea2"),
                         ("moss", "moss_image")):
        if word in hint:
            return family
    return None


def sampling_file_family(key: str, value: str) -> str | None:
    """The family a sampling model or sampling-only LoRA setting names: a LoRA by its file name only (a folder of the
    user's, /data/krea_stuff/moss_lora, says nothing; a LoRA of another model is stopped when it matches no layer),
    the sampling model by its name, else its whole path or repo id (a diffusers folder krea__Krea-2-Turbo/transformer).
    None for "", auto, or a name without a family."""
    if value in ("", "auto"):
        return None
    name = family_named_in(Path(value).name)
    if name is None and Path(value).name.lower() in ("high_noise_model.safetensors", "low_noise_model.safetensors"):
        # lightx2v's Wan 2.2 Lightning LoRAs name only their expert; the model is in the folder
        # (Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/low_noise_model.safetensors)
        name = family_named_in(Path(value).parent.name)
    return name or (family_named_in(value) if key == "sample_model_path" else None)


# LoRA target groups each family trains when lora_targets is empty. Krea 2 adds the attention output gate and its
# text-fusion stack, which Fizgig measured to be under-trained by the attention + feed-forward recipe (scaling a
# finished LoRA's text-fusion blocks x3 lifted likeness 2-7 points on several Krea 2 LoRAs).
_CORE_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
ARCH_DEFAULT_TARGETS = {"moss_image": _CORE_TARGETS, "fibo2": _CORE_TARGETS,
                        "krea2": _CORE_TARGETS + ("attn_gate", "text_fusion"), "qwen_image21": _CORE_TARGETS,
                        "flux3_klein": _CORE_TARGETS + ("mode_blocks",),  # Klein: every block's attention + MLP
                        "flux2_klein": _CORE_TARGETS,  # every block's attention + MLP, as ai-toolkit and Fizgig train
                        "flux2_klein4b": _CORE_TARGETS,  # the same block naming as the 9B
                        "minimax_h3": _CORE_TARGETS}  # H3: attn.qkv_proj, out_proj, mlp.fc1, fc2 (musubi-tuner's)
# (sample steps, sample CFG) per family at full quality, in this trainer's guidance convention (uncond + cfg * (cond -
# uncond), 1 = off): MOSS-Image's 25 steps at CFG 3.5 (community: CFG 2.5 makes good LoRAs look broken; the reference
# sampler's 20 steps at CFG 3 before 3.54.0); Bria's FIBO 2.0 pipeline, 30 steps at 5; Krea's pipeline, 28 steps
# at its guidance_scale 4.5, which computes cond + g * (cond - uncond): cfg 5.5 here; Qwen-Image 2.1 is meant to be
# sampled without guidance (ComfyUI's template: 25 steps at CFG 1; the diffusers pipeline 40)
ARCH_FULL_SAMPLE = {"moss_image": (25, 3.5), "fibo2": (30, 5.0), "krea2": (28, 5.5), "qwen_image21": (25, 1.0),
                    "flux3_klein": (50, 3.5)}  # FLUX 3 Klein Base: BFL's 50 steps at guidance 3.5 (diffusers' CFG)
# MiniMax H3 is guidance-distilled (no CFG); 30 steps as musubi-tuner's one-frame example (the pipeline: 49)
ARCH_FULL_SAMPLE["minimax_h3"] = (30, 1.0)
ARCH_FULL_SAMPLE["flux2_klein"] = (40, 4.5)  # FLUX.2 Klein 9B Base: Fizgig's preview settings (BFL's own: 20 at 3.5)
# Klein 4B Base: diffusers' Flux2KleinPipeline defaults (50 steps, guidance_scale 4.0), the pipeline BFL's card for
# FLUX.2-klein-base-4B uses. No turbo LoRA exists for 4B (ARCH_TURBO has none): the distilled FLUX.2-klein-4B as the
# sampling model takes 4 steps at CFG 1
ARCH_FULL_SAMPLE["flux2_klein4b"] = (50, 4.0)
# Each family's turbo LoRA (turbo_lora: auto downloads it) and the sampling it is made for. The shift only matters for
# MOSS-Image: the Krea 2 and FIBO 2.0 samplers take theirs from the image size.
#   MOSS-Image: lodestones' 8-step DMD LoRA distilled from Base (Fizgig's pick), at 12 steps (Fizgig: much better than
#               the card's 8), CFG 1, shift 5; it suits Base, not SFT, and can understate likeness (Fizgig, 20 Oct 2026)
#   Krea 2:     Comfy-Org's Krea 2 Turbo LoRA (rank 64), 8 steps, CFG 1 (ComfyUI's Krea 2 Turbo workflow)
#   FIBO 2.0:   Comfy-Org's FIBO 2.0 Turbo LoRA (Edit Turbo as a LoRA on dev), 4 steps, CFG 1 (Bria's Edit Turbo card)
#   Qwen-Image 2.1: Comfy-Org's Turbo LoRA (extracted from Qwen-Image-2.1-Turbo), 8 steps, CFG 1 (its model card), with
#               the Turbo checkpoint's own sigmas
ARCH_TURBO = {
    "moss_image": {"repo": "lodestones/Kromoss", "file": "8-steps-dmd-lora.safetensors", "strength": 1.0,
                   "steps": 12, "cfg": 1.0, "shift": 5.0},
    "krea2": {"repo": "Comfy-Org/Krea-2", "file": "loras/krea2_turbo_lora_rank_64_bf16.safetensors", "strength": 1.0,
              "steps": 8, "cfg": 1.0, "shift": 5.0},
    "fibo2": {"repo": "Comfy-Org/Fibo-2.0", "file": "loras/fibo_2.0_turbo_lora_avg_rank_270_bf16.safetensors",
              "strength": 1.0, "steps": 4, "cfg": 1.0, "shift": 5.0},
    "qwen_image21": {"repo": "Comfy-Org/Qwen-Image-2.1",
                     "file": "loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors", "strength": 1.0,
                     "steps": 8, "cfg": 1.0, "shift": 5.0},
    # MiniMax H3: lightx2v's FL2VA Turbo 8-step v1.0 (ComfyUI layout, blocks.N.attn.qkv_proj..., the port's names),
    # distilled at video shift 12 / audio 3 on 544p video: 8 steps at CFG 1 on the base schedule (its model card).
    # Untested on single frames
    "minimax_h3": {"repo": "Comfy-Org/MiniMax-H3",
                   "file": "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "strength": 1.0,
                   "steps": 8, "cfg": 1.0, "shift": 12.0},
}
# The sampling model a new setup of a family starts with (sample_model_path), its file, steps and CFG. FLUX.2 Klein 9B:
# the 4-step distilled Klein, as Fizgig's previews ("Use Distilled model for samples", on by default); BFL's fp8 repo
# holds that one file. Without it (cleared, or a full fine-tune) samples render on Base at ARCH_FULL_SAMPLE
ARCH_SAMPLE_MODEL = {"flux2_klein": {"path": "black-forest-labs/FLUX.2-klein-9b-fp8",
                                     "file": "flux-2-klein-9b-fp8.safetensors", "steps": 4, "cfg": 1.0}}
# FLUX.2 Klein 9B has none since 4.170.3. Before, auto took vafipas663/flux2-klein-base-9b-distill-lora (rank 256) at
# strength 1, whose card reports static noise above strength 0.5: on the real Base (23 Dec 2026, RTX 5090, int8 and
# nvfp4, 4 and 8 steps at CFG 1) every sample and probe was a field of scraps from step 0, with no face or body to score.
# The same prompts and seeds without it, 20 steps at CFG 3.5 (the default then), were clean
# Each family's training adapter (training_adapter: auto downloads it): a LoRA that is on while the LoRA trains and off
# while it samples, and never saved into it, so the trained LoRA works on the plain model. Fizgig measured on
# Qwen-Image 2.1: a LoRA trained without one collapses into texture or wobbles part-way, with no warning in the loss;
# with Fizgig's adapter likeness reached 77 against 56 without (and 76 with SimpleTuner's).
ARCH_TRAINING_ADAPTER: dict[str, dict] = {
    # since 4.88.0 a full fine-tune keeps it on too ("finetune", as Fizgig's trainer does whenever the adapter is on;
    # Fizgig has no Qwen-Image 2.1 fine-tune preset or measurement). Fine-tunes measured here before 4.88.0 ran without
    "qwen_image21": {"repo": "ShootTheSound/Fizgig-Qwen-Image-2.1-Training-Adapter",
                     "file": "fizgig_qwen_image_2.1_training_adapter_v2.safetensors", "finetune": True},
    # MiniMax H3 (CFG-distilled: musubi-tuner saw one-frame LoRAs break up within ~50 steps without an adapter or a
    # guidance loss): ostris' v3 adapters (rank 32, 0.31 GB each, the same 208 modules and key names as the others),
    # one per base: the fl2va file on FL2VA, the ref2va file ("ref2va_file") on Ref2VA, as Fizgig picks them since
    # 9.7.0 (it dropped circlestone-labs' image adapter, rank 64, 0.62 GB, FL2VA only, which RulZ AI Trainer used before
    # 3.15.0 on both bases; still usable as a path)
    # since 4.89.0 a full fine-tune keeps it on too ("finetune"): Fizgig's H3 adapter is a fixed option, on for LoRA and
    # fine-tune runs alike
    "minimax_h3": {"repo": "ostris/minimax_h3_training_adapter", "file": "minimax_h3_training_adapter_v3.safetensors",
                   "ref2va_file": "minimax_h3_ref2va_training_adapter_v3.safetensors", "finetune": True},
}


def training_adapter_for(family: str, model_path: str = "", cfg=None) -> tuple[str, str] | None:
    """(repo, file) of a family's own training adapter for this model_path (MiniMax H3: the Ref2VA base,
    "MiniMaxAI/MiniMax-H3#ref2va", gets its own), or None when the family has none. Z-Image: only the Turbo variant
    has one (cfg: the config, whose zimage_variant and files name it; without one the model_path does), Base gets None."""
    entry = ARCH_TRAINING_ADAPTER.get(family)
    if entry is None:
        return None
    if family == "zimage":
        variant = cfg.zimage_variant_resolved() if cfg is not None else resolve_zimage_variant("auto", model_path)
        if variant != "turbo":
            return None
    ref = str(model_path or "").strip().lower().endswith("#ref2va")
    return entry["repo"], entry.get("ref2va_file") if ref and entry.get("ref2va_file") else entry["file"]
# Each family's sampling LoRA (sample_lora: auto downloads it), applied with the turbo LoRA while samples render the
# family's base checkpoint, never in training. MOSS-Image: Kijai's SFT LoRA (SFT minus Base, rank 512, blocks 3, 4
# and 21-41 with their norms), so samples of a LoRA trained on Base show it as it looks on SFT. Kijai's card uses it
# at -0.5 on SFT to soften SFT's banding; on Base, +1 adds SFT's look
ARCH_SAMPLE_LORA = {
    "moss_image": {"repo": "Kijai/MOSS-image_experimental",
                   "file": "loras/moss_image_sft_lora_blocks_21_to_49_rank_512_bf16.safetensors", "strength": 1.0},
}
# (sample steps, sample CFG) per family by default: the turbo LoRA's
ARCH_SAMPLE_DEFAULTS = {fam: (t["steps"], t["cfg"]) for fam, t in ARCH_TURBO.items()}
# FLUX 3 Klein has no turbo LoRA here: on 31 Oct 2026 neither BFL nor Comfy-Org publishes one, and the community's
# need their own ComfyUI nodes (NoiseToNova's PDD, terminusresearch's flow-map extract) or call themselves a quick
# experiment (Muinez's 4-step, shift 3). It samples at full quality, or with BFL's distilled Klein as the sampling
# model (sample_model_path: 16 steps, CFG 1); a family without one is not in ARCH_SAMPLE_DEFAULTS (ARCH_FULL_SAMPLE's)

# Single files (model_source "files") come from Comfy-Org's ComfyUI repackages when a file is left empty: the diffusion
# model of the picked model in model_file_quant, the family's text encoder in text_encoder_file_quant, its VAE
COMFY_REPOS = {"moss_image": "Comfy-Org/MOSS-Image", "krea2": "Comfy-Org/Krea-2", "fibo2": "Comfy-Org/Fibo-2.0",
               "qwen_image21": "Comfy-Org/Qwen-Image-2.1",
               "flux3_klein": "black-forest-labs/flux-3-image-klein-comfy"}  # BFL's own ComfyUI files (gated)
# a quant's spelling in a repo's file names where it is not the config's (BFL's files: int8-convrot)
COMFY_QUANT_NAMES = {"flux3_klein": {"int8_convrot": "int8-convrot"}}
COMFY_REPOS["minimax_h3"] = "Comfy-Org/MiniMax-H3"
COMFY_DIFFUSION_FILES = {
    "OpenMOSS-Team/MOSS-Image-Base": "diffusion_models/moss_image_base_{quant}.safetensors",
    "OpenMOSS-Team/MOSS-Image-SFT": "diffusion_models/moss_image_sft_{quant}.safetensors",
    "krea/Krea-2-Raw": "diffusion_models/krea2_raw_{quant}.safetensors",
    "krea/Krea-2-Turbo": "diffusion_models/krea2_turbo_{quant}.safetensors",
    "briaai/Fibo-2.0-dev": "diffusion_models/fibo2_dev_{quant}.safetensors",
    "briaai/Fibo-2.0-edit-turbo": "diffusion_models/fibo2_edit_turbo_{quant}.safetensors",
    "Qwen/Qwen-Image-2.1": "diffusion_models/qwen_image_2.1_{quant}.safetensors",
    "Qwen/Qwen-Image-2.1-Turbo": "diffusion_models/qwen_image_2.1_turbo_{quant}.safetensors",
    "black-forest-labs/flux-3-image-klein-base": "diffusion_models/flux3-image-klein-base-{quant}.safetensors",
    "black-forest-labs/flux-3-image-klein": "diffusion_models/flux3-image-klein-{quant}.safetensors",
    "MiniMaxAI/MiniMax-H3": "diffusion_models/minimax_h3_fl2va_{quant}.safetensors",
    "MiniMaxAI/MiniMax-H3#ref2va": "diffusion_models/minimax_h3_ref2va_{quant}.safetensors",
}
COMFY_DIFFUSION_QUANTS = {"moss_image": ("int8_convrot", "bf16"), "krea2": ("int8_convrot", "fp8_scaled", "bf16"),
                          "fibo2": ("int8_convrot", "bf16"), "qwen_image21": ("int8_convrot", "bf16"),
                          "flux3_klein": ("int8_convrot", "nvfp4", "bf16")}
COMFY_TEXT_ENCODER_FILES = {"moss_image": "text_encoders/qwen3.5_9b_{quant}.safetensors",
                            "krea2": "text_encoders/qwen3vl_4b_{quant}.safetensors",
                            "fibo2": "text_encoders/qwen3vl_4b_{quant}.safetensors",
                            "qwen_image21": "text_encoders/qwen3vl_8b_{quant}.safetensors",
                            "flux3_klein": "text_encoders/qwen3vl_4b_{quant}.safetensors"}
COMFY_TEXT_ENCODER_QUANTS = {"moss_image": ("int8_convrot", "bf16"), "krea2": ("int8_convrot", "fp8_scaled", "bf16"),
                             "fibo2": ("int8_convrot", "bf16"), "qwen_image21": ("int8_convrot", "bf16"),
                             "flux3_klein": ("int8_convrot", "bf16")}
COMFY_VAE_FILES = {"moss_image": "vae/flux2-vae_small.safetensors", "krea2": "vae/qwen_image_vae.safetensors",
                   "fibo2": "vae/flux2-vae.safetensors", "qwen_image21": "vae/qwen_image_2.1_vae_bf16.safetensors",
                   "flux3_klein": "vae/flux2-vae.safetensors"}
# A text encoder file another family's repackage holds (family -> quant -> repo; the family's own COMFY_REPOS repo
# otherwise)
COMFY_TEXT_ENCODER_REPOS: dict[str, dict[str, str]] = {}
# FLUX.2 Klein 9B: no int8 release. BFL's own fp8 and bf16 files of the diffusion model live in one gated repo per
# format ({quant: (repo, file)}); Comfy-Org's repo holds the text encoder and the VAE, ungated. An fp8 file is read up
# to bf16 and quantized for the memory it runs in (transformer_quant), as any float file.
COMFY_REPOS["flux2_klein"] = "Comfy-Org/Flux-2-Klein-9B"
_BFL = "black-forest-labs/FLUX.2-klein"
COMFY_DIFFUSION_FILES["black-forest-labs/FLUX.2-klein-base-9B"] = {
    "fp8_scaled": (f"{_BFL}-base-9b-fp8", "flux-2-klein-base-9b-fp8.safetensors"),
    "bf16": (f"{_BFL}-base-9B", "flux-2-klein-base-9b.safetensors")}
COMFY_DIFFUSION_FILES["black-forest-labs/FLUX.2-klein-9B"] = {
    "fp8_scaled": (f"{_BFL}-9b-fp8", "flux-2-klein-9b-fp8.safetensors"),
    "bf16": (f"{_BFL}-9B", "flux-2-klein-9b.safetensors")}
COMFY_DIFFUSION_QUANTS["flux2_klein"] = ("fp8_scaled", "bf16")
COMFY_TEXT_ENCODER_FILES["flux2_klein"] = {"fp8_scaled": "split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors",
                                           "bf16": "split_files/text_encoders/qwen_3_8b.safetensors"}
COMFY_TEXT_ENCODER_QUANTS["flux2_klein"] = ("fp8_scaled", "bf16")
COMFY_VAE_FILES["flux2_klein"] = "split_files/vae/flux2-vae.safetensors"
# FLUX.2 Klein 4B (Apache 2.0, nothing gated): Comfy-Org/Flux-2-Klein-4B holds both diffusion models (bf16, 7.75 GB),
# the Qwen3-4B text encoder (bf16, 8.0 GB) and the same Flux2 VAE as the 9B (the latents are shared). Its fp4 text
# encoder (qwen_3_4b_fp4_flux2) is not read by this trainer, so only bf16 is offered
COMFY_REPOS["flux2_klein4b"] = "Comfy-Org/Flux-2-Klein-4B"
COMFY_DIFFUSION_FILES["black-forest-labs/FLUX.2-klein-base-4B"] = {
    "bf16": ("Comfy-Org/Flux-2-Klein-4B", "split_files/diffusion_models/flux-2-klein-base-4b.safetensors")}
COMFY_DIFFUSION_FILES["black-forest-labs/FLUX.2-klein-4B"] = {
    "bf16": ("Comfy-Org/Flux-2-Klein-4B", "split_files/diffusion_models/flux-2-klein-4b.safetensors")}
COMFY_DIFFUSION_QUANTS["flux2_klein4b"] = ("bf16",)
COMFY_TEXT_ENCODER_FILES["flux2_klein4b"] = {"bf16": "split_files/text_encoders/qwen_3_4b.safetensors"}
COMFY_TEXT_ENCODER_QUANTS["flux2_klein4b"] = ("bf16",)
COMFY_VAE_FILES["flux2_klein4b"] = "split_files/vae/flux2-vae.safetensors"
# The format the config's default (int8_convrot) means for a family that has no such file
COMFY_DEFAULT_QUANT = {"flux2_klein": "fp8_scaled", "flux2_klein4b": "bf16"}

# Ideogram 4 (ideogram-ai/ideogram-4-fp8, gated; the unsloth/ideogram-4-fp8 mirror is not): no bf16 release, the fp8
# weights are the source. Full sampling is Ideogram's V4_DEFAULT_20 preset, 20 steps at guidance 7 (its g * cond +
# (1 - g) * uncond is uncond + cfg * (cond - uncond) with cfg = g), the last 2 at 3; the turbo LoRA is ostris'
# TurboTime (rank 128, 847 MB; "good quality in as little as 2 steps with no CFG and no unconditional model", its
# samples at 8 steps), 8 steps at CFG 1. Comfy-Org's repackage: diffusion models in int8_convrot (9.58 GB), fp8_scaled
# (9.28 GB) and nvfp4_mixed (5.49 GB), its Flux2 VAE (0.34 GB); its Qwen3-VL-8B text encoder is the same model as
# Qwen-Image 2.1's, whose int8_convrot (9.35 GB) and bf16 (17.5 GB) files come from Comfy-Org/Qwen-Image-2.1, the
# fp8_scaled (10.6 GB) and nvfp4 (6.3 GB) ones from Comfy-Org/Ideogram-4.
MODEL_PRESETS["Ideogram-4"] = "ideogram-ai/ideogram-4-fp8"
ARCH_NAMES += ("ideogram4",)
ARCH_DEFAULT_TARGETS["ideogram4"] = _CORE_TARGETS
ARCH_FULL_SAMPLE["ideogram4"] = (20, 7.0)
ARCH_TURBO["ideogram4"] = {"repo": "ostris/ideogram_4_turbotime_lora", "file": "ideogram_4_turbotime_v1.safetensors",
                           "strength": 1.0, "steps": 8, "cfg": 1.0, "shift": 5.0}
ARCH_SAMPLE_DEFAULTS["ideogram4"] = (ARCH_TURBO["ideogram4"]["steps"], ARCH_TURBO["ideogram4"]["cfg"])  # with the LoRA on
# Families whose new setups (the form on picking the model, the wizard) start with the turbo LoRA off, though one
# exists: community reports say Ideogram 4's TurboTime LoRA at CFG 1 wrecks character LoRAs. A saved config's own
# turbo_lora ("auto" or a file) is never changed, and the LoRA stays one pick away (Turbo LoRA: auto).
ARCH_TURBO_DEFAULT_OFF = ("ideogram4",)
# Ideogram 4's guidance pass (guidance_lora: auto downloads it). Ideogram's pipeline answers the text-free pass with a
# second 9B transformer; ostris' rank-16 LoRA (109 MB, no alpha: strength 1) turns the conditional model into an
# approximation of it, on in that pass alone. 4.6 samples without guidance and needs none.
ARCH_GUIDANCE_LORA = {"ideogram4": {"repo": "ostris/ideogram_4_unconditional_lora",
                                    "file": "ideogram_4_unconditional_lora_r16.safetensors"}}
COMFY_REPOS["ideogram4"] = "Comfy-Org/Ideogram-4"
COMFY_DIFFUSION_FILES["ideogram-ai/ideogram-4-fp8"] = "diffusion_models/ideogram4_{quant}.safetensors"
COMFY_DIFFUSION_FILES["unsloth/ideogram-4-fp8"] = "diffusion_models/ideogram4_{quant}.safetensors"
COMFY_DIFFUSION_QUANTS["ideogram4"] = ("int8_convrot", "fp8_scaled", "nvfp4_mixed")
COMFY_TEXT_ENCODER_FILES["ideogram4"] = "text_encoders/qwen3vl_8b_{quant}.safetensors"
COMFY_TEXT_ENCODER_QUANTS["ideogram4"] = ("int8_convrot", "bf16", "fp8_scaled", "nvfp4")
COMFY_TEXT_ENCODER_REPOS["ideogram4"] = {"int8_convrot": "Comfy-Org/Qwen-Image-2.1", "bf16": "Comfy-Org/Qwen-Image-2.1"}
COMFY_VAE_FILES["ideogram4"] = "vae/flux2-vae.safetensors"
# Ideogram 4.6 (ideogram-ai/Ideogram-4.6-dev, gated, bf16 diffusers layout; ideogram-ai/Ideogram-4.6-dev-Comfy for the
# single files, gated too): the Ideogram 4 backbone plus a reference-picture path, the same Qwen3-VL-8B text encoder and
# Flux2 VAE. Single files: diffusion_models/ideogram_4.6_bf16 (18.56 GB) and _int8_convrot (9.59 GB), no fp8 or nvfp4
# file (the trainer makes nvfp4 from either on load). The text encoder is Ideogram 4's (Comfy-Org/Qwen-Image-2.1's int8_convrot /
# bf16), and the VAE the same Flux2 VAE file from Comfy-Org/Ideogram-4 (ungated), so that only the diffusion model needs
# the gated repo. 12 steps without guidance is the released model's sampling (Ideogram's V4_6_TURBO_12), so full
# sampling and the defaults are the same, and there is no turbo LoRA.
MODEL_PRESETS["Ideogram-4.6"] = "ideogram-ai/Ideogram-4.6-dev"
ARCH_NAMES += ("ideogram46",)
ARCH_DEFAULT_TARGETS["ideogram46"] = _CORE_TARGETS
ARCH_FULL_SAMPLE["ideogram46"] = (12, 1.0)
ARCH_SAMPLE_DEFAULTS["ideogram46"] = (12, 1.0)
COMFY_REPOS["ideogram46"] = "ideogram-ai/Ideogram-4.6-dev-Comfy"
COMFY_DIFFUSION_FILES["ideogram-ai/Ideogram-4.6-dev"] = "diffusion_models/ideogram_4.6_{quant}.safetensors"
COMFY_DIFFUSION_QUANTS["ideogram46"] = ("int8_convrot", "bf16")
COMFY_TEXT_ENCODER_FILES["ideogram46"] = "text_encoders/qwen3vl_8b_{quant}.safetensors"
COMFY_TEXT_ENCODER_QUANTS["ideogram46"] = ("int8_convrot", "bf16")
COMFY_TEXT_ENCODER_REPOS["ideogram46"] = {"int8_convrot": "Comfy-Org/Qwen-Image-2.1", "bf16": "Comfy-Org/Qwen-Image-2.1"}
COMFY_VAE_FILES["ideogram46"] = "vae/flux2-vae.safetensors"
# a family whose VAE is in another repo than its diffusion model (the gate): family -> repo
COMFY_VAE_REPOS = {"ideogram46": "Comfy-Org/Ideogram-4"}
# MiniMax H3 (Comfy-Org/MiniMax-H3, sizes from the Hub): the pruned files replace the ~13B AdaLN parameters by a
# precomputed curve table: pruned_int8_convrot 21.0 GB (the one for 16 GB cards), pruned_bf16 40.2 GB, int8_convrot
# 34.0 GB, bf16 66.3 GB (full files are pruned on load, h3/loading.py); Qwen3-VL-32B cut to 50 layers: int8_convrot
# 27.1 GB, nvfp4_awq 15.7 GB, bf16 51.5 GB; the video VAE fp16 5.2 GB (+ the audio VAE, 0.6 GB, fetched by h3/loading)
COMFY_DIFFUSION_QUANTS["minimax_h3"] = ("pruned_int8_convrot", "pruned_bf16", "int8_convrot", "bf16")
COMFY_TEXT_ENCODER_FILES["minimax_h3"] = "text_encoders/qwen3vl_32b_minimax_h3_{quant}.safetensors"
COMFY_TEXT_ENCODER_QUANTS["minimax_h3"] = ("int8_convrot", "nvfp4_awq", "bf16")
COMFY_VAE_FILES["minimax_h3"] = "vae/minimax_h3_video_vae_fp16.safetensors"

# P-H3-Image (PrunaAI): MiniMax H3 fine-tuned into an 8-step, guidance-free text-to-image model (rulztrainer.ph3).
# PrunaAI/P-H3-Image-Comfy (sizes from the Hub): the pruned transformer with Pruna's LoRA merged, int8_convrot 21.2 GB,
# bf16 40.5 GB (w4a8, 13.4 GB, reads as a file you set: decoded to int8, rulztrainer.quant); the Qwen3-VL-4B text
# encoder with its text connector, int8_convrot 5.1 GB, bf16 9.1 GB; the single-frame VAE, bf16 5.6 GB (its int8 file,
# 3.1 GB, is read too).
# Training adapter: ostris' P-H3-Image adapter (rank 16, 0.16 GB), what ai-toolkit trains P-H3-Image with by default:
# the model is step- and guidance-distilled, so a LoRA trained on it bare drifts the way H3's do
MODEL_PRESETS["P-H3-Image"] = "PrunaAI/P-H3-Image"
ARCH_NAMES += ("p_h3_image",)
ARCH_DEFAULT_TARGETS["p_h3_image"] = _CORE_TARGETS
ARCH_FULL_SAMPLE["p_h3_image"] = (8, 1.0)  # the checkpoint's own 8-sigma grid, no guidance (no turbo LoRA needed)
# Since 4.92.0 a full fine-tune keeps it on too ("finetune", as the other H3 models; Fizgig has no P-H3-Image)
ARCH_TRAINING_ADAPTER["p_h3_image"] = {"repo": "ostris/minimax_h3_training_adapter",
                                       "file": "p_h3_image_training_adapter_v1.safetensors", "finetune": True}
COMFY_REPOS["p_h3_image"] = "PrunaAI/P-H3-Image-Comfy"
COMFY_DIFFUSION_FILES["PrunaAI/P-H3-Image"] = "diffusion_models/p-h3-image_{quant}.safetensors"
COMFY_DIFFUSION_QUANTS["p_h3_image"] = ("int8_convrot", "bf16")
COMFY_TEXT_ENCODER_FILES["p_h3_image"] = "text_encoders/p-h3-image_text_encoder_{quant}.safetensors"
COMFY_TEXT_ENCODER_QUANTS["p_h3_image"] = ("int8_convrot", "bf16")
COMFY_VAE_FILES["p_h3_image"] = "vae/p-h3-image_vae_bf16.safetensors"

# MiniMax-H3-Image (MiniMaxAI, November 2026): H3's transformer without the audio stream, distilled to 6 steps with one
# output head per step and no guidance, with its own image VAE (rulztrainer.h3image). Comfy-Org/MiniMax-H3-Image
# (sizes from the Hub): the pruned transformer as int8_convrot 21.0 GB, bf16 40.2 GB or w4a8 12.5 GB (ComfyUI's 4-bit
# format, decoded on read to the int8 weight it stands for: a smaller download, int8's memory); the image VAE fp16
# 1.2 GB. The text encoder is MiniMax H3's, the same files byte for byte (the Hub's sha256), so they come from
# Comfy-Org/MiniMax-H3 and a copy already downloaded for H3 is reused.
# Training adapter: ostris' MiniMax-H3-Image adapter (rank 16, 0.16 GB, the port's names, no alpha), what ai-toolkit
# trains the model with by default since its commit 5b1670a (10 Nov 2026): the model is step- and guidance-distilled.
# ai-toolkit trains it on the 6 sampling sigmas only (archs.MiniMaxH3ImageArch.reference_sigmas)
MODEL_PRESETS["MiniMax-H3-Image"] = "MiniMaxAI/MiniMax-H3-Image"
ARCH_NAMES += ("minimax_h3_image",)
ARCH_DEFAULT_TARGETS["minimax_h3_image"] = _CORE_TARGETS
ARCH_FULL_SAMPLE["minimax_h3_image"] = (6, 1.0)  # the checkpoint's own 6 sigmas and heads, no guidance
# Since 4.93.0 `auto` uses Fizgig's adapter instead (rank 16 on attention + MLP of the 50 blocks, alpha 16, kohya names
# lora_unet_blocks_N_attn_qkv_proj...: the same 200 layers and shapes as ostris', without the token refiner's 8). Fizgig
# trained it on 7.6k photos plus 1k of the model's own 6-step renders; without it a 16-epoch LoRA on a 53-photo set drew
# caricatures, with it photographic skin and a clear likeness (Fizgig's own check, by eye). ostris' v1
# (MINIMAX_H3_IMAGE_OSTRIS_ADAPTER, ai-toolkit's default) can still be set by path. A full fine-tune keeps it on too
# ("finetune", since 4.92.0), as Fizgig fine-tunes this model
ARCH_TRAINING_ADAPTER["minimax_h3_image"] = {"repo": "ShootTheSound/Fizgig-MiniMax-H3-Image-Training-Adapter",
                                             "file": "fizgig_minimax_h3_image_training_adapter.safetensors",
                                             "finetune": True}
MINIMAX_H3_IMAGE_OSTRIS_ADAPTER = {"repo": "ostris/minimax_h3_training_adapter",
                                   "file": "minimax_h3_image_training_adapter_v1.safetensors"}
# circlestone-labs' undistill adapter (rank 64, 0.62 GB, the port's names, the same 208 layers as ostris', no alpha;
# read from its header, 26 December 2026), which diffusion-pipe trains the model with (its commit c0daeaf). It was made
# with continuous noise levels, so the 6 heads, each distilled at one sigma, take any sigma in their interval.
# diffusion-pipe draws sigmoid(N(0, 1)) without a shift, at 1024 px or more, and picks the head as the port does
# (h3.model.pdd_span). Set by path only: auto stays Fizgig's. Not run on a GPU nor compared with Fizgig's adapter here
MINIMAX_H3_IMAGE_UNDISTILL_ADAPTER = {"repo": "circlestone-labs/MiniMax-H3-Image-Undistill-Lora",
                                      "file": "minimax_h3_image_undistill_lora.safetensors"}


def is_undistill_adapter(path: str) -> bool:
    """Whether a training adapter file is circlestone-labs' undistill adapter for MiniMax-H3-Image, by its own name."""
    return "undistill" in re.split(r"[\\/]", str(path or ""))[-1].lower()


COMFY_REPOS["minimax_h3_image"] = "Comfy-Org/MiniMax-H3-Image"
COMFY_DIFFUSION_FILES["MiniMaxAI/MiniMax-H3-Image"] = "diffusion_models/minimax_h3_image_{quant}.safetensors"
COMFY_DIFFUSION_QUANTS["minimax_h3_image"] = ("int8_convrot", "bf16", "w4a8")
COMFY_QUANT_NAMES["minimax_h3_image"] = {"int8_convrot": "pruned_int8_convrot", "bf16": "pruned_bf16",
                                         "w4a8": "pruned_w4a8"}  # every file of it is the pruned-AdaLN one
COMFY_TEXT_ENCODER_FILES["minimax_h3_image"] = COMFY_TEXT_ENCODER_FILES["minimax_h3"]
COMFY_TEXT_ENCODER_QUANTS["minimax_h3_image"] = COMFY_TEXT_ENCODER_QUANTS["minimax_h3"]
COMFY_TEXT_ENCODER_REPOS["minimax_h3_image"] = {q: COMFY_REPOS["minimax_h3"]
                                                for q in COMFY_TEXT_ENCODER_QUANTS["minimax_h3"]}
COMFY_VAE_FILES["minimax_h3_image"] = "vae/minimax_h3_image_vae_fp16.safetensors"

# PAN 2 (IFM, November 2026): the 29B video model, trained here on stills as one-frame videos (rulztrainer.pan2), the
# way IFM's own trainer mixes images in. IFM/PAN2 is a diffusers folder of about 81 GB (transformer 63, Qwen3.5-9B
# text encoder 15, Wan 2.2 VAE 2.7). Nobody publishes single files of it: scripts/pan2/convert_pan2.py makes them
# (int8_convrot 39.8 GB with the fp32 norm layers kept or 27.4 GB without, nvfp4 15.5 GB; text encoder 8.4 / 4.6 GB;
# VAE fp16 1.3 GB), so model_source "files" needs all three files set (COMFY_REPOS has no entry: nothing to fetch).
# Sampling: the released 50 steps at CFG 2.5 on shift 9, with its structured negative prompt. No turbo LoRA and no
# training adapter exist for it (the model is not distilled).
MODEL_PRESETS["PAN-2"] = "IFM/PAN2"
ARCH_NAMES += ("pan2",)
ARCH_DEFAULT_TARGETS["pan2"] = _CORE_TARGETS
ARCH_FULL_SAMPLE["pan2"] = (50, 2.5)

MODEL_PRESETS["Wan 2.2 TI2V-5B"] = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
ARCH_NAMES += ("wan22_5b",)
ARCH_DEFAULT_TARGETS["wan22_5b"] = _CORE_TARGETS
ARCH_FULL_SAMPLE["wan22_5b"] = (40, 5.0)
COMFY_REPOS["wan22_5b"] = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
COMFY_DIFFUSION_FILES["Wan-AI/Wan2.2-TI2V-5B-Diffusers"] = "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"
COMFY_DIFFUSION_QUANTS["wan22_5b"] = ("bf16",)
COMFY_TEXT_ENCODER_FILES["wan22_5b"] = {
    "bf16": "split_files/text_encoders/umt5_xxl_fp16.safetensors",
    "fp8_scaled": "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "int8_convrot": "split_files/text_encoders/umt5_xxl_int8_convrot.safetensors"}
COMFY_TEXT_ENCODER_QUANTS["wan22_5b"] = ("bf16", "fp8_scaled", "int8_convrot")
COMFY_VAE_FILES["wan22_5b"] = "split_files/vae/wan2.2_vae.safetensors"
COMFY_DEFAULT_QUANT["wan22_5b"] = "bf16"

# Wan 2.2 A14B (Wan-AI, Apache-2.0, not gated; rulztrainer.wan22): text-to-video and image-to-video models of two 14B
# experts, a high-noise one for sigma >= the boundary (0.875 T2V, 0.9 I2V) and a low-noise one below it, on the Wan 2.1
# VAE (16 channels, 8x) with the 5B's UMT5-XXL. Both experts train in one run (a pair, one LoRA each; the trainer swaps
# them) or one alone (wan_experts). Full sampling is Wan's own: 40 steps, T2V shift 12 and CFG 4 (high) / 3 (low), I2V
# shift 5 and CFG 3.5 / 3.5; with lightx2v's Lightning LoRA pair (Apache-2.0, rank 64, a LoRA per expert) 4 steps at CFG 1
# on shift 5, the high expert for the first two steps and the low one for the last two (the boundary does that).
# Single files: Comfy-Org's wan2.2_{t2v,i2v}_{high,low}_noise_14B_{fp16,fp8_scaled}.safetensors (28.6 / 14.3 GB each),
# wan_2.1_vae.safetensors (254 MB); the text encoder files are the 5B's.
WAN22_14B_FAMILIES = ("wan22_14b", "wan22_14b_i2v")
MODEL_PRESETS["Wan 2.2 T2V-A14B"] = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
MODEL_PRESETS["Wan 2.2 I2V-A14B"] = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
ARCH_NAMES += WAN22_14B_FAMILIES
WAN_EXPERTS = ("both", "high", "low")
WAN22_14B_FULL_CFG = {"wan22_14b": (4.0, 3.0), "wan22_14b_i2v": (3.5, 3.5)}  # (high, low)
for _fam in WAN22_14B_FAMILIES:
    ARCH_DEFAULT_TARGETS[_fam] = _CORE_TARGETS
    ARCH_FULL_SAMPLE[_fam] = (40, WAN22_14B_FULL_CFG[_fam][0])
    COMFY_REPOS[_fam] = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
    COMFY_DIFFUSION_QUANTS[_fam] = ("bf16", "fp8_scaled")
    COMFY_QUANT_NAMES[_fam] = {"bf16": "fp16", "fp8_scaled": "fp8_scaled"}  # (Comfy-Org names its bf16 file fp16)
    COMFY_TEXT_ENCODER_FILES[_fam] = COMFY_TEXT_ENCODER_FILES["wan22_5b"]
    COMFY_TEXT_ENCODER_QUANTS[_fam] = COMFY_TEXT_ENCODER_QUANTS["wan22_5b"]
    COMFY_VAE_FILES[_fam] = "split_files/vae/wan_2.1_vae.safetensors"
    COMFY_DEFAULT_QUANT[_fam] = "fp8_scaled"  # the default model_file_quant (int8_convrot) has no file: the half-size one
# the two files of each family, per expert ({expert} high | low, {quant} fp16 | fp8_scaled), for comfy_files
WAN22_14B_FILES = {"wan22_14b": "split_files/diffusion_models/wan2.2_t2v_{expert}_noise_14B_{quant}.safetensors",
                   "wan22_14b_i2v": "split_files/diffusion_models/wan2.2_i2v_{expert}_noise_14B_{quant}.safetensors"}
for _repo, _fam in (("Wan-AI/Wan2.2-T2V-A14B-Diffusers", "wan22_14b"), ("Wan-AI/Wan2.2-I2V-A14B-Diffusers", "wan22_14b_i2v")):
    COMFY_DIFFUSION_FILES[_repo] = WAN22_14B_FILES[_fam]
# lightx2v/Wan2.2-Lightning (Apache-2.0): a 4-step LoRA per expert, rank 64, ComfyUI key names (diffusion_model.blocks...
# .lora_down / .lora_up / .alpha), 1.23 GB each. turbo_lora is the high-noise file and turbo_lora_2 the low-noise one
WAN22_LIGHTNING_REPO = "lightx2v/Wan2.2-Lightning"
WAN22_LIGHTNING = {
    "wan22_14b": {"high": "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/high_noise_model.safetensors",
                  "low": "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/low_noise_model.safetensors"},
    "wan22_14b_i2v": {"high": "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors",
                      "low": "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors"}}
for _fam in WAN22_14B_FAMILIES:
    ARCH_TURBO[_fam] = {"repo": WAN22_LIGHTNING_REPO, "file": WAN22_LIGHTNING[_fam]["high"],
                        "file_2": WAN22_LIGHTNING[_fam]["low"], "strength": 1.0, "steps": 4, "cfg": 1.0,
                        "shift": 5.0}
    ARCH_SAMPLE_DEFAULTS[_fam] = (ARCH_TURBO[_fam]["steps"], ARCH_TURBO[_fam]["cfg"])
# Weight sizes in GB, ESTIMATES (14.3 B parameters per expert, one expert on the GPU at a time: bf16 28.6, int8 14.3,
# nvfp4 about 8 at 4.5 bits a weight); UMT5-XXL as the 5B's; the Wan 2.1 VAE 0.25
WAN22_14B_PARAMS = 14.3e9
WAN22_14B_MEMORY_GB = {"transformer": {"bf16": 28.6, "int8": 14.3, "nvfp4": 8.0},
                       "text_encoder": {"bf16": 11.4, "fp8": 6.7, "int8": 5.7},
                       "vae": 0.25}

# LTX-2.3 (Lightricks, rulztrainer.ltx2): the 22B text-to-video + audio model. Lightricks/LTX-2.3's all-in-one file
# (ltx-2.3-22b-dev.safetensors, bf16 46.1 GB; Lightricks/LTX-2.3-fp8's fp8 file 29.1 GB) holds the transformer, the
# text connectors, the video and audio VAEs and the vocoder, so vae_file can stay empty (the same file). The Gemma 3 12B
# text encoder comes from Comfy-Org/ltx-2 (bf16 24.4 GB, fp8_scaled 13.2 GB, fp4_mixed 9.4 GB), the tokenizer from
# inside it. Samples default to Lightricks' distilled LoRA (rank 384, 7.6 GB) at strength 1, 8 steps, CFG 1, as the
# sampling-only turbo LoRA; without it (turbo_lora "") the dev schedule, 30 steps, CFG 3 (audio CFG 7).
# Lightricks' t2v LoRA recipe: rank 32, lr 1e-4, to_q / to_k / to_v / to_out.0 of every attention.
# Licence: LTX-2 Community License (free under $10M yearly revenue; a LoRA is a derivative, distributed under it with
# a full copy: every saved LoRA carries the base file's licence text in its metadata).
MODEL_PRESETS["LTX-2.3"] = "Lightricks/LTX-2.3"
ARCH_NAMES += ("ltx2",)
ARCH_DEFAULT_TARGETS["ltx2"] = ("q", "k", "v", "o", "audio_q", "audio_k", "audio_v", "audio_o", "av_q", "av_k", "av_v",
                                "av_o")
ARCH_FULL_SAMPLE["ltx2"] = (30, 3.0)
LTX2_REPO = "Lightricks/LTX-2.3"
LTX2_MODEL_FILES = {"bf16": (LTX2_REPO, "ltx-2.3-22b-dev.safetensors"),
                    "fp8": ("Lightricks/LTX-2.3-fp8", "ltx-2.3-22b-dev-fp8.safetensors")}
LTX2_TEXT_ENCODER_REPO = "Comfy-Org/ltx-2"
COMFY_REPOS["ltx2"] = LTX2_REPO
COMFY_DIFFUSION_FILES[LTX2_REPO] = dict(LTX2_MODEL_FILES)
COMFY_DIFFUSION_QUANTS["ltx2"] = ("bf16", "fp8")
COMFY_TEXT_ENCODER_FILES["ltx2"] = {"fp8_scaled": "split_files/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors",
                                    "bf16": "split_files/text_encoders/gemma_3_12B_it.safetensors",
                                    "fp4_mixed": "split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors"}
COMFY_TEXT_ENCODER_QUANTS["ltx2"] = ("fp8_scaled", "bf16", "fp4_mixed")
COMFY_TEXT_ENCODER_REPOS["ltx2"] = {q: LTX2_TEXT_ENCODER_REPO for q in COMFY_TEXT_ENCODER_QUANTS["ltx2"]}
COMFY_VAE_FILES["ltx2"] = ""  # inside the model file
# the defaults model_file_quant / text_encoder_file_quant (int8_convrot) name no LTX file: these are fetched instead
LTX2_DEFAULT_QUANTS = {"model": "bf16", "text_encoder": "fp8_scaled"}
ARCH_TURBO["ltx2"] = {"repo": LTX2_REPO, "file": "ltx-2.3-22b-distilled-lora-384.safetensors", "strength": 1.0,
                      "steps": 8, "cfg": 1.0, "shift": 1.0}
ARCH_SAMPLE_DEFAULTS["ltx2"] = (ARCH_TURBO["ltx2"]["steps"], ARCH_TURBO["ltx2"]["cfg"])
# Weight sizes in GB, ESTIMATES from the files and parameter counts (not measured on a run), for the WebUI's memory plan
LTX2_PARAMS = 22.0e9
LTX2_MEMORY_GB = {"transformer": {"bf16": 38.0, "fp8": 21.0, "int8": 19.0, "nvfp4": 11.0},
                  "text_encoder": {"bf16": 24.4, "fp8": 13.2, "int8": 12.5, "fp4": 9.4},
                  "vae": 2.0}

# LTX-2.5 (Lightricks, rulztrainer.ltx2.loading25): the LTX-2.3 model's successor, trained from its gated diffusers repo
# (model_source hf; the split Comfy files are not read yet). transformer_full/ is the trainable full model (bf16 about
# 38 GB); the folder's transformer/ is the distilled DiT and is refused. The text encoder is Gemma 4 Unified (about
# 24 GB, its transformers need 5.14.1 or later), the VAEs and the vocoder come from the same repo, and samples default
# to the repo's distilled LoRA (rank 450, 9.7 GB) at strength 1, 8 steps, CFG 1. Lightricks' card says the model was
# trained on long single-paragraph audio-visual captions and degrades on short prompts. Same settings as LTX-2.3 otherwise.
# Licence: LTX-2.x Community License Agreement (section 3.5: a LoRA given to anyone comes with written notice that it
# is subject to the agreement; a company with $10M or more in yearly revenue needs a paid licence from Lightricks).
MODEL_PRESETS["LTX-2.5"] = "Lightricks/LTX-2.5-Diffusers"
ARCH_NAMES += ("ltx25",)
ARCH_DEFAULT_TARGETS["ltx25"] = ARCH_DEFAULT_TARGETS["ltx2"]
ARCH_FULL_SAMPLE["ltx25"] = ARCH_FULL_SAMPLE["ltx2"]
LTX25_REPO = "Lightricks/LTX-2.5-Diffusers"
ARCH_TURBO["ltx25"] = {"repo": LTX25_REPO, "file": "ltx-2.5-22b-distilled-lora-450-bf16.safetensors", "strength": 1.0,
                       "steps": 8, "cfg": 1.0, "shift": 1.0}
ARCH_SAMPLE_DEFAULTS["ltx25"] = (ARCH_TURBO["ltx25"]["steps"], ARCH_TURBO["ltx25"]["cfg"])
# Weight sizes in GB, ESTIMATES from the repo's folder sizes and parameter counts (not measured on a run)
LTX25_MEMORY_GB = {"transformer": {"bf16": 38.0, "int8": 19.0, "nvfp4": 11.0},
                   "text_encoder": {"bf16": 24.0, "int8": 12.0, "fp4": 8.0},
                   "vae": 2.0}

# Suggested starting settings for a family where TrainConfig's own defaults do not fit it (family_run_defaults). They
# are NOT applied automatically (4.25.0): the README lists them as starting points, and the wizard recommends the
# rank and learning rate it already knows. Wan 2.2 TI2V-5B:
#   resolution 640        about 480p's area (832 x 480 = 399,360 px; 640^2 = 409,600, a multiple of the 32 px bucket
#                         grid), the size diffusers' WanPipeline renders by default (height 480, width 832); the model
#                         itself was released for 720p (1280 x 704)
#   video_resolution 0    clips at the training resolution (480p): a 49-frame clip at 640^2 is 13 latent frames of
#                         20 x 20 tokens, 5,200 tokens, against the 27,000 of the model's own 121 frames at 720p
#   sample 832 x 480, 49 frames   WanPipeline's size, about 2 s at 24 fps on the VAE's 4k + 1 grid (its own 81
#                         frames halved, as PAN 2 / H3's training-data presets are about 2 s)
#   lora_rank 32, lora_alpha 32, learning_rate 1e-4   ai-toolkit's: its job defaults (ui jobConfig.ts: linear 32,
#                         linear_alpha 32, lr 1e-4), which its Wan 2.2 TI2V-5B model entry (ui.tsx) leaves as they are,
#                         and its Wan 2.2 example (train_lora_wan22_14b_24gb.yaml); the WebUI wizard's basics agree
ARCH_RUN_DEFAULTS: dict[str, dict] = {
    "wan22_5b": {"resolution": 640, "video_resolution": 0, "sample_width": 832, "sample_height": 480,
                 "sample_frames": 49, "lora_rank": 32, "lora_alpha": 32.0, "learning_rate": 1e-4},
    # LTX-2.3: Lightricks' t2v LoRA example (ltx-trainer configs/t2v_lora.yaml: rank 32, alpha 32, lr 1e-4, its
    # shifted logit-normal sigmas = timestep_sampling reference); 512 px clips of 49 frames (about 2 s at 24 fps on
    # the VAE's 8k + 1 grid), samples 768 x 512 (multiples of its 32 px grid)
    "ltx2": {"resolution": 512, "video_resolution": 0, "sample_width": 768, "sample_height": 512,
             "sample_frames": 49, "lora_rank": 32, "lora_alpha": 32.0, "learning_rate": 1e-4,
             "timestep_sampling": "reference"},
}
ARCH_RUN_DEFAULTS["ltx25"] = ARCH_RUN_DEFAULTS["ltx2"]  # LTX-2.5: the same example (Lightricks' LTX-2.x trainer)
# Wan 2.2 A14B: ai-toolkit's 14B example (train_lora_wan22_14b_24gb.yaml: rank 32, lr 1e-4, 33-frame clips at 16 fps on
# the VAE's 4k + 1 grid); 512 px (a multiple of the 16 px bucket grid), samples 832 x 480 (Wan's own size)
ARCH_RUN_DEFAULTS["wan22_14b"] = {"resolution": 512, "video_resolution": 0, "sample_width": 832, "sample_height": 480,
                                  "sample_frames": 33, "lora_rank": 32, "lora_alpha": 32.0, "learning_rate": 1e-4}
ARCH_RUN_DEFAULTS["wan22_14b_i2v"] = ARCH_RUN_DEFAULTS["wan22_14b"]

# Weight sizes in GB, ESTIMATES (from the parameter counts, not measured on a run): Wan 2.2 TI2V-5B's DiT is 5.0B
# parameters (bf16 about 10 GB, int8 about 5 GB, nvfp4 about 3 GB at about 4.5 bits a weight); UMT5-XXL's encoder about
# 5.7B (fp16 / bf16 about 11.4 GB, fp8 about 6.7 GB with its kept layers, int8 about 5.7 GB); the Wan 2.2 VAE about
# 1.4 GB. For the WebUI's memory plan (its MODEL_GB rows)
WAN22_5B_PARAMS = 5.0e9
WAN22_5B_MEMORY_GB = {"transformer": {"bf16": 10.0, "int8": 5.0, "nvfp4": 3.0},
                      "text_encoder": {"bf16": 11.4, "fp8": 6.7, "int8": 5.7},
                      "vae": 1.4}


def family_run_defaults(family: str) -> dict:
    """The TrainConfig fields (and values) a family starts from instead of TrainConfig's defaults ({} for none)."""
    return dict(ARCH_RUN_DEFAULTS.get(family, {}))


# families that train on video clips (train_frames) and render samples and probes as clips (sample_frames,
# probe_frames). MiniMax H3 is the video + audio model, not MiniMax-H3-Image or P-H3-Image (stills only).
VIDEO_ARCHS = VIDEO_FAMILIES  # (defined in capabilities.py, with the rest of what each family cannot do)

# The Train tab's "Training data" menu for a video model: what the dataset holds sets the clip frames and which layers
# train. Photos only: the feed-forward layers of every block (adamanthy's image-only recipe in musubi-tuner for H3,
# include_patterns blocks.N.mlp.(fc1|fc2): the attention, which carries motion, is left alone). Mixed: clips train
# the whole LoRA, batches of photos its feed-forward layers only (still_lora_targets; his "very experimental" mixed
# recipe). Video only: the whole LoRA on every block.
STILL_FFN_TARGETS = ("ffn_up_gate", "ffn_down")
VIDEO_PRESET_FRAMES = {"minimax_h3": 39, "pan2": 49, "wan22_5b": 49, "ltx2": 49, "ltx25": 49,
                       "wan22_14b": 33, "wan22_14b_i2v": 33}  # about 2 s at 24 fps, on each VAE's frame grid (17n + 5, 4k + 1, 8k + 1)
VIDEO_DATA_PRESETS = {"video": "Video only", "photos": "Photos only", "mixed": "Photos + video (mixed)"}


def video_data_preset(name: str, family: str, train_frames: int = 1) -> dict:
    """The settings a "Training data" preset puts on the form for a video family. A clip preset keeps a frame count
    already above 1 (the user's own); else about 2 seconds."""
    if name not in VIDEO_DATA_PRESETS:
        raise ValueError(f"unknown training data preset {name!r} (one of {', '.join(VIDEO_DATA_PRESETS)})")
    frames = int(train_frames) if int(train_frames or 1) > 1 else VIDEO_PRESET_FRAMES.get(family, 49)
    every = list(ARCH_DEFAULT_TARGETS.get(family, _CORE_TARGETS))
    if name == "photos":
        return {"train_frames": 1, "lora_targets": list(STILL_FFN_TARGETS), "lora_blocks": "all",
                "still_lora_targets": [], "still_lora_blocks": ""}
    if name == "mixed":  # (the stills' feed-forward layers are in the LoRA: LTX-2.3's default leaves them out)
        every += [t for t in STILL_FFN_TARGETS if t not in every]
        return {"train_frames": frames, "lora_targets": every, "lora_blocks": "",
                "still_lora_targets": list(STILL_FFN_TARGETS), "still_lora_blocks": ""}
    return {"train_frames": frames, "lora_targets": every, "lora_blocks": "", "still_lora_targets": [],
            "still_lora_blocks": ""}


def detect_video_data_preset(family: str, values) -> str:
    """The preset the settings match ("" for none: the user's own mix). `values`: a TrainConfig or a dict."""
    get = values.get if isinstance(values, dict) else (lambda k, d=None: getattr(values, k, d))
    if family not in VIDEO_ARCHS:
        return ""
    frames = int(get("train_frames", 1) or 1)
    targets = set(get("lora_targets") or ARCH_DEFAULT_TARGETS.get(family, _CORE_TARGETS))
    blocks = (get("lora_blocks", "") or "").strip().lower()
    still = set(get("still_lora_targets") or [])
    still_blocks = (get("still_lora_blocks", "") or "").strip()
    for name in VIDEO_DATA_PRESETS:
        want = video_data_preset(name, family, frames)
        if ((frames > 1) == (want["train_frames"] > 1) and targets == set(want["lora_targets"])
                and blocks in ({"all", ""} if want["lora_blocks"] in ("all", "") else {want["lora_blocks"]})
                and still == set(want["still_lora_targets"]) and still_blocks == want["still_lora_blocks"]):
            if name == "photos" and blocks != "all":
                continue  # photos without "all": H3 trains blocks 20-49 on its own, not this recipe
            return name
    return ""

# Z-Image (Tongyi-MAI, rulztrainer.zimage): one family for both checkpoints, Base (Tongyi-MAI/Z-Image, undistilled) and
# Turbo (Tongyi-MAI/Z-Image-Turbo, distilled to 8 steps without guidance): the same 6.15B S3-DiT, Qwen3-4B text encoder
# and FLUX.1 VAE. Which one a run trains is the checkpoint (zimage_variant: auto reads the name, "turbo" and not
# "de-turbo"). LoRA and full fine-tune. A LoRA on Turbo trains under a frozen training adapter (Fizgig's, Apache 2.0, rank
# 16: its A/B on a 170-photo character set, likeness none 54.8, ostris v2 72.3, Fizgig 78.1); Base has none. ostris'
# v2 adapter (ZIMAGE_OSTRIS_ADAPTER, no alpha, adaLN_modulation.0 too) can be set by path.
# Single files: Comfy-Org/z_image_turbo (Turbo DiT bf16 / int8_convrot / nvfp4, Qwen3-4B bf16 / fp8_mixed, the FLUX.1
# VAE ae.safetensors) and Comfy-Org/z_image (Base DiT bf16 / int8_convrot); the Base's text encoder and VAE are Turbo's.
ZIMAGE_VARIANTS = ("auto", "base", "turbo")
ZIMAGE_VARIANT_DATA = {  # per variant, as data: sample steps and CFG, the static sampling shift (sigma = shift * s /
    # (1 + (shift - 1) s)) and the shift of the reference training noise levels. Turbo: 8 steps, no guidance (the model
    # card; ComfyUI's template). Base: 30 steps at CFG 4 with a negative prompt (AI Toolkit's author's Z-Image
    # Base template is 30 at CFG 4 and users run 30-40 with a LoRA; ComfyUI's template is 25; Tongyi's own reference is
    # shift 6 and guidance 4, which is CFG 5 here, 28-50 steps)
    "turbo": {"steps": 8, "cfg": 1.0, "shift": 3.0, "train_shift": 3.0},
    "base": {"steps": 30, "cfg": 4.0, "shift": 3.0, "train_shift": 3.0},
}
ARCH_NAMES += ("zimage",)
ARCH_DEFAULT_TARGETS["zimage"] = _CORE_TARGETS  # attention + feed-forward of the 30 main layers; never the refiners
ARCH_FULL_SAMPLE["zimage"] = (30, 4.0)  # Base's: the Turbo variant samples 8 steps at CFG 1 (ZIMAGE_VARIANT_DATA)
# A Turbo fine-tune keeps it on too (since 4.86.0, as Fizgig trains it): "finetune" as for Ideogram 4.6, Turbo only
# (Base has no adapter, and a file set on a Base fine-tune is left off, see training_adapter_in_finetune)
ARCH_TRAINING_ADAPTER["zimage"] = {"repo": "ShootTheSound/Fizgig-Z-Image-Turbo-Training-Adapter",
                                   "file": "fizgig_z_image_turbo_training_adapter.safetensors", "finetune": True}
ZIMAGE_OSTRIS_ADAPTER = {"repo": "ostris/zimage_turbo_training_adapter",
                         "file": "zimage_turbo_training_adapter_v2.safetensors"}
# Ideogram 4.6 (since 4.83.0): Fizgig's training adapter by default. Since 4.154.0 its v2, as Fizgig since 2026-12-10:
# rank 4 (alpha 4) on attention + feed-forward of the 34 layers, kohya names, the same 170 modules as v1, 21 MB, used at
# 1.0 (v1, Fizgig 9.9.5: rank 16, alpha 16, 85 MB, still in the repo and settable by path). Fizgig's v1 A/B (Fast
# preset, 24 photos of one person): close-up likeness at epoch 20 81.8 with it, 71.4 without, skin detail kept (~0.95
# of the base render against ~0.7), the two meeting by epoch 70. His v1 against v2: v1 a little ahead on likeness, v2
# keeping more skin texture and following the prompt's lighting better. Not compared in RulZ AI Trainer.
# As in Fizgig it stays on in a full fine-tune too ("finetune": True, as on Z-Image Turbo): frozen over the
# layers the fine-tune trains, off for samples and probes, never in the saved deltas or the LoRA extracted from them.
# ostris' adapter (IDEOGRAM46_OSTRIS_ADAPTER) can still be set by path. Ideogram 4 (the older model) has none.
ARCH_TRAINING_ADAPTER["ideogram46"] = {"repo": "ShootTheSound/Fizgig-Ideogram-4.6-Training-Adapter",
                                       "file": "fizgig_ideogram_4.6_training_adapter_v2.safetensors", "finetune": True}


def training_adapter_in_finetune(family: str, cfg=None) -> bool:
    """Whether a full fine-tune of this family keeps its training adapter (auto or a file) on, as Fizgig trains them:
    Ideogram 4.6, MiniMax H3, MiniMax-H3-Image, P-H3-Image, Qwen-Image 2.1 and Z-Image Turbo (cfg: the config, whose
    variant decides Z-Image; Base, or no config, gives False);
    every other family's fine-tune trains without one."""
    if not ARCH_TRAINING_ADAPTER.get(family, {}).get("finetune"):
        return False
    if family == "zimage":
        return cfg is not None and cfg.zimage_variant_resolved() == "turbo"
    return True
IDEOGRAM46_OSTRIS_ADAPTER = {"repo": "ostris/ideogram_4_training_adapter",
                             "file": "ideogram46_training_adapter_v1.safetensors"}
COMFY_REPOS["zimage"] = "Comfy-Org/z_image_turbo"  # the Turbo repo holds the text encoder and VAE of both variants
COMFY_DIFFUSION_FILES["Tongyi-MAI/Z-Image-Turbo"] = {
    "bf16": ("Comfy-Org/z_image_turbo", "split_files/diffusion_models/z_image_turbo_bf16.safetensors"),
    "int8_convrot": ("Comfy-Org/z_image_turbo", "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors"),
    "nvfp4": ("Comfy-Org/z_image_turbo", "split_files/diffusion_models/z_image_turbo_nvfp4.safetensors")}
COMFY_DIFFUSION_FILES["Tongyi-MAI/Z-Image"] = {
    "bf16": ("Comfy-Org/z_image", "split_files/diffusion_models/z_image_bf16.safetensors"),
    "int8_convrot": ("Comfy-Org/z_image", "split_files/diffusion_models/z_image_int8_convrot.safetensors")}
COMFY_DIFFUSION_QUANTS["zimage"] = ("int8_convrot", "nvfp4", "bf16")  # (Base has no nvfp4 file: comfy_files refuses it)
COMFY_TEXT_ENCODER_FILES["zimage"] = {"bf16": "split_files/text_encoders/qwen_3_4b.safetensors",
                                      "fp8_scaled": "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors"}
COMFY_TEXT_ENCODER_QUANTS["zimage"] = ("bf16", "fp8_scaled")  # the fp4 file is not read (as Klein 4B's)
COMFY_VAE_FILES["zimage"] = "split_files/vae/ae.safetensors"
COMFY_DEFAULT_QUANT["zimage"] = "bf16"  # the text encoder's default int8_convrot has no Qwen3-4B file; the DiT's follows


def zimage_name_is_turbo(name: str) -> bool:
    """Does a model path or file name (its last part) name Z-Image Turbo: "turbo" in it, and not ostris' De-Turbo
    (z_image_de_turbo_v1_bf16.safetensors, Z-Image-De-Turbo), which is a de-distilled Base."""
    last = re.split(r"[\\/]", str(name or "").strip().rstrip("\\/"))[-1].lower()
    return "turbo" in last and not re.search(r"de[-_ ]?turbo", last)


def resolve_zimage_variant(variant: str, name: str) -> str:
    """"base" or "turbo": zimage_variant as set, or for "auto" read from the model's name."""
    v = str(variant or "auto").lower()
    if v in ("base", "turbo"):
        return v
    return "turbo" if zimage_name_is_turbo(name) else "base"


def _zimage_auto_is_int8_here(cfg) -> bool:
    """Would transformer_quant auto resolve to int8_convrot on this PC's GPUs (zimage/loading.py resolve_quant: 10 GB up
    to 22 GB of the GPU memory the model lives in, every GPU of a model split counted)? Only reads the devices' memory;
    False without CUDA or when it cannot be read."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        if cfg.multi_gpu == "model_split":
            from .multigpu import parse_devices

            devices = parse_devices(cfg.devices, cfg.device)
        else:
            devices = [cfg.device]
        gpus = [torch.device(d) for d in devices if torch.device(d).type == "cuda"]
        if not gpus:
            return False
        total = sum(torch.cuda.get_device_properties(d.index or 0).total_memory / 2**30 for d in gpus)
        return 10 <= total < 22
    except Exception:  # noqa: BLE001  (a start check never fails on a device it cannot read)
        return False


def int8_zimage_base_warning(cfg) -> str | None:
    """A pre-run warning (never a refusal) for a Z-Image Base run whose transformer is int8, else None. A OneTrainer
    developer reported (2026-02-26) that Z-Image Base "completely breaks at tensorwise int8" (OneTrainer's
    int8_tensorwise, the same row-wise symmetric int8 as our `int8`, see quant.py); fp8, float W8A8 and int8 with a
    high-rank SVD correction worked. Turbo was not named. int8_convrot (rotated before quantizing, fewer outliers) is
    untested on Z-Image. transformer_quant auto keeps the file's format, so a Comfy z_image_int8_convrot file counts as
    int8_convrot; a bf16 source under auto is sized to the GPU at load (10 to 22 GB means int8_convrot), so a separate
    conditional warning is made from this PC's GPU memory (_zimage_auto_is_int8_here)."""
    try:
        if cfg.arch_name() != "zimage" or cfg.zimage_variant_resolved() != "base":
            return None
    except (ValueError, NotImplementedError, AttributeError):
        return None
    quant = str(cfg.transformer_quant or "auto").lower()
    auto_here = False
    if quant == "auto":
        fname = re.split(r"[\\/]", str(cfg.transformer_file or ""))[-1].lower() if cfg.model_source == "files" else ""
        if re.search(r"int8[-_]?convrot", fname):
            quant = "int8_convrot"
        elif not fname or "bf16" in fname or "fp16" in fname or "fp32" in fname:
            # a bf16 source: auto sizes the format to the GPU memory at load (zimage/loading.py resolve_quant: bf16 from
            # 22 GB, int8_convrot from 10 GB, else nvfp4), by the same rule here for the GPUs of this PC. A prequantized
            # file whose name does not say int8 stays as it is (its format is read at load, not known here); a run sent
            # to vast.ai is sized there, so this PC's GPUs may not be the ones it uses
            auto_here = _zimage_auto_is_int8_here(cfg)
    if auto_here:
        return ("Z-Image Base with transformer_quant auto may load as int8_convrot on this GPU (auto picks it below "
                "22 GB of GPU memory), which is untested on Base: the plain int8 form is reported to break it (a "
                "OneTrainer developer, tensorwise int8). Set transformer_quant to none (bf16) or nvfp4 if memory allows, "
                "or check the first samples.")
    if quant == "int8":
        return ("Z-Image Base with int8 weights is reported to break: a OneTrainer developer found Base completely "
                "broken at tensorwise int8 (the same int8 as here), while fp8, float W8A8 and int8 with a high-rank SVD "
                "correction worked. Use bf16 or nvfp4 if memory allows.")
    if quant == "int8_convrot":
        return ("Z-Image Base with int8_convrot is untested: the plain int8 form is reported to break Base (a OneTrainer "
                "developer, tensorwise int8); the rotation before quantizing may help but nothing has shown it. Check "
                "the first samples, and use bf16 or nvfp4 if they come out broken.")
    return None


# Anima (CircleStone Labs, rulztrainer.anima): a 2B Cosmos-Predict2 DiT with an LLM adapter, Qwen3 0.6B text features and the
# Qwen-Image VAE, trained as a LoRA on Anima Base (the model card's advice; Turbo is for previews, the community's Anima
# 2.9B is the same family with 40 blocks, read from the file). Non-commercial licence (CircleStone Labs Non-Commercial
# License, NVIDIA's Open Model License beneath it): a LoRA is a derivative, generated images may be used commercially.
# Default targets are Fizgig's: the self-attention, cross-attention and MLP of every block; the LLM adapter is never a
# target (its output is cached with the text). Full sampling is Fizgig's Base setting, 20 steps at CFG 4.5 (the card: 30-50
# steps, CFG 4-5; the community settles on 16-20 at 4.5); Anima Turbo as the sampling model takes 10 steps at CFG 1 (the card:
# CFG 1, 8-12 steps). Previews render on Turbo by default in Fizgig; here sample_model_path sets it.
ARCH_NAMES += ("anima",)
ARCH_DEFAULT_TARGETS["anima"] = _CORE_TARGETS
ARCH_FULL_SAMPLE["anima"] = (20, 4.5)
ANIMA_TURBO_SAMPLE = (10, 1.0)  # Anima Turbo as the sampling model: steps, CFG
COMFY_REPOS["anima"] = "circlestone-labs/Anima"  # the repo holds the Base DiT, the text encoder and the VAE as single files
COMFY_DIFFUSION_FILES["circlestone-labs/Anima"] = {
    "bf16": ("circlestone-labs/Anima", "split_files/diffusion_models/anima-base-v1.0.safetensors")}
COMFY_DIFFUSION_FILES["Gazingstars123/Anima-2.9B"] = {  # (community; its text encoder and VAE are Anima's)
    "bf16": ("Gazingstars123/Anima-2.9B", "Anima-2.9B-preview-v1.safetensors")}
COMFY_DIFFUSION_QUANTS["anima"] = ("bf16",)  # fp8 Anima files train badly (anima.single_file refuses them); quantized on load
COMFY_TEXT_ENCODER_FILES["anima"] = {"bf16": "split_files/text_encoders/qwen_3_06b_base.safetensors"}
COMFY_TEXT_ENCODER_QUANTS["anima"] = ("bf16",)
COMFY_VAE_FILES["anima"] = "split_files/vae/qwen_image_vae.safetensors"
COMFY_DEFAULT_QUANT["anima"] = "bf16"  # the default (int8_convrot) names no Anima file


# Ostris MGIT (ostris/ostris_mgit_preview, rulztrainer.mgit; Apache 2.0): a masked-decode (MaskGIT) text to image model, not
# a diffusion model. 36 Qwen3 blocks (width 4096) write the picture as a grid of discrete codes (8 per 16 px cell, each 0 to
# 63999), and an image tokenizer inside the file turns codes into pixels and back. There is no noise and no timestep: a
# training step hides a share of a picture's codes and takes the cross-entropy on them. It is a PREVIEW: Ostris will change
# the weights, and a LoRA belongs to the weights it was trained on. One all-in-one .safetensors file (about 17 GB, bf16; the
# vision tower and the decoder come with it) plus the repo's tokenizer/ folder (the Qwen3-VL prompt tokenizer). The "text
# encoder" is the file's own word table with that tokenizer, run on the CPU. Samples: ai-toolkit's 30 steps at CFG 3.5, 1024
# px (a multiple of 32: one image token is 2 x 2 positions of 16 px). The LoRA covers the blocks' q / k / v / o and gate / up /
# down, as ai-toolkit's default does. ComfyUI loads the LoRA through ComfyUI-Ostris-MGIT's nodes. No turbo LoRA, sampling
# LoRA, training adapter or ComfyUI repackage exists.
MODEL_PRESETS["Ostris-MGIT-Preview"] = "ostris/ostris_mgit_preview"
ARCH_NAMES += ("ostris_mgit",)
ARCH_DEFAULT_TARGETS["ostris_mgit"] = _CORE_TARGETS
ARCH_FULL_SAMPLE["ostris_mgit"] = (30, 3.5)
MGIT_REPO = "ostris/ostris_mgit_preview"
MGIT_FILE = "ostris_mgit_preview.safetensors"  # the all-in-one checkpoint downloaded when transformer_file is empty
MGIT_TOKENIZER_FOLDER = "tokenizer"  # the repo's prompt-tokenizer folder (a bare file has none beside it)
MGIT_MAX_TEXT_TOKENS = 256  # a prompt is cut at this many of its own tokens; max_token_length may lower it, never raise it
MGIT_FIELDS = ("mgit_first_step_chance", "mgit_feature_weight", "mgit_feature_cutoff", "mgit_temperature",
               "mgit_temperature_end")


# SDXL (Stability AI's UNet, rulztrainer.sdxl): LoRA on the UNet only, as OneTrainer, ai-toolkit and Fizgig train it. Its
# text encoders (CLIP-L and OpenCLIP bigG) read 77 tokens, so max_token_length is held at SDXL_TOKENS. The default
# targets are Fizgig's: q/k/v/o of both attentions, the feed-forward in/out, and each Transformer2DModel's proj_in /
# proj_out. Samples and probes render with Tianwei Yin's DMD2 LoRA (turbo_lora "auto" downloads it): 8 steps, CFG 1, an
# LCM sampler (rulztrainer.sdxl.sampler picks it while a turbo LoRA is attached). turbo_lora "" falls back to the usual
# 30 steps at CFG 6 (Euler on the model's own schedule). model_source "files" takes one all-in-one checkpoint
# (transformer_file; the VAE and text encoders default to the same file); left empty it downloads
# SDXL_SINGLE_FILE, and nobody's ComfyUI repackage is fetched (COMFY_REPOS has no entry). No sampling LoRA or training
# adapter exists for it.
MODEL_PRESETS["SDXL-Base-1.0"] = "stabilityai/stable-diffusion-xl-base-1.0"
ARCH_NAMES += ("sdxl",)
ARCH_DEFAULT_TARGETS["sdxl"] = _CORE_TARGETS + ("proj",)
ARCH_FULL_SAMPLE["sdxl"] = (30, 6.0)
# DMD2 SDXL 4-step LoRA (kohya names, 788 modules incl. Conv2d); tianweiy's card samples it at 4 steps with LCM, 8 steps
# is the same schedule at finer spacing. Not gated.
ARCH_TURBO["sdxl"] = {"repo": "tianweiy/DMD2", "file": "dmd2_sdxl_4step_lora.safetensors", "strength": 1.0,
                      "steps": 8, "cfg": 1.0, "shift": 1.0, "sampler": "lcm"}
ARCH_SAMPLE_DEFAULTS["sdxl"] = (ARCH_TURBO["sdxl"]["steps"], ARCH_TURBO["sdxl"]["cfg"])
# SDXL 1.0 base with the 0.9 VAE baked in (not gated): the single file downloaded when transformer_file is empty
SDXL_SINGLE_FILE = ("stabilityai/stable-diffusion-xl-base-1.0", "sd_xl_base_1.0_0.9vae.safetensors")
SDXL_TOKENS = 77
SDXL_PREDICTIONS = ("auto", "epsilon", "v_prediction")
VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v")  # video files a dataset trains as clips
# sound recordings a dataset trains a voice from (a family with Arch.trains_recordings: MiniMax H3)
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus")


# Named presets: values applied over a config (UI toggle, --preset on the CLI, or `preset:` in YAML).
PRESETS: dict[str, dict] = {
    "identity": {  # measured recipe for character LoRAs (see README "Identity training")
        "region_weights": True, "face_loss_weight": 3.0, "body_loss_weight": 1.5, "background_loss_weight": 0.3,
        "face_margin": 0.25, "region_feather_cells": 1, "region_prior_weight": 0.0,
        "lora_plus_ratio": 4.0, "optimizer": "adamw8bit", "learning_rate": 1e-4,
        "timestep_sampling": "logit_normal", "sigma_min": 0.0, "sigma_max": 1.0,
        "crop_augment": "face+bust", "crop_augment_min_px": 0,
        "body_backend": "mediapipe+sam3",
        "batch_size": 1, "gradient_accumulation": 1, "lora_rank": 16, "lora_alpha": 16.0,
        "probe_every": 25, "probe_seeds": 2, "probe_at_start": True, "probe_steps": 8, "probe_cfg": 1.0,
        "likeness_track_best": True, "likeness_patience": 5, "likeness_lr_control": False,
        "likeness_curriculum": True, "likeness_curriculum_strength": 0.5,
        "loss_watch": True, "per_image_lr": True,
    },
}
# the probe prompts a preset fills in when the config has none: (face, body) templates with {trigger}, taken from the
# probe prompt presets (promptcheck.PRESETS, where the Train tab's preset lists come from too)
PRESET_PROBE_PROMPTS = {
    "identity": (_promptcheck.preset(_promptcheck.CLASSIC["face"]).template,
                 _promptcheck.preset(_promptcheck.CLASSIC["body"]).template),
}


MEGAPIXEL_CHOICES = [round(0.25 * i, 2) for i in range(1, 17)]  # 0.25 .. 4.0 MP
SAMPLE_MP_CHOICES = MEGAPIXEL_CHOICES + [6.0, 8.0, 12.0, 16.0]  # the sample size's area: the training choices, plus the
#   large renders MiniMax-H3-Image is tuned for (16 MP = 4096 x 4096)
SAMPLE_SAMPLERS = ("euler", "lcm")
# The sample size, probe size and downscale a family starts at (the Train tab follows them on a family switch while the
# values are still the previous family's, rules.follow_sample_size). MiniMax-H3-Image is tuned for 16 MP (about 4096 x
# 4096) and renders badly at 1 MP and below (banodoco Discord reports, not measured here): it renders big and saves
# half the width and height, 4096 -> 2048 for samples and 2048 -> 1024 for probes.
GENERIC_SAMPLE_SIZE = {"sample_mp": 1.0, "probe_size": 512, "sample_downscale": 1}  # TrainConfig's own (square 1024)
ARCH_SAMPLE_SIZE = {"minimax_h3_image": {"sample_mp": 16.0, "probe_size": 2048, "sample_downscale": 2}}


# ---- the preview recipe (preview_recipe): how samples and probes render. "" = this trainer's own, as every setup saved
# before the setting existed; "fizgig" = Fizgig's (github.com/shootthesound/Fizgig b1d698e, 27 Dec 2026), what a new setup
# starts with. A family that is not listed renders the same under both (FLUX.2 Klein 9B, FIBO 2.0, Ideogram 4.6, Z-Image
# Turbo already follow Fizgig; the others are not in Fizgig). Per family, only the keys that differ:
#   turbo        the turbo LoRA turbo_lora "auto" stands for: repo / file (left out: ARCH_TURBO's), strength, steps, cfg
#   turbo_off    True = a new setup starts with no turbo LoRA
#   sample_lora  the sampling LoRA sample_lora "auto" stands for: repo, file, strength
#   model        the sampling model a new setup starts with: path, steps, cfg ("variant": that variant of the family only)
#   full         (steps, cfg) without a turbo LoRA or sampling model
#   negative     the negative prompt when sample_negative is empty
#   probe_size   the face probe's side a new setup starts with (Fizgig's preview size)
PREVIEW_RECIPES = ("", "fizgig")
FIZGIG_NEGATIVE = ("blurry, low detail, noisy, washed out, oversaturated, distorted anatomy, extra limbs, duplicate "
                   "objects, text, watermark, logo, frame, cropped subject, flat lighting, muddy colors")
FIZGIG_PREVIEWS: dict[str, dict] = {
    # res_multistep on ComfyUI's simple schedule without the turbo LoRA (skip layer 22 for sigma >= the first half);
    # plain Euler on the same schedule and no skip layer with it
    "moss_image": {"turbo": {"strength": 0.6, "steps": 8, "cfg": 2.0},
                   "sample_lora": {"repo": "ShootTheSound/Fizgig-MOSS-Image-SFT-Look-LoRA",
                                   "file": "moss_image_sft_look_lora.safetensors", "strength": 1.0},
                   "full": (30, 4.0), "negative": "worst quality, bad anatomy, watermark, jpeg artifact",
                   "probe_size": 1024},
    "krea2": {"turbo": {"strength": 0.7, "steps": 10, "cfg": 1.0}, "negative": FIZGIG_NEGATIVE, "probe_size": 1024},
    "qwen_image21": {"full": (25, 3.0), "negative": FIZGIG_NEGATIVE, "probe_size": 1024},
    # its AdaLN layers are applied at run time on the pruned files, as Fizgig does
    "minimax_h3": {"turbo": {"repo": "larryvrh/MiniMax-H3-Turbo-Lora", "file": "minimax_h3_turbo_v4_step600.safetensors",
                             "strength": 0.75, "steps": 6, "cfg": 1.0},
                   "full": (20, 1.0), "probe_size": 768},
    # DPM++ 2M SDE Karras (Euler on a zero-terminal-SNR model); the negative is encoded in 77-token chunks
    "sdxl": {"turbo_off": True, "full": (30, 3.0),
             "negative": ("deformed iris, deformed pupils, semi-realistic, cgi, 3d, render, sketch, cartoon, drawing, "
                          "anime, text, cropped, out of frame, worst quality, low quality, jpeg artifacts, ugly, "
                          "duplicate, morbid, mutilated, extra fingers, mutated hands, poorly drawn hands, poorly drawn "
                          "face, mutation, deformed, blurry, dehydrated, bad anatomy, bad proportions, extra limbs, "
                          "cloned face, disfigured, gross proportions, malformed limbs, missing arms, missing legs, "
                          "extra arms, extra legs, fused fingers, too many fingers, long neck,mask"),
             "probe_size": 1024},
    "anima": {"model": {"path": "circlestone-labs/Anima-Turbo", "steps": 10, "cfg": 1.0}, "probe_size": 1024},
    "zimage": {"model": {"path": "Tongyi-MAI/Z-Image-Turbo", "steps": 8, "cfg": 1.0, "variant": "base"},
               "full": (25, 4.0), "probe_size": 1024},
    "flux3_klein": {"model": {"path": "black-forest-labs/flux-3-image-klein", "steps": 16, "cfg": 1.0},
                    "probe_size": 1024},
    "flux2_klein": {"probe_size": 768},
    "fibo2": {"probe_size": 1024},
    "ideogram46": {"probe_size": 1024},
    "minimax_h3_image": {"probe_size": 2048},
}


# the families whose sampler itself differs under a preview recipe (the trainer marks their models: model.preview_recipe);
# others that share a sampler with one of them (P-H3-Image and MiniMax-H3-Image use MiniMax H3's) are not in Fizgig's
# recipe and keep their own
PREVIEW_SAMPLER_FAMILIES = ("moss_image", "sdxl", "minimax_h3")


def preview_recipe_for(family: str, recipe: str) -> dict:
    """The family's entry of a preview recipe ({} for "" and for a family the recipe does not change)."""
    return FIZGIG_PREVIEWS.get(family, {}) if recipe == "fizgig" else {}


def auto_turbo_entry(family: str, recipe: str) -> dict | None:
    """The turbo LoRA turbo_lora "auto" stands for, as {repo, file, ...}: the family's (ARCH_TURBO), with the preview
    recipe's own file where it names one. None for a family without a turbo LoRA."""
    if family not in ARCH_TURBO:
        return None
    mine = preview_recipe_for(family, recipe).get("turbo", {})
    return {**ARCH_TURBO[family], **{k: mine[k] for k in ("repo", "file") if k in mine}}


def auto_sample_lora(family: str, recipe: str) -> dict | None:
    """The sampling LoRA sample_lora "auto" stands for, as {repo, file, strength}: the preview recipe's where it names
    one, else the family's (ARCH_SAMPLE_LORA). None for a family without one."""
    return preview_recipe_for(family, recipe).get("sample_lora") or ARCH_SAMPLE_LORA.get(family)


def sample_size_defaults(family: str) -> dict:
    """{sample_mp, probe_size, sample_downscale} a family's samples start at (square samples: sample_aspect 1:1)."""
    return dict(ARCH_SAMPLE_SIZE.get(family, GENERIC_SAMPLE_SIZE))


def mp_to_side(mp: float) -> int:
    """Megapixels -> square-equivalent side in pixels (1 MP = 1024x1024)."""
    return int(round(math.sqrt(float(mp) * 1024 * 1024)))


def side_to_mp(side: int) -> float:
    return round(side * side / (1024 * 1024), 2)


DATASET_KEYS = ("path", "resolutions", "repeats", "trigger", "class", "kind", "weight", "samples", "control_dir",
                "probe_face_prompt", "probe_body_prompt")
# the values the trainer acts on (trainer.build_scheduler, sample_sigmas, loss_weight): anything else is refused at
# start, not taken as constant / failing at step 1 after the caching
LR_SCHEDULERS = ("constant", "cosine", "linear", "rex", "cosine_restarts")
TIMESTEP_SAMPLINGS = ("logit_normal", "sigmoid", "uniform", "identity", "content", "style", "logsnr", "reference",
                      "shift")
LOSS_WEIGHTINGS = ("none", "min_snr", "sigma_sqrt")
EVERY_UNITS = ("steps", "epochs")  # what save_every, sample_every, probe_every and save_state_every count
# each interval and the field that says what it counts (since 4.149.0 one per interval; before, one every_unit for all)
EVERY_KEYS = {"save_every": "save_every_unit", "save_state_every": "save_state_every_unit",
              "sample_every": "sample_every_unit", "probe_every": "probe_every_unit"}
# what the classic page's Timestep sampling offers, and so what keel_lookahead_switch1 / 2 offer ("shift" is the legacy
# alias of uniform, which timestep_sampling still accepts in a file)
KEEL_SWITCH_SAMPLINGS = ("logit_normal", "sigmoid", "uniform", "identity", "content", "style", "logsnr", "reference")



BODY_SCORES = ("appearance", "anchored", "proportions", "skeleton3d", "smplx", "smplx_ratio")
FACE_MODELS = ("buffalo_l", "antelopev2")  # InsightFace packs the likeness face score can embed with

@dataclass(frozen=True)
class DatasetSpec:
    """One dataset of a run: its folder (sub-folders included), its own training resolutions in megapixels (empty:
    the run's) and how many times each of its images comes up per epoch."""
    path: str
    resolutions: tuple = ()
    repeats: int = 1
    trigger: str = ""  # this dataset's trigger word (empty: the run's trigger_word)
    subject_class: str = ""  # LoRA Isolation: what the subject is ("man", "a woman"); empty: read from the captions
    subject_kind: str = "auto"  # LoRA Isolation: auto | person | thing | style
    weight: float = 1.0  # loss weight of every picture of this dataset (above 0; 1 = as is)
    samples: int = 0  # 0 = every image x repeats per epoch; N = at most N items of this dataset per epoch (a fresh draw)
    control_dir: str = ""
    # per-person likeness (LoRA Isolation, two or more people): this person's own probe prompts (empty: the run's,
    # with the person it names swapped for this one)
    probe_face_prompt: str = ""
    probe_body_prompt: str = ""


def soup_strength_list(text: str) -> list[float]:
    """soup_strengths ("1.0, 1.15, 1.3") as numbers, each above 0; 1.0 always among them."""
    vals = [float(x) for x in str(text or "").replace(";", ",").split(",") if x.strip()]
    if any(v <= 0 for v in vals):
        raise ValueError("soup_strengths must all be above 0")
    return sorted(set(vals) | {1.0})


def apply_preset(data: dict, name: str) -> dict:
    """Return a copy of a config dict with the preset applied. Probe prompts are filled in only when empty."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; available: {sorted(PRESETS)}")
    out = dict(data)
    out.update(PRESETS[name])
    if data.get("preview_recipe"):  # its probes render as its samples do: the steps and CFG the config names stay
        out.update({k: data[k] for k in ("probe_steps", "probe_cfg") if k in data})
    face_p, body_p = PRESET_PROBE_PROMPTS.get(name, ("", ""))
    subject = run_trigger(out) or "the character"
    if not out.get("probe_face_prompt"):
        out["probe_face_prompt"] = face_p.format(trigger=subject)
    if not out.get("probe_body_prompt"):
        out["probe_body_prompt"] = body_p.format(trigger=subject)
    out["preset"] = name
    return out


# the quantization choices (a select each on the page): one left empty takes the default (TrainConfig.fill_empty_quants)
QUANT_FIELDS = ("model_file_quant", "text_encoder_file_quant", "transformer_quant", "text_encoder_quant",
                "sample_model_quant")


# limits that may be written as .inf in a config file: no limit
NO_LIMIT_KEYS = ("max_grad_norm", "hull_clip", "hull_factor_cap", "hull_safety_cap", "hull_gain_max",
                 "automagic_clip_threshold", "automagic_max_lr", "keel_face_gain_max", "likeness_lr_max",
                 "loss_watch_high", "loss_watch_fence", "id_loss_sigma_max", "race_drop_margin", "race_pick_minutes")


@functools.lru_cache(maxsize=8)
def _number_fields(cls) -> tuple[tuple[str, str], ...]:
    """(name, type as written) of a config class' fields that hold a number or a list of numbers, in their order."""
    return tuple((f.name, str(f.type)) for f in dataclasses.fields(cls)
                 if str(f.type) in ("int", "float", "list[int]", "list[float]"))


@dataclass
class TrainConfig:
    # --- job ---
    preset: str = ""  # name of a preset that was applied (identity); informational, see apply_preset
    job_name: str = "my_lora"
    output_dir: str = "output"
    seed: int = 42
    experiment: str = ""  # a name that groups runs on Previous Runs > Experiments; a tag only, no effect on training
    experiment_arm: str = ""  # the configuration this run is one of (its arm) in that experiment; a tag only

    # --- model ---
    model_arch: str = "auto"  # auto | moss_image | fibo2 | krea2 | qwen_image21 (auto: the model's transformer config,
    #                           or the path) | flux3_klein
    model_source: str = "files"  # files: single ComfyUI-style safetensors files | hf: repo id / diffusers dir
    model_path: str = "OpenMOSS-Team/MOSS-Image-Base"  # HF repo id or local dir with transformer/ text_encoder/ vae/
    models_dir: str = "models"  # where HF repos are downloaded
    transformer_file: str = ""  # model_source=files: ComfyUI diffusion_models/*.safetensors (bf16, fp8, int8, nvfp4)
    # model_source=files: a Civitai or Hugging Face link to the diffusion model (.safetensors; SDXL: the all-in-one
    # checkpoint) instead of transformer_file; downloaded into models/linked/ when the run starts (rulztrainer.modellink)
    transformer_link: str = ""
    transformer_file_2: str = ""  # Wan 2.2 A14B, model_source=files: the LOW-noise expert (transformer_file is the high one)
    wan_experts: str = "both"  # Wan 2.2 A14B: which expert(s) train: both (a LoRA each, alternating) | high | low
    expert_switch_every: int = 10  # Wan 2.2 A14B, wan_experts both: optimizer steps on one expert before the other (ai-toolkit's)
    text_encoder_file: str = ""  # model_source=files: ComfyUI text_encoders/*.safetensors (Qwen3.5-9B)
    vae_file: str = ""  # model_source=files: ComfyUI vae/*.safetensors (Flux2 VAE)
    tokenizer_path: str = ""  # model_source=files: dir with tokenizer_config.json; empty = auto-download
    # model_source=files, a file left empty: downloaded from Comfy-Org's ComfyUI repackage of the model (COMFY_*), in
    # this format: int8_convrot (default; half of bf16), bf16, fp8_scaled (Krea 2 only)
    model_file_quant: str = "int8_convrot"
    text_encoder_file_quant: str = "int8_convrot"
    device: str = "cuda:0"
    multi_gpu: str = "off"  # off | data_parallel (model copy per GPU, faster) | model_split (blocks across GPUs, memory only)
    devices: str = "cuda:0,cuda:1"  # GPUs for multi_gpu; the first is the primary
    block_swap: int = 0  # DiT blocks whose frozen weights stay in RAM and stream to the GPU as they run (blockswap.py)
    # torch.compile with block swap (experimental, measured on a 5090): each block's forward is compiled, the swap
    # hooks run outside it, as OneTrainer does with its offloading. Off: block swap turns compile off.
    block_swap_compile: bool = False
    # checkpointed blocks' saved inputs wait in pinned RAM until the backward (experimental; actoffload.py, README):
    # frees about tokens x hidden x 2 bytes per checkpointed block for more kept blocks or less block swap
    activation_offload: bool = False
    # checkpointed blocks keep their attention kernel's outputs (selective activation checkpointing), so the backward's
    # recompute skips attention; same gradients, more memory per checkpointed block (experimental; 2.5 to 5.8% faster on
    # an RTX 5090, see README)
    checkpoint_save_attention: bool = False
    # MiniMax H3 (and P-H3-Image, MiniMax-H3-Image): the feed-forward layers run over this many tokens at a time in
    # training, each piece recomputed on its own in the backward, so the layer's temporaries (about 1.2 GB at 10k
    # tokens, 4 GB on a long clip) are one piece's; costs one more pass of the layer's forward per step. 0 = off;
    # 2048 is musubi-tuner's (h3/model.py MLP; experimental, not measured here)
    ffn_chunk_rows: int = 0
    split_plan: str = ""  # model_split: manual block plan e.g. "cuda:0=0-25;cuda:1=26-41"; empty = auto-balance
    parallel_jobs: bool = True  # multi_gpu: split samples, probes, latent/text caching and SAM 3 masks across the GPUs
    dp_balance: str = "auto"  # data_parallel batches per GPU and step by measured speed: off (lockstep) | auto (same
    #                           images per step, split by speed) | grow (faster GPUs fill the slowest one's time)
    text_encoder_device: str = "auto"  # "auto" splits across GPUs/CPU; or "cuda:0", "cuda:1", "cpu"
    transformer_quant: str = "auto"  # auto (keep file format) | none | int8 | int8_convrot | nvfp4
    text_encoder_quant: str = "auto"  # auto | none | int8 | int8_convrot | nvfp4
    gradient_checkpointing: bool = True
    checkpoint_keep_blocks: int = -1  # with checkpointing: blocks that keep their activations instead (no recompute);
    #                                   -1 = as many as the free GPU memory allows (measured), 0 = none, N = the last N
    int8_matmul: bool = True  # int8/int8_convrot layers: W8A8 (int8 activations x int8 weight via torch._int_mm)
    int8_backward: str = "int8"  # int8 (default since 4.33.0: also quantizes grad_out, -13 to -18% step time on a 5090;
    #                                2026-12-02 Krea 2 likeness race: no loss seen, within noise) | bf16 (exact: grad = grad_out @ W in bf16)
    fused_lora: bool = False  # plain LoRA on int8 W8A8 layers: its up projection added in the rescale pass and its
    #                           input gradient in the backward GEMM (one rounding each, no extra [tokens, features]
    #                           tensors); same result up to rounding; nothing for DoRA / LoKr / OFT or other layers
    nvfp4_matmul: bool = True  # nvfp4 layers on Blackwell GPUs (RTX 50): activations to NVFP4, FP4 tensor-core matmul
    #                            (W4A4, backward exact in bf16); off, or on older GPUs: weight dequantized to bf16
    nvfp4_backward: str = "bf16"  # native nvfp4 layers' grad_x: bf16 (exact) | fp4 (FP4 tensor cores, faster, approx.)
    nvfp4_backward_cache: bool = False  # fp4 backward: keep each layer's requantized W^T on the GPU instead of making it
    #                                     every backward (about half a byte more per nvfp4 weight; nothing with the bf16
    #                                     backward; not with finetune or block_swap; untested on a GPU)
    nvfp4_stabilizer_rank: int = 0  # nvfp4 layers: keep the weight's top-r SVD part in bf16 beside the 4-bit residual
    #                                 (FourTune / SVDQuant "stabilizer", arXiv 2607.05711): the outliers leave the 4-bit
    #                                 part, so the FP4 matmul and the fp4 backward round less. 0 = off; 16-64 typical.
    #                                 Made when the model loads (one SVD per layer); experimental, untested on a GPU
    nvfp4_fused_lora: bool = False  # nvfp4 layers with native FP4 matmul: a plain LoRA's down projection (and the
    #                                 stabilizer's) run in one pass with the activation quantization, and their up
    #                                 projections in one matmul added to the FP4 output (FourTune's LoRA fusion);
    #                                 same result up to rounding; nothing for DoRA / LoKr / OFT; experimental, untested
    #                                 on a GPU
    # SDXL: what the UNet predicts: auto (the model's scheduler_config.json, or a single file's v_pred key, else epsilon) |
    # epsilon | v_prediction; and whether its schedule has zero terminal SNR (a single file's ztsnr key turns it on)
    sdxl_prediction: str = "auto"
    sdxl_zero_terminal_snr: bool = False
    # Ostris MGIT (rulztrainer.mgit; experimental): the model fills in a grid of image codes, with no noise. Training hides
    # a share of each picture's codes and learns to guess them (the share is the run's sigma). mgit_first_step_chance: the
    # chance that a picture hides every code (ai-toolkit's first_timestep_chance, 0.1); mgit_feature_weight: the weight of
    # the decoded-picture loss (SigLIP 2 features of the picture the guessed codes make against the real picture's; 0 = off;
    # ai-toolkit's code_siglip_loss_weight, 1); mgit_feature_cutoff: only pictures with at least this share of their codes
    # known take part in it (0.2); mgit_temperature / mgit_temperature_end: how random the samples' and probes' code draws
    # are at the first and at the last step of a render (ai-toolkit's sample_temperature 1 and sample_temperature_end 0.2)
    mgit_first_step_chance: float = 0.1
    mgit_feature_weight: float = 1.0
    mgit_feature_cutoff: float = 0.2
    mgit_temperature: float = 1.0
    mgit_temperature_end: float = 0.2
    attention_backend: str = "auto"  # DiT attention kernel: auto (cuDNN on RTX 40 / 50 and B200, else PyTorch's pick) |
    #   torch (PyTorch picks) | cudnn | flash | efficient | math
    sample_int8_attention: bool = False  # MiniMax-H3-Image int8 files only: samples, probes and LoRA tests render with the
    #   INT8 attention the file asks ComfyUI for (comfy-kitchen's kernel, optional package); training attention unchanged
    sample_speed_boost: bool = False  # MiniMax-H3-Image only: the training samples' first steps (2 of 6) render at half
    #   width and height, then grow to full size (h3/speed_boost.py); probes and LoRA tests always render at full size
    sample_sampler: str = "euler"  # MiniMax-H3-Image only: euler (the model's own) | lcm (an LCM-style step that
    #   re-noises the clean estimate each step, h3image/sampler.py; a community report, not measured here)
    sample_lcm_noise: float = 0.95  # lcm: the fresh-noise strength on the first noisy step (0 - 1)
    sample_lcm_noise_end: float = 0.90  # lcm: the same on the last noisy step (the steps between go in a straight line)

    # --- dataset ---
    dataset_dir: str = "datasets/my_dataset"  # the dataset folder when `datasets` lists none (single-dataset configs)
    # several datasets: [{"path": folder, "resolutions": [MP, ...] (empty: the run's), "repeats": N (times each image
    # comes up per epoch, default 1)}, ...]; empty = dataset_dir alone
    datasets: list[dict] = field(default_factory=list)
    resolution: int = 1024  # target total pixels = resolution^2, aspect preserved, buckets at multiples of 16
    resolutions: list[float] = field(default_factory=list)  # megapixels to train at (0.25..4 in 0.25 steps); [] = resolution
    resolution_step_up: bool = False  # train the lowest resolution first and step up when the probe score stalls
    step_up_patience: int = 1  # probes without improvement before moving to the next resolution
    step_up_stop_patience: int = 1  # probes without improvement at the highest resolution before stopping
    step_up_holdout: bool = False  # resolution_step_up follows the held-out photos' subject score (a sweep's) instead of
    #                                the probes' likeness: the two patiences count sweeps; needs holdout_images or
    #                                holdout_percent. The sweeps read at the highest resolution for the whole run
    # smaller latents on high-noise steps (arXiv 2608.04448): above high_noise_sigma the fine detail is buried in the
    # noise, so a batch whose sigmas are all above it trains on a second cached latent of each picture, its bucket's
    # edges x high_noise_downscale (pixel downscale, then VAE encode); the sigma draw, loss and optimizer are unchanged
    high_noise_downscale: float = 0.0  # 0 = off; 0.5..0.95: the small latent's edge share (the paper: 0.875, 1024->896)
    high_noise_sigma: float = 0.5  # 0.05..0.95: a batch trains small only when every sigma in it is above this
    high_noise_from: float = 0.25  # 0..0.9: share of the run's steps trained at full size first (the paper's late
    #                                schedule: 0.25 kept the LoRA closest to a full-size run)
    enable_buckets: bool = True
    min_bucket_side: int = 512
    max_bucket_side: int = 2048
    flip_augment: bool = False
    # kohya style: a picture inside a sub-folder named "<N>_<name>" (10_portraits) trains N times per epoch, times its
    # dataset's own repeats; the nearest such folder below the dataset's folder counts (the dataset folder itself never
    # does). Not applied to the regularisation set
    folder_repeats: bool = False
    # a video model (PAN 2, MiniMax H3, Wan 2.2 TI2V-5B): video files in the dataset train as clips of this many frames
    # at the model's fps (24; snapped to what its VAE takes: PAN 2 and Wan 4k + 1, H3 17n + 5); 1 = video files are
    # skipped, pictures only
    train_frames: int = 1
    train_video_mode: str = "fps"  # fps: real time from the clip's start (ai-toolkit's trim) | spread: the whole video
    # LTX-2.3 and MiniMax H3: the audio loss's weight beside the video loss on batches of clips with sound (Lightricks'
    # trainer adds the two unweighted: 1.0); 0 = the sound is still cached (LTX), but a batch with sound trains as a
    # silent one (no audio stream, the audio LoRA layers left alone). H3 also trains sound recordings (audio files in
    # the dataset: only this loss, no picture); at 0 they are left out
    audio_loss_weight: float = 1.0
    # MiniMax H3: on steps whose batch trains no sound (stills, silent clips), a second pass on the batch's captions
    # with made-up sound (random audio latents, noised at a random level) holds the LoRA's audio prediction to the
    # model's own (LoRA off), weighted by this, so stills cannot quietly change how the model makes sound (after
    # AkaneTendo25's musubi-tuner, 28f905a; experimental: no one has measured a best weight). 0 = off
    audio_preservation_weight: float = 0.0
    audio_preservation_every: int = 1  # that pass on every Nth step (1 = every step)
    # a clip's bucket side in px (area = side^2, the video's aspect kept); 0 = the run's first training resolution. A
    # clip holds a latent frame per 4 frames (PAN 2, Wan) or 5 per 17 (H3), so it costs many stills: 512 keeps a 2 s clip
    # near the token count of a 4 MP picture
    video_resolution: int = 512
    caption_ext: str = ".txt"
    trigger_word: str = ""
    caption_dropout: float = 0.05
    caption_dropout_keep_trigger: bool = True  # a dropped caption keeps the trigger word (else the empty prompt)
    # Conditional Embedding Perturbation (cep.py): uniform noise on a training batch's text features, its standard
    # deviation in % of each token's own size. 0 = off, up to 15; OneTrainer suggests 2
    cep_gamma: float = 0.0
    # every non-empty line of a .txt caption file is its own caption (the trigger word added to each); each time the
    # picture trains one line is picked at random. Off: the file is one caption. A .json caption is always one
    caption_lines: bool = False
    max_token_length: int = 1024  # SDXL: held at 77 (SDXL_TOKENS) by validate
    cache_dir: str = ""  # defaults to <dataset>/.rulz_cache per dataset (the run's own files: the first dataset's)
    recache: bool = False
    # a picture cut off halfway (an interrupted copy or upload), found by decoding every picture that is not cached yet
    # before the run loads anything. Off: the run stops and names all of them. On: it leaves them out with a warning, in
    # the datasets, the regularisation set and among the likeness references (after OneTrainer's Skip Corrupt Images)
    skip_unreadable_images: bool = False
    # --- regularisation dataset (after Fizgig's, Nov 2026): a second folder of ordinary captioned pictures of the same
    # kind of thing as the subject (other people for a person, other pictures in the genre for a style), trained beside
    # the datasets so the LoRA changes less besides its subject. Its pictures train whole and plain: no trigger word,
    # no caption dropout, no crops, region weights, loss watch, likeness references or training maps ---
    reg_dir: str = ""  # the folder (its sub-folders included); empty = off
    reg_weight: float = 1.0  # loss weight of its pictures: 1 trains them as firmly as the subject's, lower is a lighter anchor
    reg_per_epoch: int = -1  # how many of them an epoch trains on, a different handful each epoch: -1 = as many as the
    #                          subject's pictures (half of every epoch), 0 = all of them, N = that many
    reg_caption: str = ""  # the caption of a regularisation picture that has none (e.g. "a woman"); empty = such a
    #                        picture is refused, as before. After Fizgig (2 Dec 2026)

    # --- lora ---
    lora_rank: int = 16
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    module_dropout: float = 0.0  # Drop-LoRA-Path (Samar Khanna, Nov 2026; a language-model result, not yet measured
    #                              here): at each training batch every LoRA module is skipped as a whole with this
    #                              probability, and the modules kept have their output multiplied by 1 / (1 - p).
    #                              0 = off (the trainer then behaves as before), 0 to 0.9; 0.1 to 0.3 to try. One draw
    #                              per batch (the paper's is per example). Not lora_dropout, which drops the adapter's
    #                              input values. No effect on a fine-tune (config.module_dropout_reason)
    lora_targets: list[str] = field(default_factory=list)  # target groups; [] = the family's (ARCH_DEFAULT_TARGETS)
    lora_blocks: str = ""  # DiT blocks to train, e.g. "0-41" (all), "21-41", "10-31,40", "even"; empty = all
    # a video model's mixed dataset (clips and stills): the LoRA layer groups and blocks a batch of stills trains. The
    # rest of the LoRA still runs in that batch's forward but gets no gradient from it: those layers learn from the
    # clips alone (adamanthy's recipe in musubi-tuner: stills train the feed-forward layers, clips everything, so the
    # photos stay off the layers that make motion). [] / "" = stills train what clips train (still_lora_blocks ""
    # = lora_blocks). A run with no clips trains these alone, as its lora_targets / lora_blocks.
    still_lora_targets: list[str] = field(default_factory=list)
    still_lora_blocks: str = ""
    train_text_embedder: bool = False  # also LoRA the 2-block text projection inside the DiT
    resume_from: str = ""  # path to a previously exported LoRA .safetensors (weights only)
    # --- LoRA Isolation (isolation.py): keep the subject(s) off everyone else in a picture ---
    isolation: bool = False  # DOP + fused triggers + side-by-side pairs with strangers + balanced subjects
    # what the subject of a run of one dataset is, and its kind (auto | person | thing | style), where the dataset's own
    # "class" and "kind" are not set (isolation.class_and_kind); several datasets: their own alone. Empty: the captions
    isolation_class: str = ""
    isolation_kind: str = "auto"
    dop_weight: float = 2.0  # DOP: weight of the trigger-free pass, held to the model without the LoRA
    dop_every: int = 2  # DOP: a trigger-free pass every N steps (Fizgig: every 2nd at weight 2)
    isolation_pairs: int = 16  # side-by-side pictures per person subject (a training photo next to a stranger)
    isolation_pair_weight: float = 2.0  # their loss weight
    isolation_balance: bool = True  # repeat smaller subject datasets so each trains about as often as the largest
    # experimental, untested: train an Automagic / Keel pick as picked with isolation, its own rate band
    # (automagic_min_lr .. automagic_max_lr) included, instead of AdamW (effective_optimizer). Measured on Automagic,
    # DOP's every-other-step pull-back drove the rate to its floor; Keel's has not been measured
    isolation_keep_optimizer: bool = False
    # --- full fine-tune (finetune.py): the model's own Linears by rotation, saved as extracted LoRAs ---
    finetune: bool = False  # fine-tune the targets' weights themselves instead of a LoRA (lora_rank etc. unused)
    finetune_rotate_epochs: float = 1.0  # epochs each window trains before the next (a cycle trains every window)
    finetune_window_gb: float = 0.0  # VRAM a window may hold (fp32 weights, grads, optimizer state); 0 = auto
    finetune_reserve_gb: float = 0.0  # VRAM kept free of the windows for activations; 0 = 3 GB + 3 GB per megapixel
    finetune_extract_ranks: list[int] = field(default_factory=lambda: [64])  # the LoRA rank(s) each save extracts
    finetune_save_delta: bool = False  # also save the deltas (<job>_finetune.safetensors, 2 bytes per weight)
    finetune_resume: str = ""  # a delta file to continue a fine-tune from
    finetune_anchor: float = 0.01  # a fine-tune's weights decay toward the original model's (x lr per step; 0 = off).
    #                                 Replaces weight_decay, which would shrink the model's own weights toward zero
    finetune_step_in_backward: bool = False  # adafactor only: each layer steps in the backward pass and its gradient
    #                                 is freed there (optimizers/adafactor_backward.py, after ai-toolkit): about 7
    #                                 bytes per weight instead of 10, so larger windows; no max_grad_norm clip and no
    #                                 gradient accumulation. Untested on a GPU
    lora_save_dtype: str = "bf16"  # bf16 | fp16 | fp32 for the exported LoRA files
    lora_ema: float = 0.98  # weight average (EMA) decay per image for saves, samples and probes; 0 = off (see ema.py)
    ema_on_cpu: str = "auto"  # where the average's fp32 copy of the adapter lives: auto (system memory when it is
    #                           256 MiB or more, or 32 MiB with block_swap) | on (system memory on a GPU run) | off
    #                           (on the card). Same numbers; the update runs on a CPU thread while the next step trains
    save_state: bool = True  # also save optimizer/scheduler/RNG state (resumable), and the final state with it
    save_state_every: int = 0  # steps between state saves; 0 = same as save_every
    save_state_every_unit: str = "steps"  # steps | epochs: what save_state_every counts
    keep_states: int = 1  # rolling number of state folders to keep; 0 = keep all
    resume_state: str = ""  # path to a state_XXXXXX directory to resume training from
    # off: resuming refuses a state trained as a different model, network, rank, LoKr factor, OFT block size, DoRA
    # BOFT stages or target groups (runplan.resume_identity). On: those differences are warnings and the run still starts.
    # A different transformer file or quantization only warns either way, so an int8 run can continue on nvfp4.
    resume_force: bool = False
    # a run that ends because GPU or system memory ran out is started again by the WebUI, at most this many times
    # (oom_recovery.py: from its newest state, then one step lighter); 0 = off. The trainer itself does not read it
    oom_retries: int = 3
    compile_model: bool | str = "auto"  # torch.compile the DiT blocks: true | false | auto (runs of 100+ steps on a GPU
    #                                     with triton; measured 26% faster per step on MOSS-Image, 12% on Krea 2)
    compile_cache: str = "auto"  # compiled kernels kept across machines: auto (<models_dir>/.rulz_compile, also read
    #                              from models/bucket/.rulz_compile) | a folder | off. Saves a fresh vast.ai rental's
    #                              cold compile (one file per torch / triton / GPU model / Python / OS)

    # --- optimization ---
    steps: int = 2000
    batch_size: int = 1
    gradient_accumulation: int = 1
    learning_rate: float = 1e-4
    optimizer: str = "adamw"  # adamw | adamw8bit | adafactor | came | automagic3 | automagic5 (ostris's v5: a
    #                           Householder-rotated Adafactor and a pooled cosine lr controller; experimental upstream)
    #                           | keel5 (Keel on Automagic 5, for character LoRAs: docs/keel-optimizer.md) | keel5_fb
    #                           (Keel for the face and the body alike: the body share in the token gain, the magnitude
    #                           vote in the consensus gate) | keel3 / keel3_fb (the same two on Automagic 3's lr
    #                           controller; 3.27.0, not raced yet)
    #                           | hull | muon (orthogonalized momentum, step matched to AdamW's: AdamW's rates apply)
    #                           | normuon (muon with each row's step evened out; experimental, untested)
    weight_decay: float = 0.01
    prodigyplus_args: str = PRODIGYPLUS_DEFAULT_ARGS  # prodigyplus only: its options as key=value words (config.py has
    #                                                   the recipe and what may be named); ignored with other optimizers
    lr_alpha_scale: bool = False  # LoRA: take learning_rate as the rate at alpha = rank and train at learning_rate x
    #                               rank / alpha (weight decay divided by the same), so a LoRA whose alpha differs
    #                               from its rank behaves like one at alpha = rank (config.alpha_lr_factor). Off:
    #                               learning_rate is the rate the optimizer gets. No effect where the optimizer sets
    #                               its own rate (Automagic, Keel, Hull), on a fine-tune, LoKr / OFT / BOFT or alpha = rank
    weight_noise: float = 0.0  # LoRA / LoKr: after every optimizer step, add Gaussian noise of this sigma to the
    #                            adapter's own weights (weightnoise.py; ported from ai-toolkit-perceptual, whose
    #                            authors report better likeness and less overcooking on small datasets: not yet
    #                            measured here). 0 = off, 0 to 0.1; 0.0125 is the port's pick (relative). No effect
    #                            on a fine-tune, OFT or BOFT (config.weight_noise_reason)
    weight_noise_mode: str = "relative"  # relative: sigma x each tensor's own RMS (a zero LoRA-up gets none until it
    #                                      learns) | absolute: sigma as it is
    weight_noise_bound_norm: bool = False  # scale each tensor back to its pre-noise norm, so the noise cannot grow it
    automagic_min_lr: float = 2e-5  # automagic3/5 and keel: hard floor for the adapted lr. Was 1e-8 before 3.24.0:
    #                                 the community saw Automagic's lr sink to 1e-5 and below and learning stop
    #                                 (ostris; Qwen-Image 2.1, FLUX.3, MOSS, FIBO 2, Ideogram), fixed with a floor of
    #                                 2e-5 to 3e-5. The default floor at or above learning_rate drops to a fifth
    #                                 of it; a floor set to anything else holds (4.164.0)
    automagic_max_lr: float = 1e-3  # automagic3/5 and keel: hard ceiling for the adapted lr (about 10x the start lr)
    automagic_lr_reset: bool = False  # automagic3/5 and keel: drop the adapted lr back to automagic_lr_reset_to (or
    #                                   learning_rate) each time a group reaches automagic_max_lr (a saw-tooth)
    automagic_lr_reset_to: float = 0.0  # automagic3/5 and keel: rate to reset to when automagic_lr_reset is on;
    #                                     0 = learning_rate (any non-negative value below automagic_max_lr is allowed)
    automagic_taper: float = 0.0  # automagic3/5 and keel: the last share of the steps (0 = off .. 1) over which the
    #                               adapted lr falls along a cosine to automagic_taper_to (lrtaper.py)
    automagic_taper_to: float = 0.0  # where it ends; 0 = automagic_min_lr. Below automagic_min_lr the floor comes down
    #                                  with it for the taper
    automagic_polarity_history: int = 8  # automagic3 and keel3: sign-history window (2-64)
    automagic_clip_threshold: float = 1.0  # automagic3 and keel3: update trust region
    automagic_groups: str = "single"  # automagic3/5 and keel: single (one adaptive lr) | by_type (text / attention / feed-forward
    #                                   / other layers each adapt their own; Fizgig's setup for Krea 2's text fusion)
    automagic_depth_rates: bool = False  # automagic5 and keel5: an lr each for the first ~7/8 of a group's layers and
    #                                      for the last ~1/8 (more parts on a fine-tune); False = one, as upstream
    #                                      since 20 Dec 2026 (True before 4.170.0)
    automagic_momentum: float = 0.0  # automagic5 only: beta1, the step follows an average of the recent updates (0.9 =
    #                                  upstream since 21 Dec 2026, about the last 10 steps); 0 = off. Not Keel 5: its
    #                                  gates read a longer history from the same buffer
    keel_gauge: bool = True  # keel: the r x r gauge preconditioner on each LoRA pair's gradient (lora_up by the down's
    #                          Gram, lora_down by the up's), so neither factor takes the whole update
    keel_gauge_eps: float = 0.01  # keel: the preconditioner's floor as a fraction of the larger Gram's mean diagonal
    keel_cautious: bool = True  # keel: zero a preconditioned gradient element that points against the raw gradient
    keel_pair_sigma: bool = True  # keel: one sigma per step for all of its micro-batches (and the DOP pass), so the
    #                               step's gradient sits in one noise band
    keel_bands: int = 8  # keel: noise bands over logit(sigma) in [-4, 4]; a step's gradient enters the second moment
    #                      at the tensor's overall scale whatever its band, so the quiet bands are not drowned; 1 = off
    keel_band_weights: str = ""  # keel: a multiplier on the step's update per band: "" = 1 everywhere, identity = a
    #                              hump over the face bands (sigma 0.12 to 0.5), subject = a plateau over the face's
    #                              and the body's bands alike (sigma 0.18 to 0.82), or keel_bands comma-separated numbers
    keel_consensus: float = 0.5  # keel: the cross-photo consensus gate, 0 = off .. 1 = a hard AND-mask: the update is
    #                              scaled by (1 - c) + c * (agreement share)^power, the share being how many of the
    #                              step's gradients (micro-batches, the DOP pass) agree on the element's sign
    keel_consensus_power: float = 2.0  # keel: the exponent on the agreement share
    keel_consensus_mode: str = "auto"  # keel: how the step's gradients vote on an element: sign (one vote each; 1
    #                                   byte per weight for the step) | magnitude (each weighted by its size, |sum g|
    #                                   / sum |g|, so a photo that says little about a weight barely votes; 4 bytes
    #                                   per weight) | auto (sign for keel5 / keel3, magnitude for the _fb ones)
    keel_history: float = 0.0  # keel5: the history gate, 0 = off .. 1: each element's step scaled by how consistent its
    #                            own last ~64 updates were, down to about 1 - 0.9 x this on pure noise. The consensus
    #                            gate's question at gradient accumulation 1; off for 64 steps, full from 128
    keel_lookahead: bool = False  # keel: probe-gated lookahead: the weights that beat the anchor's smoothed likeness
    #                               score by the noise band become the anchor, and after keel_lookahead_grace probes
    #                               without a gain the weights are pulled back toward it (needs likeness probes)
    keel_lookahead_pullback: float = 0.5  # keel: how far a pull moves the weights toward the anchor (1 = all the way)
    keel_lookahead_lr: float = 0.7  # keel: the learning-rate multiplier at each pull (within the Automagic rails)
    keel_lookahead_lr_to: float = 0.0  # keel: an absolute lr for every pull, 0 = multiply by keel_lookahead_lr
    keel_lookahead_lock: bool = False  # keel: after a pull, lower each group's max_lr to the pulled lr for the rest of the run
    keel_lookahead_grace: int = 2  # keel: probes without a gain before a pull (the count starts over after one)
    keel_lookahead_holdout: bool = False  # keel: the lookahead follows the held-out photos' subject score (a sweep's,
    #                               mean over four noise levels) instead of the probes' likeness; needs holdout_images
    keel_lookahead_holdout_band: float = 0.5  # keel: with keel_lookahead_holdout, how far (percent points) the held-out
    #                               score must rise to count as a gain or as rising (0 = any rise: a pull only when it
    #                               did not go up); the held-out stop and best file keep their own 0.5
    keel_lookahead_switch1: str = ""  # keel: at the 1st pull, timestep sampling changes to this ("" = no switch; one
    #                               of KEEL_SWITCH_SAMPLINGS, taken exactly as named on every family)
    keel_lookahead_switch1_lr: float = 0.0  # keel: the 1st switch's pull lr (0 = the normal pull setting)
    keel_lookahead_switch2: str = ""  # keel: at the 2nd pull, timestep sampling changes to this (needs switch 1)
    keel_lookahead_switch2_lr: float = 0.0  # keel: the 2nd switch's pull lr (0 = the normal pull setting)
    keel_lookahead_stage1_min: int = 0  # keel: the starting timestep type runs at least this many steps before a pull
    #                               can switch it (0 = no limit; only with a 1st switch; counted from its first step)
    keel_lookahead_stage1_max: int = 0  # keel: ... and at most this many: at that step the 1st switch happens even while
    #                               the score improves (0 = no limit)
    keel_lookahead_stage2_min: int = 0  # keel: the same for the type after the 1st switch (only with a 2nd switch)
    keel_lookahead_stage2_max: int = 0  # keel: ... its maximum
    keel_lookahead_step_up: bool = False  # keel: every lookahead pull also steps up to the next resolution stage (acts
    #                               only with keel_lookahead and resolution_step_up, else ignored); the pulls then own
    #                               the step-ups: the probe-stall trigger (step_up_patience) steps up only when the
    #                               lookahead has nothing to follow
    keel_face_gain: float = 0.0  # keel: face-token gain: a LoRA pair's step is scaled by (the share of its gradient
    #                              from the face's tokens / the median pair's share) ** this; needs region maps with
    #                              faces (face detection); 0 = off
    keel_face_gain_max: float = 2.0  # keel: the gain stays within [1 / max, max]
    keel_face_gain_beta: float = 0.9  # keel: EMA of the gain over steps (one batch without a face barely moves it)
    hull_rho: float = 0.0  # hull (docs/hull-optimizer.md): the step, a relative change of each layer's weight per step;
    #                        required, and the trainer's schedule acts on it (hull is not self-tuning)
    hull_betas: list[float] = field(default_factory=lambda: [0.9, 0.99])  # hull: momentum, second moment
    hull_state_dtype: str = "fp32"  # hull: the momentum's dtype; bf16 is ignored with a warning (trainer.build_optimizer)
    hull_clip: float = 5.0  # hull: per-channel RMS clip in the balanced frame (it replaces max_grad_norm)
    hull_factor_cap: float = 0.2  # hull: a step moves a factor by at most this share of its balanced norm
    hull_safety_cap: float = 0.0  # hull: the realised step's cap in steps of rho; 0 = 2 x max(1, hull_gain_max)
    hull_gain_max: float = 2.0  # hull: the largest region gain, and with it the safety cap
    hull_regions: str = "off"  # hull: off | parts (body cells get hull_gain_body in the update: design sections 5.1-5.3)
    hull_gain_body: float = 1.5  # hull_regions parts: body skin and the silhouette ring, flat across noise levels
    hull_gain_background: float = 1.0  # hull_regions parts: at most 1; face, text, hair and clothing stay at 1
    hull_ring_cells: int = 1  # hull_regions parts: the silhouette ring's half width in 16 px cells
    hull_face_safe: bool = True  # hull_regions parts: the gained excess cannot undo the face's part of a step (C3)
    hull_retreat: float = 0.5  # hull_regions parts: a tensor whose gains oppose its gradient for a probe interval
    #                            has its excess multiplied by this; it never rises
    hull_ns_iters: int = 30  # hull: Newton-Schulz iterations per matrix root
    hull_damping: float = 1e-6  # hull: the Grams' damping, as a fraction of their mean eigenvalue
    keel_body_weight: float = 1.0  # keel5_fb / keel3_fb: the body tokens' weight against the face's in the token gain (the
    #                                 person's cells outside the face box: needs person masks); 1 = equal, 0 = face only
    lr_scheduler: str = "constant"  # constant | cosine | linear | rex | cosine_restarts
    warmup_steps: int = 50
    warmup_fraction: float = 0.0  # 0..0.5: above 0 the warm-up is this share of the steps and replaces warmup_steps
    lr_min_factor: float = 0.0  # 0..1: cosine / linear / rex / cosine_restarts end at learning_rate x this, not at 0
    lr_cycles: int = 1  # cosine_restarts: how many cosine cycles the steps after the warm-up are split into
    adam_beta1: float = 0.9  # adamw / adamw8bit only
    adam_beta2: float = 0.99  # adamw / adamw8bit only (RulZ's default; PyTorch's and OneTrainer's is 0.999)
    adam_eps: float = 1e-8  # adamw / adamw8bit only
    max_grad_norm: float = 1.0
    timestep_sampling: str = "logit_normal"  # logit_normal | sigmoid | uniform
    logit_mean: float = 0.0
    logit_std: float = 1.0
    sigmoid_scale: float = 1.0  # sigmoid mode: sigma = sigmoid(randn * sigmoid_scale)
    logsnr_mean: float = -6.0  # logsnr mode (style-friendly, arXiv 2411.14793): log-SNR ~ N(mean, std), very noisy
    logsnr_std: float = 2.0  #   steps where style is learned; the paper recommends -6 and 2 or 3
    timestep_shift: float = 1.0  # sigma shift applied to sampled sigmas (training_shift is 1.0 upstream)
    resolution_shift: bool = False  # off: the draws are as they are. on: every mode but reference shifts its noise
    #                                 levels by the family's own image-size shift (exp(mu), as its sampler: more noise
    #                                 for larger pictures), on top of timestep_shift
    timestep_buckets: int = 0  # 0 = off; N (2+): every N sigma draws take one from each of N equal slices of the
    #                            sampling curve (shape unchanged), so small runs cover it evenly (musubi-tuner)
    clean_share: str = ""  # share of steps below sigma 0.5 by epoch (clean_share.py): "" = the sampler's own,
    #                        "40", "75:5:40", or Fizgig's MOSS Slide "60:7:30:15:2"
    loss_weighting: str = "none"  # none | min_snr (sigma-based) | sigma_sqrt
    loss_type: str = "mse"  # mse | band (experimental, AI-Toolkit: frequency bands the noise has buried drop out)
    signal_correction_noise: float = 0.0  # experimental, AI-Toolkit's do_signal_correction_noise: mix this much of the
    #                                       inverted clean latent into the training noise, fading to none at pure noise
    #                                       (losses.signal_correction). 0 = off, 0 to 1; AI-Toolkit's default is 0.1.
    #                                       Not yet measured here. Not for Ostris MGIT, which trains without noise

    # --- saving / sampling ---
    save_every: int = 250
    save_every_unit: str = "steps"  # steps | epochs: what save_every counts (each interval has its own since 4.149.0)
    keep_checkpoints: int = 0  # rolling number of the step checkpoints (LoRA / LoKr files) to keep; 0 = keep all
    sample_every: int = 250
    sample_every_unit: str = "steps"  # steps | epochs: what sample_every counts
    sample_prompts: list[str] = field(default_factory=list)
    sample_start_images: list[str] = field(default_factory=list)  # Wan 2.2 I2V-A14B: the start picture of each sample prompt (by index); MiniMax H3 (FL2VA): the first frame of each sample clip (empty = none)
    sample_end_images: list[str] = field(default_factory=list)  # MiniMax H3 (FL2VA): the last frame of each sample clip (by index; needs sample_start_images)
    sample_reference_images: list[str] = field(default_factory=list)  # MiniMax H3 (Ref2VA): each sample clip's reference pictures (by index; one entry per prompt, up to 2 paths separated by ";", "" = none)
    sample_width: int = 1024
    sample_height: int = 1024
    sample_downscale: int = 1  # 1-4: samples and likeness probes are saved at 1/n of the rendered width and height (an
    #   area average); 2 = render at 4096 and keep 2048. MiniMax-H3-Image is tuned for 16 MP and renders badly at 1 MP
    sample_steps: int = 12  # the default MOSS-Image turbo LoRA's (ARCH_TURBO); each family has its own
    sample_cfg: float = 1.0
    sample_shift: float = 5.0
    sample_sigmas: str = ""  # the exact noise levels a training sample visits, "1.0, 0.75, 0.5, 0.25" (or timesteps,
    #                          "1000, 750, 500, 250"; a YAML list too), after ai-toolkit: no shift on top, the final 0
    #                          is added, sample_steps is not used (samplesigmas.py). "" = the model's own schedule.
    #                          Samples only: probes, held-out readings, self-training and LoRA tests keep the model's
    sample_seed: int = 42
    sample_frames: int = 1  # a video model (PAN 2, MiniMax H3, Wan 2.2 TI2V-5B): frames per sample at its fps (PAN 2 and Wan 4k + 1, H3 17n + 5); 1 = a still
    sample_walk_seed: bool = True  # seed + i for the i-th sample prompt; off = same seed for every prompt
    sample_before_training: bool = False  # generate samples at step 0 before the first training step
    sample_negative: str = ""
    sample_skip_layer: int = 22  # negative-branch skip layer; -1 disables
    preview_recipe: str = ""  # how samples and probes render: "" = this trainer's own (every setup saved before 5.32.0) |
    #   fizgig = Fizgig's preview recipe (FIZGIG_PREVIEWS), what a new setup starts with: the LoRAs "auto" stands for,
    #   the sampler and the default negative prompt. Steps, CFG, strengths and sizes are their own settings
    turbo_lora: str = "auto"  # a LoRA (e.g. an 8-step distill) applied only while sampling: auto = the model family's
    #                            turbo LoRA (ARCH_TURBO, downloaded), "" = none, or a .safetensors path
    turbo_lora_2: str = "auto"  # Wan 2.2 A14B: the Lightning LoRA of the LOW-noise expert (turbo_lora is the high one's);
    #                             auto = the family's (ARCH_TURBO file_2, downloaded), "" = none, or a .safetensors path
    turbo_lora_strength: float = 1.0
    sample_lora: str = "auto"  # a second ComfyUI-format LoRA applied only while sampling (with the turbo LoRA): auto =
    #   the family's (ARCH_SAMPLE_LORA, downloaded) while samples render its base checkpoint (MOSS-Image Base: the
    #   SFT LoRA), "" = none, or a .safetensors path
    sample_lora_strength: float = 1.0
    guidance_lora: str = ""  # Ideogram 4 only: a LoRA applied only in the text-free guidance pass of samples and probes
    #   (CFG above 1), in place of Ideogram's separate unconditional model: "" = none (the trained model answers that
    #   pass), auto = ostris' unconditional LoRA (ARCH_GUIDANCE_LORA, downloaded), or a .safetensors path
    training_adapter: str = "auto"  # a LoRA on while training and off while sampling, never saved (ARCH_TRAINING_ADAPTER;
    #   Qwen-Image 2.1: Fizgig's): auto = the model family's (downloaded; the others have none), "" = none, or a path
    training_adapter_strength: float = 1.0
    merge_loras: list[dict] = field(default_factory=list)  # LoRAs merged into the diffusion model's own weights as it
    #   loads (before quantize-on-load), in list order: rows {"path": a .safetensors file, "strength": 1.0, "expert":
    #   "both"} (expert "high" / "low": Wan 2.2 A14B only). In while training, sampling and probing; never part of
    #   the saved LoRA, whose metadata names them (rulztrainer/lora_merge.py)
    zimage_variant: str = "auto"  # Z-Image only: auto (from the model's name: "turbo", not de-turbo) | base | turbo; sets
    #   the training adapter (Turbo only), the sample defaults and is_distilled
    # --- face similarity (character LoRAs) ---
    face_refs: list[str] = field(default_factory=list)  # dataset images whose largest face is the reference identity
    face_provider: str = "cpu"  # cpu | cuda (onnxruntime provider for InsightFace)
    face_det_size: int = 640
    # the InsightFace pack the likeness face score (probes, samples, reward, self-training) embeds with: buffalo_l
    # (ArcFace R50, w600k_r50) or antelopev2 (ArcFace R100, glintr100; on one test set it showed training progress
    # ~1.4x as clearly). The dataset's face analysis, identity alignment and the identity loss stay on buffalo_l
    face_model: str = "buffalo_l"
    body_refs: list[str] = field(default_factory=list)  # dataset images (full body, neutral pose) for proportions
    body_score: str = "appearance"  # appearance (DINOv2 of the person crop, best match against the references) |
    #   anchored (SigLIP 2 + DINOv2 of the body window with its photographic look taken out: 0 = the step-0 probe's
    #   base-model renders, 100 = the references' mean; bodyanchor.py) |
    #   proportions (2D skeleton ratios from body_backend, + SAM 3 silhouette widths with mediapipe+sam3) |
    #   skeleton3d (3D bone ratios, + silhouette widths where upright and frontal; bodyshape.py) |
    #   smplx (NLF's SMPL-X body shape measured in the T-pose; its model is downloaded by hand, see nlf_model) |
    #   smplx_ratio (the same fit: nine neck-to-knee measurements, log-ratio to the references' median)
    nlf_model: str = ""  # body_score smplx / smplx_ratio: NLF's TorchScript file or its folder; empty = models/nlf/
    body_backend: str = "mediapipe+sam3"  # mediapipe+sam3 (SAM 3 person masks too) | mediapipe (skeleton only)
    sam3_model: str = "facebook/sam3"  # HF repo id or local transformers-format directory
    body_device: str = "cuda:0"  # where SAM 3 runs while scoring (moved back to CPU afterwards)
    face_weight: float = 0.7  # weights for the combined score
    body_weight: float = 0.3
    # --- per-image loss watch ---
    loss_watch: bool = False  # track every image's timestep-normalised loss and give epoch verdicts
    per_image_lr: bool = False  # act on verdicts: stuck x0.5 then x0.25, exhausted x0.6 (not with automagic3/5 or keel)
    loss_watch_buckets: int = 40  # sigma buckets for loss normalisation
    loss_watch_beta: float = 0.9  # per-image residual EMA
    loss_watch_high: float = 1.3  # residual above median x this = hard
    loss_watch_fence: float = 1.5  # stuck also needs a residual above median + this x the cohort's interquartile
    #                                range: an outlier, not just a hard image (0 = off, the rule before 3.7.1)
    loss_watch_low: float = 0.7  # residual below median x this = easy / learned
    loss_watch_improve_tol: float = 0.03  # relative epoch-to-epoch drop that counts as improving
    loss_watch_healthy_mult: float = 1.0  # lr multiplier for the healthy cohort (Fizgig uses 1.1)
    loss_watch_exclude_after: int = 0  # epochs at the lowest throttle before an image is excluded; 0 = never
    # --- region watch (regionwatch.py): how far the face, hair, skin, clothes and background have been learned ---
    region_watch: bool = False  # observe only: the training steps' own losses split by region (needs mediapipe; not
    #                             in a race)
    # --- acting on the parts maps: experimental, never run in a real training (regionwatch.py) ---
    region_class_weights: str = ""  # one fixed loss weight per region, "face=3,hair=1.5,skin=1.5,clothes=0.5,
    #                                 background=0.3" (left out = 1; mean 1 per sample); "" = off. Not with
    #                                 region_weights or hull_regions parts
    element_boost: bool = False  # Element boost (after Fizgig, elementboost.py): the areas below count element_boost_weight
    #                              times as much in the loss in boosted stretches, early in the run only. Not with
    #                              region_weights, region_class_weights, region_steer, hull_regions parts or race_parallel
    element_boost_weight: float = 9.0  # the boosted areas' loss weight (Fizgig: 9); each picture is rescaled to mean 1
    element_boost_areas: str = "face,hair"  # what is boosted: face, hair, skin (Fizgig: "Face and hair")
    element_boost_cycle_on: int = 3  # boosted stretches in a row ...
    element_boost_cycle_off: int = 1  # ... then this many normal ones (0 = never a normal one); Fizgig 3:1
    element_boost_until_epochs: int = 12  # the boost ends after this epoch or step, whichever comes first (0 = no
    element_boost_until_steps: int = 600  # limit); with a limit a stretch is the window / 12 steps (an epoch at most)
    region_steer: bool = False  # region steering: the region watch (turned on with it) moves loss weights once an
    #                             epoch by the rules below, each off at 0. Not in a race
    region_steer_regions: str = "background,clothes"  # what the cap and ahead rules may turn down
    region_steer_cap: float = 0.6  # cohort rule: a steered region's learned share, at most this x the subject's
    region_steer_ahead: float = 0.7  # per-picture rule: turned down when its contrast is under this x the median
    region_steer_boost: float = 0.0  # cohort rule: a lagging face / hair / skin may be raised up to this (1.5, say)
    region_steer_prior: float = 0.0  # cohort rule: while the background is past its cap, pull its prediction towards
    #                                  the base model's with up to this weight (one more forward a step while it acts)
    region_steer_min: float = 0.3  # a region's lowest loss weight (0 = it may be masked out altogether)
    region_steer_step: float = 0.2  # the most a weight moves per epoch, as a share of itself (back up half as fast)
    region_steer_strength: float = 1.0  # how hard a rule pulls: the weight aimed for is (share within limit) ^ (2 x this)
    region_steer_signal: str = "steps"  # what the cap rule's per-picture share and the ahead rule read: steps (the
    #                                     training steps' own, noisy) | sweep (the fixed-noise sweeps')
    region_steer_subject_ahead: float = 0.0  # per-picture rule, needs sweeps of the training pictures: a picture's
    #                                          face / hair / skin with less than this x the median picture's error
    #                                          left (0.7, say) is turned down in that picture; 0 = off
    region_steer_holdout: float = 0.0  # cohort rule, needs holdout_images: a region learned this much further on the
    #                                    training pictures than on the held-out ones (0.15, say), and no longer
    #                                    improving on those, is turned down in every picture; 0 = off
    # --- region sweep (regionsweep.py): the loss per region at fixed noise, and photos kept out of training.
    #     Experimental, never run in a real training; 3 forward passes per picture per sweep ---
    region_sweep_every: int = 0  # epochs (or steps) between sweeps; 0 = off (with holdout_images: every epoch)
    region_sweep_every_unit: str = "epochs"  # epochs | steps: what region_sweep_every counts (since 4.149.0)
    region_sweep_pictures: int = 0  # training pictures per sweep: 0 = all, K = K in turn, -1 = none (held-out only)
    holdout_images: int = 0  # photos kept out of training and swept: what is learned of the subject, not of the photos
    holdout_percent: float = 0.0  # or hold out this % of the photos (0 = off): at least 10, at most a fifth of the set
    holdout_track_best: bool = False  # keep <job>_holdout_best.safetensors at the best held-out subject score
    holdout_patience: int = 0  # stop after this many sweeps without a better held-out subject score; 0 = never
    # --- training maps (trainmaps.py): heatmaps over a few training pictures, before training and about each epoch ---
    training_maps: bool = False  # observe only: nothing about training changes
    training_maps_images: int = 3  # pictures (at least one per dataset, so more with several datasets)
    training_maps_every: int = 0  # steps (or epochs) between captures; 0 = one epoch's worth of steps
    training_maps_every_unit: str = "steps"  # steps | epochs: what training_maps_every counts (since 4.149.0)
    training_maps_trigger_off: bool = False  # also map each picture with the trigger word taken out of its caption:
    #                                          what the LoRA changes unasked ("bleed"; 2 more forwards per noise level)
    # --- look consistency filter (Dataset tab): ease the scan's outliers in ---
    look_warmup: bool = False  # images under the look filter's fence (look_scores.json) start at a lower loss weight
    look_warmup_start: float = 0.4  # their loss weight at the start, rising linearly to 1
    look_warmup_epochs: float = 4.0  # epochs (of their dataset) to reach full weight
    # --- identity training: region-weighted loss ---
    region_weights: bool = False  # weight the loss by region: face > person > background (needs insightface)
    face_loss_weight: float = 3.0
    body_loss_weight: float = 1.5
    background_loss_weight: float = 0.3
    face_margin: float = 0.25  # face box dilation as a fraction of its size
    region_feather_cells: int = 1  # 3x3 averaging passes on the cell map (0 = hard edges)
    region_prior_weight: float = 0.0  # background cells regularised toward the base model's prediction (0 = off)
    background_kept: str = "all"  # all | half | quarter: background tokens sent through the model per step (the
    #                               families in capabilities.BACKGROUND_KEPT; needs region_weights, batch 1;
    #                               thinning.py): the person, a 2-cell ring and this share of the rest run; samples
    #                               and probes always run every token
    # --- identity training: timesteps ---
    content_power: float = 3.0  # timestep_sampling=content/style: sigma = u^p (content) or 1 - u^p (style)
    sigma_min: float = 0.0  # training sigma range (rescaled after timestep_shift; 0..1)
    sigma_max: float = 1.0
    # --- identity training: LoRA+ ---
    lora_plus_ratio: float = 0.0  # lr of lora_up = lr x ratio (0/1 = off, 16 = LoRA+ paper); not with automagic3/5 or keel
    network_type: str = "lora"  # lora | lokr (LyCORIS Kronecker factors: w1 up to lokr_factor square, w2 the rest) |
    #                             oft (orthogonal fine-tuning: each layer's output channels rotated in blocks) |
    #                             boft (butterfly OFT: oft in boft_stages stages) |
    #                             oftlora (an OFT rotation of the layer's output and a LoRA added, trained together and
    #                             saved as one file with rz_oft. / rz_lora. key prefixes; lora_rank, lora_alpha and the
    #                             oft_* settings both apply; oftlora_oft_lr_ratio sets the rotation's lr) |
    #                             oftlokr | loralokr | oftloralokr (the same over OFT + LoKr, LoRA + LoKr and OFT + LoRA +
    #                             LoKr: nothing added is rotated; each kind uses the settings of its parts: lora_rank /
    #                             lora_alpha, lokr_factor, oft_*; one file with rz2_ prefixes; combined.py) |
    #                             loha (LyCORIS: Hadamard product of two rank-lora_rank pairs) | glora (LyCORIS: a change
    #                             that scales with the layer's own weight plus a low-rank part; lycoris_kinds.py) |
    #                             delora (PEFT's DeLoRA, delora.py: direction and strength trained apart; saved as a
    #                             plain LoRA at scale 1, so lora_alpha does nothing) |
    #                             psoft (an r x r orthogonal transform in each layer's top-r singular directions,
    #                             r = lora_rank; saved as a plain LoRA of rank r; lora_alpha has no effect) |
    #                             hra (Householder reflections: lora_rank vectors per layer, an even number; the
    #                             saved file is a plain LoRA of the weight change; no alpha, dropout, DoRA or fine-tune)
    lokr_factor: int = 8  # LoKr: w1 is [a, b] with a, b the largest divisors of out / in <= this (8: Fizgig's default)
    oft_block_size: int = 32  # OFT: rotation block size (the largest divisor of each layer's outputs <= this)
    oft_constraint: float = 0.0  # OFT: cap on the rotation's size (COFT; the file's .alpha); 0 = none
    # BOFT: butterfly stages (each mixes channels across twice the span of the one before; a layer without enough even
    # blocks gets fewer); reuses oft_block_size, oft_constraint and oft_scaled_lr. Each stage costs about one OFT's
    # step time and activation memory.
    boft_stages: int = 2
    # OFT: an lr per block size, sqrt(31 / (block - 1)) x learning_rate, so a block of any size moves about as far per
    # step as a block of 32 (OneTrainer's Scaled OFT, as an lr factor: the saved file is unchanged). Off: one lr, and
    # bigger blocks step further (64: about 2x 16's). Experimental; not with the self-tuning optimizers or hull.
    oft_scaled_lr: bool = False
    # OFT + LoRA (network_type oftlora): the rotation blocks' lr is learning_rate x this (x oft_scaled_lr's factor), the
    # LoRA half's is learning_rate (LoRA+ applies to it). 1 = one rate for both. Not with the self-tuning optimizers.
    oftlora_oft_lr_ratio: float = 1.0
    # The combined kinds with a LoKr part (oftlokr, loralokr, oftloralokr): the LoKr tensors' lr is learning_rate x this; the
    # LoRA part's is learning_rate (LoRA+ applies to it). 1 = one rate for them. Not with the self-tuning optimizers.
    combined_lokr_lr_ratio: float = 1.0
    delora_lambda: float = 15.0  # DeLoRA: lambda's start, the size of the change per layer in the column-norm-scaled
    #                              frame (PEFT's default 15; PEFT's image benchmark trained it at lr 1e-3, 10-100x a LoRA's)
    psoft_svd: str = "lowrank"  # PSOFT: the SVD that finds each layer's top-r basis: lowrank (seeded, fast) | full
    psoft_svd_niter: int = 10  # PSOFT: power iterations of the lowrank SVD (more: closer to the exact top-r directions)
    psoft_scales: bool = True  # PSOFT: trained magnitude vectors (vb, va) on the rotation, R' = diag(vb) R diag(va)
    psoft_orthogonal: bool = True  # PSOFT: R is Cayley-orthogonal; off: a free r x r matrix (I + the trained matrix)
    dora: bool = False  # DoRA on a LoRA, LoKr, LoHa or GLoRA: the weight split into a trained magnitude and a direction
    # LoRA start: default (A random, B zero) | eva (A starts as the top principal directions of each layer's real inputs,
    # found in a short pass over the data before step 1, B zero: the model is unchanged at step 0; eva.py). LoRA only.
    lora_init: str = "default"
    eva_batches: int = 32  # eva: the most batches the start pass reads (it stops sooner when every layer has settled)
    eva_rho: float = 2.0  # eva: a layer may take up to round(lora_rank x this) directions; the total rank stays (1 = none moved)
    eva_tau: float = 0.99  # eva: a layer has settled when its directions' cosine to the previous batch's reaches this
    eva_whiten: bool = False  # eva: divide each direction by the square root of its singular value
    # --- identity training: automatic crops ---
    crop_augment: str = "none"  # none | face | face+bust: add face / bust crops of each image as extra items
    crop_augment_min_px: int = 0  # min crop side in source px; 0 = the training resolution (never upscale crops)
    crop_face_scale: float = 2.5  # face crop side = scale x max(face w, h)
    crop_bust_scale: float = 5.0  # bust crop side = scale x max(face w, h), centred below the face
    crop_skip_face_frac: float = 0.15  # already a close-up: no face crop
    crop_skip_cover: float = 0.70  # crop covering more of the source than this is redundant
    crop_face_caption: str = "close-up portrait photo of {caption}"
    crop_bust_caption: str = "head and shoulders photo of {caption}"
    crop_augment_weight: float = 1.0  # sampling weight of crop items
    # --- identity training: direct identity loss (experimental; needs face_refs) ---
    id_loss_weight: float = 0.0  # 0 = off; applied weight is capped at 0.5. Loss = w * (1 - cos(face emb, ref))
    id_loss_sigma_max: float = 0.35  # only low-noise samples, where the predicted x0 shows a recognisable face
    id_loss_every: int = 1  # use every k-th eligible sample
    id_loss_backend: str = "arcface"  # arcface (= the probe metric, onnx2torch) | facenet (independent of the probe)
    id_loss_margin_cells: int = 2  # latent cells of context decoded around the face box
    id_loss_min_face_cells: int = 4  # skip faces smaller than this many latent cells (16 px each) on a side
    id_loss_random_ref: bool = True  # one random reference face per step (else the mean reference embedding)
    # --- trigger attention and identity alignment: training-only losses read inside the model (alignment.py) ---
    attn_localize: bool = False  # keep the trigger word's attention on the subject (person mask + face box)
    attn_localize_weight: float = 0.05
    attn_localize_layers: str = ""  # blocks it is read in, e.g. "14,21"; "" = auto (FIBO: its injection blocks)
    id_align: bool = False  # align the face tokens' states after one block to the photo's ArcFace embedding
    id_align_weight: float = 0.05
    id_align_layer: int = -1  # that block; -1 = auto (a third of the depth)
    body_align: bool = False  # the same for the build: the person's tokens -> the photo's DINOv2 body-window embedding
    body_align_weight: float = 0.05
    # --- likeness reward fine-tuning: an optional second stage after the steps (reward.py, after Flow-GRPO) ---
    reward_steps: int = 0  # optimizer steps of the stage (0 = off); it starts from the LoRA the steps saved
    reward_lr: float = 2e-5
    reward_group: int = 4  # images per prompt and step; their scores count relative to each other
    reward_prompts: list[str] = field(default_factory=list)  # empty: varied prompts built from the trigger word
    reward_sample_steps: int = 0  # denoising steps per image; 0 = probe_steps (guidance: probe_cfg)
    reward_train_steps: int = 4  # of those, the steps each update trains on (picked at random)
    reward_noise: float = 0.7  # the stochastic sampler's noise level (Flow-GRPO's)
    reward_kl: float = 0.04  # KL penalty to the LoRA as the stage started
    reward_size: int = 0  # image size (square; full-body prompts 2:3); 0 = probe_size
    # likeness probes of the reward stage on their own cadence: 0 = probe_every as before; N = after every N reward
    # steps (1 = each step), as a watch only (they never end the stage) with the change since the stage began
    reward_probe_every: int = 0
    # --- likeness-filtered self-training: the LoRA's own best pictures train beside the photos (selftrain.py) ---
    selftrain: bool = False
    selftrain_at: str = "0.5"  # fractions of the steps a round runs at, e.g. "0.5,0.75" (each replaces the last)
    selftrain_images: int = 32  # pictures rendered per round (sample_steps / sample_cfg, the largest resolution)
    selftrain_min_likeness: float = 60.0  # a kept picture scores at least this and the probes' smoothed score
    selftrain_share: float = 0.2  # at most this share of the real images (repeats counted) per round
    selftrain_weight: float = 0.5  # their loss weight
    selftrain_prompts: list[str] = field(default_factory=list)  # empty: the reward stage's varied prompts
    # --- copy check: SSCD similarity of renders to the training photos (copycheck.py) ---
    copy_check: str = "auto"  # auto = on with selftrain (its gate); on = with any probes too (logged); off
    copy_max: float = 0.5  # selftrain leaves out a picture above max(this, the photos' own best match + 0.1)
    # --- seed soup: average LoRAs of one subject, picked by the probes (soup.py; steps 0) ---
    soup_files: list[str] = field(default_factory=list)  # 2+ LoRA / LoKr files: a greedy soup instead of training
    soup_rank: int = 32  # the soup's rank (0 = exact, LoRA files only)
    soup_strengths: str = "1.0, 1.15, 1.3"  # strengths each candidate soup is probed at (an average is weaker)
    # --- noise check: how far the probes move with their seeds (likeness_stats.py; steps 0) ---
    noise_files: list[str] = field(default_factory=list)  # 1+ LoRA files probed at noise_seeds seeds instead of training
    noise_seeds: int = 16  # seeds per file (the same ones for every file: paired)
    # --- likeness probes & controller (character LoRAs) ---
    probe_every: int = 0  # steps between probe renders; 0 = off (needs face_refs and/or body_refs)
    probe_every_unit: str = "steps"  # steps | epochs: what probe_every counts (a race needs steps)
    probe_frames: int = 1  # a video model (PAN 2, MiniMax H3, Wan 2.2 TI2V-5B): frames per probe render; its middle frame is scored. 1 = a still
    probe_at_start: bool = True  # also probe at step 0 for a baseline
    probe_face_prompt: str = ""  # headshot prompt; empty = no face probe
    probe_body_prompt: str = ""  # full-body prompt; empty = no body probe
    probe_seeds: int = 1  # seeds per probe (scores averaged)
    probe_floor_seeds: int = 4  # the step-0 probe (the normalized scale's zero) renders at least this many seeds
    probe_seed: int = 1234
    probe_size: int = 512  # face probe is square; body probe is 2:3 portrait with the same pixel count
    probe_steps: int = 8
    probe_cfg: float = 1.0
    probe_ema: float = 0.5  # smoothing of probe scores (weight on the previous value)
    probe_async: bool = False  # render probes on a second GPU while training goes on (multi_gpu off, no race)
    probe_device: str = ""  # probe_async's GPU; empty = the first of devices that is not the training GPU
    # more of the run's side jobs on that same second GPU while training goes on, each on its own switch, in any
    # combination (same exclusions as probe_async: multi_gpu off, no race, no fine-tune; results act up to one interval
    # late, on the weights they were taken from)
    sample_async: bool = False  # the in-loop sample rounds
    maps_async: bool = False  # the training maps
    sweep_async: bool = False  # the region sweeps (and the held-out photos)
    sweep_split: bool = False  # with sweep_async: each sweep's pictures are divided between the second GPU (as many as
    #                            fit before the next sweep is due, the held-out ones always) and the training GPU (the
    #                            rest, read at once between steps), so training waits less on a big dataset
    remote_render: str = "auto"  # auto | off: hand samples and probes to a render helper on the user's PC when one is
    #                              connected (remoterender.py; nothing happens without a helper; not in a race, a
    #                              fine-tune or with multi_gpu)
    # the prompt check (promptcheck.py): does a probe render still show the frame its prompt asks for? Observe only
    # unless likeness_best_min_kept or race_drop_drift act on it
    probe_subject: str = ""  # what the preset prompts call the person ("a young woman with long dark brown hair");
    #                          empty = a dataset's subject_class, else "a person"
    probe_face_expect: str = ""  # the face probe's frame: "" = guessed from the prompt | none | headshot | upper | full
    probe_body_expect: str = ""  # the body probe's, the same way
    probe_checks: list = field(default_factory=list)  # extra prompts rendered and checked at every probe, never
    #                 scored: a preset key (promptcheck.PRESETS) or {"name", "prompt", "expect", "kind": face | body}
    probe_check_seeds: int = 4  # seeds per extra prompt (the first of the probe seeds)
    # the block audit (blockaudit.py): report only. Every Nth probe renders the likeness prompts again once per block
    # group with that group's adapter off, and logs how much each group adds. Changes nothing about training
    block_audit_every: int = 0  # audit after every Nth probe; 0 = off (needs probes: probe_every and face_refs / body_refs)
    block_audit_groups: int = 6  # the trained blocks cut into this many contiguous groups (2 to 16), plus "other"
    block_audit_seeds: int = 0  # seeds per ablated render (the first of the probe's seeds); 0 = as many as the probe
    likeness_noise_band: float = 1.0  # percent points a change must exceed to count
    likeness_normalize: bool = True  # score face and body on one scale (0 = a stranger, 100 = the references) first
    face_scale_span: float = 1.35  # the face's 100 sits this many times as far above a stranger as the references do
    face_scale_curve: float = 1.5  # the face score is its position on that scale raised to this power (1 = linear)
    body_scale_span: float = 1.35  # the same for the body: its 100 this many times as far above a stranger
    body_scale_curve: float = 1.5  # and its curve (1 and 1 = the linear body scale of v2.1.3 and before)
    #   (both unused by body_score anchored: its scale is linear from the step-0 probe to the references' mean)
    likeness_track_best: bool = True  # keep <job>_best.safetensors at the best smoothed score
    likeness_track_best_face: bool = False  # also keep <job>_best_face.safetensors at the best smoothed face score
    likeness_track_best_body: bool = False  # and <job>_best_body.safetensors at the best smoothed body score
    # a best checkpoint (overall, face, body) is replaced by any higher smoothed score, not only one that beats it by
    # the noise band; whether the run still improves (early stop, step-up) still needs the band
    likeness_best_any_rise: bool = False
    # a body probe render that no longer shows a body (the scorer finds none: a head-and-shoulders picture where a body
    # was asked for) counts as zero in the body score, against the share that showed one at the first probe, and one
    # render's score stops at the top of the scale. Off: the body score is the mean of the renders that still show a
    # body, so the last few of them, or a score left over from when some did, can set a best checkpoint (the
    # behaviour before 3.4.0; it happened in 8 of 9 test runs)
    likeness_framing: bool = True
    # LoRA Isolation with two or more people (personlikeness.py): auto = each person gets its own likeness check (its
    # own references, probe prompts, 0-100 scale and <job>_best_<person> file) and the run's decisions follow the
    # weakest person; off = one check over everyone's references mixed (as before 4.27)
    likeness_per_person: str = "auto"
    # when the training ends, write a report of it into the job folder's report/: a summary picture (settings, scores,
    # probe renders through the run with the best checkpoint marked, dataset examples, training maps) and a longer
    # PDF (runreport.py; needs matplotlib). Any earlier run: python -m rulztrainer.runreport output/<job>, or the
    # Previous Runs tab
    run_report: bool = False
    # experimental, unit-tested only: a probe whose renders keep their prompt's frame in less than this share (the
    # prompt check's kept share, against the step-0 probe) cannot set a new best checkpoint. 0 = off
    likeness_best_min_kept: float = 0.0
    # a second, held-out face recognizer on the probes (likeness.py): auto = AdaFace (adaface.py) whenever the run
    # trains against ArcFace (reward_steps, id_loss_backend arcface, id_align) or the noise check runs, off, adaface
    # (always) or facenet (always; the gold scorer before 3.14.0). Nothing ever trains on it, so with face_gold_select
    # it, not ArcFace, picks the best checkpoint, stops early and ranks a race
    face_gold: str = "auto"
    face_gold_select: bool = True
    likeness_patience: int = 0  # stop after N probes without improvement; 0 = never
    likeness_lr_control: bool = False  # bounded lr multiplier driven by the probe trend
    likeness_lr_min: float = 0.5
    likeness_lr_max: float = 2.0
    likeness_lr_step: float = 0.1  # relative change per decision
    likeness_curriculum: bool = False  # face/body dataset weighting + timestep bias from the score gap
    likeness_curriculum_strength: float = 1.0
    likeness_curriculum_framing: float = 0.0  # experimental, untested: a body probe render with no measurable body
    #                                           counts against the body for the curriculum, by this much (0 = off,
    #                                           1 = a probe where no render shows a body reads as a body score of 0)
    # configuration race (see race.py): the configurations train in turn, are probed, and the lowest is dropped
    race: bool = False
    race_configs: list[dict] = field(default_factory=list)  # [{"name": ..., <setting>: <value>, ...}], 2 or more
    race_prep_regions: bool = False  # set by the trainer on a race's preparation config: some configuration needs maps
    race_warmup_probes: int = 0  # probe rounds before the first configuration is dropped
    race_drop_lowest: bool = True  # after each round the lowest-scoring configuration leaves
    race_drop_confidence: float = 0.0  # > 0 (0.9): the lowest leaves only when a paired test on the shared probe
    #                                    seeds puts it below the leader with this confidence (race.py)
    race_drop_margin: float = 7.5  # the lowest leaves only when its smoothed combined score is at least this many
    #                                points below the round leader's (0 = any gap); identical settings drift apart by
    #                                training noise alone, up to 7 points mid-run in a test race (race.py)
    race_max_close_rounds: int = 3  # with race_drop_margin or race_drop_confidence: rounds in a row too close to call
    #                                 before the lowest leaves anyway
    race_patience_drop: bool = False  # a configuration leaves after race_patience probes of its own without
    #                                   improvement; the winner is the best score anyone reached
    race_patience: int = 3
    race_patience_rising: bool = False  # with race_patience_drop: one out of patience stays while its smoothed score
    #                                     still rises from its previous probe (a chance to come back after a dip)
    # experimental, unit-tested only: a configuration whose probes have drifted from their prompts' frame (the prompt
    # check's drift share at or above this) for race_drop_drift_probes of its own probes in a row leaves the race.
    # 0 = off. The last one never leaves; when all of them are over it, the least drifted stays
    race_drop_drift: float = 0.0
    race_drop_drift_probes: int = 2
    race_follow: bool = False  # a relay: nobody is dropped; after each round everyone continues from its winner's
    #                            LoRA, optimizer state and likeness history (seed rows: the best of several paths)
    race_pick: bool = False  # relay only: after each round the run waits for you to pick (Monitor) which racer
    #                          everyone continues from, instead of the highest likeness score
    race_pick_minutes: float = 30.0  # race_pick: how long a round waits for the pick before the highest score leads
    #                                  (0 = until you pick; the GPUs sit idle meanwhile)
    race_parallel: bool = False  # data_parallel race: one configuration per GPU at the same time (an odd one out
    #                              is split over the GPUs when its step has batches enough, else it runs on the first)
    sample_model_path: str = ""  # optional different diffusion model for sampling only: .safetensors, diffusers dir or repo id
    sample_model_quant: str = "auto"  # auto | none | int8 | int8_convrot | nvfp4

    def dataset_specs(self) -> list[DatasetSpec]:
        """The run's datasets: the `datasets` entries, else dataset_dir alone at the run's resolutions, once per epoch."""
        if not self.datasets:
            return [DatasetSpec(str(self.dataset_dir or "").strip())]
        out = []
        for d in self.datasets:
            if not isinstance(d, dict):
                d = {"path": str(d)}
            reps = d.get("repeats", 1)
            out.append(DatasetSpec(str(d.get("path") or "").strip(),
                                   tuple(float(x) for x in (d.get("resolutions") or [])),
                                   1 if reps is None else int(reps), str(d.get("trigger") or "").strip(),
                                   str(d.get("class") or "").strip(), str(d.get("kind") or "auto").strip() or "auto",
                                   1.0 if d.get("weight") is None else float(d.get("weight")),
                                   0 if d.get("samples") is None else int(d.get("samples")),
                                   str(d.get("control_dir") or "").strip(),
                                   " ".join(str(d.get("probe_face_prompt") or "").split()),
                                   " ".join(str(d.get("probe_body_prompt") or "").split())))
        return out

    def has_edit_data(self) -> bool:
        return any(spec.control_dir for spec in self.dataset_specs())

    def run_sides(self) -> list[int]:
        """The run's own training resolutions as square-equivalent side lengths (area = side^2), ascending, unique."""
        if not self.resolutions:
            return [int(self.resolution)]
        return sorted({mp_to_side(mp) for mp in self.resolutions})

    def dataset_sides(self, spec: DatasetSpec) -> list[int]:
        """A dataset's training resolutions as sides: its own when it has any, else the run's."""
        return sorted({mp_to_side(mp) for mp in spec.resolutions}) if spec.resolutions else self.run_sides()

    def training_sides(self) -> list[int]:
        """Every resolution the run trains at, all datasets together, as square-equivalent side lengths (area =
        side^2), ascending and unique (the stages of resolution_step_up)."""
        return sorted({s for spec in self.dataset_specs() for s in self.dataset_sides(spec)})

    def arch_name(self) -> str:
        """The architecture this config trains: model_arch when set, else guessed from the model path or files."""
        if self.model_arch and self.model_arch != "auto":
            return self.model_arch
        return family_named_in(" ".join([self.model_path or "", self.transformer_file or ""])) or "moss_image"

    def sample_levels(self) -> tuple[float, ...]:
        """sample_sigmas read: the noise levels of a training sample with the final 0, () when the model's own schedule
        applies (samplesigmas.parse)."""
        return _samplesigmas.parse(self.sample_sigmas)

    def zimage_variant_resolved(self) -> str:
        """Z-Image: "base" or "turbo" (zimage_variant, or for auto the transformer file's name, else the model_path's)."""
        name = self.transformer_file if self.model_source == "files" and self.transformer_file else self.model_path
        return resolve_zimage_variant(self.zimage_variant, name)

    def samples_on_distilled_model(self) -> bool:
        """The model that renders samples and probes is a distilled checkpoint: sample_model_path, else the trained
        model (its file when it has one), by the family's naming rule (Arch.distilled_sample_model: a "turbo" name such
        as Krea-2-Turbo or Qwen-Image-2.1-Turbo; Klein without "base"). A turbo LoRA on top would distil it twice."""
        from .archs import get_arch

        if not self.sample_model_path and get_arch(self).name == "zimage":
            return self.zimage_variant_resolved() == "turbo"  # the variant, not the name alone (zimage_variant)
        if self.sample_model_path:
            name = self.sample_model_path
        else:
            name = self.transformer_file if self.model_source == "files" and self.transformer_file else self.model_path
        return get_arch(self).distilled_sample_model(name or "")

    def samples_on_base_model(self) -> bool:
        """Samples and probes render MOSS-Image Base (the trained model, no other sampling model), by name: what the
        family's sampling LoRA (ARCH_SAMPLE_LORA, Base -> SFT) is made for."""
        if self.arch_name() != "moss_image" or self.sample_model_path or self.finetune:
            return False
        name = (self.transformer_file if self.model_source == "files" and self.transformer_file
                else self.model_path).lower()
        return "base" in name and "sft" not in name

    def foreign_sampling_files(self) -> list[str]:
        """The sampling model and sampling-only LoRA files whose names belong to another model family than the one
        trained (a Krea 2 run's krea/Krea-2-Turbo left in sample_model_path after switching to MOSS-Image): as
        "field: value" lines."""
        family = self.arch_name()
        out = []
        keys = ("sample_model_path", "turbo_lora", "turbo_lora_2", "sample_lora", "training_adapter")
        for key in keys + (("guidance_lora",) if family in ARCH_GUIDANCE_LORA else ()):  # (the others ignore it)
            value = getattr(self, key) or ""
            named = sampling_file_family(key, value)
            if named is not None and named != family:
                out.append(f"{key}: {value} (a {named} file)")
        return out

    def missing_turbo_lora_files(self) -> list[str]:
        """The Turbo LoRA files of the user's own (turbo_lora, and turbo_lora_2 on Wan 2.2 A14B, whose Lightning LoRA is a
        pair) and the guidance LoRA's (guidance_lora on Ideogram 4) that are not on this PC, as "setting: path" lines. "auto" and "" are never missing. Not a validate() rule:
        validate() also runs where the paths are the other machine's (a config the job on a vast.ai instance reads), so
        the WebUI's Start and Check settings call this (webui._start_training, review_issues) the way they check the
        model files; a Send to vast.ai uploads these files from this PC, so the same check holds for it."""
        family = self.arch_name()
        keys = (["turbo_lora"] + (["turbo_lora_2"] if family in WAN22_14B_FAMILIES else [])
                + (["guidance_lora"] if family in ARCH_GUIDANCE_LORA else []))
        out = []
        for key in keys:
            value = str(getattr(self, key) or "").strip()
            if value and value != "auto" and not Path(value).is_file():
                out.append(f"{key}: {value}")
        return out

    def trains_on_arcface(self) -> bool:
        """Something optimizes the probes' own ArcFace: the reward stage, the identity loss on its arcface backend, or
        identity alignment (it pulls the face tokens toward the photos' ArcFace embeddings)."""
        return bool(self.reward_steps > 0 or self.id_align
                    or (self.id_loss_weight > 0 and self.id_loss_backend == "arcface"))

    def trains_on_facenet(self) -> bool:
        return bool(self.id_loss_weight > 0 and self.id_loss_backend == "facenet")

    def gold_backend(self) -> str:
        """The held-out face recognizer the probes add ("" = none): face_gold adaface / facenet always; auto = AdaFace
        when the run trains against ArcFace, and for the noise check (it measures both recognizers). Nothing trains on
        AdaFace, so an identity loss on FaceNet leaves it held out."""
        mode = str(self.face_gold or "auto").lower()
        if mode in ("adaface", "facenet"):
            return mode
        if mode == "auto" and (self.trains_on_arcface() or self.noise_files):
            return "adaface"
        return ""

    def __post_init__(self) -> None:
        # YAML 1.1 and race rows read a bare on / off as true / false: the switches with an "off" mode take it back
        # (dp_balance: off read as false failed validate; multi_gpu: on is refused there instead of read as true)
        for name in ("face_gold", "copy_check", "dp_balance", "hull_regions", "multi_gpu", "likeness_per_person",
                     "ema_on_cpu", "remote_render"):
            if isinstance(getattr(self, name), bool):
                setattr(self, name, "on" if getattr(self, name) else "off")
        if self.transformer_link:  # a pasted Civitai token= never stays in a config (nor in the run's saved copy)
            from .modellink import strip_token

            self.transformer_link = strip_token(self.transformer_link)
        for row in self.race_configs or []:  # a race row's link too (Send refuses links in race rows, but it is saved)
            if isinstance(row, dict) and row.get("transformer_link"):
                from .modellink import strip_token

                row["transformer_link"] = strip_token(row["transformer_link"])

    def validate_link(self) -> None:
        """transformer_link's rules, without the network (rulztrainer.modellink.link_problem): not with
        transformer_file, model_source files, a known family read from single files, not Wan 2.2 A14B. The download
        itself is the start's pre-pass (modellink.materialize_links, Trainer._run)."""
        if self.transformer_link:
            from .modellink import link_problem

            problem = link_problem(self)
            if problem:
                raise ValueError(problem)

    def copy_check_on(self) -> bool:
        """The SSCD copy check runs: copy_check on, or auto with self-training (it gates the kept pictures)."""
        mode = str(self.copy_check or "auto").lower()
        return mode == "on" or (mode == "auto" and bool(self.selftrain))

    def resolved_lora_targets(self) -> list[str]:
        """lora_targets, or the model family's default groups when it is empty."""
        return list(self.lora_targets) or list(ARCH_DEFAULT_TARGETS[self.arch_name()])

    @property
    def clip_norm(self) -> float:
        """The gradient norm clip in force: hull only measures the norm (a clip on factor gradients is gauge-dependent;
        it clips per channel itself), and none when a fine-tune steps in the backward pass (each layer has stepped
        before the norm of all of them is known)."""
        return 0.0 if self.optimizer.lower() == "hull" or self.steps_in_backward() else self.max_grad_norm

    def steps_in_backward(self) -> bool:
        """A fine-tune whose optimizer steps each layer inside the backward pass (finetune_step_in_backward)."""
        return bool(self.finetune and self.finetune_step_in_backward)

    def validate_optimizer_numbers(self) -> None:
        """The learning rate and weight decay the optimizer refuses when trainer.build_optimizer makes it (after the
        model load): torch AdamW, bitsandbytes AdamW8bit and Muon take 0 or more of each, CAME a rate above 0, and the
        fine-tune's Adafactor that steps in the backward pass a rate above 0. Read as trained_optimizer builds it
        (isolation's AdamW swap); a fine-tune's optimizer has no weight decay. A race's rows are checked one by one
        (race.validate): its own settings build no optimizer."""
        if self.race:
            return
        name, lr, wd = trained_optimizer(self)
        if self.finetune:
            wd = 0.0
        if name in ("adamw", "adamw8bit", "muon", "normuon"):
            if lr < 0:
                raise ValueError(f"optimizer {name} needs a learning_rate of 0 or more, got {self.learning_rate:g}")
            if wd < 0:
                raise ValueError(f"optimizer {name} needs a weight_decay of 0 or more, got {self.weight_decay:g}")
        elif name == "came" and not lr > 0:
            raise ValueError(f"optimizer came needs a learning_rate above 0, got {self.learning_rate:g}")
        elif name == "adafactor" and self.steps_in_backward() and not lr > 0:
            raise ValueError("optimizer adafactor stepping in the backward pass (finetune_step_in_backward) needs a "
                             f"learning_rate above 0, got {self.learning_rate:g}")

    def validate_delora(self) -> None:
        """network_type delora: what it cannot be combined with (see delora.py). A race switches kinds on shared
        wrappers: race.validate refuses a DeLoRA configuration."""
        if not self.delora_lambda > 0:
            raise ValueError(f"delora_lambda must be above 0 (PEFT's default is 15), got {self.delora_lambda!r}")
        if self.dora:
            raise ValueError("dora does not combine with delora: DeLoRA already learns a strength apart from the "
                             "direction (turn one off)")
        if self.finetune:
            raise ValueError("delora is an adapter; a fine-tune trains the weights themselves (turn one off)")
        if self.lora_plus_ratio and self.lora_plus_ratio > 1.0:
            raise ValueError("lora_plus_ratio is a LoRA result (a higher lr for lora_up); DeLoRA has no lora_up: set "
                             "lora_plus_ratio to 0")
        if self.keel_face_gain > 0 and effective_optimizer(self)[0] in KEEL:
            raise ValueError("keel_face_gain taps lora_up's gradient, which DeLoRA does not have: set it to 0")
        if self.optimizer.lower() in DELORA_REFUSED_OPTIMIZERS:
            raise ValueError(f"optimizer {self.optimizer} is refused with delora: "
                             f"{DELORA_REFUSED_OPTIMIZERS[self.optimizer.lower()]}")

    def validate_combined(self) -> None:
        """A combined network_type (oftlora, oftlokr, loralokr, oftloralokr: several adapters trained together; lora.py,
        combined.py): what it cannot be combined with. A race may hold combined rows next to lora, lokr and oft ones
        (race.Variant switches kinds on shared layers)."""
        kind = self.network_type
        name = _combined.display_name(kind)
        if self.dora:
            if kind == "oftlora":
                raise ValueError("dora works on a LoRA, LoKr, LoHa or GLoRA; OFT + LoRA rotates the layer's output "
                                 "instead (turn one off)")
            raise ValueError(f"dora works on a LoRA, LoKr, LoHa or GLoRA on its own; {name} trains several adapters "
                             "together and has no DoRA (turn one off)")
        if self.finetune:
            raise ValueError(f"network_type {kind} is an adapter; a fine-tune trains the weights themselves (turn one "
                             "off)")
        if _combined.has_part(kind, "lora") and self.lora_rank < 1:
            raise ValueError(f"network_type {kind} needs lora_rank of 1 or more (its LoRA part)")
        if self.optimizer.lower() == "hull":
            raise ValueError(f"optimizer hull trains plain LoRA pairs only: it does not run with {name}")

    def validate_hull(self) -> None:
        if not self.hull_rho > 0:
            raise ValueError("optimizer hull needs hull_rho above 0 (a relative change of a layer's weight per step: "
                             "docs/hull-optimizer.md section 4.8)")
        if len(self.hull_betas) != 2 or not 0 <= self.hull_betas[0] < 1 or not 0 < self.hull_betas[1] < 1:
            raise ValueError("hull_betas must be [momentum in 0..1, second moment in 0..1]")
        if self.hull_state_dtype not in ("bf16", "fp32"):
            raise ValueError(f"hull_state_dtype must be bf16 or fp32, got {self.hull_state_dtype!r}")
        if self.hull_clip <= 0 or self.hull_factor_cap <= 0 or self.hull_safety_cap < 0 or self.hull_gain_max < 1:
            raise ValueError("hull_clip and hull_factor_cap must be above 0, hull_safety_cap at least 0 and "
                             "hull_gain_max at least 1")
        if self.hull_ns_iters < 1 or self.hull_damping <= 0:
            raise ValueError("hull_ns_iters must be at least 1 and hull_damping above 0")
        if self.network_type != "lora" or self.dora or self.finetune:
            raise ValueError("optimizer hull trains LoRA pairs: no LoKr, LoHa, GLoRA, OFT, BOFT, OFT + LoRA, OFT + LoKr, "
                             "LoRA + LoKr, OFT + LoRA + LoKr, DeLoRA, PSOFT, HRA, DoRA "
                             "or "
                             "fine-tune")
        if self.likeness_lr_control or self.likeness_curriculum:
            raise ValueError("optimizer hull: nothing driven by a score may raise its step, so likeness_lr_control and "
                             "likeness_curriculum are refused")
        if self.loss_watch_healthy_mult > 1:
            raise ValueError("optimizer hull: per-step multipliers stay at or below 1 (loss_watch_healthy_mult)")
        if self.id_loss_weight > 0 and self.id_loss_backend == "facenet":
            raise ValueError("optimizer hull keeps FaceNet as a held-out judge: id_loss_backend facenet trains on it")
        if self.reward_steps > 0 or self.selftrain:
            raise ValueError("optimizer hull refuses reward_steps and selftrain: a judge's score must not train")
        if self.race:
            self.validate_hull_race()
        if self.hull_regions not in ("off", "parts"):
            raise ValueError(f"hull_regions must be off or parts, got {self.hull_regions!r}")
        if not 0.5 <= self.hull_gain_body <= self.hull_gain_max or not 0.5 <= self.hull_gain_background <= 1.0:
            raise ValueError("hull_gain_body must be in 0.5..hull_gain_max and hull_gain_background in 0.5..1")
        if self.hull_ring_cells < 0 or not 0 < self.hull_retreat < 1:
            raise ValueError("hull_ring_cells must be at least 0 and hull_retreat between 0 and 1")
        if self.hull_regions == "parts":
            if self.flip_augment:
                raise ValueError("hull_regions parts refuses flip_augment: a mirrored mole or tattoo is another body")
            if self.region_weights:
                raise ValueError("hull_regions parts refuses region_weights: the body's emphasis would count twice")
            if self.multi_gpu == "data_parallel" or self.race_parallel:
                raise ValueError("hull_regions parts runs on the primary model copy only: multi_gpu data_parallel and "
                                 "race_parallel would dilute or skip its gains")

    def validate_hull_race(self) -> None:
        """The guards Hull needs in a race. race.validate calls it for each hull row too: a row's own validate() has the
        race switch off."""
        if self.face_gold not in ("adaface", "facenet") or self.copy_check != "on":
            raise ValueError("optimizer hull in a race needs face_gold: adaface (or facenet) and copy_check: on (the "
                             "guards that decide whether a row stays)")

    def validate_prodigyplus(self) -> None:
        """What optimizer prodigyplus (Prodigy + Schedule-Free) cannot run with: it finds its own rate and keeps two sets
        of weights (the ones training steps on and their average, which saves, samples and probes use), so anything that
        averages or clips on top, moves the rate or the weights from outside, or splits its parameters is refused here
        instead of failing or quietly breaking the run later. The WebUI sets the three it can (rate 1.0, average
        off, clipping off) when the optimizer is picked."""
        if self.finetune:
            raise ValueError("optimizer prodigyplus trains a LoRA, LoKr, LoHa, GLoRA, OFT, BOFT, DeLoRA, PSOFT or HRA "
                             "adapter, not a full fine-tune (it keeps two copies of the weights it steps; use adafactor)")
        if self.race:
            raise ValueError("optimizer prodigyplus cannot be raced: a race parks and swaps each configuration's "
                             "weights, which would leave its Schedule-Free average behind (race the others, then "
                             "train the winner's settings with prodigyplus)")
        if abs(self.learning_rate - 1.0) > 1e-12:
            raise ValueError("optimizer prodigyplus finds its own learning rate: set learning_rate to 1.0 (it is a "
                             f"multiplier on the rate it finds), got {self.learning_rate:g}")
        if self.lora_ema > 0:
            raise ValueError("optimizer prodigyplus averages its own weights (Schedule-Free), so an EMA on top would "
                             "average an average: set lora_ema to 0")
        if self.max_grad_norm > 0:
            raise ValueError("optimizer prodigyplus bounds its own steps (Adam-atan2), and clipping the gradient "
                             "throws its rate estimate off: set max_grad_norm to 0")
        if self.multi_gpu == "model_split":
            raise ValueError("optimizer prodigyplus keeps its rate statistics on one device, so a model split across "
                             "GPUs (multi_gpu model_split) fails on its first step: use off or data_parallel")
        if self.per_image_lr or self.likeness_lr_control:
            raise ValueError("optimizer prodigyplus finds its own rate, so per_image_lr and likeness_lr_control (which "
                             "move the rate from outside) are refused: turn them off")
        if ((self.lora_plus_ratio > 1.0 and (not _combined.is_combined(self.network_type)
                                             or _combined.has_part(self.network_type, "lora")))
                or self.oft_scaled_lr
                or (_combined.has_part(self.network_type, "oft") and self.oftlora_oft_lr_ratio != 1.0)
                or (_combined.has_part(self.network_type, "lokr") and self.combined_lokr_lr_ratio != 1.0)):
            raise ValueError("optimizer prodigyplus estimates a rate for each parameter group, which would cancel "
                             "lora_plus_ratio's, oft_scaled_lr's, oftlora_oft_lr_ratio's and combined_lokr_lr_ratio's "
                             "different rates: set them to 0 / off / 1")
        if self.weight_noise > 0:
            raise ValueError("optimizer prodigyplus: weight_noise changes the weights outside the optimizer, and "
                             "Schedule-Free's average would carry the noise: set weight_noise to 0")
        if self.reward_steps > 0:
            raise ValueError("optimizer prodigyplus does not take the reward stage (reward_steps): it starts from the "
                             "averaged LoRA with an optimizer of its own; set reward_steps to 0")
        if self.steps_in_backward():
            raise ValueError("optimizer prodigyplus does not step in the backward pass")
        kwargs = parse_prodigyplus_args(self.prodigyplus_args)  # (raises on a word it cannot read)
        if self.weight_decay < 0:
            raise ValueError("optimizer prodigyplus: weight_decay must be 0 or more")
        if not kwargs.get("d0", 1e-5) > 0:
            raise ValueError("prodigyplus_args: d0 must be above 0")
        if kwargs.get("eps") is not None and not kwargs["eps"] > 0:
            raise ValueError("prodigyplus_args: eps must be above 0, or None for Adam-atan2")
        if kwargs.get("use_schedulefree", True) is not True:
            raise ValueError("prodigyplus_args: use_schedulefree must stay True: saves, samples and probes use the "
                             "Schedule-Free average (pick prodigy-style training with another optimizer instead)")
        betas = kwargs.get("betas")
        if betas is not None and not (isinstance(betas, (tuple, list)) and len(betas) == 2
                                      and 0.0 < betas[0] < 1.0 and (betas[1] is None or 0.0 <= betas[1] < 1.0)):
            raise ValueError("prodigyplus_args: betas must be two numbers, the first above 0 and both below 1 "
                             "(betas=0.9,0.99); the average's weight divides by the first")
        # the optimizer's own checks (beta3, schedulefree_c, d_limiter ...) now, not after the model has loaded
        import torch
        from .optimizers.prodigy_plus import ProdigyPlusScheduleFree

        try:
            ProdigyPlusScheduleFree([torch.zeros(1, requires_grad=True)], lr=1.0, weight_decay=self.weight_decay,
                                    **kwargs)
        except (ValueError, TypeError) as e:
            raise ValueError(f"prodigyplus_args: {e}") from e

    def validate_background_kept(self) -> None:
        """background_kept (thinning.py): raises ValueError naming the setting to change and its value (nothing is
        checked while it is all). Every refusal is a setting that reads the whole token grid or the full prediction."""
        value = str(self.background_kept or "all")
        if value not in ("all", "half", "quarter"):
            raise ValueError(f"background_kept must be all, half or quarter, got {self.background_kept!r}")
        self.background_kept = value
        if value == "all":
            return
        fam = self.family()
        why = f"background_kept {value} "
        if fam not in _capabilities.BACKGROUND_KEPT:
            raise ValueError(why + f"is available for {_capabilities.background_kept_names()} so far: "
                                   "set background_kept: all")
        checks = [
            (not self.region_weights, "thins around the region maps' person mask and takes the region-weighted loss "
                                      "over the kept cells: set region_weights: true"),
            (int(self.batch_size) != 1, "draws one set of tokens per picture: set batch_size: 1 (gradient_accumulation "
                                        "can stand in for a larger batch)"),
            (int(self.train_frames) > 1, "is for stills: set train_frames: 1"),
            (self.loss_type != "mse", "takes the loss over scattered cells, which the band loss cannot split into "
                                      "frequency bands: set loss_type: mse"),
            (bool(self.attn_localize), "leaves image tokens out of the attention it reads: set attn_localize: false"),
            (bool(self.id_align), "leaves image tokens out of the states it reads: set id_align: false"),
            (bool(self.body_align), "leaves image tokens out of the states it reads: set body_align: false"),
            (effective_optimizer(self)[0] in KEEL and self.keel_face_gain > 0,
             "leaves image tokens out of the face-token tap: set keel_face_gain: 0"),
            (self.wants_parts(), "leaves image tokens out of Hull's region gains: set hull_regions: off"),
            (self.id_loss_weight > 0, "predicts only the kept cells, and the identity loss decodes the whole picture: "
                                      "set id_loss_weight: 0"),
            (bool(self.region_watch), "takes the loss over the kept cells, and the region watch reads every cell's: "
                                      "set region_watch: false"),
            (bool(self.region_steer), "takes the loss over the kept cells, and region steering weights every cell: "
                                      "set region_steer: false"),
            (bool(str(self.region_class_weights or "").strip()),
             "takes the loss over the kept cells, and region_class_weights weights every cell: set "
             "region_class_weights to empty"),
            (bool(self.element_boost), "takes the loss over the kept cells, and Element boost weights every cell: set "
                                       "element_boost: false"),
            (bool(self.isolation), "takes the loss over the kept cells, and Isolation's pair masks and trigger-free "
                                   "pass weight the whole picture: set isolation: false"),
            (bool(self.race), "is not a race setting yet (each configuration would share it): set race: false and "
                              "run Off and the thinned run one after another"),
            (self.multi_gpu == "data_parallel", "changes the token count every step, and data parallel steps never "
                                                "compile a new shape: set multi_gpu: off or model_split"),
            (bool(self.race and self.race_parallel), "changes the token count every step: set race_parallel: false"),
            (self.has_edit_data(), "would leave the edit pairs' reference tokens unmatched: take the edit pairs out of "
                                   "the dataset or set background_kept: all"),
        ]
        for bad, text in checks:
            if bad:
                raise ValueError(why + text)

    def validate_element_boost(self) -> None:
        """Element boost: raises ValueError with what to change (nothing is checked while it is off)."""
        from .elementboost import parse_areas

        if not self.element_boost:
            return
        if not 0.0 <= self.element_boost_weight <= 20.0:
            raise ValueError("element_boost_weight must be 0 (the areas count nothing) to 20; Fizgig uses 9")
        parse_areas(self.element_boost_areas)
        if self.element_boost_cycle_on < 1 or self.element_boost_cycle_off < 0:
            raise ValueError("element_boost_cycle_on must be 1 or more and element_boost_cycle_off 0 or more")
        if self.element_boost_until_epochs < 0 or self.element_boost_until_steps < 0:
            raise ValueError("element_boost_until_epochs and element_boost_until_steps must be 0 (no limit) or more")
        if self.region_weights:
            raise ValueError("element_boost and region_weights are two weightings of the same loss: use one")
        if self.region_class_weights.strip():
            raise ValueError("element_boost and region_class_weights are two weightings of the same loss: use one")
        if self.region_steer:
            raise ValueError("element_boost refuses region_steer: steering moves the same loss weights")
        if self.wants_parts():
            raise ValueError("element_boost refuses hull_regions parts: Hull's gains are its only weighting")
        if self.race and self.race_parallel:
            raise ValueError("element_boost does not run in a race_parallel race: turn race_parallel off")

    def validate_region_actions(self) -> None:
        """region_class_weights and region steering: raises ValueError with what to change."""
        from .regionwatch import parse_class_weights

        self.validate_element_boost()
        if parse_class_weights(self.region_class_weights):
            if self.region_weights:
                raise ValueError("region_class_weights and region_weights are two fixed weightings of the same loss: "
                                 "use one")
            if self.wants_parts():
                raise ValueError("region_class_weights refuses hull_regions parts: Hull's gains are its only weighting")
        if self.region_sweep_every < 0 or self.region_sweep_pictures < -1 or self.holdout_images < 0 \
                or self.holdout_patience < 0:
            raise ValueError("region_sweep_every, holdout_images and holdout_patience must be 0 or more, "
                             "region_sweep_pictures -1 or more")
        if not 0.0 <= self.holdout_percent <= 20.0:
            raise ValueError(f"holdout_percent must be 0 (off) to 20, got {self.holdout_percent}")
        if self.holdout_images > 0 and self.holdout_percent > 0:
            raise ValueError("holdout_images and holdout_percent both hold photos out: set one of them, not both")
        if (self.holdout_track_best or self.holdout_patience > 0) and not self.holds_out():
            raise ValueError("holdout_track_best and holdout_patience need holdout_images or holdout_percent above 0")
        if self.region_sweep_pictures < 0 and not self.holds_out():
            raise ValueError("region_sweep_pictures -1 sweeps the held-out pictures only: set holdout_images "
                             "or holdout_percent")
        if self.wants_region_sweep() and self.resolution_step_up and not self.step_up_holdout:
            raise ValueError("region sweeps and held-out pictures are measured against a first sweep at one "
                             "resolution: not with resolution_step_up, unless step_up_holdout has the step-up follow "
                             "the held-out photos (the sweeps then read at the highest resolution throughout)")
        if self.region_steer_signal not in ("steps", "sweep"):
            raise ValueError(f"region_steer_signal must be steps or sweep, got {self.region_steer_signal!r}")
        if not self.region_steer:
            return
        self.region_steer_list()
        if self.region_steer_signal == "sweep" and (not self.wants_region_sweep() or self.region_sweep_pictures < 0):
            raise ValueError("region_steer_signal sweep reads the sweeps of the training pictures: set "
                             "region_sweep_every (and region_sweep_pictures 0 or more)")
        if not 0.0 <= self.region_steer_holdout < 1.0 or not 0.0 <= self.region_steer_subject_ahead < 1.0:
            raise ValueError("region_steer_holdout and region_steer_subject_ahead must be 0 (off) to under 1")
        if self.region_steer_subject_ahead > 0 and (not self.wants_region_sweep() or self.region_sweep_pictures < 0):
            raise ValueError("region_steer_subject_ahead reads the sweeps of the training pictures: set "
                             "region_sweep_every (and region_sweep_pictures 0 or more)")
        if self.region_steer_holdout > 0 and (not self.holds_out() or self.region_sweep_pictures < 0):
            raise ValueError("region_steer_holdout compares training pictures with held-out ones: set holdout_images "
                             "or holdout_percent "
                             "and sweep the training pictures too (region_sweep_pictures 0 or more)")
        if self.wants_parts():
            raise ValueError("region_steer refuses hull_regions parts: Hull's region gains are its only weighting")
        if not 0.0 <= self.region_steer_cap <= 2.0 or not 0.0 <= self.region_steer_ahead < 1.0:
            raise ValueError("region_steer_cap must be 0 (off) to 2 and region_steer_ahead 0 (off) to under 1")
        if self.region_steer_boost != 0 and not 1.0 < self.region_steer_boost <= 3.0:
            raise ValueError("region_steer_boost must be 0 (off) or above 1 and at most 3")
        if not 0.0 <= self.region_steer_prior <= 2.0:
            raise ValueError("region_steer_prior must be 0 (off) to 2")
        if self.region_steer_prior > 0 and (self.region_steer_cap <= 0
                                            or "background" not in self.region_steer_list()):
            raise ValueError("region_steer_prior follows the cap rule on the background: set region_steer_cap above 0 "
                             "and keep background in region_steer_regions")
        if self.region_steer_prior > 0 and self.finetune:
            raise ValueError("region_steer_prior needs an adapter to switch off: not with a full fine-tune")
        if not (self.region_steer_cap > 0 or self.region_steer_ahead > 0 or self.region_steer_boost > 0
                or self.region_steer_holdout > 0 or self.region_steer_subject_ahead > 0):
            raise ValueError("region_steer has every rule at 0: set region_steer_cap, region_steer_ahead, "
                             "region_steer_boost, region_steer_holdout or region_steer_subject_ahead")
        if not 0.0 <= self.region_steer_min < 1.0:
            raise ValueError("region_steer_min must be 0 to under 1")
        if not 0.0 < self.region_steer_step <= 0.5 or not 0.0 < self.region_steer_strength <= 4.0:
            raise ValueError("region_steer_step must be above 0 and at most 0.5, region_steer_strength above 0 and at "
                             "most 4")

    def validate_prompt_check(self) -> None:
        """The prompt check's settings (promptcheck.py): the probes' expected frames, the extra prompts, and the two
        settings that act on it."""
        allowed = ("", "none", *_promptcheck.EXPECTS)
        for key in ("probe_face_expect", "probe_body_expect"):
            if str(getattr(self, key) or "").strip().lower() not in allowed:
                raise ValueError(f"{key} must be empty (guess from the prompt), none, or one of "
                                 f"{', '.join(_promptcheck.EXPECTS)}, got {getattr(self, key)!r}")
        if not 1 <= int(self.probe_check_seeds) <= 16:
            raise ValueError("probe_check_seeds must be 1 to 16")
        if not 0.0 <= self.likeness_best_min_kept <= 1.0:
            raise ValueError("likeness_best_min_kept must be 0 (off) to 1")
        if not 0.0 <= self.race_drop_drift <= 1.0:
            raise ValueError("race_drop_drift must be 0 (off) to 1")
        if float(self.race_drop_margin) < 0:
            raise ValueError("race_drop_margin must be 0 (off) or more points, such as 7.5")
        if int(self.race_drop_drift_probes) < 1:
            raise ValueError("race_drop_drift_probes must be 1 or more")
        _promptcheck.normalize_checks(self.probe_checks, self.trigger_word, _promptcheck.subject_of(self))
        probing = self.probe_every > 0 and bool(self.face_refs or self.body_refs)
        if self.probe_checks and not probing:
            raise ValueError("probe_checks are rendered with the likeness probes and read by their scorers: set "
                             "probe_every > 0 and face_refs and/or body_refs")
        acting = [k for k, on in (("likeness_best_min_kept", self.likeness_best_min_kept > 0),
                                  ("race_drop_drift", self.race and self.race_drop_drift > 0)) if on]
        if acting and not (probing and (_promptcheck.wanted(self) or self._dataset_prompts_checked())):
            raise ValueError(f"{' and '.join(acting)} read the prompt check, which has nothing to check here: it "
                             f"needs likeness probes (probe_every, face_refs and/or body_refs) and a probe prompt "
                             f"whose frame is known (set probe_face_expect / probe_body_expect, or add probe_checks)")

    def _dataset_prompts_checked(self) -> bool:
        """LoRA Isolation's per-person probe prompts (a dataset's probe_face_prompt / probe_body_prompt): one whose
        frame is known gives the prompt check something to check too."""
        if not self.isolation:
            return False
        for spec in self.dataset_specs():
            for kind in ("face", "body"):
                prompt = getattr(spec, f"probe_{kind}_prompt", "")
                if prompt and _promptcheck.resolve_expect(getattr(self, f"probe_{kind}_expect", ""), prompt):
                    return True
        return False

    def validate_block_audit(self) -> None:
        """The block audit's settings (blockaudit.py): it reads the likeness probes, needs an adapter to switch off and
        the same weights for the probe and the audit, so only runs where those hold."""
        if self.block_audit_every < 0:
            raise ValueError("block_audit_every must be 0 (off) or a number of probes")
        if not 2 <= int(self.block_audit_groups) <= 16:
            raise ValueError("block_audit_groups must be 2 to 16")
        if not 0 <= int(self.block_audit_seeds) <= 16:
            raise ValueError("block_audit_seeds must be 0 (as many as the probe) to 16")
        if self.block_audit_every == 0:
            return
        if not (self.probe_every > 0 and (self.face_refs or self.body_refs)):
            raise ValueError("block_audit_every re-renders the likeness probes with block groups switched off: set "
                             "probe_every > 0 and face_refs and/or body_refs")
        for bad, why in ((self.noise_files, "noise_files measures finished LoRAs and trains nothing"),
                         (self.soup_files, "soup_files averages finished LoRAs and trains nothing"),
                         (self.finetune, "a full fine-tune has no adapter to switch off"),
                         (self.race, "a race takes turns between configurations on one model (audit one run at a "
                                     "time)"),
                         (self.probe_async, "probe_async scores weights up to probe_every steps old on another GPU, "
                                            "so the audit's renders would not be paired with its probe"),
                         (self.compile_model is True, "a compiled block guards on each LoRA layer's multiplier, so "
                                                      "every group switched off would compile again (compile_model "
                                                      "auto turns itself off)")):
            if bad:
                raise ValueError(f"block_audit_every is not available here: {why}")

    def still_masking(self) -> bool:
        """still_lora_targets or still_lora_blocks is set (a batch of stills trains part of the LoRA)."""
        return bool(self.still_lora_targets) or bool((self.still_lora_blocks or "").strip())

    def validate_still_masking(self) -> None:
        if not isinstance(self.still_lora_targets, (list, tuple)) or not all(
                isinstance(t, str) for t in self.still_lora_targets):
            raise ValueError(f"still_lora_targets must be a list of LoRA target groups, got {self.still_lora_targets!r}")
        if not isinstance(self.still_lora_blocks, str):
            raise ValueError(f"still_lora_blocks must be a block list such as \"20-49\", got {self.still_lora_blocks!r}")
        if not self.still_masking():
            return
        if self.finetune:
            raise ValueError("still_lora_targets / still_lora_blocks pick the LoRA layers a batch of stills trains: "
                             "they do not apply to a full fine-tune (turn finetune off, or clear them)")
        if self.race:
            raise ValueError("still_lora_targets / still_lora_blocks are not available in a configuration race yet "
                             "(clear them, or train the configuration on its own)")
        own = set(self.resolved_lora_targets())
        stray = [t for t in self.still_lora_targets if t not in own]
        if stray:
            raise ValueError(f"still_lora_targets {stray} are not among the LoRA's layers ({', '.join(sorted(own))}): "
                             f"a batch of stills can only train layers the LoRA has (add them to lora_targets)")

    def fill_empty_quants(self) -> None:
        """A quantization setting left empty (null in a saved config) takes its default. The classic page's Load leaves
        a quant select empty when its family has no file in the default format (model_file_quant int8_convrot on Wan 2.2
        5B: bf16 only), so configs saved from it hold null, which no download table lists: the run failed after its
        start with "model_file_quant None: ... has bf16". The default is what the setting meant: the family's own
        file is picked from it (comfy_files._file_quant)."""
        for key in QUANT_FIELDS:
            if getattr(self, key) is None or not str(getattr(self, key)).strip():
                setattr(self, key, self.__dataclass_fields__[key].default)

    def validate_numbers(self) -> None:
        """Every number setting holds a number: text, NaN, a fraction where a whole number belongs and infinity (but for
        NO_LIMIT_KEYS) are refused here by name. The run would fail on them later without naming the setting, or
        finish with a LoRA that did not train."""
        for name, kind in _number_fields(type(self)):
            value = getattr(self, name)
            many = kind in ("list[int]", "list[float]")
            if many and not isinstance(value, (list, tuple)):
                continue
            kind = kind[5:-1] if many else kind
            for v in value if many else (value,):
                # (the plain numbers first: the abstract types below take several times longer to ask)
                if type(v) is int or type(v) is float and kind == "float" and math.isfinite(v) or v is None and not many:
                    continue
                known = isinstance(v, Integral) or (isinstance(v, Real) and math.isfinite(v))
                if kind == "int" and not (known and v == int(v)):
                    raise ValueError(f"{name} must be a whole number, got {v!r}")
                if not known and not (v == math.inf and name in NO_LIMIT_KEYS):
                    raise ValueError(f"{name} must be a number, got {v!r}")
        if self.steps < 0:
            raise ValueError(f"steps must be 0 or more, got {self.steps!r}")
        if self.resolution <= 0 and not self.resolutions:  # (resolutions replaces it)
            raise ValueError(f"resolution must be above 0, got {self.resolution!r}")

    def validate_crop_captions(self) -> None:
        """The crop caption templates that crop_augment uses can be filled in (dataset.crop_caption)."""
        mode = str(self.crop_augment or "none").lower()
        if mode not in ("none", "face", "face+bust"):
            raise ValueError(f"crop_augment must be none, face or face+bust, got {self.crop_augment!r}")
        keys = ("crop_face_caption", "crop_bust_caption")[:2 if mode == "face+bust" else 1]
        for key in keys if mode != "none" else ():
            template = getattr(self, key)
            try:
                str(template or "").format(caption="", raw="", trigger="")
            except (KeyError, IndexError, ValueError, AttributeError, TypeError) as exc:
                raise ValueError(f"{key}: only {{caption}}, {{raw}} and {{trigger}} can be used in it (write {{{{ for "
                                 f"a plain {{ and }}}} for a plain }}), got {template!r}") from exc

    def validate_captions(self) -> None:
        """caption_ext as the scan reads it (a missing dot is added) and a token limit that keeps some of a caption."""
        ext = str(self.caption_ext or "").strip()
        ext = ext if ext.startswith(".") else f".{ext}"
        if len(ext) < 2 or ext.endswith(".") or any(c in ext for c in "/\\*?"):
            raise ValueError(f"caption_ext must be a file extension like .txt, got {self.caption_ext!r}")
        self.caption_ext = ext
        if self.max_token_length < 1:  # (SDXL's own 77 is set by now)
            raise ValueError(f"max_token_length must be 1 or more, got {self.max_token_length!r}")

    def validate(self) -> None:
        self.fill_empty_quants()
        self.validate_numbers()
        self.validate_link()
        self.sample_int8_attention = bool(self.sample_int8_attention)
        self.sample_speed_boost = bool(self.sample_speed_boost)
        if isinstance(self.sample_downscale, bool) or float(self.sample_downscale) != int(float(self.sample_downscale)):
            raise ValueError(f"sample_downscale must be a whole number 1 to 4, got {self.sample_downscale!r}")
        self.sample_downscale = int(float(self.sample_downscale))
        if not 1 <= self.sample_downscale <= 4:
            raise ValueError(f"sample_downscale must be 1 to 4 (1 = save as rendered), got {self.sample_downscale!r}")
        self.sample_sigmas = _samplesigmas.text_of(self.sample_sigmas)
        _samplesigmas.parse(self.sample_sigmas)  # (raises on text that is no list of noise levels)
        if not float(self.timestep_shift) > 0.0:
            raise ValueError(f"timestep_shift must be above 0 (1 = no shift), got {self.timestep_shift!r}")
        if not 0.0 <= float(self.lora_dropout) < 1.0:
            raise ValueError(f"lora_dropout must be 0 (off) or more and below 1, got {self.lora_dropout!r}")
        if self.preview_recipe not in PREVIEW_RECIPES:
            raise ValueError('preview_recipe must be "" (this trainer\'s own) or fizgig, got '
                             f"{self.preview_recipe!r}")
        if self.sample_sampler not in SAMPLE_SAMPLERS:
            raise ValueError(f"sample_sampler must be one of {', '.join(SAMPLE_SAMPLERS)}, got {self.sample_sampler!r}")
        self.sample_lcm_noise, self.sample_lcm_noise_end = float(self.sample_lcm_noise), float(self.sample_lcm_noise_end)
        for key in ("sample_lcm_noise", "sample_lcm_noise_end"):
            if not 0.0 <= getattr(self, key) <= 1.0:
                raise ValueError(f"{key} must be between 0 and 1, got {getattr(self, key)!r}")
        for key in ("experiment", "experiment_arm"):  # tags only: trimmed, and short enough to read in a table
            value = str(getattr(self, key) or "").strip()
            if len(value) > 80:
                raise ValueError(f"{key} can be at most 80 characters, got {len(value)}")
            setattr(self, key, value)
        if min(self.sample_frames, self.probe_frames, self.train_frames) < 1:
            raise ValueError("sample_frames, probe_frames and train_frames must be 1 (a still) or more")
        for msg in _capabilities.violations(self.arch_name(), self, keys=FRAME_KEYS).values():
            raise ValueError(msg)  # the video-only frame settings (capabilities.py)
        if self.train_frames > 1:
            if self.train_video_mode not in ("fps", "spread"):
                raise ValueError(f"train_video_mode must be fps or spread, got {self.train_video_mode!r}")
            if self.isolation:
                raise ValueError("LoRA Isolation builds side-by-side pictures from the dataset's photos: it does not "
                                 "take video clips (set train_frames to 1, or turn isolation off)")
        self.validate_still_masking()
        if self.sweep_split and not self.sweep_async:
            raise ValueError("sweep_split divides each region sweep between the training GPU and the second GPU: "
                             "turn sweep_async on as well")
        if self.sdxl_prediction not in SDXL_PREDICTIONS:
            raise ValueError(f"sdxl_prediction must be one of {', '.join(SDXL_PREDICTIONS)}, got "
                             f"{self.sdxl_prediction!r}")
        if not isinstance(self.sdxl_zero_terminal_snr, bool):
            raise ValueError(f"sdxl_zero_terminal_snr must be true or false, got {self.sdxl_zero_terminal_snr!r}")
        if str(self.zimage_variant).lower() not in ZIMAGE_VARIANTS:
            raise ValueError(f"zimage_variant must be one of {', '.join(ZIMAGE_VARIANTS)}, got {self.zimage_variant!r}")
        self.validate_mgit_fields()
        for key, msg in _capabilities.violations(self.family(), self).items():
            if key in _capabilities.LOOKAHEAD_STAGE_KEYS and not self.lookahead_acts():
                continue  # (the lookahead's held-out and switch settings are ignored, never refused, when it is off)
            raise ValueError(msg)  # every family's table (capabilities.py), the same one the WebUI greys out
        self.validate_background_kept()
        if self.family() == "zimage":
            self.validate_zimage()
        if self.family() == "anima":
            self.validate_anima()
        if self.family() == "ostris_mgit":
            self.validate_mgit()
        if self.family() == "sdxl":
            self.validate_sdxl()
        if self.family() in ("ltx2", "ltx25"):
            self.validate_ltx2()
        if self.family() in WAN22_14B_FAMILIES:
            self.validate_wan22_14b()
        if self.family() == "minimax_h3":  # (LTX's check is in validate_ltx2)
            self.validate_audio_loss_weight()
        self.validate_h3_keyframes()
        self.validate_h3_references()
        if self.optimizer.lower() == "hull":
            self.validate_hull()
        if self.optimizer.lower() in SCHEDULE_FREE:
            self.validate_prodigyplus()
        self.validate_optimizer_numbers()
        self.validate_region_actions()
        if self.body_score not in BODY_SCORES:
            raise ValueError(f"body_score must be one of {BODY_SCORES}, got {self.body_score!r}")
        if min(self.face_scale_span, self.face_scale_curve, self.body_scale_span, self.body_scale_curve) < 1.0:
            raise ValueError("face_scale_span / _curve and body_scale_span / _curve must be 1 or more (1 and 1 = the "
                             "plain linear scale)")
        if self.model_arch not in ("auto", *ARCH_NAMES):
            raise ValueError(f"model_arch must be auto or one of {ARCH_NAMES}, got {self.model_arch!r}")
        if self.training_maps and not 1 <= self.training_maps_images <= 12:
            raise ValueError("training_maps_images must be 1 to 12 (each picture adds 3-9 forwards per capture)")
        if self.training_maps_every < 0:
            raise ValueError("training_maps_every must be 0 (once an epoch) or a number of steps or epochs")
        if self.region_sweep_every_unit not in EVERY_UNITS:
            raise ValueError(f"region_sweep_every_unit must be steps or epochs, got {self.region_sweep_every_unit!r}")
        if self.training_maps_every_unit not in EVERY_UNITS:
            raise ValueError(f"training_maps_every_unit must be steps or epochs, got {self.training_maps_every_unit!r}")
        if not 0.0 <= self.likeness_curriculum_framing <= 1.0:
            raise ValueError("likeness_curriculum_framing must be 0 (off) to 1")
        self.validate_prompt_check()
        self.validate_block_audit()
        foreign = self.foreign_sampling_files()
        if foreign:
            raise ValueError(f"This run trains {self.arch_name()}, but these settings name another model's files: "
                             f"{'; '.join(foreign)}. Clear them (or set auto) after switching models")
        if self.loss_type not in ("mse", "band"):
            raise ValueError(f"loss_type must be mse or band, got {self.loss_type!r}")
        for unit in EVERY_KEYS.values():
            if getattr(self, unit) not in EVERY_UNITS:
                raise ValueError(f"{unit} must be steps or epochs, got {getattr(self, unit)!r}")
        if self.probe_every_unit == "epochs" and self.race:
            raise ValueError("a race counts its probe rounds in steps: set probe_every_unit to steps")
        for key, allowed in (("lr_scheduler", LR_SCHEDULERS), ("timestep_sampling", TIMESTEP_SAMPLINGS),
                             ("loss_weighting", LOSS_WEIGHTINGS)):
            if getattr(self, key) not in allowed:
                raise ValueError(f"{key} must be one of {', '.join(allowed)}, got {getattr(self, key)!r}")
        self.validate_schedule()
        if int(self.batch_size) < 1 or int(self.gradient_accumulation) < 1:
            raise ValueError("batch_size and gradient_accumulation must be 1 or more (gradient_accumulation 0 would "
                             "train no image and save the LoRA untrained)")
        if not self.finetune:
            kind = self.network_type
            if int(self.lora_rank) < 1 and (kind in ALPHA_SCALED_KINDS + ("delora", "psoft", "hra")
                                            or _combined.has_part(kind, "lora")):
                raise ValueError(f"lora_rank must be 1 or more, got {self.lora_rank!r}")
            if (alpha_scaled_lora(self) or _combined.has_part(kind, "lora")) and not float(self.lora_alpha) > 0:
                raise ValueError(f"lora_alpha must be above 0, got {self.lora_alpha!r}: it scales every update by alpha / "
                                 "rank, so at 0 the LoRA would train nothing and be saved empty")
        if not 0.0 <= float(self.caption_dropout) <= 1.0:
            raise ValueError(f"caption_dropout is a share of the steps, 0 to 1, got {self.caption_dropout!r}")
        if not 0.0 <= float(self.cep_gamma) <= 15.0:
            raise ValueError(f"cep_gamma is a percentage, 0 (off) to 15, got {self.cep_gamma!r}")
        if self.int8_backward not in ("bf16", "int8"):
            raise ValueError(f"int8_backward must be bf16 or int8, got {self.int8_backward!r}")
        if not isinstance(self.fused_lora, bool):
            raise ValueError(f"fused_lora must be true or false, got {self.fused_lora!r}")
        if self.nvfp4_backward not in ("bf16", "fp4"):
            raise ValueError(f"nvfp4_backward must be bf16 or fp4, got {self.nvfp4_backward!r}")
        if self.nvfp4_backward_cache:  # (with nvfp4_backward bf16 it does nothing: a race's bf16 rows, their winner.yaml)
            if self.finetune:
                raise ValueError("nvfp4_backward_cache keeps a copy of the base weights; a fine-tune trains them: turn "
                                 "one off")
            if self.block_swap:
                raise ValueError("nvfp4_backward_cache keeps every layer's copy on the GPU, which block_swap moves to "
                                 "RAM: turn one off")
        for mp in self.resolutions:
            if not (0.0 < float(mp) <= 16.0):
                raise ValueError(f"resolutions must be megapixel values in (0, 16], got {mp!r}")
        self.validate_datasets()
        self.validate_crop_captions()
        self.validate_captions()
        from .clean_share import parse as parse_clean_share

        parse_clean_share(self.clean_share)
        if self.finetune:
            self.validate_finetune()
        if self.finetune_anchor < 0:
            raise ValueError("finetune_anchor must be 0 (off) or more")
        if self.reward_steps < 0:
            raise ValueError("reward_steps must be 0 (off) or more")
        if self.reward_probe_every < 0:
            raise ValueError("reward_probe_every must be 0 (probe_every) or more")
        if self.reward_probe_every > 0 and not (self.face_refs or self.body_refs):
            raise ValueError("reward_probe_every probes the reward stage's likeness: set face_refs and/or body_refs")
        if self.reward_steps > 0:
            if not (self.face_refs or self.body_refs):
                raise ValueError("reward_steps scores its pictures against face_refs / body_refs: set references")
            if self.race:
                raise ValueError("reward_steps does not follow a race: race first, then run the stage on the "
                                 "winner's file (resume_from, steps 0)")
            if self.finetune:
                raise ValueError("reward_steps fine-tunes an adapter; a full fine-tune has none")
            if self.reward_group < 2 or self.reward_train_steps < 1 or self.reward_noise <= 0 or self.reward_lr <= 0 \
                    or self.reward_kl < 0:
                raise ValueError("reward_group must be 2 or more, reward_train_steps 1 or more, reward_noise and "
                                 "reward_lr above 0 and reward_kl 0 or more")
            if self.steps == 0 and not self.resume_from:
                raise ValueError("steps 0 runs only the reward stage: give it a trained LoRA (resume_from)")
        if self.soup_files:
            if len(self.soup_files) < 2:
                raise ValueError("soup_files needs 2 or more LoRA files")
            if not (self.face_refs or self.body_refs) or self.probe_every <= 0 \
                    or not (self.probe_face_prompt or self.probe_body_prompt):
                raise ValueError("soup_files picks the soup with the likeness probes: set face_refs / body_refs, "
                                 "probe_every and a probe prompt")
            if self.steps != 0 or self.resume_from or self.race or self.finetune or self.sample_model_path:
                raise ValueError("soup_files runs alone: steps 0, no resume_from, race, full fine-tune or separate "
                                 "sampling model")
            soup_strength_list(self.soup_strengths)  # raises on a bad list
        if self.noise_files:
            if not (self.face_refs or self.body_refs) or self.probe_every <= 0 \
                    or not (self.probe_face_prompt or self.probe_body_prompt):
                raise ValueError("noise_files measures the likeness probes: set face_refs / body_refs, probe_every "
                                 "and a probe prompt")
            if self.steps != 0 or self.resume_from or self.race or self.finetune or self.sample_model_path \
                    or self.soup_files:
                raise ValueError("noise_files runs alone: steps 0, no resume_from, race, seed soup, full fine-tune "
                                 "or separate sampling model")
            if not 3 <= self.noise_seeds <= 64:
                raise ValueError("noise_seeds must be 3 to 64")
        if self.selftrain:
            if not (self.face_refs or self.body_refs):
                raise ValueError("selftrain keeps the pictures that look most like face_refs / body_refs: set "
                                 "references")
            if self.selftrain_images < 1 or not 0.0 < self.selftrain_share <= 1.0 or self.selftrain_weight <= 0:
                raise ValueError("selftrain_images must be 1 or more, selftrain_share above 0 and at most 1, "
                                 "selftrain_weight above 0")
            from .selftrain import round_steps

            round_steps(max(2, self.steps), self.selftrain_at)  # raises on a bad fraction
        if self.attn_localize_weight < 0 or self.id_align_weight < 0 or self.body_align_weight < 0:
            raise ValueError("attn_localize_weight, id_align_weight and body_align_weight must be 0 or more")
        if self.attn_localize and not (self.trigger_word or any(sp.trigger for sp in self.dataset_specs())):
            raise ValueError("attn_localize needs a trigger word (trigger_word, or a dataset's own trigger): it keeps "
                             "that word's attention on the subject")
        from .lora import KINDS as NETWORK_KINDS

        if self.network_type not in NETWORK_KINDS:
            raise ValueError(f"network_type must be one of {NETWORK_KINDS}, got {self.network_type!r}")
        if self.oft_block_size < 2 or self.oft_constraint < 0:
            raise ValueError("oft_block_size must be 2 or more and oft_constraint 0 (off) or more")
        if self.boft_stages < 1:
            raise ValueError("boft_stages must be 1 or more")
        if not self.oftlora_oft_lr_ratio > 0:
            raise ValueError(f"oftlora_oft_lr_ratio must be above 0 (1 = the rotation trains at the LoRA's rate), got "
                             f"{self.oftlora_oft_lr_ratio!r}")
        if not self.combined_lokr_lr_ratio > 0:
            raise ValueError(f"combined_lokr_lr_ratio must be above 0 (1 = the LoKr tensors train at the LoRA's rate), "
                             f"got {self.combined_lokr_lr_ratio!r}")
        if _combined.is_combined(self.network_type):
            self.validate_combined()
        if self.network_type == "delora":
            self.validate_delora()
        if self.dora and self.network_type in ROTATION_KINDS:
            raise ValueError(f"dora works on a LoRA, LoKr, LoHa or GLoRA; {self.network_type.upper()} rotates the "
                             "weights instead (turn one off)")
        if self.network_type == "hra":
            if self.dora:
                raise ValueError("dora works on a LoRA, LoKr, LoHa or GLoRA; HRA reflects the weights instead (turn one "
                                 "off)")
            if self.finetune:
                raise ValueError("network_type hra is an adapter; a fine-tune trains the weights themselves")
            if self.lora_dropout > 0:
                raise ValueError("HRA has no dropout: set lora_dropout to 0")
            if self.lora_rank < 2 or self.lora_rank % 2:
                raise ValueError(f"HRA's lora_rank is its number of reflections and must be even (2 or more), "
                                 f"got {self.lora_rank}")
        if self.psoft_svd not in ("lowrank", "full") or self.psoft_svd_niter < 0:
            raise ValueError("psoft_svd must be lowrank or full and psoft_svd_niter 0 or more")
        if self.network_type == "psoft":
            if self.dora:
                raise ValueError("dora works on a LoRA, LoKr, LoHa or GLoRA; PSOFT rotates a subspace instead (turn one "
                                 "off)")
            if self.lora_plus_ratio > 1:
                raise ValueError("lora_plus_ratio raises the learning rate of a LoRA's up matrix; PSOFT has no up / down "
                                 "pair (set lora_plus_ratio to 0)")
            if self.finetune:
                raise ValueError("network_type psoft is an adapter; a fine-tune trains the weights themselves "
                                 "(turn one off)")
            if self.keel_face_gain > 0 and effective_optimizer(self)[0] in KEEL:
                raise ValueError("keel_face_gain reads the face tokens' share of a LoRA pair's gradient; PSOFT has no "
                                 "such pair (set keel_face_gain to 0, or use a LoRA)")
            if self.resume_from:
                from .psoft import REFUSE_FILE

                raise ValueError(f"resume_from: {REFUSE_FILE}; use resume_state with a state folder")
        if self.dora and self.finetune:
            raise ValueError("dora is an adapter option; a fine-tune trains the weights themselves (turn one off)")
        self.validate_eva()
        self.validate_nora()
        if self.oom_retries < 0:
            raise ValueError("oom_retries must be 0 (off) or the number of automatic tries after running out of memory")
        if self.keep_checkpoints < 0:
            raise ValueError("keep_checkpoints must be 0 (keep all) or the number of checkpoints to keep")
        if self.block_swap:
            if self.block_swap < 0:
                raise ValueError("block_swap must be 0 (off) or a number of blocks")
            if self.multi_gpu in ("model_split", "data_parallel"):
                raise ValueError("block_swap runs on one GPU: set multi_gpu to off (model_split spreads the blocks "
                                 "over GPUs instead)")
            if self.finetune:
                raise ValueError("block_swap streams frozen weights; a fine-tune trains them: turn one off")
            if not self.gradient_checkpointing:
                raise ValueError("block_swap needs gradient_checkpointing (without it every swapped block's weights "
                                 "stay on the GPU until the backward)")
        if self.activation_offload and not self.gradient_checkpointing:
            raise ValueError("activation_offload moves checkpointed blocks' inputs to RAM: it needs "
                             "gradient_checkpointing")
        if self.checkpoint_save_attention and not self.gradient_checkpointing:
            raise ValueError("checkpoint_save_attention keeps checkpointed blocks' attention outputs: it needs "
                             "gradient_checkpointing")
        if isinstance(self.ffn_chunk_rows, bool) or not isinstance(self.ffn_chunk_rows, int) or not (
                self.ffn_chunk_rows == 0 or 256 <= self.ffn_chunk_rows <= 65536):
            raise ValueError(f"ffn_chunk_rows must be 0 (off) or 256 to 65536 tokens, got {self.ffn_chunk_rows!r}")
        self.validate_audio_preservation()
        if self.timestep_sampling == "logsnr" and self.logsnr_std <= 0:
            raise ValueError("logsnr_std must be above 0")
        if self.timestep_sampling in ("content", "style") and self.content_power <= 0:
            raise ValueError("content_power must be above 0; 0 trains every step at one noise level")
        if self.timestep_buckets < 0 or self.timestep_buckets == 1:
            raise ValueError("timestep_buckets must be 0 (off) or 2 and more")
        if self.high_noise_downscale and not 0.5 <= self.high_noise_downscale <= 0.95:
            raise ValueError("high_noise_downscale must be 0 (off) or 0.5 to 0.95")
        if not 0.05 <= self.high_noise_sigma <= 0.95:
            raise ValueError("high_noise_sigma must be 0.05 to 0.95")
        if not 0.0 <= self.high_noise_from <= 0.9:
            raise ValueError("high_noise_from must be 0 to 0.9")
        if self.nvfp4_stabilizer_rank < 0:
            raise ValueError("nvfp4_stabilizer_rank must be 0 (off) or more")
        if self.isolation:
            if self.finetune:
                raise ValueError("isolation and finetune cannot be combined (DOP holds the LoRA to the model without "
                                 "it; a fine-tune has no LoRA to switch off)")
            if self.race and self.race_parallel:
                raise ValueError("isolation does not run in a race_parallel race: turn race_parallel off")
            if self.dop_every < 1 or self.dop_weight < 0 or self.isolation_pairs < 0:
                raise ValueError("isolation: dop_every must be 1 or more, dop_weight and isolation_pairs 0 or more")
            from .isolation import class_and_kind

            for spec in self.dataset_specs():
                kind = class_and_kind(self, spec)[1]
                if (kind or "auto") not in ("auto", "person", "thing", "style"):
                    raise ValueError(f"{spec.path}: subject kind must be auto, person, thing or style")
        self.likeness_per_person = str(self.likeness_per_person or "auto").strip().lower()
        if self.likeness_per_person not in ("auto", "off"):
            raise ValueError(f"likeness_per_person must be auto or off, got {self.likeness_per_person!r}")
        if self.id_loss_backend not in ("arcface", "facenet"):
            raise ValueError(f"id_loss_backend must be arcface or facenet, got {self.id_loss_backend!r}")
        if self.id_loss_every < 1:
            raise ValueError("id_loss_every must be at least 1")
        if str(self.face_gold).lower() not in ("auto", "off", "adaface", "facenet"):
            raise ValueError(f"face_gold must be auto, off, adaface or facenet, got {self.face_gold!r}")
        if self.face_model not in FACE_MODELS:
            raise ValueError(f"face_model must be one of {FACE_MODELS}, got {self.face_model!r}")
        if str(self.face_gold).lower() == "facenet" and self.trains_on_facenet():
            raise ValueError("face_gold facenet: the identity loss trains on FaceNet (id_loss_backend facenet), so it "
                             "is no held-out judge; use face_gold adaface or id_loss_backend arcface")
        if str(self.copy_check).lower() not in ("auto", "on", "off"):
            raise ValueError(f"copy_check must be auto, on or off, got {self.copy_check!r}")
        if not 0.0 < self.copy_max <= 1.0:
            raise ValueError(f"copy_max is a cosine above 0 and at most 1, got {self.copy_max!r}")
        if self.probe_device and not self.probe_device.strip().startswith("cuda"):
            raise ValueError(f"probe_device is a CUDA GPU such as cuda:1, got {self.probe_device!r}")
        if self.remote_render not in ("auto", "off"):
            raise ValueError(f"remote_render must be auto or off, got {self.remote_render!r}")
        if not 0.0 <= self.lora_ema < 1.0:
            raise ValueError(f"lora_ema must be 0 (off) or a decay below 1, got {self.lora_ema!r}")
        if str(self.ema_on_cpu).lower() not in ("auto", "on", "off"):
            raise ValueError(f"ema_on_cpu must be auto, on or off, got {self.ema_on_cpu!r}")
        if not 0.0 <= self.signal_correction_noise <= 1.0:
            raise ValueError(f"signal_correction_noise must be 0 (off) to 1, got {self.signal_correction_noise!r}")
        if not 0.0 <= self.weight_noise <= 0.1:
            raise ValueError(f"weight_noise must be 0 (off) to 0.1, got {self.weight_noise!r}")
        if self.weight_noise_mode not in ("relative", "absolute"):
            raise ValueError(f"weight_noise_mode must be relative or absolute, got {self.weight_noise_mode!r}")
        if not 0.0 <= self.module_dropout <= 0.9:
            raise ValueError(f"module_dropout must be 0 (off) to 0.9, got {self.module_dropout!r}")
        if self.dp_balance not in ("off", "auto", "grow"):
            raise ValueError(f"dp_balance must be off, auto or grow, got {self.dp_balance!r}")
        if self.multi_gpu not in ("off", "data_parallel", "model_split"):
            raise ValueError(f"multi_gpu must be off, data_parallel or model_split, got {self.multi_gpu!r}")
        if self.lora_save_dtype not in ("bf16", "fp16", "fp32"):  # else a KeyError at the first save, maybe the last
            raise ValueError(f"lora_save_dtype must be bf16, fp16 or fp32, got {self.lora_save_dtype!r}")
        if self.optimizer.lower() not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {self.optimizer!r}")
        if self.automagic_groups not in ("single", "by_type"):
            raise ValueError(f"automagic_groups must be single or by_type, got {self.automagic_groups!r}")
        if self.automagic_min_lr > self.automagic_max_lr:
            raise ValueError("automagic_min_lr must not be above automagic_max_lr")
        if self.automagic_lr_reset and effective_optimizer(self)[0] in AUTOMAGIC:
            if self.automagic_lr_reset_to < 0:
                raise ValueError("automagic_lr_reset_to must be 0 (start lr) or above")
            if self.learning_rate >= self.automagic_max_lr:
                raise ValueError("automagic_lr_reset requires learning_rate to be below automagic_max_lr")
            reset_lr = self.automagic_lr_reset_to if self.automagic_lr_reset_to > 0 else self.learning_rate
            if reset_lr >= self.automagic_max_lr:
                raise ValueError("automagic_lr_reset_to must be below automagic_max_lr")
        if not 0 <= self.automagic_taper <= 1:
            raise ValueError("automagic_taper is a share of the steps, 0 (off) to 1")
        if self.automagic_taper > 0 and effective_optimizer(self)[0] in AUTOMAGIC:
            if self.automagic_taper_to < 0:
                raise ValueError("automagic_taper_to must be 0 (Min lr) or above")
            if self.automagic_taper_to >= self.automagic_max_lr:
                raise ValueError("automagic_taper_to must be below automagic_max_lr")
        if not 0 <= self.automagic_momentum < 1:
            raise ValueError("automagic_momentum must be 0 (off) or above, and below 1 (ai-toolkit uses 0.9)")
        if not 2 <= self.automagic_polarity_history <= 64:
            raise ValueError("automagic_polarity_history must be between 2 and 64")
        if self.automagic_clip_threshold <= 0:
            raise ValueError("automagic_clip_threshold must be above 0")
        if self.keel_gauge_eps <= 0:
            raise ValueError("keel_gauge_eps must be above 0")
        if not 1 <= self.keel_bands <= 64:
            raise ValueError("keel_bands must be between 1 and 64")
        keel_band_weights(self.keel_band_weights, self.keel_bands)  # raises on a bad spec
        if not 0 <= self.keel_consensus <= 1:
            raise ValueError("keel_consensus must be between 0 and 1")
        if self.keel_consensus_power <= 0:
            raise ValueError("keel_consensus_power must be above 0")
        keel_consensus_mode(self.keel_consensus_mode, self.optimizer)  # raises on a bad spec
        if not 0 <= self.keel_history <= 1:
            raise ValueError("keel_history must be between 0 and 1")
        if not 0 < self.keel_lookahead_pullback <= 1:
            raise ValueError("keel_lookahead_pullback must be above 0 and at most 1")
        if not 0 < self.keel_lookahead_lr <= 1:
            raise ValueError("keel_lookahead_lr must be above 0 and at most 1")
        if self.keel_lookahead_lr_to < 0:
            raise ValueError("keel_lookahead_lr_to must be 0 or above")
        if (effective_optimizer(self)[0] in KEEL and self.keel_lookahead_lr_to > 0
                and self.keel_lookahead_lr_to >= self.automagic_max_lr):
            raise ValueError("keel_lookahead_lr_to must be below automagic_max_lr")
        if self.keel_lookahead_grace < 0:
            raise ValueError("keel_lookahead_grace must be 0 or more")
        if not 0 <= self.keel_lookahead_holdout_band <= 10:  # (NaN too)
            raise ValueError("keel_lookahead_holdout_band must be between 0 and 10 (percent points)")
        self.validate_lookahead_stages()
        if self.keel_face_gain < 0:
            raise ValueError("keel_face_gain must be 0 (off) or above")
        if self.keel_face_gain_max < 1:
            raise ValueError("keel_face_gain_max must be 1 or more")
        if not 0 <= self.keel_face_gain_beta < 1:
            raise ValueError("keel_face_gain_beta must be 0 or more and below 1")
        if self.keel_body_weight < 0:
            raise ValueError("keel_body_weight must be 0 (face only) or above")
        if self.compile_model not in (True, False, "auto"):
            raise ValueError(f"compile_model must be true, false or auto, got {self.compile_model!r}")
        if self.race:
            from . import race

            race.validate(self)
        if self.resolution_step_up:
            if self.step_up_patience < 1 or self.step_up_stop_patience < 1:
                raise ValueError("step_up_patience and step_up_stop_patience must be at least 1")
            if self.probe_every <= 0 or not (self.face_refs or self.body_refs):
                raise ValueError("resolution_step_up needs likeness probes: set probe_every > 0 and face_refs "
                                 "and/or body_refs (the step-up decision is the probe likeness score"
                                 + (", and with step_up_holdout what the run falls back on when a sweep fails)"
                                    if self.step_up_holdout else ")"))
            if self.step_up_holdout:
                if not self.holds_out():
                    raise ValueError("step_up_holdout follows the held-out photos' score: set holdout_images or "
                                     "holdout_percent above 0")
                if self.lookahead_steps_up():
                    raise ValueError("keel_lookahead_step_up has the lookahead's pulls step the resolution up, "
                                     "step_up_holdout the held-out photos' score: set one of them, not both")
        from .runplan import check_state_paths

        check_state_paths(self, must_exist=False)  # last: a race's own "starts fresh" says more about its resume_state

    def family(self) -> str:
        """The model family this config trains, as the trainer will find it: model_arch when set, else the transformer
        file's own header (a single file), else the names (arch_name). Reads the file's header, unlike arch_name."""
        from .archs import guess_arch_name

        return guess_arch_name(self)

    def validate_zimage(self) -> None:
        """Z-Image notes (warnings, nothing is refused): the resolved variant, a Turbo fine-tune, a timestep shift."""
        import logging

        log = logging.getLogger("rulztrainer")
        variant = self.zimage_variant_resolved()
        log.info("Z-Image variant: %s (zimage_variant %s)", variant, self.zimage_variant)
        if self.finetune and variant == "turbo":
            log.warning("Fine-tuning Z-Image Turbo loses its few-step behaviour (8 steps, no guidance): train Base "
                        "for a fine-tune. The Turbo training adapter stays on in the fine-tune, as in Fizgig")
        if self.timestep_shift != 1.0:
            log.warning("timestep_shift %g on Z-Image: its reference noise levels already carry the static shift 3 "
                        "(timestep_sampling: reference), and the shift here is applied on top of whatever "
                        "timestep_sampling draws; leave it at 1 unless you mean it", self.timestep_shift)
        if self.resolution_shift and self.timestep_sampling != "reference":
            log.info("resolution_shift on Z-Image: the image-size shift stands in for the static shift 3 of the "
                     "reference recipe, which is a different curve (timestep_sampling: reference is the Z-Image recipe)")
        if self.timestep_sampling != "reference":
            log.warning("timestep_sampling %s on Z-Image draws without the static shift 3 that Fizgig, ai-toolkit and "
                        "Tongyi train with; timestep_sampling: reference is the Z-Image recipe (logit-normal, then "
                        "shift 3)", self.timestep_sampling)
        adapter = str(self.training_adapter or "").strip()
        if variant == "base" and adapter.lower() not in ("", "auto", "none") and not self.finetune:
            log.warning("training_adapter %s is set on Z-Image Base: the Turbo training adapters de-distill Turbo and "
                        "do not belong on Base, which trains without one; set training_adapter to auto (none for "
                        "Base) unless you mean it", adapter)

    def validate_mgit_fields(self) -> None:
        """The five Ostris MGIT settings are plain numbers with a range, checked for every family (a saved config of
        another model keeps them at their defaults; a value out of range is a typo wherever it sits)."""
        for key in MGIT_FIELDS:
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{key} must be a number, got {value!r}")
            setattr(self, key, float(value))
        for key in ("mgit_first_step_chance", "mgit_feature_cutoff"):
            if not 0.0 <= getattr(self, key) <= 1.0:
                raise ValueError(f"{key} must be between 0 and 1, got {getattr(self, key)!r}")
        if self.mgit_feature_weight < 0.0:
            raise ValueError(f"mgit_feature_weight must be 0 (off) or more, got {self.mgit_feature_weight!r}")
        if not self.mgit_temperature > 0.0:
            raise ValueError(f"mgit_temperature must be above 0 (lower = less random draws), got "
                             f"{self.mgit_temperature!r}")
        if self.mgit_temperature_end < 0.0:
            raise ValueError(f"mgit_temperature_end must be 0 (always the best guess) or more, got "
                             f"{self.mgit_temperature_end!r}")

    def validate_mgit(self) -> None:
        """Ostris MGIT notes (warnings and notes, nothing is refused here: what the model cannot do is the table in
        capabilities.py, which validate() has already applied): the model is an experimental preview, and the settings that
        only make sense for noise are explained."""
        import logging

        log = logging.getLogger("rulztrainer")
        log.info("Ostris MGIT is experimental: a masked-decode preview model whose weights Ostris will change. A LoRA "
                 "trained here belongs to the weights it was trained on and may not work on a later release")
        if self.timestep_sampling != "reference":
            log.info("timestep_sampling %s on Ostris MGIT: the 'noise level' is the share of each picture's codes that "
                     "is hidden (sigma 1 hides all of them); timestep_sampling: reference is ai-toolkit's recipe "
                     "(uniform, through the run's shifts, with mgit_first_step_chance of pictures hiding every code)",
                     self.timestep_sampling)
        if self.mgit_feature_weight > 0:
            log.info("mgit_feature_weight %g: the decoded-picture loss also decodes each picture's guessed codes with a "
                     "gradient and compares SigLIP 2 features, which needs several GB more GPU memory per picture at 1 "
                     "megapixel; 0 turns it off", self.mgit_feature_weight)

    def validate_anima(self) -> None:
        """What an Anima run refuses: a LoRA target on the LLM adapter (its output is cached with the text, so a LoRA there
        could not work), an fp8 base file, a Turbo sampling model on Anima 2.9B (Turbo is a 28-block file: previews render on
        2.9B itself). The settings the family cannot do are the table in capabilities.py (fine-tune, text projection,
        text encoder quantization)."""
        from .anima import loading as anima_loading
        from .anima import single_file as anima_sf

        bad = [t for t in (self.lora_targets or []) if re.search(r"adapter|llm", str(t), re.I)]
        if bad:
            raise ValueError(f"lora_targets {bad}: the LLM adapter is never a LoRA target. Its output is cached with every "
                             "caption, so a LoRA on it would train against one context and render with another (the model "
                             "card: the adapter degrades easily). Use the block groups (q, k, v, o, ffn_up_gate, ffn_down)")
        path = anima_loading.local_transformer_path(self)
        blocks = None
        if path is not None:
            try:
                header = anima_sf.read_header(path)
                anima_sf.refuse_fp8(header, path.name)
                blocks = anima_sf.block_count_of_file(path)
            except OSError:
                pass  # (unreadable now: the loader says so when it reads the file)
        if self.sample_model_path:
            sample_file = anima_loading.sampling_transformer_file(self.sample_model_path, self.models_dir)
            if (sample_file is None and anima_loading.named_file(self.sample_model_path) is None
                    and re.fullmatch(r"[\w.-]+/[\w.-]+", str(self.sample_model_path).strip())):
                raise ValueError(f"sample_model_path {self.sample_model_path!r}: an Anima sampling model is a .safetensors "
                                 "file, a folder holding one, or a named release (circlestone-labs/Anima-Turbo, "
                                 "circlestone-labs/Anima-Turbo-v1.2b, circlestone-labs/Anima, Gazingstars123/Anima-2.9B): "
                                 "its LLM adapter must be read to cache the preview prompts, and another repo id is not "
                                 "downloaded for that. Download the file and give its path")
            sample_blocks = None
            if sample_file is not None:
                try:
                    header = anima_sf.read_header(sample_file)
                except (OSError, ValueError):
                    header = None  # (unreadable now: the sampler says so when it loads the file)
                if header is not None:
                    anima_sf.refuse_fp8(header, sample_file.name)  # (an fp8 Turbo would only fail at the first preview)
                    try:
                        sample_blocks = anima_sf.block_count_of_file(sample_file)
                    except (OSError, ValueError):
                        pass
            if sample_blocks is None:  # not on this machine yet: the name (the 2.9B has no Turbo or Turbo LoRA)
                sample_blocks = 40 if re.search(r"2[._-]?9b", str(self.sample_model_path).lower()) else 28
            train_blocks = blocks if blocks is not None else (
                40 if re.search(r"2[._-]?9b", anima_loading.model_name_of_config(self).lower()) else 28)
            if sample_blocks != train_blocks:
                raise ValueError(f"sample_model_path {self.sample_model_path!r} has {sample_blocks} blocks and the model "
                                 f"trained has {train_blocks}: Anima Turbo is a 28-block file, so a LoRA trained on "
                                 "Anima 2.9B (40 blocks) cannot render on it. Previews render on 2.9B itself: clear "
                                 "sample_model_path")

    def validate_eva(self) -> None:
        """lora_init: eva (eva.py). The eva_* settings are ignored while lora_init is not eva."""
        if self.lora_init not in ("default", "eva", "nora_init", "nora"):
            raise ValueError(f"lora_init must be default or eva, or nora_init or nora, got {self.lora_init!r}")
        # (rows kept in the config while race is off take no part in the run)
        rows = [r for r in (self.race_configs or []) if isinstance(r, dict)] if self.race else []
        uses = self.lora_init == "eva" or any(r.get("lora_init") == "eva" for r in rows)
        if not uses:
            return
        if self.lora_init == "eva":
            if self.network_type != "lora":
                raise ValueError(f"lora_init: eva starts a LoRA's matrices from the data; network_type {self.network_type!r} "
                                 "has none (set network_type to lora, or lora_init to default)")
            if self.finetune:
                raise ValueError("lora_init: eva is an adapter start; a fine-tune trains the weights themselves "
                                 "(turn one off)")
            if self.family() in WAN22_14B_FAMILIES:
                raise ValueError("lora_init: eva does not work on the Wan 2.2 A14B expert pair yet (its two experts "
                                 "would each need their own pass): set lora_init to default")
        if not 1.0 <= float(self.eva_rho) <= 8.0:
            raise ValueError(f"eva_rho must be between 1 (no redistribution) and 8, got {self.eva_rho}")
        if not 0.0 < float(self.eva_tau) <= 1.0:
            raise ValueError(f"eva_tau must be above 0 and at most 1, got {self.eva_tau}")
        if int(self.eva_batches) < 2:
            raise ValueError(f"eva_batches must be 2 or more (a layer settles by comparing two batches), got "
                             f"{self.eva_batches}")
        if rows and float(self.eva_rho) != 1.0:
            raise ValueError("a race with lora_init: eva needs eva_rho: 1.0: the rows share one pass and one rank "
                             "each, so the rank cannot be redistributed between layers (set eva_rho: 1.0; try "
                             "redistribution in separate runs)")

    def validate_nora(self) -> None:
        """lora_init: nora_init and nora (nora.py). With the race on each row is validated as a run of its own
        (race.validate), so the settings here, which every row may override, are not judged."""
        init = self.lora_init
        if init not in ("nora_init", "nora") or (self.race and self.race_configs):
            return
        if self.network_type != "lora":
            raise ValueError(f"lora_init: {init} normalises a LoRA's lora_down, which network_type "
                             f"{self.network_type!r} is not (set network_type to lora, or lora_init to default)")
        if self.finetune:
            raise ValueError(f"lora_init: {init} is an adapter start; a fine-tune trains the weights themselves "
                             "(turn one off)")
        if init == "nora_init":
            return
        optimizer = effective_optimizer(self)[0]
        optimizer = REMOVED_OPTIMIZERS.get(optimizer, optimizer)
        if optimizer in KEEL or optimizer == "hull":
            raise ValueError(f"lora_init: nora does not work with optimizer {optimizer}: Keel and Hull count on a "
                             "rescaled pair of factors giving the same change, which normalising lora_down breaks (use "
                             "another optimizer, or lora_init nora_init or default)")
        if self.family() in WAN22_14B_FAMILIES:
            raise ValueError("lora_init: nora does not work on the Wan 2.2 A14B expert pair yet: set lora_init to "
                             "nora_init or default")
        if self.resume_from:
            raise ValueError("lora_init: nora cannot continue from resume_from, because a finished LoRA file no longer "
                             "holds the raw lora_down: use resume_state with a state folder")
        if float(self.weight_noise) > 0 and self.weight_noise_mode == "absolute":
            raise ValueError("lora_init: nora reads lora_down normalised, so noise of an absolute size on the raw one "
                             "has no fixed meaning: set weight_noise_mode to relative, or weight_noise to 0")

    def validate_wan22_14b(self) -> None:
        """Wan 2.2 A14B (T2V and I2V): which expert(s) train, how often the pair alternates, and the single files (a pair
        of them: the high-noise expert in transformer_file and the low-noise one in transformer_file_2). The settings the
        pair cannot do are the table in capabilities.py."""
        if self.wan_experts not in WAN_EXPERTS:
            raise ValueError(f"wan_experts must be one of {', '.join(WAN_EXPERTS)}, got {self.wan_experts!r}")
        if not (isinstance(self.expert_switch_every, int) and not isinstance(self.expert_switch_every, bool)
                and self.expert_switch_every >= 1):
            raise ValueError(f"expert_switch_every must be a whole number of optimizer steps, 1 or more, got "
                             f"{self.expert_switch_every!r}")
        if self.model_source == "files" and bool(self.transformer_file) != bool(self.transformer_file_2):
            # both experts are always loaded (the one that is not trained still renders its half of every sample)
            missing = "transformer_file_2" if self.transformer_file else "transformer_file"
            raise ValueError(f"{missing} is not set: Wan 2.2 A14B needs both experts, the high-noise one in "
                             "transformer_file and the low-noise one in transformer_file_2 (leave both empty to "
                             "download them)")
        for key in ("sample_start_images",):
            value = getattr(self, key)
            if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
                raise ValueError(f"{key} must be a list of picture paths, got {value!r}")

    def h3_fl2va_base(self) -> bool:
        """MiniMax H3's FL2VA checkpoint (first / last frame to video) renders the samples, not the Ref2VA one. Judged
        on the model the samples use: sample_model_path when set (a fine-tune ignores it), else the training model's
        diffusion model file (model_source files) or model_path. Ref2VA: a path or repo id ending "#ref2va", or a
        file named *ref2va*."""
        if self.sample_model_path and not self.finetune:
            name = str(self.sample_model_path)
        elif self.model_source == "files" and self.transformer_file:
            name = str(self.transformer_file)
        else:
            name = str(self.model_path or "")
        name = name.strip().lower()
        return not (name.endswith("#ref2va") or "ref2va" in Path(name).name)

    def validate_h3_keyframes(self) -> None:
        """MiniMax H3 clip samples that start / end on a picture (rulztrainer.h3.keyframes): sample_start_images (the
        first frames) and sample_end_images (the last frames, optional), each by sample prompt index. Off while
        sample_start_images is empty; samples only (probes and training never see them). Refuses only what never
        worked (MiniMax H3 end pictures without start pictures, values that are not lists); pictures on stills, on the
        Ref2VA base or on another family are left out with a warning, so a config with left-over pictures runs as it
        did."""
        for key in ("sample_start_images", "sample_end_images"):
            value = getattr(self, key)
            if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
                raise ValueError(f"{key} must be a list of picture paths, got {value!r}")
        if self.family() != "minimax_h3":
            import logging

            from .archs import get_arch

            if self.sample_start_images and not getattr(get_arch(self), "i2v", False):  # (left over: as without)
                logging.getLogger("rulztrainer").warning(
                    "sample_start_images are ignored: they set the start picture of Wan 2.2 I2V-A14B samples and the "
                    "first frame of MiniMax H3 (FL2VA) sample clips, and this run is %s", self.family())
            if self.sample_end_images:  # (left over from a MiniMax H3 config: the run is as it would be without)
                logging.getLogger("rulztrainer").warning(
                    "sample_end_images are ignored: they set the last frame of MiniMax H3 (FL2VA) sample clips, and "
                    "this run is %s", self.family())
            return
        if not self.sample_start_images:
            if self.sample_end_images:
                raise ValueError("sample_end_images needs sample_start_images: a MiniMax H3 sample clip ends on a "
                                 "picture only when it also starts on one")
            return
        why = self.h3_keyframes_ignored()
        if why:  # (a config from before 4.31 may carry them, e.g. left from Wan I2V: it runs as it did, text-only)
            import logging

            logging.getLogger("rulztrainer").warning(
                "sample_start_images / sample_end_images are ignored on this MiniMax H3 run: %s. The sample clips "
                "render text-only, as before", why)

    def h3_keyframes_ignored(self) -> str:
        """Why a MiniMax H3 run with sample_start_images leaves them out ("" when its sample clips use them): stills
        have no first / last frame, and the Ref2VA base takes reference pictures (not supported yet)."""
        if self.sample_frames <= 1:
            return "sample_frames is 1 (a still has no first and last frame; set it above 1 to use them)"
        if not self.h3_fl2va_base():
            return ("the Ref2VA base takes reference pictures (sample_reference_images), not first / last frames (pick "
                    "the FL2VA base to use them)")
        return ""

    def h3_reference_lists(self) -> list[list[str]]:
        """sample_reference_images parsed: per sample prompt (by index) its reference picture paths."""
        from .h3.reference import parse_reference_entry

        return [parse_reference_entry(e) for e in self.sample_reference_images]

    def validate_h3_references(self) -> None:
        """MiniMax H3 Ref2VA clip samples on reference pictures (rulztrainer.h3.reference): sample_reference_images,
        one entry per sample prompt (by index), up to 2 paths separated by ";". Off while empty; samples only.
        Refuses what never worked (not a list of strings, more than 2 pictures in an entry); entries on stills, on
        the FL2VA base or on another family are left out with a warning, so a config with left-overs runs as it did."""
        from .h3.reference import MAX_REFERENCES

        value = self.sample_reference_images
        if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
            raise ValueError(f"sample_reference_images must be a list of strings (one per sample prompt, paths "
                             f"separated by ';'), got {value!r}")
        lists = self.h3_reference_lists()
        for i, refs in enumerate(lists):
            if len(refs) > MAX_REFERENCES:
                raise ValueError(f"sample_reference_images entry {i + 1} names {len(refs)} pictures: at most "
                                 f"{MAX_REFERENCES} per sample prompt")
        if not any(lists):
            return
        why = self.h3_references_ignored()
        if why:
            import logging

            logging.getLogger("rulztrainer").warning(
                "sample_reference_images are ignored on this run: %s. The samples render as they would without them",
                why)

    def h3_references_ignored(self) -> str:
        """Why a run with sample_reference_images leaves them out ("" when its sample clips use them)."""
        if self.family() != "minimax_h3":
            return f"they are reference pictures for MiniMax H3 (Ref2VA) sample clips, and this run is {self.family()}"
        if self.sample_frames <= 1:
            return ("sample_frames is 1 (the Ref2VA model renders clips: ComfyUI's Reference to Video node makes 5 "
                    "frames or more; set sample_frames above 1 to use them)")
        if self.h3_fl2va_base():
            return ("the FL2VA base takes first / last frames, not reference pictures (pick the Ref2VA base, a model "
                    "path ending #ref2va or a *ref2va* file, to use them)")
        return ""

    def h3_references_on(self) -> bool:
        """MiniMax H3 Ref2VA sample clips render on the given reference pictures."""
        return any(self.h3_reference_lists()) and not self.h3_references_ignored()

    def h3_keyframes_on(self) -> bool:
        """MiniMax H3 sample clips start (and maybe end) on the given pictures."""
        return (self.family() == "minimax_h3" and bool(self.sample_start_images)
                and not self.h3_keyframes_ignored())

    def validate_audio_preservation(self) -> None:
        """audio_preservation_weight is 0 or more, audio_preservation_every 1 or more (MiniMax H3's made-up-sound pass;
        other families ignore both)."""
        w = self.audio_preservation_weight
        if isinstance(w, bool) or not (isinstance(w, (int, float)) and math.isfinite(float(w)) and float(w) >= 0.0):
            raise ValueError(f"audio_preservation_weight must be 0 or more, got {w!r}")
        n = self.audio_preservation_every
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"audio_preservation_every must be 1 or more, got {n!r}")
        if float(w) <= 0.0 or self.arch_name() != "minimax_h3":
            return
        for bad, why in ((self.finetune, "a full fine-tune has no LoRA to switch off for the pass's target"),
                         (self.race and self.race_parallel, "a race_parallel race runs its own batches: turn "
                                                            "race_parallel off")):
            if bad:
                raise ValueError(f"audio_preservation_weight is not available here: {why}")

    def validate_audio_loss_weight(self) -> None:
        """audio_loss_weight is 0 or more (LTX-2.3 / 2.5 and MiniMax H3, the families that train sound)."""
        if isinstance(self.audio_loss_weight, bool) or not (
                isinstance(self.audio_loss_weight, (int, float)) and math.isfinite(float(self.audio_loss_weight))
                and float(self.audio_loss_weight) >= 0.0):
            raise ValueError(f"audio_loss_weight must be 0 or more, got {self.audio_loss_weight!r}")

    def validate_ltx2(self) -> None:
        """LTX-2.3 and LTX-2.5: audio_loss_weight's range, LTX-2.5's model setting (its diffusers repo only), and the
        family's own noise levels as the default (timestep_sampling logit_normal, the general default, becomes
        reference: Lightricks' shifted logit-normal over the clip's video tokens)."""
        self.validate_audio_loss_weight()
        from .archs import get_arch

        label = get_arch(self).label
        if self.family() == "ltx25":
            from .ltx2.single_file import ltx25_single_file_problem

            problem = ltx25_single_file_problem(self.model_source, self.model_path)
            if problem is not None:
                raise ValueError(problem)
            import logging

            logging.getLogger("rulztrainer").info(
                "LTX-2.5 was trained on long single-paragraph audio-visual captions (what is seen and what is heard "
                "in one paragraph) and degrades on short prompts: caption the clips that way. Its LoRAs fall under "
                "the LTX-2.x Community License Agreement (every saved LoRA names it in its metadata): a company with "
                "$10M or more in yearly revenue needs a paid licence from Lightricks")
        if self.sample_model_path and get_arch(self).distilled_sample_model(self.sample_model_path):
            raise ValueError(f"sample_model_path {self.sample_model_path!r} is the distilled {label} model, which "
                             "RulZ AI Trainer does not load: clear sample_model_path and use turbo_lora auto: "
                             "Lightricks' distilled LoRA gives the distilled sampling on the full model")
        if self.timestep_sampling == "logit_normal" and not self.race:
            import logging

            logging.getLogger("rulztrainer").info(
                "timestep_sampling logit_normal -> reference: %s trains on Lightricks' shifted logit-normal noise "
                "levels (its mean moves with the clip's video tokens); use timestep_sampling: sigmoid for a plain "
                "logit-normal draw", label)
            self.timestep_sampling = "reference"

    def validate_sdxl(self) -> None:
        """What an SDXL run cannot do (v1 is a LoRA on the UNet): each refusal names the setting, none is a silent
        no-op. "auto" settings that name nothing for SDXL (transformer_quant, the downloads, the
        checkpointing's kept blocks) resolve to off; a fresh SDXL config trips none of these. The refusals are the
        table in capabilities.py (transformer_quant: auto, none, int8 or int8_convrot); the rest here is rewritten, not refused."""
        no = ValueError
        for msg in _capabilities.violations("sdxl", self).values():  # the table in capabilities.py (the WebUI
            raise no(msg)  # greys the same settings out)
        if self.max_token_length != SDXL_TOKENS:
            self.max_token_length = SDXL_TOKENS  # CLIP's 77 tokens: the text cache and the prompt checks read this
        if self.sdxl_zero_terminal_snr and self.sdxl_prediction == "epsilon":
            raise no("sdxl_zero_terminal_snr with sdxl_prediction epsilon: an epsilon model cannot predict the clean "
                     "image at zero SNR (x0 = (x - b eps) / a with a = 0); zero terminal SNR needs v_prediction")
        if self.timestep_sampling == "logit_normal" and not self.race:
            import logging

            # the general default (logit_normal) concentrates the steps mid-schedule, on noise levels SDXL was not
            # trained on; SDXL's own recipe is uniform timesteps, as OneTrainer, ai-toolkit and Fizgig train it.
            # (sigmoid with sigmoid_scale 1 is the same distribution as logit_normal, for whoever wants it.)
            logging.getLogger("rulztrainer").info(
                "timestep_sampling logit_normal -> reference: SDXL trains on its own uniform DDPM timesteps (use "
                "timestep_sampling: sigmoid for a logit-normal draw)")
            self.timestep_sampling = "reference"

    def validate_finetune(self) -> None:
        """What a full fine-tune cannot combine with (finetune.py)."""
        if self.optimizer.lower() == "came":
            raise ValueError("optimizer came is for LoRA, LoKr, OFT and BOFT runs, not a full fine-tune (its fp32 first moment costs 4 bytes per weight, and finetune.py plans no memory for it); use adafactor")
        if self.race:
            raise ValueError("finetune and race cannot be combined (race LoRA configurations, then fine-tune the "
                             "winner's settings)")
        if self.multi_gpu == "data_parallel":
            raise ValueError("finetune does not run data parallel (its trained weights are not a LoRA to average): "
                             "set multi_gpu to off or model_split")
        if self.resume_from:
            raise ValueError("finetune has no LoRA to resume from (resume_from); continue a fine-tune with "
                             "finetune_resume (its delta file)")
        if self.region_prior_weight > 0:
            raise ValueError("finetune cannot use region_prior_weight (there is no base model to compare with)")
        ranks = [int(r) for r in (self.finetune_extract_ranks or [])]
        if not ranks or any(r < 1 for r in ranks):
            raise ValueError("finetune_extract_ranks needs one or more ranks of 1 or more (64 is Fizgig's measured "
                             "match for the full checkpoint)")
        if self.finetune_rotate_epochs <= 0:
            raise ValueError("finetune_rotate_epochs must be above 0")
        if self.finetune_step_in_backward:
            if self.optimizer.lower() != "adafactor":
                raise ValueError(f"finetune_step_in_backward is for optimizer adafactor, not {self.optimizer} (turn "
                                 "it off, or train with adafactor)")
            if int(self.gradient_accumulation) != 1:
                raise ValueError("finetune_step_in_backward steps once per backward pass, so gradient_accumulation "
                                 "must be 1 (raise batch_size instead, or turn it off)")

    def validate_schedule(self) -> None:
        """The learning-rate schedule's and Adam's numbers."""
        if not 0.0 <= float(self.warmup_fraction) <= 0.5:
            raise ValueError(f"warmup_fraction is a share of the steps, 0 to 0.5 (0 = use warmup_steps), got "
                             f"{self.warmup_fraction!r}")
        if not 0.0 <= float(self.lr_min_factor) <= 1.0:
            raise ValueError(f"lr_min_factor is a share of learning_rate, 0 to 1, got {self.lr_min_factor!r}")
        if int(self.lr_cycles) < 1:
            raise ValueError(f"lr_cycles must be 1 or more, got {self.lr_cycles!r}")
        for key in ("adam_beta1", "adam_beta2"):
            if not 0.0 <= float(getattr(self, key)) < 1.0:
                raise ValueError(f"{key} must be at least 0 and below 1, got {getattr(self, key)!r}")
        if not float(self.adam_eps) > 0:
            raise ValueError(f"adam_eps must be above 0, got {self.adam_eps!r}")

    def validate_datasets(self) -> None:
        """Every dataset has a path, at least one repeat and megapixel resolutions; none is listed twice or lies
        inside another (whose scan includes its sub-folders, so its images would train twice)."""
        import os

        for d in self.datasets:
            if not isinstance(d, (dict, str)):
                raise ValueError(f"datasets entries are mappings of {', '.join(DATASET_KEYS)}, got {d!r}")
            bad = sorted(set(d) - set(DATASET_KEYS)) if isinstance(d, dict) else []
            if bad:
                raise ValueError(f"datasets entries take {', '.join(DATASET_KEYS)}; unknown: {', '.join(bad)}")
        seen: dict[str, str] = {}
        for spec in self.dataset_specs():
            if not spec.path:
                raise ValueError("No dataset: pick at least one (datasets), or set dataset_dir")
            if spec.control_dir:
                root = Path(spec.path).resolve()
                control = (root / spec.control_dir).resolve()
                if control == root or not control.is_relative_to(root):
                    raise ValueError(f"The control folder must be a subfolder of the dataset folder {root}: "
                                     f"{spec.control_dir!r} is not")
                if self.model_arch and self.model_arch != "auto":
                    from .archs import arch_by_name

                    if not getattr(arch_by_name(self.model_arch), "supports_edit", False):
                        raise ValueError("edit training is only supported for FIBO 2.0")
            if spec.repeats < 1:
                raise ValueError(f"Dataset {spec.path}: repeats must be at least 1, got {spec.repeats}")
            if not spec.weight > 0:
                raise ValueError(f"Dataset {spec.path}: weight must be above 0, got {spec.weight!r}")
            if spec.samples < 0:
                raise ValueError(f"Dataset {spec.path}: samples must be 0 (every picture) or a count, got "
                                 f"{spec.samples!r}")
            for mp in spec.resolutions:
                if not (0.0 < mp <= 16.0):
                    raise ValueError(f"Dataset {spec.path}: resolutions must be megapixel values in (0, 16], "
                                     f"got {mp!r}")
            key = os.path.normcase(os.path.abspath(spec.path))
            if key in seen:
                raise ValueError(f"Dataset {spec.path} is listed twice")
            seen[key] = spec.path
        for a in seen:
            for b in seen:
                if a != b and a.startswith(b.rstrip("\\/") + os.sep):
                    raise ValueError(f"Dataset {seen[a]} lies inside dataset {seen[b]}, whose scan includes its "
                                     "sub-folders: its images would train twice")
        self.validate_reg(seen)

    def validate_reg(self, datasets: dict[str, str]) -> None:
        """The regularisation dataset: its numbers, what it cannot run with, and a folder apart from every dataset
        (`datasets`: normalized path -> path as written). Whether the folder exists and its pictures have captions is
        for the scan (dataset.scan_reg), which reads it."""
        import os

        reg = str(self.reg_dir or "").strip()
        if not reg:
            return
        if not self.reg_weight > 0:
            raise ValueError(f"reg_weight must be above 0, got {self.reg_weight!r} (clear reg_dir to train without "
                             "the regularisation dataset)")
        if self.reg_per_epoch < -1:
            raise ValueError("reg_per_epoch must be -1 (as many as the subject's pictures), 0 (all of them) or a count, "
                             f"got {self.reg_per_epoch!r}")
        if self.isolation:
            raise ValueError("A regularisation dataset and LoRA Isolation both hold the model's idea of everything "
                             "but the subject in place, in different ways: use one (clear reg_dir, or turn isolation "
                             "off)")
        if self.finetune:
            raise ValueError("A regularisation dataset is for LoRA runs: a fine-tune counts its rotations in its own "
                             "pictures (clear reg_dir, or turn finetune off)")
        key = os.path.normcase(os.path.abspath(reg)).rstrip("\\/")
        for other, path in datasets.items():
            other = other.rstrip("\\/")
            if key == other:
                raise ValueError(f"reg_dir is the dataset {path} itself: the regularisation pictures are other "
                                 "pictures of the same kind of thing, in a folder of their own")
            if key.startswith(other + os.sep):
                raise ValueError(f"reg_dir lies inside the dataset {path}, whose scan includes its sub-folders: its "
                                 "pictures would train as the subject too")
            if other.startswith(key + os.sep):
                raise ValueError(f"The dataset {path} lies inside reg_dir, whose scan includes its sub-folders: the "
                                 "subject's pictures would train as regularisation pictures too")

    def wants_regions(self) -> bool:
        """Region maps (face cells, landmarks, the subject's cells) are needed by the region-weighted loss, the identity
        loss, attention localization, identity alignment and Keel's face-token gain."""
        return bool(self.region_weights or self.id_loss_weight > 0 or self.attn_localize or self.id_align
                    or self.body_align or (effective_optimizer(self)[0] in KEEL and self.keel_face_gain > 0)
                    or self.wants_part_maps() or self.race_prep_regions)

    def wants_parts(self) -> bool:
        """Region maps carry the parser's parts tensor: Hull's region gains."""
        return self.optimizer.lower() == "hull" and self.hull_regions == "parts"

    def wants_part_maps(self) -> bool:
        """Region maps carry the parser's parts tensor: Hull's region gains, or the region watch (which, unlike
        wants_parts, changes nothing about the training step)."""
        return (self.wants_parts() or self.wants_region_watch() or self.wants_region_sweep()
                or bool(str(self.region_class_weights or "").strip()) or bool(self.element_boost))

    def holds_out(self) -> bool:
        """Photos are kept out of training: a fixed number (holdout_images) or a percentage (holdout_percent)."""
        return self.holdout_images > 0 or self.holdout_percent > 0

    def holdout_count(self, photos: int) -> int:
        """How many of `photos` whole photos are held out: holdout_images as it is, or holdout_percent of them (at
        least 10, never more than a fifth of the set); 0 when off."""
        if self.holdout_images > 0:
            return int(self.holdout_images)
        if self.holdout_percent <= 0:
            return 0
        from . import regionsweep
        return min(max(10, round(self.holdout_percent / 100 * photos)), max(1, int(photos * regionsweep.MAX_SHARE)))

    def step_up_by_holdout(self) -> bool:
        """The resolution step-up follows the held-out photos' subject score (step_up_holdout) and not the probes':
        both resolution_step_up and step_up_holdout are on. Without resolution_step_up the setting is ignored."""
        return bool(self.resolution_step_up) and bool(self.step_up_holdout)

    def wants_region_sweep(self) -> bool:
        """Fixed-noise sweeps run: asked for, or needed by held-out pictures."""
        return self.region_sweep_every > 0 or self.holds_out()

    def lookahead_acts(self) -> bool:
        """Keel's probe-gated lookahead runs: the effective optimizer is a Keel and keel_lookahead is on. The held-out
        and timestep-switch settings act only then; otherwise they are ignored (never refused)."""
        return bool(self.keel_lookahead) and effective_optimizer(self)[0] in KEEL

    def lookahead_holdout_on(self) -> bool:
        """The lookahead follows the held-out photos' subject score (keel_lookahead_holdout) and acts."""
        return self.lookahead_acts() and bool(self.keel_lookahead_holdout)

    def lookahead_switches(self) -> list[tuple[str, float]]:
        """The timestep-sampling switches at the lookahead's pulls, [(sampling, pull lr)] for the 1st and the 2nd pull
        (an lr of 0 = the normal pull setting); empty unless the lookahead acts. A 2nd switch without a 1st is
        refused by validate, and counts as none here."""
        if not self.lookahead_acts() or not self.keel_lookahead_switch1:
            return []
        out = [(str(self.keel_lookahead_switch1), float(self.keel_lookahead_switch1_lr))]
        if self.keel_lookahead_switch2:
            out.append((str(self.keel_lookahead_switch2), float(self.keel_lookahead_switch2_lr)))
        return out

    def lookahead_steps_up(self) -> bool:
        """Every lookahead pull also steps up to the next resolution stage (keel_lookahead_step_up): the lookahead acts
        and resolution_step_up is on."""
        return self.lookahead_acts() and bool(self.keel_lookahead_step_up) and bool(self.resolution_step_up)

    def lookahead_limits(self) -> list[tuple[int, int]]:
        """The step limits of each timestep type that has a switch to come, [(min, max)] for the starting type and the
        one after the 1st switch, aligned with lookahead_switches() (0 = no limit); the last type has none. Empty
        unless the lookahead acts and a switch is set, so the limits are ignored (never refused) otherwise."""
        return [tuple(int(getattr(self, f"keel_lookahead_stage{i}_{end}") or 0) for end in ("min", "max"))
                for i in range(1, len(self.lookahead_switches()) + 1)]

    def validate_lookahead_stages(self) -> None:
        """keel_lookahead_holdout and the timestep switches (keel_lookahead_switch1 / 2): raises ValueError naming the
        setting. They act only with a Keel optimizer and keel_lookahead on; otherwise nothing here is checked. The
        families that cannot take a switch are the table in capabilities.py. keel_lookahead_step_up is ignored (the
        trainer says so) without resolution_step_up, and refused only with keel_lookahead_holdout."""
        if not self.lookahead_acts():
            return
        for key in ("keel_lookahead_switch1", "keel_lookahead_switch2"):
            if getattr(self, key) and getattr(self, key) not in KEEL_SWITCH_SAMPLINGS:
                raise ValueError(f"{key} must be one of {', '.join(KEEL_SWITCH_SAMPLINGS)} (or empty for no "
                                 f"switch), got {getattr(self, key)!r}")
            if getattr(self, key) == "logsnr" and not self.logsnr_std > 0:  # (NaN too)
                raise ValueError(f"{key}: logsnr needs logsnr_std above 0")
        for key in ("keel_lookahead_switch1_lr", "keel_lookahead_switch2_lr"):
            if getattr(self, key) < 0:
                raise ValueError(f"{key} must be 0 or above")
            if getattr(self, key) > 0 and getattr(self, key) >= self.automagic_max_lr:
                raise ValueError(f"{key} must be below automagic_max_lr")
        if self.keel_lookahead_switch2 and not self.keel_lookahead_switch1:
            raise ValueError("keel_lookahead_switch2 needs keel_lookahead_switch1: the 2nd switch follows the 1st")
        for i, (lo, hi) in enumerate(self.lookahead_limits(), 1):  # (a type with no switch to come has no limits)
            for key, val in ((f"keel_lookahead_stage{i}_min", lo), (f"keel_lookahead_stage{i}_max", hi)):
                if float(getattr(self, key) or 0) != val:
                    raise ValueError(f"{key} must be a whole number of steps")
                if val < 0:
                    raise ValueError(f"{key} must be 0 or above")
            if lo > 0 and hi > 0 and lo > hi:
                raise ValueError(f"keel_lookahead_stage{i}_min ({lo}) must not be above keel_lookahead_stage{i}_max "
                                 f"({hi})")
        if self.keel_lookahead_holdout and not self.holds_out():
            raise ValueError("keel_lookahead_holdout follows the held-out photos' score: set holdout_images or "
                             "holdout_percent above 0")
        if self.keel_lookahead_step_up and self.keel_lookahead_holdout:
            raise ValueError("keel_lookahead_step_up steps the resolution up at each pull, which a lookahead on the "
                             "held-out photos (keel_lookahead_holdout) cannot run with: not together")
        staged = self.keel_lookahead_holdout or self.keel_lookahead_switch1
        if staged and self.race:
            raise ValueError("keel_lookahead_holdout and keel_lookahead_switch1 / 2 are not supported in a race "
                             "in this version")
        if self.keel_lookahead_switch1:
            if self.clean_share:
                raise ValueError("keel_lookahead_switch1 / 2 change the timestep sampling, which clean_share also "
                                 "moves: not together")
            if self.finetune:
                raise ValueError("keel_lookahead_switch1 / 2 are not supported with a full fine-tune: its resume does "
                                 "not keep the stage")

    def every_in_steps(self, key: str, steps_per_epoch: int) -> int:
        """The interval `key` (save_every / save_state_every / sample_every / probe_every) in steps: its value as it is
        when its own unit (EVERY_KEYS) is steps, that many epochs of steps_per_epoch steps (at least one) when it is
        epochs; 0 (off) stays 0."""
        n = int(getattr(self, key) or 0)
        if n <= 0 or getattr(self, EVERY_KEYS[key]) != "epochs":
            return n
        return max(1, n * max(1, int(steps_per_epoch)))

    def training_maps_steps(self, steps_per_epoch: int) -> int:
        """Steps between training-map captures: training_maps_every steps, or that many epochs when its unit is
        epochs; 0 (either unit) is one epoch."""
        spe = max(1, int(steps_per_epoch))
        n = int(self.training_maps_every or 0)
        if n <= 0:
            return spe
        return n * spe if self.training_maps_every_unit == "epochs" else n

    def every_text(self, key: str) -> str:
        """The interval `key` as words: "250 steps", "1 epoch"."""
        n = int(getattr(self, key) or 0)
        unit = getattr(self, EVERY_KEYS[key])
        return f"{n} {unit[:-1] if n == 1 else unit}"

    def sweep_every_epochs(self) -> int:
        return max(1, int(self.region_sweep_every))

    def region_sweep_steps(self, steps_per_epoch: int) -> int:
        """Steps between region sweeps: region_sweep_every epochs of steps_per_epoch steps, or that many steps when its
        unit is steps; 0 (a sweep for the held-out photos alone) is one epoch in either unit."""
        spe = max(1, int(steps_per_epoch))
        n = int(self.region_sweep_every or 0)
        if n > 0 and self.region_sweep_every_unit == "steps":
            return n
        return self.sweep_every_epochs() * spe

    def region_sweep_text(self) -> str:
        """How often the region sweeps run, as words: "2 epochs", "1 epoch", "300 steps"."""
        n = int(self.region_sweep_every or 0)
        if n > 0 and self.region_sweep_every_unit == "steps":
            return f"{n} step{'' if n == 1 else 's'}"
        n = self.sweep_every_epochs()
        return f"{n} epoch{'' if n == 1 else 's'}"

    def wants_region_watch(self) -> bool:
        """The region watch runs: asked for, or needed by region steering."""
        return bool(self.region_watch or self.region_steer)

    def region_steer_list(self) -> tuple[str, ...]:
        """region_steer_regions as names, in a fixed order. Raises ValueError on an unknown one or none at all."""
        names = [n.strip().lower() for n in str(self.region_steer_regions or "").split(",") if n.strip()]
        if not names or any(n not in ("background", "clothes") for n in names):
            raise ValueError(f"region_steer_regions must list background, clothes or both, got "
                             f"{self.region_steer_regions!r}")
        return tuple(n for n in ("background", "clothes") if n in names)

    def region_steer_settings(self) -> dict | None:
        """The region watch's steering settings, or None with steering off."""
        if not self.region_steer:
            return None
        return {"regions": self.region_steer_list(), "cap": self.region_steer_cap, "ahead": self.region_steer_ahead,
                "boost": self.region_steer_boost, "prior": self.region_steer_prior,
                "holdout": self.region_steer_holdout, "signal": self.region_steer_signal,
                "subject_ahead": self.region_steer_subject_ahead,
                "min": self.region_steer_min, "step": self.region_steer_step, "strength": self.region_steer_strength}

    def wants_person_masks(self) -> bool:
        """Person masks in the region maps: the region-weighted loss's person weight, attention localization's
        subject, body alignment, the face-and-body Keel's token gain (its body share)."""
        return bool(self.region_weights or self.attn_localize or self.body_align
                    or (effective_optimizer(self)[0] in KEEL_FB and self.keel_face_gain > 0
                        and self.keel_body_weight > 0))

    def resolved_cache_dir(self) -> Path:
        """The run's cache (text embeddings, face analysis, loss-watch exclusions): cache_dir, else the first
        dataset's .rulz_cache."""
        return Path(self.cache_dir) if self.cache_dir else Path(self.dataset_specs()[0].path) / ".rulz_cache"

    def dataset_cache_dir(self, path: str | Path) -> Path:
        """A dataset's own cache for its images' latents and region maps: cache_dir, else <dataset>/.rulz_cache, so a
        dataset's latents are reused whichever datasets it trains with."""
        return Path(self.cache_dir) if self.cache_dir else Path(path) / ".rulz_cache"

    def job_dir(self) -> Path:
        return Path(self.output_dir) / self.job_name

    def name_device(self) -> None:
        """A Training GPU left empty is the first GPU, as a run starts. The pages save it empty when the settings name
        a GPU this computer does not list (made on another computer, or on one without a GPU), and torch.device(None)
        ended the run with an error that named no setting. A race row's empty one is not given: the shared one stays."""
        if not str(self.device or "").strip():
            self.device = type(self).device
        if any(isinstance(r, dict) and "device" in r and not str(r["device"] or "").strip()
               for r in self.race_configs or []):
            self.race_configs = [{k: v for k, v in r.items() if k != "device" or str(v or "").strip()}
                                 if isinstance(r, dict) else r for r in self.race_configs]

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def numbers(cls, data: dict) -> dict:
        """`data` with the number options that arrived as text turned back into numbers. YAML reads `1e-4` and
        `1e-08` (an exponent without a decimal point) as text, in a hand-written file and in a config that was sent
        as JSON alike, and a text learning rate then fails in a comparison with a message that names no setting.
        Text that is no number is left for validate to refuse. The other way round too: a whole number written as
        2.0e+3 or 16.0 is an int option's int, and a bare number in a text option (lora_blocks: 5) is its text. The
        numbers in a list and the settings of a race row are read the same way. A setting with nothing after its colon
        (null) is not given: a number, a list or a quantization takes its default, a text is empty, and in a race row
        the shared setting stays (a switch left blank stays off, as null always was)."""
        kinds = {f.name: str(f.type) for f in dataclasses.fields(cls)}
        plain = cls() if any(v is None for v in data.values()) else None
        out = dict(data)
        for key, value in data.items():
            kind = kinds.get(key, "")
            if value is None and key == "device":  # (no GPU named: the pages write it so; name_device as a run starts)
                continue
            if value is None and kind.startswith(("int", "float", "list", "str")):
                out[key] = "" if kind == "str" and key not in QUANT_FIELDS else getattr(plain, key)
                continue
            if key == "sample_sigmas" and isinstance(value, (list, tuple)):  # (the forms edit it as one line of text)
                out[key] = _samplesigmas.text_of(value)
                continue
            if key == "race_configs" and isinstance(value, list):
                out[key] = [cls.numbers({k: v for k, v in r.items() if v is not None}) if isinstance(r, dict) else r
                            for r in value]
                continue
            if kind in ("list[str]", "list[float]", "list[int]") and isinstance(value, (str, int, float)):
                if not isinstance(value, bool):  # (face_refs: a.png, resolutions: 1)
                    out[key] = value = [value] if str(value).strip() else []
            if kind in ("list[float]", "list[int]") and isinstance(value, list):
                item = kind[5:-1]
                out[key] = [cls._number(v, item) if isinstance(v, (str, float)) else v for v in value]
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if kind == "str":
                    out[key] = str(value)
                elif kind == "int":
                    out[key] = cls._number(value, kind)
                continue
            if isinstance(value, str) and kinds.get(key) == "bool":  # a quoted 'false' is a true value otherwise
                word = value.strip().lower()
                if word in ("true", "yes", "on", "1"):
                    out[key] = True
                elif word in ("false", "no", "off", "0", ""):
                    out[key] = False
                continue
            if not isinstance(value, str) or kinds.get(key) not in ("float", "int"):
                continue
            out[key] = cls._number(value, kinds[key])
        return out

    @staticmethod
    def _number(value, kind: str):
        """`value` (text or a number) as a "float" or "int" option holds it; unchanged when it is no such number."""
        try:
            number = float(value)
            if kind == "int":
                return int(number) if number == int(number) else value
        except (ValueError, OverflowError):  # (int() of nan and inf)
            return value
        return number

    @staticmethod
    def upgrade(data: dict) -> dict:
        """`data` with the keys of an older version put into this one's: every_unit (until 4.145.0 one unit for the four
        intervals) becomes each interval's own unit, where the data does not give that one already; a removed optimizer
        (REMOVED_OPTIMIZERS: automagic4, keel, keel_fb until 4.159.0) becomes its replacement, and the settings only it
        read (REMOVED_KEYS) go. A copy when anything changes."""
        if not isinstance(data, dict):
            return data
        rows = data.get("race_configs")
        if isinstance(rows, list):  # a race row's settings are a config's own
            new = [TrainConfig.upgrade(r) for r in rows]
            if new != rows:
                data = {**data, "race_configs": new}
        opt = data.get("optimizer")
        renamed = isinstance(opt, str) and opt.strip().lower() in REMOVED_OPTIMIZERS
        if "every_unit" not in data and not renamed and not any(k in data for k in REMOVED_KEYS):
            return data
        out = dict(data)
        if "every_unit" in out:
            old = out.pop("every_unit")
            for unit in EVERY_KEYS.values():
                out.setdefault(unit, old if old is not None else "steps")
        if renamed:
            out["optimizer"] = REMOVED_OPTIMIZERS[opt.strip().lower()]
        for k in REMOVED_KEYS:
            out.pop(k, None)
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "TrainConfig":
        data = cls.upgrade(data)
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**cls.numbers(data))

    @classmethod
    def load(cls, path: str | Path) -> "TrainConfig":
        """A config file, in whatever an editor saved it as (read_config_text)."""
        return cls.from_dict(yaml.safe_load(read_config_text(path)) or {})

    @classmethod
    def load_report(cls, path: str | Path) -> tuple["TrainConfig", list[str], list[str]]:
        """Lenient load for configs saved by an older version.

        Returns (config, missing, unknown): `missing` are options added since the file was saved (they take their
        defaults), `unknown` are keys this version no longer has (ignored instead of refusing the file)."""
        return cls.parse_report(read_config_text(path), str(path))

    @classmethod
    def parse_report(cls, text: str, source: str = "This file") -> tuple["TrainConfig", list[str], list[str]]:
        """load_report for YAML text that is not a file on this computer (a config uploaded in the browser)."""
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{source} is not a RulZ AI Trainer config (expected a mapping of options)")
        data = cls.upgrade(data)
        known = [f.name for f in dataclasses.fields(cls)]
        unknown = sorted(k for k in data if k not in known)
        missing = [k for k in known if k not in data]
        return cls(**cls.numbers({k: v for k, v in data.items() if k in known})), missing, unknown

    @staticmethod
    def append_missing(path: str | Path, cfg: "TrainConfig", missing: list[str]) -> None:
        """Add the missing options (with their values in `cfg`) to the end of an existing config file.

        Appends instead of rewriting, so the file's own values, order and comments stay exactly as they were."""
        if not missing:
            return
        values = cfg.to_dict()
        block = yaml.safe_dump({k: values[k] for k in missing}, sort_keys=False, allow_unicode=True)
        raw = Path(path).read_bytes()
        text = decode_caption(raw)
        sep = "" if not text or text.endswith("\n") else "\n"
        added = f"{sep}# Options added in a newer RulZ AI Trainer version (defaults; edit as needed):\n{block}"
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            # UTF-16 or the ANSI code page (a hand-edited file): the whole text again in the file's own encoding
            # (appending UTF-8 would mix two encodings), or as UTF-8 when that encoding cannot write the new lines
            Path(path).write_bytes(encode_like(text + added, raw) or (text + added).encode("utf-8"))
            return
        with open(path, "ab") as f:  # UTF-8 (the usual case): appended, the file's own bytes untouched
            f.write(added.encode("utf-8"))

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_yaml())
