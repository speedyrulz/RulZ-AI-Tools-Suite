"""Checks before a run starts, shared by the WebUI and the vast.ai agent (scripts/vast/rulz_agent.py): what the run's
adapter holds in GPU memory (for the block swap plan), and whether its job name is free (one name, one run).

Memory: the plan (webui.block_swap_plan) adds a flat allowance for a step's memory to the frozen model's size. That
allowance was set with the default run in mind: a rank-16 LoRA on the family's default layers, AdamW (fp32 state) and
the weight average on. A bigger adapter holds more: Fizgig counted LoKr factor 8 on Krea 2 at about 200M parameters, ~3 GB
with optimizer state and its average, against ~0.5 GB for its rank-16 LoRA, and planning without it put a 16 GB card
past its memory. adapter_extra_gb() is the part beyond what the allowance already covers.

These are estimates from counting tensors, not measurements:
- The wrapped Linears' shapes come from the family's transformer class built with its default arguments (the
  reference checkpoint's config) on the meta device, so no weights are read or allocated, and the family's own
  Arch.lora_module_names picks the layers exactly as the trainer does. A checkpoint with another config than the
  reference one (none is known to be trained here) would be counted at the reference shapes.
- The adapter is fp32 (lora.LoRALinear): 4 bytes of weight and 4 of gradient per parameter, plus the optimizer's
  per-parameter state (OPTIMIZER_STATE_BYTES, read from each optimizer's code) and 4 for the weight average's fp32
  shadow on the same device (ema.LoraEMA) when lora_ema is on, unless the average is kept in system memory (the
  ema_on_cpu setting; ema.ema_placement is the rule the trainer uses too): then it leaves the count.
- Activations, the frozen weights and the DoRA norm's working memory are not counted here.
Anything that cannot be counted (an unknown family, a model class that fails to build) gives 0, so the plan stays as
it was.

Job names: two runs sharing a job name write into one folder, the later one's checkpoints, states, samples and probe
records mixed with (or written over) the earlier one's. A new run is refused a folder that already holds such output
(holds_output) and told the next free name (next_free_name); carrying the same run on from one of its own states is
not a new run (carries_on), and a folder whose run saved nothing (only its config, logs and step-0 pictures) is free."""
from __future__ import annotations

import dataclasses
import functools
import importlib
import os
import re
from pathlib import Path

from . import combined as CB
from . import nora


# what an edit run (a dataset with control_dir) sets for itself before it is checked: the likeness probes and
# everything that reads them are off (nothing scores how well an edit was learnt: the edit samples are judged by eye),
# as the wizard's style and object goals do (webui.NO_LIKENESS_OFF)
EDIT_PROBES_OFF = {"probe_every": 0, "probe_checks": [], "face_refs": [], "body_refs": [], "probe_face_prompt": "",
                   "probe_body_prompt": "", "likeness_best_min_kept": 0.0, "block_audit_every": 0,
                   "likeness_lr_control": False, "likeness_curriculum": False, "likeness_patience": 0,
                   "reward_probe_every": 0, "crop_augment": "none"}
EDIT_PROBES_NOTE = "Edit training: likeness probes are off; judge the samples"


def edit_run_settings(cfg) -> list[str]:
    """An edit run's own settings, set on cfg in place before check_edit_settings and validate; returns the log lines
    saying what was changed (nothing for a run without control_dir). Probes off (EDIT_PROBES_OFF); remote_render auto
    and parallel_jobs (both on by default) off, because the helper and the side GPUs render without the control
    pictures."""
    if not cfg.has_edit_data():
        return []
    for key, value in EDIT_PROBES_OFF.items():
        setattr(cfg, key, list(value) if isinstance(value, list) else value)
    notes = [EDIT_PROBES_NOTE]
    if cfg.remote_render != "off":
        cfg.remote_render = "off"
        notes.append("Edit training: remote_render is off (the render helper has no control pictures); samples "
                     "render here")
    if cfg.multi_gpu == "data_parallel" and cfg.parallel_jobs:
        cfg.parallel_jobs = False
        notes.append("Edit training: parallel_jobs is off (samples and caching on the first GPU only); the training "
                     "steps still use every GPU")
    return notes


def check_edit_settings(cfg) -> None:
    """Refuse auxiliary paths that do not carry edit references (after edit_run_settings)."""
    if not cfg.has_edit_data():
        return
    checks = (
        (cfg.race or cfg.race_follow or bool(cfg.race_configs), "race / relay / race_configs"),
        (cfg.finetune, "finetune"),
        (cfg.id_loss_weight > 0, "id_loss_weight"),
        (cfg.region_weights or bool(cfg.region_class_weights) or cfg.region_steer or cfg.element_boost,
         "region-weighted loss / element boost"),
        (cfg.wants_region_sweep(), "region_sweep_every / holdout_images / holdout_percent"),
        (cfg.training_maps, "training_maps"),
        (cfg.isolation, "isolation (LoRA Isolation / DOP)"),
        (cfg.train_frames > 1, "train_frames"),
        (cfg.sample_async, "sample_async"),
        (cfg.attn_localize, "attn_localize"),
        (cfg.probe_async, "probe_async"),
        (cfg.remote_render != "off", "remote_render"),
        (cfg.reward_steps > 0, "reward_steps"),
        (cfg.selftrain, "selftrain"),
        (cfg.resolution_step_up, "resolution_step_up (requires likeness probes)"),
    )
    for enabled, setting in checks:
        if enabled:
            raise ValueError(f"Edit training does not support {setting}")


# Wan 2.2 A14B (the expert pair, wan22/pair.py): what the run switches off for itself (settings on by default that read
# one model), and what it refuses. capabilities.py holds the same family's table for the WebUI and validate(); these
# are checked again once the model's family is known for sure (a single file names its own), and cover the paths
# that table leaves open.
EXPERT_PAIR_OFF = {"lora_ema": 0.0, "remote_render": "off"}
EXPERT_PAIR_OFF_NOTES = {
    "lora_ema": "Wan 2.2 A14B: the weight average (lora_ema) is off; saves, samples and probes use the trained weights",
    "remote_render": "Wan 2.2 A14B: remote_render is off (the render helper loads one model); samples and probes "
                     "render here"}


def is_expert_pair(cfg, arch=None) -> bool:
    """Does this run train Wan 2.2 A14B's expert pair (the detected arch's expert_pair; before detection the family
    the config names)?"""
    if arch is not None:
        return bool(getattr(arch, "expert_pair", False))
    try:
        from .config import WAN22_14B_FAMILIES

        return cfg.family() in WAN22_14B_FAMILIES
    except Exception:  # noqa: BLE001  (an older config module, a family that cannot be guessed)
        return False


def expert_pair_settings(cfg, arch=None) -> list[str]:
    """Wan 2.2 A14B's own settings, set on cfg in place (EXPERT_PAIR_OFF: the weight average and the render helper,
    both on by default), then the refusals (check_expert_pair_settings). Returns the log lines saying what changed;
    nothing for another family."""
    if not is_expert_pair(cfg, arch):
        return []
    notes = []
    for key, value in EXPERT_PAIR_OFF.items():
        if getattr(cfg, key, value) != value:
            setattr(cfg, key, value)
            notes.append(EXPERT_PAIR_OFF_NOTES[key])
    check_expert_pair_settings(cfg)
    return notes


def check_expert_pair_settings(cfg) -> None:
    """Refuse what the expert pair cannot do in this version: features that index one model's blocks, draw noise
    levels of their own (which could fall in the idle expert's range), or read a LoRA as one file."""
    g = lambda key, default=None: getattr(cfg, key, default)  # noqa: E731
    checks = (
        (int(g("block_swap", 0) or 0) > 0, "block_swap (the experts themselves swap through the GPU)"),
        (g("compile_model", "auto") is True or str(g("compile_model", "")).lower() == "true",
         "compile_model (the experts alternate; set it to auto or false)"),
        (int(g("checkpoint_keep_blocks", -1)) > 0, "checkpoint_keep_blocks above 0 (no blocks keep activations here)"),
        (g("multi_gpu", "off") != "off", "multi_gpu (data parallel and the model split read one model)"),
        (bool(g("finetune", False)), "finetune"),
        (bool(g("race", False)) or bool(g("race_follow", False)) or bool(g("race_configs", None)), "races"),
        (any(bool(g(k, False)) for k in ("probe_async", "sample_async", "maps_async", "sweep_async")),
         "probe_async / sample_async / maps_async / sweep_async (a second GPU would need its own pair)"),
        (bool(g("sample_model_path", "")), "sample_model_path (the pair samples itself; the Lightning pair is "
                                           "turbo_lora / turbo_lora_2)"),
        (int(g("block_audit_every", 0) or 0) > 0, "block_audit_every (it switches one model's blocks off)"),
        (bool(g("isolation", False)), "isolation (LoRA Isolation's trigger-free pass draws noise levels of its own)"),
        (bool(g("selftrain", False)), "selftrain"),
        (int(g("reward_steps", 0) or 0) > 0, "reward_steps"),
        (bool(g("soup_files", None)), "soup_files (a seed soup reads each LoRA as one file)"),
        (bool(g("noise_files", None)), "noise_files (the probe noise check reads each LoRA as one file)"),
        (bool(g("activation_offload", False)), "activation_offload"),
    )
    refused = [setting for on, setting in checks if on]
    if refused:
        raise ValueError("Wan 2.2 A14B (two experts) does not support " + "; ".join(refused))


# Klein 4B is the 9B's class at its own size (3072 wide, 24 heads, 5 double + 20 single blocks, 7680 text features)
KLEIN_4B_CONFIG = dict(context_in_dim=7680, hidden_size=3072, num_heads=24, depth=5, depth_single_blocks=20)
# Ostris MGIT's preview: 36 Qwen3 blocks (4096 wide, 32 query and 8 key/value heads of 128, feed-forward 12288). Its code
# layers only matter to the constructor: 64000 codes as digits of 8, 8, 8, 5, 5, 5 (their sum plus "hidden" is the 40
# features of a code, 32 codes per image token), read from the checkpoint's header; the LoRA targets are the blocks'.
MGIT_CONFIG = dict(dim=4096, n_layers=36, n_heads=32, n_kv_heads=8, head_dim=128, hidden_dim=12288, token_features=1280,
                   state_features=32768, state_dim=1024, codebook_size=64000, code_levels=(8, 8, 8, 5, 5, 5), code_groups=8)
# LTX-2.5 is the same blocks with a bias-free video feed-forward (and the keyframe embedding, which holds no Linear)
LTX25_CONFIG = dict(ff_bias=False, use_keyframes_abs_pos_embedding=True, perturbed_attn=True)
# each Wan 2.2 A14B expert: 40 blocks, 40 heads x 128 (5120 wide), feed-forward 13824, 16 latent channels
WAN14_CONFIG = dict(in_channels=16, out_channels=16, num_attention_heads=40, attention_head_dim=128, num_layers=40,
                    ffn_dim=13824)


# where only a file of this PC can be read (scripts/vast/rulz_plan.py has the same line for the Fleet, Colab and
# workflows)
DRIVE_LORA_LINE = "This LoRA is in Google Drive. Use Send to vast.ai, or download it to this PC first."


def first_checks(cfg, say=None, wait=None) -> list[str]:
    """The trainer's first checks before it reads any model (Trainer._run, after a model link's download): an edit
    run's settings and refusals, Wan 2.2 A14B's settings and refusals, TrainConfig.validate(), then the settings that
    would fail only after the start (latechecks), in that order. Changes cfg in place as the trainer's own run needs
    (edit_run_settings, expert_pair_settings, validate): a caller that only asks (the new UI's blocking) gives it a
    copy. Raises what the checks raise, unwrapped. Returns the notes on what was changed; say(note) is called with
    each as it comes (the trainer logs them). wait: how long latechecks may wait for a model layout it builds (None:
    until done, as the trainer does; seconds, or False for not at all: what is not built yet refuses nothing).
    A LoRA in Google Drive (drivelib.parse_lora) is refused here, not in validate(): a send plans the same config."""
    from .drivelib import parse_lora

    if parse_lora(cfg.resume_from):
        raise ValueError(DRIVE_LORA_LINE)
    notes: list[str] = []
    for note in edit_run_settings(cfg):  # an edit run: probes, remote render and side-GPU jobs off (said once)
        notes.append(note)
        if say is not None:
            say(note)
    check_edit_settings(cfg)
    for note in expert_pair_settings(cfg):  # Wan 2.2 A14B: the weight average and the render helper off
        notes.append(note)
        if say is not None:
            say(note)
    cfg.validate()
    from . import latechecks

    latechecks.check(cfg, wait)
    return notes


def expert_count(family: str, experts: str = "both") -> int:
    """Adapters a run holds: two for Wan 2.2 A14B training both experts (wan_experts both), else one."""
    return 2 if family in ("wan22_14b", "wan22_14b_i2v") and str(experts or "both") == "both" else 1
# The transformer class of each family: (module under rulztrainer, class[, constructor arguments]). The H3 image variants train the same
# transformer blocks as MiniMax H3 (their differences are the audio stream and the AdaLN tables, which hold no LoRA).
FAMILY_MODEL = {"moss_image": ("moss", "MOSSImageTransformer"), "fibo2": ("fibo", "FiboTransformer"),
                "krea2": ("krea2", "Krea2Transformer"), "qwen_image21": ("qwen21", "QwenImage21Transformer"),
                "flux3_klein": ("flux3", "Flux3KleinTransformer"), "flux2_klein": ("flux2", "Flux2KleinTransformer"),
                "flux2_klein4b": ("flux2", "Flux2KleinTransformer", KLEIN_4B_CONFIG),
                "ideogram4": ("ideogram4", "Ideogram4Transformer"),
                "ideogram46": ("ideogram4", "Ideogram4Transformer", {"ref_in_channels": 512}),  # (+ the reference path)
                "minimax_h3": ("h3", "MiniMaxH3Transformer"),
                "p_h3_image": ("h3", "MiniMaxH3Transformer"), "minimax_h3_image": ("h3", "MiniMaxH3Transformer"),
                "pan2": ("pan2", "PAN2Transformer"), "sdxl": ("sdxl", "SdxlUNet"),
                "zimage": ("zimage", "ZImageTransformer"), "wan22_5b": ("wan22", "Wan22Transformer"),
                "anima": ("anima", "AnimaTransformer"),  # (the 28-block model; the 2.9B's 40 blocks count as 28: the flat allowance)
                "ostris_mgit": ("mgit", "MGITTransformer", MGIT_CONFIG),  # (the preview's own sizes: its 36 blocks)
                "ltx2": ("ltx2", "LtxTransformer"),
                "ltx25": ("ltx2", "LtxTransformer", LTX25_CONFIG),
                # Wan 2.2 A14B: one expert's class (an adapter per trained expert: expert_count)
                "wan22_14b": ("wan22", "Wan22Transformer", WAN14_CONFIG),
                "wan22_14b_i2v": ("wan22", "Wan22Transformer", {**WAN14_CONFIG, "in_channels": 36})}

# Optimizer state per trainable fp32 parameter, in bytes, from the buffers each one keeps (trainer.build_optimizer):
#   adamw      torch AdamW: exp_avg + exp_avg_sq in fp32                                                    8
#   adamw8bit  bitsandbytes AdamW8bit: two 8-bit moments (its block scales, a few % more, are left out)     2
#   adafactor  transformers Adafactor without beta1: factored row + column second moments for a matrix,
#              a vanishing share of its elements                                                            0
#   automagic3 / keel3 / keel3_fb: the sign history, polarity_history bits per element
#              (H / 8 bytes), plus factored row / column moments                                     history / 8
#   automagic5 / keel5 / keel5_fb: the recent moves, int8 per element (a bf16 weight adds its int8 rounding
#              remainder, not saved), plus factored row / column moments and two direction vectors          1
#   any Keel with keel_lookahead: plus an fp32 anchor copy of the weights                                  +4
#   hull       fp32 momentum "m" per element (per-channel "v" left out)                                     4
#   muon / normuon: fp32 momentum buffer (normuon's per-row second moment left out)                         4
#   came       fp32 first moment per element (the factored row / column statistics, a vanishing share, left out) 4
#   prodigyplus Schedule-Free's fp32 z per element, a factored second moment (row / column, a vanishing share) and
#              Prodigy's bf16 start point and running sum on every 11th element (2 x 2 / 11)                    4.4
OPTIMIZER_STATE_BYTES = {"adamw": 8.0, "adamw8bit": 2.0, "adafactor": 0.0, "hull": 4.0, "muon": 4.0, "normuon": 4.0,
                         "came": 4.0, "prodigyplus": 4.4}
_AUTOMAGIC = ("automagic3", "keel3", "keel3_fb")  # the sign history's size follows polarity_history
_AUTOMAGIC5 = ("automagic5", "keel5", "keel5_fb")
_KEEL = ("keel5", "keel5_fb", "keel3", "keel3_fb")
WEIGHT_BYTES, GRAD_BYTES, EMA_BYTES = 4.0, 4.0, 4.0  # fp32 adapter weight, its gradient, the average's fp32 shadow

# The run the flat step allowance (webui.STEP_HEADROOM_GB) was set for: TrainConfig's defaults
BASE_RANK, BASE_OPTIMIZER, BASE_EMA = 16, "adamw", True


def optimizer_state_bytes(optimizer: str, polarity_history: int = 8, lookahead: bool = False) -> float:
    """Bytes of optimizer state per trainable parameter (OPTIMIZER_STATE_BYTES; unknown names count as AdamW's 8)."""
    name = str(optimizer or "adamw").lower()
    if name in _AUTOMAGIC or name in _AUTOMAGIC5:
        state = 1.0 if name in _AUTOMAGIC5 else max(1, int(polarity_history or 8)) / 8.0
        return state + (4.0 if lookahead and name in _KEEL else 0.0)
    return OPTIMIZER_STATE_BYTES.get(name, 8.0)


def bytes_per_param(optimizer: str, ema: bool, polarity_history: int = 8, lookahead: bool = False) -> float:
    """Bytes the whole run holds per trainable parameter: weight + gradient + optimizer state (+ the average)."""
    return WEIGHT_BYTES + GRAD_BYTES + optimizer_state_bytes(optimizer, polarity_history, lookahead) + \
        (EMA_BYTES if ema else 0.0)


def adapter_params(shapes, kind: str = "lora", rank: int = 16, factor: int = 8, block: int = 32,
                   dora: bool = False, stages: int = 2, psoft_scales: bool = True) -> int:
    """Trainable parameters of an adapter over Linears of (out, in) shapes, as lora.LoRALinear.adapter_shapes builds
    them: LoRA rank * (in + out); LoKr the two Kronecker factors a*b + c*d (a, b the largest divisors of out / in up
    to the factor); OFT out * block size (the block size the largest divisor of out up to `block`); OFT + LoRA that
    plus the LoRA's rank * (in + out); the other combined kinds the sum of their parts (OFT + LoKr, LoRA + LoKr, OFT + LoRA
    + LoKr: each part counted as its plain kind is, a part the kind lacks not at all); BOFT m * out * b
    per layer (m stages and block size b as boft.boft_shape gives them for that layer: m * n * b * b); LoHa two LoRA
    pairs, 2 * rank * (in + out); GLoRA rank * 2 * in + rank * (in + out); PSOFT r * r (the rotation) + 2 r (the
    magnitude vectors, with psoft_scales) at r = the rank clamped to the layer's smaller side; HRA in * rank (its
    Householder vectors); DoRA adds a magnitude per input on LoRA, LoKr, LoHa and GLoRA."""
    from .boft import boft_shape
    from .lora import factorization

    total = 0
    for out_f, in_f in shapes:
        if kind == "lokr":
            a, c = factorization(out_f, factor)
            b, d = factorization(in_f, factor)
            total += a * b + c * d
        elif kind == "oft":
            size, _ = factorization(out_f, block)
            total += out_f * size
        elif kind == "boft":
            try:
                m, _n, size = boft_shape(out_f, block, stages)
            except ValueError:  # an odd output size: the run refuses the layer when it injects; no count for it here
                continue
            total += m * out_f * size
        elif CB.is_combined(kind):  # each part's tensors: the rotation's blocks, the LoRA pair, the Kronecker factors
            if CB.has_part(kind, "oft"):
                size, _ = factorization(out_f, block)
                total += out_f * size
            if CB.has_part(kind, "lora"):
                total += int(rank) * (in_f + out_f)
            if CB.has_part(kind, "lokr"):
                a, c = factorization(out_f, factor)
                b, d = factorization(in_f, factor)
                total += a * b + c * d
        elif kind == "loha":
            total += 2 * int(rank) * (in_f + out_f)
        elif kind == "glora":
            total += int(rank) * 2 * in_f + int(rank) * (in_f + out_f)
        elif kind == "delora":  # A [r, in], B [out, r] and lambda
            total += int(rank) * (in_f + out_f) + 1
        elif kind == "psoft":
            r = psoft_rank(rank, in_f, out_f)
            total += r * r + (2 * r if psoft_scales else 0)
        elif kind == "hra":
            total += in_f * int(rank)
        elif kind == "lora":
            total += int(rank) * (in_f + out_f)
        else:
            raise ValueError(f"unknown network_type {kind!r}")
        if dora and kind not in ("oft", "boft", "hra") + CB.COMBINED_KINDS:
            total += in_f
    return total


PSOFT_BASIS_BYTES = 4.0  # psoft.set_basis keeps the frozen basis in fp32


def psoft_rank(rank: int, in_f: int, out_f: int) -> int:
    """The rank a PSOFT layer gets (psoft.clamp_rank, without importing torch here)."""
    return max(1, min(int(rank), int(in_f), int(out_f)))


def psoft_basis_gb(shapes, rank: int) -> float:
    """GB of PSOFT's frozen SVD basis, A [r, in] and B [out, r] per layer in fp32, on the adapter's device. It has no
    gradient and no optimizer state, so adapter_params does not count it."""
    return sum(psoft_rank(rank, i, o) * (i + o) for o, i in shapes) * PSOFT_BASIS_BYTES / 1e9


@functools.lru_cache(maxsize=64)
def target_shapes(family: str, targets: tuple[str, ...], blocks_spec: str = "",
                  text_embedder: bool = False) -> tuple[tuple[int, int], ...]:
    """(out, in) of every Linear the trainer would wrap for these targets / lora_blocks, from the family's model
    class built on the meta device (no weights); () when it cannot be built."""
    try:
        import torch

        from .archs import _ARCHS
        from .lora import parse_blocks

        module, cls, *kwargs = FAMILY_MODEL[family]
        model_cls = getattr(importlib.import_module(f".{module}.model", __package__), cls)
        with torch.device("meta"):
            model = model_cls(**(kwargs[0] if kwargs else {}))
        arch = _ARCHS[family]()
        blocks = parse_blocks(blocks_spec, len(model.layers))
        names = arch.lora_module_names(model, list(targets), blocks, text_embedder)
        mods = dict(model.named_modules())
        return tuple((int(mods[n].out_features), int(mods[n].in_features)) for n in names)
    except Exception:  # an unknown family, a class that needs arguments: no estimate
        return ()


def adapter_gb(cfg, overrides: dict | None = None) -> float:
    """GB the run's adapter holds on the GPU (weights, gradients, optimizer state, the average); 0 when unknown or for
    a fine-tune (no adapter). overrides: TrainConfig fields to read instead of cfg's (the wizard's picks). A race
    counts its largest configuration: one configuration is on the GPU at a time (race.py parks the others on the
    CPU), and a row may change the adapter, its size and the optimizer; a row's own value beats an override."""
    o = overrides or {}
    if o.get("race", getattr(cfg, "race", False)) and getattr(cfg, "race_configs", None):
        try:
            from . import race

            rows = race.variant_configs(cfg)
        except Exception:  # rows the race itself will refuse: count the form's adapter
            rows = []
        if rows:
            return max(_adapter_gb(row_cfg, {k: v for k, v in o.items() if k not in over}, race=True)
                       for _, row_cfg, over in rows)
    return _adapter_gb(cfg, o)


def _adapter_gb(cfg, o: dict, race: bool = False) -> float:
    """adapter_gb for one configuration (race: one of a race's, whose average the trainer keeps on the card)."""

    def get(key, default=None):
        return o[key] if key in o else getattr(cfg, key, default)

    if get("finetune", False):
        return 0.0
    try:
        from .config import ARCH_DEFAULT_TARGETS

        fam = cfg.arch_name()
        targets = tuple(get("lora_targets") or ARCH_DEFAULT_TARGETS[fam])
    except Exception:
        return 0.0
    shapes = target_shapes(fam, targets, str(get("lora_blocks", "") or ""), bool(get("train_text_embedder", False)))
    if not shapes:
        return 0.0
    kind = str(get("network_type", "lora") or "lora")
    n = adapter_params(shapes, kind, int(get("lora_rank", 16) or 16), int(get("lokr_factor", 8) or 8),
                       int(get("oft_block_size", 32) or 32), bool(get("dora", False)),
                       int(get("boft_stages", 2) or 2), bool(get("psoft_scales", True)))
    experts = expert_count(fam, get("wan_experts", "both"))
    n *= experts  # (both experts' adapters stay on the GPU)
    opt = str(get("optimizer", "adamw") or "adamw").lower()
    if (get("isolation", False) and float(get("dop_weight", 0) or 0) > 0 and opt in _AUTOMAGIC
            and not get("isolation_keep_optimizer", False)):
        opt = "adamw"  # (config.effective_optimizer: isolation trains an Automagic pick with AdamW)
    ema = float(get("lora_ema", 0) or 0) > 0
    if ema and not race:  # (a race's averages stay on the card: trainer._make_ema allow_cpu=False)
        from .ema import ema_placement

        # The plan is for a CUDA card. It applies the 256 MiB rule only, not the trainer's 32 MiB one for runs that
        # swap blocks: the plan that chooses block_swap counts with it still 0, and a run recorded with swapping
        # (measured.py compares adapter sizes) must count like the form it is compared with. So a swapping run's
        # average may sit in system memory where the plan counted it on the card: the plan only overstates.
        on_cpu, _ = ema_placement(str(get("ema_on_cpu", "auto") or "auto"), n * EMA_BYTES, swaps_blocks=False,
                                  cuda=True)
        ema = not on_cpu
    per = bytes_per_param(opt, ema, int(get("automagic_polarity_history", 8) or 8),
                          bool(get("keel_lookahead", False)))
    basis = psoft_basis_gb(shapes, int(get("lora_rank", 16) or 16)) * experts if kind == "psoft" else 0.0
    return n * per / 1e9 + basis


def base_adapter_gb(family: str) -> float:
    """GB the default run's adapter holds on this family (what the flat allowance already covers); 0 when unknown."""
    try:
        from .config import ARCH_DEFAULT_TARGETS

        shapes = target_shapes(family, tuple(ARCH_DEFAULT_TARGETS[family]))
    except Exception:
        return 0.0
    return (adapter_params(shapes, "lora", BASE_RANK) * expert_count(family)
            * bytes_per_param(BASE_OPTIMIZER, BASE_EMA) / 1e9)


def thinning_extra_gb(cfg, platform: str | None = None) -> float:
    """GB the memory plan counts on top for background_kept (thinning.py) on Windows: a token count that changes every
    step leaves spare memory in the allocator (Fizgig's quant.thinning_extra_gb, measured up to 1 GB on Krea 2). 0
    with all, or on another platform. platform: sys.platform when None (the plan is for this PC's GPUs)."""
    import sys

    value = cfg.get("background_kept", "all") if isinstance(cfg, dict) else getattr(cfg, "background_kept", "all")
    if str(value or "all") == "all":
        return 0.0
    return 1.0 if (platform or sys.platform) == "win32" else 0.0


def adapter_extra_gb(cfg, overrides: dict | None = None) -> float:
    """GB this run's adapter holds beyond what the default run's does (never below 0); 0 when it cannot be counted."""
    try:
        run = adapter_gb(cfg, overrides)
        if run <= 0:
            return 0.0
        return max(0.0, run - base_adapter_gb(cfg.arch_name()))
    except Exception:
        return 0.0


# ---------------------------------------------------------------- one name, one run

# What a run writes that a later run in the same folder would mix with or write over (trainer.py): its LoRA files
# (checkpoints, final, best, race and soup files, fine-tune deltas: *.safetensors at the top), its training states
# (state_XXXXXX folders), and its sample, probe and training-map pictures. Everything else (the config, train.log,
# console.log, status.json, a STOP file, per-image loss logs, the probes' records) is what a run that never got
# anywhere leaves behind, and the next run writes it afresh or adds to it. So are the pictures of step 0 (BASELINE in
# their names): the sample and the likeness probe a run makes before its first training step (sample_before_training,
# probe_at_start, both on by default). A run stopped in its first minutes to fix a setting has those and nothing
# else; the next run under the name writes the same files again, and likeness_export keeps the later of two step-0
# records.
PICTURE_DIRS = ("samples", "probes", "training_maps")
PICTURE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm")
BASELINE = "step000000"


def check_state_paths(cfg, must_exist: bool = True) -> None:
    """Reject misplaced or incomplete training states before a run is started. must_exist=False (validate(): a queued
    run may resume from a state a run ahead of it writes) lets a resume folder that does not exist yet pass."""
    def is_state(path):
        return path.is_dir() and (path / "train_state.pt").is_file() and (path / "lora.safetensors").is_file()

    output = cfg.job_dir()
    if is_state(output):
        raise ValueError(f"Output folder {output} is a saved training state; put that folder in resume_state and "
                         "choose an output directory and job name for the run's parent folder.")
    if not cfg.resume_state:
        return
    state = Path(cfg.resume_state)
    if not must_exist and not state.exists():
        return
    if state.is_file():
        state = state.parent
    if is_state(state):
        if (getattr(cfg, "network_type", "") == "delora"
                and not (state / "adapter_native.safetensors").is_file()):  # (a DeLoRA run's own tensors)
            raise ValueError(f"Resume folder {state} has no adapter_native.safetensors: a DeLoRA run resumes from the "
                             "state folder's native file (copy the whole folder), not from lora.safetensors, which "
                             "holds only the converted change.")
        if getattr(cfg, "network_type", "") == "psoft" and not (state / "adapter_native.safetensors").is_file():
            raise ValueError(f"Resume folder {state} was not saved by a PSOFT run (it has no adapter_native.safetensors): "
                             "PSOFT continues only from a state folder that holds its rotation and basis")
        if getattr(cfg, "network_type", "") == "hra" and not (state / "adapter_native.safetensors").is_file():
            raise ValueError(f"Resume folder {state} has no adapter_native.safetensors: an HRA run resumes from the "
                             "state folder's native file (copy the whole folder), not from lora.safetensors, which "
                             "holds only the converted change.")
        if nora.wants_nora(cfg) and not (state / nora.NATIVE_FILE).is_file():
            raise ValueError(f"Resume folder {state} has no {nora.NATIVE_FILE}: a NoRA run resumes from the state "
                             "folder's native file (copy the whole folder of a NoRA run), not from lora.safetensors, "
                             "which holds only the normalised lora_down.")
        return
    children = [p for p in state.glob("state_*") if is_state(p)] if state.is_dir() else []
    if children:
        newest = max(children, key=lambda p: p.name)  # state_<step, 6 digits>: the highest step
        raise ValueError(f"Resume folder {state} contains saved states; select the newest state folder: {newest}")
    raise ValueError(f"Resume folder {state} is not a saved training state (needs train_state.pt and lora.safetensors).")


# What a resume must share with the state it continues. oom_recovery.plan changes only gradient_checkpointing,
# checkpoint_keep_blocks, nvfp4_backward_cache, activation_offload, block_swap and resume_state, and none of those are
# here: a recovery restart still resumes.
_RESUME_REFUSE = (
    ("arch", "model"),
    ("network_type", "network type"),
    ("lora_rank", "rank"),
    ("lokr_factor", "LoKr factor"),
    ("oft_block_size", "OFT block size"),
    ("boft_stages", "BOFT stages"),
    ("dora", "DoRA"),
    ("targets", "target groups"),
)
# PSOFT's settings a state must share when the run is PSOFT (only then compared: other runs do not read them). Its SVD
# settings may differ: a resumed run uses the state's own basis (psoft.load_native keeps the state's SVD settings)
_RESUME_PSOFT = (("psoft_scales", "PSOFT magnitude vectors"), ("psoft_orthogonal", "PSOFT orthogonal"))
# A different file or quantization is a warning: a run trained int8 on an instance may continue here on nvfp4.
_RESUME_QUANT = (
    ("transformer_quant", "quantization"),
    ("model_file_quant", "model file quantization"),
    ("text_encoder_quant", "text encoder quantization"),
    ("text_encoder_file_quant", "text encoder file quantization"),
)
# Keys that mean the state actually recorded what it trained. A state with none of them is not checked.
_RESUME_RECORDED = tuple(dict.fromkeys(
    [name for name, _ in _RESUME_REFUSE if name not in ("arch", "targets")]
    + [name for name, _ in _RESUME_QUANT]
    + ["model_arch", "lora_targets", "transformer_file", "model_path", "model_source"]))


def _resume_config(obj):
    """A TrainConfig from a saved or current config (a TrainConfig, or a dict of the keys this version knows)."""
    from .config import TrainConfig

    if isinstance(obj, TrainConfig):
        return obj
    if not isinstance(obj, dict):
        return None
    known = {f.name for f in dataclasses.fields(TrainConfig)}
    data = {k: v for k, v in obj.items() if k in known}
    return TrainConfig(**TrainConfig.numbers(data))


def _transformer_ref(cfg) -> str:
    """The transformer this config names: the file when it trains from files and one is set, else model_path."""
    if str(cfg.model_source or "") == "files" and str(cfg.transformer_file or "").strip():
        return str(cfg.transformer_file).strip()
    return str(cfg.model_path or "").strip()


def _same_path(a: str, b: str) -> bool:
    if a == b:
        return True
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


def _file_size(path: str):
    try:
        file = Path(path)
        if file.is_file():
            return file.stat().st_size
    except OSError:
        return None
    return None


def _expert_ref(cfg, field: str, folder: str) -> str:
    """Which Wan 2.2 A14B expert a config trains, by name: its single file's name (transformer_file: high,
    transformer_file_2: low) when the run trains from files and it is set, else <model folder or repo name>/transformer
    or /transformer_2. Names, not paths: the same files on an instance and on this PC are one expert."""
    value = str(getattr(cfg, field, "") or "").strip()
    if str(cfg.model_source or "") == "files":  # ("" when it is left to the download: not known before it runs)
        return os.path.normcase(os.path.basename(value.replace("\\", "/").rstrip("/"))) if value else ""
    model = str(cfg.model_path or "").strip().replace("\\", "/").rstrip("/")
    return f"{os.path.normcase(model.rsplit('/', 1)[-1])}/{folder}" if model else ""


def _expert_pair_identity(saved_cfg, current_cfg) -> list[str]:
    """Wan 2.2 A14B's refusals: another wan_experts, or another source for either expert (by file name: the same file
    at another path, a state brought from an instance, passes)."""
    families = ("wan22_14b", "wan22_14b_i2v")
    try:
        if saved_cfg.arch_name() not in families and current_cfg.arch_name() not in families:
            return []
    except Exception:  # noqa: BLE001
        return []
    out = []
    old_e, new_e = str(getattr(saved_cfg, "wan_experts", "both")), str(getattr(current_cfg, "wan_experts", "both"))
    if old_e != new_e:
        out.append(f"the state trained wan_experts {old_e}, this run trains {new_e}")
    old_every = int(getattr(saved_cfg, "expert_switch_every", 10) or 10)
    new_every = int(getattr(current_cfg, "expert_switch_every", 10) or 10)
    if old_e == new_e == "both" and old_every != new_every:
        out.append(f"the state switched experts every {old_every} steps, this run every {new_every}")
    for field, folder, label in (("transformer_file", "transformer", "high-noise"),
                                 ("transformer_file_2", "transformer_2", "low-noise")):
        old, new = _expert_ref(saved_cfg, field, folder), _expert_ref(current_cfg, field, folder)
        if old and new and old != new:
            out.append(f"the state's {label} expert is {old}, this run's is {new}")
    return out


EXPERT_FIELDS = (("high", "transformer_file", "transformer"), ("low", "transformer_file_2", "transformer_2"))


FINGERPRINT_EDGE = 8 * 2**20  # bytes of a weight file's data section read from each end
_FINGERPRINTS: dict = {}  # (resolved path, size, mtime_ns) -> that file's digest: read once per run


def _file_digest(path: Path) -> bytes:
    """One weight file's part of a fingerprint: its size, its safetensors header (8-byte length + JSON: every tensor's
    name, dtype, shape and offsets) and the first and last FINGERPRINT_EDGE bytes of its data section (the whole data
    when it is shorter). A file that is no safetensors is read the same way from its start."""
    import hashlib

    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key in _FINGERPRINTS:
        return _FINGERPRINTS[key]
    h = hashlib.sha256(str(st.st_size).encode())
    with open(path, "rb") as f:
        raw = f.read(8)
        n = int.from_bytes(raw, "little") if len(raw) == 8 else -1
        start = 8 + n if 0 <= n and 8 + n <= st.st_size else 0
        f.seek(0)
        h.update(f.read(start))  # the header
        data = st.st_size - start
        if data <= 2 * FINGERPRINT_EDGE:
            h.update(f.read(data))
        else:
            h.update(f.read(FINGERPRINT_EDGE))
            f.seek(st.st_size - FINGERPRINT_EDGE)
            h.update(f.read(FINGERPRINT_EDGE))
    digest = h.digest()
    _FINGERPRINTS[key] = digest
    return digest


def source_fingerprint(path) -> str | None:
    """A content fingerprint of an expert's weights, the same on any machine for the same files: sha256 over each
    weight file's _file_digest, the files in sorted relative-name order (a single file, or a diffusers folder's
    *.safetensors shards). None when there is nothing to read. Names and paths are not part of it: every diffusers
    high expert is called transformer/, and a file may be renamed or moved."""
    import hashlib

    path = Path(path)
    try:
        if path.is_file():
            files = [path]
        elif path.is_dir():
            files = sorted(path.rglob("*.safetensors"), key=lambda f: f.relative_to(path).as_posix())
        else:
            return None
        if not files:
            return None
        h = hashlib.sha256()
        for f in files:
            h.update(_file_digest(f))
        return h.hexdigest()
    except OSError:
        return None


def expert_sources(cfg, model_dir=None) -> dict:
    """Where each Wan 2.2 A14B expert of a resolved config comes from and what it holds: {"high": {"path",
    "fingerprint"}, "low": ...}: the single file (transformer_file / transformer_file_2) when the run trains from
    files and it is set, else the model folder's transformer/ or transformer_2/. "" / None when not known. Written into
    a training state (its "experts") and compared by expert_source_problems on resume (by fingerprint; the path is
    for the message)."""
    out = {}
    for expert, field, folder in EXPERT_FIELDS:
        value = str(getattr(cfg, field, "") or "").strip()
        if str(getattr(cfg, "model_source", "") or "") == "files" and value:
            path = Path(value)
        elif model_dir:
            path = Path(model_dir) / folder
        else:
            path = None
        if path is None:
            out[expert] = {"path": "", "fingerprint": None}
            continue
        try:
            shown = str(path.resolve())
        except OSError:
            shown = str(path)
        out[expert] = {"path": shown, "fingerprint": source_fingerprint(path)}
    return out


def expert_source_problems(saved: dict | None, current: dict, experts=("high", "low")) -> list[str]:
    """Refusals for resuming an expert pair on other base weights: per expert the state's fingerprint and this run's
    (source_fingerprint) must both be known and equal; paths and names are not compared (they only name the files in
    the message). Never turned into a warning (resume_force): a LoRA on another expert's weights is wrong, not risky."""
    out = []
    saved = saved or {}
    for expert in experts:
        old, new = saved.get(expert) or {}, current.get(expert) or {}
        label = f"the {expert}-noise expert"
        a, b = old.get("fingerprint"), new.get("fingerprint")
        if not a or not b:
            out.append(f"{label}'s weights are not known on {'the state' if not a else 'this run'}'s side (a state "
                       "saved before A14B states recorded them, or a file not found), so they cannot be checked")
        elif a != b:
            out.append(f"{label} differs: the state trained on {old.get('path') or '?'}, this run uses "
                       f"{new.get('path') or '?'} (other weights)")
    return out


def resume_identity(saved, current, force: bool = False, arch_only: bool = False, pulled: bool = False) -> tuple[list[str], list[str]]:
    """(refusals, warnings) for resuming `current` from a state's saved config.

    Refuse when the resolved model, network type, rank, LoKr factor, OFT block size, BOFT stages (BOFT runs), DoRA or resolved target
    groups differ. For an auto current architecture, skip model and target checks because its family is not yet
    detected. Warn when the transformer file (its name, path or size) or a quantization differs. `force`
    or current.resume_force turns the refusals into warnings. An empty saved config is refused for pulled states
    and warns for local states. Target groups are compared resolved and sorted, so the family's defaults and
    an explicit list of those defaults are the same, and order alone is not a difference."""
    raw = saved.to_dict() if hasattr(saved, "to_dict") and not isinstance(saved, dict) else saved
    if not isinstance(raw, dict) or not any(k in raw for k in _RESUME_RECORDED):
        if pulled:
            message = "this training state has no saved settings, so it cannot be checked against this run"
            forced = force or (current.get("resume_force", False) if isinstance(current, dict) else getattr(current, "resume_force", False))
            return ([], [message]) if forced else ([message], [])
        return [], ["this state has no saved settings, so its model and rank were not checked"]
    saved_cfg = _resume_config(saved)
    current_cfg = _resume_config(current)
    if saved_cfg is None or current_cfg is None:
        return [], ["this state has no saved settings, so its model and rank were not checked"]
    refusals = []
    # An auto architecture is only a path-name guess until the model is inspected.
    resolved_arch = bool(current_cfg.model_arch and current_cfg.model_arch != "auto")
    if resolved_arch and saved_cfg.arch_name() != current_cfg.arch_name():
        refusals.append(f"the state was trained as {saved_cfg.arch_name()}, this run uses {current_cfg.arch_name()}")
    saved_targets = tuple(sorted(saved_cfg.resolved_lora_targets()))
    current_targets = tuple(sorted(current_cfg.resolved_lora_targets()))
    if resolved_arch and saved_targets != current_targets:
        refusals.append("the state was trained on target groups "
                        f"{', '.join(saved_targets) or 'none'}, this run uses "
                        f"{', '.join(current_targets) or 'none'}")
    if arch_only:
        return ([], refusals) if force or bool(getattr(current_cfg, "resume_force", False)) else (refusals, [])
    if str(saved_cfg.network_type) != str(current_cfg.network_type):
        refusals.append(f"the state was trained with network type {saved_cfg.network_type}, "
                        f"this run uses {current_cfg.network_type}")
    # The LoKr combined kinds (oftlokr, loralokr, oftloralokr) are compared by their parts: the rank only with a LoRA part,
    # the LoKr factor with a LoKr part, the OFT block size with an OFT part (a setting a kind does not use does not stop
    # its resume). Every other kind (OFT + LoRA included) compares rank, factor and block size as before.
    by_parts = str(current_cfg.network_type) in CB.COMBINED_KINDS and str(current_cfg.network_type) != "oftlora"
    kind = str(current_cfg.network_type)
    if (not by_parts or CB.has_part(kind, "lora")) and int(saved_cfg.lora_rank) != int(current_cfg.lora_rank):
        refusals.append(f"the state was trained with rank {int(saved_cfg.lora_rank)}, "
                        f"this run uses rank {int(current_cfg.lora_rank)}")
    if (not by_parts or CB.has_part(kind, "lokr")) and int(saved_cfg.lokr_factor) != int(current_cfg.lokr_factor):
        refusals.append(f"the state was trained with LoKr factor {int(saved_cfg.lokr_factor)}, "
                        f"this run uses LoKr factor {int(current_cfg.lokr_factor)}")
    if (not by_parts or CB.has_part(kind, "oft")) and int(saved_cfg.oft_block_size) != int(current_cfg.oft_block_size):
        refusals.append(f"the state was trained with OFT block size {int(saved_cfg.oft_block_size)}, "
                        f"this run uses OFT block size {int(current_cfg.oft_block_size)}")
    if (current_cfg.network_type == "boft" and saved_cfg.network_type == "boft"
            and int(saved_cfg.boft_stages) != int(current_cfg.boft_stages)):
        refusals.append(f"the state was trained with {int(saved_cfg.boft_stages)} BOFT stages, "
                        f"this run uses {int(current_cfg.boft_stages)}")
    if bool(saved_cfg.dora) != bool(current_cfg.dora):
        refusals.append(f"the state was trained with DoRA {'on' if saved_cfg.dora else 'off'}, "
                        f"this run has DoRA {'on' if current_cfg.dora else 'off'}")
    if str(current_cfg.network_type) == "psoft":
        for key, label in _RESUME_PSOFT:
            old, new = getattr(saved_cfg, key), getattr(current_cfg, key)
            if old != new:
                refusals.append(f"the state was trained with {label} {old}, this run uses {label} {new}")
    warnings = []
    for key, label in _RESUME_QUANT:
        old, new = str(getattr(saved_cfg, key) or "").strip(), str(getattr(current_cfg, key) or "").strip()
        if old != new:
            warnings.append(f"the state was trained with {label} {old}, this run uses {new}")
    old_file, new_file = _transformer_ref(saved_cfg), _transformer_ref(current_cfg)
    if old_file and new_file and not _same_path(old_file, new_file):
        old_name, new_name = os.path.basename(old_file), os.path.basename(new_file)
        if os.path.normcase(old_name) != os.path.normcase(new_name):
            warnings.append(f"the state was trained on transformer file {old_name}, this run uses {new_name}")
        else:
            warnings.append(f"the state was trained from transformer path {old_file}, this run uses {new_file}")
        old_size = raw.get("transformer_file_size")
        old_size = old_size if isinstance(old_size, (int, float)) and not isinstance(old_size, bool) else None
        new_size = _file_size(new_file) if old_size is not None else None
        if old_size is not None and new_size is not None and old_size != new_size:
            warnings.append(f"the state was trained on a transformer file of {old_size} bytes, "
                            f"this run's file is {new_size} bytes")
    nora_refusals = []  # stay refusals whatever resume_force says: the optimizer state belongs to the raw lora_down,
    if nora.wants_nora(saved_cfg) != nora.wants_nora(current_cfg):  # which only a nora run trains
        nora_refusals.append(f"the state was trained with lora_init {saved_cfg.lora_init}, this run uses lora_init "
                             f"{current_cfg.lora_init} (a nora run continues only as a nora run)")
    pair_refusals = _expert_pair_identity(saved_cfg, current_cfg)
    if pair_refusals:
        warnings = [w for w in warnings if not w.startswith("the state was trained on transformer file ")]
    if (force or bool(getattr(current_cfg, "resume_force", False))) and refusals:
        warnings = refusals + warnings
        refusals = []
    # Wan 2.2 A14B's experts stay refusals whatever resume_force says: an expert's adapter on another expert's
    # weights (or another switch schedule) trains a mix, not a riskier copy of the same run
    return refusals + nora_refusals + pair_refusals, warnings


def holds_output(folder) -> bool:
    """Does this job folder hold an earlier run's output (see PICTURE_DIRS above)? False for a missing folder or one
    with only the leftovers of a run that never trained far enough to save or show anything (its config, logs and
    step-0 pictures)."""
    folder = Path(folder)
    try:
        entries = list(folder.iterdir())
    except OSError:  # no such folder (or not one): nothing to mix with
        return False
    for p in entries:
        name = p.name
        if p.is_dir():
            if name.startswith("state_"):
                return True
            if name in PICTURE_DIRS and any(q.suffix.lower() in PICTURE_SUFFIXES and BASELINE not in q.name
                                            for q in p.rglob("*") if q.is_file()):
                return True
        elif name.lower().endswith(".safetensors"):
            return True
    return False


def carries_on(job_dir, resume_state: str) -> bool:
    """Does a run with this resume_state carry on a run of this job folder (the state folder is inside it)? A file
    inside the state folder names that folder, as it does for the trainer (Trainer.load_state)."""
    if not resume_state:
        return False
    try:
        state = Path(resume_state).resolve()
        if state.is_file():
            state = state.parent
        return state.parent == Path(job_dir).resolve()
    except (OSError, RuntimeError, ValueError):
        return False


def name_key(name: str) -> str:
    """A job name as its folder is told apart on this system: on Windows `Portrait` and `portrait` are one folder."""
    return os.path.normcase(str(name))


def name_in(name: str, names) -> bool:
    """Is this job name one of `names`, as folders go on this system (name_key)?"""
    return name_key(name) in {name_key(n) for n in names}


def _number_of(name: str) -> tuple[str, int, int]:
    """(stem, number, digits) of a job name: ("run", 7, 3) for run_007; a name without a number is (name, 0, 3)."""
    m = re.fullmatch(r"(.*)_(\d+)", name)
    return (m.group(1), int(m.group(2)), len(m.group(2))) if m else (name, 0, 3)


def numbered(name: str):
    """The job names after `name`, in order, without end: name_001, name_002, ... (since 4.140.0; name_2, name_3
    before); a name that already ends in _N counts on from N with as many digits as it has (run_7 -> run_8,
    run_007 -> run_008, run_999 -> run_1000). The one rule every numbered job name follows."""
    stem, n, width = _number_of(name)
    while True:
        n += 1
        yield f"{stem}_{n:0{width}d}"


def is_numbered_from(name: str, other: str) -> bool:
    """Is `other` one of numbered(name)'s names?"""
    stem, n, width = _number_of(name)
    m = re.fullmatch(re.escape(stem) + r"_(\d+)", other)
    return bool(m) and int(m.group(1)) > n and other == f"{stem}_{int(m.group(1)):0{width}d}"


def next_free_name(name: str, busy, output_dir=None) -> str:
    """The next job name after `name` (numbered) that no running or waiting run uses (busy) and whose folder under
    output_dir holds no output. output_dir None: no folder is looked at (the vast.ai Fleet on this PC, which asks the
    instance about its folders)."""
    busy = {name_key(b) for b in busy}
    return next(c for c in numbered(name)
                if name_key(c) not in busy and (output_dir is None or not holds_output(Path(output_dir) / c)))


def job_name_taken(job_name: str, output_dir, resume_state: str = "", busy=()) -> str | None:
    """None when a new run may use this job name; else the next free name (next_free_name). The name is taken when
    its folder holds an earlier run's output, unless the run carries that run on from one of its own states. (A name
    a running or waiting run uses is the caller's check: its message differs.)"""
    job_dir = Path(output_dir) / job_name
    if not holds_output(job_dir) or carries_on(job_dir, resume_state):
        return None
    return next_free_name(job_name, set(busy) | {job_name}, output_dir)


IN_USE = "is already running or queued"
HAS_FILES = "already has an earlier run's files"


def settle_job_name(cfg, busy=(), in_use=()) -> tuple[str, str] | None:
    """Since 4.140.0 a new run whose job name is taken is not refused: it takes the next free name (next_free_name).
    Gives cfg that name and returns (the name it had, why: IN_USE or HAS_FILES); None when the name stays. Taken: a
    running or waiting run uses it (in_use; a start gives none, as one run goes at a time), or its folder holds an
    earlier run's output. A run that carries an earlier run on from one of that run's own states keeps its name (it is
    that run): its callers' other checks speak for it. busy: names the new name must skip too."""
    job_dir = Path(cfg.output_dir) / cfg.job_name
    if carries_on(job_dir, cfg.resume_state):
        return None
    old = cfg.job_name
    if name_in(old, in_use):
        cfg.job_name = next_free_name(old, set(busy) | set(in_use), cfg.output_dir)
        return old, IN_USE
    free = job_name_taken(old, cfg.output_dir, cfg.resume_state, set(busy) | set(in_use))
    if free is None:
        return None
    cfg.job_name = free
    return old, HAS_FILES


def renamed_note(old: str, new: str, why: str, done: bool = False) -> str:
    """What the pages say about settle_job_name's new name: before the click, and (done) after it."""
    reason = f"'{old}' {why}"
    if done:
        return f"It is named '{new}' because {reason}."
    return (f"This run will be named '{new}': {reason}, and a new run never writes into an earlier run's folder. "
            f"Give it another job name if you want one of your own.")


def name_taken_message(job_name: str, job_dir, free: str) -> str:
    """The refusal, in the words of the WebUI's other start checks."""
    return (f"Job name '{job_name}' already has an earlier run's files in {job_dir} (LoRAs, training states, samples "
            f"or probes), and a new run there would mix with them or write over them. Give this run another job name "
            f"('{free}' is free), or carry that run on from one of its state folders (Resume from training state). "
            f"A run that starts from one of its LoRA files, a seed soup and a probe noise check are runs of their "
            f"own: they need their own name too.")
