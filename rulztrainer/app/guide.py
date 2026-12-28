"""The setup Wizard's value logic, without NiceGUI: the tables it reads (the basics, the extras, the goals, the family
values, the focus table), the recommendations (wizard_recommendations and the memory plan behind it) and the Guide,
the Wizard's stateful set-up over any controls mapping (webui.Wizard on the classic page's widgets, the new UI's
draft over plain controls).

Moved from webui.py in release 3a (stage 1) without a change of behaviour; webui.py imports every name back, so
`webui.X` still reads them. This module never imports nicegui or webui."""
from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable
from pathlib import Path

from rulztrainer import capabilities
from rulztrainer import combined as CB
from rulztrainer.app.rules import (LTX_ARCHS, _inside_any, anima_29b, is_wan22_14b_arch, preview_defaults,
                                   preview_probe_size, preview_sample_model)
from rulztrainer.config import (ANIMA_TURBO_SAMPLE, ARCH_FULL_SAMPLE, ARCH_SAMPLE_MODEL, ARCH_TURBO, AUTOMAGIC, PRESET_PROBE_PROMPTS,
                                PRESETS, SCHEDULE_FREE, WAN22_14B_FAMILIES, WAN22_14B_MEMORY_GB, TrainConfig,
                                is_undistill_adapter, preview_recipe_for)
from rulztrainer.sampleprompts import SLOT
from rulztrainer.triggers import form_trigger, run_trigger


def get_arch(cfg: TrainConfig):
    """rulztrainer.archs.get_arch, imported at the first call: that module loads PyTorch, which takes longer than the
    rest of the WebUI together, and the page must not wait for it (webui.load_model_code)."""
    from rulztrainer.archs import get_arch as real

    return real(cfg)


def config_blocks(cfg: TrainConfig) -> int:
    """The blocks of the model a config trains (Anima: read from the file when it is there, else from the name)."""
    fam = cfg.arch_name()
    if fam != "anima":
        return get_arch(cfg).n_blocks or 28
    try:
        from rulztrainer.anima.loading import block_count_of_config

        return block_count_of_config(cfg)
    except Exception:  # noqa: BLE001
        return 40 if anima_29b(cfg.transformer_file or cfg.model_path) else 28


def is_ltx_arch(family: str) -> bool:
    """True for an LTX-2.x audio-video family (LTX-2.3, LTX-2.5)."""
    return family in LTX_ARCHS


# Character / person: how much of the person the likeness covers. Face focus is the identity recipe as it is; the
# others move the scoring (face / body share of the combined score) and the loss weights (face region / person region)
# toward the face or toward the body.
CHARACTER_FOCUS = {
    "face_only": ("face", "Face only",
                  "The face alone. Probes render only the headshot (half the time), crops are face close-ups, and "
                  "the body is left to the prompt: no body probe, references or score."),
    "face_focus": ("face_retouching_natural", "Face focus",
                   "The face first, the body second. The face counts 3 against the person's 1.5 in the loss and 70% "
                   "of the likeness score (30% the body). Face and bust crops. The recipe as measured."),
    "face_body": ("accessibility_new", "Face and body",
                  "Both the same. Face and person each weigh 1.5 in the loss, and the likeness score is half face, "
                  "half body. Face and bust crops; the curriculum evens out whichever of the two lags."),
    "body_focus": ("directions_walk", "Body focus",
                   "The build first, the face second. The person counts 3 against the face's 1.5 in the loss and 70% "
                   "of the likeness score (30% the face)."),
    "body_only": ("emoji_people", "Body only",
                  "The build alone. Probes render only the full-body shot, there is no face reference or score, and "
                  "no close-up crops; the person counts 3 and the face 1 in the loss."),
}
FOCUS_NOTES = {
    "face_only": "face only: face 3 / person 1 / background 0.3, face crops, face probes only",
    "face_focus": "face focus: face 3 / person 1.5 / background 0.3, face and bust crops, score 70% face and 30% body",
    "face_body": "face and body: face 1.5 / person 1.5 / background 0.3, face and bust crops, score 50% face and "
                 "50% body",
    "body_focus": "body focus: face 1.5 / person 3 / background 0.3, face and bust crops, score 30% face and "
                  "70% body",
    "body_only": "body only: face 1 / person 3 / background 0.3, no crops, body probes only",
}


def focus_settings(focus: str, trigger: str = "") -> dict:
    """The settings a Character / person focus sets on top of the identity recipe: the probe prompts and references
    it uses (the ones it does not are emptied), the score weights, the crops, the loss weights and the curriculum."""
    face_p, body_p = PRESET_PROBE_PROMPTS["identity"]
    subject = trigger or "the character"
    out = {"probe_face_prompt": face_p.format(trigger=subject), "probe_body_prompt": body_p.format(trigger=subject),
           "crop_augment": "face+bust", "likeness_curriculum": True}
    weights = {"face_only": (1.0, 0.0, 3.0, 1.0), "face_focus": (0.7, 0.3, 3.0, 1.5),
               "face_body": (0.5, 0.5, 1.5, 1.5), "body_focus": (0.3, 0.7, 1.5, 3.0),
               "body_only": (0.0, 1.0, 1.0, 3.0)}[focus]
    out.update(face_weight=weights[0], body_weight=weights[1], face_loss_weight=weights[2],
               body_loss_weight=weights[3])
    if focus == "face_only":
        out.update(probe_body_prompt="", body_refs=[], crop_augment="face", likeness_curriculum=False)
    elif focus == "body_only":
        out.update(probe_face_prompt="", face_refs=[], crop_augment="none", likeness_curriculum=False)
    return out


def character_focus(cfg: TrainConfig) -> str:
    """Which focus a config is on: face only / body only when nothing scores the other, else by the weights of the
    combined score (equal: face and body)."""
    has_body = bool(cfg.probe_body_prompt.strip()) and cfg.body_weight > 0
    has_face = bool(cfg.probe_face_prompt.strip()) and cfg.face_weight > 0
    if not has_body:
        return "face_only"
    if not has_face:
        return "body_only"
    if abs(cfg.face_weight - cfg.body_weight) < 1e-6:
        return "face_body"
    return "face_focus" if cfg.face_weight > cfg.body_weight else "body_focus"


def loaded_focus(cfg: TrainConfig) -> str:
    """The focus for a config loaded without the Identity preset: character_focus when its likeness probes are on and
    prompt for the face or the body (probe_every above 0 and a probe prompt), else the Wizard's starting focus (face
    focus). Without probes character_focus says nothing: it reads every config whose body probe prompt is empty (the
    default) as face only."""
    if int(cfg.probe_every or 0) > 0 and (cfg.probe_face_prompt.strip() or cfg.probe_body_prompt.strip()):
        return character_focus(cfg)
    return "face_focus"


# Frozen DiT weights by family and quantization, in GB (what block swap moves into system RAM), and the memory a step
# needs besides them (activations, the LoRA, the VAE, the CUDA context).
MODEL_GB = {"moss_image": {"bf16": 10.0, "int8": 5.5, "nvfp4": 3.0}, "krea2": {"bf16": 25.0, "int8": 13.5, "nvfp4": 8.0},
            "fibo2": {"bf16": 16.0, "int8": 9.0, "nvfp4": 5.0},
            "qwen_image21": {"bf16": 14.2, "int8": 7.3, "nvfp4": 4.0},
            "flux3_klein": {"bf16": 9.7, "int8": 5.1, "nvfp4": 3.0}}  # Klein without its reference-image mode
# FLUX.2 Klein 9B: 9.08 B weights, bf16 16.9 GB; Fizgig holds it in about 9.6 GB fp8 and 5.6 GB 4-bit, the estimate here
MODEL_GB["flux2_klein"] = {"bf16": 16.9, "int8": 9.6, "nvfp4": 5.6}
# FLUX.2 Klein 4B: 3.9 B weights, bf16 7.75 GB (the file); int8 and nvfp4 are the 9B's ratios (0.57 and 0.33), an
# estimate, not measured
MODEL_GB["flux2_klein4b"] = {"bf16": 7.75, "int8": 4.4, "nvfp4": 2.6}
# Z-Image (Base and Turbo, 6.15 B weights): bf16 12.3 GB. int8 6.2 GB (Fizgig). nvfp4 is an estimate (about 4.5 bits a
# weight on the blocks, the embedders and refiners kept bf16), not measured.
MODEL_GB["zimage"] = {"bf16": 12.3, "int8": 6.2, "nvfp4": 3.6}
# Anima (CircleStone Labs, 2.1 B weights incl. the LLM adapter; the file is 3.99 GB bf16): the rows are the weights as they
# sit on the GPU plus the part of Fizgig's peak that is not the flat STEP_HEADROOM_GB, so that weights + the step allowance
# equal Fizgig's measured peaks of a rank-16 LoRA at 1 MP with previews (checkpointing): bf16 8.9 GB, int8 7.3, 4-bit 6.6.
# Those are Fizgig's measurements on his trainer, not RulZ's. Only the blocks' attention and MLP linears are quantized (the
# AdaLN modulation, embedders and the LLM adapter stay bf16, anima.model.FULL_PRECISION).
MODEL_GB["anima"] = {"bf16": 4.4, "int8": 2.8, "nvfp4": 2.1}
# Anima 2.9B (40 blocks, the file is 5.57 GB): Fizgig measured peaks of 8.3 / 6.0 / 5.0 GB on an L40S (rank 16, 1 MP,
# previews; below Anima's, so his planner counts them at Anima's figures plus the larger DiT's share and never tighter than
# the smaller model's: 9.4 / 7.7 / 6.9 GB). The rows here are those planning peaks less the step allowance, so a plan reads
# his planning figures; the weights themselves are a little more than that (the file is 5.57 GB), which only makes the
# per-block size of a block swap small.
MODEL_GB["anima_29b"] = {"bf16": 4.9, "int8": 3.2, "nvfp4": 2.4}
# SDXL: the UNet is 2.6 B weights, bf16 5.1 GB (about 5 here). int8 / int8_convrot quantize the linears of its
# transformer blocks only (about 2 B of the weights; the convolutions and the rest stay bf16), so about 3.2 GB: an
# estimate, not measured. nvfp4 is not available (capabilities.py; its 5.0 is a placeholder). The two text encoders
# (CLIP-L + OpenCLIP bigG, about 1.6 GB in bf16) and the fp32 VAE (0.3 GB) are not counted in this table
MODEL_GB["sdxl"] = {"bf16": 5.0, "int8": 3.2, "nvfp4": 5.0}
# Ostris MGIT (preview): 36 Qwen3 blocks of width 4096, read from the file's header. The blocks' linears are 13.89 GB in
# bf16, the code in/out layers 0.41 GB and the word table (embed_tokens, 1.24 GB) stays on the CPU, so bf16 is 14.3 GB.
# int8 and nvfp4 quantize the blocks' linears only (about 1 and 0.55 bytes a weight with their scales): 7.4 and 4.3 GB.
# Computed from the shapes, not measured; the decoded-picture (SigLIP 2) loss needs several GB more at 1 MP (its own
# note, not counted here).
MODEL_GB["ostris_mgit"] = {"bf16": 14.7, "int8": 7.7, "nvfp4": 4.7}
# Ideogram 4: 9.29 B weights (the release's fp8 file, 9.29 GB): bf16 about 18.6 GB; Comfy-Org's int8_convrot file
# 9.58 GB, nvfp4_mixed 5.49 GB
MODEL_GB["ideogram4"] = {"bf16": 18.6, "int8": 9.6, "nvfp4": 5.5}
# Ideogram 4.6: the same 9.3 B backbone (Comfy-Org's bf16 file 18.56 GB, int8_convrot 9.59 GB; the Trainer makes nvfp4, about
# 5.5 GB as for Ideogram 4)
MODEL_GB["ideogram46"] = {"bf16": 18.6, "int8": 9.6, "nvfp4": 5.5}
# MiniMax H3 pruned (Comfy-Org's file sizes: bf16 40.2 GB, int8_convrot 21.0 GB; nvfp4 is an estimate: the blocks at
# 4.5 bits per weight, 10.9 GB, and the bf16 token refiner, 1.5 GB)
MODEL_GB["minimax_h3"] = {"bf16": 40.2, "int8": 21.0, "nvfp4": 12.5}
# P-H3-Image: the same pruned transformer (PrunaAI/P-H3-Image-Comfy: bf16 40.5 GB, int8_convrot 21.2 GB)
MODEL_GB["p_h3_image"] = {"bf16": 40.5, "int8": 21.2, "nvfp4": 12.5}
# MiniMax-H3-Image: the same pruned transformer less the audio projections (Comfy-Org/MiniMax-H3-Image: bf16 40.2 GB,
# int8_convrot 21.0 GB; the 12.5 GB w4a8 file holds int8 weights once it is read)
MODEL_GB["minimax_h3_image"] = {"bf16": 40.2, "int8": 21.0, "nvfp4": 12.5}
# PAN 2: the diffusers folder's transformer is 67.6 GB (bf16 with fp32 norm projections); the converted files with
# those layers quantized too are 29.4 GB (PAN2_int8_convrot_full) and 16.6 GB (PAN2_nvfp4)
MODEL_GB["pan2"] = {"bf16": 67.6, "int8": 29.4, "nvfp4": 16.6}
# Wan 2.2 TI2V-5B (5B weights, 30 blocks): estimates, not yet measured on hardware. Transformer bf16 ~10 GB, int8
# ~5 GB, nvfp4 ~3 GB (Comfy-Org fp16 file 10.0 GB; UMT5-XXL fp16 11.4 / fp8 6.7 / int8 5.7 GB; Wan 2.2 VAE 1.4 GB)
MODEL_GB["wan22_5b"] = {"bf16": 10.0, "int8": 5.0, "nvfp4": 3.0}
# Wan 2.2 A14B (T2V and I2V, two 14B experts, 40 blocks each): estimates per expert on the GPU (only one expert is on
# the GPU at a time; the other waits in system RAM, ~15 GB free RAM for a pair at int8). From WAN22_14B_MEMORY_GB.
for _fam in WAN22_14B_FAMILIES:
    MODEL_GB[_fam] = dict(WAN22_14B_MEMORY_GB["transformer"])
# LTX-2.3 (22B weights, 48 dual-stream blocks): estimates, not yet measured on hardware. All-in-one dev file 46.1 GB
# (bf16; transformer 38.0 GB, fp8 file 29.1 GB / transformer 21.0 GB; the file's other 4.0 GB of model weights are
# the text connectors, used only while captions are cached); quantized on load: int8 ~19 GB, nvfp4 ~11 GB;
# Gemma 3 12B text encoder fp8_scaled 13.2 GB (default), bf16 24.4 GB, fp4_mixed 9.4 GB (runs only during caching)
MODEL_GB["ltx2"] = {"bf16": 38.0, "int8": 19.0, "nvfp4": 11.0}
# LTX-2.5 (22B weights, 48 dual-stream blocks): estimates, not yet measured on hardware. Gated diffusers repo
# Lightricks/LTX-2.5-Diffusers (model_source hf only): transformer_full bf16 ~38 GB; quantized on load: int8 ~19 GB,
# nvfp4 ~11 GB; Gemma 4 Unified text encoder ~24 GB (runs only during caching)
MODEL_GB["ltx25"] = {"bf16": 38.0, "int8": 19.0, "nvfp4": 11.0}
STEP_HEADROOM_GB = 4.5  # set for the default run's adapter; a bigger one adds runplan.adapter_extra_gb on top
H3_PLAN_FAMILIES = ("minimax_h3", "p_h3_image", "minimax_h3_image")  # planned by h3_recommendations (21 GB, 50 blocks)
# Adapter keys of the wizard's picks that change what the adapter holds (runplan.adapter_gb reads them)
ADAPTER_NAMES = {"lora": "LoRA", "loha": "LoHa", "glora": "GLoRA",
                 **{k: CB.display_name(k) for k in CB.combined_with("lora")}}  # the adapters that use rank
#                                                         and alpha (lora.SCALED_KINDS; combined: the LoRA half's)
RANK_NAMES = {**ADAPTER_NAMES, "delora": "DeLoRA", "psoft": "PSOFT", "hra": "HRA"}  # the adapters with a rank
#                                                         (DeLoRA, PSOFT and HRA have no alpha: lambda, scale 1)
ADAPTER_PLAN_KEYS = ("network_type", "lora_rank", "lokr_factor", "oft_block_size", "boft_stages", "delora_lambda",
                     "psoft_scales", "dora", "optimizer", "lora_ema", "lora_targets", "lora_blocks",
                     "train_text_embedder", "keel_lookahead", "finetune")


def adapter_extra_gb(cfg: TrainConfig, overrides: dict | None = None) -> float:
    """GB this run's adapter (and its gradients, optimizer state and weight average) holds beyond the default run's,
    which STEP_HEADROOM_GB already covers; 0 when it cannot be counted (see rulztrainer/runplan.py). With
    background_kept on Windows, 1 GB more (runplan.thinning_extra_gb)."""
    try:
        from rulztrainer.runplan import adapter_extra_gb as extra

        got = extra(cfg, overrides)
    except Exception:
        got = 0.0
    return got + thinning_extra_gb(cfg)


def thinning_extra_gb(cfg: TrainConfig) -> float:
    """GB the plan counts for background_kept on this PC (1 on Windows, else 0; rulztrainer/runplan.py)."""
    try:
        from rulztrainer.runplan import thinning_extra_gb as extra

        return extra(cfg)
    except Exception:
        return 0.0


def adapter_overrides(r: dict) -> dict:
    """The wizard's picks (wizard_recommendations' {key: (value, reason)}) that change what the adapter holds and that
    it applies along with the block swap (WIZARD_AUTO: the weight average). The others (rank, network type, optimizer)
    wait for a click, and the plan is made again from the form once one is taken."""
    return {k: r[k][0] for k in ADAPTER_PLAN_KEYS if k in r and k in WIZARD_AUTO}


def adapter_words(cfg: TrainConfig, overrides: dict | None = None) -> str:
    """The adapter and its training state in a few words, for the memory plan's reason."""
    o = overrides or {}

    def get(key):
        return o[key] if key in o else getattr(cfg, key)

    if get("race") and getattr(cfg, "race_configs", None):
        return "the race's largest configuration (its adapter, gradients, optimizer state and weight average)"
    kind = get("network_type")
    name = (f"LoKr (factor {get('lokr_factor')})" if kind == "lokr" else
            f"OFT (block {get('oft_block_size')})" if kind == "oft" else
            f"BOFT (block {get('oft_block_size')}, {get('boft_stages')} stages)" if kind == "boft" else
            f"OFT (block {get('oft_block_size')}) + rank-{get('lora_rank')} LoRA" if kind == "oftlora" else
            f"OFT (block {get('oft_block_size')}) + LoKr (factor {get('lokr_factor')})" if kind == "oftlokr" else
            f"rank-{get('lora_rank')} LoRA + LoKr (factor {get('lokr_factor')})" if kind == "loralokr" else
            (f"OFT (block {get('oft_block_size')}) + rank-{get('lora_rank')} LoRA + LoKr "
             f"(factor {get('lokr_factor')})") if kind == "oftloralokr" else
            f"rank-{get('lora_rank')} {RANK_NAMES.get(kind, 'LoRA')}")
    name += " with DoRA" if get("dora") and kind not in ("oft", "boft", "delora", "psoft", "hra") + CB.COMBINED_KINDS else ""
    average = " and weight average" if get("lora_ema") else ""
    return f"the {name}, its gradients and {get('optimizer')} state{average}"


def model_gb_row(cfg: TrainConfig) -> dict:
    """MODEL_GB's row for the model a config trains: its family's (Anima 2.9B has a row of its own)."""
    fam = cfg.arch_name()
    if fam == "anima" and config_blocks(cfg) > 28:
        return MODEL_GB["anima_29b"]
    return MODEL_GB.get(fam, MODEL_GB["moss_image"])


def plan_quant_of(fam: str, model_source: str, model_file_quant: str, vram: float | None, quant: str) -> str | None:
    """The quantization the memory plan counts (a key of MODEL_GB's rows) for a transformer_quant setting: auto is the
    file's own format, or for a model that is quantized as it loads the one its family picks for a card of `vram` GB.
    None when that card is not known (a run in the measured record that did not keep it). SDXL: bf16, or int8 when its transformer blocks are quantized."""
    if fam == "sdxl":
        return "int8" if quant in ("int8", "int8_convrot") else "bf16"
    if quant == "auto":
        if model_source == "files" and fam not in ("flux2_klein", "flux2_klein4b", "zimage", "anima", "ostris_mgit", "wan22_5b", *WAN22_14B_FAMILIES,
                                                *LTX_ARCHS):  # their float files are quantized for the memory
            quant = "bf16" if model_file_quant == "bf16" else "int8"
            quant = "nvfp4" if model_file_quant == "nvfp4_mixed" else quant  # Ideogram 4's 5.5 GB file
        elif vram is None:
            return None
        else:
            quant = {"krea2": "int8" if vram >= 22 else "nvfp4", "fibo2": "int8" if vram < 22 else "bf16",
                     "qwen_image21": "bf16" if vram >= 24 else "int8" if vram >= 11 else "nvfp4",
                     "flux3_klein": "bf16" if vram >= 15 else "int8" if vram >= 9.5 else "nvfp4",
                     "flux2_klein": "bf16" if vram >= 30 else "int8" if vram >= 18 else "nvfp4",
                     "flux2_klein4b": "bf16" if vram >= 20 else "int8" if vram >= 10 else "nvfp4",  # flux2/loading.py
                     # Fizgig's measured peaks (rank 16, 1 MP, checkpointing, preview included): bf16 17.2, int8 12.3,
                     # nf4 10.1 GB -> bf16 from 22 GB, int8 from 10 GB, else nvfp4 (zimage/loading.py's auto)
                     "zimage": "bf16" if vram >= 22 else "int8" if vram >= 10 else "nvfp4",
                     # anima/loading.py's auto: bf16 from 12 GB, int8 from 8 GB, else nvfp4 (Fizgig's peaks: 8.9 / 7.3 / 6.6 GB)
                     "anima": "bf16" if vram >= 12 else "int8" if vram >= 8 else "nvfp4",
                     # mgit/loading.py's auto: bf16 from 22 GB, int8 from 14 GB, else nvfp4 (measured peaks: 19.2 / 12.2 / 9.2 GB)
                     "ostris_mgit": "bf16" if vram >= 22 else "int8" if vram >= 14 else "nvfp4",
                     "wan22_5b": "bf16" if vram >= 20 else "int8" if vram >= 10 else "nvfp4",  # wan22/loading.py (estimates)
                     "wan22_14b": "bf16" if vram >= 40 else "int8" if vram >= 20 else "nvfp4",  # wan22/loading.py (estimates, per expert)
                     "wan22_14b_i2v": "bf16" if vram >= 40 else "int8" if vram >= 20 else "nvfp4",
                     "ltx2": "bf16" if vram >= 64 else "int8" if vram >= 32 else "nvfp4",  # ltx2/loading.py (estimates)
                     "ltx25": "bf16" if vram >= 64 else "int8" if vram >= 32 else "nvfp4",  # ltx2/loading25.py (estimates)
                     "ideogram4": "bf16" if vram >= 30 else "int8" if vram >= 15 else "nvfp4",
                     "ideogram46": "bf16" if vram >= 30 else "int8" if vram >= 15 else "nvfp4"}.get(fam, "bf16")
    return {"int8_convrot": "int8", "none": "bf16"}.get(quant, quant)


def plan_quant(cfg: TrainConfig, vram: float, quant: str) -> str:
    """plan_quant_of for a config on a card of `vram` GB."""
    return plan_quant_of(cfg.arch_name(), cfg.model_source, cfg.model_file_quant, vram, quant)


# The wizard's picks besides the adapter's that decide which measured runs are comparable (rulztrainer/measured.py);
# like the adapter's, only those it applies along with the block swap (WIZARD_AUTO) are read instead of the form's
MEASURED_PLAN_KEYS = ("resolutions", "gradient_checkpointing", "transformer_quant")
ESTIMATED_NOTE = "; estimated (no comparable finished run of yours yet)"


# Families whose `auto` quantization of a model that is quantized as it loads is known by card size (plan_quant_of)
AUTO_QUANT_BY_CARD = ("krea2", "fibo2", "qwen_image21", "flux3_klein", "flux2_klein", "flux2_klein4b", "ideogram4",
                      "ideogram46", "sdxl", "zimage", "anima", "ostris_mgit", "wan22_5b", *WAN22_14B_FAMILIES, *LTX_ARCHS)
# Families whose bf16 file is quantized for the card too (h3_recommendations: "a bf16 source is quantized for the GPUs")
QUANTIZED_FROM_BF16 = H3_PLAN_FAMILIES + ("pan2",)


def measured_quant(fam: str, model_source: str, model_file_quant: str, vram: float | None, quant: str) -> str | None:
    """plan_quant_of where it says what the model really is in memory, else None: a measured run is comparable only
    then. The estimate may count an `auto` it cannot place as bf16 (it only picks a size); two runs told apart by
    it must not be taken for the same model. Unknown: auto on a repo of a family with no rule by card size, and
    auto on a bf16 file of a family that quantizes it for the card."""
    if quant == "auto":
        from_file = model_source == "files" and fam not in ("flux2_klein", "flux2_klein4b", "zimage", "anima", "ostris_mgit", "wan22_5b", *WAN22_14B_FAMILIES,
                                                *LTX_ARCHS)
        if from_file and model_file_quant == "bf16" and fam in QUANTIZED_FROM_BF16:
            return None
        if not from_file and fam not in AUTO_QUANT_BY_CARD:
            return None
    return plan_quant_of(fam, model_source, model_file_quant, vram, quant)


def same_card(card_gb, vram: float):
    """A measured run's card size for placing its quantization: the form's card when the two are the same card to
    within what the sources differ by (nvidia-smi's MiB, torch's bytes, a log's whole GB: 15.93 against 16), so a
    threshold that falls between them does not part a run from its own card."""
    try:
        return vram if card_gb is not None and abs(float(card_gb) - vram) <= 0.6 else card_gb
    except (TypeError, ValueError):
        return None


def measured_swap(cfg: TrainConfig, vram: float, quant: str, r: dict, per_block_gb: float | None = None,
                  max_swap: int | None = None, picks: dict | None = None,
                  rows: list | None = None) -> tuple[dict | None, bool]:
    """(plan, the record has runs): the block swap count from the measured peak VRAM of a comparable finished run of
    the user's own (rulztrainer/measured.py: find), or None when no run is comparable and close enough, and the
    estimate stands. Without a record nothing changes. r: the wizard's picks so far; picks: values to read instead
    of r's; per_block_gb / max_swap: the estimate's own terms when they are not the model's size over its blocks
    and all but two blocks (MiniMax H3's plan)."""
    try:
        from rulztrainer import measured, runplan

        rows = measured.load() if rows is None else rows  # (rows: a caller's cached copy of the same record)
        if not rows:
            return None, False
        fam = cfg.arch_name()
        resolved = measured_quant(fam, cfg.model_source, cfg.model_file_quant, vram, quant)
        if resolved is None:
            return None, True
        blocks = config_blocks(cfg)
        if per_block_gb is None:
            per_block_gb = model_gb_row(cfg).get(resolved, 10.0) / blocks
        adapter = adapter_overrides(r)
        over = {**adapter, **{k: r[k][0] for k in MEASURED_PLAN_KEYS if k in r and k in WIZARD_AUTO}, **(picks or {})}
        want = measured.settings(cfg, over)
        want["quant"] = resolved
        plan = measured.find(
            rows, want, vram=vram, per_block_gb=per_block_gb, max_swap=blocks - 2 if max_swap is None else max_swap,
            blocks=blocks, adapter_gb=runplan.adapter_gb(cfg, adapter),
            quant_of=lambda row: measured_quant(row.get("family"), row.get("model_source"),
                                                row.get("model_file_quant"), same_card(row.get("card_gb"), vram),
                                                row.get("transformer_quant")))
        return plan, True
    except Exception:  # noqa: BLE001  (a record or a form the lookup cannot read: the estimate stands)
        return None, False


def measured_reason(plan: dict, vram: float) -> str:
    """The block swap pick's reason when it comes from a measured run (measured_swap): which run, what it measured,
    what was adjusted, and a warning when that run came close to its card."""
    row, n, n_m = plan["row"], plan["swap"], plan["at_blocks"]
    at = f"{n_m} blocks swapped" if n_m else "no block swap"
    if plan["from"] == "peak":  # a run that did not fill the card by itself: its own peak
        text = f"measured on your run '{row.get('job') or 'unnamed'}': {plan['step_gb']:.1f} GB at {at}"
    else:  # the run's start-of-run measurement of a step; its peak includes the blocks it kept in spare memory
        text = f"measured on your run '{row.get('job') or 'unnamed'}': a step took {plan['step_gb']:.1f} GB at {at}"
        if plan["kept_blocks"] > 1:
            text += (f" (its {plan['run_peak_gb']:.1f} GB peak includes the {plan['kept_blocks']} blocks it kept in "
                     "spare memory)")
    notes = []
    if n != n_m:  # where the blocks' size comes from: the run's own model, its log, or the estimate
        sized = {"measured": "their weights as that run's model holds them", "log": "at the size that run's log gives",
                 "estimate": "at the estimate's size"}[plan["blocks_from"]]
        notes.append(f"{abs(n - n_m)} {'more' if n > n_m else 'fewer'} blocks swapped ({sized})")
    delta = plan["adapter_delta_gb"]
    if abs(delta) >= 0.1:
        notes.append(f"this adapter's {abs(delta):.1f} GB {'more' if delta > 0 else 'less'} (counted)")
    text += f"; adjusted for {' and '.join(notes)}, " if notes else ": "
    free = f"about {max(0.0, plan['free_gb']):.1f} GB of {vram:.0f} GB free"
    if n:
        text += (f"{n} blocks' frozen weights ({plan['saved_gb']:.1f} GB) wait in system RAM and stream in as each "
                 f"block runs, leaving a step {free}")
    else:
        text += f"it fits {vram:.0f} GB as it is, a step leaving {free}; swapping only slows the steps"
    if plan["tight"]:
        text += ("; even so the fit is tight: a smaller adapter, a lighter optimizer or a smaller quantization "
                 "leaves room")
    if plan["close_call"]:
        gap, card = plan["headroom_gb"], plan["card_gb"]
        if card:
            text += (f"; that run came within {gap:.1f} GB of its {card:.0f} GB card" if gap > 0 else
                     f"; that run filled its {card:.0f} GB card")
        else:  # (its card is not known: held against this one)
            text += f"; that run's peak is within {max(0.0, gap):.1f} GB of this card's memory"
        text += ": watch the first steps"
    return text


def block_swap_plan(cfg: TrainConfig, vram: float, quant: str, adapter_gb: float | None = None) -> tuple[int, float]:
    """(blocks to swap, GB of weights they hold) so the model plus a step's memory fits in `vram` GB; 0 when it fits.
    adapter_gb: what the run's adapter holds beyond the step allowance (None: counted from cfg, adapter_extra_gb)."""
    n, saved, _tight = block_swap_fit(cfg, vram, quant, adapter_gb)
    return n, saved


def block_swap_fit(cfg: TrainConfig, vram: float, quant: str,
                   adapter_gb: float | None = None) -> tuple[int, float, bool]:
    """block_swap_plan, plus whether the fit is tight: even the most blocks it may swap (all but 2) leave the model
    and a step's memory over `vram`.

    Swapping n blocks frees n - INFLIGHT_BLOCKS blocks' weights on the GPU, not n: block swap streams the block that
    runs and the next one into the GPU (the copies blockswap.py holds), so the first two swapped free nothing at a
    step's peak (as rulztrainer.measured.fit counts them; Fizgig found its own planner making the same mistake). The
    GB returned is still what the n blocks hold in system RAM."""
    from rulztrainer.measured import INFLIGHT_BLOCKS

    quant = plan_quant(cfg, vram, quant)
    gb = model_gb_row(cfg).get(quant, 10.0)
    blocks = config_blocks(cfg)
    extra = adapter_extra_gb(cfg) if adapter_gb is None else max(0.0, float(adapter_gb or 0.0))
    over = gb + STEP_HEADROOM_GB + extra - vram
    if over <= 0:
        return 0, 0.0, False
    per = gb / blocks
    n = max(1, min(blocks - 2, math.ceil(over / per - 1e-9) + INFLIGHT_BLOCKS))
    return n, per * n, per * max(0, n - INFLIGHT_BLOCKS) < over - 1e-9


def zimage_variant_of(variant: str, model_path: str) -> str:
    """The Z-Image checkpoint a zimage_variant setting means: "base" or "turbo". auto reads the model name: "turbo" in it
    and not De-Turbo (de-turbo / deturbo / de_turbo, ostris' un-distilled Turbo, trained as Base) is Turbo, anything
    else Base. The trainer logs the same value."""
    if variant in ("base", "turbo"):
        return variant
    name = (model_path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    de = any(x in name for x in ("de-turbo", "deturbo", "de_turbo"))
    return "turbo" if "turbo" in name and not de else "base"


def turbo_lora_applies(cfg: TrainConfig) -> bool:
    """A turbo LoRA is attached for samples and probes: a file of the user's own, or "auto" for a family that has one
    (ARCH_TURBO; the trainer downloads it). "auto" on a family without one (Z-Image, FLUX 3 Klein, FLUX.2 Klein...)
    attaches nothing."""
    if not cfg.turbo_lora:
        # Wan 2.2 A14B: a Lightning file for the low-noise expert alone still attaches a turbo LoRA
        return is_wan22_14b_arch(cfg.arch_name()) and cfg.turbo_lora_2 not in ("", "auto")
    return cfg.turbo_lora != "auto" or cfg.arch_name() in ARCH_TURBO


def epochs_reason(steps: int, per_epoch: float, aim: int, per_step: int = 1) -> str:
    """The steps reason's epoch count, from the steps that are really set (they are kept within 1000-4000)."""
    epochs = steps * per_step / per_epoch if per_epoch else float(aim)
    text = f"about {epochs:.0f} epochs" + (f" at {per_step} photos per step" if per_step > 1 else "")
    if per_epoch and per_epoch * aim > steps * 1.05:  # the step count aims at `aim` epochs of one photo per step
        text += f" (capped at {steps} steps)"
    elif per_epoch and per_epoch * aim < steps * 0.95:
        text += f" (at least {steps} steps)"
    return text


# Fizgig's Z-Image fine-tune rate: the wizard recommends it, so the start check does not warn about it
ZIMAGE_FINETUNE_LR = 5e-5
# after Fizgig: MiniMax-H3-Image's fine-tune preset (families/minimax_image.py ft_learning_rate=5e-5, Adafactor): its pod
# test (53-photo person set, 0.25 MP) found 3e-5 kept quality but barely moved the face by epoch 6. Untested here.
H3_IMAGE_FINETUNE_LR = 5e-5
# Ideogram 4.6's character LoRA rate (since 4.147.0): the community's best real-person runs and Ideogram's own recipe
# (AdamW at 1e-5, rank 128); the start check does not warn about it on that model. Untested here.
IDEO46_CHARACTER_LR = 1e-5
# FLUX.2 Klein's full fine-tune rate (since 4.148.0): the community's Klein fine-tunes learned at 1e-6 (slowly: about
# 25k steps for 250 pictures) and failed at 1e-5 (OneTrainer's maintainer); 2e-6 lies between. Untested here.
KLEIN2_FINETUNE_LR = 2e-6
# after Fizgig's Style presets: CAME at a fixed 5e-5 on these models (his test on an 8-picture papercut style set; the
# per-family evidence is in the text below). Z-Image Base is the exception: it keeps Muon at 1.5e-4. Untested here.
STYLE_CAME_LR = 5e-5
STYLE_CAME_EVIDENCE = {
    "moss_image": "on MOSS-Image Muon at 5e-5 learned no style in 50 epochs, CAME at 5e-5 had it by epoch 20",
    "anima": "on Anima CAME had the style by epoch 10",
    "sdxl": "on SDXL CAME had the style by epoch 20",
    "minimax_h3_image": "on MiniMax H3 Image CAME brought people into the style by epoch 20 where Automagic v3 left "
                        "them nearly photographic",
    "minimax_h3": "on MiniMax H3 (video) CAME brought people into the style by epoch 20 where Automagic v3 left them "
                  "nearly photographic",
}
# Style LoRA step ranges per model, from trained-and-reported runs in the training community's Discord logs (banodoco,
# AI Toolkit, OneTrainer; up to 2026-12-12). The wizard's usual 100 epochs is kept inside (low, high): most image
# models picked their best style checkpoint well before 4000 steps, video models needed far more. Not measured in RulZ
# AI Trainer. key: arch name ("zimage_base" / "zimage_turbo" for Z-Image's two variants)
STYLE_STEPS = {
    "krea2": (1000, 1500, "community runs on Krea 2 kept a style at 1000-1500 steps: an anime style was the keeper at "
                          "1500 and over-cooked at 3500, a Moebius style was picked at 1050-1200, a game style worked "
                          "at 750 and overfit by 3000 (several people, with pictures)"),
    "moss_image": (1000, 2000, "community runs on MOSS-Image had most styles in about 1000 steps; a 650-picture style set "
                               "was almost burnt by 1500, while a subtle photo look was still under-baked at 3000"),
    "fibo2": (400, 800, "community runs on FIBO 2 converged at about 300-500 steps, and a 20-picture set was "
                        "overtrained by 500 (two people)"),
    "ideogram4": (1000, 3000, "community runs on Ideogram 4: a 10-picture style showed by 250-750 steps, a captionless "
                              "one burnt by 1750, and a 48-picture style's best checkpoint was 3000"),
    "zimage_turbo": (1000, 2500, "community runs on Z-Image Turbo used 1250-3000 steps for 30-60 pictures; one style "
                                 "was good at 2250 and ruined by 2750"),
    "zimage_base": (2000, 6000, "community runs on Z-Image Base converged slowly: one style trainer's runs (a month "
                                "of A/B tests) needed far more steps than Turbo and picked the best of many "
                                "checkpoints; another's style looked good by epoch 5 of 25 on 100 pictures"),
    "ltx2": (4000, 10000, "community runs on LTX-2 / 2.3 picked a style up at 2000-5000 steps but needed 10000-20000 "
                          "for the whole style on a 600-clip set; a 60-picture style learned nothing in 3000. Trained "
                          "on pictures alone, more steps also means less motion"),
    "ltx25": (4000, 10000, "LTX-2.3's community numbers (LTX-2.5 has none yet): a style picked up at 2000-5000 steps, "
                           "the whole style took 10000-20000 on a 600-clip set; on pictures alone, more steps means "
                           "less motion"),
}
# What the same logs say about object LoRAs per model: there is no trained-and-reported object recipe for any model,
# so these are notes on the steps' reason, not other values
OBJECT_NOTES = {
    "krea2": "Community: objects Krea 2 already knows converged in 1000 steps or fewer; one meant for variety (many "
             "different vases) collapsed to a single design",
    "flux3_klein": "Community: styles and concepts train well on FLUX 3 Klein, objects (cars, products) are quite "
                   "difficult; judge the early samples",
    "flux2_klein": "Community: two car LoRAs on FLUX.2 Klein stayed warped or missed the paint after 5000-7000 steps; "
                   "judge the early samples",
    "flux2_klein4b": "Community (on the 9B): two car LoRAs on FLUX.2 Klein stayed warped or missed the paint after "
                     "5000-7000 steps; judge the early samples",
    "zimage": "Community: object LoRAs on Z-Image Base were poor (a car) or stalled at about 70%, and no setting is "
              "known to fix it yet; an outfit learned only from photos of it on different people",
    "ideogram4": "Community: a car LoRA on Ideogram 4 had 90% of its detail by 500 steps",
    "ltx2": "Community: a product LoRA on LTX-2 needs varied photos of it, not one shoot, and fine label text is not "
            "reproduced",
    "ltx25": "Community (on LTX-2): a product LoRA needs varied photos of it, not one shoot, and fine label text is "
             "not reproduced",
}
STYLE_CAME_FAMILIES = ("moss_image", "anima", "qwen_image21", "flux3_klein", "krea2", "zimage", "sdxl",
                       "minimax_h3_image", "minimax_h3")
STYLE_CAME_CAVEAT = ("; Fizgig compared CAME with Muon and Automagic v3, not with AdamW8bit (the pick for a style "
                     "before), and CAME has not run on a real model in RulZ AI Trainer yet")


def wizard_recommendations(cfg: TrainConfig, goal: str | None, gpus: list[dict], data: dict | None,
                           focus: str = "face_focus", *, swap_lookup: Callable | None = None) -> dict[str, tuple]:
    """Recommended (value, reason) per setting key, from the goal (and a character's focus, a key of
    CHARACTER_FOCUS), the GPUs (nvidia-smi rows) and the dataset scan. swap_lookup: measured_swap's stand-in (the
    record of measured runs is read through it; webui passes its own name, so a test that replaces webui.measured_swap
    reaches it)."""
    swap_lookup = swap_lookup or measured_swap
    r: dict[str, tuple] = {}
    face_only, body_only = focus == "face_only", focus == "body_only"
    fibo = cfg.arch_name() == "fibo2"
    krea = cfg.arch_name() == "krea2"
    krea_turbo = krea and "krea-2-turbo" in (cfg.sample_model_path or "").lower()
    qwen = cfg.arch_name() == "qwen_image21"
    klein = cfg.arch_name() == "flux3_klein"
    klein_distilled = klein and get_arch(cfg).distilled_sample_model(cfg.sample_model_path or "")
    klein2_4b = cfg.arch_name() == "flux2_klein4b"
    klein2 = cfg.arch_name() == "flux2_klein" or klein2_4b
    k2_note = " (measured on the 9B, reused for 4B)" if klein2_4b else ""
    # the sampling model (which a fine-tune ignores), or the trained one without it
    klein2_distilled = (klein2 and not (cfg.finetune and cfg.sample_model_path) and cfg.samples_on_distilled_model())
    ideo = cfg.arch_name() == "ideogram4"
    ideo46 = cfg.arch_name() == "ideogram46"
    sdxl = cfg.arch_name() == "sdxl"
    zimage = cfg.arch_name() == "zimage"
    wan22 = cfg.arch_name() == "wan22_5b"
    wan22_14b = is_wan22_14b_arch(cfg.arch_name())
    wan22_14b_i2v = cfg.arch_name() == "wan22_14b_i2v"
    ltx2 = cfg.arch_name() == "ltx2"
    ltx25 = cfg.arch_name() == "ltx25"
    ltx = is_ltx_arch(cfg.arch_name())
    zi_turbo = zimage and zimage_variant_of(getattr(cfg, "zimage_variant", "auto"),
                                            cfg.transformer_file if cfg.model_source == "files" and cfg.transformer_file
                                            else cfg.model_path) == "turbo"
    zi_note = " (Fizgig's measurement, not RulZ's)"
    mgit = cfg.arch_name() == "ostris_mgit"
    mg_note = " (ai-toolkit's Ostris MGIT default: it trained a face here, but other values were not measured against it)"
    anima = cfg.arch_name() == "anima"
    an_note = " (Fizgig's Anima preset: community values, not yet measured by him or by RulZ)"
    anima_big = anima and config_blocks(cfg) > 28  # the community's 2.9B: no Turbo exists, previews render on itself
    anima_turbo = anima and not anima_big and (not cfg.sample_model_path
                                               or get_arch(cfg).distilled_sample_model(cfg.sample_model_path))
    h3_image = cfg.arch_name() == "minimax_h3_image"
    moss = cfg.arch_name() == "moss_image"
    character = goal == "character"
    ideo_character = ideo and character and not cfg.finetune  # Ideogram 4's community character setup
    ideo46_character = ideo46 and character and not cfg.finetune
    vram = min(g["total"] for g in gpus) / 1024 if gpus else None
    gpu_name = "your smallest GPU" if len(gpus) > 1 else "your GPU"
    # hardware
    if len(gpus) >= 2 and krea and vram is not None and vram < 22:
        r["multi_gpu"] = ("model_split", f"{len(gpus)} GPUs of {vram:.0f} GB: split, the 12B model trains in int8; a "
                                         "full copy on each card would only fit in nvfp4")
    elif len(gpus) >= 2 and (cfg.finetune or cfg.block_swap or wan22_14b):
        r["multi_gpu"] = ("off", "a full fine-tune cannot run data parallel (its trained weights are not a LoRA to "
                                 "average)" if cfg.finetune else
                                 "Wan 2.2 A14B swaps its two experts on one GPU; multi-GPU is not available"
                                 if wan22_14b else "block swap runs on one GPU")
    elif len(gpus) >= 2:
        r["multi_gpu"] = ("data_parallel", f"{len(gpus)} GPUs found: a model copy on each trains about 1.7-2x faster")
    if len(gpus) >= 2 and r["multi_gpu"][0] == "data_parallel":
        r["dp_balance"] = ("auto", "measures the cards and splits each step's images by speed, so the faster one "
                                   "does not wait; the images per step stay the same")
    if len(gpus) == 1:
        r["multi_gpu"] = ("off", "one GPU found")
    if sdxl:
        r["transformer_quant"] = ("auto", "SDXL's 2.6B UNet (about 5 GB) trains in bf16 as it is; int8 or int8_convrot "
                                          "would cut it to about 3 GB if a card is short (nvfp4 is not available)")
        r["text_encoder_quant"] = ("auto", "the two CLIP text encoders are about 1.6 GB together: no need to shrink them")
    elif mgit:
        r["transformer_quant"] = ("auto", "Ostris MGIT (the 17 GB file is bf16; its 36 blocks are 13.9 GB of that) picks "
                                          "for the memory it runs in: bf16 from 22 GB, int8 from 14 GB, else nvfp4. "
                                          "Measured peaks at 1 MP, rank 16: 19.2, 12.2 and 9.2 GB. Only the blocks' "
                                          "linears are quantized")
        r["text_encoder_quant"] = ("auto", "the text side is the model's own word table (1.2 GB), read from the file and "
                                           "kept on the CPU: nothing to shrink")
    elif cfg.model_source == "files":
        r["transformer_quant"] = ("auto", "keeps the format of your file (a ComfyUI int8 or nvfp4 file stays quantized)")
        r["text_encoder_quant"] = ("auto", "keeps the format of your file")
    elif vram is not None:
        if fibo:
            r["transformer_quant"] = ("auto", "FIBO switches itself to int8 on GPUs under 22 GB")
        elif krea:
            r["transformer_quant"] = ("auto", "Krea 2 picks for the memory it runs in: int8 (13.5 GB) from 22 GB, "
                                              "e.g. two 16 GB cards in model split, else nvfp4 (8 GB); bf16 is 25 GB")
        elif qwen:
            r["transformer_quant"] = ("auto", "Qwen-Image 2.1 picks for the memory it runs in: bf16 (14.2 GB) from "
                                              "24 GB, int8 (7.3 GB) from 11 GB, else nvfp4")
        elif klein:
            r["transformer_quant"] = ("auto", "FLUX 3 Klein picks for the memory it runs in: bf16 (9.7 GB; a 1 MP step "
                                              "peaked at 12.2 GB) on a 16 GB card, int8 (5.1 GB) from 10 GB, else "
                                              "nvfp4 (3 GB)")
        elif ideo:
            r["transformer_quant"] = ("auto", "Ideogram 4 (released in fp8) picks for the memory it runs in: bf16 "
                                              "(about 18.6 GB) on 32 GB cards, int8 (9.6 GB) on 16 GB ones, else "
                                              "nvfp4 (5.5 GB)")
        elif ideo46:
            r["transformer_quant"] = ("auto", "Ideogram 4.6 (bf16 18.6 GB) picks for the memory it runs in: bf16 from "
                                              "30 GB, int8 (9.6 GB) from 15 GB, else nvfp4 (about 5.5 GB, made by the "
                                              "trainer). Estimated, not measured here")
        elif vram >= 22:
            r["transformer_quant"] = ("auto", f"{gpu_name} has {vram:.0f} GB, so the 10 GB bf16 model fits as it is")
        elif vram >= 11:
            r["transformer_quant"] = ("int8_convrot", f"{gpu_name} has {vram:.0f} GB: int8 halves the 10 GB model and "
                                                      "its W8A8 compute is as fast as bf16, at under 1% error")
        else:
            r["transformer_quant"] = ("nvfp4", f"{gpu_name} has {vram:.0f} GB: nvfp4 quarters the model so it fits "
                                               "(slower, fp4 weights are expanded every step)")
        te_gb = 9 if fibo or krea or klein else 17 if qwen else 19
        te_gb = 17 if ideo or ideo46 else te_gb  # Ideogram 4's and 4.6's Qwen3-VL-8B (bf16 17.5 GB)
        if vram >= te_gb + 4:
            r["text_encoder_quant"] = ("auto", f"the {te_gb} GB text encoder fits on {gpu_name} as it is")
        else:
            r["text_encoder_quant"] = ("int8", f"halves the {te_gb} GB text encoder so it fits on the GPU for caching "
                                               "instead of spilling into system RAM")
    if klein2_4b:
        r["transformer_quant"] = ("auto", "FLUX.2 Klein 4B (bf16 7.75 GB) picks for the memory it runs in: bf16 from "
                                          "20 GB, int8 (4.4 GB) from 10 GB, else nvfp4 (2.6 GB); estimated, not measured")
        r["text_encoder_quant"] = ("auto", "Qwen3-4B (bf16 8 GB) runs as it is from 12 GB, else int8 ConvRot (half)")
    elif anima:
        r["transformer_quant"] = ("auto", ("Anima 2.9B (bf16 5.6 GB; Fizgig's planning peaks 9.4 / 7.7 / 6.9 GB in bf16 / "
                                           "int8 / 4-bit with previews, at 1 MP)" if anima_big else
                                           "Anima (bf16 4.0 GB; Fizgig's peaks 8.9 / 7.3 / 6.6 GB in bf16 / int8 / 4-bit "
                                           "with previews, at 1 MP)")
                                  + " picks for the memory it runs in: bf16 from 12 GB, int8 from 8 GB, else nvfp4")
        r["text_encoder_quant"] = ("auto", "Qwen3 0.6B (1.1 GB) runs in fp32 and is never quantized; it is unloaded "
                                           "after the captions are cached")
    elif zimage:
        r["transformer_quant"] = ("auto", "Z-Image (bf16 12.3 GB) picks for the memory it runs in: bf16 from 24 GB "
                                          "(a 1 MP LoRA step peaked at 17.2 GB), int8 (6.2 GB; peak 12.3 GB) from 11 GB "
                                          "with block swap on a 12 GB card, else nvfp4" + zi_note)
        r["text_encoder_quant"] = ("auto", "Qwen3-4B (bf16 8 GB) runs as it is from 12 GB, else int8 ConvRot (half)")
    elif wan22:
        r["transformer_quant"] = ("auto", "Wan 2.2 TI2V-5B (estimates: bf16 ~10 GB, int8 ~5 GB, nvfp4 ~3 GB) picks "
                                          "for the memory it runs in: bf16 from 20 GB, int8 from 10 GB, else nvfp4")
        r["text_encoder_quant"] = ("auto", "UMT5-XXL (fp16 11.4 GB, fp8 6.7 GB, int8 5.7 GB; estimates) runs in bf16 "
                                           "from 20 GB, else int8 ConvRot")
    elif wan22_14b:
        r["transformer_quant"] = ("auto", "Wan 2.2 A14B (estimates per expert on the GPU: bf16 28.6 GB, int8 14.3 GB, "
                                          "nvfp4 8.0 GB; the other expert waits in system RAM, ~15 GB free RAM at "
                                          "int8) picks bf16 from 40 GB, int8 from 20 GB, else nvfp4")
        r["text_encoder_quant"] = ("auto", "UMT5-XXL (fp16 11.4 GB, fp8 6.7 GB, int8 5.7 GB; estimates) runs in bf16 "
                                           "from 20 GB, else int8 ConvRot")
    elif ltx2:
        r["transformer_quant"] = ("auto", "LTX-2.3 (estimates: bf16 38.0 GB, fp8 file 21.0 GB, int8 ~19 GB, "
                                          "nvfp4 ~11 GB) picks for the memory it runs in: bf16 from 64 GB, int8 from "
                                          "32 GB, else nvfp4")
        r["text_encoder_quant"] = ("auto", "Gemma 3 12B (fp8_scaled 13.2 GB default, bf16 24.4 GB, fp4_mixed 9.4 GB; "
                                           "runs only during caption caching) runs in bf16 from 32 GB, else int8 ConvRot")
    elif ltx25:
        r["transformer_quant"] = ("auto", "LTX-2.5 (estimates: bf16 ~38 GB, int8 ~19 GB, nvfp4 ~11 GB) picks "
                                          "for the memory it runs in: bf16 from 64 GB, int8 from 32 GB, else nvfp4")
        r["text_encoder_quant"] = ("auto", "Gemma 4 Unified (~24 GB; needs transformers 5.14.1+; runs only during "
                                           "caption caching) runs in bf16 from 32 GB, else int8 ConvRot")
    elif klein2:
        r["transformer_quant"] = ("auto", "FLUX.2 Klein (bf16 17 GB) picks for the memory it runs in: bf16 from 30 GB, "
                                          "int8 (9.6 GB) from 18 GB, else nvfp4 (5.6 GB)")
        r["text_encoder_quant"] = ("auto", "Qwen3-8B (bf16 15 GB) runs as it is from 19.5 GB, else int8 ConvRot (half)")
    r["gradient_checkpointing"] = (True, "saves most of the activation memory for a modest slowdown")
    r["checkpoint_keep_blocks"] = (-1, "measured at the start: as many blocks as fit skip the recompute")
    r["compile_model"] = ("auto", "measured on MOSS-Image (26% faster per step) and Krea 2 (12%), after a warm-up "
                                  "of under a minute; other models are not measured. Auto skips it for short test runs")
    plan_swap = vram is not None and cfg.multi_gpu == "off" and not cfg.finetune and not sdxl and not wan22_14b
    if sdxl:
        r["block_swap"] = (0, "SDXL's UNet (about 5 GB) fits any card that trains it; block swap is not available")
    elif wan22_14b:
        r["block_swap"] = (0, "Wan 2.2 A14B swaps its two 14B experts whole; block swap is not available")
    if plan_swap:  # its place in the list; filled in below, once the weight average pick is known
        r["block_swap"] = (0, "")
    # dataset
    target = 1.0 if vram is None or vram >= 12 else 0.5
    reason = ("1 MP (1024x1024) is the size the model was trained at" if target == 1.0
              else f"0.5 MP keeps memory low on a {vram:.0f} GB GPU")
    if data and data.get("median_mp") and data["median_mp"] < target * 0.9:
        med = data["median_mp"]
        target = max(0.25, int(med * 4) / 4)
        reason = f"half of your images are under {med:.2f} MP; training above their size only upscales them"
    if qwen and target >= 0.5:
        target, reason = 0.5, ("Fizgig's sweet spot for Qwen-Image 2.1: quicker than 1 MP, and a LoRA pulls less of the "
                               "model's sharpness toward the photos'"
                               + ("; community character trainers instead credit mixed 512 + 768 + 1024 buckets "
                                  "(three people; 2048 alone failed), which Fizgig's measurement was not compared "
                                  "with" if character else ""))
    if zimage and target >= 1.0:
        reason += ("; Fizgig's Z-Image presets train at 0.5 MP (about 0.9 s a step at 1 MP), and 0.5 MP uses less "
                   "memory than the 1 MP the memory figures here are for")
    sizes = [target]
    if moss and (vram is None or vram >= 12):  # mixed buckets, capped at the photos' size by the rule above
        sizes = [mp for mp in MOSS_MIXED_RESOLUTIONS if mp <= target + 1e-9] or [0.25]
        if len(sizes) > 1:
            reason = ("512 + 768 + 1024 px buckets together beat 1024 alone for MOSS-Image users, and 512 alone is "
                      "poor for skin (community reports; not compared in RulZ AI Trainer)"
                      + (f"; sizes above your photos' {data['median_mp']:.2f} MP are left out"
                         if data and data.get("median_mp") and data["median_mp"] < 0.9 else ""))
    elif ideo_character and (vram is None or vram >= 12):  # the same three buckets (0.5625 MP is not a choice: 0.5)
        sizes = [mp for mp in MOSS_MIXED_RESOLUTIONS if mp <= target + 1e-9] or [0.25]
        if len(sizes) > 1:
            reason = ("512 + 768 + 1024 px buckets together are what most Ideogram 4 character trainers used; 256 "
                      "alone and 512 alone (with a quantized model) did not learn (community reports; not compared "
                      "in RulZ AI Trainer; 0.5 MP stands in for 768 px)"
                      + (f"; sizes above your photos' {data['median_mp']:.2f} MP are left out"
                         if data and data.get("median_mp") and data["median_mp"] < 0.9 else ""))
    if ideo46_character and target >= 1.0:  # the generic 1 MP (a small card or small photos keep their pick)
        reason = ("1024 px, as the best community Ideogram 4.6 characters trained (two \"dead on\" real-person runs at "
                  "1024 only); 512 alone was called terrible, and 512+768+1024 reached 80%+ face matches. Not "
                  "compared in RulZ AI Trainer")
    r["resolutions"] = (sizes, reason)
    r["enable_buckets"] = (True, "keeps every image's aspect ratio instead of cropping it square")
    if character:
        r["flip_augment"] = (False, "faces are not symmetric (hair parting, moles, logos); mirrored copies blur them")
    elif goal == "style":
        r["flip_augment"] = (True, "a mirrored image has the same style, so this doubles the variety for free")
    elif goal == "object":
        r["flip_augment"] = (True, "a mirrored photo of most animals and things is still a good photo of them, so this "
                                   "doubles the variety; turn it off if the object is not symmetric (text, a logo, a "
                                   "one-sided design). A starting value, not measured")
    else:
        r["flip_augment"] = (False, "only worth it if your subject looks the same mirrored (no text or logos)")
    ds_paths = [sp.path for sp in cfg.dataset_specs() if sp.path]
    if character and ds_paths:
        r["face_refs"] = ("\n".join(ds_paths), "every image with a face becomes a reference (a folder means all its "
                                               "images)")
    if character and body_only:
        r["face_refs"] = ("", "body only: nothing scores the face")
    if character and face_only:
        r["body_refs"] = ("", "face only: nothing scores the body")
    elif character and ds_paths and not cfg.body_refs:
        r["body_refs"] = ("\n".join(ds_paths), "every photo that shows the person from neck to mid-thigh becomes a "
                                               "reference; the others are skipped")
    if character:
        r["crop_augment"] = (("face", "close-ups teach the face's detail; bust crops would mostly teach the build")
                             if face_only else
                             ("none", "the crops are of the face and the bust; the build is learned from the whole "
                                      "photos") if body_only else
                             ("face+bust", "close-ups for the face, head-and-shoulders crops between them and the "
                                           "full photos"))
        n_out = (data or {}).get("outliers") or 0
        r["look_warmup"] = (bool(n_out), f"{n_out} pictures are under the look filter's fence: they stay in the "
                                         "dataset but start at a lower loss weight" if n_out else
                            "no outliers in the saved look scans (the dataset's Look consistency filter)")
        subject = cfg.trigger_word or any(sp.trigger for sp in cfg.dataset_specs())
        if mgit:
            r["isolation"] = (False, "Isolation's trigger-free pass is held against the model by its noise levels, and "
                                     "Ostris MGIT has none (it hides picture codes and guesses them), so it is refused "
                                     "while DOP weight is above 0; off here to keep the defaults clean (set DOP weight "
                                     "to 0 to use Isolation's pairs)")
        elif subject and krea and cfg.network_type == "oft":
            r["isolation"] = (False, "with OFT on Krea 2 it added no likeness and went over the copy limit (one seed); "
                                     "turn it on if other people in your pictures pick up the subject's face")
        elif not cfg.finetune and "isolation" not in capabilities.rules_for(cfg.arch_name()):  # (validate refuses it)
            r["isolation"] = (bool(subject), "keeps the subject's face off other people (Fizgig: strangers reading as "
                                             "the subject 48 of 50 -> 0 of 50); about 1.5-2x the training time, and "
                                             "watch for memorised photos" if subject else
                              "needs a trigger word to isolate")
    # training
    n = (data or {}).get("images") or 0
    if n:
        counts = (data or {}).get("counts") or {}
        reps = sum(min(counts.get(sp.path, 0) * sp.repeats, sp.samples) if sp.samples > 0
                   else counts.get(sp.path, 0) * sp.repeats for sp in cfg.dataset_specs() if sp.path in counts)
        items = reps or n  # pictures per epoch, repeats counted
        crops = {"face": 0.6, "face+bust": 1.2}.get(cfg.crop_augment, 0.0)  # extra items per picture (some are skipped)
        per_epoch = items * (1 + crops)
        if reps:  # a dataset's `samples` caps its items after the crops are added
            per_epoch = sum(min(counts.get(sp.path, 0) * sp.repeats * (1 + crops), sp.samples) if sp.samples > 0
                            else counts.get(sp.path, 0) * sp.repeats * (1 + crops)
                            for sp in cfg.dataset_specs() if sp.path in counts)
        # photos per step as the trainer counts an epoch (batch 1, the wizard's recommendation, x accumulation x DP)
        per_step = max(1, int(cfg.gradient_accumulation or 1)) * (
            len(gpus) if r.get("multi_gpu", ("off",))[0] == "data_parallel" else 1)
        steps = int(min(4000, max(1000, round(per_epoch * 100, -2))))
        r["steps"] = (steps, epochs_reason(steps, per_epoch, 100, per_step) + f": {n} images"
                             + (f" x repeats = {items}" if items != n else "")
                             + (f", plus about {int(items * crops)} close-up crops" if crops else "")
                             + ("; the likeness probes can stop it earlier" if character else ""))
    else:
        r["steps"] = (2000, "a good start; check your photos for a number that fits it")
    if klein and n:
        steps = int(min(4000, max(1000, round(per_epoch * 200, -2))))
        r["steps"] = (steps, "BFL's FLUX 3 Klein recipe: 4000 steps for 20 images, about 200 epochs; here "
                             f"{epochs_reason(steps, per_epoch, 200, per_step)} ({n} images)")
    if anima and n:  # Fizgig's Anima presets: 50 epochs (30 for the official preset), every epoch saved
        steps = int(min(4000, max(1000, round(per_epoch * 50, -2))))
        r["steps"] = (steps, "Fizgig's Anima presets train 50 epochs (his character guides aim for 1000-1500 steps on "
                             f"20-30 images); here {epochs_reason(steps, per_epoch, 50, per_step)} ({n} images)")
    if ideo_character:  # about 200 steps per picture (repeats counted), 3000 to 8000 in all
        if n:
            r["steps"] = (int(min(8000, max(3000, round(items * 200, -2)))),
                          f"community reports: about 200 steps per picture ({n} images" +
                          (f" x repeats = {items}" if items != n else "") + "), 3000 to 8000 in all. A first "
                          "likeness shows at 1500-3000; tattoos and fine marks needed 5500-7000. Save often and "
                          "compare several checkpoints (not compared in RulZ AI Trainer)")
        else:
            r["steps"] = (4000, "community reports: about 200 steps per picture, 3000 to 8000 in all; check your photos "
                                "for a number that fits. Tattoos and fine marks needed 5500-7000")
    if ideo46_character:  # at 1e-5 the community's best characters ran 5000-6500 steps without overbaking
        if n:
            steps = int(min(7000, max(4000, round(per_epoch * 150, -2))))
            r["steps"] = (steps, "community runs on Ideogram 4.6 at 1e-5: no overbaking at 5000 steps, \"dead on\" at "
                                 f"6500; here {epochs_reason(steps, per_epoch, 150, per_step)} ({n} images), 4000 to "
                                 "7000. The likeness probes can stop it earlier")
        else:
            r["steps"] = (5000, "community runs on Ideogram 4.6 at 1e-5: no overbaking at 5000 steps, \"dead on\" at "
                                "6500")
    if character and zimage and not zi_turbo and not cfg.finetune:
        r["steps"] = (r["steps"][0], r["steps"][1] + ". Z-Image Base learns a face slowly: community runs at 1e-4 "
                                                     "needed 4000-5000 steps for 30 pictures, and a Base LoRA needs "
                                                     "about 1.5-2x strength on Turbo (train Turbo-bound LoRAs on "
                                                     "Turbo, with its adapter)")
    if character and cfg.arch_name() == "minimax_h3":
        r["steps"] = (r["steps"][0], r["steps"][1] + ". On H3, Ref2VA learned a face far better than FL2VA from the "
                                                     "same data (about 99% at 50 epochs); photos teach the face and "
                                                     "video clips the voice, and many photos in a voice run lost the "
                                                     "voice (community runs)")
    if character and klein:
        r["steps"] = (r["steps"][0], r["steps"][1] + ". Community: at the same settings FLUX 3 Klein learned a "
                                                     "person's identity less well than FLUX.2 Klein (several people), "
                                                     "and a Base-trained LoRA transfers less well to the distilled "
                                                     "model")
    style_key = ("zimage_turbo" if zi_turbo else "zimage_base") if zimage else cfg.arch_name()
    if goal == "style" and not cfg.finetune and style_key in STYLE_STEPS:
        lo, hi, why = STYLE_STEPS[style_key]
        if n:
            steps = int(min(hi, max(lo, round(per_epoch * 100, -2))))
            r["steps"] = (steps, f"{why}; here {epochs_reason(steps, per_epoch, 100, per_step)} ({n} images). Not "
                                 "measured in RulZ AI Trainer: compare the checkpoints' samples")
        else:
            r["steps"] = ((lo + hi) // 2 // 100 * 100, f"{why}. Not measured in RulZ AI Trainer: compare the "
                                                       "checkpoints' samples")
    if goal == "object" and not cfg.finetune and cfg.arch_name() in OBJECT_NOTES:
        r["steps"] = (r["steps"][0], r["steps"][1] + ". " + OBJECT_NOTES[cfg.arch_name()])
    if moss and goal in ("style", "object") and "sft" in (cfg.model_path or "").lower():
        r["steps"] = (r["steps"][0], r["steps"][1] + ". Train on MOSS-Image Base, not SFT: community style LoRAs "
                                                     "trained on SFT turned to a mess by about 500 steps where the "
                                                     "same run on Base had the style by 1500, and Base-trained LoRAs "
                                                     "work on SFT too (several people)")
    if cfg.arch_name() == "minimax_h3" and goal == "style":
        r["steps"] = (r["steps"][0], r["steps"][1] + ". A style trained on pictures alone learns the look but kills "
                                                     "the motion on H3 (two people, whatever the optimizer, rank or "
                                                     "adapter): put some video clips of the style in")
    if cfg.finetune:
        r["learning_rate"] = (1e-5, "a full fine-tune needs about a tenth of a LoRA's rate (Fizgig's measured 1e-5)")
        r["optimizer"] = ("adafactor", "Fizgig's measured optimizer for a fine-tune: a much smaller state than AdamW")
        if zimage:
            r["learning_rate"] = (ZIMAGE_FINETUNE_LR, "Fizgig's Z-Image fine-tune: 1e-5 changed nothing, 1e-4 was strong; Z-Image's "
                                        "weights are about three times Qwen-Image's in magnitude" + zi_note)
            r["optimizer"] = ("adafactor", "Adafactor, as Fizgig fine-tunes Z-Image: a much smaller state than AdamW"
                              + (". Train Z-Image (Base) for a fine-tune: a fine-tuned Turbo loses its 8-step "
                                 "behaviour" if zi_turbo else ""))
        if h3_image:  # after Fizgig's MiniMax H3 Image Fine-tune preset
            r["learning_rate"] = (H3_IMAGE_FINETUNE_LR, "Fizgig's pod test of an H3 Image fine-tune: 3e-5 kept the "
                                  "pictures clean but barely moved a face in 6 epochs; 5e-5 had the face by epoch 4 "
                                  "(its preset, with Adafactor). Not tested in RulZ AI Trainer yet")
            r["optimizer"] = ("adafactor", "Adafactor, as Fizgig's MiniMax H3 Image Fine-tune preset: a much smaller "
                                           "state than AdamW")
        if cfg.arch_name() in ("flux2_klein", "flux2_klein4b"):
            r["learning_rate"] = (KLEIN2_FINETUNE_LR, "community fine-tunes of FLUX.2 Klein: OneTrainer's maintainer "
                                  "found a full fine-tune learns at 1e-6 and fails at 1e-5, and a 9B fine-tune at 1e-6 "
                                  "needed about 25k steps for 250 pictures (200 epochs); 2e-6 lies between. Not tested "
                                  "in RulZ AI Trainer yet; the likeness probes stop it if it overcooks")
        if cfg.arch_name() == "minimax_h3":
            r["learning_rate"] = (1e-5, "Fizgig's measured fine-tune rate (1e-5). On H3 this is no lower than "
                                        "community LoRAs, which trained at 1e-5 to 5e-5: the CFG-distilled model "
                                        "loses its distillation fast at higher rates")
    else:
        r["optimizer"] = ("adamw8bit", "AdamW with 8-bit state: the same results as adamw with less memory")
        if cfg.optimizer not in AUTOMAGIC + SCHEDULE_FREE:  # it sets its own rate per layer type
            r["learning_rate"] = (1e-4, "the usual LoRA learning rate; go lower (5e-5) if samples look burnt or noisy")
            if qwen and cfg.network_type == "lora":
                # (a style's optimizer and rate are the Style goal's CAME pick, set further down)
                r["learning_rate"] = ((2e-4, "Fizgig's Qwen-Image 2.1 person recipe, the starting value for an object too "
                                             "(not measured on objects): rank 8 from 2e-4") if goal == "object" else
                                      (2e-4, "Fizgig's fastest-to-likeness Qwen-Image 2.1 recipe: rank 8 from 2e-4"))
            if qwen and cfg.network_type == "oft":
                r["learning_rate"] = (5e-5, "OFT on Qwen-Image 2.1 overtrained at 1e-4 with adamw8bit and with muon "
                                            "(copy over 0.6 by step 200, face likeness below the untrained model's); "
                                            "at 5e-5 it held the face and the full-body framing (one run each)")
            if klein and cfg.network_type == "lora":
                r["learning_rate"] = (1e-4, "BFL's FLUX 3 Klein recipe: 1e-4, constant after 200 warm-up steps")
                r["lr_scheduler"] = ("constant", "BFL's FLUX 3 Klein recipe")
                r["warmup_steps"] = (200, "BFL's FLUX 3 Klein recipe")
            if zimage and cfg.network_type == "lora":
                r["learning_rate"] = (1e-4, "Fizgig's Z-Image LoRA recipe: 1e-4 to 2e-4 at rank 16 (ai-toolkit also "
                                            "uses 1e-4; OneTrainer's 3e-4 is for rank 16 with alpha 1)" + zi_note)
                if character and not zi_turbo:
                    r["learning_rate"] = (2e-4, "the top of Fizgig's Z-Image range (1e-4 to 2e-4 at rank 16): on Base "
                                                "at least eight community trainers found 1e-4 never locked a face on "
                                                "or needed 1.5-3x strength, and the fixes all trained harder (higher "
                                                "rates, more steps). Not compared in RulZ AI Trainer")
            if klein2 and cfg.network_type == "lora":
                r["learning_rate"] = (1e-4, "Fizgig's Klein 9B full-model recipe (\"Old Reliable\")" + k2_note)
            if ideo46_character and cfg.network_type == "lora":
                r["learning_rate"] = (IDEO46_CHARACTER_LR, "community runs on Ideogram 4.6: AdamW8bit at 1e-4 \"burns/distorts the "
                                            "character very quickly\"; the best real-person LoRA trained AdamW at 1e-5, "
                                            "rank 128, as Ideogram's own recipe (no overbaking at 5000 steps). Not "
                                            "tested in RulZ AI Trainer yet")
            elif ideo46 and cfg.network_type == "lora":
                r["learning_rate"] = (1e-4, "Fizgig's tested Fast preset for Ideogram 4.6 used rank 16 at 1e-4 to 2e-4: "
                                            "the low end. Ideogram's own recipe is AdamW at 1e-5 with batch 48 on 8 "
                                            "GPUs. Not tested in RulZ AI Trainer yet")
        r["network_type"] = ("oft", "14 to 15 points over a plain LoRA on two seeds of one small set, face and body; "
                                    "loads in ComfyUI, not diffusers; not tested with the identity recipe's extras. "
                                    "Community OFT characters on Krea 2 were trained and used on Raw: one trainer "
                                    "found OFT breaks Krea 2 Turbo"
                             ) if character and krea else (
                             "lora", "reached likeness much sooner than LoKr in RulZ AI Trainer's tests so far, and "
                                     "loads everywhere (ComfyUI and diffusers)")
        if cfg.network_type == "lokr":
            r["lokr_factor"] = (8, "Fizgig's measured default: lower is bigger files, nothing gained above 8")
        elif cfg.network_type == "lora":
            rank = 32 if goal in ("style", "character") else 16
            r["lora_rank"] = (rank, "styles carry a lot of varied detail" if goal == "style" else
                              "the usual pick for a person: room for a face's detail" if goal == "character"
                              else "plenty for a concept; higher ranks mostly add file size")
            if qwen:
                rank = 16 if goal == "style" else 8
                r["lora_rank"] = (rank, "Fizgig's Qwen-Image 2.1 style preset" if goal == "style" else
                                  "Fizgig's Qwen-Image 2.1 person recipe, the starting value for an object too (not "
                                  "measured on objects): rank 8 held skin detail best; 16 at the same rate overcooked"
                                  if goal == "object" else
                                  "Fizgig's Qwen-Image 2.1 recipe: rank 8 held skin detail best; 16 at the same rate "
                                  "overcooked")
            if klein:
                rank = 32
                r["lora_rank"] = (rank, "BFL's FLUX 3 Klein recipe: rank 32, alpha 32")
            if mgit:
                rank = 16
                r["lora_rank"] = (rank, "ai-toolkit's template rank for Ostris MGIT is 16, alpha 16" + mg_note)
            if zimage:
                rank = 16
                r["lora_rank"] = (rank, "Fizgig's and OneTrainer's Z-Image rank 16 (ai-toolkit uses 32), alpha 16"
                                  + zi_note)
            if klein2:
                rank = 16
                r["lora_rank"] = (rank, "Fizgig's Klein 9B full-model recipe (\"Old Reliable\"): rank 16, alpha 16"
                                  + k2_note)
            if ideo46_character:
                rank = 128
                r["lora_rank"] = (rank, "community runs on Ideogram 4.6: three trainers' characters used rank 128 (two "
                                        "\"dead on\" at 5000-6500 steps; rank 32-64 got about 40% for another), as "
                                        "Ideogram's own recipe trains 128-256; alpha 128. A file of about 0.8 GB. Not "
                                        "tested in RulZ AI Trainer yet")
            elif ideo46:
                rank = 16
                r["lora_rank"] = (rank, "Fizgig's tested Fast preset for Ideogram 4.6 used rank 16 (Ideogram's own "
                                        "recipe is rank 256 on 8 GPUs, batch 48); alpha 16. Not tested in RulZ AI "
                                        "Trainer yet")
            if goal == "style" and zimage and not zi_turbo:
                rank = 64
                r["lora_rank"] = (rank, "community runs on Z-Image Base: a style stalled at about 70-75% of the look "
                                        "at rank 32 and below whatever the rate or steps, and reached about 95% at "
                                        "rank 64 (one style trainer's month of A/B tests; another saw a concept stall "
                                        "at 70% too). Fizgig's rank 16 is a character recipe. Not measured in RulZ AI "
                                        "Trainer")
            elif goal == "style" and cfg.arch_name() == "ltx2":
                rank = 64
                r["lora_rank"] = (rank, "community runs on LTX-2.3: rank 64 greatly improved the washed-out colours of "
                                        "rank-32 style LoRAs, and is the trainers' safe pick on 2.3")
            elif goal == "style" and moss:
                r["lora_rank"] = (rank, "community runs on MOSS-Image: the best-specified style LoRA was rank 32, and a "
                                        "rank-32 LoRA beat LoKr factor 4 on style sets under about 40 pictures (LoKr "
                                        "won above about 70)")
            elif goal == "style" and sdxl:
                r["lora_rank"] = (rank, "SDXL trainers use a higher rank for a style than for a person: 32 for a style "
                                        "against 4-8 for a face (community reports)")
            r["lora_alpha"] = (float(rank), "alpha equal to rank keeps the adapter's scale at 1")
    if anima and not cfg.finetune:
        if goal != "style":  # (a style's optimizer and rate are the Style goal's CAME pick, set further down)
            r["optimizer"] = ("muon", "Fizgig trains every picture model's LoRA presets on Muon, Anima's Character preset "
                                      "too (rank 16, 1e-4, 50 epochs): it takes AdamW's learning rate as it is" + an_note)
            r["learning_rate"] = (1e-4, "Fizgig's Anima Character preset: community values for characters at rank 8-16 "
                                        "are 1e-4 (the model card's light-touch 2e-5 is for style-preserving "
                                        "training)" + an_note)
        if cfg.network_type == "lora":
            r["lora_rank"] = (16, "Fizgig's Anima Character and Style presets: rank 16, alpha 16" + an_note)
            r["lora_alpha"] = (16.0, "alpha equal to rank keeps the adapter's scale at 1")
    if ideo and not cfg.finetune:
        dop = bool(cfg.isolation) and float(cfg.dop_weight or 0) > 0  # isolation trains Automagic as AdamW
        if ideo_character:
            r["network_type"] = ("lokr", "community reports: LoKr at factor 4 beat a rank-64 LoRA and factor 8 on "
                                         "moles and tattoos, with the largest file (about 1 GB). A rank 32-64 LoRA or "
                                         "factor 8 is fine for simple subjects. This trainer's LoKr is full rank in "
                                         "LyCORIS's sense (w1 a small [factor] matrix, w2 the whole rest, no low-rank "
                                         "split), the 'full rank' the reports used. Not compared in RulZ AI Trainer")
            r["lokr_factor"] = (4, "community reports: factor 4 learned moles and tattoos that factor 8 and a "
                                   "rank-64 LoRA missed (file about 1 GB); 8 for simpler subjects")
            if dop:
                r["optimizer"] = ("adamw8bit", "isolation is on, and the trainer trains Automagic as AdamW then (its "
                                               "pull-back drives Automagic's rate to the floor): AdamW8bit at 5e-5 to "
                                               "8e-5 is the community's setting for it (1e-4 was borderline, 2e-4 "
                                               "destroyed a model by step 1500)")
                r["learning_rate"] = (5e-5, "community reports: AdamW8bit 5e-5 to 8e-5 on Ideogram 4; 1e-4 borderline, "
                                            "2e-4 destroyed a model by step 1500. With Automagic the start is 1e-5")
            else:
                r["optimizer"] = ("automagic3", "the most repeated Ideogram 4 character setup (community reports; "
                                                "AdamW8bit 5e-5 to 8e-5 is the alternative). It tunes its own rate, "
                                                "so it suits a small set; on hundreds of images it climbed far too "
                                                "high. With isolation on the trainer trains AdamW instead")
                r["learning_rate"] = (1e-5, "the start rate (Automagic raises it itself): community reports say a "
                                            "higher start bakes in artifacts. Min lr stays at 2e-5, which is not "
                                            "below the start, so the trainer lowers the floor to a fifth of it: "
                                            "2e-6 (the rate can sink to there)")
        elif goal == "style":
            r["optimizer"] = ("adamw8bit", "AdamW learned a style on Ideogram 4 where Automagic 3 did not (one "
                                           "community report)")
            r["learning_rate"] = (5e-5, "community reports: AdamW8bit 5e-5 to 8e-5, and the trainers with the most "
                                        "Ideogram 4 runs start a style at 5e-5 (1e-4 burnt characters, 2e-4 destroyed a "
                                        "model by step 1500)")
        elif goal == "object" and cfg.optimizer not in AUTOMAGIC + SCHEDULE_FREE:  # (they set their own rate)
            r["learning_rate"] = (5e-5, "community reports on Ideogram 4: 1e-4 is borderline (it burnt characters) and "
                                        "2e-4 destroyed a model by step 1500, so an object starts at 5e-5 too; a car "
                                        "LoRA had 90% of its detail by 500 steps")
    if ideo46_character and (vram is None or vram >= 22):  # (a 24 GB card reports a little under 24)
        r["optimizer"] = ("adamw", "plain AdamW (not 8-bit), as Ideogram's 4.6 recipe and the best community "
                                   "character run trained at 1e-5 (8-bit state rounds such small steps more); it "
                                   "takes more memory, so a card under 22 GB keeps adamw8bit. Not tested in RulZ AI Trainer yet")
    elif ideo46 and not cfg.finetune:
        r["optimizer"] = ("adamw8bit", "AdamW with 8-bit state, as Ideogram's recipe uses AdamW and Fizgig's Fast preset "
                                       "trained Ideogram 4.6 at 1e-4 to 2e-4; not tested in RulZ AI Trainer yet")
    if moss and not cfg.finetune and cfg.optimizer not in AUTOMAGIC:  # AdamW-style decay: a fine-tune has none
        r["weight_decay"] = (1e-4, "MOSS-Image users ran 5e-5 to 2e-4 (the trainer's default is 0.01): 1e-4 is the "
                                   "middle; community values, not compared in RulZ AI Trainer")
    if anima:  # (also for a style: Fizgig's Anima Style preset trains the same timesteps as the Character one)
        r["timestep_sampling"] = ("reference", "logit-normal timesteps, unshifted: what diffusion-pipe, sd-scripts and "
                                               "Fizgig train Anima on (the shift of 3 is the sampler's only)")
        r["timestep_shift"] = (1.0, "leave it at 1: this setting would be applied on top of the reference draw")
    elif mgit:
        r["timestep_sampling"] = ("reference", "ostris' own recipe for Ostris MGIT: the share of picture codes hidden is "
                                               "drawn evenly, and now and then (First-step chance, 10%) every code is "
                                               "hidden, as in generation's first step" + mg_note)
        r["timestep_shift"] = (1.0, "leave it at 1: the reference draw is the model's own (ai-toolkit trains it with "
                                    "shift 1)")
    elif ideo46:
        r["timestep_sampling"] = ("reference", "Ideogram's official 4.6 recipe (diffusers' trainer): logit-normal, mean 1 "
                                               "shifted by the picture's size, std 1. Not compared with other "
                                               "samplers in RulZ AI Trainer")
        r["timestep_shift"] = (1.0, "leave it at 1: the reference timesteps already shift by the picture's size, and "
                                    "this setting would be applied on top of it")
    elif goal == "style":
        r["timestep_sampling"] = ("logsnr", "spends most steps at very high noise, where an art style is learned "
                                            "(the style-friendly sampler)"
                                  + ("; on MOSS-Image a high-noise bias was the key to a style for three community "
                                     "trainers (one style set with very uneven compositions morphed with it: try "
                                     "logit_normal then)" if moss else
                                     "; on FLUX.2 Klein styles learned much faster with a higher timestep shift "
                                     "(shift 5.5 against 1 on one style; about 50 runs at shift 1 never got there, "
                                     "shift 3 fixed it), which tilts the same way" if klein2 else ""))
    elif sdxl:
        r["timestep_sampling"] = ("reference", "the model's own uniform DDPM timesteps, as OneTrainer, ai-toolkit and "
                                               "Fizgig train SDXL (logit-normal draws noise levels it was not trained on)")
    elif klein2:
        r["timestep_sampling"] = ("reference", "Fizgig's flux2_shift for Klein: logit-normal, shifted by the image size")
    elif zimage:
        r["timestep_sampling"] = ("reference", "logit-normal draws with Z-Image's own shift of 3 built in (Fizgig; "
                                               "ai-toolkit and Tongyi use shift 3 too)")
        r["timestep_shift"] = (1.0, "leave it at 1: the reference timesteps already carry Z-Image's shift of 3, and "
                                    "this setting would be applied on top of it")
    elif wan22:
        r["timestep_sampling"] = ("reference", "ai-toolkit's Wan 2.2 training draws: sigmoid of a normal draw, centred "
                                               "on the middle noise levels (the shift of 5 is the sampler's only)")
        r["timestep_shift"] = (1.0, "leave it at 1, as ai-toolkit trains Wan 2.2")
    elif wan22_14b:
        r["timestep_sampling"] = ("reference", "noise levels drawn evenly inside each expert's range (ai-toolkit's "
                                               "Wan 2.2 A14B method)")
        r["timestep_shift"] = (1.0, "leave it at 1: each expert draws inside its own noise range")
    elif ltx:
        label = "LTX-2.5" if ltx25 else "LTX-2.3"
        r["timestep_sampling"] = ("reference", "Lightricks' shifted logit-normal timesteps: shifted by the clip's "
                                               "video token count and shared with audio")
        r["timestep_shift"] = (1.0, f"leave it at 1: the reference timesteps already carry {label}'s token-count shift")
    elif moss and character:  # over the identity recipe's logit_normal (the wizard applies it: MODEL_WIZARD_AUTO)
        r["timestep_sampling"] = ("reference", "MOSS-Image's own high-noise training curve (sigma = 1 - sigmoid(Z), Z "
                                               "~ N(-1.09, 0.95), median sigma about 0.75). Community: the best posted "
                                               "MOSS character result came from a high-noise bias; not compared with "
                                               "logit_normal in RulZ AI Trainer")
        r["timestep_shift"] = (1.0, "leave it at 1: the reference curve is already MOSS's own, and this setting would "
                                    "be applied on top of it")
    elif ideo_character:  # the identity recipe's logit_normal, named
        r["timestep_sampling"] = ("logit_normal", "the closest to AI Toolkit's 'weighted' timesteps most Ideogram 4 "
                                                  "character trainers used (a bell around the middle noise levels). "
                                                  "Others reported linear or sigmoid, which is disputed, and none "
                                                  "was compared in RulZ AI Trainer. Resolution shift stays on, as "
                                                  "Ideogram's sampler shifts by size; 'reference' is Ideogram's own "
                                                  "documented curve")
    elif not character:  # the identity recipe sets logit_normal itself
        r["timestep_sampling"] = ("logit_normal", "the default: most steps at middle noise, fewer at the extremes")
    sampling = r["timestep_sampling"][0] if "timestep_sampling" in r else cfg.timestep_sampling
    if goal != "style" and sampling != "reference" and (fibo or krea or qwen or klein or ideo
                                                         or cfg.arch_name() == "moss_image"):
        r["resolution_shift"] = (True, "shifts the noise levels by the picture's size, as the model's sampler does: "
                                       "OneTrainer's community finds 1024 px learns slowly without a higher shift, "
                                       "and BFL's samplers shift by size too")
    r["batch_size"] = (1, "small batches with more steps beat large batches for LoRAs"
                       + ("; on Ideogram 4 batches above 1 spiked memory and trained oddly (community reports)"
                          if ideo else "")
                       + ("; Ideogram's own 4.6 recipe uses batch 48 on 8 GPUs, which one card cannot do" if ideo46
                          else ""))
    if zimage:  # (a Turbo fine-tune keeps its adapter since 4.86.0, as Fizgig)
        if zi_turbo:
            r["adapter_mode"] = ("auto", "Fizgig's Z-Image Turbo training adapter (on while the LoRA trains, off for "
                                         "samples, never saved): the model is distilled, and the adapter lets a LoRA "
                                         "train like Base. Fizgig's A/B on a 170-photo character set: none 54.8 "
                                         "likeness, ostris v2 72.3, Fizgig's 78.1")
        else:
            r["adapter_mode"] = ("none", "Z-Image Base is not distilled: it needs no training adapter")
    if qwen:
        r["adapter_mode"] = ("auto", "Fizgig's training adapter: without one Qwen-Image 2.1 LoRAs collapse into "
                                     "texture or wobble part-way (likeness 77 with it, 56 without)"
                             + ("; a fine-tune keeps it on too, as Fizgig's trainer does (not measured on a "
                                "fine-tune)" if cfg.finetune else ""))
    if krea:
        r["target_text_fusion"] = (True, "the attention + feed-forward recipe leaves Krea's text fusion under-trained: "
                                         "Fizgig measured 2-7 likeness points from boosting it on finished LoRAs")
        r["target_attn_gate"] = (True, "Krea's own LoRAs train the attention output gate too")
    if character and "region_weights" not in capabilities.rules_for(cfg.arch_name()):
        r["region_weights"] = (True, "the best measured single setting for face likeness")
    # saving and samples
    total = int(cfg.steps or 2000)
    every = max(100, int(round(total / 8 / 50)) * 50)
    r["save_every"] = (every, f"about 8 checkpoints over {total} steps to choose from afterwards")
    if klein:
        every = 250
        r["save_every"] = (every, "BFL's FLUX 3 Klein recipe: a checkpoint every 250 steps to choose from")
    saves = total // max(1, int(cfg.save_every or every))  # with the save interval as it is now
    r["keep_checkpoints"] = ((0, f"{saves} small files at most: keep them all to compare") if saves <= 10 else
                             (8, f"{saves} checkpoints would pile up: delete all but the newest 8 as you go"))
    if ideo_character:  # results are not monotonic: some middle checkpoints fail while their neighbours are fine
        every = 250
        r["save_every"] = (every, "community reports: checkpoints are not monotonic (some middle ones fail while "
                                  "neighbours are fine; overtraining shows as artifacts and baked colour, not "
                                  "collapse), so save often and compare several")
        saves = total // max(1, int(cfg.save_every or every))
        r["keep_checkpoints"] = ((0, f"{saves} files at most (a factor-4 LoKr is about 1 GB each): keep them all to "
                                     "compare") if saves <= 12 else
                                 (12, f"{saves} checkpoints of about 1 GB each would pile up: keep the newest 12"))
    r["lora_ema"] = (0.98, "measured by Fizgig: 5 likeness points above no average late in a run, with half the swing "
                           "between checkpoints; longer averages (0.995) lag behind")
    r["sample_every"] = (every, "a sample set at every checkpoint shows which one to keep")
    # these are step counts: where the user counts that interval in epochs, no suggestion is made
    if cfg.save_every_unit == "epochs":
        r.pop("save_every", None)
        r.pop("keep_checkpoints", None)  # (its count of checkpoints reads the interval as steps)
    if cfg.sample_every_unit == "epochs":
        r.pop("sample_every", None)
    fam = cfg.arch_name()
    if krea_turbo:
        r["sample_steps"] = (8, "Krea 2 Turbo is an 8-step distill")
        r["sample_cfg"] = (1.0, "Turbo samples without guidance")
    elif klein_distilled:
        r["sample_steps"] = (16, "the distilled FLUX 3 Klein (your sampling model) is a 16-step flow map")
        r["sample_cfg"] = (1.0, "the distilled Klein samples without guidance")
    elif klein2_distilled:
        r["sample_steps"] = (4, "the distilled FLUX.2 Klein that renders your previews is a 4-step model")
        r["sample_cfg"] = (1.0, "the distilled Klein samples without guidance")
    elif anima_turbo:
        r["sample_steps"] = (ANIMA_TURBO_SAMPLE[0], "Anima Turbo (the previews' model) is made for 8-12 steps (the card): 10")
        r["sample_cfg"] = (ANIMA_TURBO_SAMPLE[1], "Turbo samples without guidance (the card: CFG 1)")
    elif anima:
        r["sample_steps"] = (20, "the community finds 16-20 steps enough on Anima (the card: 30-50)")
        r["sample_cfg"] = (4.5, "about 4.5: below 2 washes out, above about 7 oversaturates (Fizgig); the card says 4-5, "
                                "with its negative prompt")
    elif mgit:
        steps, guidance = ARCH_FULL_SAMPLE["ostris_mgit"]
        r["sample_steps"] = (steps, "ai-toolkit's Ostris MGIT preview setting: 30 steps (it fills in the picture's "
                                    "codes over the steps)")
        r["sample_cfg"] = (guidance, "ai-toolkit's Ostris MGIT guidance 3.5 (CFG 1 would be guidance off)")
    elif zimage and zi_turbo:
        r["sample_steps"] = (8, "Z-Image Turbo is an 8-step distill (shift 3)")
        r["sample_cfg"] = (1.0, "Turbo samples without guidance")
    elif zimage:
        r["sample_steps"] = (30, "AI Toolkit's Z-Image Base template samples 30 steps and users run 30-40 with a LoRA "
                                 "(ComfyUI's template 25; Tongyi's own run 28-50)")
        r["sample_cfg"] = (4.0, "the Z-Image template's CFG 4 for Base, with a negative prompt")
    elif wan22:
        r["sample_steps"] = (40, "Wan 2.2 TI2V-5B flow-match Euler preview (shift 5.0; Wan's own pipeline uses UniPC)")
        r["sample_cfg"] = (5.0, "Wan 2.2 TI2V-5B guidance scale (5.0)")
    elif ideo46:  # no turbo LoRA exists; the released model renders in 12 steps without guidance
        r["sample_steps"] = (12, "Ideogram samples Ideogram 4.6 in 12 steps (its V4_6_TURBO_12 preset); no turbo LoRA "
                                 "exists, the model is already few-step")
        r["sample_cfg"] = (1.0, "Ideogram samples 4.6 without guidance (CFG 1): the negative prompt is not used at CFG 1")
    elif klein2_4b and cfg.turbo_lora in ("auto", ""):  # no turbo LoRA exists for Klein 4B
        r["sample_steps"] = (50, "the diffusers Klein pipeline's 50 steps for Klein 4B Base (the distilled Klein 4B as "
                                 "the sampling model takes 4)")
        r["sample_cfg"] = (4.0, "the Klein pipeline's guidance 4.0 for Base; it has no guidance embedding, CFG is all "
                                "that steers it")
    elif klein2 and cfg.turbo_lora in ("auto", ""):  # auto has no turbo LoRA for Klein 9B (config.ARCH_TURBO)
        steps, guidance = ARCH_FULL_SAMPLE["flux2_klein"]
        r["sample_steps"] = (steps, "Fizgig's preview steps on Klein Base (the distilled Klein as the sampling model takes "
                                    "4)")
        r["sample_cfg"] = (guidance, "Fizgig's preview CFG on Klein Base, with a negative prompt; it has no guidance "
                                     "embedding, CFG is all that steers it")
    elif klein and cfg.turbo_lora in ("auto", ""):  # no turbo LoRA for Klein
        r["sample_steps"] = (50, "BFL samples Klein Base at 50 steps (about 2.5 min per 1 MP preview on a 16 GB card; "
                                 "the distilled Klein as the sampling model takes 16 steps)")
        r["sample_cfg"] = (3.5, "BFL's guidance 3.5 for Klein Base (the same convention here)")
    elif cfg.samples_on_distilled_model() and fam in ARCH_TURBO:
        r["sample_steps"] = (ARCH_TURBO[fam]["steps"], "what the model's Turbo checkpoint is distilled for")
        r["sample_cfg"] = (1.0, "Turbo samples without guidance")
    elif cfg.turbo_lora == "auto" and fam in ARCH_TURBO:
        t = ARCH_TURBO[fam]
        r["sample_steps"] = (t["steps"], f"what {Path(t['file']).name}, the model's turbo LoRA, is made for")
        r["sample_cfg"] = (t["cfg"], "a turbo LoRA samples without guidance")
    elif wan22_14b and (cfg.turbo_lora or cfg.turbo_lora_2 not in ("", "auto")):  # a Lightning file path
        r["sample_steps"] = (4, "Wan 2.2 Lightning (the 4-step LoRAs) samples in 4 steps")
        r["sample_cfg"] = (1.0, "Lightning samples without guidance (CFG 1)")
    elif cfg.turbo_lora:
        r["sample_steps"] = (8, "most turbo LoRAs are 8-step distills; match yours")
        r["sample_cfg"] = (1.0, "distilled turbo LoRAs sample without guidance")
    elif krea:
        r["sample_steps"] = (28, "Krea's pipeline samples Raw at 28 steps")
        r["sample_cfg"] = (5.5, "Krea's guidance 4.5 for Raw, in this trainer's convention (1 = off)")
    elif fibo:
        r["sample_steps"] = (30, "Bria samples dev at 50 steps; 20-30 is plenty for previews")
        r["sample_cfg"] = (5.0, "Bria's guidance scale for FIBO 2.0 dev")
    elif qwen:
        r["sample_steps"] = (25, "ComfyUI's Qwen-Image 2.1 template (the diffusers pipeline: 40)")
        r["sample_cfg"] = (1.0, "Qwen-Image 2.1 is meant to be sampled without guidance")
    elif ideo:
        r["sample_steps"] = (20, "Ideogram's V4_DEFAULT_20 preset (V4_QUALITY_48 for its best). Samples only approximate "
                                 "Ideogram's pipeline: judge final checkpoints in ComfyUI")
        r["sample_cfg"] = (7.0, "Ideogram's guidance 7 (the last steps drop to 3 by themselves, as in its presets)")
    elif ltx:
        label = "LTX-2.5" if ltx25 else "LTX-2.3"
        r["sample_steps"] = (30, f"{label} full schedule (without Lightricks' distilled turbo LoRA)")
        r["sample_cfg"] = (3.0, f"{label} video guidance scale 3.0 (audio guidance is 7.0)")
    elif wan22_14b:
        if wan22_14b_i2v:
            r["sample_steps"] = (40, "Wan 2.2 I2V-A14B full schedule (shift 5, without Lightning turbo LoRA)")
            r["sample_cfg"] = (3.5, "Wan 2.2 I2V-A14B guidance scale 3.5 (both experts)")
        else:
            r["sample_steps"] = (40, "Wan 2.2 T2V-A14B full schedule (shift 12, without Lightning turbo LoRA)")
            r["sample_cfg"] = (4.0, "Wan 2.2 T2V-A14B guidance scale 4.0 (high) / 3.0 (low)")
    elif moss:
        steps, guidance = ARCH_FULL_SAMPLE["moss_image"]
        r["sample_steps"] = (steps, "community: about 25 steps for MOSS-Image Base (the turbo LoRA's 12 render faster)")
        r["sample_cfg"] = (guidance, "community: CFG 3.5-4 on Base; at 2.5 good LoRAs look broken")
    else:
        r["sample_steps"] = (20, "the reference MOSS-Image sampler")
        r["sample_cfg"] = (3.0, "the reference MOSS-Image guidance scale")
    if anima_turbo:
        r["sample_model_path"] = ("circlestone-labs/Anima-Turbo", "previews and probes render on Anima Turbo (4.0 GB, "
                                  "downloaded), where the model card says to generate and where Fizgig renders by "
                                  "default; your LoRA, trained on Base, is copied onto it. Its text is cached separately "
                                  "(Turbo's adapter is not Base's). Clear it to preview on Base")
    elif anima_big:
        r["sample_model_path"] = ("", "Anima 2.9B has no Turbo: previews render on 2.9B itself (a 28-block Turbo cannot "
                                      "carry a 40-block LoRA)")
    if (fam in ARCH_SAMPLE_MODEL and not cfg.finetune and cfg.turbo_lora in ("auto", "") and not cfg.sample_model_path
            and not cfg.samples_on_distilled_model()):
        r["sample_model_path"] = (ARCH_SAMPLE_MODEL[fam]["path"], "previews and probes render on the distilled Klein in 4 "
                                  "steps at CFG 1 (about 9 GB, downloaded; accept its license on Hugging Face first), as "
                                  "Fizgig does by default; your LoRA, trained on Base, is copied onto it. Leave it empty "
                                  "to preview on Base: 40 steps at CFG 4.5")
    if mgit:
        r["turbo_mode"] = ("none", "Ostris MGIT has no turbo LoRA: previews and probes render on the model itself, 30 "
                                   "steps at CFG 3.5")
    if ideo:
        r["turbo_mode"] = ("none", "community reports: Ideogram 4's turbo LoRA at CFG 1 wrecks character LoRAs, so "
                                   "previews and probes render the full 20 steps at guidance 7. The guidance pass "
                                   "runs on the model you train, not Ideogram's separate unconditional model, so "
                                   "samples only approximate: judge final checkpoints in ComfyUI with the LoRA on both "
                                   "models (main 1.0, unconditional about 0.2-0.5)")
    if moss:
        r["sample_skip_layer"] = (-1, "off: the trainer trains block 22 (all blocks, with none picked), and skipping "
                                      "layer 22 in the negative branch while sampling strips that likeness (community "
                                      "report). Only acts with guidance above 1, i.e. without the turbo LoRA")
    if character:
        if cfg.probe_every_unit != "epochs":  # (25 is a step count)
            r["probe_every"] = (25, "frequent quick checks give the best-checkpoint and early-stop decisions enough points")
        # (a Klein fine-tune ignores the sampling model: klein2_distilled)
        distilled = klein2_distilled if klein2 else cfg.samples_on_distilled_model()
        if turbo_lora_applies(cfg) or distilled or anima_turbo:
            r["probe_steps"] = (r["sample_steps"][0], "fast probes with the turbo model" if (distilled or anima_turbo)
                                else "fast probes with the turbo LoRA")
            r["probe_cfg"] = (1.0, "turbo models sample without guidance")
        else:
            r["probe_steps"] = (r["sample_steps"][0], "without a turbo LoRA a probe needs the full sampler steps")
            r["probe_cfg"] = (r["sample_cfg"][0], "without a turbo LoRA a probe needs normal guidance")
        face_p, body_p = PRESET_PROBE_PROMPTS["identity"]
        subject = run_trigger(cfg) or "the character"
        r["probe_face_prompt"] = (("", "body only: nothing scores the face") if body_only else
                                  (face_p.format(trigger=subject), "a plain headshot scores the face reliably"))
        r["probe_body_prompt"] = (("", "face only: each probe renders the headshot alone, in half the time")
                                  if face_only else
                                  (body_p.format(trigger=subject), "an upright full-body shot scores the build"))
    if plan_swap:  # the form's adapter counts too (with the weight average picked above): a big one swaps more
        picks = adapter_overrides(r)
        quant = r.get("transformer_quant", (cfg.transformer_quant,))[0]
        # a comparable finished run of the user's own beats the count (MiniMax H3's families plan below)
        measured, recorded = (None, False) if cfg.arch_name() in H3_PLAN_FAMILIES else swap_lookup(cfg, vram, quant, r)
        extra = adapter_extra_gb(cfg, picks)
        swap, saved, tight = block_swap_fit(cfg, vram, quant, extra)
        thin = thinning_extra_gb(cfg)
        counted = (f" (counting {extra - thin:.1f} GB more for {adapter_words(cfg, picks)} than a default rank-16 "
                   "LoRA's" if extra - thin >= 0.1 else "")
        if thin > 0:
            counted += (f"{'; ' if counted else ' ('}+{thin:.0f} GB for the background left out (Windows)")
        counted += ")" if counted else ""
        if measured is not None:
            r["block_swap"] = (measured["swap"], measured_reason(measured, vram))
        elif swap:
            r["block_swap"] = (swap, f"the model and a step's memory do not fit {vram:.0f} GB{counted}: {swap} blocks' "
                                     f"frozen weights ({saved:.1f} GB) wait in system RAM and stream in as each block "
                                     "runs" + ("; even so the fit is tight: a smaller adapter, a lighter optimizer or "
                                               "a smaller quantization leaves room" if tight else ""))
        else:
            r["block_swap"] = (0, f"the model fits {vram:.0f} GB as it is{counted}; swapping only slows the steps")
        if measured is None and recorded:
            r["block_swap"] = (r["block_swap"][0], r["block_swap"][1] + ESTIMATED_NOTE)
    if cfg.arch_name() == "minimax_h3":
        h3_recommendations(cfg, r, goal, gpus, vram, character, swap_lookup=swap_lookup)
    elif cfg.arch_name() == "p_h3_image":
        ph3_recommendations(cfg, r, goal, gpus, vram, character, swap_lookup=swap_lookup)
    elif cfg.arch_name() == "minimax_h3_image":
        h3image_recommendations(cfg, r, goal, gpus, vram, character, swap_lookup=swap_lookup)
    if goal == "style" and not cfg.finetune and cfg.arch_name() in STYLE_CAME_FAMILIES:
        if zimage and not zi_turbo:  # Fizgig's exception: CAME at 5e-5 learned no style on Z-Image Base
            r["optimizer"] = ("muon", "Fizgig's Z-Image Base Style preset keeps Muon: in his papercut test CAME at 5e-5 "
                                      "learned no style on Base (its Style preset moved to CAME for the other models)"
                              + zi_note)
            r["learning_rate"] = (1.5e-4, "Fizgig's Z-Image Base Style preset rate, 1.5e-4 with Muon (it takes AdamW's "
                                          "learning rate as it is)" + zi_note)
        else:
            why = STYLE_CAME_EVIDENCE.get(cfg.arch_name())
            r["optimizer"] = ("came", "Fizgig's Style presets train on CAME at a fixed 5e-5 for this model"
                              + (f" (his papercut test, 8 pictures: {why})" if why else
                                 " (his papercut test on 8 pictures ran on MOSS-Image, Anima, SDXL and the H3 models; "
                                 "the same preset covers this one)")
                              + STYLE_CAME_CAVEAT)
            r["learning_rate"] = (STYLE_CAME_LR, "Fizgig's Style preset rate, fixed at 5e-5 for CAME: its steps run "
                                                 "larger than AdamW's at the same rate (4 to 30 times on his "
                                                 "LoRA-shaped test), so AdamW's 1e-4 can overtrain"
                                  + (" (the Anima model card's own light-touch rate is 2e-5)" if anima else "")
                                  + (an_note if anima else ""))
    if wan22_14b:
        r["optimizer"] = ("adamw8bit", "AdamW8bit is ai-toolkit's documented choice for Wan 2.2 A14B. Keel is "
                                       "allowed and keeps a sensitivity reference per expert, but is untested on "
                                       "A14B")
    preview_recommendations(cfg, r, character, anima_big)
    return r


def preview_recommendations(cfg: TrainConfig, r: dict, character: bool, anima_big: bool) -> None:
    """Under a preview recipe (preview_recipe "fizgig"), the sample and probe values of a family it changes, over the
    ones above: rules.preview_defaults, which the form's own rules move by, so the two agree. A recommendation that
    already says the same value keeps its reason."""
    fam = cfg.arch_name()
    entry = preview_recipe_for(fam, cfg.preview_recipe)
    if not entry:
        return

    def put(key, value, reason):
        if key not in r or r[key][0] != value:
            r[key] = (value, reason)

    path = (cfg.sample_model_path or "").strip()
    model = preview_sample_model(fam, cfg.preview_recipe)
    # (a fine-tune ignores the sampling model)
    trained = copy.copy(cfg)
    if cfg.finetune:
        trained.sample_model_path = ""
    distilled = trained.samples_on_distilled_model()
    turbo = entry.get("turbo", {})
    own_turbo = cfg.turbo_lora not in ("", "auto")  # a file of the user's: its steps are as recommended above
    # a Turbo sampling model of the user's in a family without one here (Krea-2-Turbo) keeps its own 8 steps
    if not (distilled and model is None) and not (own_turbo and turbo):
        want = preview_defaults(fam, cfg.preview_recipe, cfg.turbo_lora != "", distilled and model is not None)
        if distilled and model is not None:
            why = "Fizgig's preview steps and CFG on the distilled model that renders them"
        elif cfg.turbo_lora and turbo:
            why = "Fizgig's preview steps and CFG with the model's turbo LoRA"
        else:
            why = "Fizgig's preview steps and CFG on the model itself"
        put("sample_steps", want["sample_steps"], why)
        put("sample_cfg", want["sample_cfg"], why)
    if not own_turbo:
        if entry.get("turbo_off"):
            r["turbo_mode"] = ("none", "Fizgig previews this model without a turbo LoRA")
        elif turbo:
            r["turbo_mode"] = ("auto", "Fizgig previews this model with its turbo LoRA")
        if "strength" in turbo:
            r["turbo_lora_strength"] = (turbo["strength"], "the turbo LoRA strength Fizgig previews at")
    if "sample_lora" in entry and cfg.sample_lora == "auto":
        r["sample_lora_strength"] = (entry["sample_lora"]["strength"], "the sampling LoRA strength Fizgig previews at")
    if "model" in entry:
        wanted = (not path and not distilled and not cfg.finetune and not own_turbo and not anima_big)
        if wanted or (path == model["path"] and not cfg.finetune):
            gated = (" (gated: accept its license on huggingface.co/black-forest-labs/flux-3-image-klein first)"
                     if fam == "flux3_klein" else "")
            r["sample_model_path"] = (model["path"], f"previews and probes render on {Path(model['path']).name} in "
                                      f"{model['steps']} steps at CFG {model['cfg']:g}, as Fizgig's do{gated}; your "
                                      "LoRA, trained on the base model, is copied onto it")
        elif not anima_big:
            r.pop("sample_model_path", None)
    if fam == "moss_image":
        put("sample_skip_layer", TrainConfig.sample_skip_layer,
            "Fizgig's preview setting: without the turbo LoRA the pass without the prompt skips layer 22 (with it, "
            "none is skipped)")
    if character:
        for key, source in (("probe_steps", "sample_steps"), ("probe_cfg", "sample_cfg")):
            r[key] = (r[source][0], "the probes render as the samples do")
        r["probe_size"] = (preview_probe_size(fam, cfg.preview_recipe), "Fizgig's preview size")


def h3image_recommendations(cfg: TrainConfig, r: dict, goal: str | None, gpus: list[dict], vram: float | None,
                            character: bool, *, swap_lookup: Callable | None = None) -> None:
    """MiniMax-H3-Image: H3's recipe and memory plan (the same pruned 21 GB transformer and the same text encoder),
    with its own files, adapter and 6-step sampling (ai-toolkit's MiniMax-H3-Image defaults). Estimates, not
    measurements: nothing has been trained on it here."""
    h3_recommendations(cfg, r, goal, gpus, vram, character, swap_lookup=swap_lookup)
    if cfg.model_source == "files":
        r["model_file_quant"] = ("int8_convrot", "Comfy-Org's pruned int8 file (21.0 GB): the attention and "
                                                 "feed-forward layers the LoRA trains are the full model's (the 4-bit "
                                                 "w4a8 file is a smaller download that takes the same memory, at "
                                                 "lower precision)")
    r["resolutions"] = ([1.0], "1 MP: 1024 image tokens a step (a token covers 32 x 32 px). The model itself renders "
                               "at 4 MP and up, 4096 tokens a step: train higher if your photos are that large")
    r["timestep_sampling"] = ("reference", "only the 6 noise levels the model samples at, picked evenly, each "
                                           "through its own output head, as ai-toolkit trains MiniMax-H3-Image (the "
                                           "other choices train at noise levels its sampling never uses)")
    r["adapter_mode"] = ("auto", "Fizgig's MiniMax-H3-Image training adapter: the model is step- and "
                                 "guidance-distilled, and without it Fizgig's LoRAs drew people as caricatures"
                         + ("; a fine-tune keeps it on too, as Fizgig fine-tunes this model" if cfg.finetune else ""))
    if is_undistill_adapter(cfg.training_adapter):  # set by path: followed, with the noise levels it is made for
        r["adapter_mode"] = ("file", "your file is circlestone-labs' undistill adapter: with it the model trains at "
                                     "any noise level (not yet compared with Fizgig's adapter, the default, in RulZ "
                                     "AI Trainer)")
        r["timestep_sampling"] = ("logit_normal", "what diffusion-pipe trains the undistill adapter with (mean 0, "
                                                  "std 1), each noise level through the output head whose interval "
                                                  "holds it")
        r["timestep_shift"] = (1.0, "leave it at 1, as diffusion-pipe trains with the undistill adapter")
    r["sample_steps"] = (6, "MiniMax-H3-Image's own 6-step schedule (one output head per step)")
    r["sample_cfg"] = (1.0, "MiniMax-H3-Image is guidance-distilled: no CFG")
    # community reports (banodoco Discord), not measured here: the model is tuned for 16 MP and renders badly at 1 MP
    r["sample_mp"] = (16.0, "the model is tuned for 16 MP (4096 x 4096) and renders badly at 1 MP; saved at half size")
    r["sample_downscale"] = (2, "samples are saved at half the width and height (4096 -> 2048), each pixel the "
                                "average of 2 x 2 rendered ones")
    if character:
        r["probe_steps"] = (6, "the probes sample as the previews do")
        r["probe_cfg"] = (1.0, "MiniMax-H3-Image is guidance-distilled: no CFG")
        r["probe_size"] = (2048, "the model renders badly at 1 MP and below: probes render at 2048 and are saved and "
                                 "scored at 1024")


def ph3_recommendations(cfg: TrainConfig, r: dict, goal: str | None, gpus: list[dict], vram: float | None,
                        character: bool, *, swap_lookup: Callable | None = None) -> None:
    """P-H3-Image: H3's recipe and memory plan (the same pruned 21 GB transformer), with its own files, adapter and
    8-step sampling (ai-toolkit's P-H3-Image defaults; estimates, not measurements)."""
    h3_recommendations(cfg, r, goal, gpus, vram, character, swap_lookup=swap_lookup)
    if cfg.model_source == "files":
        r["model_file_quant"] = ("int8_convrot", "PrunaAI's int8 file (21.2 GB): already pruned, with Pruna's LoRA "
                                                 "merged in; the attention and feed-forward layers the LoRA trains "
                                                 "are the full model's")
        r["text_encoder_file_quant"] = ("int8_convrot", "the 5.1 GB int8 Qwen3-VL-4B (with its text connector): it "
                                                        "caches the captions first, then unloads")
    r["text_encoder_device"] = ("auto", "the small Qwen3-VL-4B fits one card")
    r["timestep_sampling"] = ("reference", "H3's own: one uniform base time per step on the shift-12 curve, as "
                                           "ai-toolkit trains P-H3-Image")
    r["adapter_mode"] = ("auto", "ostris' P-H3-Image training adapter (what ai-toolkit trains it with): the model "
                                 "is step- and guidance-distilled, and a LoRA trained on it bare drifts"
                         + ("; a fine-tune keeps it on too, as on the other H3 models" if cfg.finetune else ""))
    r["sample_steps"] = (8, "P-H3-Image's own 8-step sigma grid (it is distilled for 8 steps)")
    r["sample_cfg"] = (1.0, "P-H3-Image is guidance-distilled: no CFG")
    if character:
        r["probe_steps"] = (8, "the probes sample as the previews do")
        r["probe_cfg"] = (1.0, "P-H3-Image is guidance-distilled: no CFG")


def h3_recommendations(cfg: TrainConfig, r: dict, goal: str | None, gpus: list[dict], vram: float | None,
                       character: bool, *, swap_lookup: Callable | None = None) -> None:
    """MiniMax H3's own settings over the generic ones (musubi-tuner's and DiffSynth-Studio's H3 recipes; the memory
    figures are estimates from Comfy-Org's file sizes, not measurements). swap_lookup: as wizard_recommendations'."""
    swap_lookup = swap_lookup or measured_swap
    n_gpus = len(gpus)
    if cfg.model_source == "files":
        r["model_file_quant"] = ("pruned_int8_convrot", "Comfy-Org's pruned int8 file (21.0 GB): the 13B AdaLN "
                                                        "parameters are a small precomputed table, the attention and "
                                                        "feed-forward layers the LoRA trains are the full model's")
        r["text_encoder_file_quant"] = (("int8_convrot", "the 27.1 GB int8 Qwen3-VL-32B spreads over both cards for the "
                                                         "caption caching, then unloads") if n_gpus >= 2 else
                                        ("nvfp4_awq", "the 15.7 GB NVFP4 Qwen3-VL-32B: the smallest; what does not "
                                                      "fit the card runs from system RAM while the captions cache"))
    r["text_encoder_device"] = ("auto", "Qwen3-VL-32B is larger than one 16 GB card: auto spreads it over the GPUs "
                                        "(and system RAM)")
    r["transformer_quant"] = ("auto", "keeps the pruned int8 file as it is; a bf16 source is quantized for the GPUs "
                                      "it runs on (int8 from about 30 GB, else nvfp4)")
    if n_gpus >= 2 and not cfg.finetune:
        r["multi_gpu"] = ("model_split", f"{n_gpus} GPUs: the 21 GB int8 model split across them (about 10.5 GB "
                                         "each); a copy per card (data parallel) does not fit")
        r["block_swap"] = (0, "model split holds the whole model on the GPUs")
    elif vram is not None and not cfg.finetune:
        picks = adapter_overrides(r)
        extra = adapter_extra_gb(cfg, picks)  # a bigger adapter than the default LoRA leaves fewer blocks resident
        resident = max(1.0, vram - 4.5 - 1.6 - extra)  # the step's memory and the non-block weights (refiner, heads)
        # a pruned int8 block holds 0.387 GB; the 2 swapped blocks streaming through the GPU take room too
        # (rulztrainer.measured.INFLIGHT_BLOCKS), so the resident blocks are 2 fewer than the room holds
        swap = max(1, min(48, math.ceil(50 - resident / 0.387 - 1e-9) + 2))
        thin = thinning_extra_gb(cfg)  # (part of `extra`: background_kept on Windows, the two image models)
        counted = (f", counting {extra - thin:.1f} GB more for {adapter_words(cfg, picks)} than a default rank-16 "
                   "LoRA's" if extra - thin >= 0.1 else "")
        if thin > 0:
            counted += f", +{thin:.0f} GB for the background left out (Windows)"
        r["multi_gpu"] = ("off", "one GPU found")
        # a comparable finished run of the user's own beats the count (the three H3 families train at 1 MP, set below)
        measured, recorded = swap_lookup(cfg, vram, r["transformer_quant"][0], r, per_block_gb=0.387, max_swap=48,
                                         picks={"resolutions": [1.0]})
        if measured is not None:
            r["block_swap"] = (measured["swap"], measured_reason(measured, vram))
        else:
            r["block_swap"] = (swap, f"the 21 GB model does not fit {vram:.0f} GB: {swap} of the 50 blocks' frozen "
                                     f"weights ({swap * 0.387:.1f} GB) wait in pinned system RAM and stream in as "
                                     f"each runs (an estimate{counted}; musubi-tuner swaps up to 48)"
                                     + (ESTIMATED_NOTE if recorded else ""))
    r["resolutions"] = ([1.0], "1 MP: about H3's own 768 x 1344 canvas, and 1024 video tokens a step")
    if not cfg.finetune and cfg.network_type == "lora":
        rank = 32 if goal == "style" else 16
        r["lora_rank"] = (rank, "musubi-tuner's H3 examples train rank 16; DiffSynth-Studio's 32")
        r["lora_alpha"] = (float(rank), "alpha = rank: H3 LoRAs are saved without alpha (the layout ComfyUI, diffusers "
                                        "and musubi-tuner read at alpha = rank)")
        if cfg.optimizer not in ("automagic3", "keel3", "keel3_fb"):  # Automagic 3's own start rate stays
            r["learning_rate"] = (1e-4, "musubi-tuner's and DiffSynth-Studio's H3 LoRA rate")
    r["timestep_sampling"] = ("reference", "H3's own: one uniform base time per step, the video sigma on the shift-12 "
                                           "curve (the audio sigma follows on shift 3), as the released schedulers "
                                           "and musubi-tuner train")
    r["adapter_mode"] = ("auto", "ostris' v3 training adapter for the base you train (FL2VA or Ref2VA): H3 is "
                                 "CFG-distilled, and musubi-tuner "
                                 "saw one-frame LoRAs trained without an adapter break up within about 50 steps"
                         + ("; a fine-tune keeps it on too, as Fizgig does" if cfg.finetune else ""))
    if cfg.turbo_lora != "auto":
        r["sample_steps"] = (30, "musubi-tuner's one-frame example (H3's pipeline: 49 evaluations)")
        r["sample_cfg"] = (1.0, "H3 is guidance-distilled: no CFG")
    if character:
        r["probe_steps"] = (r["sample_steps"][0], "the probes sample as the previews do")
        r["probe_cfg"] = (1.0, "H3 is guidance-distilled: no CFG")


def suggested_prompts(goal: str | None, trigger: str, focus: str = "face_focus") -> list[str]:
    if goal == "character" and focus == "face_only":
        t = trigger or "the character"
        return [f"photo of {t} smiling in a sunny park, natural light",
                f"close-up portrait of {t}, studio lighting, plain grey background",
                f"photo of {t} laughing at a cafe table, waist up, warm evening light"]
    if goal == "character":
        t = trigger or "the character"
        return [f"photo of {t} smiling in a sunny park, natural light",
                f"close-up portrait of {t}, studio lighting, plain grey background",
                f"full body photo of {t} walking down a city street at night, neon lights"]
    if goal == "style":
        t = f"{trigger} style" if trigger else "the trained style"
        return [f"a lighthouse on a rocky coast at sunset, {t}",
                f"portrait of an old fisherman with a pipe, {t}",
                f"a busy market street full of people, {t}"]
    t = trigger or "the subject"
    return [f"photo of {t} on a wooden table, soft daylight",
            f"{t} in a snowy forest, cinematic lighting",
            f"close-up photo of {t}, studio lighting, black background"]


APP_PROMPTS = ("probe_face_prompt", "probe_body_prompt", "sample_prompts")  # the boxes the app writes a prompt in


def app_prompts(key: str, word: str, goal: str | None) -> list[str]:
    """What the app itself writes in a prompt box of a run whose trigger word is `word` ("": it has none): the Identity
    preset's probe prompt, or the goal's suggested sample prompts (one list for face only, one for every other focus)."""
    if key == "sample_prompts":
        return ["\n".join(suggested_prompts(goal, word, focus)) for focus in ("face_focus", "face_only")]
    face_p, body_p = PRESET_PROBE_PROMPTS["identity"]
    return [{"probe_face_prompt": face_p, "probe_body_prompt": body_p}[key].format(trigger=word or "the character")]


def word_in(key: str, text, goal: str | None) -> tuple[str, int]:
    """(the word a prompt box's text has where the app writes the trigger word, in how many prompts), for a text that is
    otherwise word for word the app's; ("", 0) for another text, or when its prompts name different words."""
    for shape in app_prompts(key, SLOT, goal):
        first, *rest = (re.escape(part) for part in shape.split(SLOT))
        found = re.fullmatch(first + "(.+)" + r"\1".join(rest), str(text or "").strip())
        if found:
            return found.group(1), len(rest)
    return "", 0


def reworded(key: str, text, was: str | None, now: str, goal: str | None) -> str | None:
    """A prompt box's text for the trigger word `now`, when it is word for word what the app wrote for `was` (None: for
    any word) or for no word at all; None for any other text: somebody wrote or edited it."""
    text = str(text or "").strip()
    for old in (word_in(key, text, goal)[0] if was is None else was, ""):
        for before, after in zip(app_prompts(key, old, goal), app_prompts(key, now, goal)):
            if text == before:
                return after
    return None


def _same(current, rec) -> bool:
    """Does the current widget value match a recommended value?"""
    if isinstance(rec, bool):
        return bool(current) == rec
    if isinstance(rec, (int, float)):
        try:
            return abs(float(current) - rec) <= 1e-6 * max(abs(float(current)), abs(rec), 1e-12)
        except (TypeError, ValueError, OverflowError):
            return False
    if isinstance(rec, list):
        try:
            return sorted(float(x) for x in (current or [])) == sorted(float(x) for x in rec)
        except (TypeError, ValueError, OverflowError):
            return False
    if isinstance(rec, str):
        if current is None:
            current = ""
        # a select can hold a non-text value (compile_model: "auto", True or False)
        return isinstance(current, str) and current.strip() == rec.strip()
    return current == rec


def _cell(row: dict, name: str):
    """A dataset picker row's field: the page's rows hold widgets (.value), the rules engine's stand-in plain values."""
    cell = row[name]
    return cell.value if hasattr(cell, "value") else cell


def _set_cell(picker, row: dict, name: str, value) -> None:
    """Set a picker row's field as a person's edit of it would: a widget's value (its change handler tells the picker),
    or the stand-in's plain value and then the picker's changed()."""
    cell = row[name]
    if hasattr(cell, "value"):
        cell.value = value
        return
    row[name] = value
    changed = getattr(picker, "changed", None)
    if callable(changed):
        changed()


def _show(widget, value) -> str:
    """A recommended value the way the user sees it (the option label of a select, on/off, megapixels)."""
    options = getattr(widget, "options", None)
    if isinstance(options, dict) and not isinstance(value, list) and value in options:
        return str(options[value])
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, list):
        return ", ".join(f"{v:g} MP" for v in value)
    if isinstance(value, float):
        return f"{value:g}"
    if value == "":
        return "empty"
    text = str(value)
    return text if len(text) <= 48 else text[:45] + "..."


# The wizard's character / person setup: the focus cards shown without Advanced, the basics it puts over the identity
# recipe, and the recommendations it takes by itself (nothing to choose: hardware, resolution, references, samples)
WIZARD_FOCUS = ("face_focus", "face_body", "face_only")
WIZARD_BASICS = {"network_type": "lora", "finetune": False, "lora_rank": 32, "lora_alpha": 32.0,
                 "optimizer": "adamw8bit", "learning_rate": 1e-4, "lr_alpha_scale": False}
# What the wizard also applies by itself for one model family, over the identity recipe's: MOSS-Image's high-noise
# timestep curve, weight decay and preview skip layer. Other families keep what their recommendations only offer.
MODEL_WIZARD_AUTO = {"moss_image": ("timestep_sampling", "timestep_shift", "weight_decay", "sample_skip_layer"),
                     # Ideogram 4 (community reports, not run here): full-rank LoKr factor 4, Automagic 3 from 1e-5
                     # (AdamW8bit with isolation on), logit-normal timesteps, no turbo LoRA for previews
                     "ideogram4": ("network_type", "lokr_factor", "optimizer", "learning_rate", "timestep_sampling",
                                   "turbo_mode"),
                     # Ideogram 4.6 (Ideogram's recipe and Fizgig's values, not run here): rank 16 / alpha 16 and the
                     # official reference timesteps, AdamW8bit at 1e-4 (listed even though it is the wizard's basics: a
                     # goal recipe or the previous family may have put another optimizer in the form)
                     "ideogram46": ("lora_rank", "lora_alpha", "optimizer", "learning_rate", "timestep_sampling",
                                    "timestep_shift"),
                     # Ostris MGIT (ai-toolkit's values): rank 16 / alpha 16, AdamW8bit at 1e-4 and the
                     # ostris timestep recipe (a draw of the share of hidden codes: "reference"), no turbo LoRA
                     "ostris_mgit": ("lora_rank", "lora_alpha", "optimizer", "learning_rate", "timestep_sampling",
                                     "timestep_shift")}
MODEL_AUTO_OFF = {"timestep_sampling": "logit_normal",  # the identity recipe's, back after leaving the family
                  "timestep_shift": TrainConfig.timestep_shift, "weight_decay": TrainConfig.weight_decay,
                  "sample_skip_layer": TrainConfig.sample_skip_layer,
                  "network_type": WIZARD_BASICS["network_type"], "lokr_factor": TrainConfig.lokr_factor,
                  "optimizer": WIZARD_BASICS["optimizer"], "learning_rate": WIZARD_BASICS["learning_rate"],
                  "turbo_mode": "auto", "lora_rank": WIZARD_BASICS["lora_rank"],
                  "lora_alpha": WIZARD_BASICS["lora_alpha"]}
# The wizard's goals: (icon, title, what it trains). Character / person is the identity recipe with likeness probes;
# a style or an object runs without probes (no automatic score for a look), so its best checkpoint is picked by eye.
WIZARD_GOALS = {
    "character": ("person", "Character / person", "A particular person or character, drawn whenever the trigger word is "
                                                  "in the prompt. Scored by likeness checks."),
    "style": ("palette", "Style", "An art or photo style that applies to anything."),
    "object": ("category", "Object", "An animal, product or thing."),
}
GOAL_KIND = {"style": "style", "object": "thing"}  # the dataset Kind (LoRA Isolation) each goal picks
GOAL_WIZARD_TITLE = {"character": "Character / person LoRA wizard", "style": "Style LoRA wizard",
                     "object": "Object LoRA wizard"}
# the Start page's heading and text under the goal cards: (title, text)
GOAL_START = {
    "character": ("Who are you training?", "A LoRA that draws one particular person or character whenever its trigger "
                                            "word is in the prompt. Give the run a name and a trigger word, and pick "
                                            "what the likeness should cover."),
    "style": ("What style?", "A LoRA that gives a picture an art or photo style whenever its trigger word is in the "
                             "prompt. Give the run a name and a trigger word. Nothing scores a look automatically, so "
                             "you pick the best checkpoint by eye from the samples."),
    "object": ("What object?", "A LoRA that draws one particular animal, product or thing whenever its trigger word is "
                               "in the prompt. Give the run a name and a trigger word. Nothing scores a look "
                               "automatically, so you pick the best checkpoint by eye from the samples."),
}
GOAL_PHOTOS = {  # the Photos page's heading and text
    "character": ("Your photos", "15-50 sharp photos of the person, from different days, angles and distances, work "
                                 "best. Each can have a same-name .txt caption."),
    "style": ("Your pictures", "Pictures in the style, of many different subjects, so the model learns the style and "
                               "not what is in them. Each can have a same-name .txt caption."),
    "object": ("Your photos", "Sharp photos of the object from different angles, distances, backgrounds and lighting, "
                              "so the model learns the object and not one setting. Each can have a same-name .txt "
                              "caption."),
}
_BY_EYE = "with no likeness probes, you pick the best checkpoint by eye from the saved ones"
GOAL_TRAINING = {  # the Training page's text
    "character": "How long and how strongly to train. The values here are a good start for most people; the likeness "
                 "probes keep the best checkpoint either way.",
    "style": f"How long and how strongly to train. The values here are a good start for most people; {_BY_EYE}.",
    "object": f"How long and how strongly to train. The values here are a good start for most people; {_BY_EYE}.",
}
GOAL_SAMPLES = {  # the Samples page's heading and text
    "character": ("Samples and likeness checks", "Preview pictures show how training is going, and quick likeness "
                                                  "checks (probes) score each checkpoint against your photos, keep the "
                                                  "best one and stop when it no longer improves."),
    "style": ("Samples", "Preview pictures show how training is going. A style has no likeness checks, because "
                         "nothing scores a look automatically: pick the best checkpoint by eye from the samples, Test "
                         "LoRAs, or Blind compare on Previous Runs."),
    "object": ("Samples", "Preview pictures show how training is going. An object has no likeness checks, because "
                          "nothing scores a look automatically: pick the best checkpoint by eye from the samples, Test "
                          "LoRAs, or Blind compare on Previous Runs."),
}
# What a style or object set-up puts over the identity recipe's likeness settings: the probes and everything that reads
# them, off (the identity preset's own keys go back to the config's defaults as well). Lists are emptied.
NO_LIKENESS_OFF = {"probe_every": 0, "probe_checks": [], "face_refs": "", "body_refs": "", "probe_face_prompt": "",
                   "probe_body_prompt": "", "likeness_best_min_kept": 0.0, "race_drop_drift": 0.0,
                   "block_audit_every": 0, "resolution_step_up": False, "race": False, "likeness_lr_control": False,
                   "likeness_curriculum": False, "likeness_patience": 0, "region_weights": False,
                   "crop_augment": "none"}
MOSS_MIXED_RESOLUTIONS = (0.25, 0.5, 1.0)  # 512 / 768 / 1024 px buckets
WIZARD_AUTO = ("multi_gpu", "dp_balance", "transformer_quant", "text_encoder_quant", "gradient_checkpointing",
               "checkpoint_keep_blocks", "block_swap", "compile_model", "resolutions", "enable_buckets",
               "flip_augment", "face_refs", "body_refs", "adapter_mode", "target_text_fusion", "target_attn_gate",
               "steps", "save_every", "keep_checkpoints", "lora_ema", "sample_every", "sample_model_path",
               "sample_steps", "sample_cfg", "probe_steps", "probe_cfg", "sample_mp", "sample_downscale", "probe_size")

# How well tested an experimental setting is: (badge, what the badge means)
EVIDENCE = {
    "measured": ("Measured gain", "RulZ AI Trainer measured a gain on more than one seed, on one set so far."),
    "worse": ("Looked worse here", "Measured here and scored below the plain setup, on one seed of one set so far."),
    "others": ("Tested by others", "Someone else (usually Fizgig's likeness tests) measured a gain; RulZ AI Trainer has "
                                   "not repeated it yet."),
    "mixed": ("Small or mixed result", "Measured, but the effect was small, neutral or only seen in a short test."),
    "cost": ("Only speed tested", "Its speed and memory were measured, but not yet whether it improves the likeness."),
    "untested": ("Not tested yet", "Built and working, but nobody has measured whether it improves the likeness. "
                                   "A configuration race against the plain setup is the way to find out."),
    "tool": ("Comparison tool", "Not a setting that changes the LoRA itself: a way to test settings against each "
                                "other on your own photos."),
}
EXPERIMENT_GROUPS = ("Adapter and optimizer", "Likeness boosters", "How noise levels are trained",
                     "Compare setups")
LIKENESS_GROUPS = ("Likeness boosters", "Compare setups")  # extras that need likeness probes (character goal only)
# The experimental extras on the wizard's Extras page. key: the form key; off: its value with the extra off (set again
# when the user answers No); control: switch | select (options, or None for the form's own) | number | text; evidence:
# a key of EVIDENCE; what / tested / cost: the explanation dialog (from the README's measurements, with its numbers)
EXPERIMENTS = [
    {"key": "network_type", "group": "Adapter and optimizer", "title": "Adapter type", "off": "lora",
     "control": "select", "options": {"lora": "LoRA (default)", "lokr": "LoKr", "oft": "OFT", "boft": "BOFT (untested)",
                                      "oftlora": "OFT + LoRA (untested; loads only in the RulZ OFT + LoRA + LoKr Loader node)",
                                      "oftlokr": "OFT + LoKr (untested; loads only in the RulZ OFT + LoRA + LoKr Loader node)",
                                      "loralokr": "LoRA + LoKr (untested; loads only in the RulZ OFT + LoRA + LoKr Loader node)",
                                      "oftloralokr": "OFT + LoRA + LoKr (untested; loads only in the RulZ OFT + LoRA + LoKr "
                                                     "Loader node)",
                                      "loha": "LoHa (untested)", "glora": "GLoRA (untested)",
                                      "psoft": "PSOFT (untested)",
                                      "hra": "HRA (Householder, saves as a plain LoRA; untested)"},
     "evidence": "measured",
     "short": "LoKr, OFT, BOFT, OFT + LoRA, OFT + LoKr, LoRA + LoKr, OFT + LoRA + LoKr, LoHa, GLoRA, PSOFT or HRA instead of a plain LoRA.",
     "what": "A LoRA adds a small pair of matrices to each layer. LoKr uses a Kronecker pair instead (factor 8 by "
             "default); OFT rotates each layer's output channels in blocks, which keeps the base model's structure. "
             "BOFT is OFT in several butterfly stages (Butterfly stages, 2 by default): each stage mixes channels "
             "across twice the span of the one before it. OFT + LoRA trains an OFT rotation and a LoRA together on the "
             "same layers (the LoRA is added on top of the rotated output); OFT + LoKr, LoRA + LoKr and OFT + LoRA + LoKr "
             "do the same with a LoKr in place of, or beside, the LoRA. "
             "LoHa (LyCORIS) multiplies two rank-r pairs element by element, so its change can reach rank r squared; "
             "GLoRA (LyCORIS) adds a change that scales with the layer's own weight to a low-rank part. LoHa and "
             "GLoRA are completeness options; BOFT, LoHa and GLoRA are untested on real weights (LoKr and DoRA tied a "
             "plain LoRA on Krea 2). PSOFT finds each layer's top singular directions once at the start and trains "
             "only a small rotation of them; it is saved as a plain LoRA of the same rank. "
             "HRA trains rank-many Householder reflection vectors per layer (an even rank), an orthogonal change of "
             "the layer's input side like OFT's that starts exactly at the base model; its file is a plain LoRA.",
     "tested": "OFT is the one confirmed gain in RulZ AI Trainer's tests: 43.4 and 42.9 combined on two seeds, 14 to 15 "
               "points over its own base rows on face and body, on all 8 probe seeds, and still rising at step 2000. "
               "One small set of a generated character on Krea 2; a later race on another set did not repeat the lead "
               "(42.8 against 42.4, one seed). The copy check crossed its limit once (0.59 at the "
               "last probe on one seed), so check the pictures. LoKr factor 8 tied plain here (29.5, one seed) with "
               "the lowest body score of the adapters, unlike Fizgig, who measured it as 'the highest likeness we've "
               "ever measured, with noticeably more natural skin than standard LoRA on the same data'. The badge and these "
               "numbers are for OFT: BOFT is not tested yet. It is OFT's closest relative, and OFT is the one confirmed "
               "gain here, which is the reason to try it; nobody has measured whether more stages help. PSOFT has "
               "not been tested on real weights: its rotation is limited to each layer's top directions, which may be "
               "too narrow to learn a new face. It saves as a plain LoRA and races refuse it (run it as a separate "
               "job). HRA has never run on real weights here: no numbers yet. OFT + LoRA and the combined kinds with a LoKr have never run on real weights "
               "either.",
     "cost": "OFT: about 25% slower steps on Krea 2. LoKr: about 20% slower steps and files of about 400 MB on a 12B "
             "model. Neither loads in diffusers (both load in ComfyUI). Rank, alpha and LoRA+ do not apply. OFT "
             "cannot be souped or post-hoc averaged. BOFT: each stage adds about one OFT's worth of step time and "
             "activation memory (2 stages: about twice OFT's extra); it loads in ComfyUI's normal LoRA loader, not in "
             "diffusers, and cannot be souped either. PSOFT: an SVD of every targeted layer at the start of a fresh "
             "run (minutes on a CPU for a 12B model). HRA: its file loads everywhere (a plain LoRA, exact for the base "
             "it trained on); a run resumes only from its state folder; DoRA, dropout, weight noise and an odd rank "
             "are refused. The combined kinds (OFT + LoRA, OFT + LoKr, LoRA + LoKr, OFT + LoRA + LoKr): one file whose parts "
             "only the RulZ OFT + LoRA + LoKr Loader node in ComfyUI (ComfyUI-RulZnodes 1.17.0 or later for OFT + LoRA, "
             "1.18.0 for the LoKr kinds) reads, with the node first after the model loader; stock LoRA "
             "loaders load nothing from it and diffusers cannot read it; DoRA, kohya export, soups, hull and a "
             "full fine-tune are refused."},
    {"key": "dora", "group": "Adapter and optimizer", "title": "DoRA", "off": False, "control": "switch",
     # (lora.DORA_KINDS, which config.validate enforces: OFT / BOFT rotate, HRA reflects, PSOFT rotates a subspace,
     # DeLoRA learns its own strength; a test keeps this list equal to it)
     "evidence": "mixed", "when": lambda wz: wz.w["network_type"].value in ("lora", "lokr", "loha", "glora"),
     "short": "Trains each weight's size and direction separately.",
     "what": "Splits every layer's weight into a direction, which the LoRA, LoKr, LoHa or GLoRA changes, and a magnitude that "
             "trains on its own (weight-decomposed adaptation).",
     "tested": "35.1 combined on one seed against about 31 for plain AdamW, a gap too small to count on one run (one "
               "small set on Krea 2). Speed: LoKr 8 with DoRA ran 4.9 s a step against 3.5 s without.",
     "cost": "Slower steps (about 30 to 40% on Krea 2). Saved as keys ComfyUI applies; diffusers cannot read them. "
             "Cannot be souped. Not with OFT, BOFT, the combined kinds (OFT + LoRA ...) or HRA."},
    {"key": "optimizer", "group": "Adapter and optimizer", "title": "Optimizer", "off": "adamw8bit",
     "control": "select", "options": {"adamw8bit": "adamw8bit (default)", "adamw": "adamw", "adafactor": "adafactor",
                                      "automagic3": "automagic3", "automagic5": "automagic5 (untested)",
                                      "keel5": "keel5 (Keel on Automagic 5, untested)",
                                      "keel5_fb": "keel5_fb (face and body, on Automagic 5, untested)",
                                      "keel3": "keel3 (Keel on Automagic 3)",
                                      "keel3_fb": "keel3_fb (face and body, on Automagic 3)", "muon": "muon", "normuon": "normuon (untested)",
                                      "came": "came (untested)"},
     "evidence": "mixed",
     "short": "Muon or a self-tuning optimizer instead of adamw8bit.",
     "what": "adamw8bit is AdamW with its state in 8 bits (adamw keeps it in full precision; adafactor is lighter). "
             "muon steps each weight matrix as a whole, evening out the update across all its directions, at AdamW's "
             "learning rates; normuon (untested) is muon with each row's step evened out, OneTrainer's default "
             "Muon. automagic3 and automagic5 tune their own learning rate as they go; automagic5 is ostris's newest "
             "(experimental in ai-toolkit). keel5 is automagic5 with extra machinery "
             "aimed at a character's identity, and keel5_fb the same for the face and the body alike; keel3 and "
             "keel3_fb are those two on automagic3.",
     "tested": "The first keel (on automagic4, which RulZ AI Trainer no longer has) against adamw8bit, two seeds on "
               "one small set on Krea 2 at gradient accumulation 1: a repeated "
               "face gain (FaceNet 52.7 and 54.3 against 44 to 49), no repeated body gain, and faces very alike "
               "across seeds. Its face-and-body version tied it on one seed. On a body-only set, single learning-rate groups beat "
               "by_type by 4.4 body points over 8 seeds, and Max lr at 1e-3, 5e-4 and 3e-4 tied at 1000 steps. "
               "Automagic was measured for learning rates and speed only, so adamw8bit stays the default. adafactor "
               "is Fizgig's pick for a full fine-tune, not tested for LoRAs. muon: Fizgig measured it level with "
               "AdamW on likeness (Qwen-Image 2.1, rank 8, 20 epochs) and made it every picture model's LoRA default "
               "for sharper fine detail by eye; a study of Muon on LoRA factors for language models found no gain "
               "over Adam. On Qwen-Image 2.1 (rank 32 at 1e-4, one run each on one set of 62 photos): that keel led "
               "adamw8bit and muon by 12 to 15 combined points with the best FaceNet, but the highest copy score of "
               "the three (0.61); muon tied adamw8bit at about twice the time a step. normuon and came have never run in a real "
               "training here (came: Adafactor's small state with a confidence-guided step; Fizgig uses 5e-5, and the Style goal picks it on his Style presets' models, though he compared it with Muon and Automagic v3, not adamw8bit). automagic5, keel5, keel5_fb, keel3 and keel3_fb have never run on a real model.",
     "cost": "The learning-rate schedule, LoRA+ and the "
             "per-image learning rate do not apply to the automagic family. Keel's consensus gate wants gradient "
             "accumulation of 2 or more. muon keeps one full-precision number per weight (less than adamw, a "
             "little more than adamw8bit) and takes AdamW's learning rate as it is; normuon the same plus one "
             "number per row. came keeps one full-precision number per weight plus small row and column statistics (about "
             "muon's size) and takes the learning rate as set, but its steps grow where the update holds steady, so "
             "they run larger than AdamW's at the same rate: start near 5e-5, as Fizgig does."},
    {"key": "oft_scaled_lr", "group": "Adapter and optimizer", "title": "Scaled OFT learning rate", "off": False,
     "control": "switch", "evidence": "untested",
     "when": lambda wz: wz.w["network_type"].value in ("oft", "boft") + CB.combined_with("oft"),
     "short": "Every OFT (or BOFT) block size steps about as far as a block of 32.",
     "what": "OFT rotates each layer's outputs in blocks, and at one learning rate a bigger block moves further per "
             "step (a block of 64 about twice as far as one of 16). This gives each block size its own rate, "
             "sqrt(31 / (size - 1)) times yours, so block 32 is unchanged and a race of block sizes compares the "
             "sizes, not step sizes (OneTrainer's Scaled OFT, as a learning-rate factor).",
     "tested": "Never run in a real training here. The scaling is worked out from how OFT's blocks train, not "
               "measured.",
     "cost": "None in speed or memory. Layers whose outputs do not divide by the block size get smaller blocks and "
             "so a higher rate. Ignored by the self-tuning optimizers and hull."},
    {"key": "isolation", "group": "Likeness boosters", "title": "LoRA Isolation", "off": False, "control": "switch",
     "evidence": "mixed",
     "short": "Keeps the person's face off everyone else in the picture.",
     "what": "A character LoRA tends to put its subject's face on other people. Isolation also trains every photo "
             "without its trigger word, held to what the model draws without the LoRA; fuses the trigger into one word "
             "(you then prompt with it joined, for example gweltman); and adds pictures of the subject next to a "
             "generated stranger.",
     "tested": "Fizgig, on Krea 2: strangers read as the subject in 48 of 50 pictures without it and 0 of 50 with "
               "it, while the subject's own likeness held (0.77 to 0.78). In RulZ AI Trainer the strangers test was not "
               "repeated. Its likeness was unsettled on one small set: 54.5 then 32.0 combined on two seeds, against "
               "about 31 plain. Copy reached 0.68, and headshots came back in a training photo's room on both seeds, "
               "so check for memorising.",
     "cost": "About 1.5x the training time over a run (Fizgig; about 2x per isolation step here). Needs a trigger "
             "word, and you must prompt with the joined word. Downloads a set of stranger pictures. Not with a full "
             "fine-tune or a parallel race."},
    {"key": "id_loss_weight", "group": "Likeness boosters", "title": "Direct identity loss", "off": 0.0,
     "control": "number", "step": 0.05, "precision": 2, "hint": "0 = off; try 0.2 (at most 0.5)",
     "evidence": "worse",
     "short": "Adds a face-recognition score to what training minimises.",
     "what": "Decodes the face the model predicts during training and adds a face-recognition term, so the LoRA is "
             "pulled straight toward your references. 0 = off; 0.2 is the tested weight.",
     "tested": "It hurt on a full run: weight 0.2 gave 27.5 combined against about 31 plain and 37.1 for its own "
               "base, on one seed of one small Krea 2 set. ArcFace, its training target, read 7.7 points over the "
               "held-out FaceNet, the body fell to 8.7, and the guard switched it off at step 2000. An earlier short "
               "test only showed the loss falling.",
     "cost": "Peak memory 8.0 GB against 6.05 GB and about 7% slower steps. With the ArcFace backend the probes' own "
             "scorer becomes the training target, so the probes add AdaFace as a held-out second score (face gold: "
             "auto); the FaceNet backend leaves ArcFace as the judge. Needs face references. Not in a parallel "
             "race."},
    {"key": "attn_localize", "group": "Likeness boosters", "title": "Trigger attention on the subject", "off": False,
     "control": "switch", "evidence": "mixed",
     "short": "Ties the trigger word to the person, not the background.",
     "what": "Reads, inside the model, where the trigger word's attention lands in each training photo and pulls it "
             "onto the person (their face box and silhouette). Training-only: the LoRA file is the same.",
     "tested": "Speeds up the start: steps 200 to 800 averaged 34.5 and 28.2 combined against 19.5 to 24.1 plain, on "
               "two seeds of one small Krea 2 set. Late gains were small (39.0 and 33.6 against about 31), and its "
               "body gain did not repeat. Adding it to OFT gave no gain and raised copy to 0.49.",
     "cost": "Needs a trigger word. The tapped blocks run without torch.compile. Not in a parallel race or a full "
             "fine-tune."},
    {"key": "id_align", "group": "Likeness boosters", "title": "Identity alignment", "off": False,
     "control": "switch", "evidence": "mixed",
     "short": "Teaches the face's tokens to carry the person's identity.",
     "what": "A small helper network (thrown away afterwards) teaches the face's tokens inside the model to carry "
             "that photo's ArcFace identity, giving identity feedback at every noise level. Training-only.",
     "tested": "No gain: 29.3 combined and 45.0 FaceNet on one seed of one small Krea 2 set, below its own base "
               "(37.1) and about level with plain overall.",
     "cost": "Trains against ArcFace, so the probes add AdaFace as a held-out second score (face gold: auto) to keep "
             "the scores honest. First GPU only. Not in a full fine-tune or a parallel race."},
    {"key": "body_align", "group": "Likeness boosters", "title": "Body alignment", "off": False, "control": "switch",
     "evidence": "mixed", "when": lambda wz: wz.has_body(),
     "short": "The same for the build: the person's tokens carry their body.",
     "what": "Teaches the person's tokens inside the model to carry that photo's body (its DINOv2 body embedding, "
             "what the body probe scores), through a helper that is thrown away. Only photos showing the neck to "
             "mid-thigh count.",
     "tested": "No gain shown: 34.2 combined on one seed of one small Krea 2 set, body 19.1 against 18.2 for its own "
               "base.",
     "cost": "Needs photos that show the body, and person masks."},
    {"key": "selftrain", "group": "Likeness boosters", "title": "Self-training on its best pictures", "off": False,
     "control": "switch", "evidence": "mixed",
     "short": "Halfway through, adds its own best renders to the photos.",
     "what": "Halfway through, the LoRA draws about 30 pictures of the person in new scenes; the few that are clean, "
             "sharp and look more like them than the probes do train beside your photos for the rest of the run, at "
             "half weight and never more than a fifth of them.",
     "tested": "Barely tested: on one small Krea 2 set it kept 2 of 32 pictures at its bar of 60, so it changed "
               "little (34.4 combined, one seed). Research on models training on their own output (model collapse) "
               "warns that repeated rounds can amplify the model's own flaws; this runs one round, with a copy "
               "check.",
     "cost": "A few minutes. Can copy the model's own flaws, so judge the samples by eye. Not in a parallel race."},
    {"key": "reward_steps", "group": "Likeness boosters", "title": "Likeness reward fine-tuning", "off": 0,
     "control": "number", "precision": 0, "hint": "0 = off; try 100-200 steps", "evidence": "mixed",
     "short": "A second stage that rewards the most lifelike renders.",
     "what": "After the normal steps, the LoRA renders groups of pictures for new prompts, the probes rate how much "
             "each looks like the person, and the LoRA learns to make the better ones more likely (a Flow-GRPO "
             "style reinforcement stage). The number is how many reward steps; 0 = off. Probe every (reward "
             "steps) in its section probes the stage on its own cadence (1 = after each step) and shows how much "
             "the likeness and the pictures changed since the stage began.",
     "tested": "No visible gain: 150 steps went from 29.0 to 27.9 combined on one seed of one small Krea 2 set, with "
               "one probe after the stage. About 80 to 100 s a reward step on a 48 GB card, 3.5 hours for the stage; "
               "about 77 s on a 16 GB card with nvfp4.",
     "cost": "Slow (seconds to a minute or more a step). It can learn to please the scorer instead of the eye; the "
             "probes keep the best checkpoint and the first stage's LoRA is kept. One GPU, not with a full "
             "fine-tune."},
    {"key": "likeness_lr_control", "group": "Likeness boosters", "title": "Learning rate from the likeness trend",
     "off": False, "control": "switch", "evidence": "mixed",
     "short": "Raises the learning rate while likeness climbs, lowers it when it falls.",
     "what": "Scales the learning rate between 0.5x and 2x by the likeness probes' trend: up while the score rises, "
             "down when it falls.",
     "tested": "No gain: the rate climbed to 2x, and it read 30.4 combined on one seed of one small Krea 2 set, "
               "level with plain and below its own base.",
     "cost": "Needs the likeness probes. With an automagic optimizer its own controller may pull the rate back."},
    {"key": "resolution_step_up", "group": "Likeness boosters", "title": "Resolution step-up", "off": False,
     "control": "switch", "evidence": "untested",
     "short": "Starts small and moves to a higher resolution when likeness stalls.",
     "what": "Trains at the lowest of the run's resolutions first and moves up when the likeness score stops "
             "improving (pick two or more resolutions for the dataset).",
     "tested": "Not settled: one run on one small Krea 2 set stalled at 0.25 MP until step 1600, so most of it was a "
               "plain run. Nothing clearly moved after 0.5 MP began, and steps took twice as long.",
     "cost": "Needs the likeness probes; it replaces the early stop. Not in a race."},
    {"key": "timestep_sampling", "group": "How noise levels are trained", "title": "Noise levels",
     "off": "logit_normal", "control": "select",
     "options": {"logit_normal": "logit_normal (default)", "identity": "identity", "content": "content"},
     "evidence": "mixed",
     "short": "Which noise levels the training steps practise on.",
     "what": "logit_normal favours the middle noise levels. identity centres them lower (a median of about 0.38), "
             "where a face's features are settled; content favours low noise, where fine detail is.",
     "tested": "Tied plain on one small Krea 2 set: identity 33.2 combined on one seed; content 34.9 and 27.3 on two "
               "seeds, a slow start and a late climb that did not repeat. A short 5-image test had identity at 73.9 "
               "against 74.2.",
     "cost": "None beyond the choice."},
    {"key": "region_steer", "group": "Likeness boosters", "title": "Region steering", "off": False,
     "control": "switch", "evidence": "mixed",
     "short": "Turns a picture's background or clothes down when they are learned faster than the person.",
     "what": "The region watch reads every training step's loss for the face, hair, skin, clothes and background. "
             "Region steering acts on it once an epoch, by rules that are each on their own setting on the Train "
             "tab: a cap on how far the background and clothes may be learned compared with the subject, a "
             "per-picture rule for pictures whose scenery runs ahead of the others', and, off unless asked for, a "
             "raise for a lagging face, hair or skin and a pull of the background towards the base model. What it "
             "takes from a region goes to the rest of that picture.",
     "tested": "Measured once, on a Qwen-Image 2.1 fine-tune (59 pictures, 2000 steps): at its defaults every reading "
               "stayed within about half a point of the plain run, on the training pictures and on held-out photos. "
               "It turned the clothes down on 49 pictures, typically to 0.82, and no picture triggered the "
               "per-picture rule. Read from the training steps the cap rule flickered at first; reading the sweeps "
               "steadied it. Four seeds of the plain run differ from each other by as much: no effect, and no "
               "benefit shown.",
     "cost": "No extra model calls, except one more forward pass a step while the background prior acts. Needs "
             "MediaPipe for the parts maps. Not in a configuration race, not with Hull's region gains."},
    {"key": "holdout_images", "group": "Likeness boosters", "title": "Held-out photos", "off": 0,
     "control": "number", "precision": 0, "hint": "0 = none; 2 or 3 of a set of 20 or more (or set a percentage, Or hold out N% of photos, instead)",
     "evidence": "tool", "on": lambda wz: wz.w["holdout_images"].value or wz.w["holdout_percent"].value,
     "also_off": {"holdout_percent": 0.0},
     "short": "Keeps a few photos out of training to see what was learned of the person, not of the photos.",
     "what": "N photos, spread evenly through the set by file name, never train. Once an epoch the model is run on "
             "them at three fixed noise levels, and how much of their face, hair, skin, clothes and background error "
             "is gone is compared with the same reading on the training pictures. Learning that shows on unseen "
             "photos is the subject; the gap is memorising. A run can also keep a checkpoint at the best "
             "held-out score, stop on it, and let region steering act on the gap.",
     "tested": "Measured on four Qwen-Image 2.1 fine-tune runs with 3 photos held out. The held-out reading peaked at "
               "step 944 of 2000 and then fell while the training pictures kept improving, in step with FaceNet on the "
               "probes; the combined likeness score chose step 1400. Runs that trained alike read within half a point "
               "of each other, where their probe scores differed by 10. The steering rule that acts on the gap "
               "changed nothing.",
     "cost": "The held-out photos do not train. 3 forward passes per held-out photo per sweep, plus the same per "
             "training picture swept. Needs at least 10 photos and MediaPipe. Not in a race; with the "
             "resolution step-up only when Step up on the held-out photos is on."},
    {"key": "region_class_weights", "group": "Likeness boosters", "title": "Region class weights", "off": "",
     "control": "text", "hint": "empty = off; face=3, hair=1.5, skin=1.5, clothes=0.5, background=0.3",
     "evidence": "worse",
     "when": lambda wz: not wz.w["region_weights"].value or bool((wz.w["region_class_weights"].value or "").strip()),
     "short": "One fixed loss weight each for the face, hair, skin, clothes and background. Not together with "
              "Region-weighted loss: this extra only shows while that is off (the recipe has it on; switch it off "
              "first).",
     "what": "Weights the training loss by what each part of a picture shows, for the whole run: the picture is "
             "split into face, hair, skin, clothes and background, and each takes the weight given here (1 when "
             "left out, 0 to mask it out), rescaled to mean 1 per picture. The plain alternative to region steering.",
     "tested": "Measured once, on a Qwen-Image 2.1 fine-tune with face 3, hair 1.5, skin 1.5, clothes 0.5, background "
               "0.3: the training faces were learned much further (47% of their error gone against 30%), but held-out "
               "faces ended worse (7% against 12%), the full-body probe lost its framing sooner and likeness was "
               "level. It memorised the training faces faster. Turning only the background down to 0.3 did the same "
               "in a milder form. Both ended well outside the spread of four seeds of the plain run.",
     "cost": "None per step. Needs MediaPipe for the parts maps. Not together with the region-weighted loss, so not "
             "with the identity recipe as it is, and not with Hull's region gains."},
    {"key": "clean_share", "group": "How noise levels are trained", "title": "Clean-end share", "off": "",
     "control": "text", "hint": "empty = off; Fizgig's: 60:7:30:8:3, or 11:7:40:8:3 with Muon", "evidence": "mixed",
     "short": "More steps at the clean end, where faces and fine detail settle.",
     "what": "Sets, by epoch, how many of the steps land at the clean, low-noise end of training, where faces and "
             "fine detail are refined. Empty = off. Fizgig's schedule was 60:7:30:8:3; since its presets train on "
             "Muon it is 11:7:40:8:3 (the Slide Muon button).",
     "tested": "Fizgig, on MOSS-Image: 60:7:30:8:3 was the best of eight schedules, still at 71% likeness at epoch "
               "60 and about 5 points over 60:7:30:15:2. With Muon it now uses 11:7:40:8:3, which it says stopped "
               "hair darkening late in a run; that one was tuned with a face boost RulZ AI Trainer does not have, and "
               "is not measured here. On Krea 2 here 60:7:30:8:3 tied plain: 31.2 combined, one seed of one small "
               "set.",
     "cost": "None beyond the choice."},
    {"key": "timestep_buckets", "group": "How noise levels are trained", "title": "Even noise coverage", "off": 0,
     "control": "number", "precision": 0, "hint": "0 = off; 10-20 is the usual start", "evidence": "worse",
     "short": "Spreads the noise levels evenly instead of at random.",
     "what": "Every run of N steps covers the noise curve evenly instead of drawing each level at random, so no stretch "
             "of noise levels is skipped by chance. 0 = off; 10-20 is the usual start.",
     "tested": "Lost here: 16 buckets read 26.8 combined and 10 FaceNet points under its own base on all 8 seeds, on "
               "one seed of one small Krea 2 set. Unexplained and not repeated.",
     "cost": "None."},
    {"key": "loss_type", "group": "How noise levels are trained", "title": "Band loss", "off": "mse",
     "control": "select", "options": {"mse": "mse (default)", "band": "band"}, "evidence": "worse",
     "short": "Ignores the detail the noise has already buried.",
     "what": "Leaves out of the loss the fine-detail bands the noise has buried at each step, so the model is not "
             "asked to guess detail it cannot see.",
     "tested": "Poor at 1e-4: 19.0 combined and body 4.8 on one seed of one small Krea 2 set, still rising at step "
               "2000 (24), so it may want a higher learning rate.",
     "cost": "None."},
    {"key": "race", "group": "Compare setups", "title": "Configuration race", "off": False, "control": "switch",
     "evidence": "tool",
     "short": "Trains a few versions side by side; the likeness probes pick the winner.",
     "what": "Trains several versions of this setup on the same photos and probes, each changing only what you "
             "assign it (a learning rate, the adapter, a seed, any of the extras above), and lets the likeness "
             "probes drop the weakest. The way to find out whether an untested extra helps your person. The racers "
             "and the rules appear below once it is on.",
     "tested": "A tool rather than a result: the time is predictable, for example 10 racers take about 3.1x one run "
               "when the lowest is dropped every round.",
     "cost": "More training time (shown below). No resume and no resolution step-up in a race."},
]


class Guide:
    """The setup Wizard's stateful value logic over a controls mapping: the set-up for a goal (the identity recipe and
    WIZARD_BASICS, or no likeness for a style or an object), the focus, the goal's dataset Kinds, the recommendations
    and taking them, the family values (MODEL_WIZARD_AUTO) and their bookkeeping, and the experimental extras.

    It talks to the page only through:
    - `w`: the controls by form key (`w[key].value`; `w["datasets"].rows` / `.selected` for the dataset picker), the
      shape the rules engine reads (rulztrainer/app/rules.py: the classic page's widgets or rules.Controls);
    - `f`: the form (`to_config()`, `in_load()`, `loads`, `preset_sync`, `explicit_arch`);
    - the write policy: `may_write(key)` is asked before each write the Guide makes (set-up, apply, the family values
      and their give-back, the goal's Kinds, the focus, the extras off) and `wrote(key)` is told after one; the
      default (the classic page's) is "always";
    - `notify(text, type)`: a message for the user (default: none);
    - hooks called at fixed points of refresh and the set-up, no-ops here: `mark_focus()` (the focus was read back),
      `after_family()` (the family was read; before the recommendations), `on_refresh(cfg)` (the recommendations are
      current for the form as it is), `mark_goal()` and `mark_extras()`;
    - `recommend(cfg)`: the recommendations for the form's config (default: wizard_recommendations).
    webui.Wizard is a Guide on the classic page's widgets: it overrides the hooks with its page (the rows, the marks,
    the visibility, the review) and keeps the old method names, so a call or a patch of webui.Wizard's methods still
    reaches every call the Guide makes. A plain Guide(w, f, ...) runs the same logic over plain controls.

    Its state (not the form's): goal, focus, focus_loads, focus_stash, kind_set and kind_prev, set_up, extras_yes
    (once answered), family, model_auto_family / applied / prev / loads / plain_prev, holding_family and
    following_source (while set), recs, smi (the GPU rows) and data (the dataset scan). Of these the page saves set_up,
    goal, the family values' record (model_auto_state) and the Kinds' record (kind_state) for a reload."""

    # what decides the family (to_config's model_path, transformer_file and model_arch, which arch_name() reads):
    # the model choice, the Custom path, the single-file box, and the loaded model type (explicit_arch)
    MODEL_SELECTING = ("model_preset", "model_path", "transformer_file")

    def __init__(self, w, f, *, may_write: Callable[[str], bool] | None = None,
                 wrote: Callable[[str], None] | None = None, notify: Callable[..., None] | None = None,
                 on_refresh: Callable[[TrainConfig], None] | None = None):
        self.w, self.f = w, f
        if may_write is not None:
            self.may_write = may_write
        if wrote is not None:
            self.wrote = wrote
        if notify is not None:
            self.notify = notify
        if on_refresh is not None:
            self.on_refresh = on_refresh
        self.goal = "character"  # a key of WIZARD_GOALS (the Start page's choice; recommendations and review read it)
        # dataset rows whose Kind this wizard set for the goal, by row key: the Kind it wrote there; and what each of
        # them held before the wizard first changed it (given back on Character while the row still holds the
        # wizard's Kind; a Kind changed since is the user's own and leaves the record)
        self.kind_set: dict[str, str] = {}
        self.kind_prev: dict[str, str] = {}
        self.focus = "face_focus"  # a key of CHARACTER_FOCUS; follows the form (character_focus)
        self.focus_loads = getattr(f, "loads", 0)  # Form.loads when the focus last followed a load (-1: after_load)
        self.focus_stash: dict = {}  # references and probe prompts from before a face only / body only pick
        self.smi: list[dict] = []  # nvidia-smi rows (memory per GPU)
        self.data: dict | None = None  # last dataset scan
        self.recs: dict[str, tuple] = {}
        self.set_up = False  # the identity recipe and the wizard's basics were put in place this session
        self.family = ""  # the model family the last recommendations were made for
        self.model_auto_family = ""  # the family whose MODEL_WIZARD_AUTO values the wizard has put in the form
        self.model_auto_applied: dict[str, object] = {}  # those values by key (the "off" of an extra that holds one)
        self.model_auto_prev: dict[str, object] = {}  # the values they displaced, given back on leaving the family
        self.model_auto_loads = 0  # Form.loads when they were put there (a later load makes them the config's own)
        # a forced set-up (Reset, a goal change after the set-up) cleared the record: the family values it puts in
        # next give back the plain values (MODEL_AUTO_OFF), not what Reset itself wrote over
        self.model_auto_plain_prev = False
        self.put_log: list[str] | None = None  # while set, put() appends each key it wrote

    # ------------------------------------------------------------ seams (the classic page's defaults)

    def may_write(self, key: str) -> bool:
        """The write policy: may the Guide write `key` on its own now (the classic page: always)."""
        return True

    def wrote(self, key: str) -> None:
        """Told after each write the Guide made (the classic page: nothing to do)."""

    def notify(self, text: str, type: str = "info") -> None:  # noqa: A002 - NiceGUI's name for it
        """A message for the user (the classic page: ui.notify)."""

    def mark_focus(self) -> None:
        """Hook: the focus was read back from the form (refresh)."""

    def after_family(self) -> None:
        """Hook: refresh read the family, before the recommendations."""

    def on_refresh(self, cfg: TrainConfig) -> None:
        """Hook: the recommendations are current for the form's config `cfg` (the end of a refresh that got one)."""

    def mark_goal(self) -> None:
        """Hook: the goal changed (or was picked again)."""

    def mark_extras(self) -> None:
        """Hook: the extras were answered (or may have changed)."""

    def recommend(self, cfg: TrainConfig) -> dict[str, tuple]:
        """The recommendations for a config: wizard_recommendations with the Guide's goal, GPUs, scan and focus."""
        return wizard_recommendations(cfg, self.goal, self.smi, self.data, self.focus)

    def put(self, key: str, value) -> None:
        """Write one control's value, as the write policy allows."""
        if self.may_write(key):
            self.w[key].value = value
            self.wrote(key)
            log = getattr(self, "put_log", None)
            if log is not None:
                log.append(key)

    # ------------------------------------------------------------ the goal and the focus

    def is_character(self) -> bool:
        return self.goal == "character"

    def has_face(self) -> bool:
        return self.is_character() and self.focus != "body_only"

    def has_body(self) -> bool:
        return self.is_character() and self.focus != "face_only"

    # ------------------------------------------------------------ recommendations

    def refresh(self):
        """The recommendations for the form as it is now (and the family values, when the family changed). The
        page's version (webui.Wizard.refresh) runs the same steps with its own parts between them."""
        cfg = self.read_focus()
        if cfg is None:
            return
        self.mark_focus()
        self.family = self.family_of(cfg)  # first: the visibility rules read it
        self.after_family()
        cfg = self.take_recommendations(cfg)
        if cfg is not None:
            self.on_refresh(cfg)

    def read_focus(self) -> TrainConfig | None:
        """refresh's first step: the form's config (None while a field is mid-edit) and the focus it is on: with the
        Identity preset, read from the config (character_focus); without it, the focus picked stays, except after a
        load or a roll-back (Form.loads changed, or after_load's mark), where a focus from before it does not belong to
        the config now in the form: loaded_focus (the starting focus unless the config's probes say otherwise). Never
        while the load is under way (its values are not all in yet, the preset's switch last)."""
        try:
            cfg = self.f.to_config()
        except (TypeError, ValueError):
            return None  # a field is mid-edit (e.g. an empty number); keep the last recommendations
        loads = getattr(self.f, "loads", 0)
        if cfg.preset == "identity":
            self.focus = character_focus(cfg)
        elif getattr(self, "focus_loads", loads) != loads and not self.f.in_load():
            self.focus = loaded_focus(cfg)
        if not self.f.in_load():
            self.focus_loads = loads
        return cfg

    def after_load(self):
        """The end of a load or of a roll-back's restore (Form.load_scope's end listener: the owner appends it to
        form.load_end_listeners; the Identity preset's switch and Undo end one too, without counting in Form.loads):
        what came in is the config's own. The family values' stale mark (the next refresh notes the family and
        applies nothing) and the focus's (the next refresh reads it for the form as it is now), then a refresh.
        webui.Wizard.after_load does the same with its page's model conditions between."""
        self.model_auto_loads = -1
        self.focus_loads = -1
        self.refresh()

    def take_recommendations(self, cfg: TrainConfig) -> TrainConfig | None:
        """refresh's step after the family: the recommendations, and the family values when the family changed (they
        may change the form: the config is read again). The config they are current for; None when the form then
        gives none (the last recommendations stand)."""
        self.recs = self.recommend(cfg)
        # never while a load or a roll-back is under way (Form.load_scope): its values are not the Wizard's to change,
        # and the stale mark waits for its end; never from the model source's listener (follow_model_source); never
        # while set_up_identity writes its basics (holding_family: the family's values go in after them)
        if (self.set_up and not self.f.in_load() and not getattr(self, "following_source", False)
                and not getattr(self, "holding_family", False)
                and (self.family != self.model_auto_family or self.model_auto_stale())):
            self.follow_model_auto()  # also a family picked by a custom model path, or after a mid-edit field
            # it may have changed values (and refreshed), or only noted the family: the rows for the form as it is now
            try:
                cfg = self.f.to_config()
            except (TypeError, ValueError):
                return None
            self.recs = self.recommend(cfg)
        return cfg

    def apply(self, keys: list[str]):
        for key in keys:
            rec = self.recs.get(key)
            if rec is not None:
                self.put(key, list(rec[0]) if isinstance(rec[0], list) else rec[0])
            self.refresh()  # later recommendations can depend on earlier ones (save every on steps)

    def set_up_identity(self, force: bool = False):
        """The identity recipe and the wizard's basics (WIZARD_BASICS, the experimental extras off, the
        recommendations that need no choosing: hardware, resolution, references, samples). Once per session unless
        forced (Reset), and only on a form without the identity preset, so a loaded identity config is kept."""
        if self.set_up and not force:
            return
        self.set_up = True
        character = self.is_character()
        if character and self.w["preset_toggle"].value and not force:
            self.model_auto_loads = -1  # stale on purpose: the refresh notes the family and applies nothing
            self.refresh()  # a loaded identity config keeps its own values
            return
        if character:
            if not self.w["preset_toggle"].value:
                self.put("preset_toggle", True)  # applies the identity recipe (the Train tab's switch)
        else:
            self.drop_identity()
        # the family values go on again below, for the model now picked; the preset's load is the wizard's own
        self.model_auto_family, self.model_auto_applied, self.model_auto_prev = "", {}, {}
        self.model_auto_loads = getattr(self.f, "loads", 0)
        # Reset (forced) puts the recommended setup back: a value of the family's keys it writes over is not one to
        # give back on leaving the family, the plain one is
        self.model_auto_plain_prev = force
        self.set_up = True
        # the family's values wait until the basics are in: a bound control's refresh would otherwise put them in
        # half-way and the basics loop write over them (Ideogram 4's learning rate: 1e-4 in the box, 1e-5 recorded)
        self.holding_family = True
        try:
            for key, value in WIZARD_BASICS.items():
                self.put(key, value)
            self.experiments_off()
            if character:
                self.apply_focus()
            else:
                self.drop_likeness()
            self.apply_kind()
            if not (self.w["sample_prompts"].value or "").strip():
                self.put("sample_prompts", "\n".join(suggested_prompts(
                    self.goal, form_trigger(self.w), self.focus)))
        finally:
            self.holding_family = False
        self.refresh()
        self.apply([k for k in WIZARD_AUTO if k in self.recs])
        if not character:  # nothing to score, so the goal's own starting values (WIZARD_BASICS has the person's)
            self.apply([k for k in ("network_type", "lora_rank", "lora_alpha", "learning_rate", "optimizer",
                                    "timestep_sampling") if k in self.recs])
        self.follow_model_auto()
        # the family's values may change what the previews take (Ideogram 4: no turbo LoRA): once more
        self.apply([k for k in ("sample_steps", "sample_cfg", "probe_steps", "probe_cfg") if k in self.recs])
        self.apply(["block_swap"])  # counted again for the rank, type and optimizer that came in after it
        self.notify("Set up for " + {"style": "a style", "object": "an object"}.get(self.goal, "a character / person")
                    + " LoRA with the recommended settings", "info")

    def drop_identity(self):
        """A style or object set-up on a form that has the identity recipe: the switch goes off without restoring the
        snapshot from before it (that would also put back the model and datasets of that moment), and the recipe's
        own settings go back to the config's defaults."""
        toggle = self.w["preset_toggle"]
        if toggle.value:
            self.f.preset_sync = True  # a sync, not a click: no restore of the snapshot
            try:
                self.put("preset_toggle", False)
            finally:
                self.f.preset_sync = False
        defaults = TrainConfig()
        probes = self.preview_probes()
        for key in (*PRESETS["identity"], "face_weight", "body_weight"):
            if key in self.w:
                self.put(key, probes.get(key, getattr(defaults, key)))

    def preview_probes(self) -> dict:
        """The probe steps and CFG the form's preview recipe gives its model ({} where the recipe changes nothing)."""
        engine = getattr(self.f, "rules", None)
        if engine is None or not preview_recipe_for(engine.effective_family(), engine.recipe()):
            return {}
        fam = engine.effective_family()
        want = preview_defaults(fam, engine.recipe(), engine.turbo_on(), engine.sample_model_on(fam))
        return {"probe_steps": want["probe_steps"], "probe_cfg": want["probe_cfg"]}

    def drop_likeness(self):
        """A style or an object has no likeness probes: the references, probe prompts and every setting that needs the
        probes are off (they would refuse to validate without them)."""
        for key, value in NO_LIKENESS_OFF.items():
            if key in self.w:
                self.put(key, list(value) if isinstance(value, list) else value)

    def apply_kind(self):
        """Style or object: each picked dataset's Kind is style or thing, where it is auto or a Kind this wizard wrote
        there and the row still holds (a Kind you chose yourself, even style or thing, is never written over).
        Character: those rows get back what they held before the wizard first changed them. A row whose Kind changed
        since the wizard wrote it is yours and leaves the record. (The write policy is asked for "datasets"; a refused
        write records nothing.) It runs again inside its own writes (the picker's tick listener), so each record is
        made before its write and the write tolerates it being gone afterwards."""
        if not self.set_up:
            return
        picker = self.w["datasets"]
        rows = picker.rows
        for key in list(self.kind_set):  # a row gone, or changed by someone else since: not the wizard's any more
            if key not in rows or _cell(rows[key], "kind") != self.kind_set[key]:
                self.kind_set.pop(key, None)
                self.kind_prev.pop(key, None)
        want = GOAL_KIND.get(self.goal)
        for key, row in list(rows.items()):
            kind = _cell(row, "kind")
            ours = key in self.kind_set
            if want is None:
                if ours and self.may_write("datasets"):
                    back = self.kind_prev.get(key, "auto")
                    self.kind_set.pop(key, None)
                    self.kind_prev.pop(key, None)
                    _set_cell(picker, row, "kind", back)
                    self.wrote("datasets")
            elif _cell(row, "use") and (kind == "auto" or ours) and kind != want:
                if self.may_write("datasets"):
                    prev = self.kind_prev.get(key, kind) if ours else kind
                    self.kind_set[key], self.kind_prev[key] = want, prev
                    _set_cell(picker, row, "kind", want)
                    self.wrote("datasets")

    def kind_state(self) -> dict | None:
        """The Kinds' record for the page's saved state ("wizard_kinds"): {"set": {row key: the Kind written},
        "prev": {row key: the Kind before}}; None when there is none."""
        if not self.kind_set:
            return None
        return {"set": dict(self.kind_set), "prev": {k: v for k, v in self.kind_prev.items() if k in self.kind_set}}

    def restore_kinds(self, saved) -> None:
        """A reload (restore_page): the Kinds' record as saved, when well-formed (plain text by text; prev within set);
        anything else (none saved, a file of an older version or a draft's): no record, so every Kind in the form
        counts as the user's own. A row that no longer holds the recorded Kind leaves it at the next apply_kind."""
        ok = (isinstance(saved, dict) and isinstance(saved.get("set"), dict) and isinstance(saved.get("prev"), dict)
              and all(isinstance(k, str) and isinstance(v, str) for d in (saved["set"], saved["prev"])
                      for k, v in d.items())
              and set(saved["prev"]) <= set(saved["set"]))
        self.kind_set = dict(saved["set"]) if ok else {}
        self.kind_prev = dict(saved["prev"]) if ok else {}

    def set_goal(self, goal: str):
        """The Start page's choice. Before the set-up has run only the choice changes (the set-up applies it when you
        leave the page); after it, the recommended setup for the new goal goes in, as Reset does, and sample prompts
        that were the old goal's suggestions are replaced by the new goal's."""
        if goal not in WIZARD_GOALS or goal == self.goal:
            self.mark_goal()
            return
        trigger = form_trigger(self.w)
        was_suggested = (self.w["sample_prompts"].value or "").strip() == "\n".join(
            suggested_prompts(self.goal, trigger, self.focus))
        self.goal = goal
        self.mark_goal()
        if self.set_up:
            self.reset()
            if was_suggested:
                self.put("sample_prompts", "\n".join(suggested_prompts(goal, trigger, self.focus)))
        self.refresh()

    def set_focus(self, focus: str):
        """One of the five focuses: the probes, references, crops, loss weights and score weights for it."""
        self.set_up_identity()
        for key in ("face_refs", "body_refs", "probe_face_prompt", "probe_body_prompt"):
            if (self.w[key].value or "").strip():  # what the user has, kept for when the focus needs it again
                self.focus_stash[key] = self.w[key].value
        self.focus = focus
        self.focus_loads = getattr(self.f, "loads", 0)  # picked after any load: the next refresh keeps it
        self.apply_focus()
        self.refresh()

    def apply_focus(self):
        values = focus_settings(self.focus, form_trigger(self.w))
        for key, needed in (("face_refs", self.focus != "body_only"), ("body_refs", self.focus != "face_only"),
                            ("probe_face_prompt", self.focus != "body_only"),
                            ("probe_body_prompt", self.focus != "face_only")):
            if needed and (self.focus_stash.get(key) or "").strip():
                values[key] = self.focus_stash[key]  # the user's own, from before it was emptied
        for key, value in values.items():
            self.put(key, "\n".join(value) if isinstance(value, list) else value)

    def follow_trigger(self, was: str | None) -> None:
        """The run's word (form_trigger: the trigger word, else the first picked dataset's own) was `was` and may have
        changed. The prompts the app wrote name the subject, so they follow it, those a focus put aside included; one
        that somebody wrote or edited stays (reworded). `was` None: whichever word they name, for the owner whose
        may_write tells the app's values from a person's. Nothing while a load or a roll-back is under way: its prompts
        are the config's own."""
        now = form_trigger(self.w)
        if now == was or self.f.in_load():
            return
        for key in APP_PROMPTS:
            want = reworded(key, self.w[key].value, was, now, self.goal)
            if want is not None and want != self.w[key].value:
                self.put(key, want)
            aside = reworded(key, self.focus_stash.get(key), was, now, self.goal)
            if aside is not None:
                self.focus_stash[key] = aside

    def new_training(self, _prev, now) -> None:
        """A person picked a different dataset (the picker's user_listeners, which also clear the boxes: rules.
        reset_subject_settings). The references a focus put aside are the last run's too, and the next focus that needs
        them would compare with the last person: the ones outside the picked folders go, and with none left the folders
        themselves are the references, as a new dataset fills an empty box."""
        for key in ("face_refs", "body_refs"):
            aside = [x for x in str(self.focus_stash.get(key) or "").splitlines() if x.strip()]
            if aside:
                self.focus_stash[key] = "\n".join([x for x in aside if _inside_any(x, now)] or now)

    def scanned(self, advanced: bool = False):
        """A dataset scan arrived (`data` set): the recommendations follow it, and without Advanced the steps,
        resolutions and look warm-up it recommends go in."""
        self.refresh()
        self.apply([k for k in ("steps", "resolutions", "look_warmup") if k in self.recs and not advanced])

    def reset(self):
        self.set_up_identity(force=True)
        self.extras_answer(False, quiet=True)

    # ------------------------------------------------------------ the family values (MODEL_WIZARD_AUTO)

    def model_auto_stale(self) -> bool:
        """A config was loaded into the form since the wizard put its family values there: they are not its any more."""
        return self.model_auto_loads != getattr(self.f, "loads", 0)

    def model_auto_state(self) -> dict | None:
        """The bookkeeping of the family values for the page's saved state (page_state's "wizard_model_auto"): which
        family they were put in for, what they put and what each displaced; None while the wizard is not set up or a
        loaded config made them stale (a reload then notes the family again and applies nothing)."""
        if not self.set_up or self.model_auto_stale():
            return None
        return {"family": self.model_auto_family, "applied": dict(self.model_auto_applied),
                "prev": dict(self.model_auto_prev)}

    @staticmethod
    def family_of(cfg: TrainConfig) -> str:
        """The wizard's family for a config: refresh's self.family and restore_model_auto's check read it here."""
        return cfg.arch_name()

    @staticmethod
    def model_auto_fits(saved, family: str) -> bool:
        """Is a saved record of the family values (model_auto_state's shape) valid for `family`: a known family equal
        to it, applied within that family's MODEL_WIZARD_AUTO keys, prev within applied, plain JSON values."""
        from rulztrainer.config import ARCH_NAMES

        def plain_values(d) -> bool:
            return isinstance(d, dict) and all(isinstance(k, str) and (v is None or isinstance(v, (str, int, float)))
                                               for k, v in d.items())

        return (isinstance(saved, dict) and saved.get("family") == family
                and family in ARCH_NAMES and plain_values(saved.get("applied")) and plain_values(saved.get("prev"))
                and set(saved["applied"]) <= set(MODEL_WIZARD_AUTO.get(family, ()))
                and set(saved["prev"]) <= set(saved["applied"]))

    def model_selecting(self) -> tuple:
        return (tuple(self.w[k].value if self.w.get(k) is not None else None for k in self.MODEL_SELECTING),
                copy.deepcopy(self.f.explicit_arch))

    def take_model_auto(self) -> tuple:
        """Form.load_with_undo's keeper, at its snapshot: the record (None while not set up or stale) and the values
        that decide the family."""
        return copy.deepcopy(self.model_auto_state()), self.model_selecting()

    def put_back_model_auto(self, kept: tuple) -> None:
        """Form.load_with_undo's keeper, after the roll-back's load scope has ended: restore_model_auto decides for the
        Wizard as it is now (as on a reload). Only for a roll-back, never a reload: when that ended with the stale mark
        because the form gives no config (the Wizard set up), and the model-selecting values and the type are the
        kept ones, and the kept record is valid for its own family, the kept record is current again (the roll-back
        has put back the form it was taken from; its family cannot be read from a form without a config)."""
        saved, model = kept
        self.restore_model_auto(saved)
        if (self.set_up and self.model_auto_loads == -1 and isinstance(saved, dict)
                and self.model_auto_fits(saved, saved.get("family")) and self.model_selecting() == model):
            self.model_auto_family = saved["family"]
            self.model_auto_applied, self.model_auto_prev = dict(saved["applied"]), dict(saved["prev"])
            self.model_auto_loads = getattr(self.f, "loads", 0)

    def restore_model_auto(self, saved) -> None:
        """A reload or Reset (restore_page, right after set_up is put back), decided here, never later, so the first
        refresh applies nothing and changes nothing in the page's saved state (a family that differs is not read as a
        model switch):
        - the wizard not set up: a fresh wizard's bookkeeping (no family, nothing applied), current;
        - set up, the saved bookkeeping valid for the form as restored: it, current. Valid: a known family equal to
          the wizard's for the form (family_of), applied within that family's MODEL_WIZARD_AUTO keys, prev within
          applied, plain JSON values;
        - set up, anything else (none saved, a file of 4.75.1 or older, another family, not well-formed): the form's
          family noted with nothing applied, current (what the stale mark gives at the first refresh, done now); only
          a form that gives no config gets the stale mark."""
        loads = getattr(self.f, "loads", 0)
        if not self.set_up:
            self.model_auto_family, self.model_auto_applied, self.model_auto_prev = "", {}, {}
            self.model_auto_loads = loads
            return
        try:
            family = self.family_of(self.f.to_config())
        except Exception:  # noqa: BLE001 - a form that cannot give a config: the stale mark, the first refresh decides
            self.model_auto_loads = -1
            return
        ok = self.model_auto_fits(saved, family)
        self.model_auto_family = family
        self.model_auto_applied = dict(saved["applied"]) if ok else {}
        self.model_auto_prev = dict(saved["prev"]) if ok else {}
        self.model_auto_loads = loads

    def follow_model_auto(self):
        """Put the picked family's MODEL_WIZARD_AUTO values over the identity recipe's (MOSS-Image: reference timesteps,
        weight decay 1e-4, no preview skip layer), and give the previous family's back the values they displaced while
        they are still the ones the wizard put there. The identity preset applies once, when it is switched on; nothing
        re-applies it after. A loaded config is kept as it is (its family counts as followed). Nothing while a load or
        a roll-back is under way (Form.load_scope; the stale mark is not used up either: after_load runs at its end),
        and nothing from the model source's listener (follow_model_source: before the Train tab's model rules)."""
        if not self.set_up or self.f.in_load() or getattr(self, "following_source", False):
            return
        if self.model_auto_stale():
            self.model_auto_family, self.model_auto_applied, self.model_auto_prev = self.family, {}, {}
            self.model_auto_loads = getattr(self.f, "loads", 0)
            self.model_auto_plain_prev = False  # the loaded values are the config's own
        if self.family == self.model_auto_family:
            return
        for key, value in list(self.model_auto_applied.items()):
            if _same(self.w[key].value, value):
                self.put(key, self.model_auto_prev.get(key, MODEL_AUTO_OFF[key]))
        self.model_auto_applied, self.model_auto_prev = {}, {}
        self.model_auto_family = self.family  # first, so the refreshes below do not come back here
        plain = getattr(self, "model_auto_plain_prev", False)
        self.model_auto_plain_prev = False
        self.refresh()
        keys = [k for k in MODEL_WIZARD_AUTO.get(self.family, ()) if k in self.recs]
        # what each displaced (unknown when it already held the family's value, as after Reset: the plain default;
        # after a forced set-up the plain default too: the value there is one Reset wrote over)
        prev = {k: MODEL_AUTO_OFF[k] if plain or _same(self.w[k].value, self.recs[k][0]) else self.w[k].value
                for k in keys}
        written, was = [], getattr(self, "put_log", None)
        self.put_log = written
        try:
            self.apply(keys)
        finally:
            self.put_log = was
            if was is not None:
                was.extend(written)
        # only the keys it wrote (a key the write policy refused stays the form's own: nothing to give back)
        self.model_auto_applied = {k: self.recs[k][0] for k in keys if k in written}
        self.model_auto_prev = {k: v for k, v in prev.items() if k in written}

    # ------------------------------------------------------------ the experimental extras

    def experiment_off(self, ex: dict):
        """An extra's off value: its own, except where the wizard put the family's (MOSS-Image's reference timesteps)."""
        if self.model_auto_stale():
            return ex["off"]  # a loaded config's own value, not the wizard's
        if ex["key"] not in self.model_auto_applied and ex["key"] == "timestep_sampling" \
                and getattr(self, "goal", "") == "style":
            return "logsnr"  # a style's own sampler (the recommendation) is the wizard's setup, not an extra
        return self.model_auto_applied.get(ex["key"], ex["off"])

    def experiment_on(self, ex: dict) -> bool:
        if ex.get("on"):  # an extra with a second control that turns it on too (held-out photos: a number or a percentage)
            return bool(ex["on"](self))
        return not _same(self.w[ex["key"]].value, self.experiment_off(ex))

    def experiments_off(self):
        for ex in EXPERIMENTS:
            self.put(ex["key"], self.experiment_off(ex))
            for key, value in (ex.get("also_off") or {}).items():
                self.put(key, value)

    def extras_answer(self, yes: bool, quiet: bool = False):
        self.extras_yes = yes
        if not yes:
            changed = [ex["title"] for ex in EXPERIMENTS if self.experiment_on(ex)]
            self.experiments_off()
            if changed and not quiet:
                self.notify(f"Turned off: {', '.join(changed)}", "info")
        self.mark_extras()
        self.refresh()
