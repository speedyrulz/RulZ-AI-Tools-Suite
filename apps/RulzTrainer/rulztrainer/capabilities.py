"""What each model family cannot do: the one table behind both the run-start refusal (TrainConfig.validate_sdxl and
the video-frame check in TrainConfig.validate) and the WebUI (webui.py greys the setting out, filters its choices and
shows the reason as soon as the model is picked).

A rule names a TrainConfig field, the values the family accepts (Only) or refuses (Forbid), the value the WebUI puts
back when it has to reset the setting, and the reason. Nothing is imported from config.py (config.py imports this
module), so the table is plain data and holds no TrainConfig default except in `default`.

Settings that are rewritten and not refused (SDXL's max_token_length and timestep_sampling) stay in code
(TrainConfig.validate_sdxl)."""
from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass

# families that train on video clips (train_frames) and render samples and probes as clips (sample_frames,
# probe_frames). MiniMax H3 is the video + audio model, not MiniMax-H3-Image or P-H3-Image (stills only).
VIDEO_FAMILIES = ("pan2", "minimax_h3", "wan22_5b", "ltx2", "ltx25", "wan22_14b", "wan22_14b_i2v")
# families that train edit LoRAs from control + target picture pairs (DatasetSpec.control_dir)
EDIT_FAMILIES = ("fibo2",)
# families whose model forward takes `token_keep` (thinning.py: background_kept half / quarter), mapped to the patch
# factor (how many 16 px latent cells one image token of the model covers per side). A family is added only when its
# forward honours `token_keep` (tests/test_background_kept.py guards it, tests/test_background_kept_<family>.py prove
# it). Factor 2 (MiniMax-H3-Image, P-H3-Image: the model patchifies 2x2 cells): the trainer picks tokens and the loss
# reads their cells (Trainer._draw_keep, thinning.token_subject / token_cells). The key is the family's arch name.
# Only Krea 2 is measured on a GPU (README).
BACKGROUND_KEPT = {"krea2": 1, "moss_image": 1, "fibo2": 1, "qwen_image21": 1, "flux3_klein": 1, "flux2_klein": 1,
                   "flux2_klein4b": 1, "ideogram4": 1, "ideogram46": 1, "zimage": 1, "anima": 1, "minimax_h3_image": 2, "p_h3_image": 2}
FRAME_KEYS = ("sample_frames", "probe_frames", "train_frames")


# Keel's lookahead on the held-out photos' score and its timestep-sampling switches at the pulls (config.py,
# TrainConfig.validate_lookahead_stages). A rule on these applies only while keel_lookahead is on, and config.validate
# skips it unless the optimizer is a Keel as well (the settings are ignored, never refused, otherwise).
LOOKAHEAD_STAGE_KEYS = ("keel_lookahead_holdout", "keel_lookahead_switch1", "keel_lookahead_switch2")


def background_kept_names() -> str:
    """The background_kept families as a readable list: "Krea 2", "A and B", "A, B and C"."""
    names = [display_name(f) for f in BACKGROUND_KEPT]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def edit_training(family: str) -> bool:
    """True when the model family can train edit LoRAs from control + target picture pairs."""
    return family in EDIT_FAMILIES


# families that learn voices from clips with their own sound (Arch.trains_audio): LTX-2.3, LTX-2.5 and MiniMax H3
SOUND_FAMILIES = ("ltx2", "ltx25", "minimax_h3")
# families that also learn a voice from plain sound recordings in the dataset folder (Arch.trains_recordings)
RECORDING_FAMILIES = ("minimax_h3",)
# the families whose main blocks' feed-forward runs in token chunks (ffn_chunk_rows; all run h3/model.py's transformer)
FFN_CHUNK_FAMILIES = ("minimax_h3", "p_h3_image", "minimax_h3_image")


def trains_sound(family: str) -> bool:
    """True when the model family trains on the sound of video clips (audio_loss_weight applies)."""
    return family in SOUND_FAMILIES


def trains_recordings(family: str) -> bool:
    """True when the model family trains on plain sound recordings (wav, mp3, ...) in the dataset folder."""
    return family in RECORDING_FAMILIES

# every family's Arch.label (a test compares them): the Runs list names each run's model before PyTorch is loaded, which
# rulztrainer.archs needs
_NAMES = {"moss_image": "MOSS-Image", "fibo2": "FIBO 2.0 (Bria)", "krea2": "Krea 2", "qwen_image21": "Qwen-Image 2.1",
          "flux3_klein": "FLUX 3 Klein", "flux2_klein": "FLUX.2 Klein 9B", "flux2_klein4b": "FLUX.2 Klein 4B",
          "ideogram4": "Ideogram 4", "ideogram46": "Ideogram 4.6", "minimax_h3": "MiniMax H3",
          "p_h3_image": "P-H3-Image", "minimax_h3_image": "MiniMax-H3-Image", "pan2": "PAN 2",
          "wan22_5b": "Wan 2.2 TI2V-5B", "wan22_14b": "Wan 2.2 T2V-A14B", "wan22_14b_i2v": "Wan 2.2 I2V-A14B",
          "ltx2": "LTX-2.3", "ltx25": "LTX-2.5", "sdxl": "SDXL", "zimage": "Z-Image", "anima": "Anima",
          "ostris_mgit": "Ostris MGIT"}


def display_name(family: str) -> str:
    """The family as a person reads it (the model's label: "SDXL", "Krea 2"), the family key when it has none."""
    if family in _NAMES:
        return _NAMES[family]
    try:
        from .archs import arch_by_name

        return arch_by_name(family).label or family
    except Exception:  # noqa: BLE001 - an unknown family or an import problem must not break a message
        return family


def _same(a, b) -> bool:
    """a == b, where True is not 1, and strings compare without case (optimizer names)."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    try:
        return a == b
    except Exception:  # noqa: BLE001
        return False


@dataclass(frozen=True)
class Rule:
    """One setting of one family. `only`: the values it accepts; `forbid`: the values it refuses (use one of the two).
    `default`: what the WebUI resets the setting to (and what a missing or None value counts as). `when`: (field,
    values): the rule applies only while that other field holds one of them (the run-start check reads it; the WebUI
    ignores it and applies the rule always)."""

    key: str
    reason: str
    only: tuple = ()
    forbid: tuple = ()
    default: object = None
    when: tuple | None = None
    ignored: bool = False  # the run never reads the setting (harmless): the WebUI greys it out and resets it quietly,
    # and the run-start check lets any value through (a refusal is for a setting that would fail or silently differ)

    def allows(self, value) -> bool:
        if value is None:
            value = self.default
        if self.only:
            return any(_same(value, v) for v in self.only)
        return not any(_same(value, v) for v in self.forbid)

    def applies(self, get) -> bool:
        if self.when is None:
            return True
        other, values = self.when
        return any(_same(get(other), v) for v in values)

    def single(self, options=None) -> bool:
        """Only one value is left to choose (of `options`, when given): the WebUI disables the control."""
        if options is None:
            return True
        return sum(1 for o in options if self.allows(o)) <= 1


def _only(key, reason, *values, default=None, when=None, ignored=False) -> Rule:
    return Rule(key, reason, only=tuple(values), default=values[0] if default is None else default, when=when,
                ignored=ignored)


def _forbid(key, reason, *values, default) -> Rule:
    return Rule(key, reason, forbid=tuple(values), default=default)


# SDXL (a LoRA on the UNet): each rule is one refusal. "auto" settings that name nothing for SDXL (transformer_quant,
# the downloads, the checkpointing's kept blocks) resolve to off; a fresh SDXL config trips none of them.
_SDXL = [
    _only("block_swap", "the UNet is not swapped block by block (its 2.6B weights fit a 12 GB card)", 0),
    _forbid("multi_gpu", "the UNet cannot be split across GPUs here (use off or data_parallel)", "model_split",
            default="off"),
    _only("activation_offload", "diffusers' checkpointing is all or nothing", False),
    _only("checkpoint_save_attention", "diffusers' checkpointing is all or nothing", False),
    _only("attn_localize", "it reads the transformer blocks' attention and states, which SDXL's UNet does not expose "
                           "that way", False),
    _only("id_align", "it reads the transformer blocks' attention and states, which SDXL's UNet does not expose "
                      "that way", False),
    _only("body_align", "it reads the transformer blocks' attention and states, which SDXL's UNet does not expose "
                        "that way", False),
    _forbid("optimizer", "keel5_fb, keel3_fb and hull read the face-token taps and region gains of the transformer "
                         "blocks; use adamw, adamw8bit, adafactor, automagic3/5, keel5, keel3, muon or normuon",
            "keel5_fb", "keel3_fb", "hull", default="adamw8bit"),
    _only("keel_face_gain", "the face-token gain hooks the transformer blocks' outputs, which SDXL does not have in "
                            "that form", 0.0, when=("optimizer", ("keel5", "keel5_fb", "keel3", "keel3_fb"))),
    _only("training_maps", "its attention heat maps are read inside the transformer blocks, which SDXL's UNet does "
                           "not expose that way", False),
    _only("transformer_quant", "nvfp4 is not available for SDXL's UNet; use auto, none, int8 or int8_convrot (the "
                               "UNet's attention and feed-forward linears)", "auto", "none", "int8", "int8_convrot"),
    _only("sample_model_quant", "nvfp4 is not available for SDXL's UNet; use auto, none, int8 or int8_convrot",
          "auto", "none", "int8", "int8_convrot"),
    _only("loss_type", "its loss is the model's own epsilon / v-prediction MSE; use mse", "mse"),
    _forbid("loss_weighting", "sigma_sqrt is a flow-matching weight with no meaning for SDXL's epsilon / "
                              "v-prediction loss; use none or min_snr", "sigma_sqrt", default="none"),
    _only("finetune", "SDXL trains a LoRA only here", False),
    _only("network_type", "SDXL's LoRA file is kohya's plain lora_down / lora_up layout; use lora, psoft or hra (which "
                          "save as one)", "lora", "psoft", "hra"),
    _only("dora", "SDXL's LoRA file is kohya's plain lora_down / lora_up layout; keep DoRA off", False),
    _only("train_text_embedder", "SDXL has no text projection inside its UNet, and its text encoders are not "
                                 "trained", False),
    # (turbo_lora is allowed: DMD2's LoRA, 8 steps at CFG 1 with an LCM sampler; "" = Euler at 30 steps, CFG 6)
    _only("sample_lora", "no such LoRA exists for SDXL here (auto and empty both mean none)", "auto", "",
          default="auto"),
    _only("training_adapter", "no such LoRA exists for SDXL here (auto and empty both mean none)", "auto", "",
          default="auto"),
    _only("checkpoint_keep_blocks", "SDXL's checkpointing is all or nothing (diffusers'); use -1 or 0", -1, 0),
    # (its sampler does step in flow levels, but the facade's scale is nobody else's: level 1 does not exist for an
    # epsilon model (the top timestep is 0.936), and timestep 500 is level 0.62, so a list copied from anywhere would
    # quietly render something else)
    _only("sample_sigmas", "SDXL's noise levels are its 1000 training timesteps, not a scale from 0 to 1 (a plain SDXL "
                           "model has no level 1), and the lists people publish for it are timesteps or ComfyUI's own "
                           "sigmas from 14.6 down; leave it empty and use sample_steps", ""),
]
# SDXL's transformer_quant and sample_model_quant: auto / none / int8 / int8_convrot pass (any case), nvfp4 and
# anything else is refused at the start, as the loader (sdxl/loading.py _validate_quant) would refuse it later

_FRAME_REASONS = {
    "sample_frames": "frames above 1 need a video model ({video}): this model renders stills",
    "probe_frames": "frames above 1 need a video model ({video}): this model renders stills",
    "train_frames": "frames above 1 (video clip training) need a video model ({video}): this model trains on stills",
}

# SDXL's CLIP encoders are loaded as they are (sdxl/loading.py never reads text_encoder_quant)
_SDXL.append(_only("text_encoder_quant", "SDXL's CLIP text encoders stay unquantized", "auto", ignored=True))

# resolution_shift moves the sampled noise levels; neither family samples them (SDXL trains on its own DDPM timesteps,
# MiniMax-H3-Image on its 6 sampling sigmas as drawn), so the setting does nothing there
_SDXL.append(_only("resolution_shift", "SDXL trains on the model's own timesteps (timestep_sampling: reference), "
                                       "which no shift moves", False, ignored=True))

# Wan 2.2 TI2V-5B (rulztrainer.wan22): everything PAN 2 trains with, checked on the port without weights (block swap
# and the model split through model.layers / split_tail_modules, compile_blocks, int8 / nvfp4 on the blocks' linears,
# LoRA / LoKr / LoHa / GLoRA / OFT / BOFT / DoRA and fine-tune on the block linears, the text projection with train_text_embedder, gradient
# checkpointing, the alignment taps on stills). Only the text length is its own: UMT5 always encodes 512 tokens, the
# length Wan was trained with (WanPipeline's max_sequence_length), so max_token_length is not read.
_WAN22 = [_only("max_token_length", "Wan 2.2 always encodes 512 UMT5 tokens, the length it was trained with", 1024,
                ignored=True)]

# LTX-2.3 (rulztrainer.ltx2): its video VAE's latent cell is 32 px, where every region map (face cells, parts, the
# subject's cells) is cut in 16 px cells, and the model sets no token layout for the attention taps, so the features
# built on them are refused; its text projection (the connectors) runs only while captions are cached, and Gemma always
# encodes 1024 tokens (the connectors' registers need them all).
_LTX_CELLS = "LTX-2.3's latent cells are 32 px and the region maps are cut in 16 px cells"
_LTX_TAPS = "it reads the attention taps' token layout, which LTX-2.3 does not set"
_LTX2 = [
    _only("attn_localize", _LTX_TAPS, False),
    _only("id_align", _LTX_TAPS, False),
    _only("body_align", _LTX_TAPS, False),
    _only("training_maps", _LTX_TAPS, False),
    _forbid("optimizer", "keel5_fb, keel3_fb and hull read the face-token taps and region gains, which LTX-2.3 does not "
                         "have; use adamw, adamw8bit, adafactor, automagic3/5, keel5, keel3, muon or normuon",
            "keel5_fb", "keel3_fb", "hull", default="adamw8bit"),
    _only("keel_face_gain", "the face-token gain needs the taps' token layout, which LTX-2.3 does not set", 0.0,
          when=("optimizer", ("keel5", "keel5_fb", "keel3", "keel3_fb"))),
    _only("id_loss_weight", f"the identity loss needs a face region map and a differentiable decode: {_LTX_CELLS}",
          0.0),
    _only("region_weights", _LTX_CELLS, False),
    _only("region_class_weights", _LTX_CELLS, ""),
    _only("element_boost", _LTX_CELLS, False),
    _only("region_watch", _LTX_CELLS, False),
    _only("region_steer", _LTX_CELLS, False),
    _only("region_sweep_every", f"the region sweeps read the parts maps: {_LTX_CELLS}", 0),
    _only("holdout_images", f"held-out pictures are read by the region sweeps: {_LTX_CELLS}", 0),
    _only("holdout_percent", f"held-out pictures are read by the region sweeps: {_LTX_CELLS}", 0.0),
    _only("keel_lookahead_holdout", f"the lookahead's held-out score is read by the region sweeps: {_LTX_CELLS}", False,
          when=("keel_lookahead", (True,))),
    _only("step_up_holdout", f"the step-up's held-out score is read by the region sweeps: {_LTX_CELLS}", False,
          when=("resolution_step_up", (True,))),
    _only("reward_steps", "reward fine-tuning renders on a 16 px latent grid; LTX-2.3's is 32 px", 0),
    _only("train_text_embedder", "LTX-2.3's text projection (its connectors) runs while the captions are cached, "
                                 "outside the transformer", False),
    _only("max_token_length", "LTX-2.3 always encodes 1024 Gemma tokens (its connectors' registers need them all)",
          1024, ignored=True),
]

# LTX-2.5 (rulztrainer.ltx2.loading25): the same refusals, for the same reasons (its VAE is 32 px per cell, its connectors
# run while captions are cached, Gemma 4 encodes 1024 tokens)
_LTX25 = [dataclasses.replace(rule, reason=rule.reason.replace("LTX-2.3", "LTX-2.5")) for rule in _LTX2]

# Wan 2.2 A14B (T2V and I2V, rulztrainer.wan22): two 14B experts that the trainer swaps through the GPU one at a time
# (a WanExpertPair). Its VAE is the 8x Wan 2.1 one, so a latent cell is 8 px and a token 16 px, not the 5B's 16 and 32:
# the region maps and what is built on them, and the attention taps' token layout, are not set for it (as for LTX).
# What the pair cannot do: block swap (the pair is the swap), compile and kept blocks (the experts alternate), the
# weight average, fine-tuning (two windowed 14B models), several GPUs, races and the render helpers (they read one
# model).
_WAN14_CELLS = "Wan 2.2 A14B's latent cells are 8 px and the region maps are cut in 16 px cells"
_WAN14_TAPS = "it reads the attention taps' token layout, which Wan 2.2 A14B does not set"
_WAN14_PAIR = "Wan 2.2 A14B trains two experts that swap through the GPU: "
# (its experts draw their noise levels inside their own ranges, without timestep_sampling: a switch would change nothing)
_WAN14_SWITCH = "Wan 2.2 A14B's experts draw their noise levels without timestep_sampling, so a switch would change nothing"
_WAN22_14B = [
    _only("attn_localize", _WAN14_TAPS, False),
    _only("id_align", _WAN14_TAPS, False),
    _only("body_align", _WAN14_TAPS, False),
    _only("training_maps", _WAN14_TAPS, False),
    _forbid("optimizer", "keel5_fb, keel3_fb and hull read the face-token taps and region gains, which Wan 2.2 A14B does "
                         "not have; use adamw, adamw8bit, adafactor, automagic3/5, keel5, keel3, muon or normuon",
            "keel5_fb", "keel3_fb", "hull", default="adamw8bit"),
    _only("keel_face_gain", "the face-token gain needs the taps' token layout, which Wan 2.2 A14B does not set", 0.0,
          when=("optimizer", ("keel5", "keel5_fb", "keel3", "keel3_fb"))),
    _only("id_loss_weight", f"the identity loss needs a face region map and a differentiable decode: {_WAN14_CELLS}",
          0.0),
    _only("region_weights", _WAN14_CELLS, False),
    _only("region_class_weights", _WAN14_CELLS, ""),
    _only("element_boost", _WAN14_CELLS, False),
    _only("region_watch", _WAN14_CELLS, False),
    _only("region_steer", _WAN14_CELLS, False),
    _only("region_sweep_every", f"the region sweeps read the parts maps: {_WAN14_CELLS}", 0),
    _only("holdout_images", f"held-out pictures are read by the region sweeps: {_WAN14_CELLS}", 0),
    _only("holdout_percent", f"held-out pictures are read by the region sweeps: {_WAN14_CELLS}", 0.0),
    _only("keel_lookahead_holdout", f"the lookahead's held-out score is read by the region sweeps: {_WAN14_CELLS}",
          False, when=("keel_lookahead", (True,))),
    _only("step_up_holdout", f"the step-up's held-out score is read by the region sweeps: {_WAN14_CELLS}", False,
          when=("resolution_step_up", (True,))),
    _only("keel_lookahead_switch1", _WAN14_SWITCH, "", when=("keel_lookahead", (True,))),
    _only("keel_lookahead_switch2", _WAN14_SWITCH, "", when=("keel_lookahead", (True,))),
    _only("reward_steps", "reward fine-tuning renders through one model; the expert pair swaps", 0),
    _only("train_text_embedder", "the text projection is inside each expert; it is not trained here", False),
    _only("block_swap", _WAN14_PAIR + "the experts are the swap (a 14B expert is moved in and out whole)", 0),
    _only("block_swap_compile", _WAN14_PAIR + "there is no block swap to compile", False),
    _only("compile_model", _WAN14_PAIR + "a compiled graph would recompile at every swap", False, "auto"),
    _only("checkpoint_keep_blocks", _WAN14_PAIR + "the kept-block calibration measures one model; use -1 or 0", -1, 0),
    _only("finetune", _WAN14_PAIR + "a 14B fine-tune needs its own windows; LoRA only", False),
    _only("multi_gpu", _WAN14_PAIR + "data parallel and the model split read one model; use off", "off"),
    _only("race", _WAN14_PAIR + "a race trains several configurations of one model", False),
    _only("probe_async", _WAN14_PAIR + "a second GPU would need its own pair of experts", False),
    _only("sample_async", _WAN14_PAIR + "a second GPU would need its own pair of experts", False),
    _only("maps_async", _WAN14_PAIR + "a second GPU would need its own pair of experts", False),
    _only("sweep_async", _WAN14_PAIR + "a second GPU would need its own pair of experts", False),
    _only("sample_model_path", _WAN14_PAIR + "a sampling model is one transformer, the pair has two (the Lightning "
                                             "LoRA pair is turbo_lora / turbo_lora_2)", ""),
    # what the trainer's start check (runplan.check_expert_pair_settings) refuses as well, so the WebUI greys it out
    _only("race_follow", _WAN14_PAIR + "a race trains several configurations of one model", False),
    _only("race_configs", _WAN14_PAIR + "a race trains several configurations of one model", []),
    _only("block_audit_every", _WAN14_PAIR + "the block audit switches one model's blocks off", 0),
    _only("isolation", _WAN14_PAIR + "LoRA Isolation's trigger-free pass draws noise levels of its own, which could "
                                     "fall in the idle expert's range", False),
    _only("selftrain", _WAN14_PAIR + "self-training renders and trains on one model", False),
    # (empty, as the config's list or the form's one-path-per-line text)
    _only("soup_files", _WAN14_PAIR + "a seed soup reads each LoRA as one file; the pair saves one per expert", [], "",
          default=""),
    _only("noise_files", _WAN14_PAIR + "the probe noise check reads each LoRA as one file; the pair saves one per "
                                       "expert", [], "", default=""),
    _only("activation_offload", _WAN14_PAIR + "the activation offload is set on one model", False),
    # the weight average and the render helpers read one model: the run skips them for the pair (not refused: their
    # defaults, 0.98 and auto, are on)
    _only("lora_ema", _WAN14_PAIR + "the weight average (EMA) is not kept for the pair's adapters", 0.0, ignored=True),
    _only("remote_render", _WAN14_PAIR + "the render helper loads one model; samples and probes render here", "off",
          ignored=True),
    _only("max_token_length", "Wan 2.2 always encodes 512 UMT5 tokens, the length it was trained with", 1024,
          ignored=True),
]

# Anima (rulztrainer.anima): a LoRA on the blocks. Not in this release: a full fine-tune (the generic path is untested on
# the model, and the extracted LoRA's kohya export has not been run on it), the text projection (its LLM adapter is the
# text side, and it is never trained: its output is cached with every caption), and a quantized text encoder (the 0.6B
# Qwen3 stays fp32, as ComfyUI runs it).
_ANIMA = [
    _only("finetune", "a full fine-tune is not yet supported for Anima: train a LoRA", False),
    _only("train_text_embedder", "Anima has no text projection inside the DiT: its text side is the LLM adapter, which is "
                                 "never trained (its output is cached with every caption)", False),
    _only("text_encoder_quant", "Anima's 0.6B Qwen3 text encoder stays fp32 (the cached features depend on it); use auto "
                                "or none", "auto", "none"),
    # the file is kohya's plain lora_down / lora_up layout (lora.export_state_dict refuses the rest when it saves)
    _only("network_type", "Anima's LoRA file is kohya's plain lora_down / lora_up layout, as sd-scripts writes it; use "
                          "lora, psoft or hra (which save as one)", "lora", "psoft", "hra"),
    _only("dora", "Anima's LoRA file is kohya's plain lora_down / lora_up layout; keep DoRA off", False),
]

# Ostris MGIT (rulztrainer.mgit; experimental): a masked-decode model that writes a picture as a grid of discrete codes. It has
# no noise and no velocity: a step hides a share of the codes ("sigma" is that share) and the model guesses them, so every
# feature that mixes noise into a picture by hand, or reads a predicted noise or velocity, or decodes a predicted clean
# picture, has nothing to read. It also has no turbo, sampling or training LoRA, trains a LoRA only (the full fine-tune's
# windowed path was not built for it), and the likeness boosters that read its attention and hidden states or change its
# loss by region are not built for it. Every refusal names what to do instead; a fresh MGIT config trips none of them.
# What stays on, tested with a tiny model: region weighting (face / person), the loss watch, per-image learning rates, a
# regularisation dataset, caption dropout, flips, batches and accumulation, every timestep-sampling mode, the weight
# average, weight noise, races one after another, probes, samples and resuming, and the readings that only observe: the
# training maps, the region sweeps and the held-out photos (their reader counts hidden codes, mgit/readings.py). What
# ACTS on a reading (the held-out best checkpoint and stop, Keel's lookahead on it) stays off: in both measured runs the
# held-out score was still creeping up after likeness had stopped rising (README, Measured readings).
_MGIT_NOISE = "Ostris MGIT has no noise or velocity: it hides image codes and guesses them"
_MGIT_TAPS = ("it adds a loss from the attention taps' attention or hidden states, which is not built for Ostris MGIT "
              "in this version (the training maps read its attention, for display only)")
_MGIT_DECODE = "it needs a predicted clean picture from a noise prediction, which Ostris MGIT does not make"
_MGIT_REGION = ("it changes or reads the training step's loss region by region, which is not built for Ostris MGIT in "
                "this version (the region sweeps and the held-out photos are)")
_MGIT_WATCH_ONLY = ("a reading that kept rising after likeness had stopped in the test runs on Ostris MGIT, so nothing acts "
                    "on it")
_MGIT_OFF = "is not built for Ostris MGIT in this version"
_MGIT = [
    # LoRA Isolation's trigger-free pass adds the noise by hand; its pairs and fused triggers need none of that, so only
    # the pass is refused (the WebUI resets the weight to 0 whatever isolation is; a run refuses it while isolation is on)
    _only("dop_weight", _MGIT_NOISE + ", and the trigger-free (DOP) pass holds a noised prediction to the model's own; "
                        "set DOP weight to 0 (Isolation's pairs and fused triggers still work)", 0.0,
          when=("isolation", (True,))),
    _only("region_prior_weight", _MGIT_NOISE + ", so there is no prediction to hold the background to; set it to 0", 0.0),
    _only("id_loss_weight", f"the identity loss {_MGIT_DECODE}", 0.0),
    _only("reward_steps", "reward fine-tuning samples with a noise sampler and a stochastic step, which Ostris MGIT does not "
                          "have", 0),
    _only("attn_localize", _MGIT_TAPS, False),
    _only("id_align", _MGIT_TAPS, False),
    _only("body_align", _MGIT_TAPS, False),
    _forbid("optimizer", "keel5_fb, keel3_fb and hull read the face-token taps and region gains, which Ostris MGIT does not "
                         "have; use adamw, adamw8bit, adafactor, automagic3/5, keel5, keel3, muon or normuon",
            "keel5_fb", "keel3_fb", "hull", default="adamw8bit"),
    _only("keel_face_gain", "the face-token gain needs the taps' hidden states, which Ostris MGIT's model does not "
                            "record", 0.0, when=("optimizer", ("keel5", "keel5_fb", "keel3", "keel3_fb"))),
    _only("loss_type", "the band loss splits the noise and the picture into frequency bands, and Ostris MGIT's loss is the "
                       "cross-entropy on the hidden codes; use mse", "mse"),
    _only("signal_correction_noise", "it mixes the picture into the training noise, and Ostris MGIT hides picture codes "
                                     "instead of adding noise; use 0", 0.0),
    _only("sample_sigmas", "Ostris MGIT has no noise levels to visit: it fills in hidden picture codes step by step; "
                           "leave it empty and use sample_steps", ""),
    _only("loss_weighting", "min_snr and sigma_sqrt weight a step by its noise level, which means nothing for a loss on "
                            "hidden codes; use none", "none"),
    # no such LoRA exists: auto and empty both mean none
    _only("turbo_lora", "no turbo LoRA exists for Ostris MGIT (auto and empty both mean none)", "auto", ""),
    _only("sample_lora", "no such LoRA exists for Ostris MGIT (auto and empty both mean none)", "auto", ""),
    _only("training_adapter", "no training adapter exists for Ostris MGIT (auto and empty both mean none)", "auto", ""),
    _only("finetune", "Ostris MGIT trains a LoRA only here: the full fine-tune path " + _MGIT_OFF, False),
    _only("race_parallel", "a race with one configuration per GPU " + _MGIT_OFF + "; races one after another work", False),
    _only("region_watch", _MGIT_REGION, False),
    _only("region_steer", _MGIT_REGION, False),
    _only("region_class_weights", _MGIT_REGION, ""),
    _only("element_boost", _MGIT_REGION, False),
    # (the sweeps and the held-out photos only read; what would act on one stays off, see _MGIT_WATCH_ONLY)
    _only("holdout_track_best", "it saves a checkpoint at the best held-out score, " + _MGIT_WATCH_ONLY, False),
    _only("holdout_patience", "it stops the run on the held-out score, " + _MGIT_WATCH_ONLY, 0),
    _only("keel_lookahead_holdout", "Keel's lookahead would follow the held-out score, " + _MGIT_WATCH_ONLY, False,
          when=("keel_lookahead", (True,))),
    _only("step_up_holdout", "the resolution step-up would follow the held-out score, " + _MGIT_WATCH_ONLY, False,
          when=("resolution_step_up", (True,))),
    _only("lora_init", "the EVA start runs the model on noised pictures to pick each LoRA's starting directions, which "
                       "Ostris MGIT does not have; use default", "default"),
    _only("resolution_shift", "Ostris MGIT's hidden share is not an image-size noise level, which no shift moves", False,
          ignored=True),
    _only("train_text_embedder", "Ostris MGIT has no text projection inside its transformer: its prompt is the model's "
                                 "own word table, which stays frozen", False),
    _only("text_encoder_quant", "Ostris MGIT's text side is the file's word table on the CPU, which is never quantized",
          "auto", ignored=True),
]

# (a step-distilled model trains on its own exact noise levels, which no timestep sampling changes)
_H3IMAGE_SWITCH = ("MiniMax-H3-Image trains on its 6 sampling noise levels as drawn, so a timestep-sampling switch "
                   "would change nothing")

_TABLES: dict[str, list[Rule]] = {
    "anima": _ANIMA,
    "ostris_mgit": _MGIT,
    "sdxl": _SDXL,
    "minimax_h3_image": [_only("resolution_shift", "MiniMax-H3-Image trains on its 6 sampling noise levels as drawn, "
                                                   "which no shift moves", False, ignored=True),
                         _only("sample_sigmas", "MiniMax-H3-Image has one output head for each of its own 6 noise "
                                                "levels, and other levels overcook the picture; leave it empty", ""),
                         _only("keel_lookahead_switch1", _H3IMAGE_SWITCH, "", when=("keel_lookahead", (True,))),
                         _only("keel_lookahead_switch2", _H3IMAGE_SWITCH, "", when=("keel_lookahead", (True,)))],
    "wan22_5b": _WAN22,
    "ltx2": _LTX2,
    "ltx25": _LTX25,
    "wan22_14b": _WAN22_14B,
    "wan22_14b_i2v": _WAN22_14B,
}

# What a video family's clip batches (train_frames above 1) train without: the model turns its attention taps off on a
# clip and the trainer gives clips no region map, so these act on the batches of stills only (a mixed dataset keeps
# them there). Not a refusal: the run-start check cannot tell a mixed dataset from a clip-only one, and Rule.when only
# matches values. Read by the WebUI as a note beside the setting.
CLIP_STILL_ONLY = {
    "attn_localize": "attention localization reads the attention taps, which a clip turns off",
    "id_align": "identity alignment reads the attention taps' hidden states, which a clip turns off",
    "body_align": "body alignment reads the attention taps' hidden states, which a clip turns off",
    "training_maps": "the attention heat maps read the taps, which a clip turns off",
    "keel_face_gain": "Keel's face-token gain needs the taps' token layout, which a clip turns off",
    "id_loss_weight": "the identity loss needs a face region map, which clips do not get",
    "region_weights": "region weighting needs a region map, which clips do not get",
    "element_boost": "element boost needs a region map, which clips do not get",
}


def clip_still_only(family: str) -> dict[str, str]:
    """{TrainConfig field: why} for the settings a video family applies to its batches of stills only ({} for a
    family that trains on stills alone)."""
    return dict(CLIP_STILL_ONLY) if family in VIDEO_FAMILIES else {}

# settings only some families read: (rules, the families that read them). Everywhere else they are ignored.
_ONLY_READ_BY: list[tuple[list[Rule], tuple]] = [
    ([_only("sample_shift", "this model's sampler sets its own noise schedule (only MOSS-Image reads the shift)", 5.0,
            ignored=True),
      _only("sample_skip_layer", "skip-layer guidance is MOSS-Image only", 22, ignored=True)], ("moss_image",)),
    ([_only("sdxl_prediction", "only SDXL has an epsilon / v-prediction choice", "auto", ignored=True),
      _only("sdxl_zero_terminal_snr", "only SDXL has a zero terminal SNR option", False, ignored=True)], ("sdxl",)),
    ([_only("guidance_lora", "only Ideogram 4 guides its samples with a second model's pass", "", ignored=True)],
     ("ideogram4",)),
    ([_only("zimage_variant", "only Z-Image has a Base / Turbo variant choice", "auto", ignored=True)], ("zimage",)),
    ([_only("mgit_first_step_chance", "only Ostris MGIT hides image codes (the chance a picture hides all of them)", 0.1,
            ignored=True),
      _only("mgit_feature_weight", "only Ostris MGIT has the decoded-picture loss", 1.0, ignored=True),
      _only("mgit_feature_cutoff", "only Ostris MGIT has the decoded-picture loss", 0.2, ignored=True),
      _only("mgit_temperature", "only Ostris MGIT draws image codes with a temperature", 1.0, ignored=True),
      _only("mgit_temperature_end", "only Ostris MGIT draws image codes with a temperature", 0.2, ignored=True)],
     ("ostris_mgit",)),
    ([_only("train_video_mode", "only video models train on clips", "fps", ignored=True),
      _only("still_lora_targets", "only video models mix clips and stills (it picks what a batch of stills trains)",
            [], ignored=True),
      _only("still_lora_blocks", "only video models mix clips and stills (it picks what a batch of stills trains)",
            "", ignored=True)], VIDEO_FAMILIES),
    ([_only("ffn_chunk_rows", "only the MiniMax H3 models run their feed-forward in token chunks", 0, ignored=True)],
     FFN_CHUNK_FAMILIES),
    ([_only("audio_preservation_weight", "only MiniMax H3 generates sound with its pictures", 0.0, ignored=True),
      _only("audio_preservation_every", "only MiniMax H3 generates sound with its pictures", 1, ignored=True)],
     ("minimax_h3",)),
    # refused, not ignored: a thinned run on another family would silently train every token
    # ({background_kept} is filled in by rules_for: the names come from archs.py, which imports this module)
    ([_only("background_kept", "reducing the background sent through the model is built for {background_kept} so far: "
                               "set background_kept: all", "all")], tuple(BACKGROUND_KEPT)),
]


def rules_for(family: str) -> dict[str, Rule]:
    """The family's rules by TrainConfig field, in the order the run-start check reports them. Every family that
    is not a video model also holds the three frame settings at 1."""
    return dict(_family_rules(family))


@functools.lru_cache(maxsize=64)
def _family_rules(family: str) -> dict[str, Rule]:
    """rules_for's table, put together once a family (the Train page asks for it thousands of times a change)."""
    rules = {r.key: r for r in _TABLES.get(family, ())}
    for group, readers in _ONLY_READ_BY:
        if family not in readers:
            rules.update({r.key: r for r in group})
    if family not in VIDEO_FAMILIES:
        for key in FRAME_KEYS:
            rules[key] = _only(key, _FRAME_REASONS[key].format(video=", ".join(VIDEO_FAMILIES)), 1)
    thin = rules.get("background_kept")
    if thin is not None:  # the families it is built for, by name
        rules["background_kept"] = dataclasses.replace(
            thin, reason=thin.reason.replace("{background_kept}", background_kept_names()))
    return rules


def message(family: str, rule: Rule, value) -> str:
    """The refusal text: setting, the value, the model, why."""
    return f"{rule.key} {value!r}: not available for {display_name(family)}: {rule.reason}"


def violations(family: str, values, keys=None, ignore_when: bool = False) -> dict[str, str]:
    """{field: refusal text} for every setting of `values` (a TrainConfig or a dict) the family refuses, in table
    order. `keys` limits the check to those fields; a field missing from a dict is not checked."""
    if isinstance(values, dict):
        get = values.get
    else:
        def get(key, default=None):
            return getattr(values, key, default)

    out = {}
    for key, rule in rules_for(family).items():
        if keys is not None and key not in keys:
            continue
        if rule.ignored or (not ignore_when and not rule.applies(get)):
            continue
        if isinstance(values, dict) and key not in values:
            continue
        value = get(key)
        if not rule.allows(value):
            out[key] = message(family, rule, value)
    return out


def unsupported_keys(family: str) -> list[str]:
    """The settings the family restricts (the WebUI greys out or filters each)."""
    return list(rules_for(family))


def reason(family: str, key: str) -> str | None:
    """"Not available for <model>: <reason>" for the WebUI, None when the family has no rule for the setting."""
    rule = rules_for(family).get(key)
    return None if rule is None else f"Not available for {display_name(family)}: {rule.reason}"


def allowed_values(family: str, key: str, options):
    """`options` without the values the family refuses (all of them when it has no rule for the setting)."""
    rule = rules_for(family).get(key)
    return list(options) if rule is None else [o for o in options if rule.allows(o)]
