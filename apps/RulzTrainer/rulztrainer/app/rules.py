"""The classic Train tab's Model rules without NiceGUI: what the form does when a user picks another model, changes the
turbo mode, the optimizer or fine-tuning, loads a config or reloads the page.

Moved here from webui.py (Form's methods and the value-changing handlers build_page wired inline), so that the classic
page and a headless form (the new UI's settings draft) run the same code:

- `Control`: a stand-in for a NiceGUI value element (select, radio, number, input, checkbox, switch) that behaves as
  one does where the rules can tell: a change event only when the value changes, a choice list that blanks a value it
  lacks, handlers run in order, a handler that raises is reported and the next one still runs
  (tests/golden/control_fidelity.py compares it with the real elements).
- `RulesEngine`: the rules and their state, over a form's controls (Form.w, Form.extras), wired by `wire(role, keys)`
  at the places build_page used to register them. Notices go to `notify` (the page passes ui.notify); page-only
  effects (the notes under a setting, the hints, the wizard's copies) stay with the page behind callbacks. The
  Advanced switch is the form's owner's: it sets `advanced` (set_advanced); a reload keeps `page_state()`.
- the composite widgets' stand-ins (the datasets picker, the race rows, the Merge LoRAs list), for a headless form.

Nothing here imports NiceGUI or webui (webui runs as __main__: importing it would load a second copy)."""
from __future__ import annotations

import contextlib
import copy
import inspect
import math
import os
import re
import sys
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple

from rulztrainer import capabilities
from rulztrainer import combined as _combined
from rulztrainer import modellink
from rulztrainer.config import (ARCH_DEFAULT_TARGETS, ARCH_FULL_SAMPLE, ARCH_GUIDANCE_LORA, ARCH_SAMPLE_DEFAULTS, ARCH_SAMPLE_MODEL, ARCH_TURBO_DEFAULT_OFF,
                                AUTOMAGIC, FIZGIG_PREVIEWS, KEEL, KEEL_FB, KEEL_ON_A3, KEEL_ON_A5, MEGAPIXEL_CHOICES, ON_A5, MODEL_PRESETS, PRESETS, SCHEDULE_FREE, VIDEO_ARCHS,
                                VIDEO_DATA_PRESETS, WAN22_14B_FAMILIES, TrainConfig, alpha_scale_reason, apply_preset,
                                detect_video_data_preset, effective_optimizer, preview_recipe_for, sample_size_defaults,
                                video_data_preset,
                                module_dropout_reason, weight_noise_reason)
from rulztrainer.triggers import run_trigger

# ---------------------------------------------------------------- controls

CHOICE_KINDS = ("select", "radio")
KINDS = ("select", "radio", "number", "input", "checkbox", "switch", "other")


def expects_arguments(func: Callable) -> bool:
    """NiceGUI's rule (helpers.expects_arguments): a handler gets the event when it has a parameter without a default
    that is not *args / **kwargs; otherwise it is called with none. (Worked out once per handler, when a Control
    registers it, and kept beside it: no cache that would keep every handler, and the form it holds, alive.)"""
    try:
        params = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(p.default is inspect.Parameter.empty and p.kind not in (inspect.Parameter.VAR_POSITIONAL,
                                                                         inspect.Parameter.VAR_KEYWORD)
               for p in params)


def _report(error: BaseException) -> None:
    """Where a handler's exception goes (NiceGUI: app.handle_exception logs it and the next handler runs). One look at
    ERROR_SINKS: a sink added or removed meanwhile (a draft request starting or ending in another thread) neither
    loses the error nor has it printed as well."""
    sinks = list(ERROR_SINKS)
    for sink in sinks:
        sink(error)
    if not sinks:
        print(f"[rules] a change handler raised {type(error).__name__}: {error}", file=sys.stderr, flush=True)


ERROR_SINKS: list[Callable[[BaseException], None]] = []  # replace the stderr line (a headless owner collects them)


class ValueEvent:
    """What a change handler gets, as NiceGUI's ValueChangeEventArguments: the control, the new value, the previous."""
    __slots__ = ("sender", "value", "previous_value")

    def __init__(self, sender, value, previous_value):
        self.sender, self.value, self.previous_value = sender, value, previous_value


class Control:
    """A form control without a page: value, options (choice kinds), enabled, visible and change handlers, behaving as
    NiceGUI's elements do (checked against them on NiceGUI 4.2 by tests/golden/control_fidelity.py):

    - setting the value it already holds (by ==: 1 and 1.0, True and 1 are the same) fires nothing;
    - a select or radio given a value its options lack takes None instead, and its handlers run with None only (as
      NiceGUI does since 4.1; 3.18 and 4.0 then ran them with the value given too, the one case where they differ:
      the golden is the same on 4.0, so no Model rule depends on it); set_options(options) likewise blanks a value
      the new options lack; set_options(options, value=v) sets v first, then checks it; a multiple select keeps any
      list;
    - handlers run in the order they were added, each with the event when it takes an argument; one that raises is
      reported (ERROR_SINKS) and the rest still run;
    - a number keeps an int as an int and a float as a float (the browser sends floats); a number given text that is
      no number raises ValueError after the value is stored, before any handler (as NiceGUI's does);
    - a checkbox or switch keeps whatever it is given (0, "", None: not turned into a bool)."""

    def __init__(self, kind: str = "input", value: Any = None, options: list | dict | None = None, *,
                 enabled: bool = True, visible: bool = True, multiple: bool = False, key: str = ""):
        if kind not in KINDS:
            raise ValueError(f"unknown control kind {kind!r}")
        self.kind, self.key, self.multiple = kind, key, bool(multiple)
        self.options = options if kind in CHOICE_KINDS else None
        if self.options is not None and not self.multiple and value is not None and not isinstance(value, list) \
                and value not in self._values():
            raise ValueError(f"Invalid value: {value}")  # (NiceGUI's own refusal of a new element's value)
        self._value = value
        self.enabled = bool(enabled)
        self.visible = bool(visible)
        self._change_handlers: list[tuple[Callable, bool]] = []  # (handler, it takes the event)

    def __repr__(self) -> str:
        return f"Control({self.kind}, {self.key or '?'}={self._value!r})"

    # ---- value
    @property
    def value(self) -> Any:
        return self._value

    @value.setter
    def value(self, new: Any) -> None:
        if self.options is not None and not self._is_choice(new):
            new = None
        old = self._value
        if not (old != new):
            return
        self._value = new
        if self.kind == "number":
            _number_check(new)
        self._fire(new, old)

    def set_value(self, value: Any) -> "Control":
        self.value = value
        return self

    def _values(self) -> list:
        return list(self.options.keys()) if isinstance(self.options, dict) else list(self.options or [])

    def _is_choice(self, value: Any) -> bool:
        """NiceGUI's ChoiceElement._to_valid_value: a single choice the options lack becomes None."""
        return self.multiple or isinstance(value, list) or value in self._values()

    def set_options(self, options: list | dict, *, value: Any = ...) -> "Control":
        if self.kind not in CHOICE_KINDS:
            raise AttributeError(f"a {self.kind} has no options")
        self.options = options
        if value is not ...:
            self.value = value
        self.value = self._value  # (checked against the new options)
        return self

    # ---- enabled, visible
    def enable(self) -> "Control":
        self.enabled = True
        return self

    def disable(self) -> "Control":
        self.enabled = False
        return self

    def set_enabled(self, value: bool) -> "Control":
        self.enabled = bool(value)
        return self

    def set_visibility(self, visible: bool) -> "Control":
        self.visible = bool(visible)
        return self

    # ---- handlers
    def on_value_change(self, handler: Callable) -> "Control":
        self._change_handlers.append((handler, expects_arguments(handler)))
        return self

    def _fire(self, value: Any, previous: Any) -> None:
        event = ValueEvent(self, value, previous)
        for handler, takes_event in self._change_handlers:  # (a handler added by a handler runs too, as in NiceGUI)
            try:
                result = handler(event) if takes_event else handler()
                if inspect.isawaitable(result):
                    close = getattr(result, "close", None)
                    if close is not None:
                        close()
                    raise RuntimeError(f"a Control cannot await its handler {handler!r}: run it from a scheduled job")
            except Exception as e:  # noqa: BLE001 - reported, and the next handler runs (NiceGUI's handle_event)
                _report(e)


def _number_check(value: Any) -> None:
    """What NiceGUI's number does with a value it cannot show (_value_to_model_value): text that is no number raises."""
    if value is None or isinstance(value, (bool, int, float)):
        return
    if isinstance(value, str) and value == "":
        return
    float(value)  # ValueError / TypeError, as NiceGUI's float() of it


class Sink:
    """A page label for the headless form: takes text, visibility and classes and shows nothing."""

    def __init__(self):
        self.text = ""
        self.visible = False

    def classes(self, *args, **kwargs) -> "Sink":
        return self


# ---------------------------------------------------------------- the form's model tables (moved from webui.py)
CUSTOM = "Custom path / repo id"
HF_SOURCE = "Hugging Face repo / diffusers folder"
FILE_SOURCE = "Single safetensors files (ComfyUI)"
TARGETS = ["q", "k", "v", "o", "ffn_up_gate", "ffn_down"]
# model-specific LoRA target groups (see rulztrainer.archs): name -> (families that have it, tooltip)
EXTRA_TARGETS = {
    "cross_attn": (("fibo2",), "text cross-attention in the 5 injection blocks"),
    "adaln": (("fibo2",), "per-block modulation Linear"),
    "refiner": (("fibo2",), "the 2 noise-refiner blocks"),
    "perceiver": (("fibo2",), "the gist-token resampler"),
    "attn_gate": (("krea2",), "the sigmoid output gate of every attention (Krea's own LoRAs train it too; on by "
                              "default)"),
    "text_fusion": (("krea2",), "the text fusion blocks that mix the 12 text encoder layers (on by default: the usual "
                                "recipe leaves them under-trained)"),
    "text_in": (("krea2", "qwen_image21", "flux3_klein", "flux2_klein", "flux2_klein4b"),
                "the text projection that brings the text encoder's features into the model"),
    "embed": (("fibo2", "krea2", "qwen_image21", "flux3_klein", "flux2_klein", "flux2_klein4b", "zimage", "anima"),
              "image / text / timestep embedders and the final layer"),
    "mode_blocks": (("flux3_klein",), "the 5 text and 5 image per-mode blocks that run before the 28 joint ones (on by "
                                      "default: the attention / feed-forward groups apply there too)"),
    "modulation": (("flux3_klein", "flux2_klein", "flux2_klein4b", "zimage", "anima"),
                   "the shift / scale / gate projections of the timestep"),
    "token_refiner": (("minimax_h3",), "the 2 token-refiner blocks over the text (musubi-tuner leaves them out; the "
                                       "training adapters train them)"),
}
N_BLOCKS = {"moss_image": 42, "fibo2": 44, "krea2": 28, "qwen_image21": 32, "flux3_klein": 28, "flux2_klein": 32,
            "flux2_klein4b": 25}  # Klein 4B: 5 double + 20 single
# Ideogram 4 and 4.6: 34 blocks; its per-block modulation, text projection and embedders are LoRA targets too
N_BLOCKS["ideogram4"] = 34
N_BLOCKS["ideogram46"] = 34  # Ideogram 4.6: the same backbone
N_BLOCKS["zimage"] = 30  # Z-Image: 30 main blocks (the 2 noise-refiner and 2 context-refiner blocks stay resident)
N_BLOCKS["anima"] = 28  # Anima Base and Turbo: 28 blocks (the community's Anima 2.9B has 40: family_blocks)
N_BLOCKS["ostris_mgit"] = 36  # Ostris MGIT: 36 Qwen3 blocks (read from the file's shapes; the preview's weights will change)
for _t in ("adaln", "text_in", "embed"):
    EXTRA_TARGETS[_t] = (EXTRA_TARGETS[_t][0] + ("ideogram4", "ideogram46"), EXTRA_TARGETS[_t][1])
N_BLOCKS["minimax_h3"] = 50
N_BLOCKS["p_h3_image"] = 50  # P-H3-Image: H3's transformer
N_BLOCKS["minimax_h3_image"] = 50  # MiniMax-H3-Image: H3's transformer without the audio stream
EXTRA_TARGETS["token_refiner"] = (("minimax_h3", "p_h3_image", "minimax_h3_image"),
                                  EXTRA_TARGETS["token_refiner"][1])
N_BLOCKS["pan2"] = 44  # PAN 2: 44 joint blocks; its 4 text-refiner blocks are a LoRA target of their own
N_BLOCKS["wan22_5b"] = 30  # Wan 2.2 TI2V-5B: 30 transformer blocks
N_BLOCKS["wan22_14b"] = 40  # Wan 2.2 T2V-A14B: 40 transformer blocks per expert
N_BLOCKS["wan22_14b_i2v"] = 40  # Wan 2.2 I2V-A14B: 40 transformer blocks per expert
LTX_ARCHS = ("ltx2", "ltx25")  # Lightricks' LTX-2.x dual-stream audio-video models
HF_ONLY_ARCHS = ("ltx25",)  # families that refuse model_source="files" (single files not supported)
N_BLOCKS["ltx2"] = 48  # LTX-2.3: 48 dual-stream audio-video blocks
N_BLOCKS["ltx25"] = 48  # LTX-2.5: 48 dual-stream audio-video blocks
EXTRA_TARGETS.update({
    "audio_q": (LTX_ARCHS, "audio attention q (self and text)"),
    "audio_k": (LTX_ARCHS, "audio attention k (self and text)"),
    "audio_v": (LTX_ARCHS, "audio attention v (self and text)"),
    "audio_o": (LTX_ARCHS, "audio attention out (self and text)"),
    "audio_ffn_up": (LTX_ARCHS, "audio feed-forward in"),
    "audio_ffn_down": (LTX_ARCHS, "audio feed-forward out"),
    "av_q": (LTX_ARCHS, "audio-video cross attention q (both directions)"),
    "av_k": (LTX_ARCHS, "audio-video cross attention k (both directions)"),
    "av_v": (LTX_ARCHS, "audio-video cross attention v (both directions)"),
    "av_o": (LTX_ARCHS, "audio-video cross attention out (both directions)"),
    "gate": (LTX_ARCHS, "the attentions' per-head gate logits"),
})
EXTRA_TARGETS["token_refiner"] = (EXTRA_TARGETS["token_refiner"][0] + ("pan2",),
                                  "the token-refiner blocks over the text (MiniMax H3: 2, which musubi-tuner leaves "
                                  "out and the training adapters train; PAN 2: 4)")
# SDXL: 70 transformer blocks across the UNet's three levels; "proj" is each Transformer2DModel's proj_in / proj_out (on by
# default, with q k v o and the two feed-forward groups)
N_BLOCKS["sdxl"] = 70
EXTRA_TARGETS["proj"] = (("sdxl",), "each transformer's proj_in / proj_out (the linear layers in and out of its blocks)")
N_BLOCKS_MAX = max(N_BLOCKS.values())


def preset_arch(preset: str, model_path: str = "") -> str:
    """The model family behind a preset name (or a custom path / repo id)."""
    path = (model_path or "") if preset == CUSTOM else MODEL_PRESETS.get(preset, preset or "")
    return TrainConfig(model_path=path).arch_name()


def explicit_arch_of(saved) -> tuple | None:
    """A saved explicit_arch (RulesEngine.page_state: [model_arch, preset, path] of the last loaded config) as the
    engine holds it, when it is a well-typed triple of a known family; else None. Kept whatever the model fields are:
    explicit_arch_in_force says whether it holds for them."""
    if (isinstance(saved, (list, tuple)) and len(saved) == 3 and all(isinstance(x, str) for x in saved)
            and saved[0] in ARCH_FULL_SAMPLE):
        return tuple(saved)
    return None


def explicit_arch_in_force(explicit, preset: str, path: str) -> str | None:
    """The family of a kept explicit_arch when the model fields are the ones it was loaded with (`preset`, `path`) and
    it is a known family (a loaded config may name one this version lacks: from_config keeps it, never in force), as
    RulesEngine.effective_family takes it; else None."""
    if explicit and tuple(explicit[1:]) == (preset, path) and explicit[0] in ARCH_FULL_SAMPLE:
        return explicit[0]
    return None


def written_arch(explicit, preset: str, path: str) -> str:
    """The model_arch Form.to_config writes: the kept model type while it is in force (explicit_arch_in_force) AND the
    path does not already say it (preset_arch, the path's family only: never the file names arch_name also reads, so
    from_config(to_config()) keeps the type whatever a single file is called); else "auto", as before a type was kept.
    A preset path, or a custom path whose name tells the same family, writes "auto": configs the LoRA tester, the
    render recipe and the same-settings hashes compare as raw text stay as they were. Where a single file's name hides
    the path's family from arch_name() (path and file are read as one text; an older fault of its own), "auto" is still
    written, as for a load without the type (the values such a load takes for its family are from_config's, as before
    B2)."""
    arch = explicit_arch_in_force(explicit, preset, path)
    if arch and preset_arch(preset, path) != arch:
        return arch
    return "auto"


def anima_29b(name: str) -> bool:
    """Does a model path, repo id or file name say Anima 2.9B (the community's 40-block expansion)?"""
    return bool(re.search(r"2[._-]?9b", str(name or "").lower()))


def family_blocks(preset: str, model_path: str = "", family: str | None = None) -> int:
    """The blocks of the model a preset (or a custom path) names: N_BLOCKS by family, and 40 for Anima 2.9B (told by
    the path's name). `family`: the form's effective family when known (a loaded model type in force), else the
    path's."""
    path = (model_path or "") if preset == CUSTOM else MODEL_PRESETS.get(preset, preset or "")
    fam = family or TrainConfig(model_path=path).arch_name()
    return 40 if fam == "anima" and anima_29b(path) else N_BLOCKS[fam]


# capabilities.py names TrainConfig fields; where the form's control has another name or holds a mode instead of the
# value (the three LoRA files: a mode select plus a path field), these map one to the other
FAMILY_FORM_KEYS = {"turbo_lora": "turbo_mode", "sample_lora": "sample_lora_mode",
                    "guidance_lora": "guidance_lora_mode", "training_adapter": "adapter_mode"}
_LORA_MODE_VALUES = {"auto": "auto", "none": "", "file": "a_file.safetensors"}  # the mode's value in the config
FAMILY_MODE_VALUES = {"turbo_mode": _LORA_MODE_VALUES, "sample_lora_mode": _LORA_MODE_VALUES,
                      "guidance_lora_mode": _LORA_MODE_VALUES,
                      "adapter_mode": _LORA_MODE_VALUES}
FORM_FAMILY_KEYS = {v: k for k, v in FAMILY_FORM_KEYS.items()}
_LABELS: dict[str, str] | None = None


def setting_label(field: str) -> str:
    """A TrainConfig field as the page names it: its label in the settings list (rulztrainer/app/settings_schema.json,
    read through schema, which is free of webui and NiceGUI); a field without one keeps its name."""
    global _LABELS
    if _LABELS is None:
        try:
            from . import schema

            _LABELS = {e["key"]: e["label"] for e in schema.load_entries() if e.get("label")}
        except Exception:  # noqa: BLE001 - a notice must never fail for its wording: the names then
            _LABELS = {}
    return _LABELS.get(field) or field


def readable_allows(rule, widget) -> bool:
    """Whether a model's rule allows the control's value; a value the control cannot read (a race row whose text
    cannot be read raises ValueError) is not allowed, so a model that does not take the setting puts it back to its
    default whatever the rows hold (stage 2c: the switch to Wan 2.2 A14B, or a Load on it, wipes unreadable race rows
    as it wipes readable ones)."""
    try:
        value = widget.value
    except ValueError:
        return False
    return rule.allows(value)


def is_wan22_14b_arch(family: str) -> bool:
    """True for Wan 2.2 A14B two-expert families (T2V-A14B and I2V-A14B)."""
    return family in WAN22_14B_FAMILIES


def transformer_file_label(family: str) -> str:
    """Label for the primary diffusion-model file field (relabelled for Wan 2.2 A14B's high-noise expert): the classic
    page's box follows it, and the draft serves it as fields["transformer_file"]["label"] where it differs."""
    return "High-noise expert file (optional)" if is_wan22_14b_arch(family) else "Diffusion model file (optional)"


def single_file_source_allowed(family: str) -> bool:
    """True when a family supports single-file training (model_source="files")."""
    return family not in HF_ONLY_ARCHS


# the single files to download (Comfy-Org's repackages): which format
FILE_QUANT_LABELS = {"int8_convrot": "int8 ConvRot (about half of bf16)", "fp8_scaled": "fp8 scaled",
                     "bf16": "bf16 (full size)"}
FILE_QUANT_LABELS["nvfp4_mixed"] = "nvfp4 mixed (about a quarter of bf16)"  # Ideogram 4's
FILE_QUANT_LABELS["nvfp4"] = "nvfp4 (about a third of bf16)"  # Ideogram 4's Qwen3-VL-8B text encoder
# MiniMax H3's Comfy-Org formats (h3/loading.py: the pruned files drop the ~13B AdaLN parameters)
FILE_QUANT_LABELS.update({"pruned_int8_convrot": "pruned int8 ConvRot (21.0 GB, for 16 GB cards)",
                          "pruned_bf16": "pruned bf16 (40.2 GB)", "nvfp4_awq": "NVFP4 AWQ (15.7 GB)"})
# MiniMax-H3-Image's 4-bit file (ComfyUI's asym_w4a8_int8): decoded on read to the int8 weight it stands for
FILE_QUANT_LABELS["w4a8"] = "w4a8 (4-bit file, 12.5 GB to download; int8 in memory)"
# LTX-2.3's fp8 all-in-one file (29.1 GB) and Gemma 3 12B fp4_mixed text encoder (9.4 GB)
FILE_QUANT_LABELS["fp8"] = "fp8 (about half of bf16)"
FILE_QUANT_LABELS["fp4_mixed"] = "fp4 mixed (about a third of bf16)"


def file_quant_options(family: str, kind: str) -> dict[str, str]:
    """The formats Comfy-Org offers a family's diffusion model ("model") or text encoder ("text") in."""
    from rulztrainer.config import COMFY_DIFFUSION_QUANTS, COMFY_TEXT_ENCODER_QUANTS

    table = COMFY_DIFFUSION_QUANTS if kind == "model" else COMFY_TEXT_ENCODER_QUANTS
    return {q: FILE_QUANT_LABELS[q] for q in table.get(family, ("int8_convrot", "bf16"))}


MERGE_EXPERTS = {"both": "Both experts", "high": "High-noise expert", "low": "Low-noise expert"}
# the Merge LoRAs row's strength box (the classic editor's ui.number; the schema's controls describe it as rows_of)
MERGE_STRENGTH = {"min": -10, "max": 10, "step": 0.05}


def merge_loras_clean(rows, family: str | None = None, keep_empty: bool = False) -> list[dict]:
    """The rows of the "Merge LoRAs into the model" list as TrainConfig.merge_loras holds them: {"path", "strength",
    "expert"}. An empty path is left out (keep_empty: kept, for the editor), a missing strength is 1.0, and
    `expert` is "both" unless the family is a Wan 2.2 A14B one (family None: left as it is)."""
    out = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        path = str(r.get("path") or "").strip()
        if not path and not keep_empty:
            continue
        try:
            strength = float(r.get("strength")) if r.get("strength") is not None else 1.0
        except (TypeError, ValueError):
            strength = 1.0
        expert = r.get("expert") if r.get("expert") in MERGE_EXPERTS else "both"
        if family is not None and not is_wan22_14b_arch(family):
            expert = "both"
        out.append({"path": path, "strength": strength, "expert": expert})
    return out


# ---------------------------------------------------------------- greying out what does nothing (moved from webui.py)
def sync_weight_noise(cfg, boxes, why) -> None:
    """Grey out the weight noise controls where it does nothing (a fine-tune, OFT, BOFT, HRA) and say why in `why` (a
    hint)."""
    reason = weight_noise_reason(cfg)
    if not reason and cfg.network_type == "hra":
        reason = "HRA trains Householder vectors, not plain weights, so noise is not added to them."
    for box in boxes:
        (box.disable if reason else box.enable)()
    why.text = reason
    why.visible = bool(reason)


def sync_module_dropout(cfg, boxes, why) -> None:
    """Grey out the Module dropout control where it does nothing (a fine-tune has no LoRA modules) and say why in `why`
    (a hint)."""
    reason = module_dropout_reason(cfg)
    for box in boxes:
        (box.disable if reason else box.enable)()
    why.text = reason
    why.visible = bool(reason)


def sync_alpha_scale(cfg, boxes, why) -> None:
    """Grey out the Scale LR to alpha = rank checkbox(es) where it does nothing and say why in `why` (a hint label)."""
    reason = alpha_scale_reason(cfg)
    for box in boxes:
        (box.disable if reason else box.enable)()
    why.text = reason
    why.visible = bool(reason)


PRODIGYPLUS_LOCKS = {"learning_rate": 1.0, "lora_ema": 0.0, "max_grad_norm": 0.0}  # what prodigyplus needs in these boxes
# the classic page's note under Optimizer while prodigyplus is picked (moved from webui.py; the draft serves it on the
# three boxes it locks)
PRODIGYPLUS_NOTE = ("prodigyplus (Prodigy + Schedule-Free, vendored from prodigy-plus-schedule-free; never run on a "
                    "real model here) finds its own learning rate, so the Learning rate box is a multiplier locked to "
                    "1.0, and it averages its weights instead of following a schedule: saves, samples and probes use "
                    "that average, so the weight average (EMA) and the gradient clip are off and locked, and the "
                    "schedule and warm-up do nothing. It cannot be raced, trained on a split model or used for a "
                    "full fine-tune, and takes neither LoRA+, per-image learning rate, likeness lr control, weight "
                    "noise nor the reward stage. It keeps a full-precision copy of every weight (about 4.4 bytes a "
                    "weight of optimizer state).")
# why Split the region sweeps is greyed out (sync_sweep_split): the sentence of its classic tooltip that says so
SWEEP_SPLIT_NOTE = "Needs Region sweeps on the second GPU."


def held_value(value) -> bool:
    """A value a number box held before prodigyplus locked it, as a saved page state may give it back: empty (None)
    or a finite number."""
    if value is None:
        return True
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # (an integer too large for a float)
        return False


def schedule_reason(cfg) -> str:
    """Why the learning-rate schedule, warm-up and final share do nothing for this config (the Train tab greys them
    with it), "" when they act. Automagic and Keel set their own rate: build_scheduler holds the factor at 1. Hull is
    not in the list (its step follows the schedule), and an Automagic pick that isolation trains with AdamW
    (effective_optimizer) follows it too."""
    name = effective_optimizer(cfg)[0]
    if name in AUTOMAGIC:
        return "Automagic and Keel set their own learning rate, so the schedule and warm-up do nothing."
    if name in SCHEDULE_FREE:
        return "prodigyplus finds its own learning rate and averages its weights, so the schedule and warm-up do nothing."
    return ""


def sync_schedule(cfg, boxes, why) -> None:
    """Grey out the schedule, warm-up and final share controls where they do nothing and say why in `why`."""
    reason = schedule_reason(cfg)
    for box in boxes:
        (box.disable if reason else box.enable)()
    why.text = reason
    why.visible = bool(reason)


def default_save_path(current: str, typed: bool, job_name: str) -> str:
    """The wizard's "Save as" path: the job's own default (configs/<job>.yaml) while the field is empty or was not
    typed by the user, so renaming the job moves it; a path the user typed stays, whatever the job is renamed to."""
    current = (current or "").strip()
    return current if typed and current else f"configs/{job_name}.yaml"


# ---------------------------------------------------------------- the controls this machine fills
DEVICE_KEYS = ("device", "devices", "text_encoder_device")


def device_entries(gpus: list[str], default_devices: str) -> dict[str, dict]:
    """What a fresh classic page holds in the three controls this machine fills, from its GPU list (webui._gpus():
    "cuda:0", ... or ["cpu"] without one): the Training GPU (the GPUs, the first picked), Devices (the first two GPUs,
    comma separated, with two or more; else the setting's default) and the text encoder device (auto, the GPUs, cpu,
    each once; auto picked). build_page's three lines, the headless form and the control spec's neutral entries all
    read it."""
    gpus = list(gpus) or ["cpu"]
    return {"device": {"value": gpus[0], "options": gpus},
            "devices": {"value": ",".join(gpus[:2]) if len(gpus) > 1 else default_devices},
            "text_encoder_device": {"value": "auto", "options": list(dict.fromkeys(["auto"] + gpus + ["cpu"]))}}


# ---------------------------------------------------------------- a new training (moved from webui.py)
SUBJECT_REG_KEYS = ("reg_dir", "reg_caption", "reg_weight", "reg_per_epoch")
SUBJECT_ISOLATION_KEYS = ("isolation", "isolation_class", "isolation_kind", "dop_weight", "dop_every",
                          "isolation_pairs", "isolation_pair_weight", "isolation_balance", "isolation_keep_optimizer")


def _inside_any(path: str, folders: list[str]) -> bool:
    """Whether `path` is one of the folders or lies inside one (slash style, case on Windows and a trailing slash
    do not matter; a relative path is read from the working folder, as the trainer does)."""
    def norm(p: str) -> str:
        return os.path.normcase(os.path.abspath(os.path.expanduser(p.strip().strip('"'))))

    me = norm(path)
    for folder in folders:
        base = norm(folder)
        if me == base or me.startswith(base.rstrip("/\\") + os.sep):
            return True
    return False


def reset_subject_settings(w: dict, picked: list[str]) -> list[str]:
    """What a new training clears from the last run's subject: the regularisation folder and its settings, LoRA
    Isolation and its settings (back to TrainConfig's defaults), the subject description of the preset prompts, and the
    face and body references that name something outside every picked dataset (those inside a picked folder stay). The
    trigger word stays: it may be the new one, typed before the folder was ticked (new_training_note names it). `w` is
    the form's widgets. Returns what was cleared, in words ([] when there was nothing to clear)."""
    dflt = TrainConfig()
    cleared: list[str] = []

    def reset(keys) -> dict[str, bool]:
        changed = {}
        for k in keys:
            el = w.get(k)
            if el is None:
                continue
            cur, want = el.value, getattr(dflt, k)
            if cur == want or (cur in (None, "") and want in (None, "")):
                continue
            el.value = want
            changed[k] = True
        return changed

    reg = reset(SUBJECT_REG_KEYS)
    if reg:
        cleared.append("the regularisation folder" if "reg_dir" in reg else "the regularisation settings")
    iso = reset(SUBJECT_ISOLATION_KEYS)
    if iso:
        cleared.append("Isolation" if "isolation" in iso else "the Isolation settings")
    if reset(("probe_subject",)):
        cleared.append("the subject description")
    for key, name in (("face_refs", "the face references"), ("body_refs", "the body references")):
        el = w.get(key)
        if el is None:
            continue
        value = el.value
        lines = [str(x) for x in value] if isinstance(value, (list, tuple)) else str(value or "").splitlines()
        lines = [x for x in lines if x.strip()]
        kept = [x for x in lines if _inside_any(x, picked)]
        if len(kept) != len(lines):
            el.value = kept if isinstance(value, (list, tuple)) else "\n".join(kept)
            cleared.append(name)
    return cleared


def new_training_note(cleared: list[str], trigger: str = "") -> str:
    """The note after a new training cleared `cleared` (reset_subject_settings' answer) and left the trigger word
    `trigger` in its box ("": there is none)."""
    kept = f"the trigger word is still '{trigger}'." if trigger else ""
    if not cleared:
        return f"New dataset: {kept}"
    words = cleared[0] if len(cleared) == 1 else ", ".join(cleared[:-1]) + " and " + cleared[-1]
    return f"New dataset: cleared {words} from the last run." + (f" T{kept[1:]}" if kept else "")


class PickHistory:
    """What the datasets picker remembers of a person's picks, to tell a new training (moved from webui.DatasetPicker,
    which the headless DatasetsControl now shares): the picks of the current run of non-empty picks and those of the run
    before it. The picker supplies `rows` (key -> row), `selected` (the picked paths), `user_listeners` and
    `_picked()` (the keys picked now)."""

    # what _track keeps (instance values replace these; they stand in for a picker made without __init__)
    _now: frozenset = frozenset()
    _run: frozenset = frozenset()
    _gap_anchor: frozenset = frozenset()
    user_listeners: tuple = ()

    def _picked(self) -> set[str]:
        raise NotImplementedError

    def _track(self) -> None:
        """Keeps what _user_ticked needs: the picks of the current run of non-empty picks, and those of the run
        before it. Safe to call any number of times for one change."""
        cur = self._picked()
        if cur and not self._now:  # a run of picks begins: the last run's picks become the ones to compare with
            self._gap_anchor = self._run
            self._run = set()
        if cur:
            self._run |= cur
        self._now = cur

    def _user_ticked(self, key: str, new=None) -> None:
        """A person ticked or unticked a row in the browser. Calls user_listeners when that starts a new training:
        the row is picked, no other row is, and none of the folders picked last time (before everything was
        unticked) is picked now. Adding a folder beside a picked one, unticking and re-ticking the same folder
        are not a new training."""
        if self.rows.get(key) is None:
            return
        picked = self._picked()
        if not (new if isinstance(new, bool) else key in picked):
            return
        if any(k != key for k in picked):
            return
        prev = set(self._gap_anchor)
        if prev and key not in prev:
            for fn in self.user_listeners:
                fn(prev, self.selected)


# ---------------------------------------------------------------- which settings the classic page shows
# A second copy of the classic Train tab's show and hide rules (its bind_visibility_from / set_visibility sites, which
# stay as they are), as data. The new UI's draft marks and refuses what it hides. Kept honest by
# tests/test_visibility_live.py (the real page against this table) and tests/test_rules_boundary.py (VISIBILITY_SITES:
# each site of the page and the keys it reaches).
#
# A key's condition is the AND of its own site and its ancestors' sites (a control inside a hidden row is hidden). A key
# without an entry is always shown. Not visibility: the Advanced switch (a CSS class; the new UI has its own levels), a
# collapsed section, a tab that is not open.
#
# Conditions:
#   {"family": [...]} / {"family_not": [...]}   visibility_family(values, effective): the family the page's bindings
#                                               read, the form's effective family (a loaded model_arch in force, else
#                                               the path's)
#   {"effective_family_not": [...]}             the form's effective_family(): the model source radio and the
#                                               single-file fields (the same family as "family" since stage 2b B2; kept
#                                               apart as the page's own sites are)
#   {"key": k, "in": [...]} / {"key": k, "not_in": [...]}
#   {"key": k, "truthy": True | False}
#   {"key": k, "above": x, "empty": d}          a number box above x, an emptied box (None, "") read as d: the race
#                                               rules' handler reads an empty drift box as 0 and an empty margin box as
#                                               the config's default
#   {"h3_fl2va": True | False}                  a named predicate (h3_fl2va): does the model the samples use load as the
#                                               FL2VA base (TrainConfig.h3_fl2va_base, a rule on file names)
#   {"all": [...]}, {"any": [...]}, {"not": c}
#
# Not in the table, and a PATCH is not refused on them: the fields inside a composite value. The datasets list's per-row
# edit fields (control folder: capabilities.edit_training of the family) and probe prompts (with LoRA Isolation) show
# by the picker's own edit_visible / probe_visible, which the draft passes on in fields["datasets"]["shows"]; the Merge
# LoRAs rows' expert select (Wan 2.2 A14B only) by the editor's own a14b (set_family, the family callback), passed on
# in fields["merge_loras"]["shows"]["expert"] (stage 2c).
#
# The page's model sites follow one source per page (webui.ModelShowHide, holding model_state(): preset, path,
# visibility_family, effective family), which a change of the model preset, of the model path and an assignment of
# explicit_arch move. Until stage 2b ten of them were bound to the preset alone (they showed the family from when the
# preset last changed after "Custom, then type the path", a Load or a reload) and the model source radio missed a
# Load's model type; tests/test_visibility_live.py compares those orders with the table like every other state.
def _T(key: str) -> dict:
    return {"key": key, "truthy": True}


def _IN(key: str, *values) -> dict:
    return {"key": key, "in": list(values)}


def _NOT_IN(key: str, *values) -> dict:
    return {"key": key, "not_in": list(values)}


def _ALL(*conds) -> dict:
    return {"all": list(conds)}


# the adapters by the settings they show (webui.ADAPTER_NAMES and RANK_NAMES, rebuilt here from rulztrainer.combined:
# the live test fails when the two drift apart)
ADAPTER_KINDS = ("lora", "loha", "glora") + tuple(_combined.combined_with("lora"))  # rank and alpha
RANK_KINDS = ADAPTER_KINDS + ("delora", "psoft", "hra")  # a rank
OFT_KINDS = ("oft", "boft") + tuple(_combined.combined_with("oft"))
LOKR_KINDS = ("lokr",) + tuple(k for k in _combined.COMBINED_KINDS if _combined.has_part(k, "lokr"))

_FILES_FAMILY = {"effective_family_not": list(HF_ONLY_ARCHS)}
_FILES = _ALL(_FILES_FAMILY, _IN("model_source", FILE_SOURCE))
_WAN14 = {"family": list(WAN22_14B_FAMILIES)}
_NOT_WAN14 = {"family_not": list(WAN22_14B_FAMILIES)}
_VIDEO = {"family": list(VIDEO_ARCHS)}
_RELAY = _T("race_follow")
_NOT_RELAY = {"key": "race_follow", "truthy": False}
_DRIFT = {"key": "race_drop_drift", "above": 0, "empty": 0}
_HIGH_NOISE_ON = {"key": "high_noise_downscale", "above": 0, "empty": 0}  # the smaller-latents trio
_PAIRED_ON = _ALL(_NOT_RELAY, _T("race_drop_lowest"))
_MARGIN_ON = _ALL(_PAIRED_ON, {"key": "race_drop_margin", "above": 0,
                               "empty": TrainConfig.__dataclass_fields__["race_drop_margin"].default})
_AUTOMAGIC_ON = _IN("optimizer", *AUTOMAGIC)


def _TS_USED_BY(*samplings) -> dict:
    """A timestep sampling's settings show while the run's own sampling uses them, or a timestep switch of Keel's
    lookahead (a Keel optimizer with Lookahead on) that is set to one of these samplings does."""
    on = _ALL(_IN("optimizer", *KEEL), _T("keel_lookahead"))
    return {"any": [_IN("timestep_sampling", *samplings), _ALL(on, _IN("keel_lookahead_switch1", *samplings)),
                    _ALL(on, _IN("keel_lookahead_switch2", *samplings))]}


# the timestep settings and the samplings that read them (the classic page shows each by VISIBLE's entry)
TS_PARAMS = {"logsnr_mean": ("logsnr",), "logsnr_std": ("logsnr",), "content_power": ("content", "style"),
             "sigmoid_scale": ("sigmoid",), "logit_mean": ("logit_normal",), "logit_std": ("logit_normal",)}
_H3_FL2VA = _ALL({"family": ["minimax_h3"]}, {"h3_fl2va": True})
_H3_IMAGE = {"family": ["minimax_h3_image"]}

VISIBLE: dict[str, dict] = {
    # ---- Model
    "model_source": _FILES_FAMILY,
    "model_path": _IN("model_preset", CUSTOM),
    **{k: _FILES for k in ("model_file_quant", "text_encoder_file_quant", "transformer_file", "transformer_link",
                           "text_encoder_file", "vae_file", "tokenizer_path")},
    "transformer_file_2": _ALL(_FILES, _WAN14),
    "zimage_variant": {"family": ["zimage"]},
    "sdxl_prediction": {"family": ["sdxl"]},
    "sdxl_zero_terminal_snr": {"family": ["sdxl"]},
    **{k: {"family": ["ostris_mgit"]} for k in ("mgit_first_step_chance", "mgit_feature_weight", "mgit_feature_cutoff",
                                                "mgit_temperature", "mgit_temperature_end")},
    "wan_experts": _WAN14,
    "expert_switch_every": _ALL(_WAN14, _IN("wan_experts", "both")),
    # ---- GPUs and memory
    "device": _IN("multi_gpu", "off"),
    "devices": _NOT_IN("multi_gpu", "off"),
    "split_plan": _IN("multi_gpu", "model_split"),
    "parallel_jobs": _NOT_IN("multi_gpu", "off"),
    "dp_balance": _IN("multi_gpu", "data_parallel"),
    "checkpoint_keep_blocks": _T("gradient_checkpointing"),
    "block_swap": _IN("multi_gpu", "off"),
    "block_swap_compile": _IN("multi_gpu", "off"),
    "activation_offload": _T("gradient_checkpointing"),
    "checkpoint_save_attention": _T("gradient_checkpointing"),
    "int8_backward": _T("int8_matmul"),
    "fused_lora": _T("int8_matmul"),
    "nvfp4_backward": _T("nvfp4_matmul"),
    "nvfp4_backward_cache": _IN("nvfp4_backward", "fp4"),
    "nvfp4_stabilizer_rank": _T("nvfp4_matmul"),
    "nvfp4_fused_lora": _T("nvfp4_matmul"),
    "ffn_chunk_rows": {"family": list(capabilities.FFN_CHUNK_FAMILIES)},  # the MiniMax H3 models
    # ---- Data
    "step_up_patience": _T("resolution_step_up"),
    "step_up_stop_patience": _T("resolution_step_up"),
    "step_up_holdout": _T("resolution_step_up"),
    "high_noise_sigma": _HIGH_NOISE_ON,
    "high_noise_from": _HIGH_NOISE_ON,
    "train_frames": _VIDEO,
    "train_video_mode": _VIDEO,
    "video_resolution": _VIDEO,
    "audio_loss_weight": _ALL(_VIDEO, {"family": list(capabilities.SOUND_FAMILIES)}),  # LTX-2.3 / 2.5 and MiniMax H3
    **{k: _ALL(_VIDEO, {"family": ["minimax_h3"]}) for k in ("audio_preservation_weight", "audio_preservation_every")},
    **{k: _NOT_IN("crop_augment", "none") for k in (
        "crop_augment_min_px", "crop_face_scale", "crop_bust_scale", "crop_augment_weight", "crop_face_caption",
        "crop_bust_caption", "crop_skip_face_frac", "crop_skip_cover")},
    # ---- Adapter
    "lora_rank": _IN("network_type", *RANK_KINDS),
    "delora_lambda": _IN("network_type", "delora"),
    "lora_alpha": _IN("network_type", *ADAPTER_KINDS),
    "oft_block_size": _IN("network_type", *OFT_KINDS),
    "boft_stages": _IN("network_type", "boft"),
    "oft_constraint": _IN("network_type", *OFT_KINDS),
    "oft_scaled_lr": _IN("network_type", *OFT_KINDS),
    "oftlora_oft_lr_ratio": _IN("network_type", *_combined.combined_with("oft")),
    "combined_lokr_lr_ratio": _IN("network_type", *_combined.combined_with("lokr")),
    "lokr_factor": _IN("network_type", *LOKR_KINDS),
    **{k: _IN("network_type", "psoft") for k in ("psoft_svd", "psoft_svd_niter", "psoft_scales", "psoft_orthogonal")},
    "dora": _NOT_IN("network_type", "oft", "boft", "delora", "psoft", "hra", *_combined.COMBINED_KINDS),
    "lora_plus_ratio": _IN("network_type", "lora", *_combined.combined_with("lora")),
    "lora_init": _IN("network_type", "lora"),
    **{k: _IN("lora_init", "eva") for k in ("eva_batches", "eva_rho", "eva_tau", "eva_whiten")},
    **{k: _T("finetune") for k in ("finetune_rotate_epochs", "finetune_extract_ranks", "finetune_window_gb",
                                   "finetune_reserve_gb", "finetune_save_delta", "finetune_anchor",
                                   "finetune_step_in_backward", "finetune_resume")},
    "training_adapter": _IN("adapter_mode", "file"),
    "training_adapter_strength": _NOT_IN("adapter_mode", "none"),
    **{f"target_{t}": {"family": list(fams)} for t, (fams, _tip) in EXTRA_TARGETS.items()},
    "train_text_embedder": {"family": ["moss_image"]},
    "still_lora_targets": _VIDEO,
    "still_lora_blocks": _VIDEO,
    # ---- Optimizer
    "lr_min_factor": _NOT_IN("lr_scheduler", "constant"),
    "lr_cycles": _IN("lr_scheduler", "cosine_restarts"),
    **{k: _IN("optimizer", "adamw", "adamw8bit") for k in ("adam_beta1", "adam_beta2", "adam_eps")},
    "hull_rho": _IN("optimizer", "hull"),
    "hull_regions": _IN("optimizer", "hull"),
    "hull_gain_body": _ALL(_IN("optimizer", "hull"), _IN("hull_regions", "parts")),
    "prodigyplus_args": _IN("optimizer", *SCHEDULE_FREE),
    **{k: _AUTOMAGIC_ON for k in ("automagic_min_lr", "automagic_max_lr", "automagic_lr_reset", "automagic_groups",
                                  "automagic_taper")},
    # Automagic 5's rates by depth, and its recent moves behind Keel 5's history gate (Automagic 3 has neither)
    "automagic_depth_rates": _ALL(_AUTOMAGIC_ON, _IN("optimizer", *ON_A5)),
    "automagic_momentum": _ALL(_AUTOMAGIC_ON, _IN("optimizer", "automagic5")),
    "keel_history": _ALL(_AUTOMAGIC_ON, _IN("optimizer", *KEEL_ON_A5)),
    # Automagic 3's sign history and trust region (Automagic 5 and Keel 5 have neither)
    **{k: _ALL(_AUTOMAGIC_ON, _IN("optimizer", "automagic3", *KEEL_ON_A3)) for k in (
        "automagic_polarity_history", "automagic_clip_threshold")},
    "automagic_lr_reset_to": _ALL(_AUTOMAGIC_ON, _T("automagic_lr_reset")),
    "automagic_taper_to": _ALL(_AUTOMAGIC_ON, _T("automagic_taper")),
    **{k: _ALL(_AUTOMAGIC_ON, _IN("optimizer", *KEEL)) for k in (
        "keel_gauge", "keel_gauge_eps", "keel_cautious", "keel_pair_sigma", "keel_bands", "keel_band_weights",
        "keel_consensus", "keel_consensus_power", "keel_consensus_mode", "keel_lookahead", "keel_lookahead_pullback",
        "keel_lookahead_lr", "keel_lookahead_lr_to", "keel_lookahead_lock", "keel_lookahead_grace",
        "keel_lookahead_holdout", "keel_lookahead_switch1", "keel_lookahead_switch1_lr",
        "keel_lookahead_stage1_min", "keel_lookahead_stage1_max", "keel_lookahead_switch2", "keel_lookahead_switch2_lr",
        "keel_lookahead_stage2_min", "keel_lookahead_stage2_max", "keel_face_gain", "keel_face_gain_max",
        "keel_face_gain_beta")},
    "keel_lookahead_holdout_band": _ALL(_AUTOMAGIC_ON, _IN("optimizer", *KEEL), _T("keel_lookahead_holdout")),
    "keel_lookahead_step_up": _ALL(_AUTOMAGIC_ON, _IN("optimizer", *KEEL), _T("keel_lookahead"),
                                   _T("resolution_step_up")),
    "keel_body_weight": _ALL(_AUTOMAGIC_ON, _IN("optimizer", *KEEL_FB)),
    # ---- Loss and timesteps
    **{key: _TS_USED_BY(*names) for key, names in TS_PARAMS.items()},
    # ---- Samples
    "sample_start_images": {"any": [{"family": ["wan22_14b_i2v"]}, _H3_FL2VA]},
    "sample_end_images": _H3_FL2VA,
    "sample_reference_images": _ALL({"family": ["minimax_h3"]}, {"h3_fl2va": False}),
    "turbo_lora": _IN("turbo_mode", "file"),
    "turbo_lora_2": _ALL(_WAN14, _IN("turbo_mode", "file")),
    "turbo_lora_strength": _NOT_IN("turbo_mode", "none"),
    "sample_frames": _VIDEO,
    "sample_lora": _IN("sample_lora_mode", "file"),
    "guidance_lora_mode": {"family": ["ideogram4"]},
    "guidance_lora": _ALL({"family": ["ideogram4"]}, _IN("guidance_lora_mode", "file")),
    # (the sampler, speed boost and int8 attention switches act for MiniMax-H3-Image alone: trainer.py reads them there)
    **{k: _H3_IMAGE for k in ("sample_int8_attention", "sample_speed_boost", "sample_sampler")},
    "sample_lcm_noise": _ALL(_H3_IMAGE, _IN("sample_sampler", "lcm")),
    "sample_lcm_noise_end": _ALL(_H3_IMAGE, _IN("sample_sampler", "lcm")),
    "sample_lora_strength": _NOT_IN("sample_lora_mode", "none"),
    # ---- Likeness scoring
    "nlf_model": _IN("body_score", "smplx", "smplx_ratio"),
    "sam3_model": _IN("body_backend", "mediapipe+sam3"),
    "body_device": {"any": [_IN("body_backend", "mediapipe+sam3"), _IN("body_score", "smplx", "smplx_ratio")]},
    **{k: _T("element_boost") for k in ("element_boost_areas", "element_boost_weight", "element_boost_cycle_on",
                                        "element_boost_cycle_off", "element_boost_until_epochs",
                                        "element_boost_until_steps")},
    **{k: _T("region_steer") for k in ("region_steer_regions", "region_steer_cap", "region_steer_ahead",
                                       "region_steer_boost", "region_steer_prior", "region_steer_min",
                                       "region_steer_step", "region_steer_strength", "region_steer_signal",
                                       "region_steer_holdout", "region_steer_subject_ahead")},
    "look_warmup_start": _T("look_warmup"),
    "look_warmup_epochs": _T("look_warmup"),
    **{k: _T("training_maps") for k in ("training_maps_images", "training_maps_every", "training_maps_every_unit",
                                                     "training_maps_trigger_off")},
    **{k: _T("isolation") for k in ("isolation_class", "isolation_kind", "dop_weight", "dop_every", "isolation_pairs",
                                    "isolation_pair_weight", "isolation_balance", "isolation_keep_optimizer")},
    **{k: _T("likeness_normalize") for k in ("face_scale_span", "face_scale_curve", "body_scale_span",
                                             "body_scale_curve")},
    "face_gold_select": _NOT_IN("face_gold", "off"),
    **{k: _T("likeness_lr_control") for k in ("likeness_lr_min", "likeness_lr_max", "likeness_lr_step")},
    "likeness_curriculum_strength": _T("likeness_curriculum"),
    "likeness_curriculum_framing": _T("likeness_curriculum"),
    "copy_max": _NOT_IN("copy_check", "off"),
    "probe_frames": _VIDEO,
    "probe_device": {"any": [_T("probe_async"), _T("sample_async"), _T("maps_async"), _T("sweep_async")]},
    # ---- Race (the page's race_rules_visible handler)
    "race_pick": _RELAY,
    "race_pick_minutes": _ALL(_RELAY, _T("race_pick")),
    "race_drop_lowest": _NOT_RELAY,
    "race_drop_drift": _NOT_RELAY,
    "race_drop_drift_probes": _ALL(_NOT_RELAY, _DRIFT),
    "race_warmup_probes": _ALL(_NOT_RELAY, {"any": [_T("race_drop_lowest"), _DRIFT]}),
    "race_paired": _PAIRED_ON,
    "race_drop_confidence": _ALL(_PAIRED_ON, _T("race_paired")),
    "race_drop_margin": _PAIRED_ON,
    "race_max_close_rounds": _ALL(_PAIRED_ON, {"any": [_MARGIN_ON, _T("race_paired")]}),
    "race_patience_drop": _NOT_RELAY,
    "race_patience": _ALL(_NOT_RELAY, _T("race_patience_drop")),
    "race_patience_rising": _ALL(_NOT_RELAY, _T("race_patience_drop")),
    "race_parallel": _IN("multi_gpu", "data_parallel"),
    # ---- Tools (their bodies hidden for Wan 2.2 A14B)
    **{k: _NOT_WAN14 for k in ("soup_files", "soup_rank", "soup_strengths", "soup_run")},
    **{k: _NOT_WAN14 for k in ("noise_files", "noise_seeds", "noise_run")},
    "video_data_preset": _VIDEO,
    "ema_files": _NOT_WAN14,
    "ema_mode": _NOT_WAN14,
    "ema_rank": _NOT_WAN14,
    "ema_beta": _ALL(_NOT_WAN14, _IN("ema_mode", "beta")),
    "ema_beta2": _ALL(_NOT_WAN14, _IN("ema_mode", "beta")),
    "ema_sigma": _ALL(_NOT_WAN14, _IN("ema_mode", "sigma_rel")),
}


def visibility_family(values, effective: str | None = None) -> str:
    """The family the classic page's show and hide bindings read: the form's effective family when it is given (a
    loaded model type in force, else the path's), else the path's (the preset's, or the custom path's). The one place
    both the table and the page's model sites (model_state) read it. Without a model type in force the two are the
    same family."""
    if effective is not None:
        return effective
    return preset_arch(values.get("model_preset"), values.get("model_path") or "")


class ModelState(NamedTuple):
    """What the classic page's model show/hide sites read, in one value (webui.ModelShowHide holds it per page): the
    model preset, the model path, the family the show/hide rules read (visibility_family) and the form's effective
    family (the model source radio and the single-file fields read it)."""
    preset: str
    path: str
    family: str
    effective: str


def model_state(engine) -> ModelState:
    """The engine's form's model as the show/hide sites read it, worked out again from its controls now."""
    preset = engine.w["model_preset"].value
    path = engine.w["model_path"].value if engine.w.get("model_path") is not None else ""
    effective = engine.effective_family()
    return ModelState(preset, path, visibility_family({"model_preset": preset, "model_path": path}, effective),
                      effective)


def _number_or(value, empty):
    if value is None or value == "":
        value = empty
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def h3_fl2va(values) -> bool:
    """The named predicate {"h3_fl2va": ...}: does the model the samples use load as MiniMax H3's FL2VA base (start and
    end frames) rather than Ref2VA (references)? TrainConfig.h3_fl2va_base on the form's model fields (a name rule)."""
    preset = values.get("model_preset")
    path = (values.get("model_path") or "") if preset == CUSTOM else MODEL_PRESETS.get(preset, preset or "")
    return TrainConfig(model_path=path, sample_model_path=str(values.get("sample_model_path") or "").strip(),
                       model_source="files" if values.get("model_source") == FILE_SOURCE else "hf",
                       transformer_file=str(values.get("transformer_file") or "").strip(),
                       finetune=bool(values.get("finetune"))).h3_fl2va_base()


def condition_holds(cond: dict, values, family: str, effective: str) -> bool:
    """One VISIBLE condition on a form's values (anything with .get), the family visibility_family gives and the
    form's effective family."""
    if "all" in cond:
        return all(condition_holds(c, values, family, effective) for c in cond["all"])
    if "any" in cond:
        return any(condition_holds(c, values, family, effective) for c in cond["any"])
    if "not" in cond:
        return not condition_holds(cond["not"], values, family, effective)
    if "family" in cond:
        return family in cond["family"]
    if "family_not" in cond:
        return family not in cond["family_not"]
    if "effective_family_not" in cond:
        return effective not in cond["effective_family_not"]
    if "h3_fl2va" in cond:
        return h3_fl2va(values) == cond["h3_fl2va"]
    value = values.get(cond["key"])
    if "in" in cond:
        return value in cond["in"]
    if "not_in" in cond:
        return value not in cond["not_in"]
    if "truthy" in cond:
        return bool(value) == cond["truthy"]
    if "above" in cond:
        number = _number_or(value, cond["empty"])
        return number is not None and number > cond["above"]
    raise ValueError(f"not a visibility condition: {cond!r}")


def condition_atoms(cond: dict) -> list[dict]:
    """The atoms of a condition (its family, key and predicate tests), left to right."""
    if "all" in cond or "any" in cond:
        return [a for c in cond.get("all", cond.get("any")) for a in condition_atoms(c)]
    if "not" in cond:
        return condition_atoms(cond["not"])
    return [cond]


def visible(key: str, values, effective_family: str | None = None, family: str | None = None) -> bool:
    """Does the classic page show the control `key` for these values? `values`: the form's (anything with .get);
    effective_family: the form's effective_family() (the model source and the single-file fields read it; None: the
    path's); family: visibility_family(values) when worked out already."""
    cond = VISIBLE.get(key)
    if cond is None:
        return True
    if family is None:
        family = visibility_family(values, effective_family)
    return condition_holds(cond, values, family, effective_family or family)


def ts_params_shown(values) -> dict[str, bool]:
    """{setting: shown} for the timestep settings of TS_PARAMS, on a form's values (anything with .get)."""
    return {key: visible(key, values) for key in TS_PARAMS}


def form_visible(form, key: str) -> bool:
    """visible() on a form's controls as they hold now (Form.w, Form.extras)."""
    controls = {**form.w, **form.extras}
    return visible(key, _ControlValues(controls), form.rules.effective_family())


class _ControlValues:
    """A form's values read on demand (Form.snapshot reads each control's .value the same way)."""

    def __init__(self, controls: dict):
        self.controls = controls

    def get(self, key, default=None):
        ctl = self.controls.get(key)
        if ctl is None:
            return default
        try:
            return ctl.value
        except (TypeError, ValueError):  # (a value that cannot be read right now: a race row being typed)
            return default


# ---------------------------------------------------------------- the composite widgets, for a headless form
class DatasetsControl(PickHistory):
    """Stands in for webui.DatasetPicker: .value is the config's `datasets` list (the ticked rows) and .selected their
    paths, read and written as the picker's own fields keep them (a resolution snapped to MEGAPIXEL_CHOICES, repeats at
    least 1, a field left out of an entry when it holds its default). A row stays, unticked, when a value leaves it
    out, as the picker's rows do. Which of its fields are shown (set_edit_visible, set_probe_visible) is kept only.

    A person's click on a tick is user_tick(path, on) (the page's browser event: user_listeners hear a new training);
    person_set(entries) is a whole list given as a person's clicks (the draft's PATCH). A value set by the program
    (.value, .selected) is never one, and is tracked tick by tick as the page's checkboxes are (PickHistory)."""

    def __init__(self, value=None):
        self.rows: dict[str, dict] = {}
        self.on_change = None
        self.edit_visible = False
        self.probe_visible = False
        self.user_listeners: list = []  # (the last picks, the picked paths) when a person's tick starts a new training
        self._now: set[str] = set()
        self._run: set[str] = set()
        self._gap_anchor: set[str] = set()
        if value:
            self.value = value

    def _picked(self) -> set[str]:
        return {k for k, r in self.rows.items() if r["use"]}

    def _tick(self, row: dict, on: bool) -> None:
        """A row's tick set, as the page's checkbox: a change runs the picker's tracking (its on_value_change)."""
        if row["use"] != on:
            row["use"] = on
            self._track()

    def _fill(self, r: dict, d: dict) -> None:
        r["res"] = sorted({min(MEGAPIXEL_CHOICES, key=lambda m, x=float(x): abs(m - x))
                           for x in (d.get("resolutions") or [])})
        r["rep"] = int(d.get("repeats") or 1)
        r["trig"] = str(d.get("trigger") or "")
        r["cls"] = str(d.get("class") or "")
        r["kind"] = str(d.get("kind") or "auto")
        r["wt"] = 1.0 if d.get("weight") is None else float(d.get("weight"))
        r["smp"] = int(d.get("samples") or 0)
        r["ctrl"] = str(d.get("control_dir") or "")
        r["pface"] = str(d.get("probe_face_prompt") or "")
        r["pbody"] = str(d.get("probe_body_prompt") or "")

    def user_tick(self, path: str, on: bool) -> None:
        """A person's click on a row's tick (the row added first when there is none): the value, then the browser's
        event, which tells user_listeners when it starts a new training. A click that changes nothing is no event."""
        row = self.ensure(path)
        if row["use"] != bool(on):
            row["use"] = bool(on)
            self.changed()
            self._user_ticked(self.key(path), bool(on))

    def person_set(self, entries) -> None:
        """A whole list given as a person's change: the rows it leaves out unticked, each row's fields set, the rows
        it adds ticked (the history tracked tick by tick, as the page's checkboxes are), then one decision on the final
        list: a new training when it is not empty and holds none of the folders picked last (the run of picks up to
        this change: every folder picked since the list was last empty, and, when it is empty now, the run before it
        was emptied: what a person's unticking and ticking compare with), heard once with the final selection. For a
        change of one row this is what user_tick gives."""
        want: dict[str, dict] = {}
        for d in entries or []:
            d = d if isinstance(d, dict) else {"path": str(d)}
            path = str(d.get("path") or "").strip()
            if path:
                want[self.key(path)] = {**d, "path": path}
        last = set(self._run) | self._picked()
        for key, r in list(self.rows.items()):
            if r["use"] and key not in want:
                self._tick(r, False)
        for key, d in want.items():
            self._fill(self.ensure(d["path"]), d)
        for key in want:
            if not self.rows[key]["use"]:
                self._tick(self.rows[key], True)
        self.changed()
        final = self._picked()
        if final and last and not final & last:
            for fn in self.user_listeners:
                fn(set(last), self.selected)

    @staticmethod
    def key(path) -> str:
        return os.path.normcase(os.path.abspath(str(path)))

    def ensure(self, path: str) -> dict:
        key = self.key(path)
        if key not in self.rows:
            self.rows[key] = {"path": path, "use": False, "res": [], "rep": 1, "wt": 1.0, "smp": 0, "trig": "",
                              "cls": "", "kind": "auto", "ctrl": "", "pface": "", "pbody": ""}
        return self.rows[key]

    @property
    def value(self) -> list[dict]:
        out = []
        for r in self.rows.values():
            if not r["use"]:
                continue
            d = {"path": r["path"], "resolutions": sorted(float(x) for x in (r["res"] or [])),
                 "repeats": max(1, int(r["rep"] or 1))}
            for key, field in (("trigger", "trig"), ("class", "cls"), ("control_dir", "ctrl"),
                               ("probe_face_prompt", "pface"), ("probe_body_prompt", "pbody")):
                if str(r[field] or "").strip():
                    d[key] = str(r[field]).strip()
            if r["kind"] and r["kind"] != "auto":
                d["kind"] = r["kind"]
            if r["wt"] not in (None, "") and float(r["wt"]) != 1.0:
                d["weight"] = float(r["wt"])
            if int(r["smp"] or 0) > 0:
                d["samples"] = int(r["smp"])
            out.append(d)
        return out

    @value.setter
    def value(self, entries) -> None:
        for r in self.rows.values():
            self._tick(r, False)
        for d in entries or []:
            d = d if isinstance(d, dict) else {"path": str(d)}
            path = str(d.get("path") or "").strip()
            if not path:
                continue
            r = self.ensure(path)
            self._fill(r, d)
            self._tick(r, True)
        self.changed()

    @property
    def selected(self) -> list[str]:
        return [r["path"] for r in self.rows.values() if r["use"]]

    @selected.setter
    def selected(self, paths) -> None:
        want = {self.key(p) for p in paths or []}
        for p in paths or []:
            self.ensure(p)
        for k, r in self.rows.items():
            self._tick(r, k in want)
        self.changed()

    def set_edit_visible(self, visible: bool) -> None:
        self.edit_visible = bool(visible)

    def set_probe_visible(self, visible: bool) -> None:
        self.probe_visible = bool(visible)

    def changed(self) -> None:
        self._track()
        if self.on_change is not None:
            self.on_change()


class RaceRowsControl:
    """Stands in for webui.RaceRows: .value is the race_configs list, each row's name and its settings text read back
    through rulztrainer.race (an unreadable text raises ValueError, as the page's does while a row is typed)."""

    def __init__(self, value=None):
        self.rows: list[list[str]] = []  # [name, settings text]
        self.on_change = None
        if value:
            self.value = value

    @property
    def value(self) -> list[dict]:
        from rulztrainer import race

        out = []
        for name, text in self.rows:
            over = race.parse_overrides(text or "")
            out.append({"name": (name or "").strip() or f"c{len(out) + 1}", **over})
        return out

    @value.setter
    def value(self, rows) -> None:
        from rulztrainer import race

        self.rows = []
        for r in rows or []:
            name = str(r.get("name") or "")
            self.rows.append([name or f"c{len(self.rows) + 1}", race.format_overrides(race.row_overrides(r))])
        if self.on_change is not None:
            self.on_change()

    @property
    def checks(self) -> list[str]:
        """Each row's check as the page's editor shows it under the row (race.row_check)."""
        from rulztrainer import race

        return [race.row_check(text)[0] for _name, text in self.rows]


class MergeRowsControl:
    """Stands in for webui.MergeLoraRows: .value is the merge_loras list; set_family(family) puts every row's expert
    back to "both" unless the family is a Wan 2.2 A14B one (the page also hides the expert choice then)."""

    def __init__(self, value=None):
        self.rows: list[dict] = []
        self.a14b = False
        self.on_change = None
        if value:
            self.value = value

    @property
    def value(self) -> list[dict]:
        out = merge_loras_clean(self.rows, keep_empty=True)
        if not self.a14b:
            for row in out:
                row["expert"] = "both"
        return out

    @value.setter
    def value(self, rows) -> None:
        self.rows = merge_loras_clean(rows, keep_empty=True)
        if self.on_change is not None:
            self.on_change()

    def set_family(self, family: str | None = None) -> None:
        self.a14b = bool(family) and is_wan22_14b_arch(family)
        for r in self.rows:
            if not self.a14b:
                r["expert"] = "both"


COMPOSITES = {"DatasetPicker": DatasetsControl, "RaceRows": RaceRowsControl, "MergeLoraRows": MergeRowsControl}


def spec_control(entry: dict):
    """A control of the headless form from its entry in form_controls.json. Its value and options are copies: forms
    made from one loaded spec share nothing (a list changed in place on one shows on no other, nor in the spec)."""
    value = copy.deepcopy(entry.get("value"))
    if entry["kind"] == "other":
        return COMPOSITES[entry["class"]](value)
    if "option_pairs" in entry:
        options: list | dict | None = {k: v for k, v in entry["option_pairs"]}
    else:
        options = entry.get("options")
        options = dict(options) if isinstance(options, dict) else list(options) if options is not None else None
    return Control(entry["kind"], value, options, enabled=entry.get("enabled", True),
                   multiple=entry.get("multiple", False), key=entry["key"])


def load_spec(path=None) -> dict:
    """rulztrainer/app/form_controls.json (or `path`): the classic page's controls and the engine's wiring."""
    import json
    from pathlib import Path

    target = Path(path) if path is not None else Path(__file__).with_name("form_controls.json")
    return json.loads(target.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the rules engine
ROLES = {  # what wire(role, *keys) hangs on the keys' controls (Form.w, else Form.extras)
    "family_targets": "the model (model_preset, model_path): follow_family_targets",
    "video_data_menu": "the Training data menu (extras video_data_preset): apply_video_data_preset",
    "finetune": "finetune: the learning rate and optimizer a fine-tune wants (on_finetune)",
    "merge_loras": "merge_loras: the list's experts follow the family (a family callback)",
    "lora_blocks": "lora_blocks and the block checkboxes: each follows the other",
    "optimizer_family": "the optimizer, or Keel's Lookahead switch: the model's rules again (SDXL's Keel face gain "
                        "and the lookahead's timestep switches hang on them)",
    "alpha_scale": "Scale LR to alpha = rank: greyed out where it does nothing",
    "start_lr": "learning_rate and the Automagic / Keel Start lr box: each follows the other",
    "weight_noise": "the weight noise controls: greyed out where it does nothing",
    "module_dropout": "the module dropout control: greyed out on a fine-tune",
    "schedule": "the schedule, warm-up and final share: greyed out where they do nothing",
    "prodigyplus": "the optimizer: prodigyplus locks learning rate, weight average and grad clip, and gives them back",
    "turbo_mode": "the turbo mode: the sample steps / CFG follow it",
    "sample_model": "the sampling model, and finetune (which ignores it): FLUX.2 Klein 9B's sample steps / CFG follow it",
    "review": "a change the wizard's review follows (the review hook; its Save as path: follow_save_path)",
    "save_path": "the wizard's Save as path (extras wizard_cfg_path): typed by the user or the wizard's own",
    "rank_alpha": "lora_rank: Alpha follows Rank while the owner's Advanced switch is off (follow_rank)",
    "identity_preset": "the Identity preset switch (preset_toggle): on applies the identity recipe, off puts back the "
                       "settings from before it (on_preset_toggle)",
    "sweep_split": "sweep_async: Split the region sweeps is greyed out without Region sweeps on the second GPU",
    "new_training": "datasets: a person's tick of a dataset that starts a new training clears the last run's subject "
                    "settings (new_training, on the picker's user_listeners: the browser's event, never a value set "
                    "by the program)",
    "preview_recipe": "the preview recipe: the values that follow it move to the other recipe's (on_preview_recipe)",
}


# ---- the preview recipe (config.FIZGIG_PREVIEWS): what the form's sample, probe and LoRA strength values start at.
# The one place the form's rules and the Guide take them from, so the two never move each other's values back.
def preview_sample_model(family: str, recipe: str) -> dict | None:
    """The sampling model a new setup of a family starts with under a recipe: {path, steps, cfg}, or None."""
    return preview_recipe_for(family, recipe).get("model") or ARCH_SAMPLE_MODEL.get(family)


def turbo_off_by_default(family: str, recipe: str) -> bool:
    """A new setup of the family starts without a turbo LoRA (Ideogram 4; SDXL under Fizgig's recipe)."""
    return family in ARCH_TURBO_DEFAULT_OFF or bool(preview_recipe_for(family, recipe).get("turbo_off"))


def preview_defaults(family: str, recipe: str, turbo_on: bool, model_on: bool) -> dict:
    """The values a new setup holds for this family, recipe and state: the sample steps / CFG (of the distilled
    sampling model, else the turbo LoRA's, else full quality), the LoRA strengths and the probes' steps / CFG. A
    family the recipe does not change (and every family under "") has the config's own probe values, which no model
    switch moves. The sample sizes are follow_sample_size's."""
    entry = preview_recipe_for(family, recipe)
    model = preview_sample_model(family, recipe)
    turbo = entry.get("turbo", {})
    if model_on and model:
        steps, cfg = model["steps"], model["cfg"]
    elif turbo_on and ("steps" in turbo or family in ARCH_SAMPLE_DEFAULTS):
        steps, cfg = (turbo["steps"], turbo["cfg"]) if "steps" in turbo else ARCH_SAMPLE_DEFAULTS[family]
    else:  # a family without a turbo LoRA (FLUX 3 Klein) samples at full quality
        steps, cfg = entry.get("full") or ARCH_FULL_SAMPLE[family]
    probe = (steps, cfg) if entry else (TrainConfig.probe_steps, TrainConfig.probe_cfg)
    return {"sample_steps": steps, "sample_cfg": cfg, "probe_steps": probe[0], "probe_cfg": probe[1],
            "turbo_lora_strength": turbo.get("strength", TrainConfig.turbo_lora_strength),
            "sample_lora_strength": entry.get("sample_lora", {}).get("strength", TrainConfig.sample_lora_strength)}


def preview_probe_size(family: str, recipe: str) -> int:
    """The face probe's side a new setup starts with."""
    return preview_recipe_for(family, recipe).get("probe_size", sample_size_defaults(family)["probe_size"])


def new_setup_config() -> TrainConfig:
    """What a fresh page starts from: the dataclass defaults, under Fizgig's preview recipe with the default model's
    values (the dataclass itself keeps "", so a saved configuration without the key renders as before)."""
    family = TrainConfig().arch_name()
    return TrainConfig(preview_recipe="fizgig", probe_size=preview_probe_size(family, "fizgig"),
                       **preview_defaults(family, "fizgig", True, False))


def classic_recipe(values):
    """A saved set of form values from before the preview recipe existed, with "" (its old rendering) named: a
    form that already holds a new setup's "fizgig" would otherwise keep it when they are put back. A copy when
    anything changed. Never for a partial set of values (the Identity preset's and Undo's restores)."""
    if isinstance(values, dict) and values and "preview_recipe" not in values:
        return {**values, "preview_recipe": ""}
    return values


def identity_recipe(values: dict, probes: tuple | None = None) -> dict:
    """The form values the Identity preset sets over `values` (a form snapshot): the recipe's settings (PRESETS
    ["identity"], each one a control of the same name) and the probe prompts apply_preset fills in while they are
    empty. Nothing else: the preset never touches a value it does not set. probes: (steps, CFG) a preview recipe
    renders the model's probes with, in place of the preset's."""
    prompts = {k: str(values.get(k) or "").strip() for k in ("probe_face_prompt", "probe_body_prompt")}
    prompts["trigger_word"] = run_trigger(values)
    out = apply_preset(prompts, "identity")
    for key in ("trigger_word", "preset"):
        out.pop(key, None)
    if probes is not None:
        out["probe_steps"], out["probe_cfg"] = probes
    return {k: v for k, v in out.items() if k in PRESETS["identity"] or v != prompts.get(k)}


# in a preset snapshot, beside the controls' values (no control has these keys): the values prodigyplus held, the loaded
# config (form.base_state()) and its model_arch (explicit_arch)
PRESET_HELD_KEY, PRESET_BASE_KEY, PRESET_ARCH_KEY = "_prodigyplus_held", "_base", "_explicit_arch"
PRESET_PRIVATE_KEYS = (PRESET_HELD_KEY, PRESET_BASE_KEY, PRESET_ARCH_KEY)
QUANT_KEYS = ("model_file_quant", "text_encoder_file_quant")  # the download formats (set_quant_options)


def _fizgig_model_families() -> list[str]:
    """The families Fizgig's recipe gives a sampling model of their own."""
    return [f for f, entry in FIZGIG_PREVIEWS.items() if "model" in entry]


def legacy_preset_snapshot(snapshot) -> bool:
    """A preset snapshot kept before 4.87.0: a TrainConfig (its dict in a saved state), not the form's raw values. A
    form snapshot always holds model_preset, which TrainConfig has no field for."""
    return isinstance(snapshot, TrainConfig) or (isinstance(snapshot, dict) and "model_preset" not in snapshot)


IDENTITY_NOTE = ("Identity preset applied ({n} settings: region loss, LoRA+ 4, adamw8bit, crops without upscaling, "
                 "SAM 3 masks, probes every 25, best/early-stop, curriculum 0.5, loss watch + per-image lr). Set "
                 "face/body references and check the probe prompts.")
FINETUNE_NOTICE = "Fine-tune: learning rate set to 1e-5 and optimizer to adafactor (Fizgig's measured settings)"


class RulesEngine:
    """The classic form's Model rules and the value-changing reactions they set off, over the form's controls.

    `form` is a webui.Form (or anything with w, extras, quant_copies, family_mirrors, family_notes, family_callbacks,
    family_note(key), notify(message, **kw), to_config(), from_config(cfg), snapshot() and restore(values,
    explicit_arch=...), and optionally base_state() / restore_base(data) and load_scope()); the engine reads those when
    it runs, so a test that swaps form.w sees the new controls. Its state is the form's: Form exposes each attribute
    under its old name. `advanced` (the Advanced switch) and `preset_snapshot` (the settings from before the Identity preset)
    are page state: the owner sets the first and keeps both over a reload (page_state, restore_page_state)."""

    def __init__(self, form):
        self.form = form
        self.target_family = TrainConfig().arch_name()  # the family whose default LoRA targets the boxes started from
        # run after every assignment of explicit_arch (the page's model show/hide source follows it; a headless owner
        # sets none)
        self.explicit_arch_hook: Callable[[], Any] | None = None
        self.explicit_arch = None  # (model_arch, preset, path) of a loaded config, while the model fields are as loaded
        self.hf_source_by_family = False  # model_source was moved to Hugging Face by an HF-only family
        self.turbo_none_by_family = False  # turbo_mode was moved to none by a family that starts without turbo
        self.preset_sync = False  # True while from_config moves the preset switch (its on_change must not re-apply)
        self.loading = False  # True while from_config fills the widgets
        self.family_options: dict[int, tuple] = {}  # control id -> (control, its full options), kept while filtered
        self.family_limited: set[str] = set()  # the form keys the picked model restricts right now
        self.family_released = False  # apply_family_support(release=True) ran last: values are being loaded
        # the page handlers' state (moved with them from build_page and the wizard)
        self.turbo_last = "auto"  # the turbo mode before the last change (on_turbo_mode.last)
        self.recipe_last = ""  # the preview recipe before the last change (wire sets the form's own)
        self.moving_previews = False  # True while a rule moves the preview values itself: their handlers stay out
        self.prodigyplus_held: dict = {}  # what the form held before prodigyplus locked its three boxes
        self.syncing_start_lr = False
        self.save_path_typed = False  # the user typed their own "Save as" path: it no longer follows the job name
        self.last_save_path = ""  # the "Save as" path the wizard itself last put in the field
        self.block_boxes: list = []  # one checkbox per block (N_BLOCKS_MAX): the page's, or Controls
        self.start_lr = None  # the Automagic / Keel "Start lr" box
        self.labels: dict = {}  # role -> the page's label for it (why controls are greyed out; the preset's note)
        self.advanced = False  # the owner's Advanced switch (the page's, both tabs): off, Alpha follows Rank
        # whether a Rank change moves Alpha now, set by the form's owner: the classic page's "Advanced is off"
        # (advanced_off, the default); the draft's "lora_alpha is not the owner's"
        self.alpha_follows_rank: Callable[[], bool] = self.advanced_off
        # the form's raw values from before the Identity preset was switched on (form.snapshot(); a TrainConfig when
        # restored from a state saved before 4.87.0)
        self.preset_snapshot: dict | TrainConfig | None = None
        self.preset_applying = False  # on_preset_toggle is loading the preset's values (or the ones before it)
        self.review: Callable[[], Any] | None = None  # the owner's job after a change its review follows
        self.wired: list[tuple[str, tuple]] = []  # (role, keys) in the order wire() was called
        self.jobs: list[Callable[[], Any]] = []  # deferred work (defer / settle): a headless owner's event loop

    # ---- the loaded config's model type: (model_arch, preset, path), or None
    @property
    def explicit_arch(self) -> tuple | None:
        return self.__dict__.get("_explicit_arch")

    @explicit_arch.setter
    def explicit_arch(self, value) -> None:
        """Every assignment runs explicit_arch_hook: one of the three inputs of the page's model show/hide source (with
        the model preset's and the model path's changes), so a load that sets only the type moves it too. A hook that
        raises is reported like a change handler's error and the caller carries on: an assignment in the middle of a
        load (from_config, restore) must not leave the form half-loaded because a show or hide function failed."""
        self.__dict__["_explicit_arch"] = value
        hook = self.__dict__.get("explicit_arch_hook")
        if hook is not None:
            try:
                hook()
            except Exception as e:  # noqa: BLE001 - reported, as a change handler's (Control._fire)
                _report(e)

    # ---- the form's parts
    @property
    def w(self) -> dict:
        return self.form.w

    @property
    def extras(self) -> dict:
        return self.form.extras

    @property
    def quant_copies(self) -> dict:
        return self.form.quant_copies

    @property
    def family_mirrors(self) -> dict:
        return self.form.family_mirrors

    @property
    def family_notes(self) -> dict:
        return self.form.family_notes

    @property
    def family_callbacks(self) -> list:
        return self.form.family_callbacks

    def family_note(self, key: str):
        return self.form.family_note(key)

    def notify(self, message, **kwargs) -> None:
        self.form.notify(message, **kwargs)

    def to_config(self) -> TrainConfig:
        return self.form.to_config()

    def control(self, key: str):
        return self.w[key] if key in self.w else self.extras[key]

    def load_scope(self):
        """The form's load scope (Form.load_scope), or none for a form without one."""
        scope = getattr(self.form, "load_scope", None)
        return scope() if scope is not None else contextlib.nullcontext()

    def label(self, role: str):
        return self.labels.setdefault(role, Sink())

    # ---- deferred work (a page runs it on its event loop; a headless owner calls settle())
    def defer(self, job: Callable[[], Any]) -> None:
        self.jobs.append(job)

    def settle(self, limit: int = 1000) -> None:
        """Run the deferred jobs, and those they defer, in order."""
        for _ in range(limit):
            if not self.jobs:
                return
            job = self.jobs.pop(0)
            try:
                job()
            except Exception as e:  # noqa: BLE001 - as a page's background task: reported, the rest still run
                _report(e)
        raise RuntimeError(f"the deferred jobs did not settle after {limit} runs")

    # ---- the model rules (moved from webui.Form)
    def ticked_targets(self) -> set[str]:
        return {t for t in TARGETS + list(EXTRA_TARGETS)
                if self.w.get(f"target_{t}") is not None and self.w[f"target_{t}"].value}

    def effective_family(self) -> str:
        """The family as the form shows it: a model_arch a loaded config set (while the model fields are as loaded),
        else the preset, else the typed path. Never the hidden single-file fields (a kept transformer_file)."""
        preset = self.w["model_preset"].value
        path = self.w["model_path"].value if self.w.get("model_path") is not None else ""
        return explicit_arch_in_force(getattr(self, "explicit_arch", None), preset, path) or preset_arch(preset, path)

    def written_arch(self) -> str:
        """The model_arch the form's config carries (written_arch): the loaded model type while it is in force and
        the path does not already say it, else "auto". The one place Form.to_config takes it from."""
        preset = self.w["model_preset"].value
        path = self.w["model_path"].value if self.w.get("model_path") is not None else ""
        return written_arch(getattr(self, "explicit_arch", None), preset, path)

    def follow_family_targets(self) -> None:
        """On a model change, tick the new family's default LoRA targets and train every block. Each family names its
        layers and numbers its blocks its own way, so ticks, a block list and the photos' layers chosen for the
        previous model do not carry over (a notice says so when they were not that model's defaults). Variants of one
        family (Krea 2 Raw and Turbo) keep them; a loaded config or restored page brings its own."""
        family = self.effective_family()
        was, self.distilled_before = getattr(self, "distilled_before", None), self.trains_distilled(family)
        was_big, self.big_before = getattr(self, "big_before", False), self.has_no_distilled(family)
        if family == self.target_family:
            if not self.loading and was is not None and (was != self.distilled_before or was_big != self.big_before):
                self.follow_trained_variant(family)
            return
        if not self.loading:
            # read first: writing the layers below can make the Wizard's bound controls refresh and apply the new
            # family's values (its Turbo LoRA mode among them) before this runs on, and the old family's sample
            # defaults are the ones for the mode the old model had
            old_turbo, old_model = self.turbo_on(), self.sample_model_on(self.target_family, was)
            self.reset_family_layers(self.target_family, family)
            # the sample steps / CFG likewise: each family samples at its own (its turbo LoRA's, or full quality)
            with self.previews_moving(self.recipe() == "fizgig"):
                self.clear_foreign_sampling_files(family)
                self.follow_family_source(self.target_family, family)
                self.follow_family_turbo(self.target_family, family)
                self.follow_family_guidance(self.target_family, family)
                self.follow_family_sample_model(family)
                self.follow_sample_defaults(self.target_family, family, old_turbo, self.turbo_on(), old_model,
                                            self.sample_model_on(family))
            self.follow_sample_size(self.target_family, family)
            self.set_quant_options(family)
            self.apply_family_support(family, notify=True)
        self.target_family = family
        if not self.loading:
            self.sync_video_data_preset()  # the Training data menu shows what the reset layers now match

    def reset_family_layers(self, old_family: str, new_family: str) -> list[str]:
        """Put the LoRA's layers back to the new family's defaults: its default target ticks, every block, and no
        separate layers or blocks for photos. Returns what differed from the old family's defaults (and so was the
        user's own choice), which a notice names."""
        lost = []
        if self.ticked_targets() != set(ARCH_DEFAULT_TARGETS.get(old_family, ())):
            lost.append("Target layers")
        for t in TARGETS + list(EXTRA_TARGETS):
            if self.w.get(f"target_{t}") is not None:
                self.w[f"target_{t}"].value = t in ARCH_DEFAULT_TARGETS[new_family]
        for key, label, empty in (("lora_blocks", "Blocks to train", ""), ("still_lora_targets", "Layers photos train", []),
                                  ("still_lora_blocks", "Blocks photos train", "")):
            widget = self.w.get(key)
            if widget is None:
                continue
            value = widget.value
            if key == "lora_blocks" and str(value or "").strip().lower() in ("", "all", "*"):
                value = ""  # every block already ("all" is how a block preset says it)
            if value:
                lost.append(label)
            widget.value = empty
        if lost:
            text = (f"{', '.join(lost)} set to {capabilities.display_name(new_family)}'s defaults: the choices made for "
                    f"{capabilities.display_name(old_family)} do not carry over to another model")
            try:
                self.notify(text, type="info", multi_line=True)
            except Exception:  # noqa: BLE001 - no page to show it on (a test, a page that went away)
                pass
        return lost

    def follow_family_source(self, old_family: str, new_family: str) -> None:
        """HF-only families (LTX-2.5) refuse model_source="files": picking one moves model_source to Hugging Face
        (hiding the single-file fields), and leaving it moves back what this set. A choice the user made stays."""
        src = self.w.get("model_source")
        if src is None:
            return
        if not single_file_source_allowed(new_family) and src.value != HF_SOURCE:
            src.value = HF_SOURCE
            self.hf_source_by_family = True
        elif not single_file_source_allowed(old_family) and single_file_source_allowed(new_family):
            if src.value == HF_SOURCE and getattr(self, "hf_source_by_family", False):
                src.value = FILE_SOURCE
            self.hf_source_by_family = False

    def clear_foreign_sampling_files(self, family: str) -> None:
        """On a model change, empty the sampling model and set the sampling-only LoRA files back to auto when their
        names belong to another family: the previous model's (Krea 2's krea/Krea-2-Turbo preview model, its turbo
        LoRA) would otherwise stay in fields the new model's page hides, and its run sample on Krea 2 Turbo."""
        from rulztrainer.config import sampling_file_family

        def foreign(key):
            value = (self.w[key].value or "").strip() if self.w.get(key) is not None else ""
            named = sampling_file_family(key, value)
            return named is not None and named != family

        cleared = []
        if foreign("sample_model_path"):
            paths = {m["path"] for m in ARCH_SAMPLE_MODEL.values()}
            if self.recipe() == "fizgig":
                paths |= {preview_sample_model(f, "fizgig")["path"] for f in _fizgig_model_families()}
            own = self.w["sample_model_path"].value in paths
            self.w["sample_model_path"].value = ""
            if not own:  # (the one follow_family_sample_model set goes without a word)
                cleared.append("sampling model")
        for key, mode, label in (("turbo_lora", "turbo_mode", "turbo LoRA"),
                                 ("sample_lora", "sample_lora_mode", "sampling LoRA"),
                                 ("training_adapter", "adapter_mode", "training adapter")):
            if self.w.get(mode) is not None and self.w[mode].value == "file" and foreign(key):
                self.w[key].value = ""
                self.w[mode].value = "auto"
                cleared.append(label)
        if cleared:
            self.notify(f"The previous model's {', '.join(cleared)} cleared (set back to auto) for the new model",
                        type="info")

    def turbo_on(self) -> bool:
        mode = self.w.get("turbo_mode")
        return mode is None or mode.value != "none"

    def follow_family_turbo(self, old_family: str, new_family: str, old_recipe: str | None = None,
                            new_recipe: str | None = None) -> None:
        """A family that starts without its turbo LoRA (turbo_off_by_default: Ideogram 4, SDXL under Fizgig's
        recipe): picking it moves Turbo LoRA from auto to none, and leaving it moves back the none this set. A mode the
        user chose (none or a file, for another model too) stays, and a saved config never comes through here (the form
        is loading)."""
        mode = self.w.get("turbo_mode")
        if mode is None:
            return
        old = turbo_off_by_default(old_family, self.recipe() if old_recipe is None else old_recipe)
        new = turbo_off_by_default(new_family, self.recipe() if new_recipe is None else new_recipe)
        if new and not old and mode.value == "auto":
            mode.value = "none"
            self.turbo_none_by_family = True
        elif old and not new:
            if mode.value == "none" and getattr(self, "turbo_none_by_family", False):
                mode.value = "auto"
            self.turbo_none_by_family = False

    def follow_family_guidance(self, old_family: str, new_family: str) -> None:
        """Ideogram 4 (ARCH_GUIDANCE_LORA) starts with its guidance LoRA: picking it moves Guidance LoRA from none to
        auto, and leaving it moves auto back to none (no other family reads it). A file stays, and a saved config never
        comes through here (the form is loading), so one without the setting renders its samples as before."""
        mode = self.w.get("guidance_lora_mode")
        if mode is None:
            return
        old, new = old_family in ARCH_GUIDANCE_LORA, new_family in ARCH_GUIDANCE_LORA
        if new and not old and mode.value == "none":
            mode.value = "auto"
        elif old and not new and mode.value == "auto":
            mode.value = "none"

    def recipe(self) -> str:
        """The form's preview recipe ("" for a form without the control)."""
        box = self.w.get("preview_recipe")
        return "" if box is None else box.value or ""

    @contextlib.contextmanager
    def previews_moving(self, on: bool = True):
        """While up, the turbo mode's and the sampling model's handlers leave the preview values alone: the rule that
        changed them moves those once, from the old defaults to the new ones."""
        was = self.moving_previews
        self.moving_previews = was or on
        try:
            yield
        finally:
            self.moving_previews = was

    def model_name(self) -> str:
        """The model to train as the form names it (the preset's path, or the typed one)."""
        preset = self.w["model_preset"].value
        return (self.w["model_path"].value or "") if preset == CUSTOM else MODEL_PRESETS.get(preset, preset or "")

    def has_no_distilled(self, family: str) -> bool:
        """Anima 2.9B: no Turbo of its size exists, so it gets no default sampling model."""
        return family == "anima" and anima_29b(self.model_name())

    def sample_model_on(self, family: str, trained: bool | None = None, recipe: str | None = None) -> bool:
        """Do samples render on a distilled model, in a family that starts with one as its sampling model
        (preview_sample_model)? The sampling model, else (also on a full fine-tune, which ignores it) the model to
        train: `trained` says whether that is distilled, for a model just left (None: the one picked now)."""
        recipe = self.recipe() if recipe is None else recipe
        box, finetune = self.w.get("sample_model_path"), self.w.get("finetune")
        path = str(box.value or "").strip() if box is not None else ""
        if preview_sample_model(family, recipe) is None:
            return False
        if not path or (finetune is not None and finetune.value):
            return self.trains_distilled(family, recipe) if trained is None else trained
        return TrainConfig(model_arch=family, sample_model_path=path).samples_on_distilled_model()

    def trains_distilled(self, family: str, recipe: str | None = None) -> bool:
        """Is the model to train itself the distilled one, in a family with a default sampling model?"""
        if preview_sample_model(family, self.recipe() if recipe is None else recipe) is None:
            return False
        variant = self.w.get("zimage_variant")
        return TrainConfig(model_path=self.model_name(), model_arch=family,
                           **({"zimage_variant": variant.value or "auto"} if variant is not None else {})
                           ).samples_on_distilled_model()

    def follow_trained_variant(self, family: str) -> None:
        """Base and distilled of one family (FLUX.2 Klein 9B): the distilled one samples on itself, so the default
        sampling model goes (it would load a second time), and picking Base brings it back. Anima 2.9B likewise: it
        has none."""
        box = self.w.get("sample_model_path")
        model = preview_sample_model(family, self.recipe())
        if box is None or model is None:
            return
        if not (self.distilled_before or self.has_no_distilled(family)):
            self.follow_family_sample_model(family)
        elif str(box.value or "").strip() == model["path"]:
            box.value = ""
        self.on_sample_model()

    def follow_family_sample_model(self, family: str) -> None:
        """Picking a family with a default sampling model (FLUX.2 Klein 9B; under Fizgig's recipe also Anima, Z-Image
        Base and FLUX 3 Klein) sets its distilled model as the sampling model, as Fizgig samples. One the user set
        stays, and so do a turbo LoRA file, a fine-tune (which ignores a sampling model), a model to train that is
        itself the distilled one and Anima 2.9B. Leaving the family empties it (clear_foreign_sampling_files)."""
        box, mode, finetune = (self.w.get(k) for k in ("sample_model_path", "turbo_mode", "finetune"))
        model = preview_sample_model(family, self.recipe())
        if (model is None or box is None or str(box.value or "").strip()
                or (mode is not None and mode.value == "file") or (finetune is not None and finetune.value)):
            return
        if not (self.trains_distilled(family) or self.has_no_distilled(family)):
            box.value = model["path"]

    def on_sample_model(self, _=None) -> None:
        """The sampling model set or cleared, or fine-tuning switched: the sample steps / CFG go to the distilled model's
        or Base's, while they are still the other one's defaults."""
        if self.loading or self.moving_previews:
            return
        fam, turbo = self.effective_family(), self.turbo_on()
        if preview_sample_model(fam, self.recipe()) is not None:
            on = self.sample_model_on(fam)
            self.follow_sample_defaults(fam, fam, turbo, turbo, not on, on)

    def follow_sample_defaults(self, old_family: str, new_family: str, old_turbo: bool, new_turbo: bool,
                               old_model: bool = False, new_model: bool = False, old_recipe: str | None = None,
                               new_recipe: str | None = None) -> None:
        """Move the sample steps / CFG, the probes' and the LoRA strengths to the new family's, mode's or recipe's
        defaults (preview_defaults), unless the user changed them from the old defaults (their own choice stays)."""
        old = preview_defaults(old_family, self.recipe() if old_recipe is None else old_recipe, old_turbo, old_model)
        new = preview_defaults(new_family, self.recipe() if new_recipe is None else new_recipe, new_turbo, new_model)
        for keys in (("sample_steps", "sample_cfg"), ("probe_steps", "probe_cfg"), ("turbo_lora_strength",),
                     ("sample_lora_strength",)):
            boxes = [self.w.get(k) for k in keys]
            if any(b is None for b in boxes) or all(old[k] == new[k] for k in keys):
                continue
            try:
                same = all(abs(float(b.value) - float(old[k])) < 1e-6 for b, k in zip(boxes, keys))
            except (TypeError, ValueError):
                continue
            if same:
                for box, key in zip(boxes, keys):
                    box.value = new[key]

    def follow_sample_size(self, old_family: str, new_family: str, old_recipe: str | None = None,
                           new_recipe: str | None = None) -> None:
        """Move the sample resolution (megapixels), probe size and sample downscale to the new family's starting values
        (config.sample_size_defaults: MiniMax-H3-Image renders 16 MP and saves half size; the probe size also follows
        the preview recipe), each one only while it is still the old one's: a value the user changed stays. The aspect
        ratio is the user's."""
        old, new = sample_size_defaults(old_family), sample_size_defaults(new_family)
        old["probe_size"] = preview_probe_size(old_family, self.recipe() if old_recipe is None else old_recipe)
        new["probe_size"] = preview_probe_size(new_family, self.recipe() if new_recipe is None else new_recipe)
        for key in ("sample_mp", "probe_size", "sample_downscale"):
            box = self.w.get(key)
            if box is None or old[key] == new[key]:
                continue
            try:
                same = abs(float(box.value) - float(old[key])) < 1e-6
            except (TypeError, ValueError):
                continue
            if same:
                box.value = new[key]

    def on_preview_recipe(self, e) -> None:
        """The preview recipe changed by hand: what a new setup holds under it (the turbo mode, the default sampling
        model, the steps, CFG, strengths and probe size) replaces what the other recipe's would, value by value while
        it is still that one. A load or a restore brings its own values."""
        old, new = self.recipe_last, e.value or ""
        self.recipe_last = new
        if self.loading or old == new:
            return
        fam, turbo = self.effective_family(), self.turbo_on()
        model_on = self.sample_model_on(fam, recipe=old)
        with self.previews_moving():
            self.follow_family_turbo(fam, fam, old, new)
            before, after = preview_sample_model(fam, old), preview_sample_model(fam, new)
            if (before or {}).get("path") != (after or {}).get("path"):
                box = self.w.get("sample_model_path")
                if before and box is not None and str(box.value or "").strip() == before["path"]:
                    box.value = ""
                self.follow_family_sample_model(fam)
            self.follow_sample_defaults(fam, fam, turbo, self.turbo_on(), model_on, self.sample_model_on(fam), old, new)
            self.follow_sample_size(fam, fam, old, new)
        self.distilled_before = self.trains_distilled(fam)

    def set_quant_options(self, family: str) -> None:
        """The quant choices of the single files to download follow the family (Krea 2 also has fp8)."""
        for key, kind in (("model_file_quant", "model"), ("text_encoder_file_quant", "text")):
            sel = self.w.get(key)
            if sel is not None:
                opts = file_quant_options(family, kind)
                copy = self.quant_copies.get(key)
                if copy is not None:  # first: a bound select that lacks the value blanks it for both
                    copy.set_options(opts)
                value = sel.value if sel.value in opts else "int8_convrot" if "int8_convrot" in opts else next(iter(opts))
                if family == "minimax_h3" and kind == "model" and value == "int8_convrot":
                    value = "pruned_int8_convrot"  # H3: the pruned file (21 GB) instead of the full one (34 GB)
                sel.set_options(opts, value=value)

    def current_family(self) -> str:
        """The form's family for the merge-LoRA list and the datasets' edit rows: the effective one (a loaded model
        type in force, else the path's)."""
        return self.effective_family()

    def apply_video_data_preset(self, name: str) -> None:
        """The "Training data" menu (a video model): its preset's clip frames, LoRA layers and blocks and the
        photos' layers in a mixed dataset (config.video_data_preset). Not while the page fills itself in."""
        if self.loading or self.preset_sync or not name:
            return
        family = self.effective_family()  # (a loaded model_arch: its family's preset)
        if family not in VIDEO_ARCHS:
            return
        try:
            frames = int(self.w["train_frames"].value or 1)
        except (TypeError, ValueError):
            frames = 1
        vals = video_data_preset(name, family, frames)
        self.w["train_frames"].value = vals["train_frames"]
        for t in TARGETS + list(EXTRA_TARGETS):
            box = self.w.get(f"target_{t}")
            if box is not None:
                box.value = t in vals["lora_targets"]
        for _ in range(2):  # the block boxes write their own text as they tick: the preset's text goes in last
            self.w["lora_blocks"].value = vals["lora_blocks"]
        for key in ("still_lora_targets", "still_lora_blocks"):
            if key in self.w:
                self.w[key].value = list(vals[key]) if isinstance(vals[key], list) else vals[key]
        what = {"video": f"clips of {vals['train_frames']} frames train every LoRA layer on every block",
                "photos": "pictures only; the feed-forward layers of every block train, the attention (motion) "
                          "is left alone",
                "mixed": f"clips of {vals['train_frames']} frames train every layer; photos train the "
                         "feed-forward layers only"}[name]
        self.notify(f"{VIDEO_DATA_PRESETS[name]}: {what}", type="info")

    def sync_video_data_preset(self) -> None:
        """The "Training data" menu shows the preset the form matches (blank for a mix of one's own)."""
        menu = self.extras.get("video_data_preset")
        if menu is None:
            return
        try:
            cfg = self.to_config()
        except Exception:  # noqa: BLE001 - a half-filled form: leave the menu as it is
            return
        name = detect_video_data_preset(cfg.arch_name(), cfg)
        if menu.value != name:
            self.preset_sync = True
            try:
                menu.value = name
            finally:
                self.preset_sync = False

    def apply_family_support(self, family: str | None = None, notify: bool = False, release: bool = False) -> list[str]:
        """Grey out what the picked model cannot do (capabilities.py, the table the run-start check reads too): a
        setting it does not take is put back to its default, disabled and explained ("Not available for SDXL: ...");
        a choice list loses the values the model refuses; a setting the model takes again is switched back on.
        Returns the settings that were reset (notify: said in one message). release: lift every restriction (before
        values are loaded: a choice list that lacks a value refuses it)."""
        family = family or self.effective_family()  # (a loaded model_arch: its family's limits)
        limited = {}

        def form_value(field):
            ctl = self.w.get(FAMILY_FORM_KEYS.get(field, field))
            return None if ctl is None else ctl.value

        for field, rule in ({} if release else capabilities.rules_for(family)).items():
            key = FAMILY_FORM_KEYS.get(field, field)
            # a rule that holds only while another setting has some value (SDXL's Keel face gain, with a Keel
            # optimizer) follows that setting: the optimizer's own change runs this again
            if self.w.get(key) is not None and rule.applies(form_value):
                limited[key] = (field, rule)
        reset = []
        for key in self.family_limited | set(limited):
            widget = self.w.get(key)
            if widget is None:
                continue
            field, rule = limited.get(key, (None, None))
            controls = [widget] + [c for c in self.family_mirrors.get(key, []) if not getattr(c, "is_deleted", False)]
            modes = FAMILY_MODE_VALUES.get(key, {})
            # an ignored setting (the model never reads it) is greyed out with its value kept, so switching to another
            # model and back does not lose it; only a refused setting is put back and its choices filtered
            ignored = rule is not None and rule.ignored
            disabled = ignored or (rule is not None and getattr(widget, "options", None) is None)
            if disabled and not ignored and not readable_allows(rule, widget):
                widget.value = rule.default
                if not rule.ignored:
                    reset.append(field)
            for ctl in controls:
                if getattr(ctl, "options", None) is None:
                    continue
                full = self.family_options.setdefault(id(ctl), (ctl, ctl.options))[1]
                ok = (lambda o: True) if rule is None or ignored else (lambda o: rule.allows(modes.get(o, o)))
                kept = [o for o in full if ok(o)]
                shown = {o: full[o] for o in kept} if isinstance(full, dict) else kept
                value = ctl.value
                if not ok(value):
                    value = "auto" if "auto" in kept and modes else (rule.default if rule.default in kept else kept[0])
                    if ctl is widget and not rule.ignored:
                        reset.append(field)
                if (shown != ctl.options or value != ctl.value) and hasattr(ctl, "set_options"):
                    ctl.set_options(shown, value=value)
                if ctl is widget and rule is not None and len(kept) <= 1:
                    disabled = True
            for ctl in controls:  # the wizard's copies too, its one-choice selects included
                if hasattr(ctl, "enable"):
                    (ctl.disable if disabled else ctl.enable)()
            text = capabilities.reason(family, field) if rule is not None else ""
            if rule is not None:
                self.family_note(key)
            for lbl in self.family_notes.get(key, []):
                lbl.text = text
                lbl.visible = bool(text) and (getattr(widget, "visible", True) if getattr(lbl, "rz_train_note", False) else True)
        self.family_limited = set(limited)
        self.family_released = release  # values are being loaded: the optimizer's change must not filter yet
        ds_picker = self.w.get("datasets")
        if callable(getattr(ds_picker, "set_edit_visible", None)):  # the datasets picker (its control folder field)
            ds_picker.set_edit_visible(capabilities.edit_training(family))
        if not release:
            for fn in self.family_callbacks:
                fn(family)
        if reset and notify:  # the settings by their labels, in the page's order (reset follows a set's order)
            order = {k: i for i, k in enumerate(self.w)}
            named = sorted(dict.fromkeys(reset), key=lambda f: order.get(FAMILY_FORM_KEYS.get(f, f), len(order)))
            # ("; " between them: a label may hold ", ")
            self.notify(f"{'; '.join(setting_label(f) for f in named)} reset: not available for "
                        f"{capabilities.display_name(family)}", type="info")
        return reset

    # ---- the page's value-changing handlers (moved from build_page and the wizard)
    def on_finetune(self, e) -> None:
        """Fine-tuning switched on: a learning rate above 5e-5 goes to 1e-5 and the optimizer to adafactor (the page
        shows the fine-tune hint itself). A user's change only: a load or a restore (from_config, restore) brings its
        own values, which the rule must not touch (it would also switch prodigyplus off and on under them)."""
        if not e.value or self.loading:
            return
        if float(self.w["learning_rate"].value or 0) > 5e-5:
            self.w["learning_rate"].value = 1e-5
            self.w["optimizer"].value = "adafactor"
            self.notify(FINETUNE_NOTICE, type="info")

    def n_blocks(self) -> int:
        return family_blocks(self.w["model_preset"].value, self.w["model_path"].value, self.effective_family())

    def blocks_from_text(self) -> None:
        from rulztrainer.lora import parse_blocks
        n = self.n_blocks()
        try:
            bl = parse_blocks(self.w["lora_blocks"].value or "", n)
        except ValueError:
            return
        sel = set(range(n)) if bl is None else set(bl)
        for i, cb in enumerate(self.block_boxes):
            if cb.value != (i in sel):
                cb.value = i in sel

    def text_from_blocks(self) -> None:
        from rulztrainer.lora import format_blocks
        n = self.n_blocks()
        sel = [i for i, cb in enumerate(self.block_boxes) if cb.value and i < n]
        txt = "" if len(sel) == n else format_blocks(sel)
        if (self.w["lora_blocks"].value or "") != txt:
            self.w["lora_blocks"].value = txt

    def set_blocks(self, sel: set[int]) -> None:
        """A block preset button: tick exactly `sel`."""
        for i, cb in enumerate(self.block_boxes):
            cb.value = i in sel
        self.text_from_blocks()
        if sel >= set(range(self.n_blocks())):  # every block, said: on MiniMax H3 an empty
            self.w["lora_blocks"].value = "all"  # field trains blocks 20-49 on photos alone

    def on_optimizer_family(self, _=None) -> None:
        if not getattr(self, "family_released", False):
            self.apply_family_support()

    def sync_alpha_scale(self, _=None) -> None:
        """Scale LR to alpha = rank greyed out where it does nothing (the page's alpha note shows its own text)."""
        try:
            cfg = self.to_config()
        except Exception:  # noqa: BLE001 - a field is mid-edit; the hint must never break the form
            return
        sync_alpha_scale(cfg, [self.w["lr_alpha_scale"]], self.label("alpha_scale"))

    def sync_start_lr(self, dst, e) -> None:
        if self.syncing_start_lr:
            return
        self.syncing_start_lr = True
        try:
            if dst.value != e.value:
                dst.value = e.value
        finally:
            self.syncing_start_lr = False

    def sync_weight_noise(self, _=None) -> None:
        w = self.w
        sync_weight_noise(SimpleNamespace(finetune=bool(w["finetune"].value), network_type=w["network_type"].value),
                          [w["weight_noise"], w["weight_noise_mode"], w["weight_noise_bound_norm"]],
                          self.label("weight_noise"))

    def sync_module_dropout(self, _=None) -> None:
        w = self.w
        sync_module_dropout(SimpleNamespace(finetune=bool(w["finetune"].value)), [w["module_dropout"]],
                            self.label("module_dropout"))

    def sync_schedule(self, _=None) -> None:
        w = self.w
        try:
            lr = float(w["learning_rate"].value or 0)
        except (TypeError, ValueError):
            lr = 0.0
        sync_schedule(SimpleNamespace(
            optimizer=w["optimizer"].value or "adamw", learning_rate=lr,
            isolation=bool(w["isolation"].value) if "isolation" in w else False,
            dop_weight=float(w["dop_weight"].value or 0) if "dop_weight" in w else 0.0),
            [w["lr_scheduler"], w["warmup_steps"], w["warmup_fraction"], w["lr_min_factor"], w["lr_cycles"]],
            self.label("schedule"))

    def sync_prodigyplus(self, _=None) -> None:
        """prodigyplus: Learning rate 1.0, Weight average 0 and Max grad norm 0, each locked while it
        is the optimizer (config.validate_prodigyplus refuses any other value); leaving it puts the
        earlier values back, unless the box has been given another value since."""
        w, held = self.w, self.prodigyplus_held
        on = (w["optimizer"].value or "") in SCHEDULE_FREE
        if on and not held:
            for key, locked in PRODIGYPLUS_LOCKS.items():
                held[key] = w[key].value
                w[key].value = locked
                w[key].disable()  # (the note under Optimizer says why)
        elif not on and held:
            for key, locked in PRODIGYPLUS_LOCKS.items():
                w[key].enable()
                if w[key].value == locked and held.get(key) is not None:
                    w[key].value = held[key]
            held.clear()

    def on_turbo_mode(self, e) -> None:
        was = self.turbo_last != "none"
        self.turbo_last = e.value
        if self.loading or self.moving_previews:
            return
        fam = self.effective_family()  # (a loaded model_arch: its family's sample defaults)
        on = self.sample_model_on(fam)
        self.follow_sample_defaults(fam, fam, was, e.value != "none", on, on)

    def request_review(self, _=None) -> None:
        if self.review is not None:
            self.review()

    def review_save_path(self) -> None:
        """A headless owner's review: the Save as path only (the page's review also renders its rows). Asked after every
        change of any control, so the whole config is worked out only when the path has something to follow."""
        if self.save_path_followed():
            return
        try:
            cfg = self.to_config()
        except (TypeError, ValueError):
            return
        self.follow_save_path(cfg.job_name)

    def save_path_followed(self) -> bool:
        """follow_save_path for the form's own job name (Form.to_config's) would change nothing."""
        ctl, name = self.extras.get("wizard_cfg_path"), self.w["job_name"].value
        if ctl is None or not isinstance(name, (str, type(None))):
            return ctl is None
        job = (name or "").strip() or "my_lora"
        return self.last_save_path == f"configs/{job}.yaml" \
            and default_save_path(ctl.value, self.save_path_typed, job) == ctl.value

    def follow_save_path(self, job_name: str) -> None:
        """The job's default Save as path follows a renamed job; a path typed there stays."""
        ctl = self.extras.get("wizard_cfg_path")
        if ctl is None:
            return
        path = default_save_path(ctl.value, self.save_path_typed, job_name)
        self.last_save_path = f"configs/{job_name}.yaml"  # set first: on_save_path_change compares with it
        if path != ctl.value:
            ctl.value = path

    def on_save_path_change(self, e) -> None:
        """A "Save as" change that is not the wizard's own default (or an emptied field) is the user's path."""
        value = (e.value or "").strip()
        self.save_path_typed = bool(value) and value != self.last_save_path

    # ---- the owner's state: the Advanced switch, and what a reload keeps
    def set_advanced(self, on: bool) -> None:
        """The owner's Advanced switch (the page: its switch's change; a headless owner: its own)."""
        self.advanced = bool(on)

    def page_state(self) -> dict:
        """The engine's part of what a reload keeps (the page saves it with the form's snapshot): the Advanced state,
        the settings from before the Identity preset, the values prodigyplus holds while it locks their boxes, and
        whether the wizard's Save as path is one the user typed (with the job's default the wizard last put there). Then
        what the model rules set by themselves, which decides what a later model or turbo change does: the source an
        HF-only family moved, the turbo mode a family without turbo moved, and the last loaded config's model_arch
        (with the model fields it holds for, in force or not). Not turbo_last: restore() leaves it equal to the
        restored turbo mode (on_turbo_mode sets it on every change, loading or not)."""
        snapshot = self.preset_snapshot
        return {"advanced": bool(self.advanced),
                "preset_snapshot": (snapshot.to_dict() if isinstance(snapshot, TrainConfig)
                                    else dict(snapshot) if snapshot is not None else None),
                "prodigyplus_held": dict(self.prodigyplus_held),
                "save_path_typed": bool(self.save_path_typed), "last_save_path": str(self.last_save_path),
                "hf_source_by_family": bool(self.hf_source_by_family),
                "turbo_none_by_family": bool(self.turbo_none_by_family),
                "explicit_arch": list(self.explicit_arch) if self.explicit_arch else None}

    def restore_page_state(self, state: dict) -> None:
        """After form.restore(snapshot), as the page's restore_page does: the Advanced state, the settings from before
        the Identity preset (switching it off still brings them back), and the values prodigyplus holds. restore()
        puts the locked values back before the optimizer, whose sync then holds those: the saved ones replace them,
        so leaving prodigyplus gives the user's values back. A state saved before 4.74.0 has none: restore's own. Then
        whether the wizard's Save as path is the user's: as the page knew it (restore() set the field while
        last_save_path was still empty, and on_save_path_change took any restored path for a typed one); a state saved
        before 4.74.2 has none, so it is judged from the restored values (judge_save_path)."""
        self.set_advanced(bool(state.get("advanced")))
        try:
            snapshot = state.get("preset_snapshot")
            if not snapshot or not isinstance(snapshot, dict):
                self.preset_snapshot = None
            elif legacy_preset_snapshot(snapshot):  # saved before 4.87.0: switching off loads it as before
                self.preset_snapshot = TrainConfig.from_dict(snapshot)
            else:
                self.preset_snapshot = classic_recipe(dict(snapshot))
        except (TypeError, ValueError):
            self.preset_snapshot = None
        held = state.get("prodigyplus_held")
        if isinstance(held, dict) and self.prodigyplus_held:  # (empty: the restored optimizer locks nothing)
            for key in PRODIGYPLUS_LOCKS:
                if key in held and held_value(held[key]):
                    self.prodigyplus_held[key] = held[key]
        if "save_path_typed" in state:
            self.save_path_typed = bool(state.get("save_path_typed"))
            self.last_save_path = str(state.get("last_save_path") or "")
        else:
            self.judge_save_path()
        self.restore_family_flags(state)

    def restore_family_flags(self, state: dict) -> None:
        """What the model rules set by themselves (page_state), after restore(): a state saved before they were kept
        has none and leaves restore's own (none set). A loaded model_arch is the owner's to hand to restore() too (its
        family decides the download formats and the limits the values are restored under); here it is kept as saved
        when well-formed, in force or not (effective_family takes it while the model fields are its own), else
        dropped. (turbo_last is not read: restore() left it equal to the restored turbo mode.)"""
        for key in ("hf_source_by_family", "turbo_none_by_family"):
            if isinstance(state.get(key), bool):
                setattr(self, key, state[key])
        if "explicit_arch" in state:
            self.explicit_arch = explicit_arch_of(state.get("explicit_arch"))

    def judge_save_path(self) -> None:
        """After a restore from a state that does not say (saved before 4.74.2; the draft's file): whether the wizard's
        Save as path is one the user typed, judged as on_save_path_change judges a change, against the restored job's
        own default (configs/<job>.yaml). Before 4.74.2 a restored path counted as typed, so after a reload and a rename
        it stayed on the old job's file and the wizard's Save config wrote the renamed job over it. (A default the
        review had not moved to a renamed job yet, a setting being unreadable, counts as typed here: the saved state
        says it right.)"""
        ctl = self.extras.get("wizard_cfg_path")
        if ctl is None:
            return
        try:
            job_name = self.to_config().job_name
        except (TypeError, ValueError):  # a setting that cannot be read right now: the job name as to_config reads it
            job_name = str(self.w["job_name"].value or "").strip() or TrainConfig().job_name
        self.last_save_path = f"configs/{job_name}.yaml"
        value = (ctl.value or "").strip()
        self.save_path_typed = bool(value) and value != self.last_save_path

    # ---- moved from the wizard and build_page in 4.74.0 (recorded first on the code before the move)
    def follow_rank(self, e) -> None:
        """Alpha follows Rank while the owner's predicate says so (alpha_follows_rank: the classic page's is "the
        Advanced switch is off", the draft's "lora_alpha is not the owner's"): on any change of Rank (a user's, a
        rule's, a load's or a restore's; the wizard ran it through its bound copy of Rank, so before Rank's own
        handlers)."""
        if self.alpha_follows_rank() and e.value:
            self.w["lora_alpha"].value = float(e.value)

    def advanced_off(self) -> bool:
        """The classic page's alpha_follows_rank: Alpha follows Rank while the Advanced switch is off."""
        return not self.advanced

    def on_preset_toggle(self, e) -> None:
        """The Identity preset switch: on keeps every control's raw value (form.snapshot(), as Undo and a reload do)
        and puts the identity recipe's values over them (identity_recipe), changing nothing else; off puts the snapshot
        back (form.restore). Not through to_config()/from_config(): to_config() builds what Start uses, so it drops or
        rewrites values the page hides (a soup or noise file list while that run is off, its Steps, sample pictures of
        another family, the model link while Hugging Face is picked, the FP4 backward cache without FP4), and they
        would be lost from the form both ways. A sync of the switch (from_config, restore) does neither."""
        note = self.label("identity_preset")
        if self.preset_sync and not e.value:
            note.text = ""  # a loaded config without the preset
        if self.preset_applying or self.preset_sync:
            return
        self.preset_applying = True
        try:
            if e.value:
                snapshot = copy.deepcopy(self.form.snapshot())  # (rows and lists: never the controls' own objects)
                snapshot["preset_toggle"] = False  # the switch already reads on; the snapshot is pre-preset
                # the values prodigyplus holds while it locks their boxes (the snapshot has the locked ones): put back
                # with it, so leaving prodigyplus after switching the preset off still gives the user's values
                snapshot[PRESET_HELD_KEY] = dict(self.prodigyplus_held)
                # and the loaded config (the settings without a control) and its model_arch: a Load while the preset
                # is on replaces both, and switching off gives back the settings from before it, all of them
                base_state = getattr(self.form, "base_state", None)
                snapshot[PRESET_BASE_KEY] = base_state() if base_state is not None else None
                snapshot[PRESET_ARCH_KEY] = list(self.explicit_arch) if self.explicit_arch else None
                self.preset_snapshot = snapshot
                fam = self.effective_family()
                probes = None
                if preview_recipe_for(fam, self.recipe()):
                    want = preview_defaults(fam, self.recipe(), self.turbo_on(), self.sample_model_on(fam))
                    probes = (want["probe_steps"], want["probe_cfg"])
                # only the recipe's values (setting a control the recipe does not change can still change it: the
                # race rows re-read their text, the datasets picker starts a new run of picks), and the download
                # formats as they are: restore() picks them for the model again first, which fills an empty one
                quants = {k: snapshot[k] for k in QUANT_KEYS if k in snapshot}
                with self.load_scope():
                    self.form.restore({**quants, **identity_recipe(snapshot, probes), "preset_toggle": True})
                note.text = IDENTITY_NOTE.format(n=len(PRESETS["identity"]))
            elif legacy_preset_snapshot(self.preset_snapshot):  # (a state saved before 4.87.0)
                self.form.from_config(self.preset_snapshot)
                note.text = "Previous settings restored."
            elif self.preset_snapshot is not None:
                values = {**copy.deepcopy(self.preset_snapshot), "preset_toggle": False}
                now = self.form.snapshot()  # only the controls that differ (the download formats always, as on)
                values = {k: v for k, v in values.items()
                          if k in PRESET_PRIVATE_KEYS or k in QUANT_KEYS or k not in now or now[k] != v}
                held = values.pop(PRESET_HELD_KEY, None)
                has_base, base = PRESET_BASE_KEY in values, values.pop(PRESET_BASE_KEY, None)
                arch = {"explicit_arch": values.pop(PRESET_ARCH_KEY)} if PRESET_ARCH_KEY in values else {}
                restore_base = getattr(self.form, "restore_base", None)
                link = self.w.get("transformer_link")
                if link is not None and modellink.strip_token(link.value) == values.get("transformer_link"):
                    values.pop("transformer_link")  # the snapshot keeps no Civitai token: a typed one stays
                with self.load_scope():  # (as Undo's roll_back: nothing that follows the form puts its own values in)
                    if has_base and restore_base is not None and base != self.form.base_state():
                        restore_base(base)  # (a Load while the preset was on: the loaded config from before it)
                    self.form.restore(values, **arch)
                if isinstance(held, dict) and self.prodigyplus_held:  # (as restore_page_state)
                    for key in PRODIGYPLUS_LOCKS:
                        if key in held and held_value(held[key]):
                            self.prodigyplus_held[key] = held[key]
                note.text = "Previous settings restored."
        finally:
            self.preset_applying = False

    def sync_sweep_split(self, _=None) -> None:
        """Split the region sweeps is greyed out while Region sweeps on the second GPU is off."""
        self.w["sweep_split"].set_enabled(bool(self.w["sweep_async"].value))

    # ---- moved from build_page in phase 3 release 2 (recorded first on the code before the move)
    def new_training(self, _prev, now) -> None:
        """A person picked a different dataset: the last run's subject settings go, and a trigger word that is still set
        is named (a restore, a Reset, the wizard or a loaded config set the datasets without this event)."""
        cleared = reset_subject_settings(self.w, now)
        trigger = str(getattr(self.w.get("trigger_word"), "value", None) or "").strip()
        if cleared or trigger:
            self.notify(new_training_note(cleared, trigger), type="info")

    # ---- wiring
    def wire(self, role: str, *keys: str, boxes=None, start_lr=None, why=None, note=None) -> None:
        """Hang `role`'s handlers on the controls of `keys` at the place build_page (or the wizard) used to register
        them, so their order among a control's handlers stays as it was. Page-only parts come as keywords: the block
        checkboxes, the Start lr box, the hint that says why controls are greyed out (why), the Identity preset's
        note (note); without them the engine makes its own (a headless form). Every call is logged in `wired` (the
        control spec keeps the page's)."""
        if role not in ROLES:
            raise ValueError(f"unknown rules role {role!r}")
        for key in keys:
            self.control(key)  # (a key the form lacks fails here, before anything is wired)
        for label in (why, note):
            if label is not None:
                self.labels[role] = label
        self.wired.append((role, tuple(keys)))
        if role == "lora_blocks":
            if boxes is None:
                boxes = [Control("checkbox", True, key=f"block_{i}") for i in range(N_BLOCKS_MAX)]
            self.block_boxes = list(boxes)
            for cb in self.block_boxes:
                cb.on_value_change(lambda e: self.text_from_blocks())
        if role == "preview_recipe":
            self.recipe_last = self.control(keys[0]).value or ""
        if role == "start_lr":
            self.start_lr = start_lr if start_lr is not None else Control(
                "number", self.control(keys[0]).value, key="automagic_start_lr")
        for key in keys:
            ctl = self.control(key)
            if role == "family_targets":
                ctl.on_value_change(lambda _: self.follow_family_targets())
            elif role == "video_data_menu":
                ctl.on_value_change(lambda e: self.apply_video_data_preset(e.value))
            elif role == "finetune":
                ctl.on_value_change(self.on_finetune)
            elif role == "merge_loras":
                self.family_callbacks.append(lambda family, key=key: self.control(key).set_family(family))
            elif role == "lora_blocks":
                ctl.on_value_change(lambda e: self.blocks_from_text())
            elif role == "optimizer_family":
                ctl.on_value_change(self.on_optimizer_family)
            elif role == "alpha_scale":
                ctl.on_value_change(self.sync_alpha_scale)
            elif role == "start_lr":
                ctl.on_value_change(lambda e: self.sync_start_lr(self.start_lr, e))
                self.start_lr.on_value_change(lambda e, lr=ctl: self.sync_start_lr(lr, e))
            elif role == "weight_noise":
                ctl.on_value_change(self.sync_weight_noise)
            elif role == "module_dropout":
                ctl.on_value_change(self.sync_module_dropout)
            elif role == "schedule":
                ctl.on_value_change(self.sync_schedule)
            elif role == "prodigyplus":
                ctl.on_value_change(self.sync_prodigyplus)
            elif role == "turbo_mode":
                ctl.on_value_change(self.on_turbo_mode)
            elif role == "sample_model":
                ctl.on_value_change(self.on_sample_model)
            elif role == "preview_recipe":
                ctl.on_value_change(self.on_preview_recipe)
            elif role == "review":
                ctl.on_value_change(self.request_review)
            elif role == "save_path":
                ctl.on_value_change(self.on_save_path_change)
            elif role == "rank_alpha":
                ctl.on_value_change(self.follow_rank)
            elif role == "identity_preset":
                ctl.on_value_change(self.on_preset_toggle)
            elif role == "sweep_split":
                ctl.on_value_change(self.sync_sweep_split)
            elif role == "new_training":
                ctl.user_listeners.append(self.new_training)
        if role == "sweep_split":
            self.sync_sweep_split()  # (as the bind_enabled_from it replaces: greyed out from the start)
