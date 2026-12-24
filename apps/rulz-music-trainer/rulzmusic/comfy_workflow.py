"""A ready-to-load ComfyUI workflow next to every exported LoRA: `<name>.workflow.json`.

Drag the file into ComfyUI: it loads the base model the LoRA was trained on, the LoRA (copy the `.safetensors` file
into `ComfyUI/models/loras`), a prompt from the dataset (the first training song's caption with the run's custom tag,
its lyrics, BPM and key), and renders an mp3. The graphs follow ComfyUI's own templates (Comfy-Org/workflow_templates,
December 2026), with a LoraLoaderModelOnly node put between the model loader and the sampler:

- ACE-Step 1.5 (audio_ace_step1_5_xl_base / audio_ace_step_1_5_split): UNETLoader, DualCLIPLoader (type "ace"),
  VAELoader, TextEncodeAceStepAudio1.5, ConditioningZeroOut, ModelSamplingAuraFlow (shift 3),
  EmptyAceStep1.5LatentAudio, KSampler (50 steps, CFG 6, euler, simple: the base template's), VAEDecodeAudio,
  SaveAudioAdvanced (mp3).
- Stable Audio 3 (audio_stable_audio_3_medium_base, without its optional Qwen reprompt): CheckpointLoaderSimple,
  CLIPLoader (t5gemma, type "stable_audio"), CLIPTextEncode for the prompt and an empty negative, EmptyLatentAudio,
  KSampler (50 steps, CFG 7, lcm, simple), VAEDecodeAudio, SaveAudioAdvanced.

Model files are named as in Comfy-Org/ace_step_1.5_ComfyUI_files and Comfy-Org/stable-audio-3; a note node in the
graph lists them and where they go. ACE-Step's 2B sft has no ComfyUI file there, so its workflow loads the 2B base
file and the note says so. The file is written atomically and never changes the LoRA.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ACE_DIT = {
    "base": "acestep_v1.5_base.safetensors",
    "sft": "acestep_v1.5_base.safetensors",  # no 2B sft file in Comfy-Org's repository
    "turbo": "acestep_v1.5_turbo.safetensors",
    "xl-base": "acestep_v1.5_xl_base_bf16.safetensors",
    "xl-sft": "acestep_v1.5_xl_sft_bf16.safetensors",
    "xl-turbo": "acestep_v1.5_xl_turbo_bf16.safetensors",
}
ACE_TEXT_SMALL = "qwen_0.6b_ace15.safetensors"
ACE_TEXT_LM_2B = "qwen_1.7b_ace15.safetensors"
ACE_TEXT_LM_XL = "qwen_4b_ace15.safetensors"
ACE_VAE = "ace_1.5_vae.safetensors"
ACE_REPO = "https://huggingface.co/Comfy-Org/ace_step_1.5_ComfyUI_files"
SA3_CKPT = {
    "small-music-base": "stable_audio_3_small_music_base.safetensors",
    "small-sfx-base": "stable_audio_3_small_sfx_base.safetensors",
    "medium-base": "stable_audio_3_medium_base.safetensors",
}
SA3_TEXT = "t5gemma_b_b_ul2.safetensors"
SA3_REPO = "https://huggingface.co/Comfy-Org/stable-audio-3"
ACE_KEYS = [f"{root} {mode}" for root in ("C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab",
                                           "A", "A#", "Bb", "B") for mode in ("major", "minor")]
# the choices of TextEncodeAceStepAudio1.5's language and timesignature lists
ACE_LANGUAGES = ("en", "ja", "zh", "es", "de", "fr", "pt", "ru", "it", "nl", "pl", "tr", "vi", "cs", "fa", "id", "ko",
                 "uk", "hu", "ar", "sv", "ro", "el")
ACE_METERS = ("2", "3", "4", "6")
_KEY = re.compile(r"([A-Ga-g])([#b]?)\s*(?:((?i:major|minor|maj|min)|M|m)(?![A-Za-z])|$)")
DEFAULT_SECONDS = 120.0


class _Graph:
    """ComfyUI's UI workflow format (the one "Save" writes and drag-and-drop loads): nodes with widget values and
    typed slots, and links [id, from node, from slot, to node, to slot, type]."""

    def __init__(self) -> None:
        self.nodes: list[dict] = []
        self.links: list[list] = []

    def node(self, kind: str, widgets: list | None, inputs: list[tuple[str, str]] = (), outputs: list[str] = (),
             pos: tuple[int, int] = (0, 0), title: str | None = None, size: tuple[int, int] = (320, 120)) -> int:
        nid = len(self.nodes) + 1
        node = {"id": nid, "type": kind, "pos": list(pos), "size": list(size), "flags": {}, "order": nid - 1, "mode": 0,
                "inputs": [{"name": n, "type": t, "link": None} for n, t in inputs],
                "outputs": [{"name": t, "type": t, "links": [], "slot_index": i} for i, t in enumerate(outputs)],
                "properties": {"Node name for S&R": kind}}
        if widgets is not None:
            node["widgets_values"] = widgets
        if title:
            node["title"] = title
        self.nodes.append(node)
        return nid

    def link(self, src: int, src_slot: int, dst: int, dst_input: str) -> None:
        lid = len(self.links) + 1
        target = self.nodes[dst - 1]
        slot = next(i for i, x in enumerate(target["inputs"]) if x["name"] == dst_input)
        kind = target["inputs"][slot]["type"]
        target["inputs"][slot]["link"] = lid
        self.nodes[src - 1]["outputs"][src_slot]["links"].append(lid)
        self.links.append([lid, src, src_slot, dst, slot, kind])

    def dump(self) -> dict:
        return {"last_node_id": len(self.nodes), "last_link_id": len(self.links), "nodes": self.nodes,
                "links": self.links, "groups": [], "config": {}, "extra": {"rulz_music_trainer": True},
                "version": 0.4}


def _int(value: Any, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(round(float(value)))))
    except (TypeError, ValueError):
        return default


def _key(value: Any) -> str:
    """The node's name of a key written as "F# minor", "F#m", "Dmaj", "Bb" (major); "C major" for anything else."""
    m = _KEY.match(str(value or "").strip().replace("\u266f", "#").replace("\u266d", "b"))
    if m is None:
        return "C major"
    mode = m[3] or ""
    key = f"{m[1].upper()}{m[2]} {'minor' if mode == 'm' or mode.lower().startswith('min') else 'major'}"
    return key if key in ACE_KEYS else "C major"


def _language(value: Any) -> str:
    """The node's code of a language ("pt-BR" -> "pt", Cantonese -> "zh"); "en" for one it does not have."""
    code = re.split(r"[-_]", str(value or "").strip().lower())[0]
    code = {"yue": "zh"}.get(code, code)
    return code if code in ACE_LANGUAGES else "en"


def _meter(value: Any) -> str:
    """The node's beats per bar of a time signature (3, "3/4", "6/8"); "4" for one it does not have."""
    beats = str(value or "").split("/")[0].strip()
    return beats if beats in ACE_METERS else "4"


def _note(lines: list[str]) -> str:
    return "\n".join(lines)


def ace_workflow(variant: str, lora_name: str, caption: str, lyrics: str, *, bpm: Any = None, keyscale: Any = None,
                 seconds: float = DEFAULT_SECONDS, seed: int = 0, strength: float = 1.0, language: str = "en",
                 steps: int = 50, cfg: float = 6.0, timesignature: Any = None, note: str = "") -> dict:
    """The ACE-Step 1.5 graph for a LoRA trained on `variant`."""
    dit = ACE_DIT.get(variant, ACE_DIT["base"])
    lm = ACE_TEXT_LM_XL if variant.startswith("xl") else ACE_TEXT_LM_2B
    g = _Graph()
    unet = g.node("UNETLoader", [dit, "default"], outputs=["MODEL"], pos=(0, 0))
    lora = g.node("LoraLoaderModelOnly", [lora_name, float(strength)], [("model", "MODEL")], ["MODEL"], pos=(360, 0))
    shift = g.node("ModelSamplingAuraFlow", [3], [("model", "MODEL")], ["MODEL"], pos=(720, 0))
    clip = g.node("DualCLIPLoader", [ACE_TEXT_SMALL, lm, "ace", "default"], outputs=["CLIP"], pos=(0, 180))
    vae = g.node("VAELoader", [ACE_VAE], outputs=["VAE"], pos=(0, 360))
    text = g.node("TextEncodeAceStepAudio1.5",
                  [caption, lyrics or "[Instrumental]", int(seed), "fixed", _int(bpm, 120, 10, 300), float(seconds),
                   _meter(timesignature), _language(language), _key(keyscale), True, 2, 0.85, 0.9, 0, 0],
                  [("clip", "CLIP")], ["CONDITIONING"], pos=(360, 180), size=(420, 520))
    zero = g.node("ConditioningZeroOut", None, [("conditioning", "CONDITIONING")], ["CONDITIONING"], pos=(820, 180))
    latent = g.node("EmptyAceStep1.5LatentAudio", [float(seconds), 1], outputs=["LATENT"], pos=(820, 300))
    sampler = g.node("KSampler", [int(seed), "fixed", int(steps), float(cfg), "euler", "simple", 1],
                     [("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                      ("latent_image", "LATENT")], ["LATENT"], pos=(1100, 0), size=(320, 260))
    decode = g.node("VAEDecodeAudio", None, [("samples", "LATENT"), ("vae", "VAE")], ["AUDIO"], pos=(1460, 0))
    save = g.node("SaveAudioAdvanced", [f"audio/{Path(lora_name).stem}", "mp3", "V0"], [("audio", "AUDIO")],
                  pos=(1460, 160))
    g.link(unet, 0, lora, "model")
    g.link(lora, 0, shift, "model")
    g.link(shift, 0, sampler, "model")
    g.link(clip, 0, text, "clip")
    g.link(text, 0, sampler, "positive")
    g.link(text, 0, zero, "conditioning")
    g.link(zero, 0, sampler, "negative")
    g.link(latent, 0, sampler, "latent_image")
    g.link(sampler, 0, decode, "samples")
    g.link(vae, 0, decode, "vae")
    g.link(decode, 0, save, "audio")
    lines = ["## RulZ Music Trainer LoRA", "",
             f"Copy **{lora_name}** into `ComfyUI/models/loras`, then press Queue.", "",
             f"Model files ({ACE_REPO}):", f"- diffusion_models: {dit}", f"- text_encoders: {ACE_TEXT_SMALL}, {lm}",
             f"- vae: {ACE_VAE}", "",
             "Strength 1.0 is what the trainer's samples used; lower it if the style takes over."]
    if variant == "sft":
        lines += ["", "This LoRA was trained on the 2B **sft** model, which has no ComfyUI file: the workflow loads the "
                      "2B base model. Convert the sft weights yourself for an exact match."]
    if not variant.endswith("turbo"):
        lines += ["", f"A LoRA trained on {variant} also loads on the turbo model ({ACE_DIT['xl-turbo' if variant.startswith('xl') else 'turbo']}): "
                      "then use 8 steps and CFG 1."]
    if note:
        lines += ["", note]
    g.node("MarkdownNote", [_note(lines)], pos=(0, 520), size=(340, 300))
    return g.dump()


def sa3_workflow(variant: str, lora_name: str, caption: str, *, seconds: float = DEFAULT_SECONDS, seed: int = 0,
                 strength: float = 1.0, steps: int = 50, cfg: float = 7.0, note: str = "") -> dict:
    """The Stable Audio 3 graph for a LoRA trained on `variant`."""
    ckpt_name = SA3_CKPT.get(variant, SA3_CKPT["small-music-base"])
    g = _Graph()
    ckpt = g.node("CheckpointLoaderSimple", [ckpt_name], outputs=["MODEL", "CLIP", "VAE"], pos=(0, 0))
    lora = g.node("LoraLoaderModelOnly", [lora_name, float(strength)], [("model", "MODEL")], ["MODEL"], pos=(360, 0))
    clip = g.node("CLIPLoader", [SA3_TEXT, "stable_audio", "default"], outputs=["CLIP"], pos=(0, 200))
    pos = g.node("CLIPTextEncode", [caption], [("clip", "CLIP")], ["CONDITIONING"], pos=(360, 160), size=(400, 200),
                 title="Prompt")
    neg = g.node("CLIPTextEncode", [""], [("clip", "CLIP")], ["CONDITIONING"], pos=(360, 400), title="Negative")
    latent = g.node("EmptyLatentAudio", [float(seconds), 1], outputs=["LATENT"], pos=(360, 560))
    sampler = g.node("KSampler", [int(seed), "fixed", int(steps), float(cfg), "lcm", "simple", 1],
                     [("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                      ("latent_image", "LATENT")], ["LATENT"], pos=(820, 0), size=(320, 260))
    decode = g.node("VAEDecodeAudio", None, [("samples", "LATENT"), ("vae", "VAE")], ["AUDIO"], pos=(1180, 0))
    save = g.node("SaveAudioAdvanced", [f"audio/{Path(lora_name).stem}", "mp3", "V0"], [("audio", "AUDIO")],
                  pos=(1180, 160))
    g.link(ckpt, 0, lora, "model")
    g.link(lora, 0, sampler, "model")
    g.link(clip, 0, pos, "clip")
    g.link(clip, 0, neg, "clip")
    g.link(pos, 0, sampler, "positive")
    g.link(neg, 0, sampler, "negative")
    g.link(latent, 0, sampler, "latent_image")
    g.link(sampler, 0, decode, "samples")
    g.link(ckpt, 2, decode, "vae")
    g.link(decode, 0, save, "audio")
    lines = ["## RulZ Music Trainer LoRA (Stable Audio 3)", "",
             f"Copy **{lora_name}** into `ComfyUI/models/loras`, then press Queue.", "",
             f"Model files ({SA3_REPO}):", f"- checkpoints: {ckpt_name}", f"- text_encoders: {SA3_TEXT}", "",
             "The weights are under the Stability AI Community License: keep the NOTICE and LICENSE files with the "
             "LoRA when you share it. Powered by Stability AI."]
    if note:
        lines += ["", note]
    g.node("MarkdownNote", [_note(lines)], pos=(0, 380), size=(340, 300))
    return g.dump()


def _first_prompt(cfg: Any) -> dict[str, Any]:
    """The prompt a workflow starts with: the run's first sample prompt, else the first training song (held-out
    songs skipped): its caption as training sees it (with the custom tag), lyrics, BPM, key and time signature.
    Never raises: an empty prompt is the fallback."""
    from .runsettings import read_sidecars, scan_dataset

    out: dict[str, Any] = {"caption": "", "lyrics": "", "bpm": None, "keyscale": None, "timesignature": None,
                           "language": "en"}
    model = dict(getattr(cfg, "model", None) or {})
    try:
        root = Path(cfg.dataset)
        files = scan_dataset(root)
        held: set[str] = set()
        if getattr(cfg, "probes", None) is not None:
            from .probes import held_out_songs

            held = set(held_out_songs(cfg.dataset, (cfg.probes or {}).get("held_out")))
        files = [f for f in files if f.relative_to(root).as_posix() not in held] or files
        side = read_sidecars(files[0]) if files else {}
    except Exception:  # noqa: BLE001 (the dataset may not be on this machine: a run downloaded from vast.ai)
        side = {}
    caption = str(side.get("caption") or "")
    if cfg.family == "stableaudio3":
        from .families.stableaudio3.settings import prompt_text

        caption = prompt_text(side)
    else:
        from .families.acestep15.settings import custom_caption

        caption = custom_caption(caption, str(side.get("custom_tag") or model.get("custom_tag") or ""),
                                 str(model.get("tag_position") or "prepend"))
    out.update(caption=caption, lyrics=str(side.get("lyrics") or ""), bpm=side.get("bpm"),
               keyscale=side.get("keyscale"), timesignature=side.get("timesignature"),
               language=str(side.get("language") or "en"))
    prompts = ((getattr(cfg, "samples", None) or {}).get("prompts") or [])
    if prompts and isinstance(prompts[0], dict):
        out["caption"] = str(prompts[0].get("caption") or out["caption"])
        out["lyrics"] = str(prompts[0].get("lyrics") if prompts[0].get("lyrics") is not None else out["lyrics"])
    if (model.get("audio_source") or "mix") == "instrumental":
        out["lyrics"] = "[Instrumental]"
    return out


def workflow_for(cfg: Any, lora_file: str | Path, *, strength: float = 1.0, seconds: float | None = None,
                 seed: int | None = None, caption: str | None = None, lyrics: str = "", steps: int | None = None,
                 guidance: float | None = None, note: str = "") -> dict | None:
    """The workflow of a run's LoRA file, or None for a family without one. With `caption` it is for that prompt (and
    `lyrics`) instead of the run's first one; BPM, key, time signature and language stay the first prompt's, as
    ComfyUI's ACE-Step node needs them. `steps` and `guidance` are the sampler's (None: the ComfyUI template's)."""
    model = dict(getattr(cfg, "model", None) or {})
    variant = str(model.get("variant") or "")
    prompt = _first_prompt(cfg)
    if caption is not None:
        prompt.update(caption=caption, lyrics=lyrics)
    sampler: dict[str, Any] = {} if steps is None else {"steps": int(steps)}
    if guidance is not None:
        sampler["cfg"] = float(guidance)
    samples = getattr(cfg, "samples", None) or {}
    seed = int(samples.get("seed", 42)) if seed is None else int(seed)
    name = Path(lora_file).name
    if cfg.family == "acestep15":
        return ace_workflow(variant or "base", name, prompt["caption"], prompt["lyrics"], bpm=prompt["bpm"],
                            keyscale=prompt["keyscale"], timesignature=prompt["timesignature"],
                            language=prompt["language"], seconds=float(seconds or DEFAULT_SECONDS),
                            seed=seed, strength=strength, note=note, **sampler)
    if cfg.family == "stableaudio3":
        from .families.stableaudio3.settings import variant_max_seconds

        variant = variant or "small-music-base"
        longest = variant_max_seconds(variant) if variant in SA3_CKPT else DEFAULT_SECONDS
        return sa3_workflow(variant, name, prompt["caption"], seconds=min(float(seconds or DEFAULT_SECONDS), longest),
                            seed=seed, strength=strength, note=note, **sampler)
    return None


def workflow_path(lora_file: str | Path) -> Path:
    lora_file = Path(lora_file)
    return lora_file.with_name(lora_file.stem + ".workflow.json")


def write_workflow(cfg: Any, lora_file: str | Path, **kwargs: Any) -> Path | None:
    """Write `<lora stem>.workflow.json` next to the LoRA file. Returns its path, or None when the family has no
    workflow. A failure is the caller's to log: the LoRA itself is already written."""
    from .prep.store import atomic_write

    graph = workflow_for(cfg, lora_file, **kwargs)
    if graph is None:
        return None
    path = workflow_path(lora_file)
    atomic_write(path, json.dumps(graph, indent=1, ensure_ascii=False).encode("utf-8"))
    return path
