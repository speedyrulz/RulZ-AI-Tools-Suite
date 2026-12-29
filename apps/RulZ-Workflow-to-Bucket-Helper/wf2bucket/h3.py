"""Models and extra node packs of the H3 Music Video and H3 Motion Context Nexus nodes (ComfyUI-H3-Motion-Context).

Their panels keep every setting in one JSON text, so no widget holds a model name:
- Music Video writes only the id of its project in the workflow. The settings are in the ComfyUI folder, in
  user/h3_motion_context/music_video/<id>/project.json.
- Nexus writes them in the workflow, inside that text (execState).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .parser import ModelRef, Node, safe_rel

MUSIC_VIDEO = "MiniMaxH3MusicVideo"
NEXUS = "MiniMaxH3MotionContextNexus"
PROJECT_ID = re.compile(r"[a-z0-9_]{1,32}-[0-9a-f]{6}")   # as the node pack checks it, so it cannot leave the folder

# setting -> models sub-folder
FILES = {"model_file": "diffusion_models", "clip_file": "text_encoders", "vae_file": "vae", "vae_audio_file": "vae"}
SMOOTH_DEFAULT = "rife_v4.26_heavy.safetensors"   # what the pack takes for 48 fps when none is chosen

# The models that separate the vocals and write down the lyrics. The node wants every file of a set, at these revisions.
# What the panels run through nodes of other packs: (setting under "patches", node, repository). All are off unless
# switched on. The other switches (sparse attention, attention backend, sigma shift) are ComfyUI's own nodes.
SPEED_NODES = (("chunk_feedforward", "MiniMaxChunkFeedForward", "kijai/ComfyUI-KJNodes"),
               ("attention", "MiniMaxH3MemoryEfficientSageAttentionPatch", "kijai/ComfyUI-KJNodes"),
               ("spectrum", "SpectrumApplyMiniMaxH3", "xmarre/ComfyUI-Spectrum-MiniMax-H3"))
GGUF_NODES = (("model_file", "UnetLoaderGGUF", "city96/ComfyUI-GGUF"), ("clip_file", "CLIPLoaderGGUF", "city96/ComfyUI-GGUF"))

AUDIO_FOLDER = "h3_music_video"
AUDIO = {
    "vocals_kj": ("https://huggingface.co/AEmotionStudio/roformer-models/resolve/"
                  "d323194290f8488ea51814143806609bfbd7a1e5/mel_band_roformer/vocals_kj/",
                  ("config.yaml", "model.safetensors")),
    "heart_transcriptor": ("https://huggingface.co/HeartMuLa/HeartTranscriptor-oss/resolve/"
                           "938790159503acdc0d13f040fa38df84bb7d0d91/",
                           ("added_tokens.json", "config.json", "generation_config.json", "merges.txt",
                            "model.safetensors", "normalizer.json", "preprocessor_config.json",
                            "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json")),
}


def _panel(node: Node) -> dict:
    """The panel's JSON text, or {}."""
    for v in node.values:
        if v.lstrip().startswith("{"):
            try:
                data = json.loads(v)
            except ValueError:
                continue
            if isinstance(data, dict):
                return data
    return {}


def _chosen(settings: dict) -> list[tuple[str, str]]:
    """[(file, models sub-folder)] of what these settings use."""
    def text(key):
        v = settings.get(key)
        return v.strip() if isinstance(v, str) else ""

    out = [(text(key), folder) for key, folder in FILES.items()]
    loras = settings.get("loras")
    for lora in loras if isinstance(loras, list) else []:
        if isinstance(lora, dict) and lora.get("enabled") is not False and isinstance(lora.get("name"), str):
            name = lora["name"].strip()
            out.append(("" if name == "(none)" else name, "loras"))
    if settings.get("scale") != "1x":
        out.append((text("upscale_model"), "latent_upscale_models"))
    if str(settings.get("frame_rate")) == "48":
        out.append((text("smooth_model") or SMOOTH_DEFAULT, "frame_interpolation"))
    return [(name, folder) for name, folder in out if name]


def _project_settings(panel: dict, comfy: str) -> tuple[dict | None, str]:
    """(settings, "") of the project the panel is on, or (None, why not)."""
    pid = panel.get("project")
    if not pid:
        return None, "no project is open in it, so its models are not known. Open the project and save the workflow again"
    if not isinstance(pid, str) or not PROJECT_ID.fullmatch(pid):
        return None, "its project id is not valid, so its models are not known"
    path = Path(comfy) / "user" / "h3_motion_context" / "music_video" / pid / "project.json"
    try:
        settings = json.loads(path.read_text(encoding="utf-8")).get("settings")
    except FileNotFoundError:
        return None, (f"its models are saved in the project {pid}, which is not in this ComfyUI folder. "
                      "Choose the ComfyUI folder the project was made in")
    except (OSError, ValueError, AttributeError):
        return None, f"its models are saved in the project {pid}, and {path} cannot be read"
    return (settings if isinstance(settings, dict) else {}), ""


def _extra_nodes(settings: dict) -> list[Node]:
    """The nodes of other packs that these settings use."""
    patches = settings.get("patches")
    patches = patches if isinstance(patches, dict) else {}
    out = [(node, repo) for key, node, repo in SPEED_NODES
           if isinstance(patches.get(key), dict) and patches[key].get("enabled") is True]
    out += [(node, repo) for key, node, repo in GGUF_NODES
            if isinstance(settings.get(key), str) and settings[key].strip().lower().endswith(".gguf")]
    return [Node(id="h3", type=node, aux_id=repo) for node, repo in out]


def h3_needs(nodes: list[Node], comfy: str) -> tuple[list[ModelRef], list[Node], list[str]]:
    """(model references, nodes of other packs, warnings) of the H3 panels in the workflow."""
    extra: list[Node] = []
    found: dict[tuple, ModelRef] = {}
    warnings: list[str] = []

    def add(name, folder, node, source, url=None):
        name = name.replace("\\", "/")
        safe = safe_rel(name)
        ref = found.setdefault((safe or name, folder), ModelRef(
            name=safe or name, folder=folder, folder_source=source, url=url,
            invalid=None if safe else "unsafe model name"))
        if node.type not in ref.nodes:
            ref.nodes.append(node.type)

    for node in nodes:
        if node.type == MUSIC_VIDEO:
            settings, problem = _project_settings(_panel(node), comfy)
            title, source = "H3 Music Video", "project"
        elif node.type == NEXUS:
            state = _panel(node).get("execState")
            settings, problem = (state if isinstance(state, dict) else {}), ""
            title, source = "H3 Motion Context Nexus", "node settings"
        else:
            continue
        if settings is None:
            warnings.append(f"{title}: {problem}.")
            continue
        extra += _extra_nodes(settings)
        chosen = _chosen(settings)
        if not chosen:
            warnings.append(f"{title}: no models are chosen in it yet.")
        for name, folder in chosen:
            add(name, folder, node, source)
        if node.type == MUSIC_VIDEO:   # downloaded by a button in the node: only wanted when they are in use here
            for sub, (base, files) in AUDIO.items():
                if (Path(comfy) / "models" / AUDIO_FOLDER / sub / "model.safetensors").is_file():
                    for f in files:
                        add(f"{sub}/{f}", AUDIO_FOLDER, node, source, base + f)
    return list(found.values()), extra, warnings
