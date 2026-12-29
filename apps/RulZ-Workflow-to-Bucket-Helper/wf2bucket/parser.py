"""Workflow parser: UI (litegraph), subgraph and API formats -> nodes and model references."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MODEL_EXTS = (".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx", ".pkl")

# loader node type -> models sub-folder
LOADER_FOLDERS = {
    "CheckpointLoaderSimple": "checkpoints",
    "CheckpointLoader": "checkpoints",
    "ImageOnlyCheckpointLoader": "checkpoints",
    "unCLIPCheckpointLoader": "checkpoints",
    "LoraLoader": "loras",
    "LoraLoaderModelOnly": "loras",
    "VAELoader": "vae",
    "UNETLoader": "diffusion_models",
    "UnetLoaderGGUF": "diffusion_models",
    "UnetLoaderGGUFAdvanced": "diffusion_models",
    "CLIPLoader": "text_encoders",
    "DualCLIPLoader": "text_encoders",
    "TripleCLIPLoader": "text_encoders",
    "QuadrupleCLIPLoader": "text_encoders",
    "CLIPLoaderGGUF": "text_encoders",
    "DualCLIPLoaderGGUF": "text_encoders",
    "TripleCLIPLoaderGGUF": "text_encoders",
    "ControlNetLoader": "controlnet",
    "DiffControlNetLoader": "controlnet",
    "UpscaleModelLoader": "upscale_models",
    "CLIPVisionLoader": "clip_vision",
    "StyleModelLoader": "style_models",
    "GLIGENLoader": "gligen",
    "HypernetworkLoader": "hypernetworks",
    "PhotoMakerLoader": "photomaker",
    "ModelPatchLoader": "model_patches",
    "LatentUpscaleModelLoader": "latent_upscale_models",
    "AudioEncoderLoader": "audio_encoders",
    "VAELoaderKJ": "vae",
}

FOLDERS = sorted(set(LOADER_FOLDERS.values()) | {
    "embeddings", "unet", "clip", "configs", "vae_approx", "diffusers", "loras", "checkpoints",
    "text_encoders", "upscale_models", "model_patches", "LLM", "onnx", "sams", "ultralytics",
    "frame_interpolation", "h3_music_video",
})

UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


@dataclass
class Node:
    id: str
    type: str
    cnr_id: str | None = None
    aux_id: str | None = None
    ver: str | None = None
    values: list = field(default_factory=list)       # widget values / API inputs (flattened strings)
    models_prop: list = field(default_factory=list)  # properties.models entries


@dataclass
class ModelRef:
    name: str                     # as written in the widget, may contain a subfolder
    folder: str | None            # models sub-folder, None when unknown
    folder_source: str            # "properties" | "loader" | "local" | "project" | "node settings" | "unknown"
    url: str | None = None        # url embedded in the workflow
    nodes: list = field(default_factory=list)  # node types using it
    invalid: str | None = None    # why this reference is refused (path escape ...)


def is_model_name(v) -> bool:
    return isinstance(v, str) and v.lower().endswith(MODEL_EXTS)


def _flatten(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _flatten(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from _flatten(x)


def _ui_nodes(data: dict, subgraph_ids: set):
    for n in data.get("nodes") or []:
        yield n
    for sg in (data.get("definitions") or {}).get("subgraphs") or []:
        if sg.get("id"):
            subgraph_ids.add(sg["id"])
        for n in sg.get("nodes") or []:
            yield n


def parse_nodes(data) -> tuple[list[Node], set]:
    """Return (nodes, subgraph_ids) for any of the three formats."""
    subgraph_ids: set = set()
    nodes: list[Node] = []
    if isinstance(data, dict) and isinstance(data.get("nodes"), list):
        for n in _ui_nodes(data, subgraph_ids):
            props = n.get("properties") or {}
            wv = n.get("widgets_values")
            nodes.append(Node(
                id=str(n.get("id")), type=str(n.get("type") or ""),
                cnr_id=props.get("cnr_id"), aux_id=props.get("aux_id"),
                ver=None if props.get("ver") is None else str(props["ver"]),
                values=list(_flatten(wv)) if wv is not None else [],
                models_prop=[m for m in props.get("models") or [] if isinstance(m, dict) and m.get("name")],
            ))
    elif isinstance(data, dict):
        for nid, n in data.items():
            if isinstance(n, dict) and "class_type" in n:
                inputs = n.get("inputs") or {}
                nodes.append(Node(id=str(nid), type=str(n["class_type"]),
                                  values=[s for s in _flatten(list(inputs.values()))]))
    else:
        raise ValueError("Not a ComfyUI workflow: expected a JSON object")
    if not nodes:
        raise ValueError("No nodes found in workflow")
    # a node whose type is a subgraph id is a subgraph instance, not a real node
    for n in nodes:
        if UUID_RE.match(n.type):
            subgraph_ids.add(n.type)
    return nodes, subgraph_ids


def _norm(name: str) -> str:
    return name.replace("\\", "/")


def safe_rel(s: str) -> str | None:
    """Normalised relative path, or None if it could escape its folder (.., absolute, drive letter, NUL)."""
    s = s.replace("\\", "/").strip()
    if not s or s.startswith("/") or ":" in s or "\x00" in s:
        return None
    parts = [p for p in s.split("/") if p not in ("", ".")]
    if not parts or ".." in parts:
        return None
    return "/".join(parts)


def resolve_dir(directory, loader_folder):
    """properties.models[].directory -> (folder, source, invalid). Strips a leading models/ and slashes;
    an unknown folder name loses against the loader table."""
    r = safe_rel(str(directory))
    if r is None:
        return None, "unknown", "unsafe folder " + repr(str(directory))
    parts = r.split("/")
    if parts[0] == "models":
        parts = parts[1:]
    if not parts:
        return (loader_folder, "loader", None) if loader_folder else (None, "unknown", None)
    if parts[0] not in FOLDERS and loader_folder:
        return loader_folder, "loader", None
    return "/".join(parts), "properties", None


def extract_models(nodes: list[Node], local_folder_lookup=None) -> list[ModelRef]:
    """De-duplicated model references.

    Folder precedence: properties.models[].directory > loader table > local lookup > unknown.
    `local_folder_lookup(name) -> folder|None` finds where the file lives in the local install.
    """
    found: dict[tuple, ModelRef] = {}

    def add(name, folder, src, url, ntype, invalid=None):
        name = _norm(name)
        if invalid is None and safe_rel(name) is None:
            invalid = "unsafe model name"
        elif invalid is None:
            name = safe_rel(name)
        key = (name, folder)
        if folder is None:  # fold into an existing entry of the same name that has a folder
            for (n2, f2), r in found.items():
                if n2 == name and f2 is not None:
                    key = (n2, f2)
                    break
        r = found.get(key)
        if r is None:
            r = found[key] = ModelRef(name=name, folder=folder, folder_source=src, url=url, invalid=invalid)
        if url and not r.url:
            r.url = url
        if ntype not in r.nodes:
            r.nodes.append(ntype)

    for n in nodes:
        props = {_norm(m["name"]): m for m in n.models_prop}
        used = set()
        for v in n.values:
            if not is_model_name(v):
                continue
            nv = _norm(v)
            p = props.get(nv) or props.get(nv.rsplit("/", 1)[-1])
            if p:
                used.add(_norm(p["name"]))
            if p and p.get("directory"):
                f, src, bad = resolve_dir(p["directory"], LOADER_FOLDERS.get(n.type))
                add(v, f, src, p.get("url"), n.type, bad)
            elif n.type in LOADER_FOLDERS:
                add(v, LOADER_FOLDERS[n.type], "loader", p.get("url") if p else None, n.type)
            else:
                add(v, None, "unknown", p.get("url") if p else None, n.type)
        for pn, p in props.items():  # declared but not (visibly) used in a widget
            if pn not in used and is_model_name(pn):
                if p.get("directory"):
                    f, src, bad = resolve_dir(p["directory"], LOADER_FOLDERS.get(n.type))
                else:
                    f = LOADER_FOLDERS.get(n.type)
                    src, bad = ("loader" if f else "unknown"), None
                add(pn, f, src, p.get("url"), n.type, bad)
    out = list(found.values())
    for r in out:
        if r.folder is None and local_folder_lookup and not r.invalid:
            f = local_folder_lookup(r.name)
            if f:
                r.folder, r.folder_source = f, "local"
    return out
