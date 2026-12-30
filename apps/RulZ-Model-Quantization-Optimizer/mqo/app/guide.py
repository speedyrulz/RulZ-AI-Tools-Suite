"""The guided New job: the ``/api/guide/*`` routes of :mod:`mqo.app.server`.

The page never sends a whole job. It says which file it is editing (``origin``) and what to change (``changes``),
and this module applies the changes to the object it parsed itself, so a setting the page does not know about, and
a number JavaScript cannot hold, stay as they are. An existing file is replaced only after a backup of it was made
(``<data>/job-backups``); an example and anything else that must not change is saved as a new file instead.

Like the rest of the app it needs no torch: what the engine checks in modules that do import it is repeated here
(:func:`_check_sensitivity`, :func:`_check_references`, :func:`_check_floor`, :func:`_input_file_specs`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from .. import blocks as blocks_mod
from .. import compare, comfy_env, depth, sensitivity, upload, width_layers
from ..workflow import (LOADER_KEYS, _LOADER_CLASS, _REMOTE_PREFIXES, _is_link, find_model_loader, natural_key,
                        patch_workflow,
                        tidy_sources)
from . import jobs as jobs_mod
from .jobs import PROJECT, Conflict

JOB_LIMIT = 16 << 20  # the largest job, workflow or depth.json read here
SAFE_INT = 2 ** 53 - 1  # the largest integer JavaScript holds exactly
LOW_DISK_BYTES = 5 * 10 ** 9
OPENED_KEPT = 20  # opened versions of job files remembered, for saving a copy after the file changed
BACKUPS_KEPT = 5  # the newest ones; the first backup of a file is kept as well
ACCOUNT_KEPT_S = 15  # how long one look at the vast.ai account serves the checks of a page that is being typed in
ACTIONS = ("run", "depth", "verify", "calibrate", "measure")
_WHOLE_ONLY = ("compare", "build", "input_files")  # top-level keys a change never creates on the way
_MODEL_EXT = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft")
_FOLDER_ALIASES = {"text_encoders": ("text_encoders", "clip"), "diffusion_models": ("diffusion_models", "unet"),
                   "clip": ("text_encoders", "clip"), "unet": ("diffusion_models", "unet")}
_DTYPES = {"F32": "fp32", "F16": "fp16", "F64": "fp64", "BF16": "bf16"}

PROBE_SCRIPT = """
import ctypes, json, os, sys
lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
def ok(code):
    if code:
        sys.exit("the CUDA driver reported error %d" % code)
ok(lib.cuInit(0))
count = ctypes.c_int()
ok(lib.cuDeviceGetCount(ctypes.byref(count)))
out = []
for i in range(count.value):
    dev, name, mem = ctypes.c_int(), ctypes.create_string_buffer(256), ctypes.c_size_t()
    ok(lib.cuDeviceGet(ctypes.byref(dev), i))
    ok(lib.cuDeviceGetName(name, 256, dev))
    ok(lib.cuDeviceTotalMem_v2(ctypes.byref(mem), dev))
    out.append({"index": i, "name": name.value.decode("utf-8", "replace"), "vram_gb": round(mem.value / 2 ** 30, 1)})
print(json.dumps(out))
"""


def run_gpu_probe() -> tuple[list[dict], str | None]:
    """``(cards, error)``, asked of the CUDA driver in a child process: no torch and no CUDA context. The order is the
    one a job sees, so ``CUDA_VISIBLE_DEVICES`` is left out and everything else is inherited."""
    env = {k: v for k, v in os.environ.items() if k.upper() != "CUDA_VISIBLE_DEVICES"}
    python = sys.executable
    if python.lower().endswith("pythonw.exe"):
        python = python[:-5] + ".exe"
    kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    try:
        r = subprocess.run([python, "-I", "-c", PROBE_SCRIPT], capture_output=True, encoding="utf-8",
                           errors="replace", env=env, stdin=subprocess.DEVNULL, timeout=10, **kwargs)
        if r.returncode != 0:
            return [], (r.stderr.strip().splitlines() or ["the graphics cards could not be listed"])[-1]
        return json.loads(r.stdout), None
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        return [], f"the graphics cards could not be listed: {e}"


def _vast_key() -> bool:
    from ..config import secret_sources

    return bool(secret_sources()["VAST_API_KEY"][0])


def instance_refusal(inst: dict, claimed) -> str | None:
    """Why a job cannot run on this instance of the account as the user's own machine, or ``None``."""
    if str(inst.get("label") or "").startswith("mqo-"):
        return "this program rented it for a job (its label starts with mqo-)"
    if inst.get("id") in claimed:
        return "a job here is using it"
    if inst.get("actual_status") != "running":
        return "it is not running"
    return None


def formats() -> list[str]:
    """The quantized formats the engine on this disk knows."""
    extra = ["w6a8"] if getattr(width_layers, "W6A8", None) == "w6a8" else []
    return ["int8_convrot", *extra, width_layers.NVFP4]


def levels() -> dict:
    """The Quick, Standard and Thorough changes of a run and of the block test. Single keys, never whole blocks."""
    def lists(*pairs):
        return [{"path": list(p.split(".")), "value": v} for p, v in pairs]

    def run(seeds, sens, verify_seeds, iters):
        steps = [] if sens is None else [("measure.sensitivity.steps", sens[0]), ("measure.sensitivity.runs", sens[1])]
        return lists(("calibration.seeds", seeds), ("measure.sensitivity.enabled", sens is not None), *steps,
                     ("verify.seeds", verify_seeds), ("measure.bench_iters", iters))

    def block_test(steps, runs, set_runs, seeds):
        return lists(("depth.steps", steps), ("depth.runs", runs), ("depth.set_runs", set_runs),
                     ("calibration.seeds", seeds))

    return {
        "run": {"quick": run([1], None, [11], 10), "standard": run([1, 2], (4, 1), [11, 12, 13], 20),
                "thorough": run([1, 2, 3, 4], (8, 2), [11, 12, 13, 14, 15], 20)},
        "depth": {"quick": block_test(2, 1, 1, [1, 2]), "standard": block_test(4, 1, 1, [1, 2]),
                  "thorough": block_test(8, 2, 2, [1, 2, 3, 4])},
    }


# --- small helpers -----------------------------------------------------------------------------------------------

def _obj(value) -> dict:
    return value if isinstance(value, dict) else {}


def _items(value) -> list:
    return value if isinstance(value, list) else []


def _local(path) -> Path | None:
    """The path, or ``None`` for one that must not be touched (a network or device path, or not a full one)."""
    from .server import _local_path  # not at the top: the server imports this module

    try:
        return _local_path(str(path))
    except ValueError:
        return None


def _is_network(path) -> bool:
    return str(path)[:2] in ("\\\\", "//", "\\/", "/\\")


def _resolved(path: Path) -> Path:
    """``path.resolve()``, unless that leads to the network (a mapped drive does on Windows)."""
    r = path.resolve()
    return path if _is_network(r) else r


def _same_file(a, b) -> bool:
    if os.path.normcase(str(a)) == os.path.normcase(str(b)):
        return True
    if _is_network(a) or _is_network(b):
        return False
    try:
        return os.path.samefile(a, b)
    except (OSError, ValueError):
        return False


def _inside(path: Path, folder: Path) -> bool:
    return path == folder or folder in path.parents


def same(a, b) -> bool:
    """Equal type and value all the way down: 8.0 is not 8 and True is not 1."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


def bigints(value, path=()) -> list[dict]:
    """Every integer beyond what JavaScript holds, with its digits as text."""
    if isinstance(value, dict):
        return [x for k, v in value.items() for x in bigints(v, (*path, k))]
    if isinstance(value, list):
        return [x for i, v in enumerate(value) for x in bigints(v, (*path, i))]
    if type(value) is int and abs(value) > SAFE_INT:
        return [{"path": list(path), "text": str(value)}]
    return []


def _no_constants(name):
    raise ValueError(f"it contains {name}, which is not valid JSON")


def _parse(raw: bytes):
    return json.loads(raw.decode("utf-8-sig"), parse_constant=_no_constants)


def _read_bytes(path: Path) -> bytes:
    if not path.is_file():
        raise ValueError(f"no such file: {path}")
    if path.stat().st_size > JOB_LIMIT:
        raise ValueError(f"{path.name} is too large to be a job file")
    return path.read_bytes()


def _read_job(raw: bytes, path: Path) -> dict:
    try:
        job = _parse(raw)
    except (ValueError, RecursionError) as e:
        raise ValueError(f"{path.name} cannot be read as a job file: {e}") from None
    if not isinstance(job, dict) or job.get("kind") != "job":
        raise ValueError(f"{path.name} is not a job file")
    return job


# --- changes -----------------------------------------------------------------------------------------------------

def _finite(value) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("a value is not a usable number")
    for v in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
        _finite(v)


def apply_changes(job: dict, changes) -> dict:
    """A copy of ``job`` with the changes made, in order. ``ValueError`` for a change that cannot be made."""
    if not isinstance(changes, list):
        raise ValueError("changes must be a list")
    out = copy.deepcopy(job)
    for change in changes:
        path = change.get("path") if isinstance(change, dict) else None
        if not isinstance(path, list) or not path or not all(type(p) in (str, int) for p in path):
            raise ValueError("a change needs a path of names and positions")
        kinds = [k for k in ("value", "int", "remove") if k in change]
        if len(kinds) != 1:
            raise ValueError("a change needs exactly one of value, int and remove")
        where = ".".join(map(str, path))
        kind = kinds[0]
        if kind == "value":
            _finite(change["value"])
            value = copy.deepcopy(change["value"])
        elif kind == "int":
            text = change["int"]
            if not isinstance(text, str) or not re.fullmatch(r"-?[0-9]{1,100}", text):
                raise ValueError(f"{where}: not a whole number")
            value = int(text)
        elif change["remove"] is not True:
            raise ValueError(f"{where}: remove must be true")
        node = out
        for depth_at, part in enumerate(path):
            last = depth_at == len(path) - 1
            if isinstance(node, dict) and isinstance(part, str):
                if last:
                    if kind == "remove":
                        node.pop(part, None)
                    else:
                        node[part] = value
                    break
                if node.get(part) is None:
                    if kind == "remove":
                        break
                    if depth_at == 0 and part in _WHOLE_ONLY:
                        raise ValueError(f"{where}: {part} can only be set as a whole")
                    node[part] = {}
                node = node[part]
            elif isinstance(node, list) and type(part) is int:
                if not 0 <= part <= len(node) or (part == len(node) and (kind == "remove" or not last)):
                    raise ValueError(f"{where}: there is no item {part}")
                if last:
                    if kind == "remove":
                        del node[part]
                    elif part == len(node):
                        node.append(value)
                    else:
                        node[part] = value
                    break
                if node[part] is None:
                    if kind == "remove":
                        break
                    node[part] = {}
                node = node[part]
            else:
                raise ValueError(f"{where}: the job has no such setting")
    if out.get("kind") != "job":
        raise ValueError("a change may not turn the job into something else")
    return out


def _rebase(value, base: Path, *, home: bool):
    """A relative path of the old file as a full one. ``home``: a leading ``~`` means the home folder, so it stays."""
    if (not isinstance(value, str) or value in ("", "local") or value.startswith(_REMOTE_PREFIXES)
            or (home and value.startswith("~"))):
        return value
    p = Path(value)
    if p.is_absolute() or _is_network(value):
        return value
    return (base / p).resolve().as_posix()


def rebase_job(job: dict, base: Path) -> None:
    """Make the job's relative paths full ones, the way the engine resolves them against ``base`` (in place)."""
    def fix(obj, key, *, home):
        if isinstance(obj, dict) and key in obj:
            obj[key] = _rebase(obj[key], base, home=home)

    fix(job.get("model"), "source", home=True)
    for items in (job.get("extra_files"), _obj(job.get("compare")).get("models"), job.get("input_files")):
        for item in _items(items):
            fix(item, "source", home=True)
    fix(job, "workflow", home=False)
    fix(job, "recipe", home=False)
    fix(job.get("output"), "build_dir", home=False)
    fix(job.get("output"), "model_dir", home=True)


def safe_name(name) -> str:
    """``name`` as a file name."""
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "-", name if isinstance(name, str) else "")
    text = text.encode("utf-8", "replace").decode("utf-8")[:80].strip(" .")
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?", text):
        text = "job-" + text
    return text or "job"


def serialize(job: dict) -> bytes:
    data = (json.dumps(job, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if not same(json.loads(data), job):
        raise ValueError("the job cannot be written without changing it, so nothing was saved")
    return data


def _write_new(path: Path, data: bytes) -> None:
    with open(path, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


# --- the workflow ------------------------------------------------------------------------------------------------

def _comfy_root(job: dict) -> Path | None:
    value = _obj(job.get("local")).get("comfy_root")
    root = Path(value).expanduser() if isinstance(value, str) and value else comfy_env.default_root()
    if _is_network(root):
        return None
    return _local(root if root.is_absolute() else PROJECT / root)


def _in_comfy(job: dict, folder: str, name: str) -> Path | None:
    """The file ``name`` in the ComfyUI models folder ``folder``, or ``None``."""
    root = _comfy_root(job)
    if root is None or not folder or not name:
        return None
    for f in _FOLDER_ALIASES.get(folder, (folder,)):
        p = _local(root / "models" / f / name.replace("\\", "/"))
        if p is not None and p.is_file():
            return p
    return None


def _input_path(source: str, base: Path) -> Path | None:
    """A file source of the job as :func:`mqo.pipeline._local_input` finds it; ``None`` for a network one."""
    if _is_network(source):
        return None
    p = Path(source).expanduser()
    return _local(p if p.is_absolute() else base / p)


def _folder_of(class_type: str, key: str) -> str:
    cls = class_type.lower()
    if key.startswith("clip_name"):
        return "clip_vision" if "clipvision" in cls else "text_encoders"
    if key == "model_name":
        if "latentupscale" in cls:
            return "latent_upscale_models"
        return "upscale_models" if "upscale" in cls else "diffusion_models"
    for start, folder in (("unet_name", "diffusion_models"), ("diffusion_model_name", "diffusion_models"),
                          ("ckpt_name", "checkpoints"), ("vae_name", "vae"), ("lora_name", "loras"),
                          ("control_net_name", "controlnet"), ("style_model_name", "style_models"),
                          ("gligen_name", "gligen"), ("hypernetwork_name", "hypernetworks"),
                          ("audio_encoder_name", "audio_encoders")):
        if key.startswith(start):
            return folder
    return "model_patches" if "modelpatch" in cls and key == "name" else ""


def analyze_workflow(path: Path | None, job: dict, base: Path) -> dict:
    """What ``/api/guide/workflow`` answers about the workflow at ``path`` for this job."""
    out = {"ok": False, "path": "" if path is None else str(path), "message": "", "code": None, "loader": None,
           "loaders": [], "files": [], "inputs": [], "prompts": [], "steps": None, "video": False, "audio": False}

    def fail(code, message):
        out.update(code=code, message=message)
        return out

    if path is None or not path.is_file():
        return fail("missing", "The workflow file was not found. Choose the workflow file again.")
    try:
        wf = _parse(_read_bytes(path))
    except (ValueError, OSError, RecursionError):
        return fail("not_workflow", "This file is not a ComfyUI workflow.")
    if isinstance(wf, dict) and isinstance(wf.get("nodes"), list):
        return fail("editor", "This is the editor's own format. In ComfyUI use Workflow > Export (API) and choose "
                              "that file.")
    if not isinstance(wf, dict) or not wf or not all(
            isinstance(n, dict) and isinstance(n.get("class_type"), str) and isinstance(n.get("inputs", {}), dict)
            for n in wf.values()):
        return fail("not_workflow", "This file is not a ComfyUI workflow.")

    def entry(nid, key):
        cls, name = wf[nid]["class_type"], wf[nid]["inputs"][key]
        found = _in_comfy(job, _folder_of(cls, key), name)
        return {"node": nid, "class_type": cls, "input": key, "file": name,
                "local_path": None if found is None else str(found)}

    order = sorted(wf, key=natural_key)
    strings = [(nid, key) for nid in order for key in LOADER_KEYS if isinstance(wf[nid].get("inputs", {}).get(key), str)]
    named = [(nid, key) for nid, key in strings if _LOADER_CLASS.search(wf[nid]["class_type"])]
    out["loaders"] = [entry(nid, key) for nid, key in named or strings]
    try:
        nid, key = find_model_loader(wf, job.get("model_node"))
        out["loader"] = entry(nid, key)
    except (ValueError, AttributeError, TypeError):
        nid = key = None

    for n in order:
        cls, ins = wf[n]["class_type"], wf[n].get("inputs", {})
        low = cls.lower()
        out["video"] = out["video"] or bool(re.search("video|webm|webp|animat", low))
        out["audio"] = out["audio"] or "audio" in low
        for k, v in ins.items():
            if k == "steps" and type(v) is int and out["steps"] is None:
                out["steps"] = v
            if not isinstance(v, str) or (n == nid and k == key):
                continue
            if low.startswith("load") and k in ("image", "audio", "video", "file"):
                found = _workflow_input(job, base, v)
                out["inputs"].append({"node": n, "name": v, "local_path": None if found is None else str(found)})
            elif v.lower().endswith(_MODEL_EXT):
                folder = _folder_of(cls, k)
                found = _in_comfy(job, folder, v)
                out["files"].append({"node": n, "comfy_folder": folder, "name": v,
                                     "local_path": None if found is None else str(found),
                                     "bytes": None if found is None else found.stat().st_size,
                                     "subfolder": "/" in v or "\\" in v})
    try:
        _, info = patch_workflow(wf, prompt="\0mqo")
        texts = [wf[n]["inputs"].get(k) for n, k in info["text_inputs"]]
        out["prompts"] = list(dict.fromkeys(t for t in texts if isinstance(t, str) and t.strip() and not _is_link(t)))
    except (ValueError, AttributeError, TypeError):
        pass
    if nid is None:
        return fail("no_loader", "No node that loads the diffusion model was found. Choose a workflow that uses a "
                                 "model loader, such as Load Diffusion Model.")
    out["ok"] = True
    return out


def _workflow_input(job: dict, base: Path, name: str) -> Path | None:
    """The file behind a workflow's input image: from the job's ``input_files``, else ComfyUI's input folder."""
    for item in _items(job.get("input_files")):
        if isinstance(item, dict) and item.get("name") == name and isinstance(item.get("source"), str):
            p = _input_path(item["source"], base)
            return p if p is not None and p.is_file() else None
    root = _comfy_root(job)
    p = None if root is None else _local(root / "input" / name)
    return p if p is not None and p.is_file() else None


# --- the model ---------------------------------------------------------------------------------------------------

def _civitai_version(source: str) -> str | None:
    """The same rule as ``mqo.sources._version`` (not imported: it needs ``requests``)."""
    if source.startswith("civitai:"):
        version = source[8:]
    else:
        parsed = urllib.parse.urlparse(source)
        if parsed.scheme != "https" or parsed.hostname not in ("civitai.com", "www.civitai.com"):
            return None
        match = re.fullmatch(r"/api/download/models/(\d+)/?", parsed.path)
        if match:
            version = match.group(1)
        elif re.fullmatch(r"/models/\d+(/[^/]*)?/?", parsed.path):
            version = urllib.parse.parse_qs(parsed.query).get("modelVersionId", [""])[0]
        else:
            raise ValueError("this Civitai address is not one of a model version")
    if not version.isdecimal():
        raise ValueError("the Civitai address needs a model version number (modelVersionId=...)")
    return version


def _remote_name(source: str) -> str | None:
    """For a download source, the file name it will have ("" when only the server knows it); ``None`` for a file
    on this PC. ``ValueError`` for a download source the engine would refuse."""
    if _civitai_version(source) is not None:
        return ""
    if source.startswith("hf-bucket:"):
        parts = source[10:].split("/", 2)
        if (len(parts) != 3 or not all(parts) or any(c in source for c in "\\\0?#")
                or any(p in (".", "..") for p in parts[2].split("/") + parts[:2])):
            raise ValueError("a bucket source looks like hf-bucket:owner/bucket/path/file.safetensors")
        return parts[2].rsplit("/", 1)[-1]
    if source.startswith("hf:"):
        parts = source[3:].split("/", 2)
        repo, sep, rev = parts[1].partition("@") if len(parts) == 3 else ("", "", "")
        if (len(parts) != 3 or not all(parts) or not repo or (sep and not rev)
                or any(p in ("", ".", "..") for p in parts[2].split("/"))):
            raise ValueError("a Hugging Face source looks like hf:owner/repo/path/file.safetensors")
        return parts[2].rsplit("/", 1)[-1]
    return None


def pasted_source(text: str) -> str:
    """A pasted huggingface.co file page or civitai.com model address in the engine's form; anything else unchanged."""
    text = text.strip().strip('"').strip()
    url = urllib.parse.urlsplit(text) if text.lower().startswith(("http://", "https://")) else None
    if url is None:
        return text
    host = (url.hostname or "").lower()
    if host in ("huggingface.co", "www.huggingface.co"):
        parts = [urllib.parse.unquote(p) for p in url.path.strip("/").split("/")]
        if len(parts) < 5 or parts[2] not in ("blob", "resolve") or parts[0] in ("datasets", "spaces", "buckets"):
            raise ValueError("paste the address of the model file's own page on Hugging Face")
        rev = parts[3]
        if "/" in rev or "@" in rev:
            raise ValueError("this branch name cannot be used; download the file and choose it here")
        return f"hf:{parts[0]}/{parts[1]}{'' if rev == 'main' else '@' + rev}/{'/'.join(parts[4:])}"
    if host in ("civitai.com", "www.civitai.com"):
        return "civitai:" + _civitai_version(urllib.parse.urlunsplit(url._replace(scheme="https")))
    raise ValueError("only Hugging Face and Civitai addresses work; otherwise download the file and choose it here")


def model_facts(path: Path) -> dict:
    """What the header of a model file says; nothing else of it is read."""
    infos, meta, _ = blocks_mod._read(path)
    sizes: dict[str, int] = {}
    for info in infos.values():
        sizes[info["dtype"]] = sizes.get(info["dtype"], 0) + info["nbytes"]
    top = max(sizes, key=sizes.get) if sizes else None
    stacks, why = [], None
    try:
        stacks = [{"name": s["name"], "count": s["count"]} for s in blocks_mod.find_stacks(infos)]
        why = blocks_mod.cannot_prune(infos, meta) if stacks else "no stack of numbered blocks was found in this model"
    except ValueError as e:
        why = str(e)
    pruned = None
    try:
        block_map = blocks_mod.read_block_map(path)
        if block_map:
            pruned = {name: {"original": v["original"], "kept": len(v["kept"])} for name, v in block_map.items()}
    except ValueError:
        pass
    return {"dtype": _DTYPES.get(top, top.lower() if top else None), "stacks": stacks, "can_prune": why is None,
            "why_not": why, "pruned": pruned,
            "quantized": "_quantization_metadata" in meta or any(k.endswith(".comfy_quant") for k in infos)}


# --- what the engine checks, without torch -----------------------------------------------------------------------

def _check_sensitivity(job: dict) -> None:
    """:func:`mqo.sensitivity.validate_config`, whose list of formats comes from a module that imports torch."""
    raw = (job.get("measure") or {}).get("sensitivity")
    if raw is None or raw is False:
        return
    if not isinstance(raw, dict):
        raise ValueError(f"measure.sensitivity must be an object, got {raw!r}")
    unknown = sorted(k for k in raw if k not in sensitivity._KEYS)
    if unknown:
        raise ValueError(f"measure.sensitivity has unknown key(s) {unknown}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"measure.sensitivity.enabled must be true or false, got {enabled!r}")
    if not enabled:
        return
    if raw.get("granularity", "group") not in sensitivity.GRANULARITIES:
        raise ValueError(f"measure.sensitivity.granularity must be one of {list(sensitivity.GRANULARITIES)}")
    total, n_runs = sensitivity._calibration_shape(job)
    if total < 1:
        raise ValueError("calibration.steps must be at least 1 for the model-output test")
    sensitivity._int_in(raw.get("steps", min(sensitivity.DEFAULT_STEPS, total)), 1, total, "steps")
    sensitivity._int_in(raw.get("runs", sensitivity.DEFAULT_RUNS), 1, n_runs, "runs")


def _check_references(job: dict) -> None:
    """:func:`mqo.pipeline.reference_formats`."""
    raw = (job.get("verify") or {}).get("references")
    if raw is None:
        return
    if not isinstance(raw, list) or any(f not in ("int8_convrot", "nvfp4") for f in raw):
        raise ValueError(f"verify.references must be a list of int8_convrot and nvfp4, got {raw!r}")


def _check_floor(job: dict) -> None:
    """:func:`mqo.verify.validate_floor`."""
    ver = job.get("verify") or {}
    on = ver.get("seed_floor")
    if on is None or on is False:
        return
    if on is not True:
        raise ValueError("verify.seed_floor must be true or false")
    offset = ver.get("floor_seed_offset", 1000)
    if type(offset) is not int or offset == 0:
        raise ValueError(f"verify.floor_seed_offset must be a non-zero integer, not {offset!r}")
    seeds = list(ver.get("seeds") or [11, 12, 13])
    if not all(type(x) is int for x in seeds):
        raise ValueError("verify.seeds must be integers when verify.seed_floor is on")
    clash = sorted({x for x in seeds if x + offset in seeds})
    if clash:
        raise ValueError(f"the second seed of verify seed(s) {clash} is also a verify seed")


def _input_file_specs(job: dict) -> list[tuple[str, str]]:
    """:func:`mqo.sources.input_file_specs`."""
    raw = job.get("input_files")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("input_files must be a list of {source, name}")
    out, seen = [], set()
    for item in raw:
        source, name = _obj(item).get("source"), _obj(item).get("name")
        if not isinstance(source, str) or not source.strip() or source == "local":
            raise ValueError("each input file needs a source (a file or a Hugging Face address)")
        if not _plain(name):
            raise ValueError("an input file name must be a plain file name")
        if name.casefold() in seen:
            raise ValueError("two input files have the name " + name)
        seen.add(name.casefold())
        out.append((source, name))
    return out


def _plain(name) -> bool:
    return (isinstance(name, str) and name not in ("", ".", "..") and not any(c in name for c in "/\\\0")
            and not any(ord(c) < 32 for c in name) and Path(name).name == name)


# --- ready to start? ---------------------------------------------------------------------------------------------

SAY_UPLOAD_BYTES = 50_000_000  # a smaller upload is over in seconds


def _size_text(size: int) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{max(1, round(size / 1e6))} MB"


def _time_text(hours: float) -> str:
    return f"about {hours:.1f} hours" if hours >= 1.5 else f"about {max(1, round(hours * 60))} minutes"


class _Check:
    """The problems of one job, as it would run from ``base`` (the folder of the file it is saved to)."""

    def __init__(self, job: dict, action: str, base: Path, gpus, account=None, claimed=frozenset()):
        self.job, self.action, self.base, self.gpus = tidy_sources(job), action, base, gpus  # as the engine reads it
        self.account, self.claimed = account, claimed  # the vast.ai instances, and those a job here is using
        self.problems: list[dict] = []
        self.compare = job.get("compare") is not None
        self.vast = job.get("target") == "vast" and action == "run"  # rents a machine
        self.own = job.get("target") == "instance" and action == "run"  # runs on a machine the user rents
        self.remote = self.vast or self.own  # the files are uploaded; everything else runs on this PC

    def block(self, step, text):
        self.problems.append({"step": step, "level": "block", "text": text})

    def warn(self, step, text):
        self.problems.append({"step": step, "level": "warn", "text": text})

    def engine(self, step, lead, check) -> bool:
        """Run one of the engine's own checks; a failure becomes a problem with ``lead`` in front."""
        try:
            check()
            return True
        except Exception as e:  # noqa: BLE001 - a job may hold any kind of value
            self.block(step, f"{lead} ({e})")
            return False

    def source(self, step, what, source, *, name=None, folder=None):
        """One file the job names: there on this PC, or a download address the engine takes."""
        if not isinstance(source, str) or not source:
            return self.block(step, f"{what}: say where the file comes from.")
        if source == "local":
            if self.remote and not _obj(self.job.get("local")).get("comfy_root"):
                return self.block(step, f"{what}: the ComfyUI folder is needed to upload this file.")
            if not isinstance(name, str) or not name:
                return self.block(step, f"{what}: the file name is missing.")
            if _in_comfy(self.job, folder, name) is None:
                self.block(step, f"{what}: {name} is not in ComfyUI's {folder} folder.")
            return None
        try:
            remote = _remote_name(source)
        except ValueError as e:
            return self.block(step, f"{what}: this download address cannot be used ({e}).")
        if remote is not None:
            return None
        if source.startswith(("http://", "https://")):
            return self.block(step, f"{what}: only Hugging Face and Civitai addresses can be downloaded.")
        if _is_network(source):
            return self.warn(step, f"{what} is on a network location, so it was not checked.")
        path = _input_path(source, self.base)
        if path is None or not path.is_file():
            self.block(step, f"{what} was not found: {source}")
        return None

    def run(self) -> list[dict]:
        job = self.job
        for key in ("model", "calibration", "measure", "verify", "output", "local", "vast", "compare", "depth"):
            if job.get(key) not in (None, False) and not isinstance(job[key], dict):
                self.block("review", f"The job file is damaged: {key!r} should be a group of settings.")
                return self.problems
        for key in ("extra_files", "input_files"):
            if job.get(key) is not None and not (isinstance(job[key], list) and all(isinstance(x, dict) for x in job[key])):
                self.block("review", f"The job file is damaged: {key!r} should be a list of files.")
                return self.problems
        if not str(job.get("name") or "").strip():
            self.warn("goal", "The job has no name.")
        if self.compare:
            self.check_compare()
        else:
            self.check_model()
        self.check_workflow()
        self.check_files()
        if not self.compare:
            self.check_scenes()
        self.check_settings()
        self.check_where()
        return self.problems

    def check_compare(self):
        if self.action != "run":
            self.block("review", "A comparison job can only be run.")
        try:
            plan = compare.validate_compare(self.job)
        except Exception as e:  # noqa: BLE001
            return self.block("review", f"The comparison settings are not valid ({e}).")
        for m in plan["models"]:
            if self.remote and not m["source"].startswith(("hf:", "hf-bucket:")):
                self.block("model", f"Model {m['label']}: vast.ai comparisons take only Hugging Face sources.")
            else:
                self.source("model", f"Model {m['label']}", m["source"], name=m["name"], folder="diffusion_models")
        return None

    def check_model(self):
        model = _obj(self.job.get("model"))
        source = model.get("source")
        if not isinstance(source, str) or not source:
            return self.block("model", "Choose the model.")
        self.source("model", "The model", source, name=model.get("name"), folder="diffusion_models")
        return None

    def model_file(self) -> Path | None:
        source = _obj(self.job.get("model")).get("source")
        if (not isinstance(source, str) or not source or source == "local" or source.startswith(_REMOTE_PREFIXES)):
            return None
        path = _input_path(source, self.base)
        return path if path is not None and path.is_file() else None

    def workflow_path(self) -> Path | None:
        value = self.job.get("workflow")
        if not isinstance(value, str) or not value or _is_network(value):
            return None
        return _local(self.base / value)

    def check_workflow(self):
        value = self.job.get("workflow")
        if not isinstance(value, str) or not value:
            return self.block("workflow", "Choose the workflow.")
        if _is_network(value):
            return self.warn("workflow", "The workflow is on a network location, so it was not checked.")
        found = analyze_workflow(self.workflow_path(), self.job, self.base)
        if not found["ok"]:
            return self.block("workflow", found["message"])
        wf = _parse(_read_bytes(Path(found["path"])))
        node = self.job.get("model_node")
        try:
            if self.compare:
                plan = compare.validate_compare(self.job)
                for m in plan["models"]:
                    for scene in plan["scenes"]:
                        patched = compare.apply_scene_set(copy.deepcopy(wf), compare.model_scene(m, scene))
                        patch_workflow(patched, prompt=scene["prompt"], seed=plan["seed"], steps=plan["steps"],
                                       model_name="model.safetensors", model_node=node)
            else:
                cal = _obj(self.job.get("calibration"))
                for prompt in _items(cal.get("prompts")) or ["a photo"]:
                    patch_workflow(wf, prompt=prompt, seed=1, steps=cal.get("steps") or 8,
                                   model_name="model.safetensors", model_node=node)
        except Exception as e:  # noqa: BLE001
            self.block("workflow", f"The job's settings cannot be put into this workflow ({e}).")
        return None

    def check_files(self):
        """The other files the workflow loads, the job's own list of them, and the input images."""
        extras = _items(self.job.get("extra_files"))
        for item in extras:
            folder, name, source = item.get("comfy_folder"), item.get("name"), item.get("source")
            if not _plain(folder):
                self.block("model", "An extra file needs the ComfyUI folder it belongs to.")
                continue
            what = f"The extra file {name or source or ''}".rstrip()
            if self.remote and name is not None and not _plain(name):
                self.block("model", f"{what}: the name must be a plain file name, without folders.")
                continue
            self.source("model", what, source, name=name, folder=folder)
        try:
            specs = _input_file_specs(self.job)
        except ValueError as e:
            self.block("workflow", f"The list of input files is not valid ({e}).")
            specs = []
        for source, name in specs:
            if self.remote and source.startswith(("civitai:", "http://", "https://")):
                self.block("workflow", f"The input file {name}: vast.ai takes a file or a Hugging Face address.")
            else:
                self.source("workflow", f"The input file {name}", source)

        found = analyze_workflow(self.workflow_path(), self.job, self.base)
        for f in found["files"]:
            name = f["name"].replace("\\", "/")
            covered = any(
                (str(e["name"]).replace("\\", "/") if e.get("name")
                 else str(e.get("source") or "").replace("\\", "/").rsplit("/", 1)[-1]) == name
                and (not f["comfy_folder"] or e.get("comfy_folder") in
                     _FOLDER_ALIASES.get(f["comfy_folder"], (f["comfy_folder"],)))
                for e in extras)
            if self.remote and f["subfolder"]:
                self.block("workflow", f"The workflow loads {f['name']} from a subfolder. For vast.ai the file must "
                                       "be named without a folder, both in the workflow and under extra files.")
            elif self.remote and not covered:
                self.block("model", f"The workflow loads {f['name']}. Add it under extra files so vast.ai can get it.")
            elif not self.remote and not covered and f["local_path"] is None:
                self.block("model", f"The workflow loads {f['name']}, which was not found on this PC. "
                                    "Add it under extra files.")
        listed = {name for _, name in specs}
        for item in found["inputs"]:
            if item["name"] in listed:
                continue
            if self.remote or specs:  # with input files of its own the job does not look in ComfyUI's input folder
                self.block("workflow", f"The workflow uses {item['name']}. Add it to the job's input files.")
            elif item["local_path"] is None:
                self.block("workflow", f"The workflow uses {item['name']}, which is not in ComfyUI's input folder. "
                                       "Add it to the job's input files.")

    def check_scenes(self):
        cal = _obj(self.job.get("calibration"))
        prompts, seeds = cal.get("prompts"), cal.get("seeds")
        if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
            self.block("scenes", "Write at least one prompt, and leave none of them empty.")
        if not isinstance(seeds, list) or not seeds or not all(type(s) is int for s in seeds):
            self.block("scenes", "Give at least one seed, as a whole number.")
        for key, what in (("steps", "steps"), ("max_tokens_per_layer", "rows per layer"),
                          ("timestep_samples", "timestep samples")):
            if key in cal and not (type(cal[key]) is int and cal[key] >= 1):
                self.block("scenes", f"The number of {what} must be a whole number of at least 1.")

    def check_settings(self):
        job = self.job
        if not self.compare:
            measure = _obj(job.get("measure"))
            chosen = measure.get("formats")
            if chosen is not None and not any(f in formats() for f in _items(chosen)):
                self.block("review", "Choose at least one number format to measure.")
            self.engine("review", "The model-output test settings do not fit the number of steps and runs.",
                        lambda: _check_sensitivity(job))
        verify = _obj(job.get("verify"))
        verifying = self.action == "verify" or (self.action == "run" and job.get("recipe") and verify.get("enabled"))
        if verifying and "seeds" in verify and not verify["seeds"]:
            self.block("scenes", "Give at least one seed for the comparison pictures.")
        self.engine("review", "The comparison settings are not valid.", lambda: _check_references(job))
        self.engine("review", "The seeds of the comparison pictures are not valid.", lambda: _check_floor(job))
        if job.get("build") is not None:
            try:
                plan = upload.validate_build(job)
                if self.remote and not plan["upload"]:
                    self.block("where", "On vast.ai the built models need an upload bucket: they are not copied back.")
            except Exception as e:  # noqa: BLE001
                self.block("review", f"The build settings are not valid ({e}).")
        recipe = job.get("recipe")
        if recipe and not _is_network(recipe):
            path = _local(self.base / str(recipe))
            if path is None or not path.is_file():
                self.block("review", f"The recipe file was not found: {recipe}")
        if self.action == "depth" and self.engine("review", "The block test settings do not fit the job.",
                                                  lambda: depth.command_config(job)):
            model = self.model_file()
            if model is not None:
                try:
                    why = model_facts(model)["why_not"]
                except (ValueError, OSError) as e:
                    why = str(e)
                if why:
                    self.block("model", f"The block test cannot be used with this model: {why}")

    def check_where(self):
        job = self.job
        output = _obj(job.get("output"))
        if str(output.get("model_dir") or "").startswith("~"):
            self.warn("where", "The model folder starts with ~. Some parts of the program take that as a folder "
                               "name, not as your home folder; a full path is safer.")
        if os.name == "nt":
            for section, key in (("local", "comfy_root"), ("output", "dir"), ("output", "model_dir")):
                value = _obj(job.get(section)).get(key)
                if isinstance(value, str) and value.startswith("/") and not value.startswith("//"):
                    self.block("where", f"{value} is a Linux path, which does not work on Windows.")
        if job.get("target", "local") not in ("local", "vast", "instance"):
            self.block("where", "Choose where the job runs: this PC, vast.ai or your own vast.ai instance.")
        if self.action == "depth" and job.get("target") in ("vast", "instance"):
            self.warn("where", "The block test always runs on this PC, also for a vast.ai job.")
        if self.vast:
            self.check_vast()
        elif self.own:
            self.check_own_instance()
        else:
            self.check_this_pc()

    def uploads(self) -> list[tuple[str, int]]:
        """The files on this PC that a job on another machine needs: ``(name, bytes)``, the model first if it is one."""
        job, found = self.job, []
        items = [] if self.compare else [(_obj(job.get("model")), "diffusion_models")]
        items += [(x, x.get("comfy_folder")) for x in _items(job.get("extra_files"))]
        items += [(x, None) for x in _items(job.get("input_files"))]
        for item, folder in items:
            source, path = item.get("source"), None
            if source == "local" and isinstance(item.get("name"), str) and isinstance(folder, str):
                path = _in_comfy(job, folder, item["name"])
            elif isinstance(source, str) and source and source != "local" and not source.startswith(_REMOTE_PREFIXES):
                path = _input_path(source, self.base)
            try:
                if path is not None and path.is_file():
                    found.append((path.name, path.stat().st_size))
            except OSError:
                pass
        return found

    def check_remote_time(self, price=None):
        """Files to upload while the machine costs money, and whether the job is likely to fit in its limits. ``price``: the
        most an hour costs, when that is known."""
        from ..remote import estimate

        uploads = self.uploads()
        total = sum(size for _, size in uploads)
        upload_h = total * 8 / (estimate.UPLOAD_MBIT_S * 1e6) / 3600
        machine = "The rented machine" if self.vast else "Your instance"
        if total >= SAY_UPLOAD_BYTES:
            names = ", ".join(f"{name} ({_size_text(size)})" for name, size in uploads)
            self.warn("where", f"{'This file is' if len(uploads) == 1 else 'These files are'} on this PC and must be uploaded "
                               f"first: {names}. That is {_size_text(total)} in all, {_time_text(upload_h)} at "
                               f"{estimate.UPLOAD_MBIT_S} Mbit/s (a guess at your upload speed). {machine} costs money "
                               "meanwhile. A model that can be downloaded from Hugging Face or Civitai starts much sooner.")
        vast = _obj(self.job.get("vast"))
        limit, usd = vast.get("max_hours", 4), vast.get("max_total_usd")
        if type(limit) not in (int, float) or not limit > 0:
            return
        said = f"Most hours is {limit:g}"
        if all(type(n) in (int, float) and n > 0 for n in (usd, price)) and usd / price < limit:
            limit = usd / price
            said = f"The most in total, ${usd:g}, is used up in {_time_text(limit)} at ${price:.2f} an hour"
        model = self.model_file()
        if model is None and _obj(self.job.get("model")).get("source") == "local":
            model = _in_comfy(self.job, "diffusion_models", str(_obj(self.job.get("model")).get("name") or ""))
        try:
            size = None
            workflow = self.workflow_path()
            if model is not None and workflow is not None and not estimate._makes_video(workflow):
                size = model.stat().st_size
            hours = estimate._hours(self.job, size)
        except Exception:  # noqa: BLE001 - a job that is not valid; the other checks say why
            return
        if limit < hours + upload_h:
            guess = "" if size else " This is a rough guess that is often too high: the size of the model is not known yet, or it makes video."
            self.warn("where", f"{said}, but the job is expected to need {_time_text(hours)}"
                               f"{f' and the upload {_time_text(upload_h)} more' if total >= SAY_UPLOAD_BYTES else ''}. At the "
                               f"limit it is stopped, finished or not.{guess}")

    def check_vast(self):
        self.check_key_and_limits(("max_dph", "price per hour"), ("max_total_usd", "total cost"), ("max_hours", "hours"))
        self.check_remote_time(_obj(self.job.get("vast")).get("max_dph"))

    def check_own_instance(self):
        """A run on a machine the user rents: its limits stop the job, and the machine must be there and running."""
        self.check_key_and_limits(("max_total_usd", "total cost"), ("max_hours", "hours"))
        wanted = jobs_mod.own_instance_id(self.job)
        instances, error = self.account() if wanted is not None and _vast_key() and self.account is not None else (None, None)
        inst = next((i for i in instances or [] if i.get("id") == wanted), None)
        self.check_remote_time((inst or {}).get("dph_total"))
        if wanted is None:
            return self.block("where", "Choose your vast.ai instance.")
        if not _vast_key() or self.account is None:
            return None
        if instances is None:
            return self.warn("where", f"Your vast.ai account could not be read, so instance {wanted} was not checked "
                                      f"({error}).")
        if inst is None:
            return self.block("where", f"Instance {wanted} is not on your vast.ai account any more. Choose another one.")
        why = instance_refusal(inst, self.claimed)
        if why:
            self.block("where", f"Instance {wanted} cannot be used: {why}. Choose another one, or try again later.")
        return None

    def check_key_and_limits(self, *limits):
        if not _vast_key():
            self.block("where", "No vast.ai key is set. Save it in the launcher under Settings > Keys.")
        vast = _obj(self.job.get("vast"))
        for key, what in limits:
            value = vast.get(key)
            if type(value) not in (int, float) or not value > 0:
                self.block("where", f"Set a limit above zero for the {what}.")
        send = vast.get("send_tokens", True)
        if not isinstance(send, bool):
            self.block("where", "vast.send_tokens must be true or false.")
        elif not send and _obj(self.job.get("build")).get("upload"):
            self.block("where", "The upload of built models needs the Hugging Face token on the vast.ai machine.")

    def check_this_pc(self):
        local = _obj(self.job.get("local"))
        root = _comfy_root(self.job)
        if root is None:
            self.warn("where", "The ComfyUI folder is on a network location, so it was not checked.")
        elif not ((root / "comfy").is_dir() or (root / "main.py").is_file()):
            self.block("where", f"No ComfyUI was found in {root}.")
        cards, error = self.gpus()
        chosen = local.get("cuda_device")
        if error:
            self.warn("where", f"The graphics cards could not be listed ({error}).")
        elif chosen is None and len(cards) > 1:
            self.block("where", "This PC has several graphics cards: choose one.")
        elif chosen is None and cards:
            self.warn("where", "No graphics card is chosen, so the job would run on the processor.")
        elif cards and str(chosen).isdigit() and int(chosen) >= len(cards):
            self.block("where", f"There is no graphics card number {chosen} on this PC.")


def _chosen_dir(changes: list, job: dict) -> str | None:
    """The results folder the changes themselves chose: a full path on this PC, or ``None``."""
    def sets_it(change):
        return change["path"] == ["output", "dir"] or (
            change["path"] == ["output"] and "dir" in _obj(change.get("value")))

    value = _obj(job.get("output")).get("dir")
    if not any(map(sets_it, changes)) or not isinstance(value, str) or not value or _local(value) is None:
        return None
    return value


def _has_files(path: str) -> bool:
    try:
        return any(Path(path).iterdir())
    except OSError:
        return False


# --- the routes --------------------------------------------------------------------------------------------------

class Guide:
    def __init__(self, manager, data: Path):
        self.manager = manager
        self.data = Path(data)
        self._cards: list[dict] | None = None
        self._account: tuple | None = None  # (when, instances or None, why not)
        self._opened: dict[tuple[str, str], bytes] = {}  # the last files the page was given, by path and rev

    # folders and the graphics cards
    def _folder(self, key: str, default: str) -> Path:
        path = Path(self.manager.settings.get(key) or self.data.resolve() / default)
        resolved = _resolved(path)
        for bad in (PROJECT / "examples", self.data / "jobs"):
            if _inside(resolved, bad.resolve()):
                raise ValueError(f"the folder {path} cannot be used: choose another one in the settings")
        return resolved

    def job_dir(self) -> Path:
        return self._folder("job_dir", "job-files")

    def runs_dir(self) -> Path:
        return self._folder("runs_dir", "runs")

    def gpus(self) -> tuple[list[dict], str | None]:
        if self._cards is not None:
            return self._cards, None
        cards, error = run_gpu_probe()
        if error is None:
            self._cards = cards
        return cards, error

    def account_seen(self, instances: list[dict] | None, error: str | None) -> None:
        """What a look at the vast.ai account just answered: its instances, or ``None`` and why."""
        self._account = (time.monotonic(), None if instances is None else [dict(i) for i in instances], error)

    def instances(self) -> tuple[list[dict] | None, str | None]:
        kept = self._account
        if kept is None or time.monotonic() - kept[0] >= ACCOUNT_KEPT_S:
            from . import vastacct  # reading only

            try:
                self.account_seen(vastacct.instances(), None)
            except vastacct.VastAccountError as e:
                self.account_seen(None, str(e))
            kept = self._account
        return kept[1], kept[2]

    @staticmethod
    def free_gb(path: Path) -> float | None:
        if _local(path) is None:
            return None
        for p in (path, *path.parents):
            if p.exists():
                try:
                    return round(shutil.disk_usage(p).free / 1e9, 1)
                except OSError:
                    return None
        return None

    def template(self) -> dict:
        root = comfy_env.default_root().as_posix()
        return {
            "schema": "mqo/1", "kind": "job", "name": "", "target": "local", "model": {"source": ""},
            "workflow": "", "extra_files": [], "model_node": None,
            "calibration": {"prompts": [], "seeds": [1, 2], "steps": 8, "max_tokens_per_layer": 512,
                            "timestep_samples": 4},
            "measure": {"formats": formats(), "benchmark": True, "bench_iters": 20,
                        "sensitivity": {"enabled": True, "granularity": "group", "steps": 4, "runs": 1}},
            "verify": {"enabled": True, "seeds": [11, 12, 13], "lpips": True, "references": ["int8_convrot"],
                       "seed_floor": True},
            "output": {"dir": "", "model_dir": root + "/models/diffusion_models"},
            "local": {"comfy_root": root, "cuda_device": None},
            "vast": {"gpu_names": ["RTX 5090"], "min_vram_gb": 32, "max_dph": 1.2, "max_total_usd": 6,
                     "disk_gb": 150, "image": None, "comfy_repo": "https://github.com/speedyrulz/ComfyUI",
                     "comfy_ref": "master", "max_hours": 4},
        }

    def info(self, body: dict) -> dict:
        cards, error = self.gpus()
        root = comfy_env.default_root()
        runs = self.runs_dir()
        examples = sorted((PROJECT / "examples").glob("*/*workflow*.json"))
        return {
            "gpus": cards, "gpu_error": error, "comfy_root": root.as_posix(),
            "comfy_ok": not _is_network(root) and ((root / "comfy").is_dir() or (root / "main.py").is_file()),
            "formats": formats(), "vast_key": _vast_key(), "job_dir": str(self.job_dir()), "runs_dir": str(runs),
            "runs_free_gb": self.free_gb(runs), "model_dir": root.as_posix() + "/models/diffusion_models",
            "template": self.template(), "levels": levels(),
            "example_workflows": [{"path": str(p.resolve()), "name": f"{p.parent.name}/{p.name}"} for p in examples],
        }

    # which file
    @staticmethod
    def _job_path(path) -> Path:
        p = _local(path)
        if p is None:
            raise ValueError("give the full path of a job file on this PC (not a network path)")
        return _resolved(p)

    def _is_example(self, path: Path) -> bool:
        return any(_same_file(path, ex) for ex in (PROJECT / "examples").glob("*/*"))

    def _is_app_file(self, path: Path) -> bool:
        data = self.data.resolve()
        if not _inside(path, data):
            return False
        return _inside(path, data / "jobs") or not _inside(path, self.job_dir())

    def _in_use(self, path: Path) -> bool:
        with self.manager.lock:
            return any(rec["status"] in jobs_mod.ACTIVE and rec.get("job_file") and _same_file(rec["job_file"], path)
                       for rec in self.manager.jobs.values())

    def _remember(self, path: Path, raw: bytes) -> None:
        key = (str(path), hashlib.sha256(raw).hexdigest())
        with self.manager.lock:
            self._opened.pop(key, None)
            self._opened[key] = raw
            while len(self._opened) > OPENED_KEPT:
                self._opened.pop(next(iter(self._opened)))

    def _as_opened(self, origin: dict, path: Path, raw: bytes) -> bytes | None:
        """The file as the page opened it, which its changes belong to; ``None`` when that is not known any more."""
        rev = origin.get("rev")
        if hashlib.sha256(raw).hexdigest() == rev:
            return raw
        return self._opened.get((str(path), rev)) if isinstance(rev, str) else None

    def open(self, body: dict) -> dict:
        path = self._job_path(body.get("path"))
        raw = _read_bytes(path)
        job = _read_job(raw, path)
        self._remember(path, raw)
        example, app_file = self._is_example(path), self._is_app_file(path)
        why = "example" if example else "in_use" if self._in_use(path) else "app" if app_file else None
        return {
            "origin": {"kind": "file", "path": str(path), "rev": hashlib.sha256(raw).hexdigest()},
            "job": job, "bigints": bigints(job), "in_place": why is None, "why_copy": why,
            "run_dir": str(jobs_mod.run_dir_for(_runnable(job), path)),
            "actions": ["run"] if job.get("compare") is not None else list(ACTIONS),
        }

    def _origin(self, origin) -> tuple[dict, Path | None, bytes | None]:
        """``(job, path, bytes)`` of what the page says it is editing."""
        kind = _obj(origin).get("kind")
        if kind == "new":
            return self.template(), None, None
        if kind != "file":
            raise ValueError("say which job this is about")
        path = self._job_path(origin.get("path"))
        raw = _read_bytes(path)
        return _read_job(raw, path), path, raw

    def _stem(self, name) -> str:
        """A name for a new job file that no file and no run folder has yet."""
        base, jobs_folder, runs = safe_name(name), self.job_dir(), self.runs_dir()
        n = 1
        while True:
            stem = base if n == 1 else f"{base}-{n}"
            if not (jobs_folder / f"{stem}.json").exists() and not (runs / stem).exists():
                return stem
            n += 1

    def _as_new(self, job: dict, source: Path | None, chosen: str | None) -> tuple[dict, Path]:
        """The job as a new file would hold it, and that file. ``chosen``: see :func:`_chosen_dir`."""
        job = copy.deepcopy(job)
        stem = self._stem(job.get("name"))
        if job.get("output") is None:
            job["output"] = {}
        if not isinstance(job["output"], dict):
            raise ValueError("the job's output settings are damaged")
        if source is not None:
            rebase_job(job, source.parent)
            if isinstance(job.get("vast"), dict):
                job["vast"].pop("label", None)  # a label is used once
        job["output"]["dir"] = chosen or (self.runs_dir() / stem).as_posix()
        return job, self.job_dir() / f"{stem}.json"

    def check(self, body: dict) -> dict:
        action = body.get("action") or "run"
        if action not in ACTIONS:
            raise ValueError(f"unknown action: {action}")
        origin = body.get("origin")
        original, path, raw = self._origin(origin)
        opened = None if path is None else self._as_opened(origin, path, raw)
        if opened is not None:
            original = _read_job(opened, path)
        changes = body.get("changes") or []
        job = apply_changes(original, changes)
        example = path is not None and self._is_example(path)
        notes, in_place, chosen = [], False, None
        if path is not None:
            if hashlib.sha256(raw).hexdigest() != origin.get("rev"):
                notes.append("The job file has changed on disk since it was opened.")
            used = self._in_use(path)
            in_place = not (example or self._is_app_file(path) or used)
            if used and not same(job, original):
                notes.append("A running or waiting job uses this file, so the changes are saved as a copy.")
        if path is not None and not example and (same(job, original) or in_place):
            target = path
        else:
            chosen = _chosen_dir(changes, job)
            job, target = self._as_new(job, path, chosen)
        run_dir = str(jobs_mod.run_dir_for(_runnable(job), target))
        before = None if path is None or example else str(jobs_mod.run_dir_for(_runnable(original), path))
        before = before if before != run_dir else None

        check = _Check(job, action, target.parent, self.gpus, self.instances, self.manager.claimed_instances())
        problems = check.run()
        for text in notes:
            check.warn("review", text)
        if chosen and _has_files(chosen):
            check.warn("where", "The results folder is not empty: results of an earlier run are in there.")
        if before:
            check.warn("review", f"The results go to another folder than before: {run_dir}")
        free = self.free_gb(Path(run_dir))
        if free is not None and free * 1e9 < LOW_DISK_BYTES:
            check.warn("where", f"Only {free} GB are free where the results go.")
        return {"problems": problems, "run_dir": run_dir, "run_dir_before": before, "target": str(target),
                "job": job, "bigints": bigints(job)}

    def save(self, body: dict) -> dict:
        origin = body.get("origin")
        as_copy = body.get("copy") is True
        with self.manager.lock:  # shared with JobManager.submit: a file is not changed while a job is made from it
            if _obj(origin).get("kind") == "file":
                path = self._job_path(origin.get("path"))
                raw = opened = _read_bytes(path)
                if as_copy:  # the changes belong to the file as it was opened, not as it is now
                    opened = self._as_opened(origin, path, raw)
                    if opened is None:
                        raise Conflict("changed", "The job file was changed since it was opened, and the version you opened "
                                                  "is gone. Reload the file and make your changes again.")
                elif not isinstance(origin.get("rev"), str):
                    raise ValueError("open the job file again")
                elif hashlib.sha256(raw).hexdigest() != origin["rev"]:
                    raise Conflict("changed", "The job file was changed by something else since it was opened.")
                original = _read_job(opened, path)
            else:
                original, path, raw = self._origin(origin)
            changes = body.get("changes") or []
            job = apply_changes(original, changes)
            if path is not None and not as_copy and not self._is_example(path):
                if same(job, original):
                    return self._saved(path, raw, job, saved=False, copied=False)
                if not self._is_app_file(path):
                    if self._in_use(path):
                        raise Conflict("in_use", "A running or waiting job uses this file, so it is not changed.")
                    data = serialize(job)
                    self._replace(path, raw, data)
                    return self._saved(path, data, job, saved=True, copied=False)
            folder = self.job_dir()
            folder.mkdir(parents=True, exist_ok=True)
            chosen = _chosen_dir(changes, job)
            while True:
                new, target = self._as_new(job, path, chosen)
                data = serialize(new)
                try:
                    self._create(target, data)
                    break
                except FileExistsError:
                    continue
            return self._saved(target, data, new, saved=True, copied=path is not None)

    def _saved(self, path: Path, data: bytes, job: dict, *, saved: bool, copied: bool) -> dict:
        self._remember(path, data)
        return {"origin": {"kind": "file", "path": str(path), "rev": hashlib.sha256(data).hexdigest()},
                "job": job, "bigints": bigints(job), "saved": saved, "copied": copied,
                "run_dir": str(jobs_mod.run_dir_for(_runnable(job), path))}

    @staticmethod
    def _create(path: Path, data: bytes) -> None:
        """A new file only, which appears whole where the folder allows hard links."""
        tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
        try:
            _write_new(tmp, data)
            try:
                os.link(tmp, path)
            except FileExistsError:
                raise
            except OSError:
                _write_new(path, data)
        finally:
            tmp.unlink(missing_ok=True)

    def _replace(self, path: Path, old: bytes, data: bytes) -> None:
        """Put ``data`` in place of ``path``'s ``old`` bytes: backed up first, then swapped in at once."""
        self._backup(path, old)
        tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
        try:
            _write_new(tmp, data)
            if os.name != "nt":
                shutil.copymode(path, tmp)
            if path.read_bytes() != old:
                raise Conflict("changed", "The job file was changed by something else while it was being saved.")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def _backup(self, path: Path, old: bytes) -> None:
        folder = self.data / "job-backups"
        head = f"{path.stem}-{hashlib.sha256(os.path.normcase(str(path)).encode('utf-8', 'surrogatepass')).hexdigest()[:8]}"
        pattern = re.compile(re.escape(head) + r"-([0-9]{8}-[0-9]{6})(?:-([0-9]+))?\.json", re.IGNORECASE)

        def backups():
            found = [(m[1], int(m[2] or 1), p) for p in folder.iterdir() if (m := pattern.fullmatch(p.name))]
            return sorted(found, key=lambda f: f[:2])

        try:
            folder.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            n = max((k for s, k, _ in backups() if s == stamp), default=0) + 1
            copy_to = folder / (f"{head}-{stamp}.json" if n == 1 else f"{head}-{stamp}-{n}.json")
            try:
                _write_new(copy_to, old)
            except FileExistsError:
                raise
            except OSError:
                copy_to.unlink(missing_ok=True)  # half a backup must not pass for the first one
                raise
        except OSError as e:
            raise ValueError(f"no backup of the job file could be made, so it was not changed ({e})") from None
        for _, _, p in backups()[1:-BACKUPS_KEPT]:
            if p != copy_to:
                try:
                    p.unlink()
                except OSError:
                    pass

    # the model and the workflow
    def _base(self, origin) -> Path | None:
        if _obj(origin).get("kind") != "file":
            return None
        return self._job_path(origin.get("path")).parent

    def workflow(self, body: dict) -> dict:
        value = body.get("path")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("choose a workflow file")
        value = value.strip().strip('"')
        origin = body.get("origin")
        job = self.template()
        if origin is not None:
            job = apply_changes(self._origin(origin)[0], body.get("changes") or [])
        base = self._base(origin)
        path = None
        if not _is_network(value):
            if not Path(value).is_absolute() and base is None:
                raise ValueError("give the workflow's full path")
            path = _local(value if Path(value).is_absolute() else base / value)
        if path is None:
            raise ValueError("choose a workflow file on this PC (not a network path)")
        return analyze_workflow(_resolved(path), job, base or self.job_dir())

    def model(self, body: dict) -> dict:
        out = {"ok": False, "kind": "file", "source": "", "name": "", "message": "", "path": None, "bytes": None,
               "dtype": None, "stacks": [], "can_prune": False, "why_not": None, "quantized": False, "pruned": None}
        try:
            source = pasted_source(str(body.get("source") or ""))
            out["source"] = source
            if not source or source == "local":
                raise ValueError("choose the model file")
            name = _remote_name(source)
            if name is not None:
                out.update(ok=True, kind="remote", name=name)
                return out
            if source.startswith(("http://", "https://")) or _is_network(source):
                raise ValueError("choose a file on this PC, or a Hugging Face or Civitai address")
            path = Path(source).expanduser()
            if not path.is_absolute():
                base = self._base(body.get("origin"))
                if base is None:
                    raise ValueError("give the model's full path")
                path = base / path
            path = _local(path)
            if path is None or not path.is_file():
                raise ValueError(f"no such model file: {source}")
            if path.suffix.lower() != ".safetensors":
                raise ValueError("the model must be a .safetensors file")
            out.update(model_facts(path), ok=True, name=path.name, path=str(path), bytes=path.stat().st_size)
        except (ValueError, OSError) as e:
            out["message"] = str(e)
        return out

    def blocks(self, body: dict) -> dict:
        path = self._job_path(body.get("path"))
        try:
            doc = _parse(_read_bytes(path))
        except (ValueError, RecursionError):
            doc = None
        if not isinstance(doc, dict) or doc.get("kind") != "depth":
            raise ValueError(f"{path.name} is not the result of a block test")
        job, base = {}, None
        if body.get("job_file"):
            job_path = self._job_path(body["job_file"])
            job, base = _read_job(_read_bytes(job_path), job_path), job_path.parent
        model = _obj(doc.get("model"))
        source, name = model.get("source"), model.get("name")
        found = None
        if isinstance(source, str) and source and source != "local" and not source.startswith(_REMOTE_PREFIXES):
            if base is not None or Path(source).expanduser().is_absolute():
                found = _input_path(source, base or path.parent)
        if (found is None or not found.is_file()) and isinstance(name, str) and _plain(name):
            found = _in_comfy(job, "diffusion_models", name)
        sets = [{"names": s["names"], "size": s["size"], "drop": _drop_text(s["drop"]), "change": s.get("rel_l2"),
                 "speedup": s.get("speedup")} for s in _items(doc.get("sets"))]
        return {"complete": doc.get("complete") is True,
                "model": str(found) if found is not None and found.is_file() else None, "model_name": name,
                "stacks": doc.get("stacks") or {}, "noise": _obj(doc.get("noise_floor")).get("rel_l2"),
                "sets": sorted(sets, key=lambda s: s["size"])}


def _runnable(job: dict) -> dict:
    """``job`` as :func:`mqo.app.jobs.run_dir_for` can read it, also when a setting has the wrong type."""
    out = _obj(job.get("output")).get("dir")
    return {"name": job.get("name", "run"), "output": {"dir": out if isinstance(out, str) else None}}


def _drop_text(drop: dict) -> str:
    """``{"blocks": [6, 7, 8, 13]}`` as ``blocks:6-8,13``, the form ``mqo blocks prune --drop`` takes."""
    parts = []
    for stack, indices in drop.items():
        runs: list[list[int]] = []
        for i in sorted(indices):
            if runs and i == runs[-1][1] + 1:
                runs[-1][1] = i
            else:
                runs.append([i, i])
        parts.append(f"{stack}:" + ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs))
    return " ".join(parts)
