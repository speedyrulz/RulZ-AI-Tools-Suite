"""Demo data for the Model Merger pictures (capture_model_merger.mjs runs this).

    python -B make_demo_merger.py FOLDER

FOLDER gets everything the app reads: its settings, a stand-in ComfyUI (a small web server with an empty Python
environment), model and LoRA files that are only a header (sparse: they show their full size and use almost no space),
sweeps and a verification with drawn pictures, a history and a measurement report. Nothing in it is real.
Needs Pillow and numpy.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import make_demo_images as scenes
from demo_guard import own_folder

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1] / "apps" / "rulz-model-merger"
VERSION = json.loads((APP / "package.json").read_text(encoding="utf-8"))["version"]
PORT = 8389  # of the stand-in ComfyUI
GIB = 1024 ** 3
WIDTH = {"BF16": 2, "F32": 4}
LIGHTHOUSE = "a lighthouse on a rocky coast at dusk"
LAKE = "a mountain lake at sunrise, mist over the water"


def at(day: int, hour: int, minute: int, second: int = 0) -> int:
    """A time in December 2026, in milliseconds."""
    return int(datetime(2026, 12, day, hour, minute, second).timestamp() * 1000)


def write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = data if isinstance(data, str) else json.dumps(data, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------------------------ model files
def safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]], metadata: dict[str, str] | None = None) -> int:
    """A .safetensors file with a real header and no weights: a sparse file, so 11 GiB take a few KB on the disk."""
    header, at_byte = {}, 0
    if metadata:
        header["__metadata__"] = metadata
    for name, (dtype, shape) in tensors.items():
        size = math.prod(shape) * WIDTH[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at_byte, at_byte + size]}
        at_byte += size
    raw = json.dumps(header, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    subprocess.run(["fsutil", "sparse", "setflag", str(path)], check=True, capture_output=True)
    total = 8 + len(raw) + at_byte
    with open(path, "r+b") as f:  # not truncate(): that writes the zeros
        f.seek(total - 1)
        f.write(b"\0")
    size_on_disk = ctypes.windll.kernel32.GetCompressedFileSizeW
    size_on_disk.restype = ctypes.c_uint32
    if size_on_disk(str(path), None) > 64 * 1024 ** 2:
        sys.exit(f"{path.name} takes real space: the drive has no sparse files")
    return total


def linears(hidden: int) -> dict[str, list[int]]:
    """The big layers of a Flux-like model with 19 double and 38 single blocks: name -> [out, in]."""
    h, out = hidden, {}
    for i in range(19):
        for side in ("img", "txt"):
            block = f"double_blocks.{i}.{side}"
            out[f"{block}_attn.qkv"] = [3 * h, h]
            out[f"{block}_attn.proj"] = [h, h]
            out[f"{block}_mlp.0"] = [4 * h, h]
            out[f"{block}_mlp.2"] = [h, 4 * h]
    for i in range(38):
        out[f"single_blocks.{i}.linear1"] = [7 * h, h]
        out[f"single_blocks.{i}.linear2"] = [h, 5 * h]
    return out


def model(hidden: int) -> dict[str, tuple[str, list[int]]]:
    h, big = hidden, linears(hidden)
    t: dict[str, tuple[str, list[int]]] = {}

    def layer(name: str, out: int, inp: int) -> None:
        t[f"{name}.weight"] = ("BF16", [out, inp])
        t[f"{name}.bias"] = ("BF16", [out])

    layer("img_in", h, 64)
    layer("txt_in", h, 4096)
    for name in ("time_in", "vector_in", "guidance_in"):
        layer(f"{name}.in_layer", h, 768 if name == "vector_in" else 256)
        layer(f"{name}.out_layer", h, h)
    for i in range(19):
        for side in ("img", "txt"):
            layer(f"double_blocks.{i}.{side}_mod.lin", 6 * h, h)
            for norm in ("query_norm", "key_norm"):
                t[f"double_blocks.{i}.{side}_attn.norm.{norm}.scale"] = ("BF16", [128])
    for i in range(38):
        layer(f"single_blocks.{i}.modulation.lin", 3 * h, h)
        for norm in ("query_norm", "key_norm"):
            t[f"single_blocks.{i}.norm.{norm}.scale"] = ("BF16", [128])
    for name, (out, inp) in big.items():
        layer(name, out, inp)
    layer("final_layer.linear", 64, h)
    layer("final_layer.adaLN_modulation.1", 2 * h, h)
    return t


def lora(path: Path, hidden: int, rank: int, base: str | None, extra: int = 0) -> None:
    """`extra` layers are for a block the model does not have, so the LoRA does not fit it completely."""
    layers = dict(linears(hidden))
    for i in range(extra):
        layers[f"single_blocks.{38 + i}.linear1"] = [7 * hidden, hidden]
    t = {}
    for name, (out, inp) in layers.items():
        t[f"diffusion_model.{name}.lora_down.weight"] = ("BF16", [rank, inp])
        t[f"diffusion_model.{name}.lora_up.weight"] = ("BF16", [out, rank])
        t[f"diffusion_model.{name}.alpha"] = ("F32", [])
    safetensors(path, t, {"ss_base_model": base} if base else None)


# ------------------------------------------------------------------------------------------ pictures
def drawn(scene: str, seed: int, strength: float, size: tuple[int, int] = (768, 576)) -> Image.Image:
    """A flat drawn picture of the prompt. `strength` 0..1 is the merge: more of it, stronger colours."""
    w, h = size[0] * 2, size[1] * 2
    rng = np.random.default_rng(seed)
    sun = rng.uniform(0.45, 0.72) if scene == "lighthouse" else rng.uniform(0.25, 0.55)
    tower = 0.86 if sun < 0.66 else 0.2
    phase = rng.uniform(0, 6.28)
    dusk = scene == "lighthouse"
    sky = [(52, 38, 110), (176, 70, 118), (248, 128, 92)] if dusk else [(78, 140, 214), (168, 196, 214), (252, 226, 178)]
    img = scenes.vgrad(h, w, sky, 0, 0.64)
    img = scenes.add_sun(img, sun * w, (0.6 if dusk else 0.42) * h, h * 0.055, (255, 214, 120) if dusk else (255, 240, 190),
                         glow=4.5, strength=0.85)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    sea = int(h * 0.645)
    for k, (base, amp, color) in enumerate(((0.54, 0.075, (66, 78, 116)), (0.6, 0.045, (34, 62, 70))) if dusk
                                           else ((0.47, 0.12, (98, 128, 160)), (0.57, 0.07, (58, 108, 96)))):
        xs = np.linspace(0, w, 200)
        ys = h * (base + amp * np.sin(xs / w * (4.2 + 2 * k) + phase + k * 1.7) + amp * 0.35 * np.sin(xs / w * 13 + phase))
        d.polygon([(0, sea), *zip(xs.tolist(), np.minimum(ys, sea).tolist()), (w, sea)], fill=color)
    water = scenes.vgrad(h - sea, w, [(150, 88, 118), (56, 58, 104), (22, 40, 78)] if dusk
                         else [(190, 200, 196), (96, 142, 164), (34, 84, 116)], 0, 1)
    im.paste(Image.fromarray(np.clip(water, 0, 255).astype(np.uint8)), (0, sea))
    d = ImageDraw.Draw(im)
    for i in range(13):  # the sun on the water
        y = sea + 14 + i * (h - sea) / 13.5
        half = w * (0.012 + 0.0065 * i)
        d.rounded_rectangle((sun * w - half, y, sun * w + half, y + h * 0.006), 4, fill=(255, 208, 134) if dusk else (255, 244, 206))
    if dusk:
        x, top, foot, r = tower * w, h * 0.36, h * 0.66, w * 0.026
        d.polygon([(x - w * .15, h * .76), (x - w * .1, h * .67), (x + w * .02, h * .645), (x + w * .15, h * .68), (x + w * .2, h * .76)], fill=(26, 24, 44))
        d.polygon([(x - r * .72, top), (x + r * .72, top), (x + r, foot), (x - r, foot)], fill=(238, 232, 224))
        for band in (0.3, 0.68):
            a, b = band, band + 0.16
            left = lambda f: x - r * (.72 + .28 * f)  # noqa: E731
            right = lambda f: x + r * (.72 + .28 * f)  # noqa: E731
            y = lambda f: top + (foot - top) * f  # noqa: E731
            d.polygon([(left(a), y(a)), (right(a), y(a)), (right(b), y(b)), (left(b), y(b))], fill=(196, 48, 44))
        d.rectangle((x - r * .62, top - h * .045, x + r * .62, top), fill=(255, 224, 120))
        d.rectangle((x - r * .95, top - 4, x + r * .95, top + 8), fill=(44, 38, 58))
        d.polygon([(x - r * .85, top - h * .045), (x, top - h * .085), (x + r * .85, top - h * .045)], fill=(44, 38, 58))
    else:
        mist = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mist).rectangle((0, sea - h * .035, w, sea + h * .035), fill=150)
        im.paste((240, 236, 226), (0, 0), mist.filter(ImageFilter.GaussianBlur(h * .03)))
        d = ImageDraw.Draw(im)
        for i in range(9):  # pines on the near shore
            px, ph = w * (0.72 + 0.035 * i + rng.uniform(-.008, .008)), h * rng.uniform(.13, .22)
            for part in range(3):
                y0, half = h * .99 - ph * (.35 + .3 * part), ph * (.24 - .055 * part)
                d.polygon([(px - half, y0 + ph * .1), (px, y0 - ph * .32), (px + half, y0 + ph * .1)], fill=(20, 48, 50))
        d.rectangle((w * .68, h * .955, w, h), fill=(20, 48, 50))
    im = im.resize(size, Image.LANCZOS)
    if seed % 2:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    a = np.asarray(im, np.float32)
    grey = a.mean(axis=2, keepdims=True)
    return Image.fromarray(np.clip(grey + (a - grey) * (0.15 + 1.5 * strength), 0, 255).astype(np.uint8))


def verify_picture(scene: str, seed: int) -> Image.Image:
    img, _ = getattr(scenes, f"scene_{scene}")(np.random.default_rng(seed), 1024, 1024)
    return scenes.finish(img, np.random.default_rng(seed), grain=2.0, vignette=0.15)


def requantized(im: Image.Image, seed: int, amount: float) -> Image.Image:
    """The same picture with tiny differences, as a quantized copy of the model makes them."""
    a = np.asarray(im, np.float32)
    noise = np.random.default_rng(seed).normal(0, 1, (64, 64, 3)) * 40 + 128
    smooth = np.asarray(Image.fromarray(np.clip(noise, 0, 255).astype(np.uint8)).resize(im.size, Image.BICUBIC), np.float32) - 128
    return Image.fromarray(np.clip(a + smooth * amount, 0, 255).astype(np.uint8))


# ------------------------------------------------------------------------------------------ the stand-in ComfyUI
MAIN_PY = r'''"""A stand-in for ComfyUI: it answers what the Model Merger asks and never runs a prompt. Standard library only."""
import base64, hashlib, json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

arg = lambda name: sys.argv[sys.argv.index(name) + 1]
MODELS = arg("--models-directory")


def files(kind):
    root = os.path.join(MODELS, kind)
    found = [os.path.relpath(os.path.join(d, n), root) for d, _, names in os.walk(root) for n in names if n.endswith(".safetensors")]
    return sorted(found, key=str.lower)


def node(required, output="MODEL"):
    return {"input": {"required": required}, "output": [output]}


def object_info():
    model, share = ["MODEL"], ["FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}]
    pair = {"model1": model, "model2": model}
    flux = ["img_in.", "time_in.", "guidance_in", "vector_in.", "txt_in."]
    flux += ["double_blocks.%d." % i for i in range(19)] + ["single_blocks.%d." % i for i in range(38)] + ["final_layer."]
    info = {
        "UNETLoader": node({"unet_name": [files("diffusion_models")], "weight_dtype": [["default", "fp8_e4m3fn"]]}),
        "CheckpointLoaderSimple": node({"ckpt_name": [files("checkpoints")]}),
        "LoraLoader": node({"model": model, "clip": ["CLIP"], "lora_name": [files("loras")], "strength_model": share, "strength_clip": share}),
        "LoraLoaderModelOnly": node({"model": model, "lora_name": [files("loras")], "strength_model": share}),
        "CLIPLoader": node({"clip_name": [files("text_encoders")], "type": [["flux2", "qwen_image"]]}, "CLIP"),
        "VAELoader": node({"vae_name": [files("vae")]}, "VAE"),
        "ModelMergeSimple": node({**pair, "ratio": share}),
        "ModelMergeAdd": node(pair),
        "ModelMergeSubtract": node({**pair, "multiplier": share}),
        "ModelMergeBlocks": node({**pair, "input": share, "middle": share, "out": share}),
        "ModelMergeFlux1": node({**pair, **{name: share for name in flux}}),
        "ModelMergeQwenImage": node({**pair, **{"transformer_blocks.%d." % i: share for i in range(60)}}),
    }
    for name in ("ModelSave", "CheckpointSave", "CLIPTextEncode", "KSampler", "VAEDecode", "EmptySD3LatentImage", "SaveImage",
                 "PreviewImage", "ModelComputeDtype", "CLIPMergeSimple"):
        info[name] = node({"model": model})
    return info


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/ws":
            key = self.headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", base64.b64encode(hashlib.sha1(key.encode()).digest()).decode())
            self.end_headers()
            self.wfile.flush()
            while self.connection.recv(1024):
                pass
            self.close_connection = True
            return
        answers = {
            "/system_stats": lambda: {"system": {"comfyui_version": "0.49.0", "argv": sys.argv, "os": "win32",
                                                 "ram_total": 96 << 30, "ram_free": 75 << 30},
                                      "devices": [{"name": "cpu", "type": "cpu", "index": None}]},
            "/object_info": object_info,
            "/queue": lambda: {"queue_running": [], "queue_pending": []},
        }
        found = answers.get(path)
        data = json.dumps(found() if found else {}).encode()
        self.send_response(200 if found else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, *_):
        pass


port = int(arg("--port"))
server = Server(("127.0.0.1", port), Handler)
print("Total VRAM 0 MB, total RAM 98304 MB\nDevice: cpu\nComfyUI version: 0.49.0\nStarting server\n\nTo see the GUI go to: http://127.0.0.1:%d" % port, flush=True)
try:
    server.serve_forever(poll_interval=0.2)
except KeyboardInterrupt:
    pass
'''

WORKFLOW = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "harbor-light_v2_bf16.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "demo_text_encoder.safetensors", "type": "flux2"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "demo_vae.safetensors"}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"text": LIGHTHOUSE, "clip": ["2", 0]}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
    "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 768, "height": 576, "batch_size": 1}},
    "7": {"class_type": "KSampler", "inputs": {"seed": 424242, "steps": 20, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                                               "denoise": 1.0, "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "harbor", "images": ["8", 0]}},
}


# ------------------------------------------------------------------------------------------ what the app has saved
def recipe(**changes: object) -> dict:
    base = {"kind": "diffusion", "mode": "weighted", "a": "harbor-light_v2_bf16.safetensors", "b": "landscape-mix_v3_bf16.safetensors",
            "c": None, "ratio": 0.6, "multiplier": 1, "blockNode": None, "blocks": {}, "clip": "merge", "vae": "a",
            "weightDtype": "default", "outputName": "harbor-landscape-60", "loras": []}
    return {**base, **changes}


def baked(name: str, strength: float) -> dict:
    return {"name": name, "strength": strength, "clipStrength": strength}


def merge_job(root: Path, job_id: str, what: dict, created: int, seconds: int, size: int, layers: int, message: str = "") -> dict:
    name = f"diffusion_models/{what['outputName']}_00001_.safetensors"
    path = root / "RulZ Model Merger" / "comfy" / "output" / name
    verify = {"ok": True, "tensorCount": layers, "missingKeys": 0, "extraKeys": 0, "recipeInHeader": True, "loraKeysNotLoaded": 0 if message else None,
              "loraKeysNotLoadedSample": [], "loraTextEncoderKeysSkipped": 0, "message": f"File checked: {layers} layers, recipe stored.{message}"}
    return {"id": job_id, "recipe": what, "status": "done", "serverUrl": f"http://127.0.0.1:{PORT}", "own": True, "promptId": job_id,
            "createdAt": created, "finishedAt": created + seconds * 1000, "progress": None, "error": None,
            "output": {"relPath": name, "wslPath": str(path), "sizeBytes": size, "sidecarPath": f"{path}.recipe.json", "verify": verify, "movedTo": None}}


def sweep(root: Path, grid_id: str, created: int, what: dict, values: list[float], prompts: list[str], seeds: list[int] | None, stars: list[tuple[int, int]]) -> None:
    folder = root / "RulZ Model Merger" / "grids" / grid_id
    rows = seeds if seeds else prompts
    cells, seconds = [], [47.2, 14.6, 14.9, 14.7, 15.1, 14.8, 14.6, 15.0]
    for row in range(len(rows)):
        for col, value in enumerate(values):
            name = f"c{col}-r{row}.png"
            folder.mkdir(parents=True, exist_ok=True)
            prompt = prompts[0] if seeds else prompts[row]
            drawn("lighthouse" if prompt == LIGHTHOUSE else "lake", seeds[row] if seeds else 424242, value).save(folder / name)
            cells.append({"col": col, "row": row, "status": "done", "file": name, "error": None, "seconds": seconds[len(cells) % 8]})
    request = {"recipe": what, "axis": {"kind": "ratio", "loraIndex": None, "values": values}, "rowKind": "seeds" if seeds else "prompts",
               "prompts": prompts, "seed": 424242, "templatePath": str(root / "workflows" / "my-workflow-api.json")}
    if seeds:
        request["seeds"] = seeds
    job = {"id": grid_id, "request": request, "templateName": "my-workflow-api.json", "status": "done", "serverUrl": f"http://127.0.0.1:{PORT}",
           "own": True, "createdAt": created, "finishedAt": created + int(sum(c["seconds"] for c in cells) * 1000), "cells": cells,
           "progress": None, "error": None, "favourites": [{"col": c, "row": r} for c, r in stars]}
    write(folder / "grid.json", {"app": "RulZ Model Merger", "appVersion": VERSION, "serverVersion": "0.49.0", "job": job})
    write(folder / "template.json", WORKFLOW)


def verification(root: Path) -> None:
    folder = root / "RulZ Model Merger" / "quant" / "verify" / "v-demo-mix"
    folder.mkdir(parents=True)
    peaks, coast = "a mountain landscape at golden hour, layered ridges", "a calm sea at sunset, light on the water"
    shown = [(11, peaks, "mountains", 6), (12, coast, "ocean", 14), (13, peaks, "mountains", 18)]
    scores = [(0.995, 0.966), (0.990, 0.950), (0.985, 0.970)]
    samples = []
    for (seed, prompt, scene, draw), (int8, mix) in zip(shown, scores):
        im = verify_picture(scene, draw)
        for kind, amount in (("original", 0.0), ("reference", 0.02), ("target", 0.05)):
            (requantized(im, seed, amount) if amount else im).save(folder / f"{kind}-{seed}.png")
        samples.append({"seed": seed, "prompt": prompt, "original": f"original-{seed}.png", "target": f"target-{seed}.png",
                        "reference": f"reference-{seed}.png", "ssim": mix, "lpips": None, "referenceSsim": int8, "referenceLpips": None})
    # The numbers of the README's example: 1586, 700 and 653 ms a step, 14.7, 7.6 and 6.0 GB, SSIM 0.990 and 0.962.
    stats = [("Original", 13.3, 1586, 14.7, None), ("All int8_convrot", 6.8, 700, 7.6, 0.990), ("mix: Balanced 5.5 GB", 5.1, 653, 6.0, 0.962)]
    original, reference, target = ({"label": label, "bytes": int(size * GIB), "stepMs": step, "peakVramBytes": int((vram + 1.6) * 1e9),
                                    "samplingVramBytes": int(vram * 1e9), "offloadedBytes": 0, "meanSsim": ssim, "meanLpips": None}
                                   for label, size, step, vram, ssim in stats)
    created = at(30, 21, 0)
    write(folder / "job.json", {
        "id": "v-demo-mix", "kind": "verify", "source": "example/demo-model_bf16.safetensors", "targetLabel": "mix: Balanced 5.5 GB",
        "request": {"target": "quantized/demo-model_mix_5p5gb.safetensors", "workflowPath": str(root / "workflows" / "my-workflow-api.json"),
                    "prompts": [peaks, coast], "seeds": [11, 12, 13], "steps": 8, "referenceInt8": True, "device": {"kind": "gpu", "index": 0},
                    "maxRamGb": None, "minFreeRamGb": None, "memCapGb": 48, "confirmed": []},
        "status": "done", "stage": "score", "createdAt": created, "finishedAt": created + 598_000, "progress": None, "error": None,
        "runDir": None, "referenceBytes": None,
        "result": {"original": original, "reference": reference, "target": target, "samples": samples, "notes": []}})


def report(root: Path) -> None:
    """The measurement of FLUX.2 Klein 9B from the app's tests, without the computer it was made on.

    It is older than w6a8 (0.38.0) and has no time for a whole step. Both are made up here, so that the page shows what a
    report of today shows: the sizes are the engine's (formats.py, output_spec), the error lies between int8 and nvfp4,
    and the time is about 9% above int8, as the README says.
    """
    data = json.loads((APP / "tests" / "fixtures" / "quant" / "flux2-klein-9b-report.json").read_text(encoding="utf-8"))
    data["model"].pop("source", None)
    data["model"]["sha256"] = "0" * 64
    data["run"] = {"target": "local", "gpu": "NVIDIA GeForce RTX 5090"}
    data["created"] = "2026-12-29T16:44:59Z"
    data["formats"] = ["bf16", "int8_convrot", "w6a8", "nvfp4"]
    tag = len(json.dumps({"format": "w6a8_int8", "group_size": 32, "convrot": True, "convrot_groupsize": 256}))
    for layer in data["layers"]:
        rows, cols = layer["shape"]
        vary = hashlib.sha256(layer["name"].encode()).digest()[0] / 255 - 0.5  # -0.5 to 0.5, the same in every run
        low, high = (layer["error"][f]["rel_mse"] for f in ("int8_convrot", "nvfp4"))
        error = low + (high - low) * 0.12 * (1 + 0.6 * vary)
        made_up = {"bytes": rows * cols * 3 // 4 + rows * cols // 32 + rows * 4 + tag,
                   "error": {"rel_mse": round(error, 9), "cosine": round(1 - error / 2, 7)},
                   "time_ms": round(layer["time_ms"]["int8_convrot"] * (1.09 + 0.04 * vary), 5)}
        for key, value in made_up.items():
            layer[key] = {f: value if f == "w6a8" else layer[key][f] for f in data["formats"]}
        layer["allowed"] = data["formats"]
    layer_time = sum(layer["time_ms"]["bf16"] * layer["calls_per_step"] for layer in data["layers"])
    data["baseline_step_ms"] = round(layer_time * 1.17, 3)  # the rest of a step is work outside these layers
    data["baseline_offloaded_bytes"] = 0
    data["sensitivity"] = None
    data["notes"].insert(-1, "w6a8 error measured with ComfyUI's real CUDA kernel")
    text = json.dumps(data)
    folder = root / "RulZ Model Merger" / "quant" / "reports" / "r-demo-klein"
    write(folder / "report.json", text)
    created = at(29, 17, 2)
    write(folder / "mixes.json", [])
    write(folder / "meta.json", {
        "id": "r-demo-klein", "name": "flux-2-klein-9b · 2026-12-29", "origin": "imported", "source": "flux-2-klein-9b.safetensors",
        "modelName": data["model"]["name"], "modelSha256": "0" * 64, "reportSha256": "0" * 64, "createdAt": created, "layers": len(data["layers"]),
        "hasTiming": True, "measureJobId": None})


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1]).absolute()
    own_folder(root)
    for old in root.iterdir():
        if old.name != "rulz-demo-folder.txt":
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    models, profile = root / "ComfyUI" / "models", root / "RulZ Model Merger"
    for folder in (root / "home", root / "appdata", root / "localappdata", profile / "comfy"):
        folder.mkdir(parents=True)

    write(root / "ComfyUI" / "main.py", MAIN_PY)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root / "ComfyUI" / "venv")], check=True, capture_output=True)
    write(root / "workflows" / "my-workflow-api.json", WORKFLOW)

    big = 2208
    size = safetensors(models / "diffusion_models" / "harbor-light_v2_bf16.safetensors", model(big))
    safetensors(models / "diffusion_models" / "studio-portrait_v1_bf16.safetensors", model(big))
    safetensors(models / "diffusion_models" / "landscape-mix_v3_bf16.safetensors", model(big))
    layers = len(model(big))
    for name, gib in (("example/demo-model_bf16", 13.3), ("example/meadow-base_bf16", 13.3), ("quantized/meadow-base_nvfp4", 3.9),
                      ("quantized/demo-model_mix_5p5gb", 5.1), ("flux-2-klein-9b", 16.9)):
        safetensors(models / "diffusion_models" / f"{name}.safetensors", {"blocks.0.weight": ("BF16", [1024, int(gib * GIB / 2048)])})
    safetensors(models / "text_encoders" / "demo_text_encoder.safetensors", {"a.weight": ("BF16", [1024, 1024])})
    safetensors(models / "vae" / "demo_vae.safetensors", {"a.weight": ("BF16", [1024, 1024])})
    lora(models / "loras" / "styles" / "watercolor_r32.safetensors", big, 32, "Harbor Light v2")
    lora(models / "loras" / "styles" / "ink-sketch_r16.safetensors", big, 16, None)
    lora(models / "loras" / "lighting" / "golden-hour_r32.safetensors", big, 32, "Harbor Light v2", extra=7)

    write(profile / "settings.json", {
        "settingsVersion": 2, "theme": "dark", "connection": {"mode": "own", "url": "http://127.0.0.1:8188"},
        "ownServer": {"comfyDir": str(root / "ComfyUI"), "python": "venv\\Scripts\\python.exe", "baseDir": str(profile / "comfy"), "modelsDir": "",
                      "portStart": PORT, "device": {"kind": "cpu"}, "loadCustomNodes": False, "extraArgs": "", "minFreeRamGiB": 24, "stopTimeoutSec": 20}})

    # Two fine-tunes of one base, so half and half; the sweeps and the open form use the landscape mix.
    studio = recipe(b="studio-portrait_v1_bf16.safetensors", ratio=0.5, outputName="harbor-studio-50")
    bake = recipe(mode="bake", b="", ratio=0.5, outputName="harbor-watercolor-gold",
                  loras=[baked("styles\\watercolor_r32.safetensors", 0.8), baked("lighting\\golden-hour_r32.safetensors", 0.6)])
    merged = merge_job(root, "m-demo-studio", studio, at(30, 7, 47), 74, size, layers)
    ink = {"inputs": [{"name": "styles/watercolor_r32.safetensors", "weight": 0.8}, {"name": "styles/ink-sketch_r16.safetensors", "weight": 0.5}],
           "mode": "shrink", "rank": 32, "dtype": "source", "outputName": "watercolor-ink"}
    ink_path = models / "loras" / "merged" / "watercolor-ink.safetensors"
    ink_size = (models / "loras" / "styles" / "watercolor_r32.safetensors").stat().st_size
    ink_job = {"id": "l-demo-ink", "recipe": ink, "status": "done", "createdAt": at(30, 6, 47), "finishedAt": at(30, 6, 47, 38), "progress": None, "error": None,
               "output": {"wslPath": str(ink_path), "loraName": "merged/watercolor-ink.safetensors", "sizeBytes": ink_size, "modules": len(linears(big)),
                          "rank": {"min": 32, "max": 32}, "energyKept": {"mean": 0.984, "min": 0.969},
                          # The app checks 16 layers. A vector loses about the root of the energy that a layer lost: 0.176 at 0.969.
                          "verify": {"ok": True, "message": "Checked 16 layers: the shrunk LoRA differs from the weighted sum by at most 16.8% (the part dropped by the lower rank)."},
                          "sidecarPath": f"{ink_path}.recipe.json"}}

    def quantized(job_id: str, source: str, fmt: str, out: str, created: int, seconds: int, gib: float) -> dict:
        path = models / "diffusion_models" / "quantized" / f"{out}.safetensors"
        return {"id": job_id, "kind": "quick", "mix": None, "recipe": {"source": source, "format": fmt, "outputName": out}, "status": "done", "stage": "move",
                "createdAt": created, "finishedAt": created + seconds * 1000, "progress": None, "error": None, "runDir": None,
                "output": {"wslPath": str(path), "modelName": f"quantized/{out}.safetensors", "sizeBytes": int(gib * GIB), "layers": {fmt: 360},
                           "sidecarPath": f"{path}.recipe.json"}}

    meadow = quantized("q-demo-meadow", "example/meadow-base_bf16.safetensors", "nvfp4", "meadow-base_nvfp4", at(29, 19, 12), 246, 3.9)
    cancelled = {**merge_job(root, "m-demo-diff", recipe(mode="addDifference", b="studio-portrait_v1_bf16.safetensors", c="landscape-mix_v3_bf16.safetensors",
                                                         multiplier=0.7, outputName="harbor-plus-studio"), at(29, 8, 47), 21, size, layers),
                 "status": "cancelled", "output": None}
    write(profile / "history.json", {"version": 1, "entries": [
        {"kind": "merge", "job": merged},
        {"kind": "merge", "job": merge_job(root, "m-demo-bake", bake, at(30, 7, 17), 92, size, layers, " LoRAs applied: all weights.")},
        {"kind": "loraMerge", "job": ink_job},
        {"kind": "quantize", "job": meadow},
        {"kind": "merge", "job": cancelled}]})

    base = recipe()
    sweep(root, "g-demo-seeds", at(30, 8, 32), base, [0.4, 0.6, 0.8], [LIGHTHOUSE], [424242, 77001], [])
    sweep(root, "g-demo-prompts", at(30, 8, 17), base, [0.2, 0.4, 0.6, 0.8], [LIGHTHOUSE, LAKE], None, [(2, 0), (2, 1)])
    sweep(root, "g-demo-older", at(28, 8, 47), base, [0.25, 0.5, 0.75, 1.0], [LAKE], None, [])
    verification(root)
    report(root)

    # What the capture script needs: forms to fill through History's Reopen, and the runs "of this session".
    form = {"status": "done", "createdAt": at(30, 9, 0), "finishedAt": at(30, 9, 1), "progress": None, "error": None, "output": None}
    three = {"inputs": [{"name": "styles/watercolor_r32.safetensors", "weight": 0.7}, {"name": "styles/ink-sketch_r16.safetensors", "weight": 0.5},
                        {"name": "lighting/golden-hour_r32.safetensors", "weight": 0.4}], "mode": "shrink", "rank": 32, "dtype": "source",
             "outputName": "watercolor-ink-gold"}
    http = {"serverUrl": "", "own": True, "promptId": None}
    quick = {"source": "example/demo-model_bf16.safetensors", "format": "int8_convrot", "outputName": "demo-model_int8"}
    write(root / "forms.json", {
        "merge": {"kind": "merge", "job": {**form, **http, "id": "f-merge", "recipe": base}},
        "bake": {"kind": "merge", "job": {**form, **http, "id": "f-bake", "recipe": bake}},
        "loraMerge": {"kind": "loraMerge", "job": {**form, "id": "f-lora", "recipe": three}},
        "quantize": {"kind": "quantize", "job": {**form, "id": "f-quant", "kind": "quick", "stage": "move", "runDir": None, "recipe": quick}},
        "session": {"merge": [merged], "loraMerge": [ink_job], "quantize": [meadow]}})
    print(f"demo data in {root}: model {size / GIB:.1f} GiB, {layers} layers")


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    main()
