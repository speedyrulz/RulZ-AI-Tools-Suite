"""Screenshots of RulZ Model Library over made-up, header-only model files.

    python -B capture_model_library.py --work R:\\model-library --out R:\\out\\model-library --readme R:\\out-readme\\model-library

Needs Python with Playwright (Chrome installed; headless) to drive it. The web app itself is started with
--server-python, by default the launcher's Model Library install, from apps/RulZ-Model-Library in this repository.

--work must be a new folder. The script makes everything there: a ComfyUI models folder, a RulZ AI Trainer output
folder with one run record and an LLM Suite models folder, filled with small files that have real safetensors or
GGUF headers and random bytes behind them (they can't be loaded). The app's settings, holding folder and every user
folder (APPDATA, USERPROFILE, ...) point inside --work, and RULZ_ML_TEST_ROOT makes the app refuse a data, holding
or inbox folder outside it and never start wsl.exe. So the real model folders are never seen.

--work may be on a subst drive (R:), whose volume Windows does not describe (error 144): the server is started
through a few lines that answer "NTFS" for it, or the app would refuse its holding folder there.

It deletes one spare copy (into the holding folder), then saves 01-04 to --out (the gallery) and 01-07 to --readme
(the app's docs/screenshots). 07 is the new look. The server is stopped at the end.

So that the table's columns are whole in the pictures, the folders have short labels, 01-06 are taken as at a browser
zoom of 95 % and 07 with the new look's page size at 75 %; the script stops if a column or the Delete button is cut.
The free space shown is made up, not this PC's.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import struct
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.normpath(os.path.join(HERE, "..", "..", "apps", "RulZ-Model-Library"))

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True, help="catalog set")
ap.add_argument("--readme", required=True, help="README set (docs/screenshots)")
ap.add_argument("--port", type=int, default=8821)
ap.add_argument("--server-python", default=os.path.join(
    os.environ.get("LOCALAPPDATA", ""), "Programs", "RulZ AI Tools", "RulZ Model Library", ".venv", "Scripts",
    "python.exe"))
args = ap.parse_args()

work = os.path.abspath(args.work)
if os.path.exists(work):
    sys.exit(f"--work must be a new folder: {work}")
demo = os.path.join(work, "RulZ-Demo")
comfy = os.path.join(demo, "ComfyUI", "models")
trainer = os.path.join(demo, "RulzTrainer", "output")
llm = os.path.join(demo, "LLM")
home, profile = os.path.join(work, "home"), os.path.join(work, "profile")
for d in (comfy, trainer, llm, home, profile, args.out, args.readme):
    os.makedirs(d, exist_ok=True)


def noise(seed: str, n: int) -> bytes:
    return random.Random(seed).randbytes(n)


def write(path: str, data: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def safetensors(kb: float, names: list[str], metadata: dict | None = None, seed: str = "") -> bytes:
    """A safetensors file of about kb KB with those tensor names (F32) and random bytes as their data."""
    each = max(1, int(kb * 1024) // (4 * len(names)))
    header = {"__metadata__": metadata} if metadata else {}
    for i, name in enumerate(names):
        header[name] = {"dtype": "F32", "shape": [each], "data_offsets": [i * each * 4, (i + 1) * each * 4]}
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + noise(seed, each * 4 * len(names))


def gguf(kb: float, keys: dict, seed: str) -> bytes:
    def text(s):
        return struct.pack("<Q", len(s.encode())) + s.encode()

    out = b"GGUF" + struct.pack("<IQQ", 3, 3, len(keys))
    for k, v in keys.items():
        out += text(k) + struct.pack("<I", 8) + text(v)
    return out + noise(seed, int(kb * 1024))


lora = [f"diffusion_model.double_blocks.{i}.img_attn.qkv.lora_{s}.weight" for i in range(6) for s in "AB"]
flux = {"ss_base_model_version": "flux2_klein_9b"}
portrait = safetensors(369.5, lora, flux, "portrait")
wash = safetensors(185.6, lora, None, "wash")
files = {
    (comfy, "loras", "film-grain-qwen.safetensors"):
        safetensors(444.3, lora, {"ss_base_model_version": "qwen_image_2.1"}, "grain"),
    (comfy, "loras", "old-download.safetensors"): safetensors(150, lora, None, "old")[:-78 * 1024],
    (comfy, "loras", "portrait-v3.safetensors"): portrait,
    (comfy, "loras", "watercolor-wash.safetensors"): wash,
    (comfy, "loras", "watercolor-wash (1).safetensors"): wash,
    (comfy, "diffusion_models", "flux2-klein-9b-int8.safetensors"):
        safetensors(887, ["double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight"], None, "dit"),
    (comfy, "vae", "flux2-vae.safetensors"):
        safetensors(177.8, ["encoder.conv_in.weight", "decoder.conv_out.weight"], None, "vae"),
    (comfy, "text_encoders", "qwen3-8b-fp8.safetensors"):
        safetensors(699.7, ["model.layers.0.self_attn.q_proj.weight"], None, "te"),
    (comfy, "checkpoints", "sdxl-base-1.0.safetensors"):
        safetensors(1024, ["model.diffusion_model.input_blocks.0.0.weight"],
                    {"modelspec.architecture": "stable-diffusion-xl-v1-base"}, "xl"),
    (trainer, "portrait-v3", "portrait-v3_000002000.safetensors"):
        safetensors(369.5, lora, flux, "step2000"),
    (trainer, "portrait-v3", "portrait-v3_best.safetensors"): portrait,
    (llm, "gemma-4-12b-it-Q4_K_M.gguf"):
        gguf(293, {"general.name": "Gemma 4 12B It", "general.architecture": "gemma4"}, "gemma"),
    (llm, "qwen4-8b-Q5_K_M.gguf"):
        gguf(512, {"general.name": "Qwen4 8B", "general.architecture": "qwen4"}, "qwen"),
}
for parts, data in files.items():
    write(os.path.join(*parts), data)

stamp = time.time() - 26 * 86400
for folder, _, names in os.walk(demo):
    for name in names:
        os.utime(os.path.join(folder, name), (stamp, stamp))
write(os.path.join(trainer, "_history", "portrait-v3.json"), json.dumps({
    "id": "portrait-v3", "job": "portrait-v3",
    "job_dir": os.path.join(trainer, "portrait-v3"), "started": stamp - 7200, "arch": "flux2_klein_9b",
    "config_all": {"trigger_word": "ohwx"}}).encode())


def root(rid, label, path, kind):
    return {"id": rid, "label": label, "side": "win", "path": path, "kind": kind, "enabled": True, "detected": True}


write(os.path.join(home, "settings.json"), json.dumps({
    "port": args.port, "dark": True,
    "roots": [root("win-comfyui", "ComfyUI", comfy, "comfyui"),
              root("win-trainer", "Trainer", trainer, "trainer"),
              root("win-llm", "LLM Suite", llm, "llm")]}, indent=2).encode())

env = dict(os.environ, RULZ_ML_HOME=home, RULZ_ML_TEST_ROOT=work,
           RULZ_ML_HOLDING_WIN=os.path.join(work, ".rulz-model-trash"), RULZ_BACKGROUND="1", RULZ_STRICT_PORT="1",
           RULZ_TRAINER_HOME=os.path.join(profile, ".rulz_trainer"), CUDA_VISIBLE_DEVICES="-1",
           PYTHONPATH=APP, NICEGUI_STORAGE_PATH=os.path.join(work, "nicegui"), APPDATA=profile, LOCALAPPDATA=profile,
           USERPROFILE=profile, HOME=profile)
for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_TOKEN"):
    env.pop(name, None)

URL = f"http://127.0.0.1:{args.port}/"
try:
    urllib.request.urlopen(URL, timeout=2)
    sys.exit(f"port {args.port} is already in use")
except OSError:
    pass
start = os.path.join(work, "start.py")
write(start, b"""import runpy
import shutil
from collections import namedtuple
from rulz_model_library import fsops
from rulz_model_library.service import Library

Library._auto_distro = staticmethod(lambda settings, cancel=None: "")  # no wsl.exe at all, as in the app's tests
Library._list_distros = staticmethod(lambda: [])
real = fsops.volume_info


def volume_info(path):
    try:
        return real(path)
    except OSError as e:
        if getattr(e, "winerror", 0) != 144:  # ERROR_DIR_NOT_ROOT: a subst drive
            raise
        return "NTFS", True


fsops.volume_info = volume_info
# the free space shown is made up, not this PC's
Usage = namedtuple("Usage", "total used free")
shutil.disk_usage = lambda path: Usage(2000 * 1024 ** 3, 1188 * 1024 ** 3, 812 * 1024 ** 3)
runpy.run_module("rulz_model_library", run_name="__main__")
""")
log = open(os.path.join(work, "server.log"), "wb")
server = subprocess.Popen([args.server_python, "-B", start, "--no-browser",
                           "--port", str(args.port)], cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)


def shot(page, name, gallery=False):
    page.mouse.move(2, 400)
    page.evaluate("document.activeElement && document.activeElement.blur();"
                  "document.querySelectorAll('.q-notification, .q-tooltip').forEach(e => e.remove())")
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(700)
    for folder in (args.readme, args.out) if gallery else (args.readme,):
        path = os.path.join(folder, name)
        page.screenshot(path=path)
        print("saved", path, flush=True)


def whole(page, *selectors):
    """Stops the run if the table scrolls sideways past what is named, or a named thing is outside the window."""
    edge = page.evaluate("document.querySelector('.rz-lib-table .q-table__middle').getBoundingClientRect().right")
    width, height = page.viewport_size["width"], page.viewport_size["height"]
    for selector, in_table in selectors:
        boxes = [e.bounding_box() for e in page.locator(selector).all() if e.is_visible()]
        assert boxes, f"not found: {selector}"
        right = edge if in_table else width
        cut = [b for b in boxes if b["x"] + b["width"] > right + 0.5 or (not in_table and b["y"] + b["height"] > height)]
        assert not cut, f"cut: {selector} {cut} (table ends at {edge})"


def tab(page, name):
    page.locator(".q-tab", has_text=name).click()
    page.wait_for_timeout(1200)


try:
    for _ in range(120):
        try:
            urllib.request.urlopen(URL, timeout=2)
            break
        except OSError:
            if server.poll() is not None:
                sys.exit("the server stopped: see server.log")
            time.sleep(0.5)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu", "--hide-scrollbars"])
        # the old look as at a browser zoom of 95 %: at 100 % its last table column (Flags) is cut at 1280 px
        page = browser.new_page(viewport={"width": 1344, "height": 840}, device_scale_factor=1280 / 1344)
        page.goto(URL)
        page.get_by_text("13 hashed").wait_for(timeout=90000)

        # the spare copy goes to the holding folder
        page.get_by_text("watercolor-wash (1).safetensors").first.click()
        page.get_by_role("button", name="Delete").first.click()
        dialog = page.locator(".q-dialog")
        dialog.wait_for()
        page.wait_for_timeout(1500)
        dialog.get_by_role("button", name="Delete").click()
        page.get_by_text("12 hashed").wait_for(timeout=30000)
        page.wait_for_timeout(2000)

        page.reload()
        page.get_by_text("12 hashed").wait_for(timeout=30000)
        page.get_by_text("portrait-v3.safetensors", exact=True).first.click()
        page.wait_for_timeout(1200)
        whole(page, (".rz-lib-table td.rz-col-flags_display", True))
        shot(page, "01-library.png", gallery=True)

        page.get_by_role("button", name="Move").first.click()
        dialog = page.locator(".q-dialog")
        dialog.wait_for()
        page.wait_for_timeout(800)
        dialog.locator(".q-select").first.click()
        page.locator(".q-menu .q-item", has_text="Trainer").click()
        page.wait_for_timeout(1500)
        shot(page, "06-move.png")
        dialog.get_by_role("button", name="Cancel").click()
        page.wait_for_timeout(800)

        tab(page, "Duplicates")
        shot(page, "02-duplicates.png", gallery=True)
        tab(page, "Problems")
        shot(page, "03-problems.png", gallery=True)
        tab(page, "Holding")
        shot(page, "05-holding.png")
        tab(page, "Settings")
        shot(page, "04-settings.png", gallery=True)

        tab(page, "Library")
        # the new look at 100 % in the browser, with its own page size (the Settings slider) at its smallest, 75 %
        page.close()
        page = browser.new_page(viewport={"width": 1270, "height": 800}, device_scale_factor=1)
        page.add_init_script("localStorage.setItem('rulz-model-library.zoom', '75')")
        page.goto(URL)
        page.get_by_role("button", name="Try the new UI").click()
        page.get_by_text("12 hashed").wait_for(timeout=30000)
        page.wait_for_timeout(1500)
        if not page.get_by_role("button", name="Open folder").is_visible():
            page.get_by_text("portrait-v3.safetensors", exact=True).first.click()
        page.wait_for_timeout(1500)
        page.mouse.move(2, 400)
        print("panel", page.locator(".rz-detail").bounding_box(), flush=True)
        whole(page, (".rz-lib-table td.rz-col-flags_display", True), (".rz-detail button:has-text('Delete')", False))
        shot(page, "07-new-look.png")
        browser.close()
finally:
    subprocess.run(["taskkill", "/PID", str(server.pid), "/T", "/F"], capture_output=True)
    log.close()
