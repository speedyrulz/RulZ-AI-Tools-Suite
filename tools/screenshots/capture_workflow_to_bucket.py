"""Screenshots of RulZ Workflow to Bucket Helper for catalog/workflow-to-bucket/screenshots/.

Needs the app's requirements, Python Playwright (with its Chromium) and Pillow in one Python:

    python -B tools/screenshots/capture_workflow_to_bucket.py [--root R:\\web\\wf] [--out DIR]

On Windows give --root on a short drive (subst): its paths show in the pictures. The app gets a fresh user profile,
Hugging Face home and cache under --root, so no real login or setting is read.

Demo content only: a fake ComfyUI folder under --root with sparse model files (they take no disk space) and a
stand-in core node list, a made-up workflow, and a made-up Hugging Face login ("demo-user"). The model candidates
are real public Hub search results (read-only lookups, no token). Nothing is written to Hugging Face: the harness
stops at the dry-run plan.
"""
import argparse
import atexit
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from demo_guard import free_port, own_folder

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "apps" / "RulZ-Workflow-to-Bucket-Helper"
DEFAULT_OUT = ROOT / "catalog" / "workflow-to-bucket" / "screenshots"
PORT = 7891

MODELS = [  # folder, file, size in bytes (sparse)
    ("diffusion_models", "flux1-schnell.safetensors", 23_782_506_688),
    ("text_encoders", "clip_l.safetensors", 246_144_152),
    ("text_encoders", "t5xxl_fp8_e4m3fn.safetensors", 4_893_934_904),
    ("vae", "ae.safetensors", 335_304_388),
    ("upscale_models", "4x-UltraSharp.pth", 66_961_958),
]
CORE = ["UNETLoader", "DualCLIPLoader", "VAELoader", "CLIPTextEncode", "KSampler", "EmptyLatentImage", "VAEDecode",
        "SaveImage", "UpscaleModelLoader", "ImageUpscaleWithModel"]


def make_comfy(root: Path) -> Path:
    comfy = root / "ComfyUI"
    shutil.rmtree(comfy, ignore_errors=True)
    (comfy / "comfy_extras").mkdir(parents=True)
    (comfy / "nodes.py").write_text("NODE_CLASS_MAPPINGS = {" + ", ".join(f'"{n}": 1' for n in CORE) + "}\n")
    for folder, name, size in MODELS:
        p = comfy / "models" / folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pass
        if os.name == "nt":  # without this NTFS gives the file its whole size on disk
            subprocess.run(["fsutil", "sparse", "setflag", str(p)], check=True, capture_output=True)
        os.truncate(p, size)
    return comfy


def workflow() -> dict:
    def node(i, t, w, props=None):
        return {"id": i, "type": t, "widgets_values": w, "properties": props or {"cnr_id": "comfy-core"}}
    return {"nodes": [
        node(1, "UNETLoader", ["flux1-schnell.safetensors", "default"]),
        node(2, "DualCLIPLoader", ["clip_l.safetensors", "t5xxl_fp8_e4m3fn.safetensors", "flux", "default"]),
        node(3, "VAELoader", ["ae.safetensors"]),
        node(4, "CLIPTextEncode", ["a lighthouse on a cliff at dawn, film photo"]),
        node(5, "EmptyLatentImage", [1024, 1024, 1]),
        node(6, "KSampler", [42, "fixed", 4, 1.0, "euler", "simple", 1.0]),
        node(7, "VAEDecode", []),
        node(8, "UpscaleModelLoader", ["4x-UltraSharp.pth"]),
        node(9, "ImageUpscaleWithModel", []),
        node(10, "Image Comparer (rgthree)", [], {"cnr_id": "rgthree-comfy", "ver": "1.0.0", "aux_id": "rgthree/rgthree-comfy"}),
        node(11, "SaveImage", ["flux-schnell"]),
    ], "links": [], "version": 0.4}


def isolate(root: Path) -> None:
    """A fresh profile for the app: no real Hugging Face login, launcher profiles or cache."""
    if os.name == "nt":  # pathlib would turn a subst drive back into the folder behind it, which names the Windows user
        import ntpath

        os.path.realpath = ntpath.realpath = lambda p, **_: ntpath.abspath(p)
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", os.path.join(os.environ["LOCALAPPDATA"], "ms-playwright"))
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "XDG_CACHE_HOME"):
        os.environ.pop(key, None)
    for key, folder in (("USERPROFILE", "home"), ("HOME", "home"), ("APPDATA", "appdata"),
                        ("LOCALAPPDATA", "localappdata"), ("HF_HOME", "hf")):
        shutil.rmtree(root / folder, ignore_errors=True)
        (root / folder).mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(root / folder)


def shoot(page, path: Path) -> None:
    from PIL import Image

    text = page.evaluate("() => document.body.innerText + [...document.querySelectorAll('input:not([type=file])')]"
                         ".map((i) => i.value).join(' ')")
    bad = [w for w in ("\\Users\\", "/Users/", "/home/", "AppData", "worktrees", "request limit") if w.lower() in text.lower()]
    if bad:
        raise RuntimeError(f"{path.name}: the page shows {bad}")
    page.evaluate("() => document.activeElement && document.activeElement.blur()")
    page.wait_for_timeout(300)
    page.screenshot(path=str(path))
    Image.open(path).convert("RGB").save(path, optimize=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="R:\\web\\wf" if os.name == "nt" else "/tmp/rulz-shots")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    root = Path(a.root)
    own_folder(root)
    free_port(PORT)
    isolate(root)
    atexit.register(shutil.rmtree, root / "ComfyUI", True)  # its sparse files would count as 27 GB in a copy
    comfy = make_comfy(root)
    wf = root / "flux-schnell-upscale.json"
    wf.write_text(json.dumps(workflow(), indent=1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(APP))
    os.environ["COMFYUI_DIR"] = str(comfy)
    os.environ["WF2BUCKET_CACHE"] = str(root / "cache")
    import uvicorn
    from wf2bucket import app as appmod, bucket
    bucket.whoami = lambda token: {"name": "demo-user", "type": "user"}
    bucket.bucket_exists = lambda api, bid: False

    server = uvicorn.Server(uvicorn.Config(appmod.app, host="127.0.0.1", port=PORT, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)

    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1280, "height": 800}, device_scale_factor=1)
        page.goto(f"http://127.0.0.1:{PORT}/")
        page.click("#btnWho")
        page.wait_for_function("document.getElementById('who').textContent.includes('demo-user')")
        page.set_input_files("#file", str(wf))
        page.fill("#bucket", "flux-schnell-pod")
        page.click("#btnAnalyze")
        page.wait_for_selector("#result:not(.hidden)", timeout=180_000)
        # The VAE goes up from this PC, so the plan shows both ways, whatever the Hub search finds that day.
        row = page.locator("#models tr", has_text="ae.safetensors")
        pick = row.locator("select").last
        pick.select_option(label=next(t for t in pick.locator("option").all_inner_texts() if t.startswith("Upload from local")))
        page.wait_for_timeout(500)
        shoot(page, out / "01-models.png")
        # Start at the "3. Models" card, just below the top edge, so no line is cut.
        page.evaluate("window.scrollTo(0, document.getElementById('models').closest('section')"
                      ".getBoundingClientRect().top + scrollY - 12)")
        page.wait_for_timeout(300)
        shoot(page, out / "02-models-and-packs.png")
        page.click("#btnPlan")
        page.wait_for_function("!document.getElementById('btnBuild').disabled || document.getElementById('planStatus').className.includes('err')",
                               timeout=60_000)
        if page.is_disabled("#btnBuild"):
            raise RuntimeError("no plan: " + page.inner_text("#planStatus"))
        page.evaluate("window.scrollTo(0, document.getElementById('btnPlan').getBoundingClientRect().top + scrollY - 60)")
        page.wait_for_timeout(300)
        shoot(page, out / "03-plan.png")
        browser.close()
    server.should_exit = True
    print("wrote", ", ".join(sorted(p.name for p in out.glob("0*.png"))), "to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
