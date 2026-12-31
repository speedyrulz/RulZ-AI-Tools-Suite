"""Screenshots of RulZ Model Quantization Optimizer for catalog/quantization-optimizer/screenshots/ and the app's
docs/screenshots/.

    python -B tools/screenshots/capture_quantization_optimizer.py --root R:\\web

Needs Python Playwright (with its Chromium) and nothing else. Windows only: it expects --root on a short drive (subst).

Demo content only. A copy of the app is made under --root (so every path in the pictures starts there) and served with
a fresh data folder, an empty user profile, empty keys and a fake ComfyUI folder. The jobs are stand-ins that print the
log lines of a real run: nothing is loaded, rented, downloaded or looked up, and the graphics card list is only read.
"""
import argparse
import json
import ntpath
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from demo_guard import own_folder

# pathlib would turn a subst drive back into the folder behind it, which names the Windows user.
os.path.realpath = ntpath.realpath = lambda p, **_: ntpath.abspath(p)

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "apps" / "RulZ-Model-Quantization-Optimizer"
OUTS = [REPO / "catalog" / "quantization-optimizer" / "screenshots", APP / "docs" / "screenshots"]
PORT = 8871  # never the app's own 8765: a copy of the app may be running there

MODELS = ["diffusion_models/flux2klein/flux-2-klein-9b.safetensors",
          "text_encoders/qwen3-8b-heretic-v1.4_klein9b_int8_convrot.safetensors", "vae/flux2-vae_small.safetensors"]

FAKE = r'''"""Stand-in for mqo.cli.main: prints the log lines of a real job and waits."""
import sys
import time


def say(*lines):
    for line in lines:
        print(line, flush=True)


def main(argv):
    command = argv[0] if argv[0] in ("run", "verify") else argv[1]
    if "--dry-run" in argv:
        say("Offer 31337: RTX 5090, $0.418/hour; estimate 1.38 hours, $0.58 (limit $2.50)")
        return 0
    if any("qwen" in a for a in argv):
        say("Offer 31337: RTX 5090, $0.418/hour; estimate 1.38 hours, $0.58 (limit $2.50)",
            "Vast instance 29814455 created (mqo-qwen-image-2.1-turbo-3f9a1c2e)",
            *[f"[mqo] step: {w}" for w in ("waiting for the machine", "connecting", "installing",
                                           "downloading model files", "testing")],
            "[mqo] 480 quantizable layers in qwen_image_2.1_turbo_bf16.safetensors",
            *[f"[mqo] calibration run {i}/6 seed={10 + i}" for i in range(1, 7)],
            "[mqo] model-output test: group targets, formats ['int8_convrot', 'w6a8', 'nvfp4']",
            *[f"[mqo] measured {i}/480 layers" for i in range(20, 221, 20)])
    else:
        say("[mqo] 288 quantizable layers in flux-2-klein-9b.safetensors",
            *[f"[mqo] calibration run {i}/8 seed={i}" for i in range(1, 4)])
    time.sleep(900)
    return 0
'''


def setup(root: Path) -> dict:
    """Fresh folders, a copy of the app and the demo job files. Returns the paths."""
    work = root / "mqo"
    own_folder(work)
    shutil.rmtree(work, ignore_errors=True)
    own_folder(work)
    app = work / "RulZ AI Tools" / "RulZ Model Quantization Optimizer"
    for part in ("mqo", "dashboard", "examples"):
        shutil.copytree(APP / part, app / part, ignore=shutil.ignore_patterns("__pycache__"))
    comfy = work / "ComfyUI"
    (comfy / "comfy").mkdir(parents=True)
    (comfy / "main.py").write_text("")
    header = json.dumps({"double_blocks.0.img_attn.qkv.weight":
                         {"dtype": "BF16", "shape": [64, 64], "data_offsets": [0, 8192]}}).encode()
    for name in MODELS:  # header-only stand-ins for the files the example workflow names
        path = comfy / "models" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(8192))
    (work / "fake").mkdir()
    (work / "fake" / "fake_jobs.py").write_text(FAKE, encoding="utf-8")
    jobs = work / "jobs"
    jobs.mkdir()
    for name, example in (("flux2-klein-9b-mix", "flux2-klein-9b"), ("qwen-image-2.1-turbo", "qwen-image-2.1-turbo")):
        shutil.copy(app / "examples" / example / "job.json", jobs / f"{name}.json")
        shutil.copy(app / "examples" / example / "workflow_api.json", jobs / "workflow_api.json")
    (jobs / "recipe.json").write_text("{}")
    for folder in ("home", "appdata", "localappdata", "data"):
        (work / folder).mkdir()
    browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or os.path.join(os.environ["LOCALAPPDATA"], "ms-playwright")
    os.environ.update({
        "PLAYWRIGHT_BROWSERS_PATH": browsers,
        "USERPROFILE": str(work / "home"), "HOME": str(work / "home"), "APPDATA": str(work / "appdata"),
        "LOCALAPPDATA": str(work / "localappdata"), "HF_HOME": str(work / "home" / "hf"),
        "VAST_API_KEY": "", "HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": "", "CIVITAI_TOKEN": "",
        "MQO_APP_DATA": str(work / "data"), "MQO_COMFY_ROOT": str(comfy), "MQO_APP_ENTRY": "fake_jobs:main",
        "PYTHONPATH": str(work / "fake"), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "-1",
    })
    for key in ("HF_TOKEN_PATH", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"):
        os.environ.pop(key, None)
    return {"work": work, "app": app, "jobs": jobs, "data": work / "data", "comfy": comfy}


def start_server(paths: dict):
    sys.path.insert(0, str(paths["app"]))
    from mqo.app import server

    apps = []

    class App(server.App):
        def __init__(self, *args):
            super().__init__(*args)
            apps.append(self)

    server.App = App
    threading.Thread(target=server.serve, args=(PORT,), kwargs={"open_window": False, "data": paths["data"]},
                     daemon=True).start()
    info = paths["data"] / "server.json"
    for _ in range(100):
        if info.is_file() and apps:
            break
        time.sleep(0.1)
    state = json.loads(info.read_text(encoding="utf-8"))
    return apps[0], f"http://127.0.0.1:{state['port']}/#t={state['token']}"


def make_jobs(app, paths: dict) -> dict:
    """A finished dry run, a local run, a verify that waits for it, and a vast.ai run."""
    flux, qwen = (str(paths["jobs"] / f"{n}.json") for n in ("flux2-klein-9b-mix", "qwen-image-2.1-turbo"))
    m = app.manager
    ids = {}
    ids["dry"] = m.submit("run", [qwen, "--dry-run"], job_file=qwen)["id"]
    wait_for(lambda: m.get(ids["dry"])["status"] == "succeeded")
    m.get(ids["dry"])["started"] = m.get(ids["dry"])["ended"] - 2
    for key, command, args, job in (("flux", "run", [flux], flux),
                                    ("verify", "verify", [flux, "--recipe", str(paths["jobs"] / "recipe.json")], flux),
                                    ("qwen", "run", [qwen], qwen)):
        time.sleep(1.1)  # the list is sorted by the time each job was made
        ids[key] = m.submit(command, args, job_file=job, rent_ok=True)["id"]
    wait_for(lambda: "220/480" in (m.data / "jobs" / ids["qwen"] / "log.txt").read_text(encoding="utf-8"))
    wait_for(lambda: "3/8" in (m.data / "jobs" / ids["flux"] / "log.txt").read_text(encoding="utf-8"))
    # The demo jobs print their lines at once: say when each step began, so the step list shows believable times.
    for key, age, begun in (("flux", 410, {"start": 0, "calibrate": 70}),
                            ("qwen", 1825, {"offer": 0, "machine": 6, "connect": 190, "install": 205, "download": 540,
                                            "calibrate": 930, "outputs": 1240, "measure": 1500})):
        rec = m.get(ids[key])
        rec["started"] -= age
        m.detail(ids[key])  # makes the step tracker
        m._trackers[ids[key]].seen = {step: rec["started"] + s for step, s in begun.items()}
    return ids


def wait_for(check, seconds: float = 30) -> None:
    end = time.time() + seconds
    while not check():
        if time.time() > end:
            raise TimeoutError("the demo job did not get there")
        time.sleep(0.2)


def shoot(page, name: str) -> None:
    text = page.evaluate("""() => [document, ...[...document.querySelectorAll('iframe')].map((f) => f.contentDocument)]
        .map((d) => d.body.innerText + [...d.querySelectorAll('input')].map((i) => i.value).join(' ')).join(' ')""")
    bad = [w for w in ("\\Users\\", "/Users/", "AppData", "worktrees", "F:\\", "Restart now") if w.lower() in text.lower()]
    if bad:
        raise RuntimeError(f"{name}: the page shows {bad}")
    page.mouse.move(1439, 899)
    page.evaluate("() => document.activeElement && document.activeElement.blur()")
    page.wait_for_timeout(400)
    from PIL import Image

    first = OUTS[0] / name
    page.screenshot(path=str(first))
    Image.open(first).convert("RGB").save(first, optimize=True)
    for out in OUTS[1:]:
        shutil.copyfile(first, out / name)
    print("wrote", name, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="R:\\web")
    a = ap.parse_args()
    paths = setup(Path(a.root))
    app, url = start_server(paths)
    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(args=["--disable-gpu"])

            def open_page(light: bool = False):
                page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
                if light:
                    page.add_init_script("localStorage.setItem('rulz-mqo-theme', 'light')")
                page.goto(url)
                page.wait_for_selector("#running-card")
                return page

            # The Mix page with its example report, and New job filled in, while nothing runs.
            page = open_page()
            page.click("button.nav[data-page=mix]")
            page.frame_locator("#tools-host iframe").get_by_text("Greedy Mix Optimizer").wait_for()
            page.wait_for_timeout(1500)
            shoot(page, "04-mix.png")
            page.close()

            page = open_page()
            page.click("button.nav[data-page=new]")
            page.get_by_text("Make a model smaller").first.click()
            page.wait_for_timeout(800)
            fill_new_job(page, paths)
            shoot(page, "02-new-job.png")
            page.close()

            ids = make_jobs(app, paths)
            # The same job in both themes, so the two pictures match.
            for name, light in (("01-jobs.png", False), ("03-jobs-light.png", True)):
                page = open_page(light)
                page.wait_for_selector("text=Measuring layers 220/480")
                page.locator(".job-row", has_text="220/480").click()
                page.wait_for_timeout(2500)
                shoot(page, name)
                page.close()
            browser.close()
    finally:
        app.manager.close()  # first: a queued job would start when the one before it is stopped
        for proc in list(app.manager.procs.values()):
            if proc.poll() is None:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    return 0


def fill_new_job(page, paths: dict) -> None:
    """Model, workflow, one test scene and the card of the guide, then back to the top of the page."""
    model = paths["comfy"] / "models" / MODELS[0]
    page.fill('[data-key="model.source"]', model.as_posix())
    page.press('[data-key="model.source"]', "Tab")
    page.select_option("#g-example", label="flux2-klein-9b/workflow_api.json")
    page.click('[data-act="add-scene"]')
    page.locator("#view textarea").first.fill("a red fox standing in fresh snow at dawn, telephoto wildlife photo")
    page.keyboard.press("Tab")
    cards = page.locator('[data-act="gpu"]')
    if cards.count():  # two or more cards: take the second, else the only one is chosen already
        page.click('[data-act="gpu"][data-value="1"]' if cards.count() > 1 else '[data-act="gpu"]')
    page.wait_for_selector("text=Ready to start", timeout=20_000)
    page.evaluate("() => { document.activeElement.blur(); document.querySelectorAll('#page, .page-inner')"
                  ".forEach((e) => e.scrollTop = 0); window.scrollTo(0, 0); }")
    page.wait_for_timeout(800)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # the server thread and the job watcher have nothing to save
