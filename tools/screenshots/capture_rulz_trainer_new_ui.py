r"""The four pictures of RulZ AI Trainer's new UI (/app/): 08 rail and Runs, 09 Guided, 10 All settings, 11 a run's page.

    python -B capture_rulz_trainer_new_ui.py --app <clean copy of apps\RulzTrainer> --venv-python <the app's python>
        --work R:\trainer\newui --out R:\trainer\out

Needs Python with Pillow and Playwright (the chrome channel, headless). --work must be a new folder. Two servers, both
on the committed web/dist and stopped at the end:

- scripts/demo_runs.py serve (the real API over a demo folder under --work): Guided and All settings. This PC's
  memory and disk are made up (rulz_trainer_fake_pc.py).
- web/dev/mock-server.mjs (made-up runs, GPUs and a running job): Runs and the run page. A copy of it is run, with the
  fixture runs' names made neutral, and with drawn pictures for its samples and probes (MOCK_IMG).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

from demo_guard import free_port

HERE = Path(__file__).resolve().parent
MOCK_PORT, DEMO_PORT = 8791, 7871
# demo_vast.py imports test modules, which import pytest only for their fixtures; the app's venv has no pytest
WITH_PYTEST_STUB = """import runpy, sys, types
from pathlib import Path
stub = types.ModuleType("pytest")
stub.fixture = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
stub.mark = types.SimpleNamespace(parametrize=lambda *a, **k: (lambda f: f), skipif=lambda *a, **k: (lambda f: f))
sys.modules.setdefault("pytest", stub)
# this PC's memory and disk are made up, and there is no nvidia-smi: the rail then shows no GPU meters
tools, app = sys.argv.pop(1), sys.argv.pop(1)
sys.path.insert(0, tools)
import rulz_trainer_fake_pc
rulz_trainer_fake_pc.fake(Path(app), gpus=False)
script = sys.argv.pop(1)
sys.path.insert(0, str(Path(script).parent))
runpy.run_path(script, run_name="__main__")
"""
PICTURES = (4013, 4022, 4028, 4037, 4040, 4052, 4056, 4062, 4070, 4077, 4083, 4090)  # mock-server.mjs imgNames()


def wait_for(url: str, proc: subprocess.Popen, seconds: int = 120) -> None:
    end = time.time() + seconds
    while time.time() < end:
        if proc.poll() is not None:
            sys.exit(f"the server for {url} ended with {proc.returncode}")
        try:
            urllib.request.urlopen(url, timeout=2).read()
            return
        except OSError:
            time.sleep(0.5)
    sys.exit(f"no answer from {url}")


def stop(proc: subprocess.Popen) -> None:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("app", "venv-python", "work", "out"):
        ap.add_argument("--" + name, required=True)
    a = ap.parse_args()
    app, work, out = Path(a.app), Path(a.work), Path(a.out)
    for port in (MOCK_PORT, DEMO_PORT):
        free_port(port)
    work.mkdir(parents=True)
    out.mkdir(parents=True, exist_ok=True)

    drawn, images = work / "drawn", work / "mockimg"
    subprocess.run([sys.executable, "-B", str(HERE / "make_demo_images.py"), str(drawn), "--count", str(len(PICTURES)),
                    "--seed", "23", "--names", "dataset", "--size", "480"], check=True, capture_output=True)
    images.mkdir()
    for n, path in zip(PICTURES, sorted(drawn.glob("*.jpg"))):
        shutil.copyfile(path, images / f"IMG_{n}.jpg")

    mock = work / "mock"
    shutil.copytree(app / "web" / "dist", mock / "dist")
    (mock / "dev").mkdir()
    source = (app / "web" / "dev" / "mock-server.mjs").read_text(encoding="utf-8")
    (mock / "dev" / "mock-server.mjs").write_text(source.replace("elena", "demo"), encoding="utf-8")

    # a user folder of the servers' own, so that nothing under the real one is read; no key of the environment goes in
    home = work / "home"
    home.mkdir()
    env = {**os.environ, "USERPROFILE": str(home), "HOME": str(home), "APPDATA": str(home / "AppData" / "Roaming"),
           "LOCALAPPDATA": str(home / "AppData" / "Local"), "HF_HOME": str(home / "hf"), "CUDA_VISIBLE_DEVICES": "-1",
           "HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": "", "VAST_API_KEY": "", "CIVITAI_TOKEN": "", "PYTHONUTF8": "1"}
    (work / "serve.py").write_text(WITH_PYTEST_STUB, encoding="utf-8")

    servers = []
    try:
        servers.append(subprocess.Popen(["node", str(mock / "dev" / "mock-server.mjs"), "normal", str(MOCK_PORT)],
                                        env={**env, "MOCK_IMG": str(images)}, stdout=subprocess.DEVNULL))
        wait_for(f"http://127.0.0.1:{MOCK_PORT}/app/", servers[-1])
        demo = [a.venv_python, "-B", str(work / "serve.py"), str(HERE), str(app), str(app / "scripts" / "demo_runs.py")]
        subprocess.run([*demo, "build", str(work / "demo")], env=env, check=True, capture_output=True)
        # without its queued and running LoRA tests: they hold the (made-up) GPUs, and Train would say "Not started"
        tests = json.loads((work / "demo" / "demo.json").read_text(encoding="utf-8"))["tests"]
        for name in ("running", "queued"):
            shutil.rmtree(work / "demo" / "output" / "_tests" / tests[name])
        with open(work / "demo.log", "wb") as log:
            servers.append(subprocess.Popen([*demo, "serve", str(work / "demo"), "--port", str(DEMO_PORT)],
                                            env=env, stdout=log, stderr=log))
        wait_for(f"http://127.0.0.1:{DEMO_PORT}/app/", servers[-1])

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu", "--hide-scrollbars"])

            def shot(name: str, port: int, path: str, height: int, steps=()) -> None:
                context = browser.new_context(viewport={"width": 1440, "height": height}, device_scale_factor=2,
                                              color_scheme="dark")
                context.add_init_script("localStorage.setItem('rulz.firstrun', '1');"
                                        "localStorage.setItem('rulz.theme', 'dark')")
                page = context.new_page()
                page.goto(f"http://127.0.0.1:{port}{path}")
                page.wait_for_timeout(3500)
                for step in steps:
                    step(page)
                    page.wait_for_timeout(1200)
                page.mouse.move(1438, height - 2)
                page.evaluate("document.activeElement && document.activeElement.blur()")
                page.wait_for_timeout(800)
                page.screenshot(path=str(out / name))
                print(name, page.url)
                context.close()

            def button(text: str):
                return lambda page: page.get_by_role("button", name=text).first.click()

            def tab(text: str):
                return lambda page: page.get_by_text(text, exact=True).first.click()

            # the draft of the two Train pictures, set on the page as a user would (the server keeps it)
            context = browser.new_context(viewport={"width": 1440, "height": 960})
            context.add_init_script("localStorage.setItem('rulz.firstrun', '1')")
            page = context.new_page()
            page.goto(f"http://127.0.0.1:{DEMO_PORT}/app/")
            page.wait_for_timeout(3500)
            page.get_by_role("button", name="Character / person").first.click()
            page.wait_for_timeout(1500)
            page.get_by_role("checkbox", name="demo-anna").check()
            page.wait_for_timeout(2500)
            context.close()

            shot("08-new-ui-rail.png", MOCK_PORT, "/app/runs", 768)
            shot("11-new-ui-run-page.png", MOCK_PORT, "/app/runs/history%3Ademo_keel_r32-20261208-091200", 1080)
            shot("09-new-ui-guided.png", DEMO_PORT, "/app/", 864, (tab("Guided"),))
            shot("10-new-ui-all-settings.png", DEMO_PORT, "/app/", 1080,
                 (tab("All settings"), tab("Training"), tab("Length and learning rate")))
            browser.close()
    finally:
        for proc in servers:
            stop(proc)


if __name__ == "__main__":
    main()
