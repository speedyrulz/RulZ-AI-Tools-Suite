"""Screenshots of the RulZ LLM Trainer WebUI (catalog gallery and README pictures), on made-up demo content.

    python -B capture_llm_trainer.py --work R:\\llm-trainer --out R:\\out\\llm-trainer --port 7893

Everything is made here, with the standard library only: a finished 75-step run ("demo-qwen3-8b-chat": a status.json in
the trainer's format with loss and held-out curves drawn from random numbers, placeholder checkpoints and a placeholder
export, a train.log in the trainer's own line format), a shorter stopped run, and the results of a data check, a fit
estimate and a fit check as the WebUI's helper jobs write them (report.json, plan.json, fit.json, with their job records
in the scratch app folder). No dataset, model or run of the user appears, and no training, data check or fit check is
started, so no GPU work happens.

The WebUI is started on that content with the app folder's own Python (it needs nicegui, torch and PyYAML; this
script itself only needs Playwright and Chrome) with RULZLLM_APP_DIR and APPDATA pointing into --work, so neither the
app folder's settings nor LLM Suite's settings are read or written, and CUDA_VISIBLE_DEVICES=-1, so the process never
looks at a GPU (the Train page's GPU line, which would read "No CUDA GPU found", is above the part of the page the
picture shows). Playwright drives Chrome (headless, device scale 1, 1600 wide: 960 high, 1240 for the two Monitor
pictures so the charts are in them) and the WebUI is stopped at the end.

--work must be a new folder. It writes 01-monitor, 02-data, 03-train, 04-export and 05-monitor-light to --out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

SUITE = Path(__file__).resolve().parents[2]
APP = SUITE / "apps" / "rulz-llm-trainer"
DEFAULT_PY = APP / ".venv" / "Scripts" / "python.exe"

RUN = "demo-qwen3-8b-chat"
STEPS = 75
EVAL_EVERY = 25
SEC_PER_STEP = 30.3  # 16384 tokens per step at about 540 tokens per second
TOKENS_PER_STEP = 16384
LR_PEAK = 1e-4
WARMUP = 5
CARD = "NVIDIA GeForce RTX 5060 Ti"


def lr_at(step: int) -> float:
    if step <= WARMUP:
        return LR_PEAK * step / WARMUP
    prog = (step - WARMUP) / (STEPS - WARMUP)
    return 1e-6 + (LR_PEAK - 1e-6) * 0.5 * (1 + math.cos(math.pi * prog))


def loss_curve(rng: random.Random, steps: int) -> list[float]:
    out = []
    for s in range(1, steps + 1):
        base = 0.60 + 0.46 * math.exp(-s / 16.0) + 0.04 * math.exp(-s / 60.0)
        noise = rng.gauss(0, 0.012 + 0.05 * math.exp(-s / 22.0))
        bump = rng.random() * 0.05 if rng.random() < 0.05 else 0.0  # the odd harder batch
        out.append(round(base + noise + bump, 4))
    out[0] = 1.052
    return out


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(data, indent=2).encode("utf-8"))


# ---- the demo workspace -------------------------------------------------------------------------------------------

def checkpoint(job: Path, step: int) -> str:
    folder = job / "checkpoints" / f"step-{step}"
    folder.mkdir(parents=True)
    (folder / "adapter_model.safetensors").write_bytes(b"demo placeholder, not a model\n")
    (folder / "trainer_state.json").write_bytes(json.dumps({"step": step}).encode("utf-8"))
    return f"checkpoints/step-{step}"


def base_status(job: Path, state: str, step: int, steps: int, losses: list[float], held_out: list, started: float,
                updated: float) -> dict:
    return {
        "version": 1, "job": job.name, "state": state, "step": step, "steps": steps, "epoch": round(step / steps * 2.0, 2),
        "loss": losses[step - 1], "avg_loss": round(sum(losses[max(0, step - 20):step]) / min(20, step), 4),
        "lr": lr_at(step), "grad_norm": 0.418, "tokens_per_s": 541.6, "eta_seconds": None,
        "losses": [[i + 1, v] for i, v in enumerate(losses[:step])], "held_out": held_out,
        "vram_peak_gb": 12.63, "vram_peak_reserved_gb": 14.1, "vram_step_gb": 12.41, "vram_predicted_peak_gb": 13.92,
        "vram_limit": {"limit_gb": 14.8, "card_gb": 15.9}, "kept_blocks": 2, "kept_source": "auto",
        "data": {"train": 176, "held_out": 21, "turns": {"total": 3412, "trained": 2904}},
        "train_samples": 176, "held_out_samples": 21,
        "started": started, "updated": updated, "error": None,
    }


def build_main_run(output: Path) -> None:
    job = output / RUN
    job.mkdir(parents=True)
    rng = random.Random(2026)
    losses = loss_curve(rng, STEPS)
    held = [[0, 1.312], [25, 0.987], [50, 0.912], [75, 0.884]]
    now = time.time()
    started = now - 2400 - 600
    updated = now - 600
    checkpoints = [checkpoint(job, s) for s in (25, 50, 75)]
    export = job / "export"
    (export / "peft").mkdir(parents=True)
    (export / "peft" / "adapter_config.json").write_bytes(b'{"demo": true}\n')
    (export / "peft" / "adapter_model.safetensors").write_bytes(b"demo placeholder, not a model\n")
    gguf = export / f"{RUN}-step75-lora-f32.gguf"
    gguf.write_bytes(b"GGUF" + b"\0" * 64)
    check = {"passed": True, "gap": 2.3e-4, "G": 2.1e-4, "effect": 2.74, "gap_limit": 4.2e-4, "effect_min": 2.1e-2}
    write_json(export / "logits_check.json", check)
    status = base_status(job, "done", STEPS, STEPS, losses, held, started, updated)
    status.update(checkpoints=checkpoints, logits_check=check, started=started, updated=updated,
                  exports={"peft": "export/peft", "gguf": f"export/{gguf.name}",
                           "logits_check": "export/logits_check.json"})
    write_json(job / "status.json", status)

    def stamp(t: float) -> str:
        return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S,") + f"{int(t * 1000) % 1000:03d}"

    lines = []
    t = started + 5

    def say(msg: str, dt: float = 0.4) -> None:
        nonlocal t
        t += dt
        lines.append(f"{stamp(t)} INFO {msg}")

    say("RulZ LLM Trainer 0.1.0: starting run " + RUN + " in output on " + CARD)
    say("memory.vram_limit_gb: this process may use 14.80 of the card's 15.93 GiB (fraction 0.9291)")
    say("Preparing the data (2 sources, max 16384 tokens)", 2)
    say("Data: 214 rows read, 205 kept, 9 refused, 31 cut, 8 dropped; 176 train / 21 held out samples", 11)
    say("  refused 6: bad_tool_call_arguments", 0.01)
    say("Plan: 75 steps (38 per epoch, epochs 2.0, max_steps None), up to 16384 tokens per step", 0.1)
    say("LoRA: 252 modules, rank 16, alpha 32.0, 43.6M trainable parameters (fp32); int8 on cuda:0", 24)
    say("keep_blocks auto: 2 of 36 layers keep their activations at 16384 tokens (measured)", 38)
    for step in range(1, STEPS + 1):
        if step == 1:
            say("Held-out loss at step 0: 1.3120 (21 samples, 118,402 tokens, 41.2 s)", 41)
        t_step = SEC_PER_STEP + rng.uniform(-0.6, 0.6)
        say(f"step {step}/{STEPS}  epoch {step / STEPS * 2:.2f}  loss {losses[step - 1]:.4f}  lr {lr_at(step):.3e}  "
            f"grad {0.3 + rng.random() * 0.25:.3f}  16384 tok (11902 trained)  {16384 / t_step:.1f} tok/s  "
            f"peak 12.41 GiB (reserved 14.10)", t_step)
        if step % EVAL_EVERY == 0:
            say(f"Held-out loss at step {step}: {dict((a, b) for a, b in held)[step]:.4f} (21 samples, 118,402 tokens, "
                f"40.8 s)", 41)
            say(f"Checkpoint checkpoints/step-{step}", 6)
    say("Exporting step 75: PEFT folder, GGUF adapter, logits check", 3)
    say("Logits check passed: the GGUF adapter matches the trained adapter.", 190)
    say("Run done at step 75 of 75", 1)
    (job / "train.log").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def build_stopped_run(output: Path) -> None:
    job = output / "demo-qwen3-8b-short"
    job.mkdir(parents=True)
    rng = random.Random(7)
    losses = loss_curve(rng, STEPS)[:30]
    now = time.time()
    started = now - 86400 - 2400
    updated = now - 86400
    status = base_status(job, "stopped", 30, STEPS, losses, [[0, 1.312], [25, 0.991]], started, updated)
    status.update(checkpoints=[checkpoint(job, 25), checkpoint(job, 30)], stop_reason="STOP file", exports={})
    write_json(job / "status.json", status)
    (job / "train.log").write_bytes(b"demo run stopped by hand\n")


def build_checks(work: Path, output: Path, app: Path) -> None:
    now = time.time()
    data_src = work / "data"
    data_src.mkdir()
    sessions, chats = data_src / "agent-sessions.jsonl", data_src / "notes-chat.jsonl"
    sessions.write_bytes(b"{}\n")
    chats.write_bytes(b"{}\n")
    # data check
    d = output / "_checks" / "data-20261203-101500"
    buckets = []
    counts = [10, 20, 28, 34, 36, 30, 24, 15]
    for i, c in enumerate(counts):
        buckets.append({"from": i * 2048, "to": (i + 1) * 2048, "count": c})
    buckets.append({"from": 16384, "to": None, "count": 8})
    report = {
        "settings": {}, "held_out": {},
        "sources": [
            {"file": sessions.name, "path": str(sessions), "kind": "re", "read": 188, "kept": 182, "train": 156,
             "held_out": 17},
            {"file": chats.name, "path": str(chats), "kind": "chat", "read": 26, "kept": 23, "train": 20,
             "held_out": 4}],
        "total": {"read": 214, "kept": 205, "samples": 197, "cut": 31, "middle_dropped": 0, "dropped": 8, "train": 176,
                  "held_out": 21, "refused": {"bad_tool_call_arguments": 6, "no_assistant_turn": 3},
                  "turns": {"total": 3412, "trained": 2904, "not_prefix_stable": 410, "cut_off": 98},
                  "tokens": {"total": 1845000, "trained": 1310000},
                  "lengths": {"min": 612, "median": 7940, "p90": 15210, "max": 16384},
                  "histogram": {"limit": 16384, "over_limit": 8, "buckets": buckets}},
        "fingerprint": hashlib.sha256(b"rulz llm trainer demo data").hexdigest()}
    write_json(d / "report.json", report)
    write_json(app / ".webui_prep_job.json", {"pid": 0, "job_dir": str(d), "started": now - 300, "mode": "start",
                                              "exit_code": 0, "ended": now - 240})
    # fit estimate
    p = output / "_checks" / "plan-20261203-101800"
    plan = {"ok": True, "family": "qwen3", "layers": 36, "hidden": 4096, "params_b_text": 8.19, "max_tokens": 16384,
            "base_format": "int8", "budget_gb": 14.8, "budget_source": "memory.vram_limit_gb",
            "per_format": {
                "int8": {"weights_gb": 8.79, "peak_gb_estimate": 12.46, "card_gb_estimate": 13.47,
                         "pinned_ram_gb": 4.5, "fits_one_card": True},
                "bf16": {"weights_gb": 15.26, "peak_gb_estimate": 18.92, "card_gb_estimate": 20.35,
                         "pinned_ram_gb": 4.5, "fits_one_card": False}},
            "suggestion": {"base_format": "int8", "max_tokens": 16384, "fits": True, "reason": "fits"},
            "cards": [{"index": 0, "name": CARD, "total_gb": 15.9, "free_gb": 15.1, "fits": {"bf16": False, "int8": True}}],
            "confidence": "medium", "note": "estimate; Check fit on the GPU measures it"}
    write_json(p / "plan.json", plan)
    write_json(app / ".webui_plan_job.json", {"pid": 0, "job_dir": str(p), "started": now - 120, "mode": "start",
                                              "exit_code": 0, "ended": now - 119})
    # fit check
    f = output / "_checks" / "fit-20261203-102000"
    fit = {"fits": True, "card": CARD, "free_gb": 15.1, "vram_limit_gb": 14.8, "capacity_gb": 14.8, "kept_blocks": 2,
           "peak_gb": 12.63, "peak_reserved_gb": 14.1, "seconds_per_step": 30.3, "tokens": TOKENS_PER_STEP,
           "advice": ["Fits with 2.2 GiB to spare."]}
    write_json(f / "fit.json", fit)
    write_json(app / ".webui_fit_job.json", {"pid": 0, "job_dir": str(f), "started": now - 60, "mode": "start",
                                             "exit_code": 0, "ended": now - 20})


def build_workspace(work: Path) -> tuple[Path, Path]:
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"{work} is not empty: --work must be a new folder")
    app, output = work / "app", work / "output"
    app.mkdir(parents=True)
    output.mkdir()
    build_main_run(output)
    build_stopped_run(output)
    build_checks(work, output, app)
    models = work / "llm-suite" / "models"
    models.mkdir(parents=True)
    write_json(work / "appdata" / "RulZ LLM Suite" / "settings.json", {"modelsDir": str(models)})
    write_json(app / ".webui_settings.json", {"theme": "dark", "output_dir": str(output), "llama_cpp_dir": "",
                                              "models_dir": ""})
    return app, work / "appdata"


# ---- the WebUI and the browser ------------------------------------------------------------------------------------

def start_webui(py: Path, app_dir: Path, appdata: Path, port: int, log_path: Path) -> subprocess.Popen:
    env = {**os.environ, "RULZLLM_APP_DIR": str(app_dir), "APPDATA": str(appdata), "CUDA_VISIBLE_DEVICES": "-1",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
    env.pop("HF_TOKEN", None)
    log = open(log_path, "wb")
    proc = subprocess.Popen([str(py), "-B", str(APP / "webui.py"), "--host", "127.0.0.1", "--port", str(port)],
                            cwd=str(APP), env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(120):
        if proc.poll() is not None:
            raise SystemExit(f"the WebUI ended early (exit {proc.returncode}): see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/rulz-ping", timeout=2) as r:
                if r.status == 200:
                    return proc
        except OSError:
            pass
        time.sleep(0.5)
    proc.kill()
    raise SystemExit("the WebUI did not answer in time")


def stop_webui(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass


CLEAN = "document.querySelectorAll('.q-notification').forEach(n => n.remove()); 'ok'"
SHORT, TALL = 960, 1240


def capture(base: str, out: Path, work: Path) -> None:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--hide-scrollbars", "--disable-gpu"])
        ctx = browser.new_context(viewport={"width": 1600, "height": 960}, device_scale_factor=1,
                                  color_scheme="dark", accept_downloads=False)
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

        def shot(name: str) -> None:
            page.evaluate(CLEAN)
            page.mouse.move(5, 5)
            page.wait_for_timeout(400)
            page.screenshot(path=str(out / name), full_page=False)
            print("saved", out / name)

        def scroll_to_card(title: str, offset: int = 64) -> None:
            page.evaluate("""([title, offset]) => {
                const t = [...document.querySelectorAll('.rz-card-title')].find(e => e.textContent.trim() === title);
                const card = t.closest('.rulz-card');
                window.scrollTo(0, card.getBoundingClientRect().top + window.scrollY - offset);
            }""", [title, offset])
            page.wait_for_timeout(400)

        def monitor_ready() -> None:
            page.set_viewport_size({"width": 1600, "height": TALL})
            page.goto(base + "/monitor", wait_until="load")
            page.wait_for_function(f"document.body.innerText.includes('{RUN}') && "
                                   "document.body.innerText.includes('Step 75 of 75') && "
                                   "document.querySelectorAll('canvas').length >= 2", timeout=30000)
            page.wait_for_timeout(1500)

        # 1. Monitor of the finished run
        monitor_ready()
        shot("01-monitor.png")

        page.set_viewport_size({"width": 1600, "height": SHORT})

        # 2. Data: the model and the sources filled in, the check's report and histogram below
        page.goto(base + "/data", wait_until="load")
        page.get_by_label("Model", exact=True).fill("Qwen/Qwen3-8B")
        page.get_by_label("File or folder").first.fill(str(work / "data" / "agent-sessions.jsonl"))
        page.wait_for_function("document.body.innerText.includes('Data fingerprint')", timeout=30000)
        page.wait_for_timeout(1200)
        scroll_to_card("Check data", 62)
        shot("02-data.png")

        # 3. Train: a run name, the estimate and the measured fit below
        page.goto(base + "/train", wait_until="load")
        page.get_by_label("Run name").fill("demo-qwen3-8b-agent")
        page.wait_for_function("document.body.innerText.includes('Fits with 2.2 GiB to spare')", timeout=30000)
        page.wait_for_timeout(500)
        scroll_to_card("Does it fit?", 62)
        shot("03-train.png")

        # 4. Export: the finished run, its export and the logits check
        page.goto(base + "/export", wait_until="load")
        page.wait_for_function("document.body.innerText.includes('Logits check passed')", timeout=30000)
        page.wait_for_timeout(800)
        shot("04-export.png")

        # 5. Monitor in the light look (the toggle in the top bar saves the look in the workspace's settings)
        monitor_ready()
        page.locator("button:has(i:text('light_mode'))").first.click()
        page.wait_for_timeout(1500)
        page.mouse.move(100, 500)
        page.wait_for_timeout(1000)
        shot("05-monitor-light.png")

        if errors:
            print("browser errors:", *errors, sep="\n  ")
        browser.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--work", default=r"R:\llm-trainer", help="new folder for the demo data and the app settings")
    ap.add_argument("--out", default=r"R:\out\llm-trainer", help="where the PNGs go")
    ap.add_argument("--port", type=int, default=7893)
    ap.add_argument("--webui-python", default=str(DEFAULT_PY), help="the Python that starts the WebUI (the app's venv)")
    args = ap.parse_args()
    work, out = Path(args.work), Path(args.out)
    app_dir, appdata = build_workspace(work)
    print("demo workspace in", work)
    proc = start_webui(Path(args.webui_python), app_dir, appdata, args.port, work / "webui.log")
    try:
        capture(f"http://127.0.0.1:{args.port}", out, work)
    finally:
        stop_webui(proc)


if __name__ == "__main__":
    main()
