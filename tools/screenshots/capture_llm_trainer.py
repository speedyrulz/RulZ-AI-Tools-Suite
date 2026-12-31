"""Screenshots of the RulZ LLM Trainer WebUI (catalog gallery and README pictures), on made-up demo content.

    python -B capture_llm_trainer.py --work R:\\llm-trainer --out R:\\out\\llm-trainer --port 7893

Everything is made here, with the standard library and the app's own stdlib-only modules (the data check's report is
built from a made-up list of row lengths through rulzllm.data's report and step-plan code): a finished 75-step run ("demo-qwen3-8b-chat": a status.json in
the trainer's format with loss and held-out curves drawn from random numbers, placeholder checkpoints and a placeholder
export, a train.log in the trainer's own line format), a shorter stopped run, and the results of a data check, a fit
estimate and a fit check as the WebUI's helper jobs write them (report.json, plan.json, fit.json, with their job records
in the scratch app folder). No dataset, model or run of the user appears, and no training, data check or fit check is
started, so no GPU work happens.

The WebUI is started on that content with the app folder's own Python (it needs nicegui, torch and PyYAML; this
script itself only needs Playwright, PyYAML and Chrome) with RULZLLM_APP_DIR and APPDATA pointing into --work, so neither the
app folder's settings nor LLM Suite's settings are read or written, and CUDA_VISIBLE_DEVICES=-1, so the process never
looks at a GPU: the app is started with its GPU detection replaced by one made-up card. It also gets a made-up home
folder (so LOCALAPPDATA's GGUF cache, filled with one sparse stand-in file, is a demo one) and a dead proxy.
--work\\audit.log lists what it opened outside the checkout, connected to and ran. Playwright drives Chrome (headless, device scale 1, 1600 wide: 960 high; the two Monitor
pictures end just below the Data card) and the WebUI is stopped at the end.

--work must be a new folder, or one an earlier run made. It writes 01-monitor, 02-data, 03-train, 04-export and 05-monitor-light to --out.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import types
import urllib.request
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True  # the app's modules are imported from the checkout
from demo_guard import MARK, free_port, own_folder
from make_demo_gguf import make_sparse

SUITE = Path(__file__).resolve().parents[2]
APP = SUITE / "apps" / "rulz-llm-trainer"
DEFAULT_PY = APP / ".venv" / "Scripts" / "python.exe"

RUN = "demo-qwen3-8b-chat"
STEPS = 75  # one epoch: the made-up row lengths below give exactly this many steps in the app's step plan
EVAL_EVERY = 25
SEC_PER_STEP = 30.3  # 16384 tokens per step at about 540 tokens per second
TOKENS_PER_STEP = 16384
LR_PEAK = 1e-4
WARMUP = 5
CARD = "NVIDIA GeForce RTX 5060 Ti"  # the card the app's fit estimate was calibrated on
PLAN_CARD = {"index": 0, "name": CARD, "total_gb": 15.93, "used_gb": 0.83, "free_gb": 15.1}
QWEN3_8B = {"model_type": "qwen3", "hidden_size": 4096, "num_hidden_layers": 36, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 12288, "vocab_size": 151936,
            "tie_word_embeddings": False}  # the public model's config.json, the part the estimate reads
DEAD_PROXY = "http://127.0.0.1:7895"  # nothing listens there
FAKE_GPU = ('state.detect_gpu = lambda: {"name": "%s", "gb": 15.9}\n'
            'state.detect_gpus = lambda: [{"index": 0, "name": "%s", "gb": 15.9, "free_gb": 15.1}]') % (CARD, CARD)
VERSION = re.search(r'__version__ = "([^"]+)"', (APP / "rulzllm" / "__init__.py").read_text(encoding="utf-8"))[1]


def lr_at(step: int) -> float:
    """The learning rate of step `step` (1-based), as the trainer's lr_factor gives it for a cosine schedule (copied:
    rulzllm.train imports torch)."""
    i = step - 1
    if i < WARMUP:
        return LR_PEAK * (i + 1) / (WARMUP + 1)
    return LR_PEAK * 0.5 * (1.0 + math.cos(math.pi * (i - WARMUP) / (STEPS - WARMUP)))


def loss_curve(rng: random.Random, steps: int) -> list[float]:
    out = []
    for s in range(1, steps + 1):
        base = 0.60 + 0.46 * math.exp(-s / 16.0) + 0.04 * math.exp(-s / 60.0)
        noise = rng.gauss(0, 0.012 + 0.05 * math.exp(-s / 22.0))
        bump = rng.random() * 0.05 if rng.random() < 0.05 else 0.0  # the odd harder batch
        out.append(round(base + noise + bump, 4))
    out[0] = 1.052
    return out


def split_total(total: int, weights: list[float]) -> list[int]:
    """`total` as whole numbers in proportion to `weights`."""
    out, acc, done = [], 0.0, 0
    scale = total / sum(weights)
    for w in weights:
        acc += w * scale
        out.append(round(acc) - done)
        done += out[-1]
    return out


@functools.lru_cache(maxsize=None)
def demo_data() -> dict:
    """214 made-up rows, counted by the app's own SourceReport / assemble / step_plan / step_shape (no tokenizer, no
    model, no GPU): {report, steps (the step plan: (tokens, trained tokens) per step), held_tokens, refused}."""
    sys.path.insert(0, str(APP))
    from rulzllm import prepare
    from rulzllm.data import cutting, formats, report, step_plan, template

    rng = random.Random(214)
    # per source: rows kept (of which cut at a turn), training / held out, and the refused rows by reason
    specs = [("agent-sessions.jsonl", "re", 174, 31, 156, {formats.REFUSE_BAD_ARGS: 6,
                                                           cutting.REFUSE_LONG_FIRST_TURN: 8}),
             ("notes-chat.jsonl", "chat", 23, 0, 20, {template.SKIP_NO_ASSISTANT: 3})]
    rows = []  # one per kept row
    for si, (_file, kind, kept, cut, train, _refused) in enumerate(specs):
        held = set(rng.sample(range(kept), kept - train))
        cuts = set(rng.sample(range(kept), cut))
        for i in range(kept):
            is_cut = i in cuts
            base = rng.lognormvariate(math.log(5200 if kind == "re" else 2600), 0.62)
            rows.append({"source": si, "held": i in held, "cut": is_cut, "base": base,
                         "length": rng.randrange(12900, 16385) if is_cut else 0})

    def set_lengths(scale: float) -> list[int]:
        for r in rows:
            if not r["cut"]:
                r["length"] = min(16100, max(612, int(r["base"] * scale)))
        return [r["length"] for r in rows if not r["held"]]

    def plan_of(lengths: list[int]) -> list[list[int]]:
        return step_plan([types.SimpleNamespace(input_ids=range(n)) for n in lengths], tokens_per_step=TOKENS_PER_STEP,
                         seed=1234, epoch=0)

    low, high = 0.3, 2.5  # the scale of the uncut rows at which one epoch takes STEPS steps
    for _ in range(60):
        mid = (low + high) / 2
        n = len(plan_of(set_lengths(mid)))
        if n == STEPS:
            break
        low, high = (mid, high) if n < STEPS else (low, mid)
    train_lengths = set_lengths(mid)
    plan = plan_of(train_lengths)
    if len(plan) != STEPS:
        raise SystemExit(f"the demo rows give {len(plan)} steps, not {STEPS}")
    min(rows, key=lambda r: r["length"])["length"] = 612
    next(r for r in rows if r["cut"] and not r["held"])["length"] = TOKENS_PER_STEP  # the fit check's longest sample
    train_lengths = [r["length"] for r in rows if not r["held"]]
    plan = plan_of(train_lengths)
    if len(plan) != STEPS or max(train_lengths) != TOKENS_PER_STEP:
        raise SystemExit(f"the demo rows give {len(plan)} steps, the longest {max(train_lengths)} tokens")

    # assistant turns: 3,412 in all, of them 2,904 trained, 410 not prefix-stable, 98 cut off
    weights = [r["length"] * (1.0 if r["source"] == 0 else 0.35) for r in rows]
    cut_off = iter(split_total(98, [1.0] * sum(r["cut"] for r in rows)))
    unstable = split_total(410, [w if r["source"] == 0 else 0 for w, r in zip(weights, rows)])
    trained = [1 + n for n in split_total(2904 - len(rows), weights)]
    sources = [report.SourceReport(f"data/{f}", f, kind, True) for f, kind, *_ in specs]
    n_trained = []
    for r, t, u in zip(rows, trained, unstable):
        off = next(cut_off) if r["cut"] else 0
        n = r["length"]
        learned = int(n * rng.uniform(0.64, 0.76))
        n_trained.append(learned)
        full = TOKENS_PER_STEP + 300 + int(rng.lognormvariate(math.log(9000), 0.8)) if r["cut"] else n
        enc = cutting.Encoded(input_ids=range(n), labels=[], n_trained=learned,
                              cut=cutting.CUT_AT_TURN if r["cut"] else None, full_length=full,
                              turns_total=t + u + off, turns_trained=t, turns_unstable=u, turns_cut_off=off)
        src = sources[r["source"]]
        src.keep_conversation(enc)
        src.split(r["held"], learned)
    for src, spec in zip(sources, specs):
        for reason, count in spec[5].items():
            for _ in range(count):
                full = None
                if reason == cutting.REFUSE_LONG_FIRST_TURN:
                    full = 17000 + int(rng.lognormvariate(math.log(9000), 0.9))
                elif reason == template.SKIP_NO_ASSISTANT:
                    full = rng.randrange(700, 1900)
                src.refuse(reason, full)
        src.counts["read"] = src.counts["kept"] + sum(src.refused.values())
    result = report.assemble(sources, settings={}, held_out={}, max_tokens=TOKENS_PER_STEP)
    result["step_shape"] = prepare.step_shape(train_lengths, TOKENS_PER_STEP, "one", seed=1234)
    result["fingerprint"] = hashlib.sha256(b"rulz llm trainer demo data").hexdigest()
    train_trained = [t for r, t in zip(rows, n_trained) if not r["held"]]
    return {"report": result,
            "steps": [(sum(train_lengths[i] for i in step), sum(train_trained[i] for i in step)) for step in plan],
            "held_tokens": sum(r["length"] for r in rows if r["held"])}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(data, indent=2).encode("utf-8"))


# ---- the demo workspace -------------------------------------------------------------------------------------------

def checkpoint(job: Path, step: int) -> str:
    folder = job / "checkpoints" / f"step-{step}"
    folder.mkdir(parents=True)
    (folder / "adapter_model.safetensors").write_bytes(b"demo placeholder, not a model\n")
    for name in ("lora.safetensors", "lora_config.json", "optimizer.pt", "rng.pt"):  # a complete checkpoint
        (folder / name).write_bytes(b"demo placeholder, not a model\n")
    (folder / "trainer_state.json").write_bytes(json.dumps({"step": step}).encode("utf-8"))
    return f"checkpoints/step-{step}"


def base_status(job: Path, state: str, step: int, steps: int, losses: list[float], held_out: list, started: float,
                updated: float) -> dict:
    return {
        "version": 1, "job": job.name, "state": state, "step": step, "steps": steps, "epoch": round(step / steps, 2),
        "loss": losses[step - 1], "avg_loss": round(sum(losses[max(0, step - 20):step]) / min(20, step), 4),
        "lr": lr_at(step), "grad_norm": 0.418, "tokens_per_s": round(TOKENS_PER_STEP / SEC_PER_STEP, 1), "eta_seconds": None,
        "losses": [[i + 1, v] for i, v in enumerate(losses[:step])], "held_out": held_out,
        "vram_peak_gb": 12.63, "vram_peak_reserved_gb": 13.46, "vram_step_gb": 12.41,
        # no layer keeps its activations: keeping one was predicted above the 13.55 GiB budget (14.8 less the reserve)
        "vram_predicted_peak_gb": 13.62,
        "vram_limit": {"limit_gb": 14.8, "card_gb": 15.93}, "kept_blocks": 0, "kept_source": "auto",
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

    say(f"RulZ LLM Trainer {VERSION}: starting run " + RUN + " in output on " + CARD)
    say("memory.vram_limit_gb: this process may use 14.80 of the card's 15.93 GiB (fraction 0.9291)")
    say("Preparing the data (2 sources, max 16384 tokens)", 2)
    data = demo_data()
    total = data["report"]["total"]
    say(f"Data: {total['read']} rows read, {total['kept']} kept, {sum(total['refused'].values())} refused, "
        f"{total['cut']} cut, {total['dropped']} dropped; {total['train']} train / {total['held_out']} held out samples, "
        f"{total['tokens']['train_trained']} trained tokens (fingerprint {data['report']['fingerprint'][:12]}, "
        f"cache not used)", 11)
    for reason, n in total["refused"].items():
        say(f"  refused {n}: {reason}", 0.01)
    say(f"Plan: {STEPS} steps ({STEPS} per epoch, epochs 1.0, max_steps None), up to {TOKENS_PER_STEP} tokens per step",
        0.1)
    say("LoRA: 252 modules, rank 16, alpha 32.0, 43.6M trainable parameters (fp32); int8 on cuda:0", 24)
    say("keep_blocks auto: 0 of 36 layers keep their activations at 16384 tokens (measured)", 38)
    for step in range(1, STEPS + 1):
        if step == 1:
            say(f"Held-out loss at step 0: 1.3120 (21 samples, {data['held_tokens']:,} tokens, 41.2 s)", 41)
        tokens, learned = data["steps"][step - 1]
        t_step = SEC_PER_STEP * tokens / TOKENS_PER_STEP + rng.uniform(-0.3, 0.3)
        say(f"step {step}/{STEPS}  epoch {step / STEPS:.2f}  loss {losses[step - 1]:.4f}  lr {lr_at(step):.3e}  "
            f"grad {0.3 + rng.random() * 0.25:.3f}  {tokens} tok ({learned} trained)  {tokens / t_step:.1f} tok/s  "
            f"peak 12.41 GiB (reserved 13.46)", t_step)
        if step % EVAL_EVERY == 0:
            say(f"Held-out loss at step {step}: {dict((a, b) for a, b in held)[step]:.4f} (21 samples, {data['held_tokens']:,} tokens, "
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
    # data check: the report the app's own counting code makes of the made-up rows
    d = output / "_checks" / "data-20261203-101500"
    report = json.loads(json.dumps(demo_data()["report"]))
    for source, path in zip(report["sources"], (sessions, chats)):
        source["path"] = str(path)
    write_json(d / "report.json", report)
    write_json(app / ".webui_prep_job.json", {"pid": 0, "job_dir": str(d), "started": now - 300, "mode": "start",
                                              "exit_code": 0, "ended": now - 240})
    # fit estimate
    p = output / "_checks" / "plan-20261203-101800"
    # the app's own planner, on its example settings (int8, 16,384 tokens, 14.8 GiB limit), Qwen3-8B's shape and the
    # made-up card: no weights, network or GPU
    from rulzllm import config as run_config, fitplan  # demo_data() put the app on sys.path; loading needs PyYAML

    plan = fitplan.estimate(run_config.load(APP / "configs" / "qwen3-8b-re-example.yaml"), cards=[PLAN_CARD],
                            model=(QWEN3_8B, 8190735360, "the checkpoint's index"))
    write_json(p / "plan.json", plan)
    write_json(app / ".webui_plan_job.json", {"pid": 0, "job_dir": str(p), "started": now - 120, "mode": "start",
                                              "exit_code": 0, "ended": now - 119})
    # fit check
    f = output / "_checks" / "fit-20261203-102000"
    fit = {"fits": True, "card": CARD, "free_gb": 15.1, "vram_limit_gb": 14.8, "capacity_gb": 14.8, "kept_blocks": 0,
           "peak_gb": 12.63, "peak_reserved_gb": 13.46, "seconds_per_step": SEC_PER_STEP, "tokens": TOKENS_PER_STEP,
           "advice": None}  # the app gives advice only when a run does not fit
    write_json(f / "fit.json", fit)
    write_json(app / ".webui_fit_job.json", {"pid": 0, "job_dir": str(f), "started": now - 60, "mode": "start",
                                             "exit_code": 0, "ended": now - 20})


def build_workspace(work: Path) -> tuple[Path, Path]:
    fresh_work(work)
    app, output = work / "app", work / "output"
    app.mkdir(parents=True)
    output.mkdir()
    build_main_run(output)
    build_stopped_run(output)
    build_checks(work, output, app)
    models = work / "llm-suite" / "models"
    models.mkdir(parents=True)
    write_json(work / "home" / "AppData" / "Roaming" / "RulZ LLM Suite" / "settings.json", {"modelsDir": str(models)})
    write_json(app / ".webui_settings.json", {"theme": "dark", "output_dir": str(output), "llama_cpp_dir": str(work / "llama.cpp"),
                                              "models_dir": ""})
    # one cached base GGUF for the Export page: sparse, so it shows a real size and takes no disk space
    cached = work / "home" / "AppData" / "Local" / "RulZ LLM Trainer" / "gguf-base" / "Qwen3-8B-0123456789abcdef-f16.gguf"
    cached.parent.mkdir(parents=True)
    make_sparse(str(cached), b"GGUF", 16_400_000_000)
    return app, work / "home" / "AppData" / "Roaming"


# ---- isolation and checks -------------------------------------------------------------------------------------------

def demo_env(work: Path) -> dict:
    """The WebUI's environment: a made-up home below `work`, no secrets, no GPU, and no way out to the network."""
    secret = re.compile(r"TOKEN|KEY|SECRET|PASSWORD|VAST|SALAD|HF_|HUGGING|PROXY|^RULZ", re.I)
    env = {k: v for k, v in os.environ.items() if not secret.search(k)}
    home = work / "home"
    local, roaming = home / "AppData" / "Local", home / "AppData" / "Roaming"
    stubs = work / "bin"
    for folder in (local, roaming, stubs):
        folder.mkdir(parents=True, exist_ok=True)
    (stubs / "vastai.cmd").write_bytes(b"@echo demo stand-in: no vast.ai here\r\n@exit /b 1\r\n")
    paths = [p for p in env.get("PATH", "").split(os.pathsep) if p and not list(Path(p).glob("vastai*"))]
    env.update(PATH=os.pathsep.join([str(stubs), *paths]), USERPROFILE=str(home), HOME=str(home),
               HOMEDRIVE=home.drive, HOMEPATH=str(home)[len(home.drive):], LOCALAPPDATA=str(local),
               APPDATA=str(roaming), HF_HOME=str(home / "hf"), HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="-1",
               HTTP_PROXY=DEAD_PROXY, HTTPS_PROXY=DEAD_PROXY, NO_PROXY="127.0.0.1,localhost", RULZ_BACKGROUND="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    return env


# Starts the app with a made-up GPU and writes down every file it opens in the real home folder (outside the checkout,
# Python and the demo data), every connection that leaves this PC and every program it starts.
LAUNCHER = """import os, sys
APP, REAL_HOME, WORK, AUDIT = sys.argv[1:5]
sys.argv = ["webui.py", *sys.argv[5:]]
log = open(AUDIT, "a", encoding="utf-8", buffering=1)
norm = lambda p: os.path.normcase(os.path.abspath(p))
home = norm(REAL_HOME) + os.sep
fine = tuple(norm(os.path.realpath(p)) for p in (APP, WORK, sys.prefix, sys.base_prefix))
fine += tuple(norm(p) for p in (APP, WORK, sys.prefix, sys.base_prefix))
demo = tuple(norm(p) + os.sep for p in (WORK, os.path.realpath(WORK)))
seen = set()
def hook(event, args):
    try:
        if event == "open" and isinstance(args[0], str):
            path = norm(args[0])
            line = "open " + path if path.startswith(home) and not path.startswith(fine) else ""
            if not line and path.startswith(demo):
                line = "demo " + path
        elif event == "socket.connect":
            address = args[1]
            line = "" if str(address[0]) in ("127.0.0.1", "::1") and address[1] != DEAD_PORT else "connect %r" % (address,)
        elif event == "subprocess.Popen":
            line = "run %r" % (args[1],)
        else:
            return
        if line and line not in seen:
            seen.add(line)
            log.write(line + "\\n")
    except Exception:
        pass
sys.addaudithook(hook)
sys.path.insert(0, APP)
from PACKAGE.webui import state
PATCH
from PACKAGE.webui.app import main
main()
"""


def private_words(work: Path) -> list[str]:
    """Text that must not show in a picture: this PC's names and the folder behind the work folder's drive."""
    words = ["\\Users\\", "/Users/", "AppData", os.environ.get("USERNAME", ""), os.environ.get("COMPUTERNAME", "")]
    real = os.path.realpath(work)
    if os.path.normcase(real) != os.path.normcase(str(work)):
        words.append(str(Path(real).parent))
    return [w for w in words if len(w) > 2]


def check_page(page, name: str, words: list[str]) -> None:
    """Stops instead of saving a picture that shows a private word, an error message or a lost connection."""
    # icons are left out: their names are text in the page and no part of what it says
    text = page.evaluate("""() => {
        const icons = [...document.querySelectorAll('.q-icon')];
        icons.forEach(e => e.style.visibility = 'hidden');
        const text = document.body.innerText + '\\n' +
            [...document.querySelectorAll('input, textarea')].map(e => e.value).join('\\n');
        icons.forEach(e => e.style.visibility = '');
        return text;
    }""")
    found = [w for w in words if w.lower() in text.lower()]
    if found:
        raise SystemExit(f"{name}: the page shows private text {found}; not saved")
    bad = page.evaluate("""() => [...document.querySelectorAll('.q-notification')]
        .filter(n => /bg-negative|bg-warning/.test(n.className)).map(n => n.innerText)""")
    if bad or "Connection lost" in text:
        raise SystemExit(f"{name}: the page shows an error message ({bad}); not saved")


def check_audit(work: Path) -> None:
    """Stops when the app opened a file in the real home folder or connected to another computer."""
    lines = (work / "audit.log").read_text(encoding="utf-8").splitlines()
    if not any(line.startswith("demo ") for line in lines):
        raise SystemExit("the audit log is empty: what the app opened is not known")
    bad = [line for line in lines if line.startswith(("open ", "connect "))]
    if bad:
        raise SystemExit("the app reached outside the demo folder:\n  " + "\n  ".join(bad[:20]))
    print("audit: nothing read in the real home folder, no outside connection;",
          sum(line.startswith("run ") for line in lines), "programs started")


def fresh_work(work: Path) -> None:
    """A new folder, or one an earlier run of this script made, emptied."""
    own_folder(work)
    for entry in work.iterdir():
        if entry.name == MARK:
            continue
        shutil.rmtree(entry) if entry.is_dir() else entry.unlink()


# ---- the WebUI and the browser ------------------------------------------------------------------------------------

def start_webui(py: Path, app_dir: Path, work: Path, port: int, log_path: Path) -> subprocess.Popen:
    env = {**demo_env(work), "RULZLLM_APP_DIR": str(app_dir), "RULZ_EVENTS_DIR": str(work / "events")}
    launcher = work / "start_demo_webui.py"
    launcher.write_text(LAUNCHER.replace("PACKAGE", "rulzllm").replace("PATCH", FAKE_GPU)
                        .replace("DEAD_PORT", DEAD_PROXY.rsplit(":", 1)[1]), encoding="utf-8")
    log = open(log_path, "wb")
    proc = subprocess.Popen([str(py), "-B", str(launcher), str(APP), os.environ["USERPROFILE"], str(work),
                             str(work / "audit.log"), "--host", "127.0.0.1", "--port", str(port)],
                            cwd=str(APP), env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise SystemExit(f"the WebUI ended early (exit {proc.returncode}): see {log_path}")
            try:
                with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                        f"http://127.0.0.1:{port}/api/rulz-ping", timeout=2) as r:
                    if r.status == 200:
                        return proc
            except OSError:
                pass
            time.sleep(0.5)
        raise SystemExit("the WebUI did not answer in time")
    except BaseException:
        stop_webui(proc)
        raise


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
            check_page(page, name, private_words(work))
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
            bottom = page.evaluate("""() => {
                const t = [...document.querySelectorAll('.rz-card-title')].find(e => e.textContent.trim() === 'Data');
                return Math.ceil(t.closest('.rulz-card').getBoundingClientRect().bottom + window.scrollY);
            }""")
            page.set_viewport_size({"width": 1600, "height": bottom + 8})
            page.wait_for_timeout(800)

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
        # from the figures down, so that both "By source" lines are in the picture
        page.evaluate("window.scrollTo(0, document.querySelector('.rz-metric').getBoundingClientRect().top + "
                      "window.scrollY - 55)")
        page.wait_for_timeout(400)
        shot("02-data.png")

        # 3. Train: a run name, the estimate and the measured fit below
        page.goto(base + "/train", wait_until="load")
        page.get_by_label("Run name").fill("demo-qwen3-8b-agent")
        page.wait_for_function("document.body.innerText.includes('Tokens per second')", timeout=30000)
        page.wait_for_timeout(500)
        scroll_to_card("Does it fit?", 68)  # just below the page header, so the Start card is whole
        shot("03-train.png")

        # 4. Export: the finished run, its export and the logits check
        page.goto(base + "/export", wait_until="load")
        page.wait_for_function("document.body.innerText.includes('Logits check passed')", timeout=30000)
        page.wait_for_timeout(800)
        shot("04-export.png")

        # 5. Monitor in the light look (the toggle in the top bar saves the look in the workspace's settings)
        monitor_ready()
        page.locator('button[aria-label="Switch between the dark and the light look"]').click()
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
    free_port(args.port)
    free_port(int(DEAD_PROXY.rsplit(":", 1)[1]))
    app_dir, _appdata = build_workspace(work)
    print("demo workspace in", work)
    proc = start_webui(Path(args.webui_python), app_dir, work, args.port, work / "webui.log")
    try:
        capture(f"http://127.0.0.1:{args.port}", out, work)
    finally:
        stop_webui(proc)
    check_audit(work)


if __name__ == "__main__":
    main()
