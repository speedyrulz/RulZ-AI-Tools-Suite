"""Screenshots of the RulZ Music Trainer WebUI (catalog gallery and README pictures), on made-up demo content.

    python -B capture_music_trainer.py --work R:\\music-trainer --out R:\\out\\music-trainer --port 7891

Everything is made here: eight short synthesized songs with invented captions and lyrics, and a finished run folder
(`status.json` in the M2 contract's format, a loss curve drawn from random numbers, rendered sample WAVs, a train.log
in the trainer's own format). The WebUI is started on that content with RULZMUSIC_APP_DIR pointing into --work, so the
app folder's own settings are never read or written. No training, encoding or sampling job is started, so no GPU
work happens (the GPU the Wizard names is made up: the app is started with its GPU detection replaced). The app gets a made-up
home folder, empty vast.ai state, a stand-in `vastai` and a dead proxy, so no key, account or rental can be reached,
and the Rent GPUs and Fleet tabs are never opened. --work\\audit.log lists what it opened outside the checkout,
connected to and ran. Playwright drives Chrome (headless,
1600x960, device scale 1) and the WebUI is stopped at the end.

Any Python with numpy, soundfile, PyYAML, torch (imported by the app, no CUDA context), nicegui and playwright works.
--work must be a new folder, or one an earlier run made. It writes 01-monitor, 02-dataset, 03-wizard, 04-train and 05-monitor-light to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from demo_guard import MARK, free_port, own_folder

SUITE = Path(__file__).resolve().parents[2]
APP = SUITE / "apps" / "rulz-music-trainer"
DEAD_PROXY = "http://127.0.0.1:7895"  # nothing listens there
FAKE_GPU = 'state.detect_gpu = lambda: {"name": "NVIDIA GeForce RTX 5090", "gb": 31.8}'
SR = 48000
STEPS = 1200
SAMPLE_STEPS = (0, 300, 600, 900, 1200)

NOTE = {"C": 0, "C#": 1, "Db": 1, "D": 2, "Eb": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "Ab": 8, "A": 9, "Bb": 10, "B": 11}


def hz(semitones_from_c4: float) -> float:
    return 261.6256 * 2 ** (semitones_from_c4 / 12)


# ---- the demo songs -----------------------------------------------------------------------------------------------
# name, root, mode, bpm, seconds, caption, lyrics (None = instrumental), whether the .json sidecar is written
SONGS = [
    ("afterglow-drive", "A", "minor", 82, 52,
     "lofi hip hop, warm rhodes, vinyl crackle, mellow boom bap drums, 82 bpm, late night drive",
     "[Verse]\nStreetlights stitch the windshield gold\nRadio hums a song I know\nThe city sleeps, the road is slow\n\n"
     "[Chorus]\nTake the long way home tonight\nLet the dashboard glow be my light\nNowhere that we have to be\nJust the hum and you and me\n", True),
    ("bus-window-rain", "D", "minor", 74, 44,
     "chillhop, soft piano chords, rain ambience, dusty drums, 74 bpm, rainy afternoon",
     "[Verse]\nDrops race down the window pane\nCounting stops along the lane\nHeadphones on, the world turns grey\n\n"
     "[Chorus]\nLet it fall, let it fall\nI am warm and that is all\n", True),
    ("corner-store-glow", "F", "major", 90, 38,
     "lofi beats, mellow electric piano, tape wobble, relaxed groove, 90 bpm, warm and nostalgic",
     "[Verse]\nSoda cold and neon bright\nPaper bag in the pale moonlight\n\n[Chorus]\nOpen all night, open all night\nEverything feels just about right\n", True),
    ("late-bus-home", "G", "minor", 78, 56,
     "downtempo lofi, muted guitar-like pluck, deep sub bass, vinyl hiss, 78 bpm, sleepy and reflective",
     "[Verse]\nEmpty seats and a fogged-up glass\nHow the quiet hours pass\nThe driver hums, the engine sighs\n\n"
     "[Bridge]\nOne more stop, one more street\nSoft goodbyes and tired feet\n\n[Chorus]\nCarry me home, carry me home\nThrough the dark I am not alone\n", True),
    ("neon-puddles", "B", "minor", 100, 24,
     "synth lofi, dreamy pad, crisp hats, gentle sidechain pump, 100 bpm, instrumental, glowing night city",
     None, False),
    ("paper-lanterns", "Bb", "major", 68, 60,
     "slow lofi, airy keys, soft kick and brushed snare, vinyl crackle, 68 bpm, calm sunday evening",
     "[Verse]\nPaper lanterns drift and climb\nSlowly, slowly, take your time\n\n[Chorus]\nLight them up and let them go\nWatch the small sparks come and go\n", True),
    ("static-bloom", "E", "minor", 86, 30,
     "lofi hip hop, detuned keys, tape saturation, lazy swing drums, 86 bpm, instrumental, hazy",
     None, False),
    ("sunday-slow-fade", "C", "major", 70, 48,
     "mellow lofi, sleepy rhodes, warm bass, light shaker, 70 bpm, easy morning",
     "[Verse]\nCoffee steam and window light\nNothing needs to start just right\n\n[Chorus]\nFade out slow, fade out slow\nSunday knows the way to go\n", True),
]

PROGRESSIONS = {"minor": [(0, "m7"), (8, "maj7"), (5, "maj7"), (7, "7")],
                "major": [(0, "maj7"), (9, "m7"), (5, "maj7"), (7, "7")]}
CHORD = {"m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11), "7": (0, 4, 7, 10)}


def tone(f: float, n: int, decay: float, harmonics=(1.0, 0.4, 0.15)) -> np.ndarray:
    t = np.arange(n) / SR
    out = sum(a * np.sin(2 * np.pi * f * (k + 1) * t) for k, a in enumerate(harmonics))
    env = np.exp(-t * decay) * np.minimum(1.0, t / 0.008)
    return out * env


def noise_burst(n: int, decay: float, rng, bright: float = 1.0) -> np.ndarray:
    t = np.arange(n) / SR
    x = rng.standard_normal(n)
    if bright > 0:  # crude high-pass: differentiate
        x = x - np.concatenate(([0.0], x[:-1])) * min(bright, 0.95)
    return x * np.exp(-t * decay)


def add(buf: np.ndarray, start: int, sig: np.ndarray, pan: float = 0.0, gain: float = 1.0) -> None:
    if start >= buf.shape[0]:
        return
    end = min(buf.shape[0], start + len(sig))
    seg = sig[: end - start] * gain
    buf[start:end, 0] += seg * (1 - max(pan, 0))
    buf[start:end, 1] += seg * (1 + min(pan, 0))


def synth(seconds: float, bpm: float, root: str, mode: str, seed: int, richness: float = 1.0, vocal: bool = False,
          drums: bool = True, crackle: float = 0.6) -> np.ndarray:
    """A short lofi loop as a (samples, 2) float array. `richness` 0..1 fades in the dataset's character: low gives
    plain sine chords over white noise (what an untrained model might render), 1 gives the full arrangement."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    buf = np.zeros((n, 2))
    beat = 60.0 / bpm
    bar = beat * 4
    base = NOTE[root] - 12  # semitones from C4, an octave down
    prog = PROGRESSIONS[mode]
    swing = 0.12 * richness
    bars = int(seconds / bar) + 1
    for b in range(bars):
        offset, kind = prog[b % len(prog)]
        s0 = int(b * bar * SR)
        notes = [base + 12 + offset + i for i in CHORD[kind]]
        length = int(bar * SR * 1.1)
        for k, semi in enumerate(notes):
            harm = (1.0, 0.45 * richness, 0.2 * richness, 0.08 * richness)
            detune = 1 + (rng.random() - 0.5) * 0.004 * (1.5 - richness)
            add(buf, s0 + int(k * 0.02 * SR), tone(hz(semi) * detune, length, 1.1 + 1.5 * richness, harm),
                pan=(k - 1.5) * 0.18, gain=0.16)
        if richness > 0.3:  # bass on beats 1 and 3
            for bt in (0, 2.5):
                st = s0 + int(bt * beat * SR)
                add(buf, st, tone(hz(base + offset - 12), int(beat * 1.8 * SR), 2.2, (1.0, 0.25)), gain=0.34 * richness)
        if drums and richness > 0.15:
            for step in range(16):
                t_step = b * bar + step * beat / 4 + (swing * beat / 4 if step % 2 else 0.0)
                st = int(t_step * SR)
                if step in (0, 10) or (step == 7 and richness > 0.6):
                    kn = int(0.28 * SR)
                    tt = np.arange(kn) / SR
                    kick = np.sin(2 * np.pi * (48 + 90 * np.exp(-tt * 28)) * tt) * np.exp(-tt * 9)
                    add(buf, st, kick, gain=0.55 * min(1.0, richness * 1.2))
                if step in (4, 12):
                    add(buf, st, noise_burst(int(0.22 * SR), 16, rng, 0.5), gain=0.2 * richness)
                if step % 2 == 0:
                    add(buf, st, noise_burst(int(0.06 * SR), 70, rng, 0.95), pan=0.25,
                        gain=(0.06 if step % 4 else 0.09) * richness)
        if vocal and richness > 0.5:  # a wordless hummed line: two formants on a slow melody
            for q in range(4):
                semi = base + 24 + offset + [0, 3, 7, 5][q] - (12 if mode == "minor" else 0)
                st = s0 + int(q * beat * SR)
                tt = np.arange(int(beat * 0.9 * SR)) / SR
                f = hz(semi) * (1 + 0.006 * np.sin(2 * np.pi * 5.5 * tt))
                ph = 2 * np.pi * np.cumsum(f) / SR
                v = (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.35 * np.sin(3 * ph)) * np.minimum(1, tt / 0.05) * np.exp(-tt * 1.4)
                add(buf, st, v, gain=0.07 * richness)
    hiss = rng.standard_normal((n, 2)) * (0.004 + 0.03 * (1 - richness) ** 2)
    buf += hiss
    if crackle > 0 and richness > 0.2:
        clicks = (rng.random(n) < 14 / SR) * rng.standard_normal(n) * 0.25 * crackle * richness
        buf += clicks[:, None]
    fade = np.minimum(1.0, np.minimum(np.arange(n), n - 1 - np.arange(n)) / (0.4 * SR))
    buf *= fade[:, None]
    peak = float(np.max(np.abs(buf))) or 1.0
    buf = np.tanh(buf / peak * 1.4) / np.tanh(1.4) * 0.7
    return buf


def write_wav(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data.astype(np.float32), SR, subtype="PCM_16")


# ---- the demo workspace -------------------------------------------------------------------------------------------

def build_dataset(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, (name, root, mode, bpm, secs, caption, lyrics, with_json) in enumerate(SONGS):
        write_wav(folder / f"{name}.wav", synth(secs, bpm, root, mode, seed=100 + i, vocal=lyrics is not None))
        (folder / f"{name}.caption.txt").write_bytes((caption + "\n").encode("utf-8"))
        if lyrics:
            (folder / f"{name}.lyrics.txt").write_bytes(lyrics.encode("utf-8"))
        if with_json:
            meta = {"bpm": bpm, "keyscale": f"{root} {mode}"}
            (folder / f"{name}.json").write_bytes(json.dumps(meta, indent=2).encode("utf-8"))
    rights = {"rights": {"source": "own", "note": "Demo songs synthesized for the screenshots; no real music."}}
    (folder / ".rulz_dataset.json").write_bytes(json.dumps(rights, indent=2).encode("utf-8"))


def loss_curve(rng: np.random.Generator) -> list[float]:
    s = np.arange(1, STEPS + 1)
    base = 0.765 + 0.385 * np.exp(-s / 240.0) + 0.03 * np.exp(-s / 900.0)
    noise = rng.standard_normal(STEPS) * (0.012 + 0.05 * np.exp(-s / 500.0) + 0.01)
    bumps = (rng.random(STEPS) < 0.012) * rng.random(STEPS) * 0.07  # the odd harder batch
    curve = base + noise + bumps
    curve[0] = 1.152
    return [round(float(x), 4) for x in curve]


def lr_at(step: int) -> float:
    """The learning rate of step `step` (1-based), from the trainer's own schedule (build_run put APP on the path)."""
    from rulzmusic.core.config import LoopConfig, lr_at as trainer_lr

    return trainer_lr(LoopConfig(steps=STEPS, lr=1e-4, lr_scheduler="cosine", warmup_steps=60), step - 1)


def build_run(work: Path, dataset: Path, output_root: Path) -> Path:
    sys.path.insert(0, str(APP))
    from rulzmusic.webui.runconfig import form_defaults, to_config, to_yaml  # the app's own config maker

    job = output_root / "neon-lofi"
    job.mkdir(parents=True)
    form = form_defaults(str(output_root), str(dataset))
    form.update(name="neon-lofi", steps=STEPS, warmup_steps=60, save_every=300, samples_every=300)
    cfg = to_config(form)
    (job / "config.yaml").write_bytes(to_yaml(cfg).encode("utf-8"))

    rng = np.random.default_rng(2026)
    losses = loss_curve(rng)
    now = time.time()
    started = now - 3 * 3600 - 20 * 60
    sec_per_step = 2.31

    # samples: the same two prompts at five steps, drifting from a plain render to the dataset's sound
    samples = []
    richness = {0: 0.08, 300: 0.4, 600: 0.65, 900: 0.85, 1200: 1.0}
    bpm_by_step = {0: 96, 300: 90, 600: 86, 900: 83, 1200: 82}
    for step in SAMPLE_STEPS:
        for pi, (pname, vocal) in enumerate((("in_style", True), ("instrumental", False))):
            wav = job / "samples" / f"step-{step:06d}" / f"{pname}.wav"
            write_wav(wav, synth(30, bpm_by_step[step], "A", "minor", seed=900 + step + pi, richness=richness[step],
                                 vocal=vocal))
            samples.append({"step": step, "name": pname, "path": f"samples/step-{step:06d}/{pname}.wav", "seconds": 30.0})

    checkpoints = []
    for step in (300, 600, 900, 1200):
        folder = job / "checkpoints" / f"checkpoint-{step:06d}"
        folder.mkdir(parents=True)
        (folder / "adapter_model.safetensors").write_bytes(b"demo placeholder, not a model\n")
        (folder / "state.json").write_bytes(json.dumps({"step": step}).encode("utf-8"))
        checkpoints.append(f"checkpoints/checkpoint-{step:06d}")
    (job / "neon-lofi.safetensors").write_bytes(b"demo placeholder, not a model\n")
    peft = job / "neon-lofi_peft"
    peft.mkdir()
    (peft / "adapter_model.safetensors").write_bytes(b"demo placeholder, not a model\n")
    (peft / "adapter_config.json").write_bytes(b'{"demo": true}\n')

    # train.log in the trainer's format: "%(asctime)s %(message)s" with %H:%M:%S
    def stamp(t: float) -> str:
        return datetime.fromtimestamp(t).strftime("%H:%M:%S")

    lines = []
    t = started + 20
    for i, song in enumerate(SONGS, 1):
        lines.append(f"{stamp(t)} encoding {i}/{len(SONGS)}: {song[0]}.wav")
        t += 9 + rng.random() * 4
    t += 120
    for step in range(1, STEPS + 1):
        t += sec_per_step + (rng.random() - 0.5) * 0.3
        if step in (300, 600, 900):
            t += 95
        lines.append(f"{stamp(t)} step {step}/{STEPS}  loss {losses[step - 1]:.4f}  lr {lr_at(step):.3g}")
    written = {"checkpoints": [str(job / c).replace("/", "\\") for c in checkpoints],
               "lora": str(job / "neon-lofi.safetensors"), "peft_folder": str(peft),
               "final_loss": losses[-1], "stopped": False}
    lines.append(f"{stamp(t + 30)} done: " + json.dumps(written, indent=2))
    (job / "train.log").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    updated = started + round(t - started) + 30  # the log's last line

    status = {
        "version": 1, "job": "neon-lofi", "state": "done", "step": STEPS, "steps": STEPS,
        "loss": losses[-1], "avg_loss": round(sum(losses[-20:]) / 20, 4), "lr": lr_at(STEPS),
        "losses": [[i + 1, v] for i, v in enumerate(losses)],
        "encode": {"done": len(SONGS), "total": len(SONGS)},
        "samples": samples, "checkpoints": checkpoints,
        "exports": {"lora": "neon-lofi.safetensors", "peft_folder": "neon-lofi_peft"},
        "started": started, "updated": updated, "eta_seconds": None, "peak_vram_gb": 6.9, "error": None,
    }
    (job / "status.json").write_bytes(json.dumps(status).encode("utf-8"))
    return job


def build_workspace(work: Path) -> Path:
    fresh_work(work)
    dataset = work / "datasets" / "neon-lofi"
    output_root = work / "output"
    app_dir = work / "app"
    app_dir.mkdir(parents=True)
    output_root.mkdir()
    build_dataset(dataset)
    build_run(work, dataset, output_root)
    settings = {"theme": "dark", "output_dir": str(output_root), "dataset_dir": str(dataset), "hf_cache_dir": ""}
    (app_dir / ".webui_settings.json").write_bytes(json.dumps(settings, indent=2).encode("utf-8"))
    return app_dir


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
    env = {**demo_env(work), "RULZMUSIC_APP_DIR": str(app_dir), "RULZMUSIC_VAST_HOME": str(work / "vast-state"),
           "RULZ_VAST_MACHINES_FILE": str(work / "vast-machines.json"), "RULZ_EVENTS_DIR": str(work / "events")}
    launcher = work / "start_demo_webui.py"
    launcher.write_text(LAUNCHER.replace("PACKAGE", "rulzmusic").replace("PATCH", FAKE_GPU)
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
            page.wait_for_timeout(300)
            page.screenshot(path=str(out / name), full_page=False)
            print("saved", out / name)

        def scroll_to_card(title: str, offset: int = 64) -> None:
            page.evaluate("""([title, offset]) => {
                const t = [...document.querySelectorAll('.rz-card-title')].find(e => e.textContent.trim() === title);
                const card = t.closest('.rulz-card');
                window.scrollTo(0, card.getBoundingClientRect().top + window.scrollY - offset);
            }""", [title, offset])
            page.wait_for_timeout(300)

        # 1. Monitor of the finished run
        page.goto(base + "/monitor", wait_until="load")
        page.wait_for_selector(".rz-step-card", timeout=30000)
        page.wait_for_function("document.querySelectorAll('.rz-step-card').length >= 5 && "
                               "document.querySelectorAll('.rz-wave canvas').length >= 10", timeout=30000)
        page.wait_for_timeout(2500)
        scroll_to_card("Progress", 62)  # past the Run queue and "When all work is done" cards
        shot("01-monitor.png")

        # 2. Dataset page, first song expanded
        page.goto(base + "/dataset", wait_until="load")
        page.wait_for_selector(".rz-song", timeout=30000)
        page.wait_for_timeout(1500)
        page.locator(".rz-song .q-item").first.click()
        page.wait_for_selector(".rz-song .rz-wave canvas", timeout=30000)
        page.wait_for_timeout(1500)
        scroll_to_card("Songs", 62)
        shot("02-dataset.png")

        # 3. Wizard with the dataset folder filled in
        page.goto(base + "/wizard", wait_until="load")
        page.wait_for_function("document.body.innerText.includes('8 songs') && document.body.innerText.includes('GB')",
                               timeout=30000)
        page.wait_for_timeout(1000)
        # the four steps and Create run: the page from the first card down
        page.evaluate("window.scrollTo(0, document.querySelector('.rulz-card').getBoundingClientRect().top + "
                      "window.scrollY - 62)")
        page.wait_for_timeout(300)
        shot("03-wizard.png")

        # 4. Train page, filled by the wizard's Create run
        page.get_by_role("button", name="Create run").click()
        page.wait_for_url("**/train", timeout=15000)
        page.wait_for_selector("text=Optimisation", timeout=15000)
        page.wait_for_timeout(1500)
        shot("04-train.png")

        # 5. Monitor in the light look (the toggle in the top bar saves the look in the workspace's settings)
        page.goto(base + "/monitor", wait_until="load")
        page.wait_for_function("document.querySelectorAll('.rz-step-card').length >= 5 && "
                               "document.querySelectorAll('.rz-wave canvas').length >= 10", timeout=30000)
        page.locator('button[aria-label="Switch between the dark and the light look"]').click()
        page.wait_for_timeout(1500)
        scroll_to_card("Progress", 62)
        page.mouse.move(100, 500)  # off the chart and the button: their tooltips would stay in the picture
        page.wait_for_timeout(1000)
        shot("05-monitor-light.png")

        if errors:
            print("browser errors:", *errors, sep="\n  ")
        browser.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--work", default=r"R:\music-trainer", help="new folder for the demo data and the app settings")
    ap.add_argument("--out", default=r"R:\out\music-trainer", help="where the PNGs go")
    ap.add_argument("--port", type=int, default=7891)
    ap.add_argument("--webui-python", default=sys.executable, help="the Python that starts the WebUI")
    args = ap.parse_args()
    work, out = Path(args.work), Path(args.out)
    free_port(args.port)
    free_port(int(DEAD_PROXY.rsplit(":", 1)[1]))
    app_dir = build_workspace(work)
    print("demo workspace in", work)
    proc = start_webui(Path(args.webui_python), app_dir, work, args.port, work / "webui.log")
    try:
        capture(f"http://127.0.0.1:{args.port}", out, work)
    finally:
        stop_webui(proc)
    check_audit(work)


if __name__ == "__main__":
    main()
