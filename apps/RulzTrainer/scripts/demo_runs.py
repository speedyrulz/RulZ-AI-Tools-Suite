"""Fake runs for the new UI (Phase 2: Runs): every kind of run the Runs pages must show, in the trainer's real file
formats, made with plain Python and Pillow (no torch, no GPU, nothing from the user's real folders).

    python scripts/demo_runs.py build DIR [--live]   make the demo under DIR (an empty or earlier demo folder)
    python scripts/demo_runs.py serve DIR [--port 7871] [--live]   build (if needed) and serve it: API + /app/ page
    (serve with --salad: SaladCloud's pages too, over a pretend SaladCloud: demo_salad.py, DIR/salad/)
    python scripts/demo_runs.py env DIR              print the environment variables that isolate the demo

What DIR holds (all of it lives under DIR; nothing is written anywhere else):
    home/       RULZ_TRAINER_HOME (storage.json points the Previous Runs folder at history/); the Civitai token
                (civitai_token.json), the Hugging Face token (huggingface/token) and the vast.ai key
                (.config/vastai/vast_api_key) the Settings page's Keys write while serving
    history/    the Previous Runs records (history:<id>) and their kept pictures and maps
    output/     the job folders (record-less ones are local:<token>), _queue.json with two waiting runs; the folders
                the Train page's Start makes (no trainer runs: see make_hooks)
                output/_tests/ holds LoRA tests (queued, running, done, stopped, failed; the queued and running ones
                are made live while serving, so Start test is refused there; a Start elsewhere only writes a status)
    vast/       RULZ_VAST_HOME: vast/fleet/ the demo's Fleet (state.json with instances 4242 and 5150 and a queued entry
                pinned to 4242, snapshots.json, runs/: a live run on 4242 and 5150, an ended run of 7070 not downloaded,
                an ended run of 5150 downloaded; relay_cache/ what the run page fetched), vast/instances/4242/ the job
                folder the demo's instance 4242 answers from (the relay; nothing is contacted). Phase 6 (scripts/
                demo_vast.py): demo_vast.json (the made-up vast.ai: credit, instances 4242/5150/7070 and rented ones,
                ssh keys), vast-machines.json (RULZ_VAST_MACHINES_FILE: two favorites, one ignored machine),
                rentals.json / market.json (the Market's), ledger.jsonl (30 days of spend), sends.json (the sends),
                ssh/ (a made-up public key)
    fleet/      the Fleet downloads folder: 4242/_tests/ holds a finished test of the demo's instance 4242 (answered
                by DemoRemote; nothing is contacted), 4242/<job>/ what Pick downloads, 5150/old-done/ the downloaded
                ended run (Remove with files deletes it; the real Recycle Bin is never used)
    configs/    the config files the Train page lists, loads and saves (example.yaml and demo.yaml, seeded)
    datasets/   the dataset list's folder (its .rulz_datasets.json)
    draft.json, classic_form.json, job.json   the new UI's draft, the classic page's saved settings, the live job
    demo.json   the ids and folders of what was made (read by the tests)

The runs: a live run (--live: a stand-in process advances status.json, train.log, samples and probes), a finished run
with likeness probes and tiny fake .safetensors (checkpoints at some steps only), a second finished run (probes every 50
steps, other checkpoint steps, another face probe prompt: the Compare page's two runs), a failed run, a stopped run, an interrupted record (the record says
running, nothing runs), a race, a record-less run (local:), a record whose job folder is gone (kept pictures and maps
only), a training-maps run, a run with loss watch and region watch, a run with sample videos and clips, a vast.ai
record, a 3,000-step run, and two waiting queue entries.

Isolating a real server: the server reads its job and queue files from the app folder (ROOT), so a real WebUI cannot
be pointed at DIR; `serve` builds the API with hooks that read DIR instead, and points webui's own globals (the queue,
the job file, the classic page's settings file, the datasets folder), the Civitai token file and the working folder
at DIR (make_hooks lists them). So every changing route stays inside DIR: the draft, Load / upload / Save / Reset /
Undo, Send to and Bring from the classic page, Start (a fake that starts no trainer), Add to queue, Run again, Queue
again, the model link's Check (no network), the Civitai token, adding a dataset folder, Stop and Kill (the demo's
live stand-in only, adopted only at its recorded create time), the notifications' test message (sent nowhere). A Load
or Save of a file outside DIR (an absolute path elsewhere, a `..` out of it) is refused. The variables `env` prints (RULZ_TRAINER_HOME, RULZ_VAST_HOME, RULZ_VAST_MACHINES_FILE) keep any other trainer code
(history, storage) inside DIR as well."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

NOW = 1_796_000_000.0  # a fixed "now" for the made-up clocks (2026-11-30)
BIG_STEPS = 3000
DEMO_EXPERIMENT = "demo-exp"  # release 4d: the experiment of two arms x three seeds


# ---------------------------------------------------------------- small writers


# the real keys' variables, emptied in the demo (every reader treats an empty one as unset): the demo never reads the
# environment's tokens; its own made-up VAST_API_KEY lives only in its key store (DEMO_KEY_ENV)
KEY_VARIABLES = ("CIVITAI_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "VAST_API_KEY", "SALAD_API_KEY")


def env_for(root: Path) -> dict:
    root = Path(root).resolve()
    return {"RULZ_TRAINER_HOME": str(root / "home"), "RULZ_VAST_HOME": str(root / "vast"),
            "RULZ_SALAD_HOME": str(root / "salad"),
            "RULZ_VAST_MACHINES_FILE": str(root / "vast" / "vast-machines.json"), "PYTHONUTF8": "1",
            "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1",  # (4d: a backstop; the hub client is a fake anyway)
            # set and blank: the demo has no launcher to ask and no inbox to look in (Send to, job notes)
            "RULZ_SEND_DIR": "", "RULZ_EVENTS_DIR": "",
            **{name: "" for name in KEY_VARIABLES}}


def use_env(root: Path, patch=None) -> None:
    """The demo's environment variables, set through `patch` (see Patcher; a test passes its monkeypatch so they are
    put back after it)."""
    patch = patch if patch is not None else Patcher()
    for name, value in env_for(root).items():
        patch.setenv(name, value)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def picture(path: Path, seed: int, size: int = 96) -> Path:
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(seed)
    im = Image.new("RGB", (size, size), tuple(rnd.randrange(40, 215) for _ in range(3)))
    d = ImageDraw.Draw(im)
    for _ in range(4):
        x, y = rnd.randrange(size), rnd.randrange(size)
        d.ellipse((x - 12, y - 12, x + 12, y + 12), fill=tuple(rnd.randrange(256) for _ in range(3)))
    im.save(path)
    return path


def fake_safetensors(path: Path, seed: int = 0) -> Path:
    header = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<ff", seed, seed + 1))
    return path


def demo_lora(path: Path, seed: int, step: int | None = None, rank: int = 4, width: int = 8,
              layers=("blocks.0.attn.q", "blocks.0.attn.k")) -> Path:
    """A real (tiny) LoRA file a seed soup and post-hoc EMA can read on the CPU: ComfyUI keys, rank 4 on 8 x 8 layers
    (a few hundred bytes), F32, written with plain Python (no torch). step: its ss_steps metadata, as the trainer
    writes it."""
    rnd = random.Random(seed)
    tensors, blobs, offset = {}, [], 0
    for name in layers:
        for part, shape in ((f"{name}.lora_down.weight", [rank, width]), (f"{name}.lora_up.weight", [width, rank]),
                            (f"{name}.alpha", [])):
            n = math.prod(shape) if shape else 1
            values = [float(rank)] if not shape else [round(rnd.gauss(0, 0.2), 5) for _ in range(n)]
            data = struct.pack(f"<{n}f", *values)
            tensors[f"diffusion_model.{part}"] = {"dtype": "F32", "shape": shape,
                                                  "data_offsets": [offset, offset + len(data)]}
            blobs.append(data)
            offset += len(data)
    meta = {"format": "pt", "ss_network_dim": str(rank), "ss_network_alpha": str(rank)}
    if step is not None:
        meta["ss_steps"] = str(step)
    header = json.dumps({"__metadata__": meta, **tensors}).encode()
    header += b" " * (-len(header) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"".join(blobs))
    return path


def fake_clip(still: Path) -> Path:
    """An animated WebP beside the still (a sample clip), and a tiny .mp4 stand-in for a video."""
    from PIL import Image

    frames = [Image.open(still).convert("RGB").rotate(a) for a in (0, 8, 16)]
    out = still.with_suffix(".webp")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=120, loop=0)
    return out


def curve(n: int, start: float, end: float, noise: float, seed: int) -> list[float]:
    rnd = random.Random(seed)
    return [round(start + (end - start) * (1 - math.exp(-4 * i / max(1, n))) + rnd.uniform(-noise, noise), 5)
            for i in range(n)]


def config(job: str, out: Path, steps: int, **kw) -> dict:
    cfg = {"job_name": job, "output_dir": str(out), "preset": "demo", "network_type": "lora", "lora_rank": 16,
           "learning_rate": 1e-4, "optimizer": "adamw", "steps": steps, "batch_size": 1, "seed": 42,
           "probe_steps": 100, "resolutions": [512], "arch": "demo-model"}
    cfg.update(kw)
    return cfg


def job_files(job: Path, cfg: dict, status: dict, log_lines: list[str]) -> None:
    job.mkdir(parents=True, exist_ok=True)
    write_json(job / "status.json", status)
    (job / "train.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    import yaml

    (job / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


def status_for(job: Path, step: int, total: int, *, samples_every: int = 100, probes_every: int = 100, run_id: str = "",
               done: bool = False, error: str = "", race: dict | None = None, videos: bool = False,
               series: int | None = None, seed: int = 1) -> dict:
    """A status.json as the trainer writes it, with the pictures made on disk. Lists the trainer caps at 2000 are
    capped here too."""
    n = step if series is None else series
    cap = lambda v: v[-2000:]  # noqa: E731
    samples, probes, scores = [], [], []
    names = (race or {}).get("names") or []
    for s in range(samples_every, step + 1, samples_every):
        for i in range(2):
            for who in names or [""]:
                prefix = f"{who}_" if who else ""
                p = picture(job / "samples" / f"{prefix}step{s:06d}_{i}.png", seed + s + i)
                if videos and i == 0:
                    fake_clip(p)
                samples.append(str(p))
                scores.append({"step": s, "image": str(p), "percent": 60 + (s / total) * 25 + i, "body_percent": 55 + i,
                               "face_norm": 40 + 50 * s / total, "body_norm": 35 + 45 * s / total,
                               "combined_norm": 40 + 48 * s / total})
    for s in range(0, step + 1, probes_every):
        for who in names or [""]:
            prefix = f"{who}_" if who else ""
            imgs = [str(picture(job / "probes" / f"{prefix}step{s:06d}_{k}_1.png", seed + s))
                    for k in ("face", "body")]
            f_, b_ = 30 + 60 * s / total, 25 + 55 * s / total
            probes.append({"step": s, "face": round(f_, 1), "body": round(b_, 1), "combined": round((f_ + b_) / 2, 1),
                           "face_ema": round(f_, 1), "body_ema": round(b_, 1), "combined_ema": round((f_ + b_) / 2, 1),
                           "images": imgs})
    losses = cap(curve(n, 0.4, 0.12, 0.03, seed))
    norms = cap(curve(n, 1.0, 0.3, 0.1, seed + 1))
    times = cap([round(1.2 + 0.05 * math.sin(i / 7), 3) for i in range(n)])
    recent = losses[-20:]
    # the keys trainer.Status starts with and the per-step status.update(...) writes (trainer.py ~378, ~3015)
    st = {"stage": "training", "step": step, "total": total,
          "loss": losses[-1] if losses else None, "avg_loss": round(sum(recent) / len(recent), 5) if recent else None,
          "elapsed": round(sum(times), 1), "eta": 0.0 if step >= total else round((total - step) * 1.4, 1),
          "samples": list(reversed(samples)), "saved": [], "error": None, "done": False, "losses": losses,
          "states": [], "stage_since": NOW - 600, "stage_frac": None, "run_id": run_id, "lr": 1e-4,
          "step_times": times, "grad_norm": norms[-1] if norms else None, "grad_norms": norms, "grad_clip": 1.0,
          "peak_mem": {"cuda:0": 14.2}, "peak_ram": 21.5, "optimizer": "adamw", "resolution": "512", "res_stage": 1,
          "res_stages": 1, "gpu_total_gb": 32.0, "probes": probes, "face_scores": scores}
    if done:
        st["done"] = True
        st["stage"] = "done"
    if error:
        st["error"] = error
    if race:
        st["race"] = race
    return st


def race_block(names: list[str], *, round_: int, dropped: dict | None = None, winner: str | None = None,
               awaiting: str | None = None, follow: bool = False, total: int = 300, probe_every: int = 100,
               warmup: int = 1, done: bool = False, active: str | None = None) -> dict:
    """status["race"] as trainer._race_status writes it: RaceSchedule.state() plus active, lanes, parallel, steps,
    scores, score_steps, face, body, prompt_drift, settings and estimate. `dropped` maps a name to the ROUND it
    left after (not a step)."""
    dropped = dropped or {}
    alive = [n for n in names if n not in dropped]
    est = {"rounds": warmup + len(names) - 1, "race_steps": probe_every * (warmup * len(names) + 3 * len(names) - 1),
           "race_own_steps": (warmup + len(names) - 1) * probe_every, "total": total * len(names) - probe_every,
           "probes": warmup * len(names) + 2, "ratio": len(names) - 0.3, "drop_lowest": True}
    scores = {n: round(52 + 9 * i + 4 * round_, 2) for i, n in enumerate(reversed(names))}
    steps = {n: min(total, (round_ + 1) * probe_every) if n not in dropped else dropped[n] * probe_every
             for n in names}
    history = []
    for r in range(round_):
        history.append({"round": r, "scores": {n: round(50 + 9 * i + 4 * r, 2) for i, n in enumerate(reversed(names))},
                        "steps": {n: (r + 1) * probe_every for n in names}, "dropped":
                        next((n for n, d in dropped.items() if d == r), None), "left": {},
                        **({"leader": alive[0]} if follow else {})})
    if follow and awaiting:
        history.append({"round": round_, "scores": scores, "steps": steps, "dropped": None, "left": {},
                        "leader": awaiting, "suggested": awaiting})
    return {"names": names, "warmup": warmup, "round": round_, "alive": alive, "dropped": dropped, "manual": [],
            "stale": [], "finished": [], "drifted": [], "drift": 0.0, "drift_probes": 0, "drift_last": {},
            "drift_run": {}, "drop_lowest": not follow, "patience": 0, "rising": 0, "follow": follow,
            "confidence": 0.0, "margin": 7.5, "max_close": 0, "close": 0, "leader": awaiting or (alive[0] if follow else None),
            "pick": bool(follow), "awaiting": awaiting, "best": {n: scores[n] for n in names},
            "best_step": {n: steps[n] for n in names}, "last": alive[0] if done and alive else None,
            "history": history, "winner": winner, "active": active, "lanes": [], "parallel": False,
            "steps": {n: (None if n == active else steps[n]) for n in names}, "scores": scores,
            "score_steps": {n: steps[n] for n in names},
            "face": {n: [round(scores[n] + 3, 2), round(scores[n] + 1, 2)] for n in names},
            "body": {n: [round(scores[n] - 4, 2), round(scores[n] - 6, 2)] for n in names},
            "prompt_drift": {n: None for n in names},
            "settings": {n: f"learning_rate={1e-4 if n == 'lr_low' else 3e-4:g}" for n in names}, "estimate": est}


def log_lines(job: str, upto: int, every: int = 50) -> list[str]:
    out = [f"[{job}] loading the model", f"[{job}] caching latents", f"[{job}] start training"]
    out += [f"[{job}] step {s}/{upto}  loss {0.4 - s / (upto * 4):.4f}" for s in range(every, upto + 1, every)]
    return out


# ---------------------------------------------------------------- the history records


def keep_record(hist: Path, cfg: dict, run_id: str, started: float, status: dict, state: str, *, folder=...,
                label: str = "", extra: dict | None = None, maps: bool = False) -> dict:
    from rulztrainer import history as H

    rec = H.build_record(cfg, cfg.get("arch", "demo-model"), run_id, started, status, state, updated=started + 600,
                         folder=folder)
    rec["label"] = label
    rec["probe_images"] = H.keep_probe_images(run_id, status, hist)
    if maps:
        H.keep_maps(run_id, rec["job_dir"], hist)
        if (hist / run_id / H.MAPS_SUBDIR / "maps.jsonl").is_file():
            rec["maps"] = True
    rec.update(extra or {})
    H._write(hist / f"{run_id}.json", rec)
    return rec


def make_maps(job: Path, steps=(100, 200, 300)) -> None:
    d = job / "training_maps"
    # trainmaps.TrainingMaps' probes.json: numbered ids (the classic shows id + 1), the picture's own file in `source`
    src = (job.parent.parent / "dataset").as_posix()
    probes = [{"id": i, "key": f"{src}/photo_{i}.png", "image": f"probe_{i}.jpg", "source": f"{src}/photo_{i}.png",
               "dataset": src, "pair": False, "words": ["demo"], "trigger_off": False, "size": [512, 512]}
              for i in range(2)]
    d.mkdir(parents=True, exist_ok=True)
    for i in range(2):
        picture(d / f"probe_{i}.jpg", 70 + i)
    write_json(d / "probes.json", {"probes": probes, "sigmas": [0.25, 0.5, 0.75], "words": ["demo"]})
    grid = {"h": 2, "w": 2, "v": [0.1, 0.2, 0.3, 0.4]}
    with open(d / "maps.jsonl", "w", encoding="utf-8") as f:
        for s in steps:
            maps = {p["id"]: {"0.25": {"loss": grid, "effect": grid}, "0.5": {"loss": grid}} for p in probes}
            f.write(json.dumps({"step": s, "epoch": s // 100, "maps": maps, "bleed": 0.12}) + "\n")


# ---------------------------------------------------------------- release 4e: races in the trainer's own names


def demo_clock(upto: int, start: int = 0) -> dict:
    """A trainclock.Clock dict (to_dict's shape) from `start` to `upto`, 1.2 s a step."""
    from rulztrainer import trainclock

    rows = [[s, round(1.2 * (s - start), 1), round(1.5 * (s - start), 1)] for s in range(start, upto + 1, 50)]
    return {"v": trainclock.VERSION, "rows": rows or [[start, 0.0, 0.0]], "every": 1, "partial": False,
            "shared": False}


def race_status(job: Path, *, run_id: str, total: int, done: bool, turns: list[tuple[str, int, float]],
                race: dict, clocks: dict, seed: int) -> dict:
    """A race's status.json from its turns: (name, step, lift) for each probe in the order the trainer made them;
    name "" is the configuration that trains on after the race (trainer._image_prefix: no prefix then). Each turn makes
    the probe pictures and two sample pictures with that prefix, as trainer.py names them."""
    probes, samples, scores = [], [], []
    for name, s, lift in turns:
        prefix = f"{name}_" if name else ""
        imgs = [str(picture(job / "probes" / f"{prefix}step{s:06d}_{k}_1.png", seed + s + int(lift * 7)))
                for k in ("face", "body")]
        f_, b_ = round(30 + lift + 50 * s / total, 1), round(25 + lift + 40 * s / total, 1)
        c = round((f_ + b_) / 2, 1)
        probes.append({"step": s, "face": f_, "body": b_, "combined": c, "face_ema": f_, "body_ema": b_,
                       "combined_ema": c, "images": imgs})
        for i in range(2):
            p = picture(job / "samples" / f"{prefix}step{s:06d}_{i}.png", seed + 3 * s + i + int(lift * 11))
            samples.append(str(p))
            scores.append({"step": s, "image": str(p), "percent": 50 + lift + 30 * s / total, "body_percent": 45 + i,
                           "face_norm": c + 2, "body_norm": c - 3, "combined_norm": c})
    last = max(s for _, s, _ in turns)
    losses = curve(last, 0.4, 0.12, 0.03, seed)
    st = {"stage": "done" if done else "training", "step": last, "total": total, "loss": losses[-1],
          "avg_loss": losses[-1], "samples": list(reversed(samples)), "saved": [], "error": None, "done": done,
          "losses": losses, "states": [], "run_id": run_id, "lr": 1e-4, "probes": probes, "face_scores": scores,
          "race": race, "clock": None, "clock_racers": clocks, "clock_of": race.get("active"), "race_step": last}
    return st


def race_state(names: list[str], *, alive: list[str], dropped: dict, finished: list[str], winner: str | None,
               follow: bool, steps: dict, active: str | None, settings: dict, history: list[dict]) -> dict:
    """status["race"] as trainer._race_status writes it (RaceSchedule.state() and the per-configuration fields)."""
    return {"names": names, "warmup": 0, "round": len(history) + 1, "alive": alive, "dropped": dropped,
            "manual": [], "stale": [], "finished": finished, "drifted": [], "drift": 0.0, "drift_probes": 2,
            "drift_last": {}, "drift_run": {}, "drop_lowest": not follow, "patience": 0, "rising": False,
            "follow": follow, "confidence": 0.0, "margin": 0.0 if follow else 7.5, "max_close": 3, "close": 0,
            "leader": winner if follow else None, "pick": False, "awaiting": None, "best": {}, "best_step": {},
            "last": alive[0] if len(alive) == 1 else None, "history": history, "winner": winner, "active": active,
            "lanes": [], "parallel": False, "steps": steps, "scores": {}, "score_steps": {}, "face": {}, "body": {},
            "prompt_drift": {}, "settings": settings, "estimate": {}}


def build_races(root: Path, out: Path, hist: Path, add, t0: float) -> dict:
    """Release 4e's race data, in the names trainer.py writes (_image_prefix, _file_tag, _best_tag, _race_drop,
    _race_finish): a finished lowest-drop race of three configurations (two dropped, the winner trains on to the end
    with the run's own names), a finished relay race, and a Fleet split race of two parts (one plain run, one race of
    two configurations), both parts downloaded vast.ai records of one split (fleet_group, fleet_split)."""
    import yaml

    races: dict = {}

    def rows_of(lrs: dict) -> list[dict]:
        return [{"name": n, "learning_rate": lr} for n, lr in lrs.items()]

    def texts(lrs: dict) -> dict:
        return {n: f"learning_rate={lr:g}" for n, lr in lrs.items()}

    # ---- a finished lowest-drop race: lr_high dropped after round 1 (its step 100), lr_mid after round 2 (200);
    # lr_low wins and trains on to 400 as the run
    job = out / "race-lowdrop"
    rid = "race-lowdrop-20261129-210000"
    lrs = {"lr_low": 1e-4, "lr_mid": 2e-4, "lr_high": 4e-4}
    names = list(lrs)
    cfg = config("race-lowdrop", out, 400, race=True, race_configs=rows_of(lrs), probe_every=100,
                 race_drop_lowest=True, race_warmup_probes=0, face_refs=[str(root / "refs" / "face_1.png")])
    history = [{"round": 1, "scores": {"lr_low": 55.0, "lr_mid": 52.0, "lr_high": 40.0},
                "steps": {n: 100 for n in names}, "dropped": "lr_high", "left": {}},
               {"round": 2, "scores": {"lr_low": 62.0, "lr_mid": 51.0}, "steps": {"lr_low": 200, "lr_mid": 200},
                "dropped": "lr_mid", "left": {}}]
    race = race_state(names, alive=["lr_low"], dropped={"lr_high": 1, "lr_mid": 2}, finished=[], winner="lr_low",
                      follow=False, steps={"lr_low": None, "lr_mid": 200, "lr_high": 100}, active="lr_low",
                      settings=texts(lrs), history=history)
    turns = [("lr_low", 100, 5.0), ("lr_mid", 100, 2.0), ("lr_high", 100, -6.0), ("lr_low", 200, 6.0),
             ("lr_mid", 200, 1.0), ("", 300, 7.0), ("", 400, 8.0)]
    st = race_status(job, run_id=rid, total=400, done=True, turns=turns, race=race, seed=61,
                     clocks={"lr_low": demo_clock(400), "lr_mid": demo_clock(200), "lr_high": demo_clock(100)})
    files = [f"race-lowdrop_{n}_000100" for n in names] + ["race-lowdrop_lr_low_000200", "race-lowdrop_lr_mid_000200",
                                                          "race-lowdrop_lr_high_dropped", "race-lowdrop_lr_mid_dropped",
                                                          "race-lowdrop_lr_low_best", "race-lowdrop_best",
                                                          "race-lowdrop_000300", "race-lowdrop"]
    for i, f in enumerate(files):
        demo_lora(job / f"{f}.safetensors", 600 + i)
    st["saved"] = [str(p) for p in sorted(job.glob("*.safetensors"))]
    job_files(job, cfg, st, log_lines("race-lowdrop", 400))
    (job / "race-lowdrop_winner.yaml").write_text(yaml.safe_dump({"job_name": "race-lowdrop", "learning_rate": 1e-4}),
                                                 encoding="utf-8")
    write_json(job / "race.json", {k: v for k, v in race.items() if k not in ("active", "lanes", "parallel", "steps",
                                                                              "scores", "score_steps")})
    keep_record(hist, cfg, rid, t0, st, "finished", label="Race: lowest drop")
    add("race_lowdrop", "history", id=f"history:{rid}", folder=job, record=rid)
    races["lowdrop"] = {"id": f"history:{rid}", "names": names, "winner": "lr_low"}

    # ---- a finished relay race: both train every step, a_fast leaves at the last round (finished), b_slow wins
    job = out / "race-relay"
    rid = "race-relay-20261129-213000"
    lrs = {"a_fast": 3e-4, "b_slow": 1e-4}
    names = list(lrs)
    cfg = config("race-relay", out, 200, race=True, race_configs=rows_of(lrs), probe_every=100, race_follow=True,
                 face_refs=[str(root / "refs" / "face_1.png")])
    history = [{"round": 1, "scores": {"a_fast": 50.0, "b_slow": 53.0}, "steps": {n: 100 for n in names},
                "dropped": None, "left": {}, "leader": "b_slow"},
               {"round": 2, "scores": {"a_fast": 57.0, "b_slow": 60.0}, "steps": {n: 200 for n in names},
                "dropped": None, "left": {}, "leader": "b_slow", "final": True}]
    race = race_state(names, alive=["b_slow"], dropped={"a_fast": 2}, finished=["a_fast"], winner="b_slow",
                      follow=True, steps={"a_fast": 200, "b_slow": None}, active="b_slow", settings=texts(lrs),
                      history=history)
    turns = [("a_fast", 100, 1.0), ("b_slow", 100, 3.0), ("a_fast", 200, 4.0), ("b_slow", 200, 6.0)]
    st = race_status(job, run_id=rid, total=200, done=True, turns=turns, race=race, seed=71,
                     clocks={n: demo_clock(200) for n in names})
    for i, f in enumerate(["race-relay_a_fast_000100", "race-relay_b_slow_000100", "race-relay_a_fast_final",
                           "race-relay_best", "race-relay"]):
        demo_lora(job / f"{f}.safetensors", 700 + i)
    st["saved"] = [str(p) for p in sorted(job.glob("*.safetensors"))]
    job_files(job, cfg, st, log_lines("race-relay", 200))
    keep_record(hist, cfg, rid, t0 + 600, st, "finished", label="Race: relay")
    add("race_relay", "history", id=f"history:{rid}", folder=job, record=rid)
    races["relay"] = {"id": f"history:{rid}", "names": names, "winner": "b_slow"}

    # ---- a Fleet split race of two parts (rulz_fleet.plan with split=2): split-race_hi is a plain run (one row),
    # split-race_part2 a race of two (lo dropped after round 1, mid wins and trains on); both downloaded and imported
    group, sid = "split-race", "split-race-demo00000001"
    parts = ["split-race_hi", "split-race_part2"]
    split = {"fleet_group": group, "fleet_split": {"id": sid, "parts": parts}}
    downloads = root / "vast_downloads" / "4242"
    races["split"] = {"group": group, "split": sid, "parts": {}}

    job = downloads / "split-race_hi"
    rid = "vast-4242-split-race_hi-20261129-220000"
    cfg = config("split-race_hi", out, 300, learning_rate=4e-4, probe_every=100)
    # (the instance's status.json carries its own run id, not the imported record's "vast-..." one)
    st = status_for(job, 300, 300, run_id="split-race_hi-20261129-220000", done=True, seed=81)
    for s in (100, 200, 300):
        demo_lora(job / f"split-race_hi_{s:06d}.safetensors", 800 + s)
    demo_lora(job / "split-race_hi.safetensors", 899)
    job_files(job, cfg, st, log_lines("split-race_hi", 300))
    keep_record(hist, cfg, rid, t0 + 1200, st, "finished", folder=job, label="Split race: hi",
                extra={"source": {"kind": "vast", "gpu": "RTX 5090", "key": "4242-split-race_hi", "instance": 4242},
                       "job_dir": str(job), **split})
    add("split_hi", "history", id=f"history:{rid}", folder=job, record=rid)
    races["split"]["parts"]["split-race_hi"] = {"id": f"history:{rid}", "names": []}

    job = downloads / "split-race_part2"
    rid = "vast-4242-split-race_part2-20261129-223000"
    lrs = {"lo": 5e-5, "mid": 2e-4}
    names = list(lrs)
    cfg = config("split-race_part2", out, 300, race=True, race_configs=rows_of(lrs), probe_every=100,
                 race_drop_lowest=True, race_warmup_probes=0)
    history = [{"round": 1, "scores": {"lo": 41.0, "mid": 55.0}, "steps": {n: 100 for n in names}, "dropped": "lo",
                "left": {}}]
    race = race_state(names, alive=["mid"], dropped={"lo": 1}, finished=[], winner="mid", follow=False,
                      steps={"lo": 100, "mid": None}, active="mid", settings=texts(lrs), history=history)
    turns = [("lo", 100, -4.0), ("mid", 100, 3.0), ("", 200, 5.0), ("", 300, 6.0)]
    st = race_status(job, run_id="split-race_part2-20261129-223000", total=300, done=True, turns=turns, race=race, seed=91,
                     clocks={"lo": demo_clock(100), "mid": demo_clock(300)})
    for i, f in enumerate(["split-race_part2_lo_000100", "split-race_part2_mid_000100", "split-race_part2_lo_dropped",
                           "split-race_part2_000200", "split-race_part2"]):
        demo_lora(job / f"{f}.safetensors", 900 + i)
    job_files(job, cfg, st, log_lines("split-race_part2", 300))
    keep_record(hist, cfg, rid, t0 + 1800, st, "finished", folder=job, label="Split race: part 2",
                extra={"source": {"kind": "vast", "gpu": "RTX 5090", "key": "4242-split-race_part2", "instance": 4242},
                       "job_dir": str(job), **split})
    add("split_part2", "history", id=f"history:{rid}", folder=job, record=rid)
    races["split"]["parts"]["split-race_part2"] = {"id": f"history:{rid}", "names": names}
    return races


# ---------------------------------------------------------------- the whole demo


def build(root: Path, live: bool = False) -> dict:
    """Make the demo under `root`; returns what demo.json holds."""
    root = Path(root).resolve()
    use_env(root)
    from rulztrainer import storage
    from rulztrainer.train_queue import TrainQueue

    out, hist = root / "output", root / "history"
    for d in (root / "home", out, hist):
        d.mkdir(parents=True, exist_ok=True)
    storage.set_history_dir(hist)
    info: dict = {"root": str(root), "output": str(out), "history": str(hist), "runs": {}}

    def add(name: str, kind: str, **kw) -> None:
        info["runs"][name] = {"kind": kind, **{k: str(v) if isinstance(v, Path) else v for k, v in kw.items()}}

    t0 = NOW - 86400

    # a finished run with likeness probes and fake LoRA files
    job = out / "finished-elena"
    rid = "finished-elena-20261129-100000"
    cfg = config("finished-elena", out, 300, probe_face_prompt="a portrait of elena, soft light")
    st = status_for(job, 300, 300, run_id=rid, done=True, seed=3)
    for step in (100, 200, 300):
        fake_safetensors(job / f"finished-elena_{step:06d}.safetensors", step)
    fake_safetensors(job / "finished-elena.safetensors")
    fake_safetensors(job / "finished-elena_best.safetensors")
    st["saved"] = [str(p) for p in sorted(job.glob("*.safetensors"))]
    job_files(job, cfg, st, log_lines("finished-elena", 300))
    keep_record(hist, cfg, rid, t0, st, "finished", label="Finished with probes")
    add("finished", "history", id=f"history:{rid}", folder=job, record=rid)

    # a second finished run for Compare: probes every 50 steps (shared with the first one at 100, 200 and 300 and
    # also at 50, 150 ...), checkpoints at some steps only, and another face probe prompt (the page flags it)
    job = out / "finished-mia"
    rid = "finished-mia-20261129-103000"
    cfg = config("finished-mia", out, 400, probe_face_prompt="a portrait of mia, studio light", learning_rate=2e-4)
    st = status_for(job, 400, 400, run_id=rid, done=True, probes_every=50, samples_every=200, seed=4)
    for step in (150, 250):
        fake_safetensors(job / f"finished-mia_{step:06d}.safetensors", step)
    fake_safetensors(job / "finished-mia.safetensors")
    st["saved"] = [str(p) for p in sorted(job.glob("*.safetensors"))]
    job_files(job, cfg, st, log_lines("finished-mia", 400))
    keep_record(hist, cfg, rid, t0 + 1800, st, "finished", label="Finished, probes every 50")
    add("finished_b", "history", id=f"history:{rid}", folder=job, record=rid)

    # a failed run
    job = out / "failed-run"
    rid = "failed-run-20261129-110000"
    cfg = config("failed-run", out, 300)
    st = status_for(job, 120, 300, run_id=rid, error="CUDA out of memory (demo)", seed=5)
    job_files(job, cfg, st, log_lines("failed-run", 120) + ["[failed-run] RuntimeError: CUDA out of memory"])
    keep_record(hist, cfg, rid, t0 + 3600, st, "error")
    add("failed", "history", id=f"history:{rid}", folder=job, record=rid)

    # a stopped run
    job = out / "stopped-run"
    rid = "stopped-run-20261129-120000"
    cfg = config("stopped-run", out, 300)
    st = status_for(job, 200, 300, run_id=rid, seed=7)
    job_files(job, cfg, st, log_lines("stopped-run", 200))
    keep_record(hist, cfg, rid, t0 + 7200, st, "stopped")
    add("stopped", "history", id=f"history:{rid}", folder=job, record=rid)

    # an interrupted record: it says running, no process runs it
    job = out / "interrupted-run"
    rid = "interrupted-run-20261129-130000"
    cfg = config("interrupted-run", out, 300)
    st = status_for(job, 150, 300, run_id=rid, seed=9)
    job_files(job, cfg, st, log_lines("interrupted-run", 150))
    keep_record(hist, cfg, rid, t0 + 10800, st, "running")
    add("interrupted", "history", id=f"history:{rid}", folder=job, record=rid)

    # a finished race
    job = out / "race-run"
    rid = "race-run-20261129-140000"
    names = ["lr_low", "lr_high"]
    cfg = config("race-run", out, 300, race=names)
    race = race_block(names, round_=3, dropped={"lr_high": 1}, winner="lr_low", done=True)
    st = status_for(job, 300, 300, run_id=rid, done=True, race=race, seed=11)
    job_files(job, cfg, st, log_lines("race-run", 300))
    keep_record(hist, cfg, rid, t0 + 14400, st, "finished")
    add("race", "history", id=f"history:{rid}", folder=job, record=rid)

    # a relay race waiting for a pick (race_pick): not live here, so its buttons only show
    job = out / "race-pick"
    rid = "race-pick-20261129-143000"
    cfg = config("race-pick", out, 300, race=names, race_follow=True, race_pick=True)
    race = race_block(names, round_=1, awaiting="lr_low", follow=True)
    st = status_for(job, 200, 300, run_id=rid, race=race, seed=12)
    job_files(job, cfg, st, log_lines("race-pick", 200))
    keep_record(hist, cfg, rid, t0 + 15000, st, "running")
    add("race_pick", "history", id=f"history:{rid}", folder=job, record=rid)

    # a record-less run: a job folder nobody kept a record of
    job = out / "local-only"
    cfg = config("local-only", out, 300)
    st = status_for(job, 300, 300, done=True, seed=13)
    job_files(job, cfg, st, log_lines("local-only", 300))
    add("local", "local", folder=job)

    # a record whose job folder is gone: only the kept pictures and maps remain
    job = out / "gone-run"
    rid = "gone-run-20261128-090000"
    cfg = config("gone-run", out, 300)
    st = status_for(job, 300, 300, run_id=rid, done=True, seed=15)
    make_maps(job)
    job_files(job, cfg, st, log_lines("gone-run", 300))
    keep_record(hist, cfg, rid, t0 - 86400, st, "finished", maps=True)
    import shutil

    shutil.rmtree(job)
    add("gone", "history", id=f"history:{rid}", record=rid, folder=job)

    # a training-maps run
    job = out / "maps-run"
    rid = "maps-run-20261129-150000"
    cfg = config("maps-run", out, 300, training_maps=True)
    st = status_for(job, 300, 300, run_id=rid, done=True, seed=17)
    make_maps(job)
    job_files(job, cfg, st, log_lines("maps-run", 300))
    keep_record(hist, cfg, rid, t0 + 18000, st, "finished", maps=True)
    add("maps", "history", id=f"history:{rid}", folder=job, record=rid)

    # loss watch and region watch
    job = out / "watch-run"
    rid = "watch-run-20261129-160000"
    cfg = config("watch-run", out, 300, loss_watch=True, region_watch=True)
    st = status_for(job, 300, 300, run_id=rid, done=True, seed=19)
    # the shapes of losswatch.LossWatch.summary() and regionwatch.RegionWatch.summary()
    DATASET = (out.parent / "dataset").as_posix()  # (a name only: the demo has no dataset folder)
    verdicts = ["stuck", "suspect", "healthy", "healthy", "healthy", "easy", "excluded", "new"]
    lw_rows = [{"image": f"img_{i:03d}.png", "path": f"{DATASET}/img_{i:03d}.png", "verdict": v,
                "residual": round(0.7 + 0.11 * i, 3), "ema": round(0.75 + 0.1 * i, 3), "trend": round(4.0 - i, 1),
                "multiplier": 1.0 if v != "stuck" else 1.25, "seen": 3, "stuck_epochs": 2 if v == "stuck" else 0}
               for i, v in enumerate(verdicts)]
    st["loss_watch"] = {"epoch": 3, "step": 300, "counts": {"healthy": 3, "easy": 1, "suspect": 1, "stuck": 1,
                                                            "excluded": 1, "new": 1},
                        "median": 1.012, "fence": 1.84, "rows": lw_rows, "active": 7, "total": 8}
    rw_rows = [{"image": f"img_{i:03d}.png", "path": f"{DATASET}/img_{i:03d}.png", "seen": 3,
                "background": round(0.82 + 0.09 * i, 3), "clothes": round(0.9 + 0.05 * i, 3),
                "sweep_background": None, "sweep_clothes": None,
                "weights": "face x1.00 / hair x1.00 / skin x1.00 / clothes x1.00 / background x0.85" if i > 3 else "",
                "cells": "120 / 80 / 210 / 160 / 454"} for i in range(6)]
    st["region_watch"] = {"epoch": 3, "step": 300, "frozen": True, "late": False, "baseline": 64,
                          "baseline_min": 64, "learned": {"face": 0.62, "hair": 0.48, "skin": 0.55, "clothes": 0.41,
                                                          "background": 0.37},
                          "contrast": {"background": {"median": 1.07, "pictures": 6},
                                       "clothes": {"median": 0.98, "pictures": 6}},
                          "pictures": 6, "unread": 0, "steer": None, "steer_off": "", "rows": rw_rows,
                          "history": [{"step": 100 * e, "learned": {"face": 0.2 * e, "hair": 0.16 * e,
                                                                     "skin": 0.18 * e, "clothes": 0.14 * e,
                                                                     "background": 0.12 * e}} for e in (2, 3)]}
    job_files(job, cfg, st, log_lines("watch-run", 300))
    keep_record(hist, cfg, rid, t0 + 21600, st, "finished")
    add("watch", "history", id=f"history:{rid}", folder=job, record=rid)

    # sample videos and clips
    job = out / "video-run"
    rid = "video-run-20261129-170000"
    cfg = config("video-run", out, 200, arch="demo-video")
    st = status_for(job, 200, 200, run_id=rid, done=True, videos=True, seed=21)
    (job / "samples").mkdir(parents=True, exist_ok=True)
    job_files(job, cfg, st, log_lines("video-run", 200))
    for p in sorted((job / "samples").glob("*_0.png")):
        p.with_suffix(".mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 24)
    keep_record(hist, cfg, rid, t0 + 25200, st, "finished")
    add("video", "history", id=f"history:{rid}", folder=job, record=rid)

    # a vast.ai record (its files live on the rental; only the record is here)
    rid = "vast-4242-vast-run-20261129-180000"
    cfg = config("vast-run", out, 300)
    st = status_for(out / "_vast_scratch", 300, 300, run_id=rid, done=True, seed=23)
    shutil.rmtree(out / "_vast_scratch", ignore_errors=True)
    keep_record(hist, cfg, rid, t0 + 28800, st, "running", folder=None,
                extra={"source": {"kind": "vast", "gpu": "RTX 5090", "key": "4242", "instance": 4242}, "job_dir": ""})
    add("vast", "history", id=f"history:{rid}", record=rid)

    # the 3,000-step run
    job = out / "big-run"
    rid = "big-run-20261129-190000"
    cfg = config("big-run", out, BIG_STEPS)
    st = status_for(job, BIG_STEPS, BIG_STEPS, samples_every=500, probes_every=250, run_id=rid, done=True, seed=29)
    job_files(job, cfg, st, log_lines("big-run", BIG_STEPS, 100))
    keep_record(hist, cfg, rid, t0 + 32400, st, "finished")
    add("big", "history", id=f"history:{rid}", folder=job, record=rid)

    # release 4d: an experiment of two arms x three seeds (finished, probe scores that differ by arm and seed), each run
    # with real tiny LoRA files (step checkpoints for post-hoc EMA, a final file for the seed soup), face references
    # and a probe prompt (the probe-selected soup's check), and a dataset folder, all inside DIR
    refs, data = root / "refs", root / "dataset_exp"
    picture(refs / "face_1.png", 91)
    for i in range(2):
        picture(data / f"photo_{i}.png", 93 + i)
        (data / f"photo_{i}.txt").write_text("a photo of demo", encoding="utf-8")
    info["experiment"] = {"name": DEMO_EXPERIMENT, "arms": {}}
    jitter = {1: -1.5, 2: 0.4, 3: 1.1}
    for a, (arm, rank, lift) in enumerate((("rank 16", 16, 0.0), ("rank 32", 32, 5.0))):
        ids = []
        for seed in (1, 2, 3):
            name = f"exp-r{rank}-s{seed}"
            job = out / name
            rid = f"{name}-20261129-2{a}{seed}000"
            cfg = config(name, out, 300, lora_rank=rank, seed=seed, experiment=DEMO_EXPERIMENT, experiment_arm=arm,
                         probe_face_prompt="a portrait of elena, soft light", probe_every=100,
                         face_refs=[str(refs / "face_1.png")], datasets=[{"path": str(data)}],
                         resolutions=[0.25])  # (megapixels: the soup run's config passes Start's checks)
            st = status_for(job, 300, 300, run_id=rid, done=True, seed=40 + 10 * a + seed)
            shift = lift + jitter[seed]
            for p in st["probes"]:  # (each run its own numbers: the report has a spread and a gap between the arms)
                for k in ("face", "body", "combined", "face_ema", "body_ema", "combined_ema"):
                    p[k] = round(p[k] + shift, 1)
            for step in (100, 200, 300):
                demo_lora(job / f"{name}_{step:06d}.safetensors", 1000 * seed + step + a, step=step)
            demo_lora(job / f"{name}.safetensors", 1000 * seed + 300 + a, step=300)
            st["saved"] = [str(p) for p in sorted(job.glob("*.safetensors"))]
            job_files(job, cfg, st, log_lines(name, 300))
            keep_record(hist, cfg, rid, t0 + 36000 + 600 * (3 * a + seed), st, "finished",
                        label=f"Experiment {arm}, seed {seed}")
            add(f"exp_r{rank}_s{seed}", "history", id=f"history:{rid}", folder=job, record=rid)
            ids.append(f"history:{rid}")
        info["experiment"]["arms"][arm] = ids
    # release 4d slice 2: the first experiment run is the model card's demo run (LoRA files, probe pictures by step), and
    # one finished Score sample folders run (its workbook and numbers made from made-up scores, nothing scored)
    info["card_run"] = info["experiment"]["arms"]["rank 16"][0]
    info["score_run"] = seed_score_run(root, out)

    # release 4e: races as Compare columns (a finished lowest-drop race, a relay race, a two-part Fleet split)
    info["races"] = build_races(root, out, hist, add, t0 + 43200)

    # two waiting queue entries
    q = TrainQueue(out / "_queue.json")
    q.clear()  # a rebuild of an earlier demo folder starts the queue afresh
    first = q.add(config("queued-one", out, 300), "First waiting")
    second = q.add(config("queued-two", out, 500), "Second waiting")
    q.set_paused(True)
    info["queue"] = [first["id"], second["id"]]

    # the live run (a stand-in process; its folder is the job folder of JOB while serving)
    if live:
        job = out / "live-run"
        job.mkdir(parents=True, exist_ok=True)
        cfg = config("live-run", out, 600)
        job_files(job, cfg, status_for(job, 0, 600, run_id="live-run-20261130-100000", seed=31),
                  ["[live-run] start training"])
        info["live"] = {"folder": str(job), "run_id": "live-run-20261130-100000"}
    info["tests"] = seed_tests(root)
    info["fleet"] = seed_fleet(root)  # phase 6: the demo's Fleet (make_hooks(..., fleet=True) reads it)
    import demo_vast

    info["vast"] = demo_vast.seed_vast(root)  # phase 6: vast.ai's fakes (account, offers, machine lists, spend)

    import demo_datasets  # phase 5 (Datasets): a few small datasets under DIR/datasets

    info["datasets"] = demo_datasets.seed(root)
    write_json(root / "demo.json", info)
    return info


# ---------------------------------------------------------------- release 4d slice 2: card upload and Score folders

DEMO_SCORE_RUN = "sf20261130-090000-d3e0"
DEMO_NO_SCORER = "Demo: scoring does not run here (no GPU or model is used); this run is only a demo entry."


def seed_score_run(root: Path, out: Path) -> str:
    """output/_compare/<DEMO_SCORE_RUN>/: a finished scoring of two experiment runs' probe pictures, as
    `python -m rulztrainer.score_folders --status` leaves it (run.json, status.json, likeness_runs.xlsx and .json), its
    scores made up from the step (score_folders.export writes the files; nothing is scored)."""
    from rulztrainer import score_folders as SF

    d = root / "output" / "_compare" / DEMO_SCORE_RUN
    d.mkdir(parents=True, exist_ok=True)
    runs = [("Experiment rank 16, seed 1", out / "exp-r16-s1" / "probes"),
            ("Experiment rank 32, seed 1", out / "exp-r32-s1" / "probes")]
    pics = []
    for i, (name, folder) in enumerate(runs):
        for p in SF.collect(name, folder):
            s = p.step or 0
            p.face = round(0.30 + 0.0012 * s + 0.03 * i, 4) if p.kind != "body" else None
            p.gold = None
            p.faces = 1 if p.kind != "body" else None
            pics.append(p)
    from dataclasses import asdict

    result = {"pictures": [asdict(p) for p in pics], "refs": {"face": ["face_1.png"], "face_level": 0.8},
              "runs": [n for n, _ in runs], "baseline": False, "steps_from": "file names"}
    wb = SF.export(result, d / "likeness_runs.xlsx", 0.7)
    lines = SF.summary_lines(result, 0.7)
    write_json(d / "run.json", {"id": DEMO_SCORE_RUN, "created": NOW - 3600, "pid": None, "device": "cpu",
                                "runs": [[n, str(f)] for n, f in runs], "face_refs": [str(root / "refs" / "face_1.png")],
                                "body_refs": [], "baseline": None, "face_weight": 0.7, "baseline_typed": None,
                                "sources": [{"name": n, "source": "run", "id": None, "path": None} for n, _ in runs]})
    write_json(d / "status.json", {"state": "done", "text": "Done.", "frac": 1.0, "updated": NOW - 3000, "pid": None,
                                   "summary": lines, "workbook": wb.name, "data": "likeness_runs.json",
                                   "pictures": len(pics)})
    return DEMO_SCORE_RUN


class DemoHub:
    """The demo's Hugging Face client (hooks.hf_api_factory): repo "demo/existing-repo" exists (private), any other is
    new; create_repo and create_commit are recorded in `calls` and upload nothing. Nothing here reaches a network, and
    the token given is never kept (only whether there was one)."""

    EXISTING = {"demo/existing-repo": True}

    def __init__(self):
        self.calls: list[tuple] = []

    def factory(self, token):
        hub = self

        class Api:
            def repo_info(self, repo_id, repo_type="model", **kw):
                hub.calls.append(("repo_info", repo_id, token is not None))
                from types import SimpleNamespace

                if repo_id not in hub.EXISTING:
                    from huggingface_hub.errors import RepositoryNotFoundError

                    raise RepositoryNotFoundError("demo: no such repo", response=SimpleNamespace(
                        status_code=404, headers={}, request=None))
                return SimpleNamespace(private=hub.EXISTING[repo_id])

            def create_repo(self, repo_id, private=True, exist_ok=False, repo_type="model", **kw):
                hub.calls.append(("create_repo", repo_id, private))
                if repo_id in hub.EXISTING and not exist_ok:
                    from types import SimpleNamespace

                    e = RuntimeError("demo: 409 Conflict, the repo exists")
                    e.response = SimpleNamespace(status_code=409)
                    raise e
                hub.EXISTING = {**hub.EXISTING, repo_id: private}

            def create_commit(self, repo_id, operations, commit_message="", repo_type="model", **kw):
                hub.calls.append(("create_commit", repo_id, sorted(o.path_in_repo for o in operations)))

        return Api()


def demo_score_launch(folder: Path, cmd: list[str], base=None) -> int:
    """The demo's scoring launch (webui.sf_start's `launch`): no process; the run ends at once as failed, saying the
    demo does not score."""
    write_json(Path(folder) / "status.json", {"state": "failed", "text": "", "frac": None, "updated": time.time(),
                                              "pid": None, "error": DEMO_NO_SCORER})
    return os.getpid()


DEMO_NO_INTRUDERS = "The demo does not run Intruder reduction: nothing was started."


def demo_intruder_launch(folder: Path, cmd: list[str], base=None) -> int:
    """The demo's Intruder reduction launch (webui.it_launch): no process; the run ends at once as failed, saying the
    demo does not reduce."""
    write_json(Path(folder) / "status.json", {"state": "failed", "text": "", "updated": time.time(),
                                              "error": DEMO_NO_INTRUDERS})
    return os.getpid()


DEMO_NO_HELPER = "The demo does not load models or download anything: nothing was done."


def demo_helper_text(*a, **k) -> str:
    """The demo's Download / verify model, Download now and Check body references (webui's): no model, no network."""
    return DEMO_NO_HELPER


def demo_helper_pictures(*a, **k) -> tuple[str, list]:
    """The demo's Analyse faces & preview crops, Preview region maps, Preview reference faces and Scan dataset: no
    face model, and no folder outside DIR is read."""
    return DEMO_NO_HELPER, []


def no_network_hub(*a, **k):
    raise RuntimeError("demo: the real Hugging Face client must not be used here")


# ---------------------------------------------------------------- Test LoRAs (release 4c): tests and a fake instance

DEMO_INSTANCE = "4242"
DEMO_TEST_PROMPTS = ["a portrait of elena, soft light", "elena standing in a park, full body"]
DEMO_NO_TESTER = "Demo: the tester does not run here (no GPU is used); this test is only a demo entry."


def demo_test_spec(tid: str, name: str, contestants: list[dict]) -> dict:
    return {"version": 1, "test_id": tid, "name": name, "created": "2026-11-30T09:00:00Z",
            "contestants": contestants, "soups": [], "prompts": DEMO_TEST_PROMPTS, "prompt_kinds": ["face", "body"],
            "seeds": [1, 2], "strengths": [0.8, 1.0],
            "render": {"width": None, "height": None, "steps": None, "cfg": None, "negative": None},
            "scoring": {"face_refs": None, "body_refs": None, "from_contestant": "c1"}, "devices": ["cuda:0"]}


def demo_test_cells(spec: dict, upto: int | None = None) -> list[dict]:
    """The cells of a demo test in render order (contestant, strength, prompt, seed), the first `upto` of them."""
    cells = []
    for ci, c in enumerate(spec["contestants"]):
        for s in spec["strengths"]:
            for pi in range(len(spec["prompts"])):
                for seed in spec["seeds"]:
                    rnd = random.Random(f"{c['id']}-{s}-{pi}-{seed}")
                    face = round(50 + 10 * s + 5 * ci + rnd.uniform(-3, 3), 2) if pi == 0 else None
                    body = round(45 + 8 * s + 3 * ci + rnd.uniform(-3, 3), 2)
                    gold = round(55 + 6 * s + rnd.uniform(-3, 3), 2) if pi == 0 else None
                    combined = round(((face or body) + body) / 2, 2)
                    cells.append({"contestant": c["id"], "strength": s, "prompt": pi, "seed": seed,
                                  "image": f"images/{c['id']}/s{s:.2f}_p{pi}_seed{seed}.png",
                                  "face": face, "body": body, "gold": gold, "combined": combined})
    return cells if upto is None else cells[:upto]


def demo_measures(d: Path, spec: dict, cells: list[dict], columns: list[dict]) -> dict:
    """The extra measures and the suggestion of a demo test, by testmeasures' own rules: the framing is made up (the
    last LoRA's strength 1.0 loses the full body), clarity is read from the demo pictures, and copies are not checked
    (a demo run has no dataset folder)."""
    from rulztrainer import promptcheck, testmeasures

    order = [c["id"] for c in spec["contestants"]]
    expects = [promptcheck.guess_expect(p) for p in spec["prompts"]]
    frames = {c["image"]: {"frame": "upper" if c["contestant"] == order[-1] and c["strength"] == 1.0
                           else expects[c["prompt"]], "people": 1} for c in cells if expects[c["prompt"]]}
    measures, suggested = testmeasures.measure(
        d, cells, columns, order=order, expects=expects, full=len(spec["prompts"]) * len(spec["seeds"]),
        frames=frames, why_no_frames=None, configs={c: [{"dataset_dir": "datasets/demo"}] for c in order}, base=d,
        make_checker=None)
    return {"measures": measures, "suggested": suggested}


def demo_test_folder(d: Path, spec: dict, status: dict, upto: int | None, results: bool, complete: bool = True,
                     shas: dict | None = None) -> None:
    """A test folder as the tester writes it: spec.json, status.json, the pictures, and results.json (best strength
    and winner by loratest's own rules). The results name the tested files by their real SHA-256, so Pick can remember
    a strength for them: shas {contestant id: hex} for files that are not under the demo folder."""
    from rulztrainer import loratest

    def sha(c: dict) -> str:
        f = d.parents[2] / c["lora"]
        return (shas or {}).get(c["id"]) or (loratest.sha256_of(f) if f.is_file() else "0" * 64)

    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "spec.json", spec)
    cells = demo_test_cells(spec, upto)
    for i, c in enumerate(cells):
        picture(d / c["image"], 300 + i, size=64)
    if results:
        order = [c["id"] for c in spec["contestants"]]
        columns = loratest.build_columns(cells, order)
        best, winner = loratest.pick_best(columns, order)
        extra = demo_measures(d, spec, cells, columns)
        write_json(d / "results.json", {
            **extra,
            "version": 1, "test_id": spec["test_id"], "complete": complete, "scale": "run", "scale_note": None,
            "contestants": [{"id": c["id"], "label": c["label"], "lora": c["lora"], "sha256": sha(c), "kind": "file"}
                            for c in spec["contestants"]],
            "cells": cells, "columns": loratest._round_columns(columns), "best_strength": best,
            "winner": None if winner is None else {"contestant": winner["contestant"], "strength": winner["strength"],
                                                   "combined": winner["combined"]},
            "render": {"width": 512, "height": 512, "steps": 20, "cfg": 3.5, "seconds": 61.2, "gpus": ["cuda:0"]}})
    write_json(d / "status.json", status)


def seed_tests(root: Path) -> dict:
    """The demo's LoRA tests: on this PC one each queued, running, done, stopped (part of the pictures) and failed;
    under the demo's Fleet downloads folder (DIR/fleet) one finished test of instance 4242, with the remote.json this
    PC writes (run ids and the instance files it sent). The queued and running ones are made live by freshen_tests
    when serving. Returns {name: test id} (and "instance")."""
    import shutil

    tests = root / "output" / "_tests"
    shutil.rmtree(tests, ignore_errors=True)
    shutil.rmtree(root / "fleet" / DEMO_INSTANCE / "_tests", ignore_errors=True)
    elena, mia = "finished-elena-20261129-100000", "finished-mia-20261129-103000"
    local = [{"id": "c1", "label": "Finished with probes · 000200",
              "lora": "output/finished-elena/finished-elena_000200.safetensors",
              "config": "output/finished-elena/config.yaml", "run_id": elena},
             {"id": "c2", "label": "Finished, probes every 50 · final",
              "lora": "output/finished-mia/finished-mia.safetensors", "config": "output/finished-mia/config.yaml",
              "run_id": mia}]
    ids = {"done": "t20261130-090000-d0e1", "stopped": "t20261130-080000-5709", "failed": "t20261130-070000-fa11",
           "running": "t20261130-093000-a11e", "queued": "t20261130-094000-9e9e"}
    total = 16
    demo_test_folder(tests / ids["done"], demo_test_spec(ids["done"], "Elena against Mia", local),
                     {"state": "done", "test_id": ids["done"], "pid": None, "done": total, "total": total}, None, True)
    demo_test_folder(tests / ids["stopped"], demo_test_spec(ids["stopped"], "Stopped part way", local),
                     {"state": "stopped", "test_id": ids["stopped"], "pid": None, "done": 9, "total": total}, 9, True,
                     complete=False)
    demo_test_folder(tests / ids["failed"], demo_test_spec(ids["failed"], "Out of memory", local),
                     {"state": "failed", "test_id": ids["failed"], "pid": None, "done": 3, "total": total,
                      "error": "CUDA out of memory (demo)"}, 3, False)
    demo_test_folder(tests / ids["running"], demo_test_spec(ids["running"], "Rendering now", local),
                     {"state": "rendering", "test_id": ids["running"], "pid": None, "done": 5, "total": total}, 5,
                     False)
    demo_test_folder(tests / ids["queued"], demo_test_spec(ids["queued"], "Waiting to start", local),
                     {"state": "queued", "test_id": ids["queued"], "pid": None, "done": 0, "total": total}, 0, False)
    vast = "vast-4242-vast-run-20261129-180000"
    remote = [{"id": "c1", "label": "vast-run · 000200", "lora": "output/vast-run/vast-run_000200.safetensors",
               "config": "output/vast-run/config.yaml", "run_id": vast},
              {"id": "c2", "label": "vast-run · final", "lora": "output/vast-run/vast-run.safetensors",
               "config": "output/vast-run/config.yaml", "run_id": vast}]
    tid = "t20261130-060000-4242"
    d = root / "fleet" / DEMO_INSTANCE / "_tests" / tid
    demo_test_folder(d, demo_test_spec(tid, "On instance 4242", remote),
                     {"state": "done", "test_id": tid, "pid": 4321, "done": total, "total": total}, None, True,
                     shas={"c1": hashlib.sha256(demo_lora_bytes(200)).hexdigest(),
                           "c2": hashlib.sha256(demo_lora_bytes(1)).hexdigest()})
    write_json(d / "remote.json", {"instance": DEMO_INSTANCE, "test_id": tid, "pulled": True,
                                   "run_ids": {"c1": vast, "c2": vast},
                                   "loras": {"c1": remote[0]["lora"], "c2": remote[1]["lora"]}})
    return {**ids, "instance": tid}


def freshen_tests(root: Path) -> None:
    """Make the demo's running and queued tests live for as long as the server runs: both carry this server's own pid
    and start time, as a real tester process writes them once it has started (a queued test whose process runs stays
    queued; without a pid it would read as failed after loratest.QUEUED_START_GAP seconds)."""
    info = json.loads((root / "demo.json").read_text(encoding="utf-8")).get("tests") or {}
    tests = root / "output" / "_tests"
    me = {"pid": os.getpid()}
    try:
        import psutil

        me["pid_created"] = psutil.Process(os.getpid()).create_time()
    except Exception:  # noqa: BLE001
        pass
    if info.get("running") and (tests / info["running"]).is_dir():
        write_json(tests / info["running"] / "status.json",
                   {"state": "rendering", "test_id": info["running"], **me, "done": 5, "total": 16, "eta_s": 330,
                    "current": "c1 at 1.00, prompt 1, seed 2"})
    if info.get("queued") and (tests / info["queued"]).is_dir():
        write_json(tests / info["queued"] / "status.json",
                   {"state": "queued", "test_id": info["queued"], **me, "done": 0, "total": 16})


class DemoDone:
    def __init__(self, out: str = "", err: str = "", code: int = 0):
        self.stdout, self.stderr, self.returncode = out.encode(), err.encode(), code


def demo_lora_bytes(seed: int) -> bytes:
    header = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    return struct.pack("<Q", len(header)) + header + struct.pack("<ff", seed, seed + 1)


class DemoRemote:
    """The demo's instance 4242: answers rulz_agent's commands from a table and DIR/fleet, contacts nothing. It has
    the vast.ai record's job (vast-run) and one more; test-start and test-stop are refused (nothing runs here)."""

    JOBS = ("vast-run", "other-run")

    def __init__(self, root: Path, iid: str):
        self.root, self.iid = Path(root), str(iid)
        self.calls: list = []

    def files(self, job: str) -> dict:
        out = [{"path": f"{job}/{job}_000200.safetensors", "size": len(demo_lora_bytes(200)), "mtime": NOW - 600},
               {"path": f"{job}/{job}.safetensors", "size": len(demo_lora_bytes(1)), "mtime": NOW - 300},
               {"path": f"{job}/config.yaml", "size": 64, "mtime": NOW - 900}]
        return {"base": "/workspace/RulzTrainer/output", "files": out}

    def agent_json(self, *args):
        self.calls.append(args)
        if self.iid != DEMO_INSTANCE:
            raise SystemExit(f"Demo: no instance {self.iid}")
        if args[0] == "jobs":
            return [{"job": j, "modified": NOW - i * 100, "running": False} for i, j in enumerate(self.JOBS)]
        if args[0] == "status":
            return {"gpus": [{"name": "RTX 5090 (demo)", "memory_total_mb": 32607}]}
        if args[0] == "files" and len(args) > 1 and args[1] in self.JOBS:
            return self.files(args[1])
        if args[0] == "files":
            return {"base": "/workspace/RulzTrainer", "files": []}
        raise SystemExit(f"Demo: {args[0]} is not answered here")

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        self.calls.append(args)
        if args[0] == "test-status" and len(args) > 1:
            d = self.root / "fleet" / self.iid / "_tests" / str(args[1])
            if not (d / "status.json").is_file():
                return DemoDone(err=f"[refused] No test named {args[1]}", code=1)
            return DemoDone(out=(d / "status.json").read_text(encoding="utf-8"))
        if args[0] == "test-start":
            return DemoDone(err="[refused] Demo instance: tests are not started here (nothing is contacted).", code=1)
        if args[0] == "test-stop":
            return DemoDone(err="[refused] Demo instance: there is nothing to stop.", code=1)
        return DemoDone(err=f"[refused] Demo: {args[0]} is not answered here", code=1)


class DemoRR:
    """The rulz_remote functions the tester's pulls and Pick's copies use, for the demo: no move going on, and a
    "copy" that writes the demo instance's fake files into the destination (no ssh, no tar)."""

    @staticmethod
    def fleet_move_in_progress():
        return None

    @staticmethod
    def pull_plan(files, dest):
        return [f for f in files if not (Path(dest) / f["path"]).is_file()]

    @staticmethod
    def fetch(remote, base, files, dest, *, progress=None):
        for rel in files:
            target = Path(dest) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            data = (b"job_name: demo\n" if rel.endswith(".yaml")
                    else demo_lora_bytes(200 if rel.endswith("_000200.safetensors") else 1))
            target.write_bytes(data)
            if progress is not None:
                progress(len(data), 0)
                progress(0, 1)


def demo_test_launch(test_dir: Path, base=None) -> int:
    """The demo's Start test launch: no tester, no GPU; the test only gets a final status saying so."""
    write_json(Path(test_dir) / "status.json", {"state": "failed", "test_id": Path(test_dir).name, "pid": None,
                                                "done": 0, "total": 0, "error": DEMO_NO_TESTER})
    return 0


def demo_tester(root: Path, webui):
    """Hooks.tester for the demo: webui.lt_api with every folder in DIR (the install folder DIR, the Fleet downloads
    DIR/fleet, intruder runs DIR/output/_intruders, Previous Runs DIR/history), instance 4242 answered by DemoRemote,
    the copies by DemoRR, and the launch by demo_test_launch."""
    root = Path(root)
    return webui.lt_api(base=root, pulls=lambda: root / "fleet",
                        targets=lambda: [(DEMO_INSTANCE, f"Instance {DEMO_INSTANCE} · demo · RTX 5090")],
                        remote_of=lambda iid: DemoRemote(root, iid), launch=demo_test_launch,
                        intruders=root / "output" / "_intruders", gpus=lambda: [("cuda:0", "GPU 0: demo, 24 GB")],
                        history_root=lambda: root / "history", on_instance=lambda: False, rr=DemoRR)


def start_live(root: Path, info: dict) -> subprocess.Popen:
    """Start the stand-in process (it advances the live run's files) and write the job file the WebUI reattaches by."""
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_live", str(root)],
                            env={**os.environ, **env_for(root)})
    from rulztrainer.app import jobs

    jobs.record_job(proc.pid, info["live"]["folder"], Path(root) / "job.json")
    return proc


def live_loop(root: Path, seconds_per_step: float = 0.5) -> None:
    """The stand-in training process: a step every `seconds_per_step`, a sample and a probe every 20 steps."""
    use_env(root)
    info = json.loads((Path(root) / "demo.json").read_text(encoding="utf-8"))
    job = Path(info["live"]["folder"])
    total = 600
    log = job / "train.log"
    for step in range(0, total + 1, 10):
        status = status_for(job, step, total, samples_every=20, probes_every=20, run_id=info["live"]["run_id"],
                            done=step >= total, seed=31)
        write_json(job / "status.json", status)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"[live-run] step {step}/{total}\n")
        time.sleep(seconds_per_step * 10)


# ---------------------------------------------------------------- hooks for serving (and the tests)


class Patcher:
    """What make_hooks changes outside its hooks (module globals, the environment, the working folder), done through
    an object with pytest's monkeypatch methods: a test passes its `monkeypatch`, so everything is put back after it;
    `serve` uses this one, which never puts anything back (the demo's own process)."""

    @staticmethod
    def setattr(target, name: str, value) -> None:
        setattr(target, name, value)

    @staticmethod
    def setenv(name: str, value: str) -> None:
        os.environ[name] = value

    @staticmethod
    def delenv(name: str, raising: bool = True) -> None:
        if raising:
            del os.environ[name]
        else:
            os.environ.pop(name, None)

    @staticmethod
    def chdir(path) -> None:
        os.chdir(path)


DEMO_NO_TRAINER = "The demo starts no trainer: Start made this folder and its config.yaml, and nothing more."
DEMO_OUTSIDE = "The demo only reads and writes files inside its own folder."


def demo_path_guard(root: Path):
    """Hooks.config_path_guard for the demo: a Load or Save of a file that is not under DIR (an absolute path
    elsewhere, a `..` out of it) is refused with DEMO_OUTSIDE."""
    root = Path(root).resolve()

    def guard(kind: str, where) -> str | None:
        try:
            Path(where).resolve().relative_to(root)
        except (OSError, ValueError):
            return DEMO_OUTSIDE
        return None

    return guard


class DemoNotifier:
    """The demo's notifier: sends nothing. A test message is recorded in `sent` and answered as one that went."""

    def __init__(self) -> None:
        self.sent: list[dict] = []

    def send_test(self, channel: dict) -> tuple[bool, str]:
        self.sent.append(dict(channel))
        return True, ""

    def last_errors(self) -> dict[str, str]:
        return {}


def adopt_saved_job(job, saved: dict | None) -> None:
    """The stand-in run DIR/job.json names, adopted as webui._reattach_job adopts a saved job: only when its folder
    is there and the process with that pid was started at the recorded create time (within 1 s). A pid without a
    create time, or whose process started at another time (the pid of another process by now), is not adopted, so
    Stop and Kill never reach it."""
    if not saved or not saved.get("job_dir") or not Path(saved["job_dir"]).is_dir():
        return
    try:
        import psutil

        proc = psutil.Process(int(saved["pid"]))
        created = saved.get("create_time")
        if created is None or abs(proc.create_time() - float(created)) > 1.0:
            return
    except Exception:  # noqa: BLE001  (gone, access denied, psutil missing)
        return
    job.adopted = proc
    job.job_dir = Path(saved["job_dir"])


def seed_configs(root: Path) -> None:
    """DIR/configs: the repo's example config (the one Save refuses to write over) and demo.yaml, which lacks the two
    newest options, so a Load of it appends them (to the file in DIR)."""
    import yaml

    from rulztrainer.config import TrainConfig

    folder = root / "configs"
    folder.mkdir(parents=True, exist_ok=True)
    example = folder / "example.yaml"
    if not example.is_file():
        example.write_bytes((APP / "configs" / "example.yaml").read_bytes())
    demo = folder / "demo.yaml"
    if not demo.is_file():
        data = TrainConfig(job_name="demo_config", lora_rank=24).to_dict()
        for k in list(data)[-2:]:
            data.pop(k)
        demo.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def demo_check_link(cfg) -> tuple[bool, str, str]:
    """The model link's Check without the network, answering as webui.check_link_config does: the offline rules
    (modellink.link_problem) and the link's parse first, then a made-up source: a Hugging Face link pinned to a fixed
    commit, a Civitai link to a version (version 1 when it names none) and file 1."""
    import webui

    from rulztrainer import modellink

    try:
        problem = modellink.link_problem(cfg)
        if problem:
            return False, problem, ""
        info = modellink.parse_link(str(cfg.transformer_link or ""))
    except ValueError as e:
        return False, str(e), ""
    if info["kind"] == "hf":
        commit = "0123456789abcdef0123456789abcdef01234567"
        pinned = modellink.link_of(dict(info, revision=commit))
        source = {"kind": "hf", "name": info["path"].rsplit("/", 1)[-1], "size": 6_500_000_000,
                  "repo_id": info["repo_id"], "commit": commit}
    else:
        version = str(info.get("version") or "1")
        pinned = modellink.link_of({"kind": "civitai", "model": None, "version": version, "file": "1", "select": {}})
        source = {"kind": "civitai", "name": "demo_model.safetensors", "size": 6_500_000_000,
                  "model": info.get("model") or "1", "version": version, "base_model": ""}
    return True, f"(demo, no network) {webui.link_source_text(source)}", pinned


# ---------------------------------------------------------------- phase 6: the demo's Fleet (two instances, no network)

DEMO_FLEET_LIVE = "4242"  # an instance with a current Trainer: the relay answers from DIR/vast/instances/4242
DEMO_FLEET_OLD = "5150"  # an instance with an old Trainer: the Fleet's summary only
DEMO_REMOTE_JOB = "remote-live"
DEMO_REMOTE_RUN_ID = "remote-live-20261130-110000"
DEMO_OLD_JOB = "old-run"
DEMO_NO_STOP = "Demo: nothing is stopped here (no instance is contacted)."
DEMO_SPEND = [  # spend history for the money pages (S2): one row per day, made up
    {"day": NOW - d * 86400, "dollars": round(1.1 + 0.37 * ((d * 7) % 5), 2), "instances": {"4242": 0.62 * 8,
                                                                                         "5150": 0.35 * 3}}
    for d in range(30)]


def demo_instance_dir(root: Path, iid: str) -> Path:
    return Path(root) / "vast" / "instances" / str(iid)


def seed_fleet(root: Path) -> dict:
    """The demo Fleet's files under DIR/vast: its state (instances 4242 and 5150, one queued entry), the snapshots
    (4242 runs Trainer 4.100.0, 5150 an old 3.9.2), the run records (a live run on each) and, for 4242, the job
    folder the relay reads (status.json, train.log, sample and probe pictures, a saved LoRA)."""
    home = Path(root) / "vast" / "fleet"
    out = demo_instance_dir(root, DEMO_FLEET_LIVE) / "output"
    job = out / DEMO_REMOTE_JOB
    cfg = config(DEMO_REMOTE_JOB, Path("output"), 400)
    st = status_for(job, 150, 400, run_id=DEMO_REMOTE_RUN_ID, seed=41)
    st["clock"] = demo_clock(150)  # (the training time, as the trainer there writes it: the charts by Time)
    fake_safetensors(job / f"{DEMO_REMOTE_JOB}_000100.safetensors", 100)
    st["saved"] = [f"output/{DEMO_REMOTE_JOB}/{DEMO_REMOTE_JOB}_000100.safetensors"]
    # the instance's paths, as the trainer there writes them (relative to its app folder)
    st["samples"] = [f"output/{DEMO_REMOTE_JOB}/samples/{Path(p).name}" for p in st["samples"]]
    for p in st["probes"]:
        p["images"] = [f"output/{DEMO_REMOTE_JOB}/probes/{Path(i).name}" for i in p["images"]]
    for sc in st["face_scores"]:
        sc["image"] = f"output/{DEMO_REMOTE_JOB}/samples/{Path(sc['image']).name}"
    job_files(job, cfg, st, log_lines(DEMO_REMOTE_JOB, 150))
    started = NOW - 3600
    live_key = f"{DEMO_FLEET_LIVE}-{DEMO_REMOTE_RUN_ID}"
    old_id = "old-run-20261130-090000"
    old_key = f"{DEMO_FLEET_OLD}-{old_id}"
    losses = [[s, round(0.4 - 0.25 * s / 400, 4)] for s in range(10, 151, 10)]
    probes = [{"step": s, "face": 30 + s / 8, "body": 25 + s / 9, "combined": 27 + s / 8.5} for s in (0, 50, 100, 150)]
    runs = {live_key: {"key": live_key, "instance": int(DEMO_FLEET_LIVE), "job": DEMO_REMOTE_JOB,
                       "run_id": DEMO_REMOTE_RUN_ID, "gpu": "RTX 5090 (demo)", "dph": 0.62, "first_seen": started,
                       "started": started, "state": "running", "step": 150, "total": 400, "loss": 0.31,
                       "avg_loss": 0.3, "eta": 350.0, "stage": "training", "elapsed": 1800.0, "cost": 0.31,
                       "losses": losses, "probes": probes, "last_probe": probes[-1], "config": cfg, "fill": False},
            old_key: {"key": old_key, "instance": int(DEMO_FLEET_OLD), "job": DEMO_OLD_JOB, "run_id": old_id,
                      "gpu": "RTX 4090 (demo)", "dph": 0.35, "first_seen": started - 1800, "started": started - 1800,
                      "state": "running", "step": 620, "total": 1000, "loss": 0.22, "avg_loss": 0.23, "eta": 900.0,
                      "stage": "training", "elapsed": 3600.0, "cost": 0.35, "losses": losses, "probes": probes,
                      "last_probe": probes[-1], "config": config(DEMO_OLD_JOB, Path("output"), 1000), "fill": False}}
    for rec in runs.values():
        write_json(home / "runs" / f"{rec['key']}.json", rec)
    queued = config("remote-queued", Path("output"), 300)
    write_json(home / "state.json", {
        "instances": {DEMO_FLEET_LIVE: {"id": int(DEMO_FLEET_LIVE), "enabled": True, "added": started,
                                        "gpu": "RTX 5090 (demo)", "dph": 0.62, "status": "running",
                                        "label": "demo-current", "last_seen": NOW},
                      DEMO_FLEET_OLD: {"id": int(DEMO_FLEET_OLD), "enabled": True, "added": started,
                                       "gpu": "RTX 4090 (demo)", "dph": 0.35, "status": "running",
                                       "label": "demo-old", "last_seen": NOW}},
        "ignored": [], "watches": [], "seq": 0, "readers": {}, "ticked": NOW,
        "queue": {"paused": False, "active": [], "recent": [],
                  "waiting": [{"id": "fq-demo-1", "job": "remote-queued", "config": queued,
                               "instance": int(DEMO_FLEET_LIVE),  # (pinned to the busy one: it stays waiting)
                               "added": NOW - 120, "label": "Waiting for a free instance"}]}})

    def snap(iid, version, job_name, step, total):
        return {"ok": True, "instance": int(iid), "polled": NOW, "webui_running": True, "trainer": {"version": version},
                "gpus": [{"name": "demo GPU", "memory_used_mb": 9000, "memory_total_mb": 32000, "utilization": 97,
                          "temperature": 61}],
                "disk_free_gb": 80.0, "disk_total_gb": 200.0, "datasets": ["elena"], "job_running": True,
                "queue": {"paused": False, "waiting": [], "recent": []},
                "job": {"job": job_name, "step": step, "total": total, "stage": "training", "loss": 0.3, "running": True},
                "jobs": [{"job": job_name, "running": True, "state": "running", "step": step, "total": total}]}

    write_json(home / "snapshots.json", {DEMO_FLEET_LIVE: snap(DEMO_FLEET_LIVE, "4.100.0", DEMO_REMOTE_JOB, 150, 400),
                                         DEMO_FLEET_OLD: snap(DEMO_FLEET_OLD, "3.9.2", DEMO_OLD_JOB, 620, 1000)})
    return {"live": f"fleet:{live_key}", "old": f"fleet:{old_key}", "home": str(home),
            "instance_dir": str(demo_instance_dir(root, DEMO_FLEET_LIVE))}


class DemoFleetRemote:
    """A demo instance as Fleet.remote_for gives it: rulz_agent's read commands answered from
    DIR/vast/instances/<id>/output (nothing is contacted); stop is refused."""

    conn = None  # (no route to remember: Fleet.remote_for writes nothing back)

    def __init__(self, root: Path, iid: str):
        self.root, self.iid = Path(root), str(iid)
        self.out = demo_instance_dir(root, iid) / "output"
        self.calls: list = []

    def job_dir(self, name: str) -> Path | None:
        d = self.out / str(name)
        return d if Path(str(name)).name == str(name) and (d / "status.json").is_file() else None

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        self.calls.append(args)
        cmd = args[0] if args else ""
        d = self.job_dir(args[1]) if len(args) > 1 else None
        if cmd == "job" and d is not None:
            status = json.loads((d / "status.json").read_text(encoding="utf-8"))
            if "--full" not in args:
                status = {k: v for k, v in status.items() if not isinstance(v, list)}
            return DemoDone(out=json.dumps(dict(status, job=d.name, folder=str(d), files=[])))
        if cmd == "log" and d is not None:
            n = int(args[args.index("-n") + 1]) if "-n" in args else 50
            lines = (d / "train.log").read_text(encoding="utf-8").splitlines()
            return DemoDone(out="\n".join(lines[-n:]))
        if cmd == "files" and d is not None:
            kinds = [args[i + 1] for i, a in enumerate(args) if a == "--what"] or ["logs"]
            picked = []
            for kind in kinds:
                if kind in ("samples", "probes"):
                    picked += sorted((d / kind).glob("*.png"))
                elif kind in ("loras", "best"):
                    picked += sorted(d.glob("*.safetensors"))
                elif kind == "logs":
                    picked += sorted(p for p in d.iterdir() if p.suffix in (".json", ".log", ".yaml"))
            files = [{"path": p.relative_to(self.out).as_posix(), "size": p.stat().st_size,
                      "mtime": int(p.stat().st_mtime)} for p in dict.fromkeys(picked)]
            return DemoDone(out=json.dumps({"base": "/workspace/RulzTrainer/output", "files": files}))
        if cmd == "stop":
            return DemoDone(err=f"[refused] {DEMO_NO_STOP}", code=1)
        return DemoDone(err=f"[refused] Demo: {cmd} is not answered here", code=1)

    def agent_json(self, *args):
        done = self.agent(*args)
        if done.returncode != 0:
            raise SystemExit(done.stderr.decode("utf-8", "replace"))
        return json.loads(done.stdout)


def demo_fleet_fetch(target, base, files, dest, *, progress=None):
    """Fleet.fetch for the demo: copies the listed files out of the demo instance's folder (no ssh, no tar)."""
    import shutil

    for rel in files:
        src = target.out.joinpath(*str(rel).split("/"))
        if not src.is_file() or not src.resolve().is_relative_to(target.out.resolve()):
            continue
        dst = Path(dest).joinpath(*str(rel).split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if progress is not None:
            progress(src.stat().st_size, 0)
            progress(0, 1)


def demo_fleet(root: Path, world=None):
    """The demo's rulz_fleet.Fleet: its home DIR/vast/fleet, its downloads DIR/fleet, its instances DemoFleetRemote,
    its copies demo_fleet_fetch; vast.ai is never asked (no CLI). With `world` (demo_vast.DemoWorld) the instances
    answer through world's Machines (the relay's reads still from DIR) and the listing is the demo vast.ai's. Its snapshots read as just taken (a
    ticker always on time) and nobody else looks; no ticker runs (make_hooks starts none)."""
    vast = str(APP / "scripts" / "vast")
    if vast not in sys.path:
        sys.path.insert(0, vast)
    import rulz_drive
    import rulz_fleet
    from rulztrainer import drivelib

    def refuse(*a, **k):
        raise rulz_fleet.Refused("Demo: vast.ai is not contacted.")

    class DemoFleet(rulz_fleet.Fleet):
        def snapshots(self):
            snaps = super().snapshots()
            for s in snaps.values():
                if isinstance(s, dict) and s.get("ok"):
                    s["polled"] = self.now()
            return snaps

        def someone_looks(self):
            return True

    root = Path(root)
    # (never this PC's own Google sign-in, nor its list of what is in Google Drive)
    own = {"drive": rulz_drive.Drive(root / "vast" / "google_drive.json"),
           "library": drivelib.Library(root / "vast" / "drive_library.json")}
    if world is not None:
        import demo_vast

        return DemoFleet(home=root / "vast" / "fleet", pulls=root / "fleet", **own,
                         connect=lambda inst: demo_vast.instance_remote(world, inst),
                         list_instances=world.list_instances, fetch=demo_fleet_fetch, send=demo_vast.demo_send,
                         vast=refuse)
    return DemoFleet(home=root / "vast" / "fleet", pulls=root / "fleet", **own,
                     connect=lambda inst: DemoFleetRemote(root, str(inst["id"])), list_instances=lambda: [],
                     fetch=demo_fleet_fetch, send=refuse, vast=refuse)


def make_hooks(root: Path, info: dict | None = None, patch=None, fleet: bool = False):
    """Hooks that read and write the demo folder only. Besides the hooks, the release 2 routes reach webui's own
    globals and the working folder, so these are pointed at DIR as well (through `patch`, see Patcher; a test passes
    its monkeypatch):
    - the working folder: DIR (a relative config path, configs/<job>.yaml, output/ land in DIR);
    - webui.QUEUE (Add to queue, Queue again, the job names in use): DIR/output/_queue.json, the queue the pages show;
    - the job (jobs.JOB, which webui's Start lock, Stop and Kill read): its job file is DIR/job.json, so Stop and Kill
      act on the demo's live stand-in and never on a real run of this PC; h.job is that same JOB;
    - webui.FORM_FILE (Send to / Bring from the classic page): DIR/classic_form.json;
    - webui.PROBE_PRESETS_FILE (the user's probe prompt presets, Test LoRAs' prompt presets): DIR/configs/;
    - webui.DATASETS_ROOT (the dataset list and "add a folder"): DIR/datasets;
    - webui.AUTOSTOP, webui.AFTER_QUEUE and webui.AUTO_TESTS (automatic tests: none ever starts here): the demo's;
    - modellink.TOKEN_FILE (the Civitai token): DIR/home/civitai_token.json, CIVITAI_TOKEN removed;
    and the hooks: Start (a fake that makes the job folder under DIR/output with the config.yaml the real Start writes,
    and starts no process), Add to queue (the classic add, its run's output_dir DIR/output), the config files (DIR as
    the app folder: DIR/configs, seeded), the model link's Check (demo_check_link, no network), the notifier
    (DemoNotifier: sends nothing), and the config path guard (demo_path_guard: a Load or Save of a file outside DIR,
    an absolute path or a `..` out of it, is refused). The environment variables (env_for) go through `patch` too.
    A stand-in run DIR/job.json names is adopted only as webui adopts a saved job (adopt_saved_job: same create
    time)."""
    root = Path(root).resolve()
    patch = patch if patch is not None else Patcher()
    use_env(root, patch)
    import webui  # the pure helpers (probe_steps, sample_steps ...) live there (its import moves to the app folder)

    from rulztrainer import autotest, machine, modellink, power
    from rulztrainer.app import jobs
    from rulztrainer.train_queue import TrainQueue

    for d in (root / "output", root / "home", root / "datasets"):
        d.mkdir(parents=True, exist_ok=True)
    seed_configs(root)
    patch.chdir(root)
    queue = TrainQueue(root / "output" / "_queue.json")
    after = power.AfterQueue(save=lambda *a, **k: None)
    autostop = machine.AutoStop(root / "output" / "_autostop.json")
    job = jobs.JOB
    for name, value in (("job_file", root / "job.json"), ("proc", None), ("adopted", None), ("job_dir", None),
                        ("watched", {}), ("killed_pids", set())):
        patch.setattr(job, name, value)
    for name, value in (("QUEUE", queue), ("FORM_FILE", root / "classic_form.json"),
                        ("DATASETS_ROOT", root / "datasets"), ("AUTOSTOP", autostop), ("AFTER_QUEUE", after),
                        ("AUTO_TESTS", autotest.AutoTests(root / "output" / "_autotests.json")),
                        ("PROBE_PRESETS_FILE", root / "configs" / "probe_presets.json")):
        patch.setattr(webui, name, value)
    patch.setattr(modellink, "TOKEN_FILE", root / "home" / "civitai_token.json")
    patch.delenv("CIVITAI_TOKEN", raising=False)
    adopt_saved_job(job, jobs.read_job_file(root / "job.json"))

    def in_demo(cfg):
        """A copy of the config whose runs go to DIR/output."""
        import copy

        cfg = copy.deepcopy(cfg)
        cfg.output_dir = str(root / "output")
        return cfg

    def fake_start(cfg) -> dict:
        """Start as the classic start_training_result answers it, without a process: the job folder under DIR/output
        with config.yaml (cfg.save, as the real start writes it), a status.json and a train.log saying so."""
        cfg = in_demo(cfg)
        with job.start_lock:
            if jobs.running(job):
                return {"ok": False, "message": "A training job is already running.", "job_dir": None}
            # (as the real start: a job name whose folder holds an earlier run is numbered, not refused, 4.140.0)
            from rulztrainer import runplan

            renamed = runplan.settle_job_name(cfg, webui.busy_job_names(), webui._waiting_job_names())
            job_dir = cfg.job_dir()
            job_dir.mkdir(parents=True, exist_ok=True)
            cfg_path = job_dir / "config.yaml"
            cfg.save(cfg_path)
            write_json(job_dir / "status.json", {"stage": "error", "step": 0, "total": int(getattr(cfg, "steps", 0)
                                                                                           or 0),
                                                 "done": False, "error": DEMO_NO_TRAINER, "samples": [], "saved": [],
                                                 "losses": [], "probes": [], "face_scores": [], "run_id": ""})
            (job_dir / "train.log").write_text(f"[demo] {DEMO_NO_TRAINER}\n", encoding="utf-8")
        note = "" if renamed is None else " " + runplan.renamed_note(renamed[0], cfg.job_name, renamed[1], done=True)
        return {"ok": True, "message": f"Started job '{cfg.job_name}' (demo: no process). Config saved to {cfg_path}"
                                       f"{note}", "job_dir": job_dir}

    h = webui.new_ui_hooks()
    h.job = job
    h.queue = lambda: queue
    h.after_queue = lambda: after
    h.autostop = lambda: autostop
    h.queue_snapshot = lambda: queue.snapshot()
    h.runs_folders = lambda: [root / "output"]

    def demo_dispose(path) -> bool:  # (Remove with the files: the demo's own folders only; never the real Recycle Bin)
        p = Path(path).resolve()
        if not p.is_relative_to(Path(root).resolve() / "output") or p == Path(root).resolve() / "output":
            raise OSError(f"{DEMO_OUTSIDE} ({p.name})")
        import shutil

        shutil.rmtree(p)
        return False

    h.dispose_folder = demo_dispose
    h.models_dir = lambda: root / "models"
    h.settings_file = root / "settings.json"
    h.comfy_settings_path = root / "settings.json"
    h.instance = lambda: None
    h.vast_account = None
    h.fleet = None
    h.vast = h.send = h.salad = h.render_helpers = None  # (never webui's real cloud services, nor this PC's GPUs)
    h.demo_world = None
    if fleet:  # ---- phase 6 (serve; a test passes fleet=True): vast.ai's pages over demo_vast's fakes, nothing contacted
        import demo_vast

        world = demo_vast.DemoWorld(root)
        h.demo_world = world
        h.fleet = lambda: world.fleet
        h.vast_account = world.watch.snapshot
        h.demo_spend = DEMO_SPEND
        h.vast = world.vast_hooks()
        h.send = world.send_hooks()
        h.render_helpers = lambda: world.helpers
        import rulz_fleet

        def demo_bin(path):  # (Remove with files: the demo's folders only, deleted; never the real Recycle Bin)
            p = Path(path).resolve()
            if not p.is_relative_to(root):
                raise OSError(f"{DEMO_OUTSIDE} ({p.name})")
            import shutil

            shutil.rmtree(p)
            return True

        patch.setattr(rulz_fleet, "move_to_recycle_bin", demo_bin)
    h.disk_rows = lambda: machine.disks({"runs": root / "output", "models": root})
    h.history_root = lambda: root / "history"
    h.draft_file = root / "draft.json"
    h.native_dialogs = False
    h.comfy_detect = lambda: []  # (no launcher in the demo)
    # ---- phase 3 release 2 (Train): every changing route inside DIR
    h.app_root = root
    h.train_options = lambda gpus: webui.train_options(gpus, root=root)
    h.classic_file = lambda: webui.FORM_FILE  # (DIR/classic_form.json, above; save_form_state writes the same)
    h.dataset_list = lambda extra, cdirs: webui.dataset_list(extra, root=root / "datasets", control_dirs=cdirs)
    h.add_dataset_folder = lambda path: webui.add_picked_dataset_folder(path, root=root / "datasets")
    h.start_run = lambda cfg: webui.when_valid(fake_start, cfg)
    h.queue_add = lambda cfg: webui.when_valid(webui.queue_add_result, in_demo(cfg))
    # ---- release 3b: a run set reaches the demo queue and the fake start only, its runs' folders inside DIR/output
    h.run_set_names = lambda config, text: webui.run_set_names({**config, "output_dir": str(root / "output")}, text)
    h.start_run_set = lambda cfg, text, check=None: webui.start_run_set(in_demo(cfg), text, check=check,
                                                                        starter=fake_start)
    h.queue_run_set = lambda cfg, text, check=None: webui.queue_run_set(in_demo(cfg), text, check=check)
    h.check_link = demo_check_link
    h.config_path_guard = demo_path_guard(root)
    notifier = DemoNotifier()  # (sends nothing: the settings' test message is recorded in notifier.sent)
    h.notifier = lambda: notifier
    # ---- phase 4 release 4c (Test LoRAs): every folder in DIR, instance 4242 answered here, no tester launched. The
    # model cleanup lock every start takes and the classic tester's own defaults point into DIR as well.
    from rulztrainer import modelstore

    patch.setattr(modelstore, "LOCK_FILE", root / "output" / "_model_cleanup.lock")
    patch.setattr(webui, "lt_root", lambda: root / "output" / "_tests")
    patch.setattr(webui, "lt_pulls_root", lambda: root / "fleet")
    # parity release slice A: Intruder reduction runs live in DIR/output/_intruders and the launch starts nothing
    patch.setattr(webui, "it_root", lambda: root / "output" / "_intruders")
    patch.setattr(webui, "it_launch", demo_intruder_launch)
    # parity release slices E and F (Train helpers): no model loaded, nothing downloaded, presets kept in DIR
    for name in ("download_model", "download_files", "body_preview"):
        patch.setattr(webui, name, demo_helper_text)
    for name in ("analyse_and_preview", "face_preview", "scan_dataset"):
        patch.setattr(webui, name, demo_helper_pictures)
    patch.setattr(webui, "PROBE_PRESETS_FILE", root / "configs" / "probe_presets.json")
    h.tester = demo_tester(root, webui)
    # ---- release 4d slice 2: the hub is the demo's fake (DemoHub, no saved login); the real client and the saved
    # token are replaced by raisers, and huggingface_hub's offline switch is on. Scoring runs live in
    # DIR/output/_compare and the launch starts nothing (demo_score_launch).
    from rulztrainer import modelcard

    patch.setattr(modelcard, "HfApi", no_network_hub)
    patch.setattr(modelcard, "hub_token", no_network_hub)
    try:
        from huggingface_hub import constants as hf_constants

        patch.setattr(hf_constants, "HF_HUB_OFFLINE", True)
    except ImportError:
        pass
    hub = DemoHub()
    h.hf_api_factory = hub.factory
    h.hf_saved_login = lambda: False
    h.demo_hub = hub
    patch.setattr(webui, "sf_root", lambda: root / "output" / "_compare")
    h.scorer = webui.sf_api(root=root / "output" / "_compare", launch=demo_score_launch, gpus=[])
    # ---- phase 5 (Datasets): every Datasets route inside DIR/datasets, no network, no Recycle Bin
    import demo_datasets

    demo_datasets.use(h, root, patch)

    # ---- phase 7: the keys on Settings never reach the real ones: the Hugging Face token file and the vastai CLI's
    # key file live under DIR/home with an environment of the demo's own (VAST_API_KEY set to a made-up value there,
    # so the page shows a key from the environment, which cannot be removed); the Civitai token is DIR/home's file
    # above. The help is the app's own (read-only).
    h.key_stores = demo_key_stores(root, webui)
    return h


DEMO_KEY_ENV = {"VAST_API_KEY": "demo-not-a-real-key"}


def demo_key_stores(root: Path, webui) -> dict:
    """The demo's key stores (Hooks.key_stores): keystores' own classes pointed at DIR/home and a made-up environment
    (DEMO_KEY_ENV, never os.environ), the Civitai one through webui's actions (modellink.TOKEN_FILE is DIR's)."""
    from rulztrainer import modellink
    from rulztrainer.app import keystores

    home = Path(root).resolve() / "home"
    return {"hf": keystores.HfStore(token_path=lambda: home / "huggingface" / "token", env={}),
            "civitai": keystores.CivitaiStore(lambda: modellink.civitai_token_status(),
                                              lambda: webui.civitai_token_line(),
                                              lambda value, remote: webui.save_civitai_token_action(value, remote),
                                              lambda remote: webui.clear_civitai_token_action(remote)),
            "vast": keystores.VastStore(home=lambda: home, env=dict(DEMO_KEY_ENV))}


def serve(root: Path, port: int, live: bool, salad: bool = False) -> None:
    root = Path(root).resolve()
    if not (root / "demo.json").is_file():
        build(root, live=live)
    info = json.loads((root / "demo.json").read_text(encoding="utf-8"))
    if live and info.get("live"):
        start_live(root, info)
    if info.get("tests"):
        freshen_tests(root)
    hooks = make_hooks(root, info, fleet=True)
    hooks.demo_world.start_ticker()  # (the Fleet, the sends and the live remote run move on every few seconds)
    if salad:
        import demo_salad

        demo = demo_salad.DemoSalad(root)
        hooks.salad = demo.hooks()
        hooks.key_stores = {**hooks.key_stores, "salad": demo.key_store}
        demo.start()
    import uvicorn
    from fastapi import FastAPI

    from rulztrainer.app import api

    app = FastAPI()
    api.mount(app, hooks)
    print(f"Demo server: http://127.0.0.1:{port}/app/   (API: /api/v1/state)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("build", "serve", "env", "_live"))
    ap.add_argument("root")
    ap.add_argument("--live", action="store_true", help="also make the live run (a stand-in training process)")
    ap.add_argument("--port", type=int, default=7871)
    ap.add_argument("--salad", action="store_true", help="also show SaladCloud's pages, over a pretend SaladCloud")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.command == "env":
        for k, v in env_for(root).items():
            print(f'export {k}="{v}"')
        return 0
    if a.command == "_live":
        live_loop(root)
        return 0
    if a.command == "build":
        info = build(root, live=a.live)
        print(f"Demo made under {root}: {len(info['runs'])} runs, {len(info['queue'])} waiting")
        return 0
    serve(root, a.port, a.live, a.salad)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
