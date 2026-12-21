"""A pretend training run: `python -m rulztrainer.train --config <run folder>/config.yaml`, as the job command starts
the real one. It writes status.json, step saves, state_<step> folders and the final LoRA as the trainer does, deletes a
STOP it finds as it starts, reads STOP at every step, and records each start in RTJ_FAKE_LOG ("start <pid> <folder>
<resume>"), and "OVERLAP" when another pretend run holds the card (a lock file beside the log). Environment:
RTJ_FAKE_LOAD (seconds before step 1), RTJ_FAKE_STEP (seconds a step), RTJ_FAKE_IGNORE_STOP, RTJ_FAKE_FAIL (an error),
RTJ_FAKE_USER_STOP_AT (the user's own Stop in the Trainer at that step), RTJ_FAKE_SELF_END_AT (it ends by itself at that
step, as early stopping on the held-out pictures does). Its train.log says why it ended, as the trainer's does: "Stop
requested at step N" for a STOP, "stopping at step N" for an end of its own."""
import json
import msvcrt
import os
import sys
import time
from pathlib import Path

import yaml

cfg_path = Path(sys.argv[sys.argv.index("--config") + 1])
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
run = cfg_path.parent
name = cfg["job_name"]
total, every = int(cfg.get("steps") or 6), int(cfg.get("save_every") or 2)
env = os.environ.get
log = Path(env("RTJ_FAKE_LOG", str(run / "starts.log")))


def say(line: str) -> None:
    with open(log, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(**kw) -> None:
    data = {"stage": "starting", "step": 0, "total": total, "eta": None, "error": None, "done": False, "saved": [],
            "states": []}
    data.update(kw)
    tmp = run / "status.json.tmp"
    tmp.write_text(json.dumps(data), encoding="utf-8")
    for _ in range(50):
        try:
            os.replace(tmp, run / "status.json")
            return
        except PermissionError:
            time.sleep(0.02)


(run / "STOP").unlink(missing_ok=True)
resume = str(cfg.get("resume_state") or "")
say(f"start {os.getpid()} {run} {Path(resume).name if resume else '-'}")
card = open(str(log) + ".lock", "a+b")
try:
    msvcrt.locking(card.fileno(), msvcrt.LK_NBLCK, 1)
except OSError:
    say("OVERLAP")
print("pretend trainer: loading", flush=True)
status()
time.sleep(float(env("RTJ_FAKE_LOAD", "0.3")))
if env("RTJ_FAKE_FAIL"):
    status(stage="error", error=env("RTJ_FAKE_FAIL"), done=True)
    sys.exit(1)
step = int(Path(resume).name[6:]) if resume else 0


def save(step: int) -> None:
    (run / f"{name}_{step:06d}.safetensors").write_bytes(f"lora at {step}".encode())
    state = run / f"state_{step:06d}"
    state.mkdir(exist_ok=True)
    (state / "lora.safetensors").write_bytes(f"lora at {step}".encode())
    (state / "train_state.pt").write_bytes(b"state")


def trainlog(line: str) -> None:
    with open(run / "train.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def finish(step: int) -> None:
    (run / f"{name}.safetensors").write_bytes(f"final lora at {step}".encode())
    status(stage="finished", step=step, done=True)
    say(f"end {os.getpid()} {step}")
    sys.exit(0)


while step < total:
    step += 1
    time.sleep(float(env("RTJ_FAKE_STEP", "0.1")))
    status(stage="training", step=step, eta=(total - step) * 0.1, train_started=1.0)
    if step % every == 0:
        save(step)
    user, own = env("RTJ_FAKE_USER_STOP_AT"), env("RTJ_FAKE_SELF_END_AT")
    if own and step >= int(own):
        trainlog(f"Held-out pictures: no better subject score for 3 sweeps, stopping at step {step}")
        if step % every:
            save(step)
        finish(step)
    if (run / "STOP").exists() and not env("RTJ_FAKE_IGNORE_STOP") or user and step >= int(user):
        trainlog(f"Stop requested at step {step}")
        if step % every:
            save(step)
        finish(step)
finish(step)
