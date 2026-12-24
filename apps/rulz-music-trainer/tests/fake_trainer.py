"""A stand-in for `python -m rulzmusic.train <config> --job-dir <dir>` that follows the status.json contract.

    python fake_trainer.py <job dir> quick    write a done status and exit
    python fake_trainer.py <job dir> fail     write a failed status and exit with 1
    python fake_trainer.py <job dir> crash    write a training status and exit with 1
    python fake_trainer.py <job dir> wait     write a training status, wait for STOP, write "stopped", exit
"""
import json
import os
import sys
import time
from pathlib import Path

job = Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "quick"


def write(state, step, steps=10, error=None):
    tmp = job / "status.json.tmp"
    tmp.write_text(json.dumps({"version": 1, "job": job.name, "state": state, "step": step, "steps": steps,
                               "loss": 0.9, "avg_loss": 0.9, "lr": 1e-4, "losses": [[1, 1.0], [step, 0.9]],
                               "samples": [], "checkpoints": [], "exports": {}, "started": time.time(),
                               "updated": time.time(), "eta_seconds": None, "peak_vram_gb": 1.0, "error": error}),
                   encoding="utf-8")
    os.replace(tmp, job / "status.json")


if mode == "quick":
    write("done", 10)
elif mode == "fail":
    write("failed", 3, error="out of memory")
    sys.exit(1)
elif mode == "crash":
    write("training", 3)
    sys.exit(1)
else:
    write("training", 3)
    for _ in range(600):
        if (job / "STOP").exists():
            write("stopped", 4)
            break
        time.sleep(0.05)
