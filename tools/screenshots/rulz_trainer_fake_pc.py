"""Made-up, steady readings of "this PC" for RulzTrainer's pictures: its GPUs, system memory and free disk space.

fake() is called in the server's process before the app is imported or run, so nothing of the PC the pictures are made
on is shown. The GPUs are the ones web/dev/mock-server.mjs makes up (the new UI's Runs pictures), here idle.
"""
import collections
import shutil
import subprocess
import sys
from pathlib import Path

GB = 1024 ** 3
GPUS = (  # nvidia-smi's fields, memory in MiB
    {"index": 0, "name": "NVIDIA GeForce RTX 5090", "utilization.gpu": 0, "memory.used": 820, "memory.total": 32768,
     "pci.bus_id": "00000000:01:00.0"},
    {"index": 1, "name": "NVIDIA GeForce RTX 3090", "utilization.gpu": 0, "memory.used": 410, "memory.total": 24576,
     "pci.bus_id": "00000000:02:00.0"},
)
MEMORY = {"total": 128.0, "used": 18.6}  # GB
Usage = collections.namedtuple("usage", "total used free")
DISK = Usage(2048 * GB, 1636 * GB, 412 * GB)


def smi(args) -> str:
    """nvidia-smi's csv,noheader,nounits answer to a --query-gpu call; "" (no rows) to anything else."""
    query = next((a.split("=", 1)[1] for a in args if str(a).startswith("--query-gpu=")), "")
    for card in GPUS:
        card["memory.free"] = card["memory.total"] - card["memory.used"]
    return "".join(", ".join(str(card.get(f, "[N/A]")) for f in query.split(",")) + "\n" for card in GPUS) if query else ""


def fake(app: Path, gpus: bool = True) -> None:
    """gpus=False: there is no nvidia-smi at all, so the app shows no GPU meters."""
    real_run = subprocess.run

    def run(args, *a, **k):
        if "nvidia-smi" not in str(args[0] if isinstance(args, (list, tuple)) else args):
            return real_run(args, *a, **k)
        if not gpus:
            raise FileNotFoundError("nvidia-smi")
        out = smi(args)
        return subprocess.CompletedProcess(args, 0, out if k.get("text") else out.encode(), "")

    real_popen = subprocess.Popen

    class NoSmi(real_popen):  # anything that starts nvidia-smi without subprocess.run finds none
        def __init__(self, args, *a, **k):
            if "nvidia-smi" in str(args[0] if isinstance(args, (list, tuple)) else args):
                raise FileNotFoundError("nvidia-smi")
            super().__init__(args, *a, **k)

    subprocess.run, subprocess.Popen = run, NoSmi
    shutil.disk_usage = lambda path: DISK
    sys.path.insert(0, str(app))
    from rulztrainer import machine

    machine.memory = lambda: dict(MEMORY)
