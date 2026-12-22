"""A pretend LoRA test: `python -m rulztrainer.loratest run <test_dir> --keep-done`, as the job command starts the real
one (docs/lora-test-contract.md). It renders a small picture per cell, records each in RTJ_FAKE_LOG ("render <cell>"),
reads STOP after every picture, keeps the pictures an earlier run listed in done_cells.json, and scores a picture
50 + 10 x strength (+ 5 for the last contestant) when the spec has reference photos. RTJ_FAKE_STEP: seconds a
picture."""
import json
import os
import sys
import time
from pathlib import Path

test = Path(sys.argv[sys.argv.index("run") + 1])
keep = "--keep-done" in sys.argv
spec = json.loads((test / "spec.json").read_text(encoding="utf-8"))
log = os.environ.get("RTJ_FAKE_LOG", str(test / "renders.log"))
PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                    "1f15c4890000000d49444154789c6360f8cf00000301010018dd8db00000000049454e44ae426082")


def write(name, data):
    """As the real one writes (atomic._replace): on Windows the job command's poll of status.json briefly holds the
    file, and a replace in that moment is refused, so it is tried again."""
    tmp = test / (name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    for attempt in range(6):
        try:
            os.replace(tmp, test / name)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * (attempt + 1))


ids = [c["id"] for c in spec["contestants"]]
cells = [(cid, s, pi, seed) for cid in ids for s in spec["strengths"] for pi in range(len(spec["prompts"]))
         for seed in spec["seeds"] if not (spec.get("without_once") and s == 0 and cid != ids[0])]
done_file = test / "done_cells.json"
kept = json.loads(done_file.read_text(encoding="utf-8"))["cells"] if keep and done_file.exists() else []
done = [c for c in kept if (test / c["image"]).is_file()]
write("status.json", {"state": "rendering", "pid": os.getpid(), "done": len(done), "total": len(cells)})
stopped = False
for cid, s, pi, seed in cells:
    image = f"images/{cid}/s{s:.2f}_p{pi}_seed{seed}.png"
    if any(c["image"] == image for c in done):
        continue
    if (test / "STOP").exists():
        stopped = True
        break
    time.sleep(float(os.environ.get("RTJ_FAKE_STEP", "0.05")))
    (test / image).parent.mkdir(parents=True, exist_ok=True)
    (test / image).write_bytes(PNG)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"render {image}\n")
    done.append({"contestant": cid, "strength": s, "prompt": pi, "seed": seed, "image": image})
    write("done_cells.json", {"version": 1, "cells": done})
    write("status.json", {"state": "rendering", "pid": os.getpid(), "done": len(done), "total": len(cells)})
refs = (spec.get("scoring") or {}).get("face_refs")
for c in done:
    c["combined"] = (50 + 10 * c["strength"] + (5 if c["contestant"] == ids[-1] else 0)) if refs else None
    c["face"] = (40 + 10 * c["strength"]) if refs else None
    c["body"] = (60 + 10 * c["strength"]) if refs else None
scored = [c for c in done if c["combined"] is not None]
win = max(scored, key=lambda c: c["combined"]) if scored else None
write("results.json", {"version": 1, "test_id": spec["test_id"], "complete": not stopped, "cells": done,
                       "winner": win and {"contestant": win["contestant"], "strength": win["strength"],
                                          "combined": win["combined"]}})
write("status.json", {"state": "stopped" if stopped else "done", "pid": os.getpid(), "done": len(done),
                      "total": len(cells)})
