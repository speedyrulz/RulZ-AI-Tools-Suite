"""The picture grid of an exported LoRA test: 64 renders of 1024 px (4 LoRAs x 2 strengths, 4 prompts x 2 seeds).
    python rt-loratest-grid.py <checkout root> [repeats]"""
import hashlib, json, statistics, sys, tempfile, time
from pathlib import Path

root, repeats = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 5
sys.path.insert(0, str(root / "apps/RulzTrainer"))
import numpy as np
from PIL import Image


def picture(seed, w, h):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, (h // 32, w // 32, 3), dtype=np.uint8)).resize((w, h), Image.BICUBIC)
    a = np.asarray(im, np.int16) + rng.integers(-6, 7, (h, w, 3), dtype=np.int16)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


with tempfile.TemporaryDirectory() as tmp:
    test = Path(tmp) / "t20260101-101010-abcd"
    ids, strengths, prompts, seeds = ["c1", "c2", "c3", "c4"], [0.8, 1.0], ["a face", "a body", "outdoors", "a room"], [1, 2]
    pool, cells, columns = [picture(i, 1024, 1024) for i in range(4)], [], []
    for c in ids:
        for s in strengths:
            for p in range(4):
                for k in seeds:
                    rel = f"images/{c}/s{s:.2f}_p{p}_seed{k}.png"
                    (test / rel).parent.mkdir(parents=True, exist_ok=True)
                    pool[(len(cells)) % 4].save(test / rel)
                    cells.append({"contestant": c, "strength": s, "prompt": p, "seed": k, "image": rel, "face": 50.0,
                                  "body": 50.0, "gold": None, "combined": 50.0})
            columns.append({"contestant": c, "strength": s, "combined": 50.0, "face": 50.0, "body": 50.0, "gold": None, "n": 8})
    who = [{"id": c, "label": f"lora {c}", "lora": f"output/{c}.safetensors"} for c in ids]
    (test / "spec.json").write_text(json.dumps({"version": 1, "test_id": test.name, "name": "bench", "contestants": who,
        "soups": [], "prompts": prompts, "prompt_kinds": ["face", "body", "body", "body"], "seeds": seeds, "strengths": strengths}))
    (test / "results.json").write_text(json.dumps({"version": 1, "test_id": test.name, "complete": True, "contestants": [
        {**w, "kind": "file"} for w in who], "cells": cells, "columns": columns, "winner": {"contestant": "c1", "strength": 1.0}}))
    from rulztrainer import loratest_export as LE

    walls, cpus, sums = [], [], set()
    for i in range(repeats + 1):
        t, c = time.perf_counter(), time.process_time()
        pages = LE.export_grid_pages(test)
        if i:
            walls.append(time.perf_counter() - t)
            cpus.append(time.process_time() - c)
        sums.add(f"{len(pages)}:" + hashlib.sha256(b"".join(p.read_bytes() for p in pages)).hexdigest()[:16])
print(json.dumps({"id": "rt-loratest-grid", "metric": "s to export the grid of a LoRA test with 64 renders",
                  "value": round(statistics.median(walls), 3), "runs": [round(v, 3) for v in walls],
                  "cpu": round(statistics.median(cpus), 3), "check": ",".join(sorted(sums))}))
