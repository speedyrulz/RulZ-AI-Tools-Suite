"""The clarity of a finished run, measured on request: 64 probe renders (1024 x 1024 and 832 x 1216 PNG).
    python rt-clarity-pictures.py <checkout root> [repeats]"""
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
    run = Path(tmp) / "output" / "bigjob"
    (run / "probes").mkdir(parents=True)
    pool = [(picture(i, 1024, 1024), picture(50 + i, 832, 1216)) for i in range(4)]
    with open(run / "likeness.jsonl", "w", encoding="utf-8") as f:
        for n in range(16):
            images = []
            for idx, kind in enumerate(("face", "body")):
                for s in range(2):
                    p = run / "probes" / f"step{n * 100:06d}_{kind}_{s}.png"
                    pool[(n + s) % 4][idx].save(p)
                    images.append(str(p))
            f.write(json.dumps({"step": n * 100, "images": images}) + "\n")
    from rulztrainer import clarity

    clarity.time = type("Clock", (), {"strftime": staticmethod(lambda *a: "2026-01-01T00:00:00"), "time": time.time,
                                      "sleep": time.sleep})
    walls, cpus, sums = [], [], set()
    for i in range(repeats + 1):
        (run / "clarity.jsonl").unlink(missing_ok=True)
        t, c = time.perf_counter(), time.process_time()
        got = clarity.measure_run(run)
        if i:
            walls.append(time.perf_counter() - t)
            cpus.append(time.process_time() - c)
        sums.add(f"{got['pictures_measured']}:" + hashlib.sha256((run / "clarity.jsonl").read_bytes()).hexdigest()[:16])
print(json.dumps({"id": "rt-clarity-pictures", "metric": "s to measure the clarity of a run with 64 probe renders",
                  "value": round(statistics.median(walls), 3), "runs": [round(v, 3) for v in walls],
                  "cpu": round(statistics.median(cpus), 3), "check": ",".join(sorted(sums))}))
