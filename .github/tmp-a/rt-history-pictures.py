"""The probe pictures of a finished run (a vast.ai download, an old job folder) copied into the run history: 64 renders.
    python rt-history-pictures.py <checkout root> [repeats]"""
import hashlib, json, shutil, statistics, sys, tempfile, time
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
    probes, home, recs = Path(tmp) / "bigjob" / "probes", Path(tmp) / "history", []
    probes.mkdir(parents=True)
    pool = [(picture(i, 1024, 1024), picture(50 + i, 832, 1216)) for i in range(4)]
    for n in range(16):
        images = []
        for idx, kind in enumerate(("face", "body")):
            for s in range(2):
                p = probes / f"step{n * 100:06d}_{kind}_{s}.png"
                pool[(n + s) % 4][idx].save(p)
                images.append(str(p))
        recs.append({"step": n * 100, "face": 1.0 * n, "body": 2.0 * n, "combined": 1.5 * n, "images": images})
    from rulztrainer import history

    walls, cpus, sums = [], [], set()
    for i in range(repeats + 1):
        shutil.rmtree(home, ignore_errors=True)
        t, c = time.perf_counter(), time.process_time()
        kept = history.keep_probe_images("run", {"probes": recs}, home)
        if i:
            walls.append(time.perf_counter() - t)
            cpus.append(time.process_time() - c)
        h = hashlib.sha256(json.dumps(kept).encode())
        for p in sorted((home / "run").iterdir()):
            h.update(p.name.encode() + p.read_bytes())
        sums.add(f"{len(kept)}:{h.hexdigest()[:16]}")
print(json.dumps({"id": "rt-history-pictures", "metric": "s to copy a run's 64 probe renders into the history",
                  "value": round(statistics.median(walls), 3), "runs": [round(v, 3) for v in walls],
                  "cpu": round(statistics.median(cpus), 3), "check": ",".join(sorted(sums))}))
