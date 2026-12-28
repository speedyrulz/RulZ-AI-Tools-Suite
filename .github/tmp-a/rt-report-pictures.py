"""The PDF and the summary picture of a finished run: 15 probe steps x 4 renders of 1024 px, 24 dataset photos.
    python rt-report-pictures.py <checkout root> [repeats]"""
import hashlib, json, os, random, statistics, sys, tempfile, time
from pathlib import Path

os.environ["SOURCE_DATE_EPOCH"] = "1700000000"  # (the PDF's creation date)
root, repeats = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 5
sys.path.insert(0, str(root / "apps/RulzTrainer"))
import numpy as np
from PIL import Image


def picture(seed, w, h):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, (h // 32, w // 32, 3), dtype=np.uint8)).resize((w, h), Image.BICUBIC)
    a = np.asarray(im, np.int16) + rng.integers(-6, 7, (h, w, 3), dtype=np.int16)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def build(top: Path) -> Path:
    job, photos = top / "output" / "bigjob", top / "photos"
    (job / "probes").mkdir(parents=True)
    photos.mkdir()
    rng = random.Random(0)
    for i in range(24):
        picture(100 + i, 1200, 1600).save(photos / f"photo_{i:02d}.jpg", quality=92)
        (photos / f"photo_{i:02d}.txt").write_text(f"a photo of a person, number {i}")
    pool = [(picture(i, 1024, 1024), picture(50 + i, 832, 1216)) for i in range(4)]
    recs = []
    for n in range(15):
        step, images = n * 100, []
        for k, (kind, idx) in enumerate((("face", 0), ("body", 1))):
            for s in range(2):
                p = job / "probes" / f"step{step:06d}_{kind}_{s}.png"
                pool[(n + s) % 4][idx].save(p)
                images.append(str(p))
        v = 30 + 3 * n + rng.random()
        recs.append({"step": step, "face": v, "body": v, "combined": v, "combined_ema": v, "face_norm": v, "body_norm": v,
                     "best": v, "best_step": step, "face_seeds": [v, v - 1], "body_seeds": [v, v - 1], "images": images,
                     "face_norm_seeds": [v, v - 1], "body_norm_seeds": [v - 1, v]})
    (job / "likeness.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (job / "status.json").write_text(json.dumps({"step": 1400, "total": 1400, "done": True, "elapsed": 900.0, "probes": recs,
                                                 "losses": [[i, 0.5 + rng.random() / 10] for i in range(1400)],
                                                 "run_id": "bigjob-20260101-101010", "avg_loss": 0.5}))
    (job / "config.yaml").write_text(json.dumps({"job_name": "bigjob", "steps": 1400, "datasets": [{"path": str(photos)}],
                                                 "probe_every": 100, "probe_seeds": 2}))
    return job


# a fixed folder: the pages print the folders of the run and its dataset. One run of this file at a time
top = Path(tempfile.gettempdir()) / "rt-report-bench"
import shutil

shutil.rmtree(top, ignore_errors=True)
top.mkdir()
try:
    job = build(top)
    import rulztrainer; rulztrainer.__version__ = "0"
    from rulztrainer import runreport as R

    R.time = type("Clock", (), {"strftime": staticmethod(lambda *a: "2026-01-01 00:00"), "localtime": time.localtime,
                                "time": time.time})
    run = R.load(job)
    run.job_dir = Path("output/bigjob")
    walls, cpus, sums = [], [], set()
    for i in range(repeats + 1):
        t, c = time.perf_counter(), time.process_time()
        a, b = R.summary(run, top / "s.png"), R.pdf(run, top / "s.pdf")
        if i:
            walls.append(time.perf_counter() - t)
            cpus.append(time.process_time() - c)
        sums.add(hashlib.sha256(a.read_bytes() + b.read_bytes()).hexdigest()[:16])
    print(json.dumps({"id": "rt-report-pictures", "metric": "s to write a run's summary picture and PDF (60 probe renders)",
                      "value": round(statistics.median(walls), 3), "runs": [round(v, 3) for v in walls],
                      "cpu": round(statistics.median(cpus), 3), "check": ",".join(sorted(sums))}))
finally:
    shutil.rmtree(top, ignore_errors=True)
