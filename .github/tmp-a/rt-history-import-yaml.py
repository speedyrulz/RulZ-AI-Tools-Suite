"""The look for older runs when the WebUI starts: 60 job folders whose runs are in the history already.
    python rt-history-import-yaml.py <checkout root> [repeats]"""
import json, statistics, sys, tempfile, time
from pathlib import Path

root, repeats = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 5
sys.path.insert(0, str(root / "apps/RulzTrainer"))
import yaml
from rulztrainer import history
from rulztrainer.config import TrainConfig

with tempfile.TemporaryDirectory() as tmp:
    out, home = Path(tmp) / "output", Path(tmp) / "history"
    home.mkdir()
    for n in range(60):
        job = out / f"job-{n:02d}"
        job.mkdir(parents=True)
        cfg = TrainConfig(job_name=job.name, datasets=[{"path": f"datasets/{n}"}], steps=3000, trigger_word="tök").to_dict()
        (job / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        probes = [{"step": i * 100, "face": 50.0 + i, "body": 40.0 + i, "combined": 45.0 + i,
                   "face_ema": 50.0 + i, "body_ema": 40.0 + i, "combined_ema": 45.0 + i, "images": []} for i in range(10)]
        (job / "status.json").write_text(json.dumps({"step": 3000, "total": 3000, "done": True, "probes": probes}), encoding="utf-8")
    first = history.import_jobs(out, home)  # the first start makes the records, every later one only looks
    walls, cpus = [], []
    for i in range(repeats + 1):
        t, c = time.perf_counter(), time.process_time()
        again = history.import_jobs(out, home)
        if i:
            walls.append(time.perf_counter() - t)
            cpus.append(time.process_time() - c)
    recs = [{k: v for k, v in r.items() if k not in ("job_dir", "started", "updated", "id")} for r in history.list_runs(home)]
    import hashlib

    check = f"{first}/{again}:" + hashlib.sha256(json.dumps(sorted(recs, key=lambda r: r["job"]), sort_keys=True)
                                                 .encode()).hexdigest()[:16]
print(json.dumps({"id": "rt-history-import-yaml", "metric": "s for the WebUI's look for older runs, 60 job folders",
                  "value": round(statistics.median(walls), 3), "runs": [round(v, 3) for v in walls],
                  "cpu": round(statistics.median(cpus), 3), "check": check}))
