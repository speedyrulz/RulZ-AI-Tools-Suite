"""The run history's first list after a start: 120 saved runs of about 200 KB each, as long finished runs leave them.
    python rt-history-first-list.py <checkout root> [repeats]"""
import hashlib, json, random, statistics, sys, tempfile, time
from pathlib import Path

root, repeats = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 7
sys.path.insert(0, str(root / "apps/RulzTrainer"))
from rulztrainer import history

rng = random.Random(0)


def record(n: int) -> dict:
    def line():
        return [[i * 25, round(rng.random() * 100, 4)] for i in range(121)]

    seeds = [{"step": i * 25, "kind": k, "seed": s, "racer": "", "file": f"run-{n}/step{i * 25:06d}_{k}_{s}.jpg",
              "face": rng.random() * 100, "body": rng.random() * 100, "combined": rng.random() * 100}
             for i in range(121) for k in ("face", "body") for s in range(2)]
    raw = [{"step": i * 25, "face": rng.random() * 100, "body": rng.random() * 100, "scale": {"face": [10.0, 91.0]}}
           for i in range(121)]
    config = {f"setting_{i}": rng.choice([rng.random(), i, None, "text", [1, 2, 3], True]) for i in range(450)}
    return {"id": f"run-{n}-20260101-101010", "job": f"run-{n}", "label": "", "state": "finished", "step": 3000, "total": 3000,
            "started": 1.7e9 + n, "updated": 1.7e9 + n + 900, "identity": {"face": line(), "body": line()},
            "probes": {"face": line(), "body": line(), "combined": line()}, "probe_images": seeds,
            "probe_raw": {"names": [], "records": raw}, "sweeps": [], "config": {}, "config_all": config}


with tempfile.TemporaryDirectory() as tmp:
    for n in range(120):
        (Path(tmp) / f"run-{n}.json").write_text(json.dumps(record(n)), encoding="utf-8")
    size = sum(p.stat().st_size for p in Path(tmp).iterdir()) // 120
    walls, cpus, sums = [], [], set()
    for i in range(repeats + 1):
        history._parsed.update(root=None, files={})  # (a new process has parsed nothing yet)
        t, c = time.perf_counter(), time.process_time()
        got = history.list_runs(Path(tmp))
        if i:
            walls.append(time.perf_counter() - t)
            cpus.append(time.process_time() - c)
        if i < 2:
            sums.add(f"{len(got)}:" + hashlib.sha256(json.dumps(got).encode()).hexdigest()[:16])
print(json.dumps({"id": "rt-history-first-list", "metric": f"s for the first list of 120 saved runs of {size // 1024} KB",
                  "value": round(statistics.median(walls), 3), "runs": [round(v, 3) for v in walls],
                  "cpu": round(statistics.median(cpus), 3), "check": ",".join(sorted(sums))}))
