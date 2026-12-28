"""python ab.py <old root> <new root> <script> [args]: the benchmark on both in turn, twice, one line each"""
import json, os, subprocess, sys
from pathlib import Path
old, new, script, *args = sys.argv[1:]
env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONIOENCODING": "utf-8"}
for turn in range(2):
    for name, root in (("old", old), ("new", new)):
        r = subprocess.run([sys.executable, str(Path(__file__).with_name(script)), os.path.abspath(root), *args], capture_output=True, text=True, env=env)
        line = next((x for x in r.stdout.splitlines() if x.startswith("{")), None)
        if line is None:
            print(name, script, "NO RESULT", r.stderr[-1500:], flush=True)
            continue
        d = json.loads(line)
        print(name, script, *args, d["value"], "|", str(d["check"])[:60], "|", d.get("runs"), "cpu", d.get("cpu"), flush=True)
