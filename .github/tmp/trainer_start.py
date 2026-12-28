"""One-off check on a real Windows, not part of any app: RulZ AI Trainer's server started as run_webui.bat starts it, the
old and the new code in turn. Prints when the page, the runs list and the Train page's draft answer, and how the server ends
when the tray asks it to, also while PyTorch is still loading."""
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROUNDS = 5
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
tmp = Path(tempfile.mkdtemp())
apps = {}
for which, root in zip(("old", "new"), sys.argv[1:3]):
    apps[which] = tmp / which / "RulzTrainer"
    shutil.copytree(Path(root).resolve() / "apps" / "RulzTrainer", apps[which],
                    ignore=shutil.ignore_patterns("node_modules", "tests", "src", "output", "__pycache__", "venv"))


def get(port, path, p):
    while True:
        try:
            with opener.open(f"http://127.0.0.1:{port}{path}", timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise SystemExit(f"{path}: {e}")
        except OSError:
            if p.poll() is not None:
                raise SystemExit(f"the server ended with {p.returncode}")
            time.sleep(0.01)


def start(which, port):
    env = {**os.environ, "RULZ_BACKGROUND": "1", "RULZ_TRAINER_HOME": str(tmp / which / "home"), "RULZ_TRAY_TOKEN": "tt",
           "RULZ_VAST_HOME": str(tmp / which / "vast"), "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1"}
    log = open(tmp / which / "log.txt", "ab")
    return subprocess.Popen([sys.executable, "-m", "webui", "--port", str(port)], cwd=apps[which], env=env, stdout=log, stderr=log)


def quit_it(port, p):
    began = time.perf_counter()
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/_rulz/quit", data=b"", method="POST", headers={"X-RulZ-Tray-Token": "tt"})
    try:
        status = opener.open(rq, timeout=30).status
    except OSError as e:
        status = repr(e)
    try:
        code = p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill()
        code = "still running after 60 s"
    return status, code, round(time.perf_counter() - began, 2)


def one(which, wait=None):
    """wait None: until everything answered; else quit this many seconds after the page answered"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    began = time.perf_counter()
    p = start(which, port)
    page = get(port, "/app/", p)
    out = {"page": time.perf_counter() - began, "size": len(page)}
    if wait is None:
        for name, path in (("runs", "/api/v1/runs"), ("draft", "/api/v1/draft"), ("options", "/api/v1/train/options")):
            out["keys_" + name] = sorted(json.loads(get(port, path, p)))
            out[name] = time.perf_counter() - began
    else:
        time.sleep(wait)
    out["quit"] = quit_it(port, p)
    return out


failed = False
for which in apps:
    one(which)  # compiles the modules, fills the disk cache
rows = {"old": [], "new": []}
for _ in range(ROUNDS):
    for which in apps:
        rows[which].append(one(which))
for which, got in rows.items():
    print(which, {k: round(statistics.median(r[k] for r in got), 2) for k in ("page", "runs", "draft", "options")},
          "page each time:", [round(r["page"], 2) for r in got], "quit:", [r["quit"] for r in got], flush=True)
same = [{k: v for k, v in r.items() if k.startswith(("keys_", "size"))} for r in rows["old"] + rows["new"]]
print("the same answers:", all(s == same[0] for s in same))
failed |= not all(s == same[0] for s in same)
for wait in (0, 0.3, 1, 2.5):
    for which in apps:
        ends = [one(which, wait)["quit"] for _ in range(3)]
        print(f"quit {wait} s after the page:", which, ends, flush=True)
        failed |= which == "new" and any(status != 202 or took > 20 for status, _, took in ends)
for which in apps:
    text = (tmp / which / "log.txt").read_text("utf-8", errors="replace")
    print(f"== the {which} server's log, lines with errors:", [x for x in text.splitlines() if "Error" in x or "Traceback" in x][:20])
sys.exit(1 if failed else 0)
