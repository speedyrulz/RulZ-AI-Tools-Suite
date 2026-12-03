"""Guest watchdog, run on the vast.ai instance (stdlib only; packed into the onstart script by vast.py).
It stops its own instance (state "stopped", the disk is kept) with the instance's CONTAINER_API_KEY."""
import json
import os
import sys
import time
import urllib.error
import urllib.request

API = "https://console.vast.ai/api/v0/instances/"
W = "/root/cap"
IDLE = 1800
UA = "rulz-captioner-watchdog/1"
FINISHED = ("done", "failed")


def decide(now, deadline, boot, contact, status, uploaded, alive):
    # Why to stop now, or None. contact: newest heartbeat/upload time; alive: setup.sh (so the runner) still runs.
    if now >= deadline:
        return "deadline"
    if now - max(boot, contact or 0) < IDLE:
        return None
    if status in FINISHED or not alive:
        return "finished"
    if not uploaded:
        return "setup"
    return None


def env(name):
    v = os.environ.get(name)
    if v:
        return v
    try:
        for line in open("/etc/environment", encoding="utf-8", errors="replace"):
            k, s, val = line.strip().removeprefix("export ").partition("=")
            if s and k == name and val.strip().strip("'\""):
                return val.strip().strip("'\"")
    except OSError:
        pass
    try:
        for item in open("/proc/1/environ", "rb").read().split(b"\0"):
            k, s, val = item.decode("utf-8", "replace").partition("=")
            if s and k == name and val:
                return val
    except OSError:
        pass
    return ""


def ident():
    for raw in (env("CONTAINER_ID"), env("VAST_CONTAINERLABEL")):
        raw = raw.strip().removeprefix("C.")
        if raw.isdigit():
            return raw
    return None


def call(method, body=None, opener=urllib.request.urlopen):
    # HTTP status of a request on this instance (0 = failed or refused, None = no id or key here).
    # The key goes in a header only and is never printed.
    i, k = ident(), env("CONTAINER_API_KEY")
    if not i or not k:
        return None
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(API + i + "/", data=data, method=method, headers={
        "Authorization": "Bearer " + k, "Content-Type": "application/json", "User-Agent": UA})
    try:
        with opener(req, timeout=30) as r:
            text = r.read().decode("utf-8", "replace")
            try:
                ans = json.loads(text) if text.strip() else {}
            except ValueError:
                ans = {}
            return 0 if isinstance(ans, dict) and ans.get("success") is False else r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return 0


def mtime(name):
    try:
        return os.path.getmtime(os.path.join(W, name))
    except OSError:
        return None


def read(name):
    try:
        with open(os.path.join(W, name), encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return ""


def alive(pid):
    try:
        with open("/proc/%s/status" % int(pid)) as f:
            return "\nState:\tZ" not in f.read()
    except (OSError, ValueError):
        return False


def main(argv):
    if argv[:1] == ["halt"]:
        print("halt: %s" % call("PUT", {"state": "stopped"}))
        return 0
    if argv[:1] == ["check"]:
        code = call("GET")
        print("watchdog check: %s" % code)
        return 0 if code == 200 else 2
    deadline, boot, next_try = float(argv[1]), time.time(), 0
    while True:
        now = time.time()
        try:
            contact = max([t for t in (mtime("hb"), mtime("upload.tar"), mtime("ready")) if t] or [0])
            why = decide(now, deadline, boot, contact, read("status"), os.path.exists(os.path.join(W, "ready")),
                         alive(read("setup.pid")))
            if why and now >= next_try:
                next_try = now + 60
                code = call("PUT", {"state": "stopped"})
                print(int(now), why, code, flush=True)
        except Exception:
            # never let one bad tick (a full disk for the log, say) end the only kill switch
            pass
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
