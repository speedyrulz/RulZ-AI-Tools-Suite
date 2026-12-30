"""ssh and scp of the rental tests: ``fake_ssh.py <test folder> ssh|scp <the real arguments>``.

The "machine" is the folder <test folder>/remote; it plays a short job. <test folder>/plan.json says how:
  "complete_after"   seconds after `ready` until the status is "complete"; null: it stays "running"
  "outcome"          the last status, "complete" or "failed"
  "hold"             "upload" | "fetch": the copy of the model / of the results hangs (as on a dead line) until this
                     process is ended
What happened is noted in <test folder>/ssh.txt.
"""
import json
import os
import re
import shutil
import sys
import time

REMOTE = "/root/mqo-work"


def main():
    folder, program, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    root = os.path.join(folder, "remote")
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(folder, "plan.json"), encoding="utf-8") as stream:
        plan = json.load(stream)

    def note(text):
        with open(os.path.join(folder, "ssh.txt"), "a", encoding="utf-8") as stream:
            stream.write(text + "\n")

    def local(path):
        path = path.strip("'\"")
        if not path.startswith(REMOTE):
            note("OUTSIDE " + path)
            sys.exit(1)
        return os.path.join(root, *path[len(REMOTE):].strip("/").split("/"))

    def hold(kind):
        note(kind)
        while plan.get("hold") == kind:
            time.sleep(0.05)

    key = args[args.index("-i") + 1] if "-i" in args else ""
    if not os.path.isfile(key) or "IdentitiesOnly=yes" not in args:
        note("NO KEY")
        sys.exit(255)

    if program == "scp":
        source, target = args[args.index("--") + 1:]
        if source.startswith("root@"):   # from the machine
            path = local(source.split(":", 1)[1])
            if path.endswith("results"):
                hold("fetch")
            if not os.path.exists(path):
                sys.exit(1)
            if os.path.isdir(path):
                shutil.copytree(path, os.path.join(target, os.path.basename(path)), dirs_exist_ok=True)
            else:
                shutil.copyfile(path, target)
        else:
            path = local(target.split(":", 1)[1])
            if ".upload-" in path:
                hold("upload")
            if os.path.isdir(source):
                note("engine")   # the whole package is only counted, not copied
            else:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                shutil.copyfile(source, path)
        return 0

    command = args[-1]
    ready = os.path.join(root, "ready")
    if command == "true":
        return 0
    if command.startswith(("stat -c %s -- ", "du -sb -- ")):   # how far a copy is: asked beside one that takes long
        path = local(command.split(" -- ", 1)[1])
        if not os.path.exists(path):
            return 1
        print(os.path.getsize(path) if os.path.isfile(path) else
              sum(os.path.getsize(os.path.join(d, n)) for d, _, names in os.walk(path) for n in names))
        return 0
    if command.startswith("mkdir -p "):
        for path in command.split()[2:]:
            os.makedirs(local(path), exist_ok=True)
        return 0
    if command.startswith("mv -f -- "):
        a, b = command[len("mv -f -- "):].split(" ", 1)
        os.replace(local(a), local(b))
        return 0
    if command == f"touch {REMOTE}/ready":
        with open(ready, "w") as stream:
            stream.write(str(time.time()))
        note("ready")
        return 0
    since = -1.0
    if os.path.exists(ready):
        with open(ready) as stream:
            since = time.time() - float(stream.read())
    after = plan.get("complete_after")
    done = after is not None and since >= after
    if command.startswith(f"cat {REMOTE}/status"):
        status = "starting" if since < 0.3 else (plan.get("outcome", "complete") if done else "running")
        if status != "starting":
            os.makedirs(os.path.join(root, "results", "calibration"), exist_ok=True)
            with open(os.path.join(root, "results", "report.json"), "w") as stream:
                json.dump({"schema": "mqo/1", "kind": "report", "made_by": "fake"}, stream)
        with open(os.path.join(root, "progress.log"), "a", encoding="utf-8") as stream:
            stream.write(f"[mqo] step \u2588 {since:.1f}\n")
        note("status " + status)
        sys.stdout.buffer.write(f"{status}\n[mqo] step \u2588 {since:.1f}\n".encode())
        return 0
    if command == f"test -f {REMOTE}/results/report.json":
        return 0 if os.path.exists(os.path.join(root, "results", "report.json")) else 1
    if command.startswith("test -n "):   # built models: none
        return 1
    if command == f"rm -rf {REMOTE}/results/calibration":
        return 0
    note("UNKNOWN " + command)
    return 127


sys.exit(main())
