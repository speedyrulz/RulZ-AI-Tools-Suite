"""For the tests of the Captioner's rented machines only (tests/test_jobs_vast_*.py): they put this folder on PYTHONPATH and
give the command CAPTIONER_VAST_TEST, a JSON object. Without it nothing happens.

The command keeps its real code. Only its ends are changed: vast.ai is the pretend one of caption_world.py on 127.0.0.1, ssh
and scp go there too, and time is that world's: it goes by only when the command waits. At a named point the command is ended
by force, or gets a STOP, or this PC's drive is full from then on (for the files that the test names in `full`). It can reach nothing but this PC, and starts no ssh."""
import json
import os

_cfg = os.environ.pop("CAPTIONER_VAST_TEST", None)


def _guard() -> None:
    import socket
    import subprocess

    local = ("127.0.0.1", "localhost", "::1")
    connect, connect_ex, find, start = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo, subprocess.Popen.__init__

    def check(host):
        if (host.decode() if isinstance(host, bytes) else host) not in local:
            raise AssertionError(f"a test tried to reach {host}")

    def go(self, address):
        check(address[0])
        return connect(self, address)

    def go_ex(self, address):
        check(address[0])
        return connect_ex(self, address)

    def look(host, *a, **k):
        check(host)
        return find(host, *a, **k)

    def popen(self, args, *a, **k):
        first = args if isinstance(args, str) else str(args[0])
        name = os.path.basename(first.split()[0] if isinstance(args, str) else first).lower().removesuffix(".exe")
        if name in ("ssh", "scp", "vastai", "curl"):
            raise AssertionError(f"a test tried to start {name}")
        return start(self, args, *a, **k)

    socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = go, go_ex, look
    subprocess.Popen.__init__ = popen


def _install(cfg: dict) -> None:
    import base64
    import sys
    import time

    import requests

    from captioner import jobs_rent as jr
    from captioner import jobs_vast as jv
    from captioner import rulz_job as rj

    base = f"http://127.0.0.1:{cfg['port']}"
    web = requests.Session()
    web.trust_env = False
    seen, held, full = {}, [], set(cfg["full"] if cfg.get("full_at_once") else ())

    def ask(what, **q):
        got = web.post(f"{base}/world/{what}", json=q, timeout=60).json()
        if got.get("broken"):
            print("PRETEND WORLD BROKE: " + got["broken"], file=sys.stderr, flush=True)
            os._exit(99)
        return got

    def point(name, when):
        """`at` in the test's settings: [what to do, name, how often it was reached, "before" or "after"]."""
        if when == "before":
            seen[name] = seen.get(name, 0) + 1
        for do, at, n, w in cfg.get("at", []):
            if at != name or n != seen.get(name) or w != when:
                continue
            if do == "kill":
                os.kill(os.getpid(), 9)
            if do == "full":
                full.update(cfg["full"])
            if do == "room":
                full.clear()
            if do == "stop" and held:
                (held[0].out / "STOP").touch()
                until = time.monotonic() + 10  # until the command's own thread has seen it
                while not held[0].stopping and time.monotonic() < until:
                    time.sleep(0.01)
            if do == "hold":  # until the test lets it go on
                while not os.path.exists(cfg["go"]):
                    time.sleep(0.02)

    def around(name, act):
        point(name, "before")
        got = act()
        point(name, "after")
        return got

    def wrap(owner, attr, name):
        real = getattr(owner, attr)

        def wrapped(*a, **k):
            return around(name(*a, **k), lambda: real(*a, **k))
        setattr(owner, attr, wrapped)

    jr.now = lambda: ask("clock")["t"]
    jr.clock = lambda: ask("clock")["t"]

    def pause(job, seconds):
        ask("wait", seconds=seconds)
        job.wait(0.002)
    jr.pause = pause
    jr.BASE = base
    rj.POLL = 0.05
    rj.LOCK_SECONDS = 0.5

    def no_room(kind):
        if kind in full:
            raise OSError(28, "No space left on device")

    write_file, add = rj._write_file, jr.Folder.add

    def write(target, data):
        no_room("job" if target.name == "job.json" else "folder" if "workflow_rentals" in target.parts else "step")
        return write_file(target, data)
    rj._write_file = write

    def add_some(self, r, data):
        if "journal" in full:  # (a part of it still fits)
            with open(self.path / r.journal, "ab") as f:
                f.write(data[:len(data) // 2])
        no_room("journal")
        return add(self, r, data)
    jr.Folder.add = add_some

    call = jr.Account.call

    def called(self, method, path, body=None, timeout=30):
        name = ("rent" if "/asks/" in path else "offers" if "/bundles/" in path else "account" if "/v1/instances/" not in path
                and method == "GET" else {"GET": "list", "PUT": "stop", "DELETE": "delete"}[method])
        return around(name, lambda: call(self, method, path, body, timeout))
    jr.Account.call = called

    class Remote:
        def __init__(self, host, port, known_hosts):
            self.host, self.port = host, port

        def ssh(self, command, timeout=60, cancel=None):
            what = ask("name", command=command)["name"]

            def act():
                got = ask("ssh", host=self.host, port=self.port, command=command)
                out = base64.b64decode(got["out"])
                return (125, b"", b"too much") if len(out) > jr.vast.MAX_OUTPUT else (got["code"], out, b"pretend ssh")
            return around(what, act)

        def put(self, local, remote_path, timeout=0, cancel=None):
            data = base64.b64encode(local.read_bytes()).decode()

            def act():
                got = ask("put", host=self.host, port=self.port, path=remote_path, data=data)
                return got["code"], b"", b"pretend scp"
            return around("put " + remote_path.rsplit("/", 1)[-1], act)

    jr.connect = Remote
    jv.shutil = type("shutil", (), {"which": staticmethod(lambda name: None if cfg.get("no_ssh") else name)})
    wrap(rj.Long, "ask", lambda *a, **k: "ask")
    wrap(rj.Long, "started", lambda *a, **k: "started")
    wrap(rj.Long, "ended", lambda *a, **k: "ended")
    wrap(jr, "add_slow", lambda *a, **k: "slow-list")
    wrap(jr.Rentals, "note", lambda self, key, **c: f"note {c.get('state', '')}")
    wrap(jr.Folder, "write", lambda self, name, data: f"write {name}")
    wrap(jr.Folder, "add", lambda self, r, data: f"add {r.journal}")
    wrap(jv.Rented, "first_caption", lambda *a: "first_caption")
    wrap(jv.Rented, "second_caption", lambda *a: "second_caption")
    start = rj.Job.__init__

    def job_init(self, *a, **k):
        start(self, *a, **k)
        held.append(self)
    rj.Job.__init__ = job_init


if _cfg:
    _guard()
    _install(json.loads(_cfg))
