"""A pretend vast.ai for the tests of the Captioner's rented machines: the account, its machines and their clock. It lives in
the test's process behind a server on 127.0.0.1, so it goes on when a command is killed. Time goes by only when a command
waits. An ssh command is not run: it is recognised, whole, as one the Captioner builds, and anything else breaks the test.

A machine captions by itself (Machine), or with the real vast_runner.py in a folder of this PC (RealMachine)."""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

APP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APP))
from captioner import jobs_rent as jr  # noqa: E402
from captioner import vast  # noqa: E402

KEY = "pretend-vast-key"
PUBKEY = "ssh-ed25519 AAAAC3NzaPretendKey"
START = 1_800_000_000.0
BOOT, SETUP, LOAD = 60.0, 120.0, 60.0  # seconds until it runs, has the model, has loaded it
ENGINE = {"llama.tgz": 300e6, "cudart-llama.tgz": 600e6}  # bytes
REFUSAL = "I'm sorry, I can't describe this picture."
POLL = re.compile(re.escape(vast.poll_command(7, "zz", timer=True)).replace("zz/", "((?:r[0-9]+/)?)", 1).replace("zz/", r"\1")
                  .replace(r"\+8", r"\+([0-9]+)"))
POLL_ONLY = {vast.poll_command(None, d, timer=True): d for d in ("", "r2", "r3", "r4")}


def offer(ident, price=0.5, gpu="RTX 4090", **kw):
    return {"id": ident, "ask_contract_id": ident, "machine_id": ident + 1000, "gpu_name": gpu, "num_gpus": 1, "gpu_ram": 24564,
            "dph_total": price, "disk_space": 500, "storage_cost": 0.15, "inet_down_cost": 0.002, "inet_up_cost": 0.002,
            "inet_down": 2000, "cuda_max_good": 13.0, "reliability2": 0.99, "verification": "verified", "rentable": True,
            "rented": False, "is_bid": False, "host_id": ident + 5000, "geolocation": "Sweden, SE", "cpu_arch": "amd64", "duration": 9e6, **kw}


class Machine:
    speed = 1  # pictures per wait

    def __init__(self, world, ident, row, body):
        self.w, self.id, self.label, self.gpu, self.price = world, ident, body["label"], row["gpu_name"], row["dph_total"]
        self.disk, self.storage = body["disk"], row["storage_cost"]
        self.body, self.born = body, world.t
        self.actual, self.intended = "loading", "running"
        packed = re.search(r"echo (\S+)\|base64 -d", body["onstart"])[1]
        boot = gzip.decompress(base64.b64decode(packed)).decode()
        self.again_s, self.cap_s = (int(x) for x in re.findall(r"date \+%s\)\+(\d+) \)\)", boot)[:2])
        assert "echo $D>deadline" in boot and len(body["onstart"]) < 4000
        self.files: dict[str, bytes] = {}
        self.deadline = None
        self.watchdog = True
        self.deaf = False  # ssh does not answer
        self.alive = False
        self.contact = world.t
        self.began = None  # setup.sh
        model = world.model
        self.todo = [*ENGINE.items(), ("model.gguf", model["size"]), ("mmproj.gguf", model["mmproj_size"])]
        self.rate = sum(n for _, n in self.todo) / SETUP  # bytes per second
        self.pauses: dict[str, float] = {}  # seconds nothing is downloaded after this file (it is unpacked, or tried again)
        self.breaks = None  # the file whose download it gives up
        self.there: dict[str, float] = {}  # bytes of the files that it downloads
        self.paused, self.fetched, self.loaded = 0.0, None, None
        self.sizes = None  # what it answers instead of the sizes
        self.ended = None  # when it was deleted
        self.queue: list[tuple[str, str]] = []  # (folder, id) still to caption
        self.commands: list[str] = []
        self.garbage = None  # bytes it adds to its first results at the next wait
        self.stuck_after = None  # captions nothing more after so many
        self.dead_after = None  # its runner ends itself, without a word, after so many captions
        self.made = 0
        self.immortal = False  # its own timer cannot stop it
        self.sleepy = False  # vast.ai shows it at rest until it boots
        self.slow_shell = False  # what is started in the background there begins only a while later
        self.late = None  # (its script, what it then does)
        self.after_halt = 0  # programs that began to work after the machine was told to end its work

    # -- as vast.ai shows it
    def row(self):
        asleep = self.sleepy and self.actual == "loading"
        return {"id": self.id, "label": self.label, "actual_status": "exited" if asleep else self.actual,
                "intended_status": "stopped" if asleep else self.intended,
                "dph_total": self.w.contract_price or self.price, "disk_space": self.disk, "storage_cost": self.storage,
                "ssh_host": f"ssh{self.id}.example", "ssh_port": 22000 + self.id % 1000}

    def halt(self):
        self.actual = self.intended = "stopped"
        self.alive, self.queue = False, []

    def restart(self):
        """The user starts a stopped machine again on vast.ai's page."""
        self.actual = self.intended = "running"
        self.deadline, self.contact = self.w.t + self.again_s, self.w.t

    # -- time
    def go_on(self):
        t = self.w.t
        if self.actual == "loading" and t - self.born >= BOOT and not self.w.never_starts:
            self.actual, self.deadline, self.contact = "running", t + self.cap_s, t
            self.files["status"] = b"starting\n"
        if self.actual != "running":
            return
        self.begin()
        if self.watchdog and not self.immortal and (t >= self.deadline or (t - self.contact >= vast.IDLE_MINUTES * 60 and not self.alive)):
            return self.halt()
        if self.began is not None and self.alive and self.status() not in ("done", "failed", "running"):
            self.fetch(t)
            if self.todo and self.breaks == self.todo[0][0]:
                what = f"download {self.breaks} ({self.todo[0][1]} bytes)" if ".gguf" in self.breaks else "get llama.cpp b1 (llama)"
                self.files.update(status=b"failed\n", message=f"Could not {what}\n".encode())
                self.alive = False
                return
            state = "downloading" if self.todo else "loading" if t - self.loaded < LOAD else "waiting"
            if state == "waiting" and "ready" in self.files:
                state = "running"
                self.load("")
            self.files["status"] = state.encode() + b"\n"
        if self.garbage is not None and "ready" in self.files:
            self.files["results.jsonl"] = self.files.get("results.jsonl", b"") + self.garbage
            self.garbage = None
        if self.status() == "running" and self.alive and (self.stuck_after is None or self.made < self.stuck_after):
            self.work()

    def fetch(self, t):
        """The downloads of vast.SETUP, one after the other."""
        left, self.fetched = t - (self.began if self.fetched is None else self.fetched), t
        while self.todo and left > 1e-6 and self.breaks != self.todo[0][0]:
            name, size = self.todo[0]
            if self.there.get(name, 0) >= size - 1:
                took = min(left, self.paused)
                self.paused -= took
                left -= took
                if self.paused <= 0:
                    self.todo.pop(0)
                    self.loaded = t - left
                    if name in ENGINE:
                        del self.there[name]
                continue
            had = self.there.get(name, 0)
            got = min(size - had, self.rate * left)
            left -= got / self.rate if self.rate else left
            self.there[name] = had + got
            if had + got >= size - 1:
                self.there[name], self.paused = size, self.pauses.get(name, 0.0)

    def say_sizes(self):
        if self.sizes is not None:
            return self.sizes
        loads = self.alive and bool(self.todo) and self.there.get(self.todo[0][0], 0) < self.todo[0][1]
        rows = [f"@Z {n} {int(self.there[n]) if n in self.there else ''}" for n in jr.LOADS]
        return ("\n".join(["Welcome to vast.ai", *rows, f"@Q {int(loads)}", "@E"]) + "\n").encode()

    def launch(self, script, act):
        """A script that is started in the background."""
        self.late = script.decode(), act
        if not self.slow_shell:
            self.begin()

    def begin(self):
        """Its first act is to look for `closed`, if that is how it is written."""
        if self.late is None:
            return
        (script, act), self.late = self.late, None
        if "closed" in self.files:
            if script.startswith(f"[ ! -f {vast.REMOTE}/closed ]||exit 0\n"):
                return
            self.after_halt += 1
        act()

    def status(self, folder=""):
        return self.files.get(folder + "status", b"").decode().strip()

    def load(self, folder):
        manifest = json.loads(self.files[folder + "manifest.json"])
        self.w.manifests.append(manifest)
        self.queue = [(folder, i) for i in manifest["ids"]]
        self.manifest = manifest

    def work(self):
        for _ in range(self.speed):
            if not self.queue:
                break
            folder, ident = self.queue.pop(0)
            self.record(folder, ident)
            if self.dead_after is not None and self.made >= self.dead_after:
                self.alive, self.queue = False, []
                return
        if not self.queue:
            folder = self.current
            self.files[folder + "status"] = self.files["status"] = b"done\n"
            self.alive = False

    current = ""

    def record(self, folder, ident):
        system, user = self.manifest["prompts"][ident]
        pid = re.search(r"ID=(\S+)", user)[1]
        assert f"images/{ident}.jpg" in self.files
        n = self.w.asked[pid] = self.w.asked.get(pid, 0) + 1
        self.made += 1
        line = {"id": ident, "content": f"A picture, number {pid}, in answer {n}.", "finish_reason": "stop", "error": None}
        if pid in self.w.fail:
            line.update(content="", finish_reason=None, error="HTTP 400: the pretend model does not like this picture")
        elif pid in self.w.always_bad or (pid in self.w.bad and n == 1):
            line["content"] = REFUSAL
        elif pid in self.w.cut:
            line["finish_reason"] = "length"
        self.files[folder + "results.jsonl"] = self.files.get(folder + "results.jsonl", b"") + json.dumps(line).encode() + b"\n"

    # -- what is run on it
    def ssh(self, command):
        name = self.w.name(command)
        self.commands.append(name)
        self.contact = self.w.t
        if name.startswith("poll"):
            m, only = POLL.fullmatch(command), POLL_ONLY.get(command)
            return 0, self.poll(m[1] if m else only and only + "/", int(m[2]) - 1 if m else None)
        if name == "setup":
            if "closed" in self.files:
                return 3, b""
            if "setup.started" not in self.files:
                script = self.files.pop("setup.new").decode()
                assert vast.hf_url(self.w.model["repo"], self.w.model["file"]) in script and "HF_TOKEN" in script
                self.files.update({"setup.sh": script.encode(), "setup.started": b""})

                def act():
                    self.began, self.alive = self.w.t, True
                self.launch(script.encode(), act)
            return 0, b""
        if name.startswith("unpack"):
            d = name[7:] + "/" if name[7:] else ""
            if "closed" in self.files:
                return (3 if d or "ready" not in self.files else 0), b""
            if d + "ready" not in self.files:
                with tarfile.open(fileobj=io.BytesIO(self.files.pop("upload.tar"))) as t:
                    for i in t.getmembers():
                        assert re.fullmatch(r"(images/[0-9]{6}\.jpg|(r[0-9]+/)?(manifest\.json|runner\.py|go\.sh))", i.name), i.name
                        self.files[i.name] = t.extractfile(i).read()
                self.files[d + "ready"] = b""
            if d and d + "started" not in self.files:
                self.files.update({d + "started": b"", "status": b"running\n"})

                def act():
                    self.alive, self.current = True, d
                    self.load(d)
                self.launch(self.files[d + "go.sh"], act)
            return 0, b""
        if name == "sizes":
            return 0, self.say_sizes()
        if name == "halt":
            self.files["closed"] = b""
            self.alive, self.queue = False, []
            return 0, b"@K 1\n"
        if name == "proof":
            self.begin()
            out = [f"@F {n}" for n in self.files if n.endswith(".jsonl")]
            for n, size in re.findall(r"head -c (\d+) (\S+?)\|sha256sum", command):
                if size in self.files:
                    data = self.files[size]
                    out.append(f"@H {size} {hashlib.sha256(data[:int(n)]).hexdigest()} {data[int(n):].count(10)}")
            return 0, ("\n".join(out + ["@E"]) + "\n").encode()
        raise AssertionError(name)

    def poll(self, d, offset):
        has = self.files.get
        data = has(d + "results.jsonl", b"")
        head = (f"Welcome to vast.ai\n@S {self.status(d)}\n@W {int(self.watchdog)}\n@M {has(d + 'message', b'').decode().strip()}\n@P \n"
                f"@D {'' if self.deadline is None or not self.watchdog else int(self.deadline)}\n@C {int(self.w.t)}\n"
                f"@A {int(self.alive)}\n@U {int(d + 'ready' in self.files)}\n@L {len(data)}\n@R\n").encode()
        return head + (b"" if offset is None else data[offset:offset + 4_000_000])

    def put(self, name, data):
        self.files[name] = data


class RealMachine(Machine):
    """Runs the real vast_runner.py against tests/pretend_llama_server.py. Its folder is self.dir; `images` of a later round,
    a link on a machine, is a folder link here."""

    def __init__(self, *a):
        super().__init__(*a)
        self.dir = self.w.tmp / f"machine{self.id}"
        self.dir.mkdir()
        self.runs: list[subprocess.CompletedProcess] = []

    def load(self, folder):
        super().load(folder)
        there = self.dir / folder
        for name, data in self.files.items():
            path = self.dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (self.dir / "server.log").write_text("load_tensors: offloaded 33/33 layers to GPU\n", encoding="utf-8")
        env = {**os.environ, "CAP_PORT": str(self.w.server_port)}
        env.pop("CAP_DIR", None)
        if folder:  # (as go.sh and unpack() have it)
            import shutil
            shutil.copytree(self.dir / "images", there / "images")
            shutil.copy(self.dir / "server.log", there / "server.log")
            env["CAP_DIR"] = str(there)
        self.runs.append(subprocess.run([sys.executable, "runner.py"], cwd=there, env=env, capture_output=True, timeout=60,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))

    def work(self):
        d = self.current
        for name in ("results.jsonl", "status", "message"):
            self.files[d + name] = (self.dir / d / name).read_bytes()
        self.files["status"] = b"done\n"
        self.alive, self.queue = False, []


class Quiet(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass  # (a command that was ended by force hangs up)


class World:
    """The account, its machines and the clock. A test sets what goes wrong."""

    kind = Machine

    def __init__(self, tmp: Path):
        self.tmp, self.t = Path(tmp), START
        self.model = vast.MODELS[0]
        self.offers = [offer(100)]
        self.machines: dict[int, Machine] = {}
        self.gone: dict[int, Machine] = {}
        self.sent: list[tuple[str, str]] = []  # every request
        self.next = 555
        self.pace = 10.0
        self.refuse = 0  # so many rents are refused
        self.lose = None  # "rented" or "not": the next rent's answer does not come
        self.down = self.no_stop = self.no_delete = self.never_starts = False
        self.hidden = False  # a whole list, but without the machines
        self.contract_price = None
        self.together = 0  # the most machines that cost their price at the same time
        self.told: list[tuple[str, int]] = []  # what was asked of a machine: ("stop" or "delete", its number)
        self.setup_machine = lambda m: None
        self.bad, self.always_bad, self.fail, self.cut = set(), set(), set(), set()
        self.asked: dict[str, int] = {}
        self.manifests: list[dict] = []
        self.broken = ""
        self.when = []  # [(name of an ssh command, how often it came, what then happens)]
        self.names: dict[str, int] = {}
        self.queries: list[dict] = []
        self.lock = threading.RLock()
        self.server = Quiet(("127.0.0.1", 0), self.handler())
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # -- for the tests
    def count(self, method, part):
        return sum(1 for m, p in self.sent if m == method and part in p)

    @property
    def rents(self):
        return self.count("PUT", "/asks/")

    @property
    def deletes(self):
        return self.count("DELETE", "/instances/")

    def one(self) -> Machine:
        found = [*self.machines.values(), *self.gone.values()]
        assert len(found) == 1, found
        return found[0]

    def running(self):
        return [m for m in self.machines.values() if m.actual == "running" or m.intended == "running"]

    @staticmethod
    def name(command):
        if command in POLL_ONLY:
            return "poll"
        m = POLL.fullmatch(command)
        if m:
            return "poll results " + (m[1].rstrip("/") or "r1")
        for name, text in (("setup", jr.SETUP), ("halt", jr.HALT), ("sizes", jr.SIZES)):
            if command == text:
                return name
        for n in range(1, 6):
            if command == jr.unpack(jr.Round(n, "first", {"000001": "0001"})):
                return "unpack " + (f"r{n}" if n > 1 else "")
        sizes = {name: int(n) for n, name in re.findall(r"head -c (\d+) (\S+?)\|sha256sum", command)}
        if command == jr.proof(sizes):
            return "proof"
        raise AssertionError("not a command of the Captioner's: " + command[:300])

    def wait(self, seconds):
        self.t += max(seconds, self.pace)
        for m in list(self.machines.values()):
            m.go_on()

    # -- the server
    def api(self, method, path, q, body):
        self.sent.append((method, path))
        if self.down:
            return 503, {"error": "down"}
        if path.startswith("/api/v0/users/current"):
            return 200, {"id": 1}
        if path.startswith("/api/v0/ssh"):
            return 200, [{"key": PUBKEY + " someone"}]
        if path.startswith("/api/v1/instances"):
            rows = [m.row() for m in self.machines.values()] if not self.hidden else []
            first = int(q.get("after_token", ["0"])[0])
            more = first + 25 < len(rows)
            return 200, {"instances": rows[first:first + 25], "total_instances": len(rows),
                         "next_token": str(first + 25) if more else None}
        if path.startswith("/api/v0/bundles"):
            self.queries.append(body)
            want = (body.get("ask_contract_id") or {}).get("eq")
            return 200, {"offers": [o for o in self.offers if want in (None, o["id"])]}
        ident = int(re.search(r"/(\d+)/$", path)[1])
        if "/asks/" in path:
            row = next((o for o in self.offers if o["id"] == ident), None)
            if row is None or self.refuse:
                self.refuse = max(0, self.refuse - 1)
                return 400, {"success": False, "error": "no_such_ask"}
            lose, self.lose = self.lose, None
            if lose == "not":
                return None, None
            self.next += 1
            m = self.machines[self.next] = self.kind(self, self.next, row, body)
            self.setup_machine(m)
            self.together = max(self.together, len(self.running()))
            return (None, None) if lose else (200, {"success": True, "new_contract": m.id})
        self.told.append(("delete" if method == "DELETE" else "stop", ident))
        m = self.machines.get(ident)
        if m is None:
            return 404, {"error": "no such instance"}
        if method == "DELETE":
            if not self.no_delete:
                self.gone[ident] = self.machines.pop(ident)
                m.ended = self.t
        elif not self.no_stop:
            assert body == {"state": "stopped"}
            m.halt()
        return 200, {"success": True}

    def world(self, what, q):
        if what == "clock":
            self.t += 0.001
            return {"t": self.t}
        if what == "wait":
            self.wait(q["seconds"])
            return {}
        if what == "name":
            return {"name": self.name(q["command"])}
        m = next((m for m in self.machines.values() if m.row()["ssh_host"] == q["host"]), None)
        if m is None or m.actual != "running" or m.deaf:
            return {"code": 255, "out": ""}
        name = self.name(q["command"]) if what == "ssh" else "put " + q["path"].rsplit("/", 1)[-1]
        n = self.names[name] = self.names.get(name, 0) + 1
        for at, count, then in self.when:
            if at == name and count == n and then(m) == "lose":
                return {"code": 255, "out": ""}
        if what == "put":
            assert q["path"].startswith(vast.REMOTE + "/")
            m.put(q["path"].removeprefix(vast.REMOTE + "/"), base64.b64decode(q["data"]))
            return {"code": 0, "out": ""}
        code, out = m.ssh(q["command"])
        return {"code": code, "out": base64.b64encode(out).decode()}

    def handler(world):  # noqa: N805
        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def any(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw) if raw.strip() else None
                url = urlsplit(self.path)
                with world.lock:
                    try:
                        if url.path.startswith("/world/"):
                            code, got = 200, world.world(url.path[7:], body)
                        else:
                            assert self.headers["Authorization"] == "Bearer " + KEY
                            code, got = world.api(self.command, url.path, parse_qs(url.query), body)
                    except Exception:  # noqa: BLE001
                        world.broken = world.broken or traceback.format_exc()
                        code, got = 200, {"broken": world.broken}
                if code is None:  # the answer never comes
                    self.close_connection = True
                    self.connection.close()
                    return
                data = json.dumps(got).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            do_GET = do_POST = do_PUT = do_DELETE = any
        return H
