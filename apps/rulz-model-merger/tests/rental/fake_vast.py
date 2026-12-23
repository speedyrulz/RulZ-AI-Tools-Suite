"""A vast.ai that costs nothing: a server on 127.0.0.1 with the few calls the engine and rental_check.py make.

It remembers every request, who made it (the X-Test-From header that site/sitecustomize.py adds: "runner:<pid>",
"reaper:<pid>", ...), every machine it ever "rented" and when that machine was deleted and by whom.

Switches (plain attributes, changed at any time):
  offers_delay, create_delay   seconds before the answer (the machine exists, and bills, from the request on)
  create_answer                (HTTP status, body bytes) instead of the usual answer; the machine exists all the same
  boots_after                  seconds until a machine is "running"; None: it stays "loading"
  delete_failures              so many DELETEs answer 500 and delete nothing
  list_failures                so many GET instances/ answer 500 (use a huge number for "always")
  answers                      {"list" | "machine" | "account": (HTTP status, body bytes) or a function of the usual
                               JSON that gives one, or a number of seconds to wait before the usual answer}
"""
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "made-up-vast-key-3f9a1c77"
ACCOUNT = 770011
OFFER = {"id": 9001, "machine_id": 4242, "gpu_name": "RTX 5090", "num_gpus": 1, "gpu_ram": 32607, "cpu_ram": 128000,
         "inet_down_cost": 0.001, "inet_up_cost": 0.001, "inet_down": 5000, "disk_space": 500, "compute_cap": 1200,
         "cuda_max_good": 13.0, "reliability2": 0.99, "verified": True, "verification": "verified", "rentable": True,
         "rented": False, "is_bid": False, "geolocation": "Testland, SE", "dph_total": 0.5}


class FakeVast:
    def __init__(self):
        self.lock = threading.RLock()
        self.t0 = time.monotonic()
        self.requests = []    # {"at", "by", "method", "path", "status", "key_ok"}
        self.machines = {}    # live: id -> {"id", "label", "born", ...}
        self.created = {}     # id -> {"at", "label"}, machines of the run(s) under test
        self.deleted = {}     # id -> {"at", "by"}
        self.payloads = []
        self.next_id = 5000
        self.offers_delay = self.create_delay = 0.0
        self.create_answer = None
        self.boots_after = 0.2
        self.delete_failures = self.list_failures = 0
        self.answers = {}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def handle_any(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                note = {"at": fake.now(), "by": self.headers.get("X-Test-From", "?"), "method": self.command,
                        "path": self.path, "status": None, "key_ok": self.headers.get("Authorization") == "Bearer " + KEY}
                with fake.lock:
                    fake.requests.append(note)
                status, answer = fake.answer(note, body)
                note["status"], note["answered"] = status, fake.now()
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(answer)))
                    self.end_headers()
                    self.wfile.write(answer)
                except OSError:
                    pass   # nobody waits for it any more

            do_GET = do_PUT = do_POST = do_DELETE = handle_any

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.handle_error = lambda *args: None
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def now(self) -> float:
        return round(time.monotonic() - self.t0, 2)

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def add(self, number, label, status="running", **more):
        """A machine that was there before; not one of the run's."""
        with self.lock:
            self.machines[number] = {"id": number, "label": label, "born": -1e9, "fixed": status, "dph_total": 0.7, **more}

    def shown(self, machine):
        booted = self.boots_after is not None and time.monotonic() - machine["born"] >= self.boots_after
        out = {k: v for k, v in machine.items() if k not in ("born", "fixed")}
        out["actual_status"] = machine.get("fixed", "running" if booted else "loading")
        out.update(ssh_host="ssh.fake.test", ssh_port=2222)
        return out

    def special(self, name, usual):
        """The usual (status, JSON), or what ``answers`` has for this call."""
        other = self.answers.get(name)
        if isinstance(other, (int, float)):
            time.sleep(other)
            other = None
        if callable(other):
            other = other(usual[1])
        if other is not None:
            return other[0], other[1] if isinstance(other[1], bytes) else json.dumps(other[1]).encode()
        return usual[0], json.dumps(usual[1]).encode()

    def answer(self, note, body):
        path, method = note["path"].removeprefix("/api/v0/"), note["method"]
        if not note["key_ok"]:
            return 401, b'{"success": false, "error": "auth_error", "msg": "no such key"}'
        if method == "POST" and path == "bundles/":
            time.sleep(self.offers_delay)
            return 200, json.dumps({"offers": [OFFER]}).encode()
        if method == "PUT" and re.fullmatch(r"asks/9001/", path):
            payload = json.loads(body)
            with self.lock:
                self.next_id += 1
                number = self.next_id
                self.payloads.append(payload)
                self.machines[number] = {"id": number, "label": payload["label"], "born": time.monotonic(), "dph_total": 0.5}
                self.created[number] = {"at": self.now(), "label": payload["label"]}
            time.sleep(self.create_delay)
            if self.create_answer:
                return self.create_answer
            return 200, json.dumps({"success": True, "new_contract": number}).encode()
        if method == "GET" and path == "users/current/":
            return self.special("account", (200, {"id": ACCOUNT, "email": "nobody@example.test", "api_key": KEY}))
        if method == "GET" and path == "instances/":
            with self.lock:
                if self.list_failures > 0:
                    self.list_failures -= 1
                    return 500, b"<html>Internal Server Error</html>"
                shown = [self.shown(m) for m in self.machines.values()]
            return self.special("list", (200, {"instances_found": len(shown), "instances": shown}))
        one = re.fullmatch(r"instances/(\d+)/", path)
        if one:
            number = int(one.group(1))
            with self.lock:
                machine = self.machines.get(number)
                if method == "DELETE":
                    if self.delete_failures > 0:
                        self.delete_failures -= 1
                        return 500, b"<html>Internal Server Error</html>"
                    if machine is None:
                        return 404, b'{"success": false, "error": "no_such_instance"}'
                    del self.machines[number]
                    self.deleted[number] = {"at": self.now(), "by": note["by"]}
                    return 200, b'{"success": true}'
                usual = (200, {"instances": self.shown(machine)}) if machine else (404, {"success": False, "error": "no_such_instance"})
            if method == "GET":
                return self.special("machine", usual)
        return 404, b'{"error": "the fake vast.ai does not know this call"}'

    # what a test asks
    def seen(self, method, pattern, by=""):
        with self.lock:
            return [r for r in self.requests if r["method"] == method and re.fullmatch(pattern, r["path"].removeprefix("/api/v0/"))
                    and r["by"].startswith(by)]
