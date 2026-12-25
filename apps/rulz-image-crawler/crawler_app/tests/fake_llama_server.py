"""A pretend llama-server for the tests of the job command (crawler_app/tests/test_jobs.py): answers like the real one
over HTTP, judges a picture by its colour (red is a yes), and keeps a counter of what it answered.

Started through a .cmd shim that LLAMA_SERVER_EXE names; it ignores llama-server's flags except --port. Settings, all
environment variables of this program only:
  FAKE_LLAMA_DIR           folder for calls.log (one line per answered picture), pids.log, starts.log
  FAKE_LLAMA_GATE_AFTER    after this many answered pictures every further picture waits for ever
  FAKE_LLAMA_DIE_AFTER     the first start ends itself after this many answered pictures (later starts do not)
  FAKE_LLAMA_ALWAYS_DIE    with the above: every start dies
"""
import base64
import hashlib
import io
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

DIR = os.environ.get("FAKE_LLAMA_DIR", ".")
GATE = int(os.environ.get("FAKE_LLAMA_GATE_AFTER") or 0)
DIE = int(os.environ.get("FAKE_LLAMA_DIE_AFTER") or 0)
ALWAYS = bool(os.environ.get("FAKE_LLAMA_ALWAYS_DIE"))
LOCK = threading.Lock()
STATE = {"started": 0, "answered": 0}


WRITE = threading.Lock()


def append(name: str, text: str) -> None:
    with WRITE, open(os.path.join(DIR, name), "a", encoding="utf-8") as f:
        f.write(text + "\n")


def dominant(data: bytes):
    im = Image.open(io.BytesIO(data))
    rgb = im.convert("RGB").resize((64, 48))
    for _, c in sorted(rgb.getcolors(64 * 48), reverse=True):
        if min(c) < 235:
            return c
    return (255, 255, 255)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except Exception as e:  # noqa: BLE001
            append("errors.log", repr(e))
            raise

    def send(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self.send(200, {"status": "ok"})
        elif self.path == "/props":
            self.send(200, {"model_path": "C:/models/Fake-Q8_0.gguf"})
        elif self.path == "/slots":
            self.send(200, [{"is_processing": False}, {"is_processing": False}])
        else:
            self.send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name = body["response_format"]["json_schema"]["name"]
        if name == "rubric":
            content = {"id": "red_shape", "rubric": "SUBJECT: a shape. REQUIRE: it is red. EXCLUDE: blue. FALSE IF: not visible."}
        else:
            tag_ids = body["response_format"]["json_schema"]["schema"]["properties"]["results"]["required"]
            url = body["messages"][1]["content"][0]["image_url"]["url"]
            with LOCK:
                STATE["started"] += 1
                held = GATE and STATE["started"] > GATE
            if held:
                threading.Event().wait()
            r, g, b = dominant(base64.b64decode(url.split(",", 1)[1]))
            yes = r > 150 and g < 90 and b < 90
            content = {"results": {t: {"match": yes, "confidence": 0.95, "evidence": "red shape" if yes else "not red"}
                                   for t in tag_ids}}
            append("calls.log", hashlib.sha256(url.encode()).hexdigest())
            with LOCK:
                STATE["answered"] += 1
                die = DIE and STATE["answered"] >= DIE and (ALWAYS or START == 1)
            if die:
                os._exit(7)
        self.send(200, {"choices": [{"message": {"content": json.dumps(content)}, "finish_reason": "stop"}]})


class Server(ThreadingHTTPServer):
    """Alone on its port. Python's own server lets a second one share it on Windows, and pictures of one search then
    reach the model of another; without this a test cannot see that two searches chose the same port."""
    allow_reuse_address = sys.platform != "win32"  # elsewhere it only allows a port whose last user just ended
    allow_reuse_port = False

    def server_bind(self):
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def serve(port: int) -> None:
    until = time.monotonic() + 30
    while True:
        try:
            server = Server(("127.0.0.1", port), Handler)
            break
        except OSError:
            # a later start gets the port of the one that died: Windows may keep it a moment for its last connections
            if START == 1 or time.monotonic() > until:
                raise
            time.sleep(0.2)
    server.serve_forever()


port = int(sys.argv[sys.argv.index("--port") + 1])
append("starts.log", str(os.getpid()))
with open(os.path.join(DIR, "starts.log"), encoding="utf-8") as _f:
    START = len(_f.read().split())
append("pids.log", str(os.getpid()))
serve(port)
