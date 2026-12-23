"""A stand-in for ComfyUI's main.py in the end-to-end test of a sweep on two cards. Standard library only, no GPU.

The test copies it as main.py into a folder of its own, next to:
  cards.json        the card names by index: --cuda-device N makes this server "cuda:0 <name N>"
  object_info.json  the answer of /object_info
  hold-<N>          while this file is there, the server on card N does not finish a prompt (an interrupt still ends it)
An image is a line of text that says which card made it, from which merge, prompt and seed.
"""
import base64
import hashlib
import json
import os
import struct
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ARGV = sys.argv


def arg(name):
    return ARGV[ARGV.index(name) + 1]


CARD = arg("--cuda-device")
with open(os.path.join(HERE, "cards.json"), encoding="utf-8") as f:
    CARD_NAME = json.load(f)[int(CARD)]
with open(os.path.join(HERE, "object_info.json"), encoding="utf-8") as f:
    OBJECT_INFO = json.load(f)

lock = threading.Condition()
pending = []
running = None
interrupted = set()
history = {}
images = {}
sockets = []


def describe(prompt):
    nodes = list(prompt.values())
    merge = [n for n in nodes if n["class_type"] == "ModelMergeSimple"]
    text = [n["inputs"]["text"] for n in nodes if n["class_type"] == "CLIPTextEncode" and n["inputs"]["text"]]
    seed = [n["inputs"]["seed"] for n in nodes if n["class_type"] == "KSampler"]
    return "card%s:%s|%s|%s" % (CARD, merge[0]["inputs"]["ratio"] if merge else "A", text[0], seed[0])


def send(kind, data):
    payload = json.dumps({"type": kind, "data": data}).encode()
    head = b"\x81" + (bytes([len(payload)]) if len(payload) < 126 else b"\x7e" + struct.pack(">H", len(payload)))
    with lock:
        targets = list(sockets)
    for s in targets:
        try:
            s.sendall(head + payload)
        except OSError:
            pass


def work():
    global running
    while True:
        with lock:
            while not pending:
                lock.wait()
            pid, prompt = pending.pop(0)
            running = pid
        output = next(k for k, n in prompt.items() if n["class_type"] in ("PreviewImage", "SaveImage"))
        send("executing", {"node": output, "prompt_id": pid})
        while os.path.exists(os.path.join(HERE, "hold-" + CARD)) and pid not in interrupted:
            time.sleep(0.01)
        if pid in interrupted:
            messages = [["execution_interrupted", {}]]
            entry = {"outputs": {}, "status": {"status_str": "error", "completed": False, "messages": messages}}
        else:
            name = pid + ".png"
            images[name] = describe(prompt).encode()
            out = {output: {"images": [{"filename": name, "subfolder": "", "type": "temp"}]}}
            entry = {"outputs": out, "status": {"status_str": "success", "completed": True, "messages": []}}
        with lock:
            history[pid] = entry
            running = None
        send("execution_interrupted" if pid in interrupted else "execution_success", {"prompt_id": pid, "node_id": output})


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def answer(self, body, kind="application/json", status=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/system_stats":
            device = {"name": "cuda:0 %s : cudaMallocAsync" % CARD_NAME, "type": "cuda", "index": 0}
            self.answer({"system": {"comfyui_version": "0.49.0", "argv": ARGV}, "devices": [device]})
        elif url.path == "/object_info":
            self.answer(OBJECT_INFO)
        elif url.path == "/queue":
            with lock:
                self.answer({"queue_running": [[0, running]] if running else [], "queue_pending": [[0, p[0]] for p in pending]})
        elif url.path.startswith("/history/"):
            pid = url.path.split("/")[-1]
            with lock:
                self.answer({pid: history[pid]} if pid in history else {})
        elif url.path == "/view":
            self.answer(images[parse_qs(url.query)["filename"][0]], "image/png")
        elif url.path == "/ws":
            self.websocket()
        else:
            self.answer({}, status=404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/prompt":
            pid = str(uuid.uuid4())
            with lock:
                pending.append((pid, body["prompt"]))
                lock.notify_all()
            self.answer({"prompt_id": pid, "number": 1})
        elif self.path == "/queue":
            with lock:
                pending[:] = [p for p in pending if p[0] not in body.get("delete", [])]
            self.answer({})
        elif self.path == "/interrupt":
            with lock:
                if running and running == body.get("prompt_id"):
                    interrupted.add(running)
            self.answer({})
        else:
            self.answer({}, status=404)

    def websocket(self):
        key = self.headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", base64.b64encode(hashlib.sha1(key.encode()).digest()).decode())
        self.end_headers()
        self.wfile.flush()
        with lock:
            sockets.append(self.connection)
        try:
            # Nothing the client sends matters; the read ends when it closes.
            while self.connection.recv(1024):
                pass
        except OSError:
            pass
        with lock:
            sockets.remove(self.connection)
        self.close_connection = True


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, *_):
        pass


threading.Thread(target=work, daemon=True).start()
server = Server(("127.0.0.1", int(arg("--port"))), Handler)
print("fake ComfyUI on %s, port %s" % (CARD_NAME, arg("--port")), flush=True)
try:
    server.serve_forever(poll_interval=0.05)
except KeyboardInterrupt:
    pass
print("stopped", flush=True)
