"""A pretend llama-server for the tests of captioner/jobs.py: it speaks what the engine asks the real one for (/health
and /v1/chat/completions) and answers every picture with its own prompt text. Standard library only.

Which picture a request is about comes from the prompt: the tests give the user text "ID={filename} ...", and the
engine fills {filename} with the picture's id. What goes wrong is set by environment variables (the test's):
  PRETEND_LOG        file that gets one JSON line for every request (id, system, user, temperature, max_tokens)
  PRETEND_PID        file that gets this server's process id
  PRETEND_DELAY      seconds every answer takes
  PRETEND_BAD        ids whose first request is answered with a refusal (it is then written again)
  PRETEND_ALWAYS_BAD ids that are always answered with a refusal
  PRETEND_FAIL       ids that are answered with an HTTP 400
  PRETEND_HANG       ids that are never answered in time (120 s)
  PRETEND_CUT        ids whose answer ends at the token limit (finish_reason "length")
  PRETEND_DIE_AT     the server ends itself when the request with this number (over all servers) arrives
  PRETEND_DIE_FIRST  set: the server ends itself at its first request, whichever server it is
  PRETEND_NO_START   a file name: while it does not exist the server creates it and ends at once (a start that fails once)
  PRETEND_NEVER      set: the server ends at once, every time"""
import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--host", default="127.0.0.1")
args, _ = ap.parse_known_args()
env = os.environ.get


def ids(name):
    return set(env(name, "").split())


if env("PRETEND_NEVER"):
    sys.exit(1)
flag = env("PRETEND_NO_START")
if flag and not os.path.exists(flag):
    open(flag, "w").close()
    sys.exit(1)
if env("PRETEND_PID"):
    with open(env("PRETEND_PID"), "a") as f:
        f.write(str(os.getpid()) + "\n")
served = 0
LOG = threading.Lock()  # (requests come side by side, and Windows loses lines that are appended at the same time)


def seen():
    try:
        with open(env("PRETEND_LOG"), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except OSError:
        return []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send(200, {"status": "ok"})

    def do_POST(self):
        global served
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body["messages"]
        system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
        user = next(p["text"] for p in msgs[-1]["content"] if p["type"] == "text")
        pid = (re.search(r"ID=(\S+)", user) or [None, "?"])[1]
        before = seen()
        mine = [r for r in before if r["id"] == pid]
        served += 1
        with LOG, open(env("PRETEND_LOG"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": pid, "system": system, "user": user, "temperature": body.get("temperature"),
                                "max_tokens": body.get("max_tokens"), "thinking": "chat_template_kwargs" in body}) + "\n")
        if (env("PRETEND_DIE_AT") and len(before) + 1 == int(env("PRETEND_DIE_AT"))) or (
                env("PRETEND_DIE_FIRST") and served == 1):
            os._exit(1)
        if pid in ids("PRETEND_HANG"):
            time.sleep(120)
        if env("PRETEND_DELAY"):
            time.sleep(float(env("PRETEND_DELAY")))
        if pid in ids("PRETEND_FAIL"):
            return self._send(400, {"error": "the pretend model does not like this picture"})
        text = user + "."
        if pid in ids("PRETEND_ALWAYS_BAD") or (pid in ids("PRETEND_BAD") and not mine):
            text = "I'm sorry, I can't describe this picture."
        cut = pid in ids("PRETEND_CUT")
        self._send(200, {"choices": [{"message": {"content": text}, "finish_reason": "length" if cut else "stop"}]})


ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
