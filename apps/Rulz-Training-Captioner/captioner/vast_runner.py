"""Caption runner, uploaded to the vast.ai instance with the images (stdlib only).

Reads manifest.json and images/<id>.jpg from its folder, sends each image to the local llama-server with the
request body backend.request_caption sends, and appends one JSON line per image to results.jsonl
({"id", "content", "finish_reason", "error"}, flushed and fsynced). Ids already in results.jsonl are skipped, so a
restart carries on. progress.json holds {done, failed, total, state, message}; at the end `status` says done or
failed (and `message` why).
"""
import base64
import http.client
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

W = os.environ.get("CAP_DIR") or os.path.dirname(os.path.abspath(__file__))
URL = "http://127.0.0.1:%s" % os.environ.get("CAP_PORT", "18471")  # vast.PORT
MAX_ATTEMPTS = 4          # as backend.MAX_ATTEMPTS
RETRY_STATUSES = {408, 429}
READ_TIMEOUT = 900
HEALTH_WAIT_S = 3600
OUT_OF_TOKENS = "OUT_OF_TOKENS"  # the PC shows backend.OUT_OF_TOKENS for it
OFFLOAD = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
BUFFER = re.compile(r"\b(CPU|CPU_Mapped|CUDA\d+)\s+model buffer size\s*=\s*([\d.]+)\s*MiB")
CPU_MAX_MIB = 3072  # the token embeddings stay in host memory even with every layer on the GPU (about 1 GB here)
# llama-server is on this machine: never through a proxy (as backend.local_session ignores proxy settings)
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


class HTTPStatusError(RuntimeError):
    def __init__(self, status, text, retry_after=None):
        super().__init__("HTTP %s: %s" % (status, text))
        self.status = status
        self.retry_after = retry_after


class ServerDown(RuntimeError):
    """llama-server refused the connection on every attempt."""


def build_body(image_b64, system, user, s, model="default"):
    """The JSON body backend.request_caption posts for the same settings."""
    msgs = []
    if system.strip():
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": [
        {"type": "text", "text": user or "Describe this image."},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
    ]})
    body = {"model": model, "messages": msgs, "temperature": float(s["temperature"]), "stream": False}
    budget = int(s["thinking_budget"])
    if s["disable_thinking"]:
        body["max_tokens"] = int(s["max_tokens"])
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif budget >= 0:
        body["max_tokens"] = int(s["max_tokens"]) + budget
    return body


def offload_problem(log_text):
    """None when llama-server's log says every layer is on the GPU, else why the run must not go on (a layer on
    the CPU makes it many times slower: that is a failed run, not a slow one)."""
    found = OFFLOAD.findall(log_text or "")
    if not found:
        # quote what the log does say about loading, so the next failure explains itself
        hints = [ln.strip() for ln in (log_text or "").splitlines()
                 if any(w in ln.lower() for w in ("offload", "buffer size", "error", "fail", "fit"))][-6:]
        return ("llama-server's log does not say that all layers are on the GPU (no 'offloaded N/N layers' "
                "line). Log: " + (" | ".join(hints) or (log_text or "").strip()[-400:] or "empty"))[:1200]
    bad = [(a, b) for a, b in found if a != b]
    if bad:
        return "Only %s of %s layers fit on the GPU(s); the rest would run on the CPU." % bad[-1]
    cpu = sum(float(n) for kind, n in BUFFER.findall(log_text) if kind.startswith("CPU"))
    gpu = sum(float(n) for kind, n in BUFFER.findall(log_text) if kind.startswith("CUDA"))
    if cpu > max(CPU_MAX_MIB, 0.1 * gpu):
        return "%.0f MiB of the model is in CPU memory (%.0f MiB on the GPUs): part of it would run on the CPU." % (
            cpu, gpu)
    return None


def retry_delay(attempt, retry_after=None):
    try:
        if retry_after is not None:
            return max(0.0, min(30.0, float(retry_after)))
    except (TypeError, ValueError):
        pass
    return float(min(30, 2 ** (attempt - 1)))


def is_retryable(exc):
    """As backend.is_retryable: connection problems, 408/429 and 5xx; not a reply that took the whole timeout."""
    if isinstance(exc, HTTPStatusError):
        return exc.status in RETRY_STATUSES or 500 <= exc.status <= 599
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return False
    if isinstance(exc, urllib.error.URLError):
        return not isinstance(exc.reason, (socket.timeout, TimeoutError))
    return isinstance(exc, (ConnectionError, OSError, http.client.HTTPException))


def post(body, opener=OPEN):
    """(content, finish_reason) of one request."""
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 method="POST", headers={"Content-Type": "application/json"})
    try:
        with opener(req, timeout=READ_TIMEOUT) as r:
            reply = json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        raise HTTPStatusError(e.code, e.read()[:300].decode("utf-8", "replace"), e.headers.get("Retry-After")) from None
    choice = reply["choices"][0]
    return choice["message"].get("content") or "", choice.get("finish_reason")


def caption(body, opener=OPEN, wait=time.sleep):
    """post() retried like backend.request_with_retry. Returns a result dict (without the id)."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            content, finish = post(body, opener)
            if not content.strip() and finish == "length":
                return {"content": "", "finish_reason": finish, "error": OUT_OF_TOKENS}
            return {"content": content, "finish_reason": finish, "error": None}
        except Exception as e:  # noqa: BLE001
            if not is_retryable(e):
                return {"content": "", "finish_reason": None, "error": str(e)[:500]}
            if attempt == MAX_ATTEMPTS:
                if isinstance(e, (urllib.error.URLError, ConnectionError, http.client.HTTPException)) \
                        and not isinstance(e, HTTPStatusError):
                    raise ServerDown(str(e)) from e
                return {"content": "", "finish_reason": None,
                        "error": "%s (gave up after %d attempts)" % (e, MAX_ATTEMPTS)}
            wait(retry_delay(attempt, getattr(e, "retry_after", None)))


def done_ids(path):
    """Ids with a complete line in results.jsonl. A cut-off last line (a crash mid-write) is cut away."""
    ids = set()
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return ids
    end = data.rfind(b"\n") + 1
    if end < len(data):
        with open(path, "r+b") as f:
            f.truncate(end)
    for line in data[:end].splitlines():
        try:
            ids.add(str(json.loads(line)["id"]))
        except (ValueError, KeyError, TypeError):
            pass
    return ids


def read_text(name, tail=None):
    try:
        with open(os.path.join(W, name), "rb") as f:
            data = f.read()
    except OSError:
        return ""
    return data[-tail:].decode("utf-8", "replace") if tail else data.decode("utf-8", "replace")


def write_atomic(name, text):
    tmp = os.path.join(W, name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, os.path.join(W, name))


def set_status(state, message=""):
    write_atomic("message", message + "\n")
    write_atomic("status", state + "\n")


def server_alive():
    try:
        pid = int(read_text("server.pid").strip())
        with open("/proc/%d/status" % pid) as f:
            return "\nState:\tZ" not in f.read()
    except (OSError, ValueError):
        return False


def wait_health(opener=OPEN, clock=time.time, sleep=time.sleep):
    """None when llama-server answers /health, else why it never will."""
    end = clock() + HEALTH_WAIT_S
    while clock() < end:
        try:
            with opener(URL + "/health", timeout=5) as r:
                if r.status == 200:
                    return None
        except Exception:  # noqa: BLE001
            pass
        if not server_alive():
            return "llama-server stopped while loading the model: " + read_text("server.log", 1500).strip()[-600:]
        sleep(5)
    return "llama-server did not finish loading the model within an hour."


class Runner:
    def __init__(self, manifest, opener=OPEN, wait=time.sleep):
        self.m = manifest
        self.opener, self.wait = opener, wait
        self.lock = threading.Lock()
        self.results = os.path.join(W, "results.jsonl")
        self.down = None
        self.total = len(manifest["ids"])
        self.done = self.failed = 0

    def progress(self, state, message=""):
        write_atomic("progress.json", json.dumps({"done": self.done, "failed": self.failed, "total": self.total,
                                                  "state": state, "message": message}))

    def record(self, rec):
        line = json.dumps(rec, ensure_ascii=True) + "\n"
        with self.lock:
            with open(self.results, "a", encoding="ascii") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            self.done += 1
            self.failed += bool(rec["error"])
            self.progress("running")

    def one(self, ident):
        if self.down:
            return
        try:
            with open(os.path.join(W, "images", ident + ".jpg"), "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
        except OSError as e:
            return self.record({"id": ident, "content": "", "finish_reason": None, "error": "image missing: %s" % e})
        system, user = self.m.get("prompts", {}).get(ident) or (self.m["system"], self.m["user"])
        body = build_body(b64, system, user, self.m["settings"])
        try:
            res = caption(body, self.opener, self.wait)
        except ServerDown as e:
            if not server_alive():
                self.down = "llama-server stopped: " + read_text("server.log", 1500).strip()[-600:]
                return
            res = {"content": "", "finish_reason": None, "error": str(e)[:500]}
        res["id"] = ident
        self.record(res)

    def run(self, slots):
        have = done_ids(self.results)
        self.done = len(have & set(self.m["ids"]))
        todo = [i for i in self.m["ids"] if i not in have]
        self.progress("running")
        with ThreadPoolExecutor(max_workers=max(1, int(slots))) as ex:
            list(ex.map(self.one, todo))
        return self.down


def main():
    with open(os.path.join(W, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    runner = Runner(manifest)
    runner.progress("loading", "Waiting for the model to load")
    problem = wait_health() or offload_problem(read_text("server.log"))
    if problem:
        runner.progress("failed", problem)
        set_status("failed", problem)
        return 1
    down = runner.run(manifest.get("slots", 1))
    if down:
        runner.progress("failed", down)
        set_status("failed", down)
        return 1
    runner.progress("done")
    set_status("done", "%d captioned, %d failed" % (runner.done - runner.failed, runner.failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
