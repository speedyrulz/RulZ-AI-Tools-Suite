"""The engine's side of docs/engine-protocol.md: one JSON object per line in, one per line out."""
import json
import os
import queue
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

from . import media
from .errors import Busy, Stopped, UserError, sentence
from .job import Job

PROTOCOL = 1
WAIT = "A render is running. Wait until it is finished, or press Stop."


class Service:
    """Looking at videos happens on two side threads. Everything that touches WanGP happens on the main thread, one thing
    after the other: that is where its modules expect to be loaded."""

    def __init__(self, work, wangp, out, lines):
        self.work, self.wangp, self.out, self.lines = work, wangp, out, lines
        self.out_lock = threading.Lock()
        self.heavy = queue.Queue()
        self.side = ThreadPoolExecutor(2, thread_name_prefix="look")
        self.job = None
        wangp.on_change = self.tell_engine
        self.quick = {"open": lambda c: self.work.describe(self.text(c, "path")), "cuts": self.cuts, "preview": self.preview,
                      "thumbs": lambda c: {"files": self.work.thumbs(self.text(c, "path"), self.numbers(c, "frames"), self.number(c, "width"))},
                      "usage": lambda c: {"bytes": self.work.usage()}}
        self.slow = {"warm": lambda c: {"version": self.wangp.load()}, "models": self.models, "release": lambda c: {"held": self.wangp.release()},
                     "clear": lambda c: {"bytes": self.work.clear()}}

    # ---- lines ----

    def say(self, line):
        data = (json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8", "replace")
        with self.out_lock:
            try:
                self.out.write(data)
                self.out.flush()
            except (OSError, ValueError):
                pass  # the app is gone; the reader ends the process

    def tell_engine(self):
        self.say({"event": "engine", "loaded": self.wangp.loaded, "held": self.wangp.held})

    def answer(self, number, function, command):
        try:
            result = function(command)
            self.say({"id": number, "ok": True, "result": result if result is not None else {}})
        except Stopped:
            self.say({"id": number, "ok": False, "error": {"kind": "user", "message": "Stopped."}})
        except UserError as error:
            self.say({"id": number, "ok": False, "error": {"kind": error.kind, "message": str(error)}})
        except Exception as error:
            traceback.print_exc()
            known = sentence(error)
            self.say({"id": number, "ok": False, "error": {"kind": "user" if known else "bug",
                                                           "message": known or "Something went wrong in the engine. The log on the Engine page has the details."}})

    # ---- fields ----

    @staticmethod
    def text(command, key):
        value = command.get(key)
        if not isinstance(value, str) or not value:
            raise UserError(f"The command has no {key}.")
        return value

    @staticmethod
    def number(command, key):
        value = command.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise UserError(f"The command has no {key}.")
        return value

    @staticmethod
    def numbers(command, key):
        value = command.get(key)
        if not isinstance(value, list) or any(not isinstance(item, (int, float)) for item in value):
            raise UserError(f"The command has no {key}.")
        return value

    # ---- commands ----

    def cuts(self, command):
        cuts, frames = self.work.cuts(os.path.abspath(self.text(command, "path")))
        return {"cuts": cuts, "frames": frames}

    def preview(self, command):
        return {"file": self.work.preview(self.text(command, "path"))}

    def models(self, command):
        self.wangp.load()
        missing = self.wangp.missing_models()
        return {"state": "ready" if not missing else "partial" if len(missing) <= 2 else "missing",
                "missing": [{"name": name, "bytes": size} for name, size in missing]}

    def running(self):
        return self.job is not None and not self.job.over.is_set()

    def start(self, command):
        if self.running():
            raise Busy(WAIT)
        self.job = Job(command.get("job"), self.work, self.wangp, lambda view: self.say({"event": "job", "job": view}))
        self.job.progress.change(now=True)
        self.heavy.put(self.job.run)
        return {"job": self.job.id}

    def stop(self, command):
        return {"stopping": bool(self.running() and self.job.stop())}

    def handle(self, line):
        """Runs on the reading thread, so it only hands things on."""
        try:
            command = json.loads(line)
            number, name = command["id"], command["cmd"]
        except (ValueError, KeyError, TypeError):
            print(f"[engine] not a command: {line[:200]!r}")
            return
        if name in self.quick:
            self.side.submit(self.answer, number, self.quick[name], command)
        elif name in self.slow:
            if self.running():
                self.say({"id": number, "ok": False, "error": {"kind": "busy", "message": WAIT}})
            else:
                self.heavy.put(lambda: self.answer(number, self.slow[name], command))
        elif name in ("start", "stop"):
            self.answer(number, getattr(self, name), command)
        else:
            self.say({"id": number, "ok": False, "error": {"kind": "bug", "message": f"The engine does not know the command {name}. Restart the app."}})

    def read(self):
        """Until the app closes the line: then nothing is left running."""
        try:
            for line in self.lines:
                if line.strip():
                    self.handle(line)
        except (OSError, ValueError):
            pass
        media.end_all()
        sys.stderr.flush()
        os._exit(0)

    def serve(self):
        self.say({"event": "hello", "protocol": PROTOCOL, "pid": os.getpid(), "python": sys.version.split()[0]})
        threading.Thread(target=self.read, name="commands", daemon=True).start()
        while True:
            self.heavy.get()()
