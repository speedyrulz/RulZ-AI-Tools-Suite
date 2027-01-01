"""The engine's side of docs/engine-protocol.md: one JSON object per line in, one per line out."""
import json
import os
import queue
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from . import media, skin
from .errors import Busy, Stopped, UserError, sentence
from .job import Job

PROTOCOL = 1
WAIT = "A render is running. Wait until it is finished, or press Stop."


class Service:
    """Looking at videos happens on side threads; what takes long has its own, so that opening a file never waits for it.
    Everything that touches WanGP happens on the main thread, one thing after the other: that is where its modules expect to be
    loaded."""

    def __init__(self, work, wangp, out, lines):
        self.work, self.wangp, self.out, self.lines = work, wangp, out, lines
        self.out_lock = threading.Lock()
        self.heavy = queue.Queue()
        self.side, self.pictures, self.long = (ThreadPoolExecutor(size, thread_name_prefix=name) for name, size in (("open", 2), ("thumbs", 1), ("look", 2)))
        self.faces = ThreadPoolExecutor(1, thread_name_prefix="skin")
        self.following = ThreadPoolExecutor(1, thread_name_prefix="follow")
        self.looks = []  # the long looks at a video that are not answered yet, for `forget`
        self.job = None
        wangp.on_change = self.tell_engine
        self.quick = {"open": (self.side, lambda c: self.work.describe(self.text(c, "path"))), "usage": (self.side, lambda c: {"bytes": self.work.usage()}),
                      "thumbs": (self.pictures, lambda c: {"files": self.work.thumbs(self.text(c, "path"), self.numbers(c, "frames"), self.number(c, "width"))}),
                      "cuts": (self.long, self.cuts), "preview": (self.long, self.preview), "skin": (self.faces, self.skin),
                      "follow": (self.following, self.follow),
                      # Beside a long follow. The skin's thread does not wait for anything long.
                      "faces": (self.faces, lambda c: {"faces": self.work.faces(self.text(c, "path"), int(self.number(c, "frame")))})}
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

    def looking(self, command, look):
        """One long look at a video, which `forget` can end."""
        def check():
            if command.get("forgotten"):
                raise Stopped()
        try:
            check()
            return look(os.path.abspath(self.text(command, "path")), check)
        finally:
            self.looks.remove(command)

    def cuts(self, command):
        cuts, clip = self.looking(command, self.work.cuts)
        return {"cuts": cuts, **media.clock_facts(clip)}

    def preview(self, command):
        return {"file": self.looking(command, self.work.preview)}

    def skin(self, command):
        start, end = (max(int(number), 0) for number in self.numbers(command, "shot")[:2])
        face = command.get("face")
        if face is not None:
            face = [float(number) for number in self.numbers(command, "face")[:2]]
        return self.work.skin(self.text(command, "path"), max(int(self.number(command, "frame")), 0), (start, max(end, start + 1)),
                              skin.read(command.get("skin")), self.number(command, "width"), face)

    def follow(self, command):
        start, end = (max(int(number), 0) for number in self.numbers(command, "shot")[:2])
        frame, size = int(self.number(command, "frame")), min(max(float(self.number(command, "size")), 0.01), 1)
        centre = [float(number) for number in self.numbers(command, "centre")[:2]]
        if not start <= frame < end or len(centre) < 2:
            raise UserError("This frame is not in the shot.")
        told = [0.0]

        def say(share):
            if time.monotonic() - told[0] >= 0.2:
                told[0] = time.monotonic()
                self.say({"event": "follow", "share": round(min(share, 1), 3)})
        return self.looking(command, lambda path, check: self.work.follow(path, (start, end), frame, centre, size, say, check))

    def forget(self, command):
        for look in [*self.looks]:
            if look.get("path") == command.get("path") and command.get("only") in (None, look.get("cmd")):
                look["forgotten"] = True

    def models(self, command):
        self.wangp.load()
        missing, *others = self.wangp.missing_models()
        named = [None if some is None else [{"name": name, "bytes": size} for name, size in some] for some in (missing, *others)]
        return {"state": "ready" if not missing else "partial" if len(missing) <= 2 else "missing", "missing": named[0], "hdr": named[1],
                "taomate": named[2]}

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
            threads, function = self.quick[name]
            if name in ("cuts", "preview", "follow"):
                self.looks.append(command)
            threads.submit(self.answer, number, function, command)
        elif name in self.slow:
            if self.running():
                self.say({"id": number, "ok": False, "error": {"kind": "busy", "message": WAIT}})
            else:
                self.heavy.put(lambda: self.answer(number, self.slow[name], command))
        elif name in ("start", "stop", "forget"):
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
