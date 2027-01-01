"""The protocol, over a real process's input and output (docs/engine-protocol.md)."""
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from upscaler import media
from upscaler.errors import Stopped
from upscaler.protocol import Service

HERE = Path(__file__).resolve().parent


class Engine:
    def __init__(self, tmp_path, program="stand_in.py", args=()):
        self.log = open(tmp_path / "engine.log", "wb")
        self.process = subprocess.Popen([sys.executable, "-I", "-B", "-u", "-X", "utf8", str(HERE / program), "--work", str(tmp_path / "wörk"), *args],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.lines, self.events, self.answers, self.number = queue.Queue(), [], {}, 0
        threading.Thread(target=self._read, daemon=True).start()
        self.hello = self.lines.get(timeout=60)

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(json.loads(line))  # anything else on this line is a failure
        self.lines.put(None)

    def send(self, cmd, **facts):
        self.number += 1
        self.process.stdin.write((json.dumps({"id": self.number, "cmd": cmd, **facts}, ensure_ascii=False) + "\n").encode())
        self.process.stdin.flush()
        return self.number

    def until(self, found):
        while True:
            line = self.lines.get(timeout=60)
            assert line is not None, "the engine ended"
            if "id" in line and "ok" in line:
                self.answers[line["id"]] = line
            else:
                self.events.append(line)
            if found(line):
                return line

    def ask(self, cmd, **facts):
        number = self.send(cmd, **facts)
        return self.answers.get(number) or self.until(lambda line: line.get("id") == number and "ok" in line)

    def result(self, cmd, **facts):
        answer = self.ask(cmd, **facts)
        assert answer["ok"], answer
        return answer["result"]

    def close(self):
        self.process.stdin.close()
        code = self.process.wait(20)
        self.log.close()
        return code


@pytest.fixture
def engine(tmp_path):
    started = []

    def start(*args, program="stand_in.py"):
        started.append(Engine(tmp_path, program, args))
        return started[-1]
    yield start
    for one in started:
        if one.process.poll() is None:
            one.process.kill()
            one.process.wait()
        one.log.close()


def ended(line):
    return line.get("event") == "job" and line["job"]["state"] in ("done", "stopped", "error")


def test_looking_at_a_video(engine, video):
    one = engine()
    assert one.hello["event"] == "hello" and one.hello["protocol"] == 1 and one.hello["pid"] > 0
    path = video((30, 30), name="Zoë.mp4")
    assert one.result("open", path=path)["name"] == "Zoë.mp4"
    assert one.result("cuts", path=path) == {"cuts": [0, 30], "frames": 60, "fps": 24.0, "start": 0.0, "seconds": 2.5}
    files = one.result("thumbs", path=path, frames=[0, 500], width=80)["files"]
    assert os.path.isfile(files[0]) and files[1] is None
    assert os.path.isfile(one.result("preview", path=path)["file"])
    assert one.result("usage")["bytes"] > 0 and one.result("clear")["bytes"] > 0 and one.result("usage") == {"bytes": 0}
    assert one.close() == 0


def test_what_was_measured_wins_over_the_notes_in_the_file(video, work):
    path = video((30, 30))
    told = work.describe(path)
    assert (told["frames"], told["seconds"], told["counted"]) == (60, 2.5, False)
    found = {"cuts": [0, 30], "frames": 48, "fps": 12.0, "start": 0.5, "steady": True, "interlaced": False}
    work._cuts_file.write_text(json.dumps({told["stamp"]: found}), encoding="utf-8")
    assert work.describe(path) == {**told, "frames": 48, "fps": 12.0, "start": 0.5, "seconds": 4.0, "counted": True}
    work._cuts_file.write_text(json.dumps({told["stamp"]: {"cuts": [0, 30], "frames": 48}}), encoding="utf-8")  # of an earlier version
    assert work.describe(path) == told


def test_a_file_opens_while_long_looks_run_and_these_end_when_nobody_waits():
    said = queue.Queue()

    def look(path, check):
        while True:
            check()
            time.sleep(0.01)
    service = Service(SimpleNamespace(cuts=look, preview=look, describe=lambda path: {"path": path}), SimpleNamespace(), None, None)
    service.say = said.put
    for number, cmd in enumerate(("cuts", "preview", "cuts")):  # two run, the third waits for one of them
        service.handle(json.dumps({"id": number, "cmd": cmd, "path": "/long.mkv"}))
    service.handle('{"id": 7, "cmd": "open", "path": "/short.mp4"}')
    assert said.get(timeout=20) == {"id": 7, "ok": True, "result": {"path": "/short.mp4"}}
    service.handle('{"id": 8, "cmd": "forget", "path": "/other.mkv"}')
    service.handle('{"id": 9, "cmd": "forget", "path": "/long.mkv"}')
    answers = {line["id"]: line["ok"] for line in (said.get(timeout=20) for _ in range(5))}
    assert answers == {8: True, 9: True, 0: False, 1: False, 2: False} and not service.looks


def test_following_tells_how_far_it_is_and_ends_by_itself_when_it_is_cancelled():
    said = queue.Queue()

    def look(path, check):
        while True:
            check()
            time.sleep(0.01)

    def follow(path, shot, frame, centre, size, say, check):
        say(0.5)
        say(0.6)  # too soon after the other one
        if size == 1:
            look(path, check)
        return {"asked": [shot, frame, centre, size]}
    service = Service(SimpleNamespace(cuts=look, follow=follow), SimpleNamespace(), None, None)
    service.say = said.put
    wish = {"cmd": "follow", "path": "/long.mkv", "shot": [0, 50], "frame": 7, "centre": [10, 20]}
    service.handle(json.dumps({**wish, "id": 1, "size": 0.25}))
    assert said.get(timeout=20) == {"event": "follow", "share": 0.5}
    assert said.get(timeout=20) == {"id": 1, "ok": True, "result": {"asked": [(0, 50), 7, [10.0, 20.0], 0.25]}}
    service.handle('{"id": 2, "cmd": "cuts", "path": "/long.mkv"}')
    service.handle(json.dumps({**wish, "id": 3, "size": 1}))
    assert said.get(timeout=20) == {"event": "follow", "share": 0.5}
    service.handle('{"id": 4, "cmd": "forget", "path": "/long.mkv", "only": "follow"}')
    answers = {line["id"]: line["ok"] for line in (said.get(timeout=20) for _ in range(2))}
    assert answers == {4: True, 3: False} and [look["id"] for look in service.looks] == [2], "the cuts were ended too"
    service.handle('{"id": 5, "cmd": "forget", "path": "/long.mkv"}')
    assert {said.get(timeout=20)["id"] for _ in range(2)} == {5, 2}
    for number, wrong in enumerate(({"frame": 50}, {"frame": -1}, {"centre": [1]}, {"size": None}), 10):
        service.handle(json.dumps({"size": 0.2, **wish, **wrong, "id": number}))
        line = said.get(timeout=20)
        assert line["id"] == number and not line["ok"] and line["error"]["kind"] == "user"


def test_looking_for_faces_does_not_wait_for_a_long_follow():
    said, go_on = queue.Queue(), threading.Event()
    service = Service(SimpleNamespace(follow=lambda *_: go_on.wait(20), faces=lambda path, frame: [{"x": frame, "y": 2, "size": 3}]), SimpleNamespace(), None, None)
    service.say = said.put
    service.handle('{"id": 1, "cmd": "follow", "path": "/long.mkv", "shot": [0, 50], "frame": 7, "centre": [10, 20], "size": 0.2}')
    service.handle('{"id": 2, "cmd": "faces", "path": "/long.mkv", "frame": 7}')
    assert said.get(timeout=20) == {"id": 2, "ok": True, "result": {"faces": [{"x": 7, "y": 2, "size": 3}]}}
    service.handle('{"id": 3, "cmd": "faces", "path": "/long.mkv"}')
    assert said.get(timeout=20)["error"] == {"kind": "user", "message": "The command has no frame."}
    go_on.set()
    assert said.get(timeout=20)["id"] == 1


def test_ffmpeg_ends_when_it_is_told_to():
    endless = ["-re", "-f", "lavfi", "-i", "testsrc=duration=60", "-f", "null", "-"]
    began = time.monotonic()

    def check():
        raise Stopped()
    with pytest.raises(Stopped):
        media.run(endless, check)
    ends = []
    one = threading.Thread(target=lambda: ends.append(media.run(endless)[0]))
    one.start()
    while not media._running:
        time.sleep(0.01)
    media.end_all()  # the app is closing
    one.join(20)
    assert ends == [False] and not media._running and time.monotonic() - began < 20


def test_what_goes_wrong_has_a_kind(engine, tmp_path):
    one = engine()
    gone = one.ask("open", path=str(tmp_path / "gone.mp4"))
    assert gone["error"] == {"kind": "user", "message": "gone.mp4 is not there any more."}
    assert one.ask("open")["error"]["kind"] == "user"
    assert one.ask("dance")["error"]["kind"] == "bug"
    one.process.stdin.write(b"not json\n[]\n")
    assert one.result("usage") == {"bytes": 0}


def test_a_render(engine, video, tmp_path):
    one = engine("--step", "0.1")
    path = video()
    job = {"source": path, "mode": "upscale", "speed": "fast", "size": "fullhd", "how": "one", "cuts": [0], "skipped": [],
           "output": str(tmp_path / "out"), "boxes": []}
    assert one.result("stop") == {"stopping": False}
    number = one.result("start", job=job)["job"]
    for busy in ("release", "clear", "models"):
        assert one.ask(busy)["error"]["kind"] == "busy"
    assert one.ask("start", job=job)["error"]["kind"] == "busy"
    assert one.result("open", path=path)["frames"] == 30  # looking goes on beside it
    end = one.until(ended)["job"]
    assert end["id"] == number and end["state"] == "done" and os.path.isfile(end["result"]["files"][0])
    assert {"event": "engine", "loaded": True, "held": True} in one.events
    assert one.result("release") == {"held": False}
    models = one.result("models")
    assert models["state"] == "partial" and models["hdr"] == [{"name": "hdr.safetensors", "bytes": 1_310_000_000}]
    assert models["taomate"] == [{"name": "taomate.safetensors", "bytes": 1_900_000_000}]
    assert "printed by a library" in (tmp_path / "engine.log").read_text(encoding="utf-8")


def test_stopping_a_render(engine, video, tmp_path):
    one = engine("--step", "1")
    job = {"source": video(), "mode": "upscale", "speed": "full", "size": "fullhd", "how": "one", "cuts": [0], "skipped": [],
           "output": str(tmp_path / "out"), "boxes": []}
    one.result("start", job=job)
    one.until(lambda line: line.get("event") == "job" and "Loading" in line["job"]["detail"])
    assert one.result("stop") == {"stopping": True}
    assert one.until(ended)["job"]["state"] == "stopped"


def test_it_ends_with_the_app(engine, video, tmp_path):
    """Also in the middle of a render."""
    one = engine("--step", "5")
    job = {"source": video(), "mode": "upscale", "speed": "full", "size": "fullhd", "how": "one", "cuts": [0], "skipped": [],
           "output": str(tmp_path / "out"), "boxes": []}
    one.result("start", job=job)
    one.until(lambda line: line.get("event") == "job" and "Loading" in line["job"]["detail"])
    began = time.monotonic()
    assert one.close() == 0 and time.monotonic() - began < 4


def test_without_wangp_it_says_so(engine):
    one = engine(program="../service.py")
    answer = one.ask("warm")
    assert answer["error"] == {"kind": "user", "message": "The engine is not set up yet. Set it up on the Engine page."}


def test_wrong_arguments():
    done = subprocess.run([sys.executable, "-I", "-B", str(HERE.parent / "service.py"), "--nonsense"], capture_output=True)
    assert done.returncode == 3 and done.stdout == b""
