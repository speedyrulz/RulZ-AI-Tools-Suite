"""The protocol, over a real process's input and output (docs/engine-protocol.md)."""
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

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
    assert one.result("cuts", path=path) == {"cuts": [0, 30], "frames": 60}
    files = one.result("thumbs", path=path, frames=[0, 500], width=80)["files"]
    assert os.path.isfile(files[0]) and files[1] is None
    assert os.path.isfile(one.result("preview", path=path)["file"])
    assert one.result("usage")["bytes"] > 0 and one.result("clear")["bytes"] > 0 and one.result("usage") == {"bytes": 0}
    assert one.close() == 0


def test_the_counted_frames_win_over_the_note_in_the_file(video, work):
    path = video((30, 30))
    told = work.describe(path)
    assert (told["frames"], told["seconds"]) == (60, 2.5)
    work._cuts_file.write_text(json.dumps({told["stamp"]: {"cuts": [0, 30], "frames": 48}}), encoding="utf-8")
    assert work.describe(path) == {**told, "frames": 48, "seconds": 2.0}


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
    assert one.result("models")["state"] == "partial"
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
