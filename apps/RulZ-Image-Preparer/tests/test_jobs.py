"""The workflow command of the app (rulz/jobs.py), run as a real program: `python -m rulz.jobs ...` on a handful of small
pictures, with a pretend SAM (tests/pretend: a pure red area is "what the words describe") that the program gets
through PYTHONPATH and an environment variable, never through a switch in the app. Every program lives in a
temporary folder with its own LOCALAPPDATA. No GPU, no network, no window (QT_QPA_PLATFORM=offscreen).
The files it makes must be those of the window's own code (rulz/batch.py)."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import cv2
import numpy as np

from rulz import batch, imageio
from rulz import rulz_job as rj
from rulz.config import APP_VERSION
from rulz.crop import CropSettings

APP = Path(__file__).resolve().parent.parent
PRETEND = Path(__file__).resolve().parent / "pretend"
sys.path.insert(0, str(PRETEND))
import pretend_sam  # noqa: E402

GPU = "GPU-5f0c1a2b-0000-0000-0000-000000000000"
LIGHT = {"color": 20, "jpeg": 20, "detail": 0}
STRONG = {"color": 50, "jpeg": 50, "detail": 25}
WORDS = "red square"


def _picture(seed: int, red: bool = True, h: int = 96, w: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = np.linspace(40, 200, w, dtype=np.uint8)  # blue ramp: never red
    img[..., 1] = rng.integers(60, 140, (h, w), dtype=np.uint8)
    img[..., 2] = rng.integers(0, 90, (h, w), dtype=np.uint8)
    if red:
        y, x = 20 + seed * 7 % 30, 30 + seed * 11 % 40
        img[y:y + 28, x:x + 28] = (0, 0, 255)
    return img


def _encoded(ext: str, img: np.ndarray) -> bytes:
    return cv2.imencode(ext, img)[1].tobytes()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_source(root: Path, name="1-collect", pictures=None) -> tuple[Path, dict[str, str]]:
    """The --out folder of an earlier step: `pictures` is [(id, file name, bytes)], plus one picture that step left
    out itself. Answers (folder, id -> file name)."""
    folder = root / name
    folder.mkdir(parents=True)
    if pictures is None:
        pictures = [("0001", "0001.jpg", _encoded(".jpg", _picture(1))),
                    ("0002", "0002.png", _encoded(".png", _picture(2))),
                    ("0003", "0003.jpg", _encoded(".jpg", _picture(3, red=False))),
                    ("0004", "0004.WEBP", _encoded(".webp", _picture(4))),
                    ("0005", "0005.jpg", b"\xff\xd8\xff this is not a picture " * 30),
                    ("0006", "0006.jpg", _encoded(".jpg", _picture(6))),
                    ("0008", "0008.png", _encoded(".png", _picture(8, red=False))),
                    ("0009", "0009.jpg", _encoded(".jpg", _picture(9)))]
    items = []
    for pid, file, data in pictures:
        (folder / file).write_bytes(data)
        items.append({"id": pid, "state": "done", "file": file, "sha256": _sha(data), "from": None})
    if "0007" not in {i["id"] for i in items}:
        items.append({"id": "0007", "state": "left-out", "from": None, "reason": "No person was found in it."})
    items.sort(key=lambda i: i["id"])
    (folder / "result.json").write_text(json.dumps({"contract": 1, "kind": "crawl", "version": "1.0.0", "items": items,
                                                    "summary": {}}), encoding="utf-8")
    return folder, {pid: file for pid, file, _ in pictures}


def make_request(folder, words=WORDS, not_found="leave-out", clean_up="light", leave_out=(), captions=None,
                 gpu="default", settings=None) -> dict:
    return {"contract": 1, "kind": "prepare", "workflow": "test_flow",
            "input": folder if folder == "later" else {"folder": str(folder), "leaveOut": list(leave_out),
                                                         "captions": captions or {}},
            "where": {"place": "this-pc", "gpu": (GPU if words else None) if gpu == "default" else gpu},
            "settings": settings or {"cropAround": words, "notFound": not_found, "cleanUp": clean_up}}


class Command:
    """One real `python -m rulz.jobs ...` program; reads its lines on a thread."""
    all: list = []

    def __init__(self, root: Path, verb: str, request: dict, out: Path | None = None, watch=True, state="ready",
                 delay=0.0, tag="cmd", local: Path | None = None):
        self.root, self.out = root, out
        self.request_file = root / f"{tag}-request.json"
        self.request_file.write_text(json.dumps(request), encoding="utf-8")
        self.log = root / f"{tag}-sam.log"
        self.err = root / f"{tag}-err.txt"
        self.local = local or (root / "localappdata")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(PRETEND), str(APP)]), "PYTHONUTF8": "1",
               "RULZ_BACKGROUND": "1", "QT_QPA_PLATFORM": "offscreen", "LOCALAPPDATA": str(self.local),
               "PRETEND_SAM_LOG": str(self.log), "PRETEND_SAM_STATE": state, "PRETEND_SAM_DELAY": str(delay)}
        args = [sys.executable, "-m", "rulz.jobs", verb, "--kind", "prepare"]
        if verb != "options":
            args += ["--request", str(self.request_file)]
        if verb == "run":
            args += ["--out", str(out)] + (["--watch-stdin"] if watch else [])
        self.started = time.monotonic()
        Command.all.append(self)
        self.proc = subprocess.Popen(args, cwd=APP, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=open(self.err, "wb"), creationflags=0x08000000)
        self.raw: list[bytes] = []
        self.events: list[dict] = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self):
        for line in self.proc.stdout:
            self.raw.append(line)
            event = rj.line_ok(line.rstrip(b"\r\n"))
            if event is not None:
                self.events.append(event)

    def wait(self, timeout=120) -> int:
        try:
            code = self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            raise AssertionError(f"the command did not end; its log:\n{self.stderr()}") from None
        self._reader.join(10)
        self.seconds = time.monotonic() - self.started
        return code

    def stderr(self) -> str:
        return self.err.read_text(encoding="utf-8", errors="replace")

    def until_searches(self, n: int, timeout=60) -> None:
        end = time.monotonic() + timeout
        while len(self.searches()) < n:
            if time.monotonic() > end or self.proc.poll() is not None:
                raise AssertionError(f"only {len(self.searches())} searches; log:\n{self.stderr()}")
            time.sleep(0.05)

    def searches(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []

    def last(self) -> dict:
        return self.events[-1]

    def of(self, event: str) -> list[dict]:
        return [e for e in self.events if e["event"] == event]


def finished(out: Path) -> dict:
    return json.loads((out / "result.json").read_text(encoding="utf-8"))


def digest(data: bytes) -> str:
    """What the pretend SAM logs for a picture: a hash of the decoded pixels."""
    return hashlib.md5(np.ascontiguousarray(imageio.decode(np.frombuffer(data, np.uint8), "x")).tobytes()).hexdigest()[:12]


def window_made(data: bytes, name: str, tmp: Path, words: str, not_found: str, clean_up) -> bytes | None:
    """What Save all / Crop all's code makes of a picture with these settings (None: left out)."""
    arr = np.frombuffer(data, np.uint8)
    dst = tmp / f"expected{Path(name).suffix.lower()}"
    dst.unlink(missing_ok=True)
    found = True
    with mock.patch("rulz.ai_mask.find", pretend_sam.find):
        if words:
            found = batch.crop_one(arr, name, dst, batch.FindSettings(words), CropSettings(), "balanced", clean_up)
            if not found and not_found == "leave-out":
                return None
        if not words or not found:
            batch.save_one(arr, name, dst, clean_up or {"color": 0, "jpeg": 0, "detail": 0}, None, "balanced")
    return dst.read_bytes()


@unittest.skipUnless(sys.platform == "win32", "a step runs on Windows only")
def _about_this_pcs_card(problem):
    """The shared part's notes about the card of the request: "not in this PC" here, "cannot be read" on a machine
    without nvidia-smi (CI). The tests below look at the app's own problems."""
    return ("set to is not in this PC" in problem["message"]
            or "graphics cards of this PC cannot be read" in problem["message"])


class Scenarios(unittest.TestCase):
    """The programs run once, side by side, in setUpClass; the tests look at what they left."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.root = Path(cls.dir.name)
        cls.src, cls.files = make_source(cls.root)
        cls.data = {pid: (cls.src / f).read_bytes() for pid, f in cls.files.items()}
        cls.slow, cls.slow_files = make_source(cls.root, "slow-source", [
            (f"{i:04d}", f"{i:04d}.jpg", _encoded(".jpg", _picture(20 + i, red=i != 4))) for i in range(1, 9)])
        cls.results: dict = {}
        jobs = {"crop": cls.crop, "keep": cls.keep, "plain": cls.plain, "stop": cls.stop_resume,
                "stdin": cls.stdin_closed, "kill": cls.killed, "nocuda": cls.no_cuda, "checks": cls.checks,
                "many": cls.nothing_left, "tiff": cls.tiff}
        with ThreadPoolExecutor(len(jobs)) as pool:
            futures = {k: pool.submit(f) for k, f in jobs.items()}
            for k, f in futures.items():
                try:
                    cls.results[k] = f.result()
                except BaseException as e:  # noqa: BLE001 - the tests that need it fail with this
                    cls.results[k] = e

    @classmethod
    def tearDownClass(cls):
        for c in Command.all:  # only programs this test started
            if c.proc.poll() is None:
                c.proc.kill()
            c.proc.wait()
            c._reader.join(5)
            for f in (c.proc.stdin, c.proc.stdout):
                try:
                    f.close()
                except OSError:
                    pass
        Command.all.clear()
        cls.dir.cleanup()

    def get(self, key):
        r = self.results[key]
        if isinstance(r, BaseException):
            raise r
        return r

    # ---- the scenarios
    @classmethod
    def crop(cls):
        out = cls.root / "crop-out"
        cmd = Command(cls.root, "run", make_request(cls.src, leave_out=["0006"], captions={"0001": "ignored"}), out,
                      tag="crop")
        return cmd, cmd.wait(), out

    @classmethod
    def keep(cls):
        out = cls.root / "keep-out"
        cmd = Command(cls.root, "run", make_request(cls.src, not_found="keep-whole", clean_up="strong"), out, tag="keep")
        return cmd, cmd.wait(), out

    @classmethod
    def plain(cls):
        out = cls.root / "plain-out"
        cmd = Command(cls.root, "run", make_request(cls.src, words="", clean_up="none"), out, state="no_torch",
                      tag="plain")
        return cmd, cmd.wait(), out

    @classmethod
    def stop_resume(cls):
        out = cls.root / "stop-out"
        req = make_request(cls.slow)
        first = Command(cls.root, "run", req, out, delay=0.5, tag="stop1")
        first.until_searches(5)
        (out / "STOP").write_bytes(b"")
        code1 = first.wait()
        left = [json.loads(x) for x in (out / "items.jsonl").read_text(encoding="utf-8").splitlines()[1:]]
        (out / "STOP").unlink()
        second = Command(cls.root, "run", req, out, tag="stop2")
        code2 = second.wait()
        return first, code1, left, second, code2, out

    @classmethod
    def stdin_closed(cls):
        out = cls.root / "stdin-out"
        cmd = Command(cls.root, "run", make_request(cls.slow), out, delay=0.5, tag="stdin")
        cmd.until_searches(2)
        cmd.proc.stdin.close()
        return cmd, cmd.wait(), out

    @classmethod
    def killed(cls):
        out = cls.root / "kill-out"
        req = make_request(cls.slow)
        first = Command(cls.root, "run", req, out, delay=0.5, tag="kill1")
        first.until_searches(5)
        first.proc.kill()
        first.wait()
        gone = rj.find_programs(str(out)) == []
        before = [json.loads(x) for x in (out / "items.jsonl").read_text(encoding="utf-8").splitlines()[1:]]
        (out / "0001.jpg.part").write_bytes(b"half")  # what a write cut off would have left
        (out / ".work").mkdir(exist_ok=True)
        (out / ".work" / "0003.jpg").write_bytes(b"half")
        second = Command(cls.root, "run", req, out, tag="kill2")
        return first, gone, before, second, second.wait(), out

    @classmethod
    def no_cuda(cls):
        out = cls.root / "nocuda-out"
        cmd = Command(cls.root, "run", make_request(cls.src), out, state="no_cuda", tag="nocuda")
        return cmd, cmd.wait(), out

    @classmethod
    def nothing_left(cls):
        out = cls.root / "many-out"
        cmd = Command(cls.root, "run", make_request(cls.src, leave_out=sorted(cls.files)), out, tag="many")
        return cmd, cmd.wait(), out

    @classmethod
    def tiff(cls):
        src, _ = make_source(cls.root, "tiff-source", [("0001", "0001.tif", _encoded(".tif", _picture(1))),
                                                       ("0002", "0002.jfif", _encoded(".jpg", _picture(2)))])
        (src / "0001.txt").write_bytes(b"a caption")
        out = cls.root / "tiff-out"
        cmd = Command(cls.root, "run", make_request(src, words="", clean_up="none"), out, state="no_torch", tag="tiff")
        return cmd, cmd.wait(), out, src

    @classmethod
    def checks(cls):
        """check and options, with the state of the folders before and after."""
        local = cls.root / "check-local"
        local.mkdir()
        before = sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in cls.src.rglob("*"))
        runs = {}
        specs = {"later": make_request("later"), "real": make_request(cls.src), "plain": make_request(cls.src, words="",
                                                                                                    clean_up="none"),
                 "notorch": make_request(cls.src), "nomodel": make_request(cls.src),
                 "cpu": make_request(cls.src), "long": make_request(cls.src, words="x" * 300),
                 "control": make_request(cls.src, words="a\x01b"), "extra": make_request(
                     cls.src, settings={"cropAround": "", "notFound": "leave-out", "cleanUp": "none", "more": 1}),
                 "badvalue": make_request(cls.src, settings={"cropAround": "", "notFound": "maybe", "cleanUp": "none"})}
        states = {"notorch": "no_torch", "nomodel": "no_model", "cpu": "cpu_build"}
        for key, req in specs.items():
            runs[key] = Command(cls.root, "check", req, state=states.get(key, "ready"), tag=f"check-{key}", local=local)
        runs["options"] = Command(cls.root, "options", {}, tag="check-options", local=local)
        codes = {k: c.wait() for k, c in runs.items()}
        after = sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in cls.src.rglob("*"))
        return runs, codes, before, after, local

    # ---- the files must be the window's
    def assert_files(self, out: Path, words, not_found, clean_up, unticked=("0006",)):
        result = finished(out)
        self.assertTrue(rj.result_ok(result))
        items = {i["id"]: i for i in result["items"]}
        self.assertEqual(sorted(items), sorted(["0007", *self.files]))
        for pid, item in items.items():
            if item["state"] == "done":
                self.assertEqual(item["file"], pid + Path(self.files[pid]).suffix.lower())
                got = (out / item["file"]).read_bytes()
                self.assertEqual(item["sha256"], _sha(got))
                self.assertEqual(got, window_made(self.data[pid], self.files[pid], self.root, words, not_found, clean_up),
                                 pid)
        return items

    def assert_clean_folder(self, out: Path):
        left = sorted(p.name for p in out.rglob("*") if p.is_file())
        self.assertFalse([n for n in left if n.endswith(".part")], left)
        self.assertFalse((out / ".work").exists(), left)
        self.assertEqual(sorted(left), sorted(set(left)))

    # ---- run to the end
    def test_crop_leave_out_light_makes_the_windows_files(self):
        cmd, code, out = self.get("crop")
        self.assertEqual((code, cmd.last()), (0, {"event": "done"}), cmd.stderr())
        items = self.assert_files(out, WORDS, "leave-out", LIGHT)
        self.assertEqual({k: v["state"] for k, v in items.items()},
                         {"0001": "done", "0002": "done", "0003": "left-out", "0004": "done", "0005": "left-out",
                          "0006": "left-out", "0007": "left-out", "0008": "left-out", "0009": "done"})
        self.assertEqual(items["0003"]["reason"], f"No {WORDS} was found in it.")
        self.assertEqual(items["0008"]["reason"], f"No {WORDS} was found in it.")
        self.assertEqual(items["0005"]["reason"], "This picture cannot be read.")
        self.assertEqual(items["0006"]["reason"], "left out by you")
        self.assertEqual(items["0007"]["reason"], "No person was found in it.")  # left out by the step before
        self.assertEqual(items["0004"]["file"], "0004.webp")  # the type in lower case
        self.assertTrue(all(i["from"] == i["id"] for i in items.values()))
        self.assert_clean_folder(out)
        self.assertTrue(cmd.of("progress"))
        self.assertNotIn("Traceback", cmd.stderr())

    def test_only_the_asked_pictures_are_searched(self):
        cmd, _, _ = self.get("crop")
        hashes = [x.split()[-1] for x in cmd.searches()]
        want = sorted(digest(self.data[p]) for p in ("0001", "0002", "0003", "0004", "0008", "0009"))  # not 0005, 0006
        self.assertEqual(sorted(hashes), want)

    def test_keep_whole_strong(self):
        cmd, code, out = self.get("keep")
        self.assertEqual((code, cmd.last()), (0, {"event": "done"}), cmd.stderr())
        items = self.assert_files(out, WORDS, "keep-whole", STRONG, unticked=())
        self.assertEqual([k for k, v in items.items() if v["state"] == "left-out"], ["0005", "0007"])
        whole = cv2.imread(str(out / items["0003"]["file"]))
        self.assertEqual(whole.shape[:2], (96, 128))  # not cropped
        self.assert_clean_folder(out)

    def test_no_words_no_clean_up_copies_and_needs_no_model_or_card(self):
        cmd, code, out = self.get("plain")  # state no_torch: SAM is not even there
        self.assertEqual((code, cmd.last()), (0, {"event": "done"}), cmd.stderr())
        items = self.assert_files(out, "", "leave-out", None, unticked=())
        for pid in ("0001", "0002", "0003", "0004", "0008", "0009"):
            self.assertEqual((out / items[pid]["file"]).read_bytes(), self.data[pid], pid)  # byte for byte
        self.assertEqual(cmd.searches(), [])
        self.assertEqual(items["0005"]["state"], "left-out")

    def test_tiff_becomes_png_and_jfif_jpg(self):
        cmd, code, out, src = self.get("tiff")
        self.assertEqual((code, cmd.last()), (0, {"event": "done"}), cmd.stderr())
        items = {i["id"]: i for i in finished(out)["items"]}
        self.assertEqual((items["0001"]["file"], items["0002"]["file"]), ("0001.png", "0002.jpg"))
        self.assertEqual((out / "0001.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        np.testing.assert_array_equal(cv2.imread(str(out / "0001.png")), _picture(1))
        self.assertEqual((out / "0002.jpg").read_bytes(), (src / "0002.jfif").read_bytes())
        self.assertFalse((out / "0001.txt").exists())  # captions are not the command's to carry

    def test_nothing_left_when_every_picture_is_unticked(self):
        cmd, code, out = self.get("many")
        self.assertEqual(code, 2)
        self.assertEqual((cmd.last()["event"], cmd.last()["code"]), ("error", "nothing-left"))
        self.assertFalse((out / "result.json").exists())

    # ---- the card
    def test_no_cuda_is_missing_at_the_start(self):
        cmd, code, out = self.get("nocuda")
        self.assertEqual(code, 2)
        e = cmd.last()
        self.assertEqual((e["event"], e["code"], e["retry"]), ("error", "missing", False))
        self.assertIn("graphics card", e["message"])
        self.assertEqual(cmd.searches(), [])
        self.assertEqual(cmd.of("item"), [])
        self.assertFalse((out / "result.json").exists())

    # ---- stop and go on
    def test_stop_in_the_middle_and_resume_never_does_a_picture_twice(self):
        first, code1, left, second, code2, out = self.get("stop")
        self.assertEqual(code1, 3, first.stderr())
        self.assertNotEqual(first.last()["event"], "done")
        self.assertEqual(code2, 0, second.stderr())
        self.assertEqual(second.last(), {"event": "done"})
        searched = first.searches() + second.searches()  # the log of each start
        hashes = [x.split()[-1] for x in searched]
        self.assertEqual(len(left), len(first.searches()))  # the picture in hand was finished, then it ended
        self.assertGreaterEqual(len(left), 5)
        self.assertLess(len(left), 8)
        self.assertEqual(len(hashes), len(set(hashes)), "a picture was searched twice")
        self.assertEqual(len(hashes), 8)
        result = finished(out)
        self.assertTrue(rj.result_ok(result))
        self.assertEqual([i["state"] for i in result["items"]], ["done"] * 3 + ["left-out"] + ["done"] * 4)
        self.assertEqual(len(second.of("item")), 8 - len(left))  # only the rest was reported again
        for item in result["items"]:
            if item["state"] == "done":
                got = (out / item["file"]).read_bytes()
                data = (self.slow / self.slow_files[item["id"]]).read_bytes()
                self.assertEqual(got, window_made(data, item["file"], self.root, WORDS, "leave-out", LIGHT))
        self.assert_clean_folder(out)

    def test_stdin_closed_ends_like_a_stop(self):
        cmd, code, out = self.get("stdin")
        self.assertEqual(code, 3, cmd.stderr())
        self.assertNotEqual(cmd.last()["event"], "done")
        self.assertFalse((out / "result.json").exists())
        self.assertEqual(len(cmd.of("item")), len(cmd.searches()))
        self.assertLess(len(cmd.searches()), 8)

    def test_ended_by_force_leaves_nothing_and_resumes(self):
        first, gone, before, second, code2, out = self.get("kill")
        self.assertTrue(gone, "a program of the command was still there")
        self.assertEqual(code2, 0, second.stderr())
        self.assertFalse((out / "0001.jpg.part").exists())
        result = finished(out)
        self.assertTrue(rj.result_ok(result))
        again = [x.split()[-1] for x in second.searches()]
        done_before = {i["id"] for i in before}
        for pid in done_before:  # a picture that was finished before the kill is not searched again
            self.assertNotIn(digest((self.slow / self.slow_files[pid]).read_bytes()), again, pid)
        self.assertEqual(len(again), 8 - len(done_before))
        self.assert_clean_folder(out)

    # ---- check and options
    def test_check_and_options_write_nothing_and_are_quick(self):
        runs, codes, before, after, local = self.get("checks")
        refused = ("extra", "badvalue")
        self.assertEqual({v for k, v in codes.items() if k not in refused}, {0}, {k: runs[k].stderr()[-500:] for k in runs})
        self.assertEqual(before, after)
        self.assertEqual(list(local.rglob("*")), [])  # not even the app's data folder was made
        self.assertEqual(runs["options"].events, [{"event": "done"}])
        for key, c in runs.items():
            self.assertEqual(c.last()["event"], "error" if key in refused else "done", key)
            self.assertLess(c.seconds, 60, key)

    def _check(self, key):
        runs, *_ = self.get("checks")
        (e,) = runs[key].of("check")
        self.assertEqual((e["contract"], e["version"]), (1, APP_VERSION))  # the version the app reports, so a version bump needs no change here
        return e["problems"], e["needs"]

    def test_check_later_and_with_input(self):
        for key in ("later", "real"):
            problems, needs = self._check(key)
            self.assertEqual(needs["vramMb"], 3000)
            # the card of the request is not in this PC: the shared part says so; nothing of the app's is missing
            self.assertTrue(all("set to is not in this PC" in p["message"] or "graphics cards" in p["message"]
                                for p in problems), problems)
        self.assertEqual(self._check("later")[1]["diskMb"], 0)
        self.assertGreaterEqual(self._check("real")[1]["diskMb"], 1)

    def test_check_without_words_needs_no_card_and_no_model(self):
        problems, needs = self._check("plain")
        self.assertEqual((problems, needs["vramMb"]), ([], 0))

    def test_check_names_what_is_missing(self):
        for key, word in (("notorch", "PyTorch"), ("nomodel", "SAM 3.1"), ("cpu", "cannot use a graphics card")):
            problems = [p for p in self._check(key)[0] if not _about_this_pcs_card(p)]
            self.assertEqual([p["code"] for p in problems], ["missing"], key)
            self.assertIn(word, problems[0]["message"])
            self.assertNotIn("\\", problems[0]["message"])

    def test_check_refuses_bad_words_and_bad_requests(self):
        for key in ("long", "control"):
            problems = [p for p in self._check(key)[0] if not _about_this_pcs_card(p)]
            self.assertEqual([p["code"] for p in problems], ["bad-request"], key)
        runs, codes, *_ = self.get("checks")
        for key in ("extra", "badvalue"):  # the shared part refuses what the contract does not know
            self.assertEqual((codes[key], runs[key].last()["code"]), (2, "bad-request"), key)


if __name__ == "__main__":
    unittest.main()
