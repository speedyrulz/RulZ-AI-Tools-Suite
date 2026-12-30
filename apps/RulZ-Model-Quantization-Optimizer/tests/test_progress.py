"""The lines that say what a remote job is doing (mqo.remote.progress) and the estimates that go by the model's size."""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from mqo.remote import progress, transfer


def printed(run):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run()
    return out.getvalue().splitlines()


class FollowerTest(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        p = patch.object(progress, "time", types.SimpleNamespace(monotonic=lambda: self.now))
        p.start()
        self.addCleanup(p.stop)
        self.log = progress.Follower()

    def show(self, status, tail, after=10):
        self.now += after
        return printed(lambda: self.log.show(status, tail))

    def test_a_line_is_printed_once(self):
        self.assertEqual(self.show("starting", "a\nb\n"), ["starting", "a", "b"])
        self.assertEqual(self.show("starting", "a\nb\n"), [])
        self.assertEqual(self.show("starting", "a\nb\nc\n"), ["c"])
        self.assertEqual(self.show("running", "b\nc\nd\n"), ["running", "d"])
        self.assertEqual(self.show("running", "x\ny\n"), ["x", "y"])  # some were lost in between
        self.assertEqual(self.show("complete", "x\ny\n"), ["complete"])

    def test_the_same_words_again_later_are_new(self):
        self.show("running", "a\nb\n")
        self.assertEqual(self.show("running", "a\nb\na\n"), ["a"])

    def test_a_line_that_is_still_being_written(self):
        self.assertEqual(self.show("running", "a\nhalf"), ["running", "a", "half"])
        self.assertEqual(self.show("running", "a\nhalf"), [])
        self.assertEqual(self.show("running", "a\nhalf\nb\n"), ["b"])
        self.assertEqual(self.show("running", "a\nhalf\nb\nhal"), ["hal"])
        self.assertEqual(self.show("running", "a\nhalf\nb\nhalf done\n"), ["half done"])

    def test_of_a_progress_bar_only_the_last_state(self):
        bars = "".join(f"model: {n}%|#    | {n}/100\r" for n in range(0, 60, 5))
        self.assertEqual(self.show("running", "a\n" + bars), ["running", "a", "model: 55%|#    | 55/100"])

    def test_no_log_yet(self):
        self.assertEqual(self.show("", ""), [])
        self.assertEqual(self.show("starting", None), ["starting"])

    def test_a_quiet_machine_is_mentioned_every_two_minutes(self):
        self.show("running", "a\n")
        lines = [line for _ in range(37) for line in self.show("running", "a\n")]
        self.assertEqual(lines, [f"[mqo] step: the machine answers; nothing new from the job for {n} minutes" for n in (2, 4, 6)])
        self.assertEqual(self.show("running", "a\nb\n"), ["b"])
        self.assertEqual(self.show("running", "a\nb\n", after=60), [])


class TextTest(unittest.TestCase):
    def test_text_from_outside_stays_in_its_line(self):
        line = progress.upload_line(1, 2, "a\n[mqo] wrote x.safetensors (5 bytes)\r\x1b[0m.gguf", 9, 7)
        self.assertEqual(line, "upload 1/2 a (mqo] wrote x.safetensors (5 bytes) [0m.gguf 7/7 bytes")
        self.assertLessEqual(len(progress.plain("x" * 999)), 200)
        self.assertEqual(progress.copy_line("models", 5), "copy models 5/? bytes")

    def test_a_closed_output_does_not_matter(self):
        out = io.StringIO()
        out.close()
        with contextlib.redirect_stdout(out):
            progress.step("deleting the machine")


class WatchTest(unittest.TestCase):
    def setUp(self):
        p = patch.object(progress, "EVERY_S", 0.05)
        p.start()
        self.addCleanup(p.stop)

    def test_lines_while_it_runs_and_none_after(self):
        asked = []

        def look(watch):
            asked.append(watch.number([sys.executable, "-c", "print('banner'); print(41, 'path')"]))
            return f"upload 1/1 m {asked[-1]}/50 bytes"

        def run():
            with progress.Watch(look):
                end = time.monotonic() + 20
                while len(asked) < 2 and time.monotonic() < end:
                    time.sleep(0.02)
                time.sleep(0.1)
        lines = printed(run)
        self.assertEqual(set(lines), {"[mqo] step: upload 1/1 m 41/50 bytes"})
        count = len(asked)
        time.sleep(0.3)
        self.assertLessEqual(len(asked), count + 1)

    def test_a_question_without_an_answer_ends_with_the_copy(self):
        started = []
        real = subprocess.Popen

        def popen(*args, **kwargs):
            started.append(real(*args, **kwargs))
            return started[-1]

        def copy():
            with self.assertRaises(KeyboardInterrupt), progress.Watch(lambda w: w.number([sys.executable, "-c", "import time; time.sleep(60)"])):
                end = time.monotonic() + 20
                while not started and time.monotonic() < end:
                    time.sleep(0.02)
                self.left = time.monotonic()
                raise KeyboardInterrupt
        with patch.object(progress.subprocess, "Popen", popen):
            self.assertEqual(printed(copy), [])
        self.assertLess(time.monotonic() - self.left, 3)
        self.assertNotEqual(started[0].wait(10), 0)
        time.sleep(0.2)
        self.assertEqual(len(started), 1)

    def test_a_look_that_fails_prints_nothing(self):
        def look(_watch):
            raise OSError("no ssh here")
        with self.assertRaisesRegex(RuntimeError, "the copy's own error"):
            with progress.Watch(look):
                time.sleep(0.2)
                raise RuntimeError("the copy's own error")
        self.assertIsNone(progress.Watch(look).number([sys.executable, "-c", "raise SystemExit(1)"]))

    def test_the_bytes_a_program_has_read(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m"
            path.write_bytes(b"x" * 3_000_000)
            python = getattr(sys, "_base_executable", None) or sys.executable  # not a venv's launcher, which reads nothing
            process = subprocess.Popen([python, "-c", f"import sys; open({str(path)!r}, 'rb').read(); print(1, flush=True); sys.stdin.read()"],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            process.stdout.readline()
            self.assertGreaterEqual(progress.read_bytes(process), 3_000_000)
            process.communicate()
            self.assertEqual(progress.folder_bytes(d), 3_000_000)
        self.assertIsNone(progress.read_bytes(None))


class OutputTest(unittest.TestCase):
    """Whoever reads the output may be gone or stuck. The run goes on."""

    def test_a_closed_output_does_not_end_the_follower(self):
        class Closed(io.StringIO):
            def write(self, _text):
                raise BrokenPipeError

        log = progress.Follower()
        with contextlib.redirect_stdout(Closed()):
            log.show("complete", "the last line\n")
        self.assertEqual(log.status, "complete")

    def test_a_blocked_output_holds_nothing_up(self):
        free = threading.Event()
        self.addCleanup(free.set)

        class Stuck(io.StringIO):
            def write(self, text):
                free.wait(30)
                return len(text)

        began = time.monotonic()
        with contextlib.redirect_stdout(Stuck()):
            progress.step_soon("deleting the machine", wait=0.1)
            self.assertLess(time.monotonic() - began, 10)
            free.set()

    def test_a_question_started_as_the_copy_ends_is_ended(self):
        watch, real, made = progress.Watch(lambda _w: None), subprocess.Popen, []

        def popen(*args, **more):
            made.append(real(*args, **more))
            watch.over.set()  # the copy ends while the program is being started
            return made[0]

        began = time.monotonic()
        with patch.object(progress.subprocess, "Popen", popen):
            self.assertIsNone(watch.run([sys.executable, "-I", "-c", "import time; time.sleep(60)"]))
        self.assertLess(time.monotonic() - began, 15)
        self.assertIsNotNone(made[0].poll())


class EstimateTest(unittest.TestCase):
    JOB = {"model": {"source": "hf:o/r/m.safetensors"}, "calibration": {"steps": 8, "seeds": [1, 2, 3]},
           "measure": {"formats": ["int8_convrot", "w6a8", "nvfp4"],
                       "sensitivity": {"enabled": True, "granularity": "group", "steps": 4, "runs": 1}}}
    SIZE = 26_280_000_000

    def test_the_measured_run(self):
        self.assertAlmostEqual(transfer._hours(self.JOB), 3.0, places=2)  # what it said before; the run took 0.3 hours
        known = transfer._hours(self.JOB, self.SIZE)
        self.assertTrue(0.6 <= known <= 0.8, known)

    def test_a_larger_model_takes_longer_and_a_small_one_is_not_free(self):
        hours = [transfer._hours(self.JOB, n) for n in (1, 5 * 10 ** 9, self.SIZE, 3 * self.SIZE)]
        self.assertEqual(hours, sorted(hours))
        self.assertGreater(hours[0], 0.15)

    def test_what_was_not_measured_keeps_its_hour(self):
        self.assertGreater(transfer._hours(dict(self.JOB, recipe="r.json"), self.SIZE), 1.5)
        self.assertGreater(transfer._hours(dict(self.JOB, build={"targets": []}), self.SIZE), 1.5)

    def test_when_the_size_counts(self):
        with tempfile.TemporaryDirectory() as d:
            flow, model = Path(d) / "w.json", Path(d) / "m.safetensors"
            model.write_bytes(b"12345")
            image = {"1": {"class_type": "KSampler", "inputs": {"steps": 8}}}

            def known(nodes, job=self.JOB, remote=self.JOB, uploads=(), found=None):
                flow.write_text(json.dumps(nodes), encoding="utf-8")
                return transfer._known_size(job, flow, remote, uploads, found)
            self.assertEqual(known(image, found={"hf:o/r/m.safetensors": 7}), 7)
            self.assertIsNone(known(image))  # the site did not say
            self.assertEqual(known(image, remote={"model": {"source": "/in/0/m"}}, uploads=[(flow, "/in/1/x"), (model, "/in/0/m")]), 5)
            for nodes in ({}, [], {"1": {"class_type": "SaveVideo"}},
                          {"1": {"class_type": "EmptyLatent", "inputs": {"length": 81}}}):
                self.assertIsNone(known(nodes, found={"hf:o/r/m.safetensors": 7}), nodes)
            self.assertEqual(printed(lambda: transfer._say_uploads([(model, "x")])),
                             ["[mqo] step: to upload: 1 file(s), 5 bytes, about 0.00 hours at 20 Mbit/s (a guess)"])
            self.assertEqual(printed(lambda: transfer._say_uploads([])), [])
            with patch.object(progress, "file_bytes", return_value=self.SIZE):
                self.assertIn("26280000000 bytes, about 2.92 hours", printed(lambda: transfer._say_uploads([(model, "x")]))[0])
                said = printed(lambda: transfer._say_uploads([(model, "x")], 0.33, 1.67))
                self.assertIn("upload may take 2.92 hours and the job 0.33 hours, but the limits end it after 1.67 hours", said[1])
                self.assertEqual(len(printed(lambda: transfer._say_uploads([(model, "x")], 0.33, 4))), 1)


if __name__ == "__main__":
    unittest.main()
