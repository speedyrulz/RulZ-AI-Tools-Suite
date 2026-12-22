"""Tests for ``winhost.py --rental`` with real processes. Windows only, no GPU, no network, about a minute.

Run: ``C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe -m unittest engine/win/test_winhost_rental.py`` in the app's folder (a
venv's Python with psutil, as in the app). The parent process that stands in for the app is tests/rental/fake_app.py.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

if sys.platform != "win32":
    raise SystemExit("test_winhost_rental.py runs on Windows only")

WIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WIN_DIR.parent.parent / "tests" / "rental"))
sys.path.insert(0, str(WIN_DIR))
import procs  # noqa: E402
import psutil  # noqa: E402
import winhost  # noqa: E402
from procs import App, read, wait_for  # noqa: E402

# Notes everything in a file, because the app that would read its output may be gone.
TARGET = r'''
import json, os, subprocess, sys, time
folder, options = sys.argv[1], sys.argv[2:]
def note(text):
    with open(os.path.join(folder, "target.txt"), "a", encoding="utf-8") as stream:
        stream.write(text + "\n")
def value(name, default):
    return float(options[options.index(name) + 1]) if name in options else default
with open(os.path.join(folder, "env.json"), "w", encoding="utf-8") as stream:
    json.dump(dict(os.environ), stream)
if "--backup" in options:   # as the engine starts its reaper
    with open(os.path.join(folder, "backup.log"), "ab") as log:
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "BACKUP"], stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, creationflags=0x08000000 | 0x200 | 0x01000000, close_fds=True)
    note("backup started")
note("started")
print("hello", flush=True)
stops = 0
if "--exit" in options:
    print("last line", flush=True)
    os._exit(int(value("--exit", 0)))
while True:
    try:
        if "--flood" in options:
            print("x" * 1000, flush=True)
        else:
            time.sleep(0.05)
    except KeyboardInterrupt:
        stops += 1
        note(f"ctrl-c {stops}")
        if "--stubborn" in options:
            continue
        end = time.monotonic() + value("--clean", 0.0)
        while time.monotonic() < end:
            try:
                if "--flood" in options:
                    for _ in range(200):
                        print("y" * 1000, flush=True)
                time.sleep(0.05)
            except KeyboardInterrupt:
                stops += 1
                note(f"ctrl-c {stops}")
        note("cleaned up")
        print("cleaned up", flush=True)
        sys.exit(130)
'''


class RentalHost(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="rulz-winhost-rental-"))
        (self.dir / "target.py").write_text(TARGET, encoding="utf-8")
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", MADE_UP_KEY="made-up-key-7c1f")

    def app(self, *target, **kwargs):
        kwargs.setdefault("env", self.env)
        app = App([procs.PYTHON, self.dir / "target.py", self.dir, *target], **kwargs)
        self.addCleanup(app.finish)
        return app

    def notes(self):
        return read(self.dir / "target.txt").splitlines()

    def started(self, app):
        app.info()
        wait_for(lambda: "started" in self.notes(), 20, "the program's start")

    def nothing_left(self, app, seconds=10):
        wait_for(lambda: not app.family.alive(), seconds, lambda: f"these to end: {app.family.alive()}")

    # --- the program's own end -------------------------------------------------------------------------------
    def test_first_line_output_and_exit_code(self):
        app = self.app("--exit", "7")
        info = app.info()
        self.assertEqual(app.exit_code(20), 7)
        self.assertEqual(info["event"], "winhost")
        self.assertTrue(info["launcher"] and info["real_in_job"])
        self.assertRegex(info["real_created"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{7}Z$")
        self.assertEqual(app.out.splitlines()[1:], ["hello", "last line"])
        self.assertEqual(app.err, "")
        self.nothing_left(app)

    def test_exit_codes_above_31_bits_come_through_both_stages(self):
        app = self.app("--exit", str(0xC000013A - (1 << 32)))
        self.assertEqual(app.exit_code(20) & 0xFFFFFFFF, 0xC000013A)

    def test_program_that_cannot_start(self):
        app = App([str(self.dir / "missing.exe")], env=self.env)
        self.addCleanup(app.finish)
        self.assertEqual(app.info()["event"], "winhost-error")
        self.assertEqual(app.exit_code(10), winhost.EXIT_START_FAILED)

    # --- arguments -------------------------------------------------------------------------------------------
    def test_arguments(self):
        parse = winhost.parse_rental_args
        self.assertEqual(parse(["--rental", "--", "p", "--rental"]), (False, 900, ["p", "--rental"]))
        self.assertEqual(parse(["--rental", "--grace-seconds", "5", "--", "p"]), (False, 5, ["p"]))
        for bad in (["--rental"], ["--rental", "--"], ["--rental", "p"], ["--rental", "--grace-seconds", "--", "p"],
                    ["--rental", "--grace-seconds", "-1", "--", "p"], ["--rental", "--grace-seconds", "1.5", "--", "p"],
                    ["--rental", "--mem-limit-bytes", "5", "--", "p"],
                    ["--rental", "--grace-seconds", "5", "--mem-limit-bytes", "5", "--", "p"]):
            with self.subTest(bad), self.assertRaises(ValueError):
                parse(bad)

    def test_memory_limit_is_refused(self):
        for options in (["--rental", "--mem-limit-bytes", "1000000"], ["--mem-limit-bytes", "1000000", "--rental"]):
            with self.subTest(options):
                app = self.app(host_options=options)
                self.assertEqual(app.info()["event"], "winhost-error")
                self.assertEqual(app.exit_code(10), 2)
                self.assertEqual(self.notes(), [])

    def test_the_program_sees_no_trace_of_the_two_stages(self):
        app = self.app("--exit", "0")
        app.exit_code(20)
        seen = json.loads(read(self.dir / "env.json"))
        extra = {k for k in seen if k.upper() not in {n.upper() for n in self.env}}
        self.assertEqual(extra, set())
        self.assertEqual(seen["MADE_UP_KEY"], "made-up-key-7c1f")
        for argv in app.family.argv.values():
            self.assertNotIn("made-up-key-7c1f", " ".join(argv))

    # --- stop ------------------------------------------------------------------------------------------------
    def test_stop_sends_one_ctrl_c_and_later_ones_nothing(self):
        app = self.app("--clean", "3")
        self.started(app)
        app.stop()
        wait_for(app.stops, 10, "the stop line")
        self.assertEqual(app.stops(), [{"sent": True, "why": "asked", "exit": 0}])
        app.stop()
        app.stop()
        time.sleep(0.5)
        app.close()
        self.assertEqual(app.exit_code(15), 130)
        self.assertEqual(self.notes(), ["started", "ctrl-c 1", "cleaned up"])
        self.assertEqual(len(app.stops()), 1)
        self.assertIn("cleaned up", app.out)
        self.nothing_left(app)

    def test_only_a_whole_line_stop_counts(self):
        app = self.app()
        self.started(app)
        for line in ("stopped", "", "please stop", "STOP"):
            app.order(line)
        time.sleep(1)
        self.assertEqual((app.stops(), self.notes()), ([], ["started"]))
        app.order("stop\r")
        self.assertEqual(app.exit_code(15), 130)

    def test_stop_written_before_the_program_runs_still_counts(self):
        app = self.app("--clean", "0.2")
        app.stop()   # the pipe has it before winhost is even up
        code = app.exit_code(20)
        self.assertNotEqual(code, 0)
        self.assertEqual(app.stops()[0], {"sent": True, "why": "asked", "exit": 0})
        self.nothing_left(app)

    def other_ctrlc(self, code):
        """winhost.py in a folder of its own, beside another ctrlc.py."""
        shutil.copy(WIN_DIR / "winhost.py", self.dir / "winhost.py")
        shutil.copy(WIN_DIR / "ctrlc.py", self.dir / "real_ctrlc.py")
        (self.dir / "ctrlc.py").write_text(code, encoding="utf-8")
        before, procs.WINHOST = procs.WINHOST, self.dir / "winhost.py"
        self.addCleanup(setattr, procs, "WINHOST", before)

    FAILS_TWICE = ("import os, runpy, sys\nhere = os.path.dirname(os.path.abspath(__file__))\n"
                   "with open(os.path.join(here, 'tries'), 'a') as s: s.write('x')\n"
                   "if os.path.getsize(os.path.join(here, 'tries')) < 3: sys.exit(11)\n"
                   "runpy.run_path(os.path.join(here, 'real_ctrlc.py'), run_name='__main__')\n")

    def test_a_stop_that_was_not_delivered_can_be_asked_again(self):
        self.other_ctrlc(self.FAILS_TWICE)
        app = self.app()
        self.started(app)
        for n in (1, 2, 3):
            app.stop()
            wait_for(lambda: len(app.stops()) == n, 10, "the answer to a stop")
        self.assertEqual([s["exit"] for s in app.stops()], [11, 11, 0])
        self.assertEqual([s["sent"] for s in app.stops()], [False, False, True])
        self.assertEqual(app.exit_code(15), 130)
        self.assertEqual(self.notes()[:2], ["started", "ctrl-c 1"])

    def test_stops_that_arrive_together_are_tries_of_their_own(self):
        self.other_ctrlc(self.FAILS_TWICE)
        app = self.app()
        self.started(app)
        app.order("stop\nstop\nstop")   # the second and third wait in the pipe while the first is tried
        self.assertEqual(app.exit_code(20), 130)
        self.assertEqual([s["sent"] for s in app.stops()], [False, False, True])

    def test_the_end_of_stdin_tries_until_it_is_delivered(self):
        self.other_ctrlc(self.FAILS_TWICE)
        app = self.app(grace=30)
        self.started(app)
        app.close()
        self.assertEqual(app.exit_code(20), 130)
        self.assertEqual(app.stops(), [{"sent": False, "why": "app-gone", "exit": 11}] * 2 + [{"sent": True, "why": "app-gone", "exit": 0}])

    def test_a_ctrl_c_that_can_never_be_delivered_ends_with_the_grace_time(self):
        self.other_ctrlc("raise SystemExit(10)\n")
        app = self.app("--backup", grace=2)
        self.started(app)
        app.close()
        self.assertEqual(app.exit_code(15), 5)
        self.assertTrue(app.stops() and not any(s["sent"] for s in app.stops()))
        wait_for(lambda: all("BACKUP" in argv for _, argv in app.family.alive()), 5, lambda: str(app.family.alive()))

    # --- the app goes away -----------------------------------------------------------------------------------
    def test_app_killed(self):
        app = self.app("--clean", "1")
        self.started(app)
        app.kill()
        wait_for(lambda: "cleaned up" in self.notes(), 10, lambda: str(self.notes()))
        self.assertEqual(self.notes(), ["started", "ctrl-c 1", "cleaned up"])
        self.nothing_left(app)

    def test_app_killed_when_its_job_lets_go_only_of_those_that_ask(self):
        for python in (procs.PYTHON, procs.BASE_PYTHON):
            with self.subTest(python):
                (self.dir / "target.txt").unlink(missing_ok=True)
                app = self.app("--clean", "1", options=["--only-if-asked"], python=python)
                self.started(app)
                app.kill()
                wait_for(lambda: "cleaned up" in self.notes(), 10, lambda: str(self.notes()))
                self.nothing_left(app)

    def test_app_killed_after_stop_sends_no_second_ctrl_c(self):
        app = self.app("--clean", "2")
        self.started(app)
        app.stop()
        wait_for(app.stops, 10, "the stop line")
        app.kill()
        wait_for(lambda: "cleaned up" in self.notes(), 10, lambda: str(self.notes()))
        self.assertEqual(self.notes(), ["started", "ctrl-c 1", "cleaned up"])
        self.nothing_left(app)

    def test_app_killed_while_the_program_floods_its_output(self):
        """A pipe nobody reads must not stop the program in the middle of its clean-up."""
        app = self.app("--flood", "--clean", "2")
        self.started(app)
        app.kill()
        wait_for(lambda: "cleaned up" in self.notes(), 15, lambda: str(self.notes()))
        self.nothing_left(app)

    def test_app_that_hangs_and_reads_nothing(self):
        app = self.app("--flood", "--clean", "1", options=["--no-read"])
        wait_for(lambda: "started" in self.notes(), 20, "the program's start")
        time.sleep(1.5)   # far more than a pipe holds by now
        app.stop()
        wait_for(lambda: "cleaned up" in self.notes(), 15, lambda: str(self.notes()))
        app.kill()
        self.nothing_left(app)

    def test_program_that_does_not_end_in_the_grace_time(self):
        app = self.app("--stubborn", "--backup", grace=2)
        self.started(app)
        began = time.monotonic()
        app.close()
        self.assertEqual(app.exit_code(15), 5)
        self.assertGreater(time.monotonic() - began, 1.9)
        self.assertEqual(self.notes()[-1], "ctrl-c 1")
        # Only the backup, which left the job, goes on; and it does not hold the app's pipes (exit_code saw their end).
        wait_for(lambda: all("BACKUP" in argv for _, argv in app.family.alive()), 5, lambda: str(app.family.alive()))
        self.assertTrue(app.family.alive())

    def test_app_gone_before_the_program_starts(self):
        app = App([procs.PYTHON, self.dir / "target.py", self.dir], env=self.env)
        self.addCleanup(app.finish)
        app.close()   # read by fake_app long before stage 2 runs
        code = app.exit_code(20)
        self.assertEqual((code, self.notes(), app.out), (5, [], ""))

    # --- one of the two stages is ended ----------------------------------------------------------------------
    def test_stage_1_killed(self):
        app = self.app("--clean", "1")
        self.started(app)
        psutil.Process(json.loads(read(app.folder / "app.json"))["child_pid"]).kill()
        wait_for(lambda: "cleaned up" in self.notes(), 10, lambda: str(self.notes()))
        self.assertEqual(self.notes(), ["started", "ctrl-c 1", "cleaned up"])
        self.nothing_left(app)
        self.assertIn("cleaned up", app.out)   # stage 2 still had the app's pipes

    def test_stage_2_killed(self):
        app = self.app("--backup")
        self.started(app)
        app.stage_2().kill()
        app.exit_code(10)
        self.assertNotIn("ctrl-c 1", self.notes())
        wait_for(lambda: all("BACKUP" in argv for _, argv in app.family.alive()), 5, lambda: str(app.family.alive()))
        self.assertTrue(app.family.alive())

    # --- fail closed -----------------------------------------------------------------------------------------
    def test_not_started_when_stage_2_cannot_leave_the_apps_job(self):
        # With a venv's launcher, Windows starts stage 2 but keeps it in the app's job; without it, it refuses.
        for python in (procs.PYTHON, procs.BASE_PYTHON):
            with self.subTest(python):
                app = self.app(options=["--no-breakaway"], python=python)
                info = app.info()
                self.assertEqual(info["event"], "winhost-error")
                self.assertIn("app's job", info["message"])
                self.assertEqual(app.exit_code(10), 3)
                self.assertEqual(self.notes(), [])

    def test_without_rental_nothing_changed(self):
        app = self.app("--backup", host_options=[])
        info = app.info()
        self.assertEqual(sorted(info), sorted(["event", "winhost_pid", "target_pid", "real_pid", "real_created", "launcher", "real_in_job", "mem_limit"]))
        wait_for(lambda: "started" in self.notes(), 20, "the program's start")
        app.stop()   # means nothing here
        time.sleep(0.5)
        app.close()
        self.assertEqual(app.exit_code(5), 5)
        self.assertEqual(self.notes(), ["backup started", "started"])   # no Ctrl+C
        self.assertEqual(app.err, "")
        self.nothing_left(app, 3)   # nothing can leave this job, whatever it asks for


class Outlet(unittest.TestCase):
    def test_a_line_of_its_own_and_left_out_output(self):
        import io
        import threading
        gate = threading.Event()

        class Slow(io.BytesIO):
            def write(self, data):
                gate.wait(10)
                return super().write(data)

        target = Slow()
        outlet = winhost._Outlet(target, limit=10)
        outlet.put(b"abc")
        time.sleep(0.1)
        outlet.put(b"0123456789")
        outlet.put(b"lost")
        outlet.line("MARK")
        gate.set()
        outlet.flush(5)
        outlet.put(b"end")
        outlet.flush(5)
        self.assertEqual(target.getvalue(), b"abc0123456789\nMARK\n\n[winhost: 4 bytes of output were left out here]\nend")

    def test_output_left_out_at_the_very_end_is_said_too(self):
        import io
        import threading
        gate, target = threading.Event(), io.BytesIO()

        class Slow:
            def write(self, data):
                gate.wait(5)
                target.write(data)

            def flush(self):
                pass

        outlet = winhost._Outlet(Slow(), limit=4)
        outlet.put(b"abc")
        time.sleep(0.1)
        outlet.put(b"1234")
        outlet.put(b"the last words")
        gate.set()
        outlet.flush(5)
        self.assertEqual(target.getvalue(), b"abc1234\n[winhost: 14 bytes of output were left out here]\n")


if __name__ == "__main__":
    unittest.main()
