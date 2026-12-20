"""RAM guard: parsing, limits and decisions use fake numbers; nothing here allocates memory."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import core_helpers as H  # noqa: F401

from mqo import ramguard as R

GB = R.GB

MEMINFO = """MemTotal:       65863076 kB
MemFree:         1000000 kB
MemAvailable:   40000000 kB
SwapTotal:       4194304 kB
"""
STATUS = """Name:\tpython
VmPeak:\t 9999999 kB
VmRSS:\t 2097152 kB
RssAnon:\t 1048576 kB
RssFile:\t 1048576 kB
RssShmem:\t 0 kB
VmSwap:\t 1048576 kB
Threads:\t4
"""
STATUS_OLD_KERNEL = "Name: python\nVmRSS:\t 2097152 kB\nVmSwap:\t 1048576 kB\n"


class TestParsing(unittest.TestCase):
    def test_meminfo_and_status(self):
        m = R.parse_kb_fields(MEMINFO)
        self.assertEqual(m["MemTotal"], 65863076 * 1024)
        self.assertEqual(m["MemAvailable"], 40000000 * 1024)
        # anonymous 1 GB + shmem 0 + swap 1 GB; the 1 GB of file-backed pages does not count
        self.assertEqual(R.process_usage(STATUS), 2 * GB)
        self.assertEqual(R.process_usage(STATUS_OLD_KERNEL), 3 * GB)  # falls back to VmRSS + VmSwap
        self.assertEqual(R.parse_kb_fields(""), {})

    def test_unreadable_usage_is_an_error_not_zero(self):
        for bad in ("Name: x\n", "", "VmSwap: 5 kB\n"):
            with self.assertRaises(ValueError):
                R.process_usage(bad)

    def test_cgroup_limit(self):
        self.assertIsNone(R.parse_cgroup_limit("max\n"))
        self.assertIsNone(R.parse_cgroup_limit(None))
        self.assertIsNone(R.parse_cgroup_limit("9223372036854771712\n"))  # v1 "unlimited"
        self.assertEqual(R.parse_cgroup_limit("51539607552\n"), 48 * GB)

    def test_cgroup_files_cover_the_cgroup_and_all_ancestors(self):
        v2 = R.cgroup_limit_files("0::/user.slice/app.slice/run-1.scope\n")
        self.assertEqual(v2, ["/sys/fs/cgroup/user.slice/app.slice/run-1.scope/memory.max",
                              "/sys/fs/cgroup/user.slice/app.slice/memory.max",
                              "/sys/fs/cgroup/user.slice/memory.max", "/sys/fs/cgroup/memory.max"])
        v1 = R.cgroup_limit_files("4:cpu:/x\n3:memory:/a/b\n")
        self.assertEqual(v1, ["/sys/fs/cgroup/memory/a/b/memory.limit_in_bytes",
                              "/sys/fs/cgroup/memory/a/memory.limit_in_bytes",
                              "/sys/fs/cgroup/memory/memory.limit_in_bytes"])

    def test_smallest_finite_limit_wins_over_ancestors(self):
        fake = {
            "/proc/self/cgroup": "0::/a/b\n",
            "/sys/fs/cgroup/a/b/memory.max": "max\n",       # the leaf is unlimited ...
            "/sys/fs/cgroup/a/memory.max": f"{20 * GB}\n",   # ... an ancestor caps at 20 GB
            "/sys/fs/cgroup/memory.max": f"{30 * GB}\n",
        }
        self.assertEqual(R.read_cgroup_limit(read=fake.get), 20 * GB)
        self.assertIsNone(R.read_cgroup_limit(read={"/proc/self/cgroup": "0::/a\n"}.get))
        fake1 = {"/proc/self/cgroup": "5:memory:/m/n\n",
                 "/sys/fs/cgroup/memory/m/n/memory.limit_in_bytes": f"{9 * GB}\n",
                 "/sys/fs/cgroup/memory/m/memory.limit_in_bytes": f"{4 * GB}\n"}
        self.assertEqual(R.read_cgroup_limit(read=fake1.get), 4 * GB)

    def test_total_is_the_smaller_of_ram_and_cgroup(self):
        self.assertEqual(R.effective_total(64 * GB, 48 * GB), 48 * GB)
        self.assertEqual(R.effective_total(64 * GB, 96 * GB), 64 * GB)
        self.assertEqual(R.effective_total(64 * GB, None), 64 * GB)


class TestLimits(unittest.TestCase):
    def test_defaults(self):
        limit, floor = R.default_limits(64 * GB)
        self.assertEqual(limit, int(64 * GB * 0.7))
        self.assertEqual(floor, int(6.4 * GB))  # 10 % of 64 GB is below 8 GB: the smaller one wins
        self.assertEqual(R.default_limits(128 * GB)[1], 8 * GB)
        # under a cgroup cap the limit is 90 % of the cap: 43.2 GB of 48 GB fits Klein (28.4 GB + overhead)
        self.assertEqual(R.default_limits(48 * GB, from_cgroup=True)[0], int(48 * GB * 0.9))
        self.assertGreater(R.default_limits(48 * GB, from_cgroup=True)[0], 33.6 * GB)
        self.assertEqual(R.default_limits(32 * GB)[1], int(3.2 * GB))

    def test_job_keys_override(self):
        self.assertEqual(R.resolve_limits({"max_ram_gb": 20, "min_free_ram_gb": 2.5}, 64 * GB),
                         (20 * GB, int(2.5 * GB)))
        self.assertEqual(R.resolve_limits({"max_ram_gb": 20}, 64 * GB)[1], R.default_limits(64 * GB)[1])
        self.assertEqual(R.resolve_limits({"cuda_device": 1}, 64 * GB), R.default_limits(64 * GB))
        self.assertEqual(R.resolve_limits(None, 64 * GB), R.default_limits(64 * GB))
        self.assertEqual(R.resolve_limits({"min_free_ram_gb": 0}, 64 * GB)[1], 0)

    def test_invalid_values_are_rejected(self):
        for bad in ({"max_ram_gb": 0}, {"max_ram_gb": -1}, {"max_ram_gb": "20"}, {"max_ram_gb": True},
                    {"max_ram_gb": float("nan")}, {"max_ram_gb": float("inf")},
                    {"min_free_ram_gb": -0.5}, {"min_free_ram_gb": "8"}, {"min_free_ram_gb": [1]}):
            with self.assertRaises(ValueError, msg=bad):
                R.resolve_limits(bad, 64 * GB)


class TestDecide(unittest.TestCase):
    def test_ok(self):
        self.assertIsNone(R.decide(10 * GB, 30 * GB, 40 * GB, 8 * GB))
        self.assertIsNone(R.decide(40 * GB, 8 * GB, 40 * GB, 8 * GB))  # exactly at a limit is fine
        self.assertIsNone(R.decide(10 * GB, None, 40 * GB, 8 * GB))     # no MemAvailable: only (a)

    def test_process_limit(self):
        self.assertIn("private memory", R.decide(41 * GB, 30 * GB, 40 * GB, 8 * GB))
        msg = R.decide(41 * GB, 30 * GB, 40 * GB, 8 * GB)
        self.assertIn("41.0 GB", msg)
        self.assertIn("40.0 GB", msg)
        self.assertIn("max_ram_gb", msg)

    def test_free_floor(self):
        msg = R.decide(10 * GB, 7 * GB, 40 * GB, 8 * GB)
        self.assertIn("7.0 GB", msg)
        self.assertIn("min_free_ram_gb", msg)
        self.assertIsNone(R.decide(10 * GB, 0, 40 * GB, 0))  # floor 0 switches (b) off

    def test_process_limit_wins_when_both_trip(self):
        self.assertIn("max_ram_gb", R.decide(50 * GB, 1 * GB, 40 * GB, 8 * GB))


class TestGuardThread(unittest.TestCase):
    def test_trips_once_and_calls_on_breach(self):
        readings = iter([(1 * GB, 30 * GB), (2 * GB, 30 * GB), (45 * GB, 30 * GB), (46 * GB, 30 * GB)])
        hits, done = [], threading.Event()

        def on_breach(msg):
            hits.append(msg)
            done.set()

        g = R.RamGuard(40 * GB, 8 * GB, sampler=lambda: next(readings), on_breach=on_breach, interval=0.001)
        g.start()
        self.assertTrue(done.wait(5))
        g.join(5)
        self.assertEqual(len(hits), 1)
        self.assertIn("max_ram_gb", hits[0])
        self.assertEqual(g.breach, hits[0])
        self.assertFalse(g.is_alive())
        self.assertTrue(g.daemon)

    def test_sampler_errors_do_not_kill_the_thread_but_repeated_ones_stop_the_run(self):
        calls = {"n": 0}

        def sampler():
            calls["n"] += 1
            if calls["n"] <= 3:
                raise OSError("proc hiccup")  # 3 failures in a row: tolerated
            if calls["n"] == 4:
                return 1 * GB, 30 * GB        # recovers: the failure count resets
            raise OSError("gone")             # from now on every poll fails

        hits, done = [], threading.Event()
        g = R.RamGuard(40 * GB, 8 * GB, sampler=sampler, on_breach=lambda m: (hits.append(m), done.set()),
                       interval=0.001)
        g.start()
        self.assertTrue(done.wait(5))
        g.join(5)
        self.assertEqual(len(hits), 1)
        self.assertIn("cannot read memory usage", hits[0])
        self.assertIn("8 failed polls", hits[0])
        self.assertEqual(calls["n"], 4 + 8)

    def test_a_bug_in_the_loop_is_reported_not_swallowed(self):
        hits = []
        g = R.RamGuard(40 * GB, 8 * GB, on_breach=hits.append, interval=0.001)
        g.check_once = mock.Mock(side_effect=RuntimeError("bug"))
        g.start()
        g.join(5)
        self.assertEqual(len(hits), 1)
        self.assertIn("RAM guard failed", hits[0])

    def test_stop(self):
        g = R.RamGuard(40 * GB, 8 * GB, sampler=lambda: (1 * GB, 30 * GB), on_breach=self.fail, interval=0.001)
        g.start()
        g.stop()
        g.join(5)
        self.assertFalse(g.is_alive())

    def test_default_breach_prints_one_line_and_exits_86(self):
        with mock.patch.object(R.os, "_exit") as ex, mock.patch.object(R.sys, "stderr") as err:
            R._die("something")
        ex.assert_called_once_with(86)
        text = "".join(c.args[0] for c in err.write.call_args_list)
        self.assertIn("something", text)
        self.assertEqual(text.strip().count("\n"), 0)
        err.flush.assert_called()


class TestStart(unittest.TestCase):
    def setUp(self):
        R._ACTIVE = None

    def tearDown(self):
        R.stop()

    def test_no_counters_is_a_noop_with_a_warning(self):
        with mock.patch.object(R, "guard_available", return_value=False), mock.patch.object(R.sys, "stderr") as err:
            self.assertIsNone(R.start({"max_ram_gb": 5}))
        text = "".join(c.args[0] for c in err.write.call_args_list)
        self.assertIn("RAM guard is off", text)
        self.assertEqual(text.strip().count("\n"), 0)  # exactly one line

    def test_start_uses_job_limits_and_is_idempotent(self):
        with mock.patch.object(R, "guard_available", return_value=True), \
                mock.patch.object(R, "read_total", return_value=(64 * GB, False)), \
                mock.patch.object(R, "sample", return_value=(1 * GB, 50 * GB)), \
                mock.patch.object(R.sys, "stderr"):
            g = R.start({"max_ram_gb": 12, "min_free_ram_gb": 3})
            self.assertEqual((g.limit, g.floor), (12 * GB, 3 * GB))
            self.assertIs(R.start({"max_ram_gb": 99}), g)

    def test_cgroup_cap_gives_the_90_percent_default(self):
        with mock.patch.object(R, "guard_available", return_value=True), \
                mock.patch.object(R, "read_total", return_value=(48 * GB, True)), \
                mock.patch.object(R, "sample", return_value=(1 * GB, 50 * GB)), \
                mock.patch.object(R.sys, "stderr"):
            g = R.start(None)
            self.assertEqual(g.limit, int(48 * GB * 0.9))

    def test_start_checks_synchronously_before_returning(self):
        hits = []
        with mock.patch.object(R, "guard_available", return_value=True), \
                mock.patch.object(R, "read_total", return_value=(64 * GB, False)), \
                mock.patch.object(R, "sample", return_value=(1 * GB, 2 * GB)), \
                mock.patch.object(R.sys, "stderr"):
            g = R.start(None, on_breach=hits.append)  # 2 GB available < the 6.4 GB floor
        self.assertEqual(len(hits), 1)
        self.assertIn("min_free_ram_gb", hits[0])
        self.assertFalse(g.is_alive())   # the thread never started
        self.assertIsNone(R._ACTIVE)

    def test_start_exits_86_when_the_first_check_fails(self):
        with mock.patch.object(R, "guard_available", return_value=True), \
                mock.patch.object(R, "read_total", return_value=(64 * GB, False)), \
                mock.patch.object(R, "sample", side_effect=OSError("no proc")), \
                mock.patch.object(R.os, "_exit") as ex, mock.patch.object(R.sys, "stderr"):
            R.start(None)
        ex.assert_called_once_with(86)

    def test_start_rejects_bad_job_values(self):
        with mock.patch.object(R, "guard_available", return_value=True), \
                mock.patch.object(R, "read_total", return_value=(64 * GB, False)):
            with self.assertRaises(ValueError):
                R.start({"max_ram_gb": -3})

    def test_real_proc_reads_when_present(self):
        if R.is_windows() or not R.proc_available():
            self.skipTest("no /proc here")
        used, avail = R.sample()
        self.assertGreater(used, 0)
        self.assertGreater(R.read_total()[0], 0)

    def test_guard_available_is_windows_or_proc(self):
        with mock.patch.object(R, "is_windows", return_value=True), mock.patch.object(R, "proc_available", return_value=False):
            self.assertTrue(R.guard_available())
        with mock.patch.object(R, "is_windows", return_value=False), mock.patch.object(R, "proc_available", return_value=True):
            self.assertTrue(R.guard_available())
        with mock.patch.object(R, "is_windows", return_value=False), mock.patch.object(R, "proc_available", return_value=False):
            self.assertFalse(R.guard_available())  # macOS: guard off


class TestWindowsReads(unittest.TestCase):
    def test_commit_headroom_is_the_smaller_number(self):
        self.assertEqual(R.commit_headroom(20 * GB, 6 * GB), 6 * GB)   # commit nearly used up, RAM free
        self.assertEqual(R.commit_headroom(3 * GB, 40 * GB), 3 * GB)
        self.assertEqual(R.commit_headroom(5 * GB, 5 * GB), 5 * GB)

    def test_low_commit_trips_the_floor_even_with_free_ram(self):
        avail = R.commit_headroom(30 * GB, 2 * GB)
        self.assertIn("min_free_ram_gb", R.decide(10 * GB, avail, 40 * GB, 8 * GB))

    def test_windows_sample_and_total_use_the_windows_numbers(self):
        with mock.patch.object(R, "is_windows", return_value=True), \
                mock.patch.object(R, "_win_memory_status", return_value=(64 * GB, 30 * GB, 12 * GB)), \
                mock.patch.object(R, "_win_private_ram", return_value=5 * GB):
            self.assertEqual(R.sample(), (5 * GB, 12 * GB))
            self.assertEqual(R.read_total(), (64 * GB, False))

    def test_windows_read_failure_propagates(self):
        with mock.patch.object(R, "is_windows", return_value=True), \
                mock.patch.object(R, "_win_memory_status", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                R.sample()

    @unittest.skipUnless(R.is_windows(), "Windows only")
    def test_real_windows_reads(self):
        total, avail_phys, avail_page = R._win_memory_status()
        self.assertGreater(total, 0)
        self.assertGreater(avail_phys, 0)
        self.assertGreater(avail_page, 0)
        self.assertGreater(R._win_private_ram(), 0)
        used, avail = R.sample()
        self.assertGreater(used, 0)
        self.assertGreater(avail, 0)
        self.assertGreater(R.read_total()[0], 0)

    @unittest.skipUnless(R.is_windows(), "Windows only")
    def test_failing_api_call_raises_oserror(self):
        k32, MemStatus, Counters = R._win_api()
        fake = mock.Mock()
        fake.GlobalMemoryStatusEx.return_value = 0
        fake.K32GetProcessMemoryInfo.return_value = 0
        with mock.patch.object(R, "_win_api", return_value=(fake, MemStatus, Counters)):
            with self.assertRaises(OSError):
                R._win_memory_status()
            with self.assertRaises(OSError):
                R._win_private_ram()

    @unittest.skipUnless(R.is_windows(), "Windows only")
    def test_older_windows_falls_back_to_private_usage(self):
        _, MemStatus, Counters = R._win_api()
        for long_call_ok in (0, 1):  # the longer structure is refused, or accepted with the field left 0
            sizes = []

            def info(handle, ref, size):
                sizes.append(size)
                ref._obj.PrivateUsage = 7 * GB
                return long_call_ok if len(sizes) == 1 else 1

            fake = mock.Mock()
            fake.K32GetProcessMemoryInfo.side_effect = info
            with mock.patch.object(R, "_win_api", return_value=(fake, MemStatus, Counters)):
                self.assertEqual(R._win_private_ram(), 7 * GB)
            self.assertEqual(sizes, [96, 80])  # sizeof PROCESS_MEMORY_COUNTERS_EX2, then _EX

    def test_unreadable_total_stops_the_run(self):
        hits = []
        with mock.patch.object(R, "guard_available", return_value=True), \
                mock.patch.object(R, "read_total", side_effect=OSError("boom")):
            self.assertIsNone(R.start(None, on_breach=hits.append))
        self.assertEqual(len(hits), 1)
        self.assertIn("total memory", hits[0])

    @unittest.skipUnless(R.guard_available(), "no memory counters here")
    def test_a_mapped_file_counts_only_once_it_is_copied(self):
        # safetensors maps model files copy-on-write; Windows' PrivateUsage would count the whole file here.
        import mmap
        import tempfile

        size = 128 * 1024 ** 2
        with tempfile.TemporaryFile() as f:
            f.write(bytes(range(256)) * (size // 256))
            f.flush()
            base = R.sample()[0]
            with mmap.mmap(f.fileno(), size, access=mmap.ACCESS_COPY) as m:
                self.assertEqual(sum(m[i] for i in range(1, size, 4096)), size // 4096)  # touch every page
                self.assertLess(R.sample()[0] - base, size // 4)
                copy = bytearray(m)
                self.assertGreater(R.sample()[0] - base, size * 3 // 4)
                del copy


class TestCliWiring(unittest.TestCase):
    def _guard(self, argv):
        from mqo import cli

        cli._start_ram_guard(cli.build_parser().parse_args(argv))

    def test_started_for_local_commands_not_for_dry_run_or_vast(self):
        with tempfile.TemporaryDirectory() as d:
            local = Path(d) / "local.json"
            local.write_text(json.dumps({"kind": "job", "local": {"max_ram_gb": 9}}), encoding="utf-8")
            vast = Path(d) / "vast.json"
            vast.write_text(json.dumps({"kind": "job", "target": "vast"}), encoding="utf-8")
            with mock.patch.object(R, "start") as start:
                self._guard(["run", str(local), "--dry-run"])
                self._guard(["run", str(vast)])
                self._guard(["inspect", "x.safetensors"])
                start.assert_not_called()
                self._guard(["run", str(local)])
                start.assert_called_once_with({"max_ram_gb": 9})
                start.reset_mock()
                self._guard(["run", str(vast), "--force-local"])
                self._guard(["calibrate", str(local)])
                self._guard(["build", "r.json", "--model", "m", "--out", "o"])
                self.assertEqual(start.call_count, 3)


if __name__ == "__main__":
    unittest.main()
