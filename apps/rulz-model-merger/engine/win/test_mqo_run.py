"""Tests for mqo_run.py. Run: ``python engine/win/test_mqo_run.py`` (any Python 3.12 with psutil; Windows only).

No GPU and no model is used: the GPU check runs against a fake torch module, the memory guard against tiny limits on
a job that stops before it loads anything. Child processes get CUDA_VISIBLE_DEVICES=-1.
"""
from __future__ import annotations

import json
import mmap
import os
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path

WIN_DIR = Path(__file__).resolve().parent
ENGINE_DIR = WIN_DIR.parent
SCRIPT = WIN_DIR / "mqo_run.py"
GB = 1024 ** 3

if sys.platform != "win32":
    raise SystemExit("test_mqo_run.py runs on Windows only")

sys.path.insert(0, str(ENGINE_DIR))
sys.path.insert(0, str(WIN_DIR))
import mqo_run  # noqa: E402


def child_env(**extra) -> dict:
    env = dict(os.environ)
    for key in ("RULZ_EXPECT_GPU", "RULZ_MQO_USER_DIR"):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES="-1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    env.update(extra)
    return env


def run_wrapper(args, cwd, **env) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=cwd, env=child_env(**env), capture_output=True,
                          text=True, encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL)


def run_code(code: str, cwd, **env) -> subprocess.CompletedProcess:
    """Run a small driver (written to a file in ``cwd``) that imports mqo_run from this folder."""
    driver = Path(cwd) / "driver.py"
    header = f"import sys\nsys.path.insert(0, {str(ENGINE_DIR)!r})\nsys.path.insert(0, {str(WIN_DIR)!r})\n"
    driver.write_text(header + textwrap.dedent(code), encoding="utf-8")
    return subprocess.run([sys.executable, str(driver)], cwd=cwd, env=child_env(**env), capture_output=True,
                          text=True, encoding="utf-8", timeout=120, stdin=subprocess.DEVNULL)


class PatchedRamguard:
    """Install the Windows readers into mqo.ramguard for a test and put the originals back afterwards."""

    def __enter__(self):
        from mqo import ramguard

        self.ramguard = ramguard
        self.saved = {n: getattr(ramguard, n) for n in (*mqo_run.RAMGUARD_NAMES, "start")}
        self.saved_active = ramguard._ACTIVE
        self.saved_started = mqo_run.guard_started
        self.saved_commit = mqo_run.commit_headroom
        mqo_run.install_ramguard()
        return ramguard

    def __exit__(self, *exc):
        for name, fn in self.saved.items():
            setattr(self.ramguard, name, fn)
        self.ramguard._ACTIVE = self.saved_active
        mqo_run.guard_started = self.saved_started
        mqo_run.commit_headroom = self.saved_commit


class SampleTests(unittest.TestCase):
    def test_sample_numbers_are_sane(self):
        import psutil

        used, avail = mqo_run.sample()
        total, from_cgroup = mqo_run.read_total()
        vm = psutil.virtual_memory()
        self.assertFalse(from_cgroup)
        self.assertEqual(total, vm.total)
        self.assertTrue(0 < used < total, (used, total))
        self.assertTrue(0 < avail <= vm.available + 256 * 1024 ** 2, (avail, vm.available))
        self.assertGreater(mqo_run.commit_headroom(), 0)
        self.assertTrue(mqo_run.proc_available())

    def test_available_is_the_smaller_of_ram_and_commit(self):
        import psutil

        saved = mqo_run.commit_headroom
        try:
            mqo_run.commit_headroom = lambda: 1234
            self.assertEqual(mqo_run.sample()[1], 1234)
            mqo_run.commit_headroom = lambda: 1 << 60
            self.assertLessEqual(mqo_run.sample()[1], psutil.virtual_memory().available + 256 * 1024 ** 2)
        finally:
            mqo_run.commit_headroom = saved

    def test_usage_grows_with_private_memory_but_not_with_a_mapped_file(self):
        before = mqo_run.process_usage()
        block = bytearray(256 * 1024 ** 2)
        for i in range(0, len(block), 4096):
            block[i] = 1
        after_private = mqo_run.process_usage()
        self.assertGreater(after_private - before, 200 * 1024 ** 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "map.bin"
            with open(path, "wb") as fh:
                fh.truncate(256 * 1024 ** 2)
            with open(path, "r+b") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                total = 0
                for i in range(0, len(mm), 4096):
                    total += mm[i]
                after_map = mqo_run.process_usage()
            self.assertLess(after_map - after_private, 64 * 1024 ** 2)
        del block


class PatchTests(unittest.TestCase):
    def test_patch_replaces_the_three_readers(self):
        with PatchedRamguard() as ramguard:
            self.assertIs(ramguard.proc_available, mqo_run.proc_available)
            self.assertIs(ramguard.read_total, mqo_run.read_total)
            self.assertIs(ramguard.sample, mqo_run.sample)
            self.assertTrue(ramguard.proc_available())
        from mqo import ramguard as restored

        self.assertFalse(restored.proc_available())  # /proc does not exist here: the engine's own reader again

    def test_missing_name_refuses_with_88(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = run_code("""
                import mqo_run
                from mqo import ramguard
                del ramguard.sample
                mqo_run.main(["--version"])
            """, tmp)
        self.assertEqual(r.returncode, 88, r.stderr)
        self.assertIn("mqo_run: engine ramguard changed, refusing to run", r.stderr)

    def test_guard_starts_through_the_engine_with_windows_numbers(self):
        with PatchedRamguard() as ramguard:
            seen = []
            g = ramguard.start({"max_ram_gb": 1000, "min_free_ram_gb": 0}, on_breach=seen.append)
            try:
                self.assertIsNotNone(g)
                self.assertEqual(seen, [])
            finally:
                ramguard.stop()

    def test_read_failure_eight_times_is_a_breach(self):
        def broken():
            raise OSError("no answer")

        with PatchedRamguard() as ramguard:
            mqo_run.commit_headroom = broken
            guard = ramguard.RamGuard(10 * GB, 0, on_breach=lambda m: None)
            for _ in range(ramguard.MAX_FAILED_POLLS - 1):
                self.assertIsNone(guard.check_once())
            msg = guard.check_once()
            self.assertIsNotNone(msg)
            self.assertIn("cannot read memory usage (8 failed polls in a row", msg)
            self.assertIn("no answer", msg)

    def test_first_check_fails_at_once_when_the_numbers_cannot_be_read(self):
        def broken():
            raise OSError("no answer")

        with PatchedRamguard() as ramguard:
            mqo_run.commit_headroom = broken
            seen = []
            ramguard.start({"max_ram_gb": 1000}, on_breach=seen.append)
            self.assertEqual(len(seen), 1)
            self.assertIn("cannot read memory usage", seen[0])


class WrapperRunTests(unittest.TestCase):
    def write_job(self, tmp, local) -> Path:
        job = Path(tmp) / "job.json"
        job.write_text(json.dumps({"local": local}), encoding="utf-8")
        return job

    def test_version_runs_like_python_dash_m(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = run_wrapper(["--version"], tmp)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("mqo 0.1.0", r.stdout)

    def test_exit_code_is_the_engines(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "nothing.safetensors")
            ours = run_wrapper(["inspect", missing], tmp)
            env = child_env(PYTHONPATH=str(ENGINE_DIR))
            plain = subprocess.run([sys.executable, "-m", "mqo", "inspect", missing], cwd=tmp, env=env,
                                   capture_output=True, text=True, encoding="utf-8", timeout=120,
                                   stdin=subprocess.DEVNULL)
        self.assertNotEqual(ours.returncode, 0)
        self.assertEqual(ours.returncode, plain.returncode)

    def test_process_limit_breach_exits_86(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = self.write_job(tmp, {"max_ram_gb": 0.001})
            r = run_wrapper(["run", str(job)], tmp)
        self.assertEqual(r.returncode, 86, r.stderr)
        self.assertIn("RAM guard stopped the run (exit 86)", r.stderr)
        self.assertIn("local.max_ram_gb", r.stderr)

    def test_free_memory_floor_breach_exits_86(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = self.write_job(tmp, {"max_ram_gb": 100000, "min_free_ram_gb": 100000})
            r = run_wrapper(["run", str(job)], tmp)
        self.assertEqual(r.returncode, 86, r.stderr)
        self.assertIn("below the floor", r.stderr)
        self.assertIn("local.min_free_ram_gb", r.stderr)

    def test_guard_prints_its_line_and_never_says_it_is_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = self.write_job(tmp, {"max_ram_gb": 100000, "min_free_ram_gb": 0})
            r = run_wrapper(["run", str(job)], tmp)
        self.assertNotEqual(r.returncode, 86, r.stderr)
        self.assertIn("RAM guard: stop at", r.stderr)
        self.assertNotIn("RAM guard is off", r.stderr)
        # The app's witness: one marker on stderr, never on stdout, after the engine's own line.
        marker = [l for l in r.stderr.splitlines() if l.startswith("RULZ_GUARD_OK ")]
        self.assertEqual(len(marker), 1, r.stderr)
        self.assertRegex(marker[0], r"^RULZ_GUARD_OK limit=\d+ floor=0$")
        self.assertEqual(int(marker[0].split()[1].split("=")[1]), 100000 * GB)
        self.assertLess(r.stderr.index("RAM guard: stop at"), r.stderr.index("RULZ_GUARD_OK"))
        self.assertNotIn("RULZ_GUARD_OK", r.stdout)


class GuardWitnessTests(unittest.TestCase):
    """The wrapper, not the engine's wording, decides whether a guarded command may count."""

    def job(self, tmp, **data) -> str:
        job = Path(tmp) / "job.json"
        job.write_text(json.dumps({"local": {"max_ram_gb": 100000, "min_free_ram_gb": 0}, **data}), encoding="utf-8")
        return str(job)

    def drive(self, tmp, setup: str, argv) -> subprocess.CompletedProcess:
        return run_code("import mqo_run\nfrom mqo import cli, ramguard\n" + textwrap.dedent(setup) +
                        f"\nimport sys\nsys.exit(mqo_run.main({argv!r}))\n", tmp)

    def test_start_returning_none_exits_88(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.drive(tmp, "mqo_run.read_total = lambda: (0, False)\n", ["run", self.job(tmp)])
        self.assertEqual(r.returncode, 88, r.stderr)
        self.assertIn("RAM guard is off", r.stderr)
        self.assertIn("mqo_run: memory guard did not start", r.stderr)
        self.assertNotIn("RULZ_GUARD_OK", r.stderr)

    def test_guarded_command_that_never_starts_the_guard_exits_88_not_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            setup = "cli._start_ram_guard = lambda args: None\ncli.cmd_run = lambda args: 0\n"
            r = self.drive(tmp, setup, ["run", self.job(tmp)])
        self.assertEqual(r.returncode, 88, r.stderr)
        self.assertIn("mqo_run: memory guard did not start (the engine ended with exit code 0)", r.stderr)

    def test_a_cli_that_failed_by_itself_keeps_its_code_and_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{ not json", encoding="utf-8")
            r = self.drive(tmp, "", ["run", str(bad)])
            failed = self.drive(tmp, "cli._start_ram_guard = lambda args: None\ncli.cmd_run = lambda args: 3\n", ["run", self.job(tmp)])
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("mqo: error:", r.stderr)
        self.assertNotIn("memory guard did not start", r.stderr)
        self.assertEqual(failed.returncode, 3, failed.stderr)
        self.assertNotIn("memory guard did not start", failed.stderr)

    def test_a_fake_guard_line_on_stdout_gives_no_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            setup = ("cli._start_ram_guard = lambda args: None\n"
                     "def fake(args):\n"
                     "    print('[mqo] RAM guard: stop at 1.0 GB used by mqo or under 0.0 GB available')\n"
                     "    print('RULZ_GUARD_OK limit=1 floor=0')\n"
                     "    return 0\n"
                     "cli.cmd_run = fake\n")
            r = self.drive(tmp, setup, ["run", self.job(tmp)])
        self.assertEqual(r.returncode, 88, r.stderr)
        self.assertNotIn("RULZ_GUARD_OK", r.stderr)

    def test_guard_started_keeps_the_engines_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.drive(tmp, "cli.cmd_run = lambda args: 0\n", ["run", self.job(tmp)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("RULZ_GUARD_OK limit=", r.stderr)

    def test_commands_without_models_are_not_held_to_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            setup = "cli._start_ram_guard = lambda args: None\ncli.cmd_run = lambda args: 0\n"
            dry = self.drive(tmp, setup, ["run", self.job(tmp), "--dry-run"])
            vast = self.drive(tmp, setup, ["run", self.job(tmp, target="vast")])
            forced = self.drive(tmp, setup, ["run", self.job(tmp, target="vast"), "--force-local"])
            version = self.drive(tmp, "", ["--version"])
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertEqual(vast.returncode, 0, vast.stderr)
        self.assertEqual(forced.returncode, 88, forced.stderr)
        self.assertEqual(version.returncode, 0, version.stderr)

    def test_guard_required_mirrors_the_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = self.job(tmp)
            vast = str(Path(tmp) / "vast.json")
            Path(vast).write_text(json.dumps({"target": "vast"}), encoding="utf-8")
            self.assertTrue(mqo_run.guard_required(["run", job]))
            self.assertTrue(mqo_run.guard_required(["verify", job, "--recipe", "r.json"]))
            self.assertTrue(mqo_run.guard_required(["run", vast, "--force-local"]))
            self.assertTrue(mqo_run.guard_required(["run", str(Path(tmp) / "missing.json")]))
            self.assertFalse(mqo_run.guard_required(["run", vast]))
            self.assertFalse(mqo_run.guard_required(["run", job, "--dry-run"]))
            self.assertFalse(mqo_run.guard_required(["--version"]))
            self.assertFalse(mqo_run.guard_required(["inspect", job]))
            self.assertFalse(mqo_run.guard_required(["no-such-command"]))


class ComfyEnvTests(unittest.TestCase):
    DRIVER = """
        import json, os, sys, types
        import mqo_run
        from mqo import comfy_env
        calls = []

        def original(root, device="cpu", *, init_nodes=False, load_custom_nodes=False, extra_args=()):
            calls.append({"root": root, "device": device, "extra_args": list(extra_args)})

        comfy_env.setup = original
        name = os.environ.get("FAKE_GPU_NAME")
        uuid = os.environ.get("FAKE_GPU_UUID")

        class FakeUuid:  # torch's uuid object prints as the bare hex form
            def __str__(self):
                return uuid

        def props(i):
            if uuid == "NO_PROPS":
                raise AttributeError("get_device_properties")
            return types.SimpleNamespace(name=name) if uuid in (None, "NO_ATTR") else types.SimpleNamespace(name=name, uuid=FakeUuid())

        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: name is not None,
            get_device_name=lambda i: name + "  ",
            get_device_properties=props,
        )
        sys.modules["torch"] = torch
        mqo_run.install_comfy_env(os.environ.get("RULZ_EXPECT_GPU"), os.environ.get("RULZ_MQO_USER_DIR"), os.environ.get("RULZ_EXPECT_GPU_UUID"))
        comfy_env.setup("root", %s, extra_args=["--x"])
        print(json.dumps(calls))
    """

    def drive(self, device="'0'", **env):
        with tempfile.TemporaryDirectory() as tmp:
            return run_code(self.DRIVER % device, tmp, **env)

    def test_wrong_gpu_exits_87(self):
        r = self.drive(RULZ_EXPECT_GPU="NVIDIA GeForce RTX 5060 Ti", FAKE_GPU_NAME="NVIDIA GeForce RTX 3090")
        self.assertEqual(r.returncode, 87, r.stderr)
        self.assertIn("mqo_run: wrong GPU: expected NVIDIA GeForce RTX 5060 Ti, got NVIDIA GeForce RTX 3090", r.stderr)
        self.assertEqual(r.stdout.strip(), "")

    def test_no_cuda_device_exits_87(self):
        r = self.drive(RULZ_EXPECT_GPU="NVIDIA GeForce RTX 5060 Ti")
        self.assertEqual(r.returncode, 87, r.stderr)
        self.assertIn("wrong GPU: expected NVIDIA GeForce RTX 5060 Ti, got no CUDA device", r.stderr)

    def test_matching_gpu_goes_on_and_name_is_compared_stripped(self):
        r = self.drive(RULZ_EXPECT_GPU="  NVIDIA GeForce RTX 5060 Ti ", FAKE_GPU_NAME="NVIDIA GeForce RTX 5060 Ti")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)[0]["device"], "0")

    def test_same_name_other_card_is_told_apart_by_uuid(self):
        want = "GPU-11111111-2222-3333-4444-555555555555"
        same = self.drive(RULZ_EXPECT_GPU="RTX 3090", RULZ_EXPECT_GPU_UUID=want, FAKE_GPU_NAME="RTX 3090",
                          FAKE_GPU_UUID="11111111-2222-3333-4444-555555555555")
        other = self.drive(RULZ_EXPECT_GPU="RTX 3090", RULZ_EXPECT_GPU_UUID=want, FAKE_GPU_NAME="RTX 3090",
                           FAKE_GPU_UUID="66666666-7777-8888-9999-aaaaaaaaaaaa")
        self.assertEqual(same.returncode, 0, same.stderr)
        self.assertNotIn("name only", same.stderr)
        self.assertEqual(other.returncode, 87, other.stderr)
        self.assertIn("mqo_run: wrong GPU: expected RTX 3090 (" + want + "), got RTX 3090 (GPU-66666666-7777-8888-9999-aaaaaaaaaaaa)", other.stderr)
        self.assertEqual(other.stdout.strip(), "")

    def test_a_torch_without_uuid_falls_back_to_the_name_and_says_so(self):
        for fake in ("NO_ATTR", "NO_PROPS", "<torch._C._CUuuid object at 0x1>"):
            r = self.drive(RULZ_EXPECT_GPU="RTX 3090", RULZ_EXPECT_GPU_UUID="GPU-11111111-2222-3333-4444-555555555555",
                           FAKE_GPU_NAME="RTX 3090", FAKE_GPU_UUID=fake)
            self.assertEqual(r.returncode, 0, (fake, r.stderr))
            self.assertIn("mqo_run: this torch does not report the card's UUID; the GPU was checked by its name only", r.stderr)
        # the name is still checked
        r = self.drive(RULZ_EXPECT_GPU="RTX 3090", RULZ_EXPECT_GPU_UUID="GPU-11111111-2222-3333-4444-555555555555",
                       FAKE_GPU_NAME="RTX 4090", FAKE_GPU_UUID="NO_ATTR")
        self.assertEqual(r.returncode, 87, r.stderr)

    def test_uuid_key_forms(self):
        k = "11111111222233334444555555555555"
        self.assertEqual(mqo_run.uuid_key("GPU-11111111-2222-3333-4444-555555555555"), k)
        self.assertEqual(mqo_run.uuid_key(" 11111111-2222-3333-4444-555555555555 "), k)
        self.assertEqual(mqo_run.uuid_key(bytes.fromhex(k)), k)
        self.assertEqual(mqo_run.uuid_key(types.SimpleNamespace(bytes=bytes.fromhex(k))), k)  # torch's _CUuuid
        self.assertEqual(mqo_run.uuid_key(types.SimpleNamespace(bytes=list(bytes.fromhex(k)))), k)  # .bytes as ints
        self.assertIsNone(mqo_run.uuid_key("GPU-xyz"))
        self.assertIsNone(mqo_run.uuid_key(None))

    def test_cpu_run_is_not_checked(self):
        r = self.drive(device="'cpu'", RULZ_EXPECT_GPU="NVIDIA GeForce RTX 5060 Ti", FAKE_GPU_NAME="something else")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_gpu_given_as_keyword_is_checked_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = self.DRIVER.replace('comfy_env.setup("root", %s,', 'comfy_env.setup("root", device=0,') % ()
            r = run_code(code, tmp, RULZ_EXPECT_GPU="A", FAKE_GPU_NAME="B")
        self.assertEqual(r.returncode, 87, r.stderr)

    def test_no_env_means_setup_is_left_alone(self):
        r = self.drive()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)[0]["extra_args"], ["--x"])

    def test_user_directory_is_injected_and_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            user = os.path.join(tmp, "job", "comfy-user")
            r = run_code(self.DRIVER % "'cpu'", tmp, RULZ_MQO_USER_DIR=user)
            self.assertEqual(r.returncode, 0, r.stderr)
            args = json.loads(r.stdout)[0]["extra_args"]
            self.assertEqual(args, ["--x", "--user-directory", user])
            self.assertTrue(os.path.isdir(user))

    def test_user_directory_not_added_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = self.DRIVER.replace('extra_args=["--x"]', 'extra_args=["--user-directory", "D:/mine"]') % "'cpu'"
            r = run_code(code, tmp, RULZ_MQO_USER_DIR=os.path.join(tmp, "u"))
        self.assertEqual(json.loads(r.stdout)[0]["extra_args"], ["--user-directory", "D:/mine"])

    def test_missing_setup_refuses_with_88(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = run_code("""
                import mqo_run
                from mqo import comfy_env
                del comfy_env.setup
                mqo_run.install_comfy_env("x", None)
            """, tmp)
        self.assertEqual(r.returncode, 88, r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
