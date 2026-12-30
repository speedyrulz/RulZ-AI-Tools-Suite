"""Tests for mqo_run.py. Run: ``python engine/win/test_mqo_run.py`` (ComfyUI's Python, which has safetensors; Windows only).

No GPU and no model is used: the GPU check runs against a fake torch module, the memory guard against tiny limits on
a job that stops before it loads anything. Child processes get CUDA_VISIBLE_DEVICES=-1.
"""
from __future__ import annotations

import json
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
    for key in ("RULZ_EXPECT_GPU", "RULZ_EXPECT_GPU_UUID", "RULZ_GPU_NAME_SHARED", "RULZ_MQO_USER_DIR", "RULZ_SHA_CACHE"):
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


class WatchedRamguard:
    """Install the witness into mqo.ramguard for a test and put the original start back afterwards."""

    def __enter__(self):
        from mqo import ramguard

        self.ramguard = ramguard
        self.saved = ramguard.start, ramguard.sample, ramguard._ACTIVE
        self.saved_started = mqo_run.guard_started
        mqo_run.install_ramguard()
        return ramguard

    def __exit__(self, *exc):
        self.ramguard.start, self.ramguard.sample, self.ramguard._ACTIVE = self.saved
        mqo_run.guard_started = self.saved_started


class EngineGuardTests(unittest.TestCase):
    """What the app relies on from the engine's own guard: it runs on Windows and counts the right memory."""

    def test_the_engine_guards_this_system_with_sane_numbers(self):
        from mqo import ramguard

        self.assertTrue(ramguard.guard_available())
        total, from_cgroup = ramguard.read_total()
        used, avail = ramguard.sample()
        self.assertFalse(from_cgroup)
        self.assertTrue(0 < used < total, (used, total))
        self.assertTrue(0 < avail <= total, (avail, total))

    def test_an_opened_model_file_is_not_counted_as_used_memory(self):
        import numpy as np
        from mqo import ramguard
        from safetensors import safe_open
        from safetensors.numpy import save_file

        size = 512 * 1024 ** 2
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            save_file({"a": np.zeros(size, dtype=np.uint8)}, str(path))
            before = ramguard.sample()[0]
            with safe_open(str(path), framework="np") as f:
                self.assertEqual(list(f.keys()), ["a"])
                opened = ramguard.sample()[0]
            self.assertLess(opened - before, size // 4)

    def test_private_memory_is_counted(self):
        from mqo import ramguard

        before = ramguard.sample()[0]
        block = bytearray(256 * 1024 ** 2)
        for i in range(0, len(block), 4096):
            block[i] = 1
        self.assertGreater(ramguard.sample()[0] - before, 200 * 1024 ** 2)
        del block


class WitnessInstallTests(unittest.TestCase):
    def test_the_engines_readers_are_left_alone(self):
        with WatchedRamguard() as ramguard:
            self.assertEqual(ramguard.sample.__module__, "mqo.ramguard")
            self.assertEqual(ramguard.read_total.__module__, "mqo.ramguard")

    def test_missing_guard_refuses_with_88(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = run_code("""
                import mqo_run
                from mqo import ramguard
                del ramguard.start
                mqo_run.main(["--version"])
            """, tmp)
        self.assertEqual(r.returncode, 88, r.stderr)
        self.assertIn("mqo_run: engine ramguard changed, refusing to run", r.stderr)

    def test_guard_starts_through_the_engine(self):
        with WatchedRamguard() as ramguard:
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

        with WatchedRamguard() as ramguard:
            ramguard.sample = broken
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

        with WatchedRamguard() as ramguard:
            ramguard.sample = broken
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
        import mqo

        self.assertIn(f"mqo {mqo.__version__}", r.stdout)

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
            r = self.drive(tmp, "ramguard.read_total = lambda: (0, False)\n", ["run", self.job(tmp)])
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

    def test_a_torch_without_uuid_is_refused_when_two_cards_share_the_name(self):
        want = "GPU-11111111-2222-3333-4444-555555555555"
        r = self.drive(RULZ_EXPECT_GPU="RTX 3090", RULZ_EXPECT_GPU_UUID=want, RULZ_GPU_NAME_SHARED="1",
                       FAKE_GPU_NAME="RTX 3090", FAKE_GPU_UUID="NO_ATTR")
        self.assertEqual(r.returncode, 87, r.stderr)
        self.assertIn("got RTX 3090, a name two cards share, without the ID that tells them apart", r.stderr)
        ok = self.drive(RULZ_EXPECT_GPU="RTX 3090", RULZ_EXPECT_GPU_UUID=want, RULZ_GPU_NAME_SHARED="1",
                        FAKE_GPU_NAME="RTX 3090", FAKE_GPU_UUID=want)
        self.assertEqual(ok.returncode, 0, ok.stderr)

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


class ShaCacheTests(unittest.TestCase):
    """The app's checksum of the model reaches build.build_model for ``build`` only, and the engine still checks it."""

    def sha_cache_of(self, argv, cache, **kwargs):
        from mqo import build

        seen = []

        def build_model(recipe, model_path, out_path, *, sha_cache=None):
            seen.append(sha_cache)

        saved, build.build_model = build.build_model, build_model
        try:
            mqo_run.install_sha_cache(argv, cache)
            build.build_model("r", "m", "o", **kwargs)
        finally:
            build.build_model = saved
        return seen[0]

    def test_only_a_build_with_the_variable_gets_it(self):
        self.assertEqual(self.sha_cache_of(["build", "r.json"], "c.json"), "c.json")
        self.assertIsNone(self.sha_cache_of(["build", "r.json"], None))
        self.assertIsNone(self.sha_cache_of(["build", "r.json"], ""))
        self.assertIsNone(self.sha_cache_of(["verify", "job.json"], "c.json"))
        self.assertEqual(self.sha_cache_of(["build", "r.json"], "c.json", sha_cache="own"), "own")

    def test_an_engine_without_the_argument_is_left_alone(self):
        from mqo import build

        def build_model(recipe, model_path, out_path):
            return "built"

        saved, build.build_model = build.build_model, build_model
        try:
            mqo_run.install_sha_cache(["build"], "c.json")
            self.assertIs(build.build_model, build_model)
        finally:
            build.build_model = saved

    def test_the_file_as_the_app_writes_it_saves_the_hash_until_the_model_changes(self):
        from mqo.inspect_model import file_sha256

        with tempfile.TemporaryDirectory() as tmp:
            model, cache = Path(tmp) / "m \u00e9.safetensors", Path(tmp) / "model.sha256.json"
            model.write_bytes(b"x" * 100)
            st = model.stat()
            # winEngine.ts shaCacheText. The digest is not the real one, so the answer shows where it came from.
            cache.write_text(f'{{"path": {json.dumps(str(model), ensure_ascii=False)}, "size": {st.st_size}, '
                             f'"mtime_ns": {st.st_mtime_ns}, "sha256": "{"c" * 64}"}}\n', encoding="utf-8")
            self.assertEqual(file_sha256(model, cache), "c" * 64)
            os.utime(model, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
            self.assertNotEqual(file_sha256(model, cache), "c" * 64)


class RentalStopTest(unittest.TestCase):
    """A stop of a rental before the machine exists (tests/rental has the whole run with real processes)."""

    DRIVER = """
        import signal
        import mqo_run
        from mqo.remote import vast
        def create(*args):
            print("RENTED", flush=True)
        vast._create_instance = create
        def run_vast(where):
            print("begun", flush=True)
            if where == "in the run":
                try:
                    signal.raise_signal(signal.SIGINT)
                except KeyboardInterrupt:
                    print("swallowed", flush=True)
            vast._create_instance()
        vast.run_vast = run_vast
        stop = mqo_run.RentalStop()
        stop.install()
        where = {where!r}
        if where == "while importing":
            try:
                signal.raise_signal(signal.SIGINT)
            except:
                pass
        try:
            vast.run_vast(where)
        except KeyboardInterrupt:
            print("stopped", flush=True)
    """

    def run_driver(self, where):
        with tempfile.TemporaryDirectory() as tmp:
            return run_code(self.DRIVER.replace("{where!r}", repr(where)), tmp)

    def test_a_swallowed_stop_never_rents(self):
        r = self.run_driver("never")
        self.assertEqual((r.returncode, r.stdout.split()), (0, ["begun", "RENTED"]), r.stderr)
        r = self.run_driver("while importing")
        self.assertEqual((r.returncode, r.stdout), (130, ""), r.stderr)
        r = self.run_driver("in the run")
        self.assertEqual((r.returncode, r.stdout.split()), (0, ["begun", "swallowed", "stopped"]), r.stderr)

    MARKS = """
        import signal
        import mqo_run
        from mqo.remote import vast
        case = {case!r}
        def create(*args):
            print("called", file=__import__("sys").stderr, flush=True)
            if case == "id":
                return 5001
            if case == "stopped":
                signal.raise_signal(signal.SIGINT)
            raise {"refused": RuntimeError("Vast refused the rental request"),
                   "unclear": RuntimeError("Vast create response was unclear and no instance labelled x was found"),
                   "other": ValueError("Vast refused the rental request")}[case]
        vast._create_instance = create
        vast.run_vast = lambda: print("returned", vast._create_instance(), flush=True)
        stop = mqo_run.RentalStop()
        stop.install()
        stop.asked = case == "stopped before"
        try:
            vast.run_vast()
        except (RuntimeError, ValueError, KeyboardInterrupt) as exc:
            print(type(exc).__name__, flush=True)
    """

    def test_the_marks_around_the_request(self):
        for case, out, marks in (
                ("id", "returned 5001", ["RULZ_RENT_ASKED", "called", "RULZ_RENT_ID 5001"]),
                ("refused", "RuntimeError", ["RULZ_RENT_ASKED", "called", "RULZ_RENT_REFUSED"]),
                ("unclear", "RuntimeError", ["RULZ_RENT_ASKED", "called"]),
                ("other", "ValueError", ["RULZ_RENT_ASKED", "called"]),
                ("stopped", "KeyboardInterrupt", ["RULZ_RENT_ASKED", "called"]),
                ("stopped before", "KeyboardInterrupt", [])):
            with self.subTest(case), tempfile.TemporaryDirectory() as tmp:
                r = run_code(self.MARKS.replace("{case!r}", repr(case)), tmp)
                self.assertEqual((r.returncode, r.stdout.strip(), r.stderr.splitlines()), (0, out, marks))

    def test_a_mark_after_an_unfinished_line_has_a_line_of_its_own(self):
        create = '            print("called", file=__import__("sys").stderr, flush=True)\n'
        run = "            vast.run_vast()\n"
        half = '            __import__("sys").stderr.write("loading 40%")\n'
        self.assertEqual((self.MARKS.count(create), self.MARKS.count(run)), (1, 1))
        for case, answer in (("id", "RULZ_RENT_ID 5001"), ("refused", "RULZ_RENT_REFUSED")):
            with self.subTest(case), tempfile.TemporaryDirectory() as tmp:
                code = self.MARKS.replace(create, half).replace(run, half + run).replace("{case!r}", repr(case))
                r = run_code(code, tmp)
                self.assertEqual((r.returncode, r.stderr.splitlines()),
                                 (0, ["loading 40%", "RULZ_RENT_ASKED", "loading 40%", answer]))

    def test_a_stderr_that_breaks_after_the_request_keeps_the_number_for_the_engine(self):
        create = '            print("called", file=__import__("sys").stderr, flush=True)\n'
        breaks = ('            def broken(text):\n                raise RuntimeError("reentrant call")\n'
                  '            __import__("sys").stderr.write = broken\n')
        self.assertEqual(self.MARKS.count(create), 1)
        with tempfile.TemporaryDirectory() as tmp:
            r = run_code(self.MARKS.replace(create, breaks).replace("{case!r}", repr("id")), tmp)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "returned 5001"), r.stderr)

    def test_the_refusal_is_the_engines_own(self):
        """The text stands for "nothing was rented": only _create_instance raises it, before it looks for a machine."""
        import inspect

        from mqo.remote import vast
        said = "raise RentalRefused("   # its text is REFUSED: see the answers below
        source, create = inspect.getsource(vast), inspect.getsource(vast._create_instance)
        self.assertEqual((source.count(mqo_run.REFUSED), source.count(said), create.count(said)), (1, 2, 2))
        self.assertLess(create.rindex(said), create.index("_find_by_label"))

        class Answer:
            def __init__(self, status):
                self.status_code = status

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError("HTTP")

            def json(self):
                return {"success": False}
        saved = vast.requests.request
        try:
            for status in (400, 200):   # refused by its status, and by its answer
                vast.requests.request = lambda *a, status=status, **k: Answer(status)
                with self.assertRaises(RuntimeError) as caught:
                    vast._create_instance({"id": 1}, {}, "mqo-x", "made-up")
                self.assertEqual(str(caught.exception), mqo_run.REFUSED)
        finally:
            vast.requests.request = saved

    def test_is_rental(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp) / "job.json"
            for value, expected in (({"target": "vast"}, True), ({"target": "local"}, False), ([], False), (None, False)):
                job.write_text(json.dumps(value) if value is not None else "{", encoding="utf-8")
                self.assertIs(mqo_run.is_rental(["run", str(job)]), expected)
            job.write_text('{"target": "vast"}', encoding="utf-8")
            self.assertTrue(mqo_run.is_rental(["run", "--dry-run", str(job)]))
            for argv in ([], ["run"], ["run", str(job), "--force-local"], ["calibrate", str(job)], ["run", str(job) + "x"]):
                self.assertFalse(mqo_run.is_rental(argv), argv)


if __name__ == "__main__":
    unittest.main(verbosity=2)
