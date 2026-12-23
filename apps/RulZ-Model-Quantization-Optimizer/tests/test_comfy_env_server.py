"""Headless server setup without importing a real ComfyUI installation."""

import asyncio
import contextlib
import io
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest import mock

from mqo import comfy_env


class HeadlessServerTests(unittest.TestCase):
    def setUp(self):
        self.state = mock.patch.dict(comfy_env._STATE, root=str(Path("/fake")), device="cpu", nodes=False,
                                     custom_nodes=False)
        self.state.start()
        self.server_state = mock.patch.object(comfy_env, "_server", None)
        self.server_state.start()
        self.server = types.ModuleType("server")
        self.server.PromptServer = type("PromptServer", (), {})
        self.nodes = types.ModuleType("nodes")
        self.observed = []

        async def init_extra_nodes(**kwargs):
            self.observed.append((self.server.PromptServer.instance, kwargs))

        self.nodes.init_extra_nodes = init_extra_nodes
        self.modules = mock.patch.dict(sys.modules, {"server": self.server, "nodes": self.nodes})
        self.modules.start()
        self.addCleanup(self.state.stop)
        self.addCleanup(self.server_state.stop)
        self.addCleanup(self.modules.stop)

    def test_setup_installs_once_before_nodes(self):
        comfy_env.setup("/fake", init_nodes=True, load_custom_nodes=True)
        stub = self.server.PromptServer.instance
        self.assertIs(self.observed[0][0], stub)
        self.assertTrue(self.observed[0][1]["init_custom_nodes"])
        comfy_env.setup("/fake", init_nodes=True)
        self.assertIs(self.server.PromptServer.instance, stub)
        self.assertEqual(len(self.observed), 1)

    def test_existing_instance_is_preserved(self):
        existing = object()
        self.server.PromptServer.instance = existing
        comfy_env.setup("/fake", init_nodes=True)
        self.assertIs(self.observed[0][0], existing)
        self.assertIs(comfy_env._server, existing)

    def test_stub_interfaces(self):
        comfy_env.setup("/fake", init_nodes=True)
        stub = self.server.PromptServer.instance

        @stub.routes.post("/x")
        async def handler(request):
            pass

        self.assertEqual(len(list(stub.routes)), 1)
        self.assertEqual(stub.prompt_queue.get_current_queue(), ([], []))
        self.assertEqual(stub.prompt_queue.get_tasks_remaining(), 0)
        self.assertIsNone(stub.send_sync("x", {}, stub.client_id))
        self.assertIsNone(stub.unknown("x"))
        with self.assertRaises(AttributeError):
            getattr(stub, "__missing__")
        with self.assertRaises(AttributeError):
            getattr(stub.prompt_queue, "__missing__")

        async def sends():
            self.assertIsNone(await stub.send("x", {}))
            self.assertIsNone(await stub.send_json("x", {}))

        asyncio.run(sends())
        thread = threading.Thread(target=stub.send_sync, args=("x", {}, None))
        thread.start()
        thread.join()

    def test_failed_server_import_does_not_break_setup(self):
        async def init_extra_nodes(**kwargs):
            self.observed.append(kwargs)

        self.nodes.init_extra_nodes = init_extra_nodes
        with mock.patch.dict(sys.modules, {"server": None}), contextlib.redirect_stderr(io.StringIO()) as err:
            comfy_env.setup("/fake", init_nodes=True)
        self.assertEqual(len(err.getvalue().splitlines()), 1)
        self.assertEqual(len(self.observed), 1)
        self.assertIsInstance(comfy_env._server, comfy_env._StubServer)

    def test_runner_uses_installed_instance(self):
        from mqo.calibrate import WorkflowRunner

        comfy_env.setup("/fake", init_nodes=True)
        execution = types.ModuleType("execution")
        execution.CacheType = types.SimpleNamespace(CLASSIC=object())
        execution.PromptExecutor = mock.Mock()
        folders = types.ModuleType("folder_paths")
        folders.set_output_directory = mock.Mock()
        folders.set_temp_directory = mock.Mock()
        with mock.patch.dict(sys.modules, {"execution": execution, "folder_paths": folders}), \
                mock.patch.object(Path, "mkdir"):
            WorkflowRunner("fake-work-dir")
        self.assertIs(execution.PromptExecutor.call_args.args[0], self.server.PromptServer.instance)


class DefaultRootAndCpuTests(unittest.TestCase):
    def test_env_var_wins_on_every_platform(self):
        with mock.patch.dict("os.environ", {"MQO_COMFY_ROOT": "X:/my/comfy"}):
            for win in (True, False):
                self.assertEqual(comfy_env.default_root(win), Path("X:/my/comfy"))

    def test_windows_default(self):
        with mock.patch.dict("os.environ"):
            comfy_env.os.environ.pop("MQO_COMFY_ROOT", None)
            self.assertEqual(comfy_env.default_root(True), Path("C:/ai/ComfyUI"))

    def test_other_default_is_the_home_folder_not_a_personal_one(self):
        with mock.patch.dict("os.environ"):
            comfy_env.os.environ.pop("MQO_COMFY_ROOT", None)
            r = comfy_env.default_root(False)
        self.assertEqual(r, Path.home() / "ComfyUI")

    def test_cpu_mode_sets_cuda_visible_devices_to_minus_one(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            pkg = Path(d) / "comfy"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "options.py").write_text("def enable_args_parsing():\n    pass\n", encoding="utf-8")
            (pkg / "cli_args.py").write_text("", encoding="utf-8")
            with mock.patch.dict(sys.modules), mock.patch.dict("os.environ"), \
                    mock.patch.object(sys, "path", list(sys.path)), \
                    mock.patch.dict(comfy_env._STATE, root=None, device=None, nodes=False, custom_nodes=False):
                for k in [k for k in sys.modules if k == "comfy" or k.startswith("comfy.")]:
                    del sys.modules[k]
                comfy_env.setup(d, "cpu")
                self.assertEqual(comfy_env.os.environ["CUDA_VISIBLE_DEVICES"], "-1")


if __name__ == "__main__":
    unittest.main()
