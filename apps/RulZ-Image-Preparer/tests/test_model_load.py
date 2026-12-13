"""Best quality's model load (0.9.3): built on the meta device and given the saved tensors. Needs PyTorch, so it
is skipped where only requirements.txt is installed (CI)."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PySide6.QtCore import QSettings

from rulz import config

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz import ai_jpeg  # noqa: E402


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class ModelLoadTests(unittest.TestCase):
    def tearDown(self):
        ai_jpeg.release()

    def test_cpu_load_has_the_saved_weights(self):
        import torch

        _, FBCNN = ai_jpeg._build()
        torch.manual_seed(0)
        saved = FBCNN().state_dict()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fbcnn.pth"
            torch.save(saved, path)
            calls = []
            real_load = torch.nn.Module.load_state_dict

            def spy(module, state, *args, **kwargs):
                calls.append(({p.is_meta for p in module.parameters()}, kwargs.get("assign")))
                return real_load(module, state, *args, **kwargs)

            with mock.patch.object(ai_jpeg, "model_path", return_value=path), \
                    mock.patch.object(torch.cuda, "is_available", return_value=False), \
                    mock.patch.object(torch.nn.Module, "load_state_dict", spy):
                net, dev = ai_jpeg._load()
        # the fast way: built without start values (meta) and handed the saved tensors, not copied into them
        self.assertEqual(calls, [({True}, True)])
        self.assertEqual(dev.type, "cpu")
        self.assertFalse(any(p.is_meta for p in net.parameters()))
        got = net.state_dict()
        self.assertEqual(got.keys(), saved.keys())
        for k in saved:
            self.assertTrue(torch.equal(got[k], saved[k]), k)
            self.assertEqual(got[k].dtype, torch.float32, k)


if __name__ == "__main__":
    unittest.main()
