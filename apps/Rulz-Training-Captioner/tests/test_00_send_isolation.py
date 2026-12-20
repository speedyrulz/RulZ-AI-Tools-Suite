"""Send to isolation for the whole run. unittest imports the test files in name order, so this one comes first: from
here on Send to has no folder of its own (never the real %APPDATA%\\RulZ AI Tools Suite folder) unless a test makes one,
and no test can start explorer.exe, the launcher or an app: the Explorer starter of rulz_sendto is replaced by one that stops
the test. (Each Send to test file does the same for itself when it is run alone.)"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["RULZ_SEND_DIR"] = ""
os.environ["RULZ_EVENTS_DIR"] = ""

from captioner import rulz_sendto  # noqa: E402


class StartedExplorer(BaseException):  # not an Exception: send() would turn that into "could not open"
    pass


def refuse(link):
    raise StartedExplorer(f"a test tried to start explorer.exe with {link}")


rulz_sendto._start_explorer = refuse  # for the rest of the run


class IsolationTests(unittest.TestCase):
    def test_send_to_has_no_folder_unless_a_test_makes_one(self):
        self.assertEqual(os.environ["RULZ_SEND_DIR"], "")
        self.assertIsNone(rulz_sendto.send_dir())
        self.assertFalse(rulz_sendto.available())
        self.assertFalse(rulz_sendto.can_receive())
        self.assertEqual(rulz_sendto.poll("training-captioner"), [])

    def test_explorer_cannot_be_started(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "requests").mkdir()
            (root / "launcher.lnk").write_bytes(b"shortcut")
            with mock.patch.dict(os.environ, {"RULZ_SEND_DIR": str(root)}):
                with self.assertRaises(BaseException) as e:  # whichever test file's guard is in place
                    rulz_sendto.send("training-captioner", "rulz-trainer", "folder", ["F:\\cats"])
                self.assertNotIsInstance(e.exception, Exception)
                self.assertIn("explorer.exe", str(e.exception))
