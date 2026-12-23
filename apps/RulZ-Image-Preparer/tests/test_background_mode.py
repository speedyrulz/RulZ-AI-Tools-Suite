"""RULZ_BACKGROUND: the one switch that keeps a started window out of the user's way (an agent testing the app)."""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from rulz.config import background_mode


class BackgroundModeTests(unittest.TestCase):
    def test_on_values(self):
        for value in ["1", "true", "TRUE", " yes ", "On", "on"]:
            with self.subTest(value=value), mock.patch.dict(os.environ, {"RULZ_BACKGROUND": value}):
                self.assertIs(background_mode(), True)

    def test_other_values_are_off(self):
        for value in ["", "0", "false", "no", "off", "2", "enabled"]:
            with self.subTest(value=value), mock.patch.dict(os.environ, {"RULZ_BACKGROUND": value}):
                self.assertIs(background_mode(), False)

    def test_unset_is_off(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("RULZ_BACKGROUND", None)
            self.assertIs(background_mode(), False)

    def test_bring_forward_is_decided_by_the_hand_over_not_by_this_copys_setting(self):
        # A copy the launcher started for an agent's test has RULZ_BACKGROUND; a send of the user's own (no `background`
        # in the hand-over) must still bring it forward. Hand-overs that say `background` never call this.
        from rulz.ui.main_window import MainWindow

        done = []
        fake = SimpleNamespace(isMinimized=lambda: False, show=lambda: done.append("show"),
                               raise_=lambda: done.append("raise"), activateWindow=lambda: done.append("activate"))
        with mock.patch.dict(os.environ, {"RULZ_BACKGROUND": "1"}), \
                mock.patch("PySide6.QtWidgets.QApplication.alert", lambda *a: None):
            MainWindow._bring_forward(fake)
        self.assertEqual(done, ["show", "raise", "activate"])


    def test_a_background_folder_that_cannot_be_read_keeps_the_flag(self):
        from rulz import rulz_sendto
        from rulz.ui import receive

        request = rulz_sendto.Request("image-organizer", "image-preparer", "folder", ("F:\\no\\such\\folder",), 1,
                                      None, True)
        inc = receive.incoming_from(rulz_sendto.Arrival("image-organizer", request), lambda folder: [])
        self.assertTrue(inc.problem)
        self.assertIs(inc.background, True)  # the problem is shown without the window coming forward

if __name__ == "__main__":
    unittest.main()
