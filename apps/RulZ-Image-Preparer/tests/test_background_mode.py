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

    def test_bring_forward_does_nothing_in_background_mode(self):
        from rulz.ui.main_window import MainWindow

        def boom(*a, **k):
            raise AssertionError("the window must not be raised or shown")

        fake = SimpleNamespace(isMinimized=boom, show=boom, raise_=boom, activateWindow=boom, windowState=boom,
                               setWindowState=boom)
        with mock.patch.dict(os.environ, {"RULZ_BACKGROUND": "1"}):
            MainWindow._bring_forward(fake)


if __name__ == "__main__":
    unittest.main()
