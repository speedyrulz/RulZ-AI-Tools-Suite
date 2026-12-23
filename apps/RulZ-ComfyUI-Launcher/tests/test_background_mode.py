"""RULZ_BACKGROUND: the one switch that keeps a started window out of the user's way (an agent testing the app)."""
import pytest

from rulz_comfy_launcher import background_mode


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "On", "on"])
def test_on_values(monkeypatch, value):
    monkeypatch.setenv("RULZ_BACKGROUND", value)
    assert background_mode() is True


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "2", "enabled"])
def test_other_values_are_off(monkeypatch, value):
    monkeypatch.setenv("RULZ_BACKGROUND", value)
    assert background_mode() is False


def test_unset_is_off(monkeypatch):
    monkeypatch.delenv("RULZ_BACKGROUND", raising=False)
    assert background_mode() is False


def test_a_second_launcher_in_background_mode_does_not_ask_the_first_to_show(monkeypatch, tmp_path):
    from PySide6.QtCore import QLockFile

    from rulz_comfy_launcher import app as launcher_app

    class Lock:
        def tryLock(self, ms):
            return False

        def error(self):
            return QLockFile.LockError.LockFailedError

    pokes, boxes = [], []
    monkeypatch.setattr(launcher_app, "_already_running", lambda name: pokes.append(name) or True)
    monkeypatch.setattr(launcher_app.QMessageBox, "information", staticmethod(lambda *a: boxes.append(a)))
    monkeypatch.setenv("RULZ_BACKGROUND", "1")
    # main() passes quiet=quiet or background_mode(); the sender then neither pokes nor shows a box.
    assert launcher_app._take_lock(Lock(), "x", quiet=launcher_app.background_mode(), log_folder=tmp_path) is False
    assert pokes == [] and boxes == []
