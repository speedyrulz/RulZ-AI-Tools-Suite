"""RULZ_BACKGROUND: the one switch that keeps a started window out of the user's way (an agent testing the app)."""
import pytest

from captioner.config import background_mode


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


def test_bring_forward_is_decided_by_the_hand_over_not_by_this_copys_setting(monkeypatch):
    # A copy the launcher started for an agent's test has RULZ_BACKGROUND; a send of the user's own (no `background` in
    # the hand-over) must still bring it forward. Hand-overs that say `background` never call this.
    from types import SimpleNamespace

    from captioner import main_window
    from captioner.main_window import MainWindow

    done = []
    fake = SimpleNamespace(isMinimized=lambda: False, show=lambda: done.append("show"),
                           raise_=lambda: done.append("raise"), activateWindow=lambda: done.append("activate"))
    monkeypatch.setenv("RULZ_BACKGROUND", "1")
    monkeypatch.setattr(main_window.QApplication, "alert", lambda *a: None)
    MainWindow._bring_forward(fake)
    assert done == ["show", "raise", "activate"]
