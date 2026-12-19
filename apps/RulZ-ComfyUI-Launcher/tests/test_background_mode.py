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
