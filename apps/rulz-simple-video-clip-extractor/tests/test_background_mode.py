"""RULZ_BACKGROUND: the one switch that keeps a started window out of the user's way (an agent testing the app)."""
import pytest

from simplecut.app import background_mode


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


def test_first_run_theme_is_not_asked_or_saved_in_background_mode(monkeypatch):
    from simplecut import defaults, theme

    def boom(*a, **k):
        raise AssertionError("must not ask or save")

    monkeypatch.setattr(defaults, "stored_theme", lambda: None)
    monkeypatch.setattr(defaults, "ChooseLookDialog", boom)
    monkeypatch.setattr(defaults, "save_theme", boom)
    monkeypatch.setenv("RULZ_BACKGROUND", "1")
    assert defaults.ensure_theme_chosen(None) == theme.DARK
