"""RULZ_BACKGROUND: on for 1, true, yes and on (any case, spaces ignored); anything else, or unset, is off.
A coding agent sets it when it launches the app to test it, so no browser tab opens by itself."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rulz_tray  # noqa: E402
from rulz_hf_manager.platform_utils import background_mode as app_background_mode  # noqa: E402

ON = ["1", "true", "TRUE", " yes ", "On"]
OFF = ["", "0", "false", "no", "off", "2", "maybe"]


def _checks():
    return [rulz_tray.background_mode, app_background_mode]


@pytest.mark.parametrize("value", ON)
def test_on_values(value):
    for check in _checks():
        assert check({"RULZ_BACKGROUND": value}) is True


@pytest.mark.parametrize("value", OFF)
def test_off_values(value):
    for check in _checks():
        assert check({"RULZ_BACKGROUND": value}) is False


def test_unset_is_off():
    for check in _checks():
        assert check({}) is False


def test_reads_the_environment_by_default(monkeypatch):
    for check in _checks():
        monkeypatch.setenv("RULZ_BACKGROUND", "1")
        assert check() is True
        monkeypatch.delenv("RULZ_BACKGROUND")
        assert check() is False
