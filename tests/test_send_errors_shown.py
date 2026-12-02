"""4.25.1: a refused send shows its own reason (not "The send could not be made."), and the wizard's recommendation
rows do not crash when compile_model is on or off (a bool in a select whose recommendation is "auto")."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_files  # noqa: E402
from rulz_send import SendError  # noqa: E402
from rulztrainer import vastui as v  # noqa: E402

import webui  # noqa: E402


def test_a_send_error_shows_its_own_message():
    e = SendError("A run called p-h3-image is already being sent or queued.")
    assert v.sentence(e, "The send could not be made.") == "A run called p-h3-image is already being sent or queued."


def test_a_files_error_shows_its_own_message():
    e = rulz_files.FilesError("The bucket name is not valid.", "local")
    assert v.sentence(e, "fallback") == "The bucket name is not valid."


def test_a_bug_still_shows_the_fallback():
    assert v.sentence(AttributeError("'bool' object has no attribute 'strip'"), "fallback") == "fallback"


def test_a_bool_select_value_against_a_text_recommendation():
    assert webui._same(True, "auto") is False
    assert webui._same(False, "auto") is False
    assert webui._same("auto", "auto") is True
    assert webui._same(None, "") is True
    assert webui._same(" auto ", "auto") is True
