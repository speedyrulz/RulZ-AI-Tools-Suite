"""0.11.1: a refused send shows its own reason, not "The send could not be made."."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts" / "vast"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import rulz_files  # noqa: E402
from rulz_send import SendError  # noqa: E402
from rulzmusic.webui import vastui as v  # noqa: E402


def test_a_send_error_shows_its_own_message():
    e = SendError("A run called song-1 is already being sent or queued.")
    assert v.sentence(e, "The send could not be made.") == "A run called song-1 is already being sent or queued."


def test_a_files_error_shows_its_own_message():
    assert v.sentence(rulz_files.FilesError("The bucket name is not valid.", "local"), "x") == \
        "The bucket name is not valid."


def test_a_bug_still_shows_the_fallback():
    assert v.sentence(AttributeError("boom"), "fallback") == "fallback"
