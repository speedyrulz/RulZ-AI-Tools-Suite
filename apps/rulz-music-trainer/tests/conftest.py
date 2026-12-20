import os
import sys
import tempfile
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

# the vast.ai state folder (scripts/vast: rentals, sends, the fleet) is read when those modules are imported, which
# the test files do at collection: this runs first, so that no test touches the user's real ~/.rulz_music_vast
os.environ["RULZMUSIC_VAST_HOME"] = tempfile.mkdtemp(prefix="rulzmusic_vast_tests_")


# job notes (rulz_events.py): none is written into the real %APPDATA%\RulZ AI Tools Suite\events; a test of notes sets
# RULZ_EVENTS_DIR to a folder of its own
os.environ["RULZ_EVENTS_DIR"] = ""


@pytest.fixture(autouse=True)
def _no_job_notes(monkeypatch):
    monkeypatch.setenv("RULZ_EVENTS_DIR", "")


@pytest.fixture(autouse=True)
def _no_real_vast_or_hugging_face(tmp_path_factory, monkeypatch):
    """# Copied from RulZ AI Trainer's tests/conftest.py (MT: the key and state variable names of this app too).
    No test reaches the real vast.ai API, Hugging Face, or the user's saved keys: the API key variables are gone
    and the home folder (where the vastai CLI and huggingface_hub keep their keys, and ~/.ssh) is an empty one, and
    rulz_market's own HTTP opener refuses (a test that wants an answer hands its Api a fake opener, or sets
    VAST_API_KEY itself). It works whether or not scripts/vast is on sys.path yet."""
    home = tmp_path_factory.mktemp("rulz_home")
    for name in ("VAST_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "RULZ_VAST_KEY", "RULZMUSIC_VAST_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("HF_HOME", str(home / "hf"))
    monkeypatch.setenv("RULZ_VAST_MACHINES_FILE", str(home / "vast-machines.json"))  # never the user's list
    monkeypatch.setenv("RULZMUSIC_VAST_HOME", str(tmp_path_factory.mktemp("rulzmusic_vast_home")))
    vast = str(Path(__file__).resolve().parents[1] / "scripts" / "vast")
    if vast not in sys.path:
        sys.path.insert(0, vast)
    refused: list[str] = []
    try:
        import rulz_market
    except ImportError:
        yield refused
        return

    def refuse(*args, **kwargs):
        refused.append(f"{args[0] if args else ''} {args[1] if len(args) > 1 else ''}".strip())
        raise AssertionError("a test reached the real vast.ai API: give the Api a fake opener")

    monkeypatch.setattr(rulz_market, "_urlopen", refuse)
    yield refused
    # the refusal is an AssertionError that code may catch (except Exception): it still fails the test, here
    assert not refused, f"a test reached the real vast.ai API: {refused}"
