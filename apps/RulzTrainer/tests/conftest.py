"""Shared by every test: no test reads or writes this install's own record of measured peak VRAM
(output/_vram_measured.json, rulztrainer/measured.py), which the wizard's block swap plan looks up. A developer's
real runs would otherwise change what the wizard tests see."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# the vast.ai state folder (scripts/vast: rentals, sends, the fleet) is read when those modules are imported, which
# the test files do at collection: this runs first, so that no test touches the user's real ~/.rulz_vast
os.environ["RULZ_VAST_HOME"] = tempfile.mkdtemp(prefix="rulz_vast_tests_")
os.environ["RULZ_SALAD_HOME"] = tempfile.mkdtemp(prefix="rulz_salad_tests_")  # (~/.rulz_salad: the same for SaladCloud)
for name in ("RULZ_SALADCLOUD", "SALAD_API_KEY", "SALAD_ORGANIZATION", "SALAD_PROJECT"):  # (nor a developer's own account)
    os.environ.pop(name, None)

# job notes (rulz_events.py): none is written into the real %APPDATA%\RulZ AI Tools Suite\events; a test of notes sets
# RULZ_EVENTS_DIR to a folder of its own
os.environ["RULZ_EVENTS_DIR"] = ""
# Send to (docs/send-to-contract.md): none looks at the real %APPDATA%\RulZ AI Tools Suite\send folder. Set and blank
# means no folder; a test of Send to points RULZ_SEND_DIR at a folder of its own. Set here, as the conftest is read, so
# that no module imported later can look at the real one.
os.environ["RULZ_SEND_DIR"] = ""
# the library of files in Google Drive (rulztrainer/drivelib.py): never the user's ~/.rulztrainer/drive_library.json,
# not even for code that runs while the test files are read; _no_real_drive gives each test one of its own
os.environ["RULZ_DRIVE_LIBRARY_FILE"] = str(Path(os.environ["RULZ_VAST_HOME"]) / "drive_library.json")


class StartedExplorer(BaseException):  # not an Exception: send() would turn that into "could not open"
    pass


def _refuse_explorer(link):
    raise StartedExplorer(f"a test tried to start explorer.exe with {link}")


# No test can start explorer.exe, the launcher or an app: the Explorer starter of the Send to module is replaced by one
# that stops the test, for the whole run (a test that sends gives send() a `start` of its own). The module is
# standard-library only, so importing it here costs nothing.
from rulztrainer import rulz_sendto as _rulz_sendto  # noqa: E402

_rulz_sendto._start_explorer = _refuse_explorer


@pytest.fixture(autouse=True)
def _no_job_notes(monkeypatch):
    monkeypatch.setenv("RULZ_EVENTS_DIR", "")


@pytest.fixture(autouse=True)
def _own_temp_for_salad(request, tmp_path_factory, monkeypatch):
    """A stop of a SaladCloud machine that cannot be saved is noted in the temporary folder, by the machine's name: a test
    neither leaves such notes on this PC nor reads those of a test that runs at the same time."""
    if "salad" in request.module.__name__:
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path_factory.mktemp("temp")))


@pytest.fixture(autouse=True)
def _no_send_folder(monkeypatch):
    monkeypatch.setenv("RULZ_SEND_DIR", "")


@pytest.fixture(autouse=True)
def _fresh_sweep_state(monkeypatch):
    """The region sweep keeps a batch size cut by a GPU memory error and a picture cache for the whole process: each
    test starts with neither (a test that fakes an out-of-memory error would otherwise shrink later tests' batches)."""
    from rulztrainer import regionsweep

    monkeypatch.setattr(regionsweep, "_batch_sizes", {})
    regionsweep.clear_cache()
    yield
    regionsweep.clear_cache()


@pytest.fixture(autouse=True)
def _no_gpu_busy_look(monkeypatch):
    """No start or review looks at this machine's GPUs for the "already in use" warning: a developer's open ComfyUI
    would change messages, and nvidia-smi would run through a test's faked Popen. test_gpubusy gives its own rows."""
    webui = sys.modules.get("webui")
    if webui is not None:
        monkeypatch.setattr(webui, "gpu_busy_sample", lambda fresh: ([], 0.0))


@pytest.fixture(autouse=True)
def _own_vram_record(tmp_path, monkeypatch):
    from rulztrainer import measured

    monkeypatch.setattr(measured, "RECORD_FILE", tmp_path / "_vram_measured.json")


@pytest.fixture(autouse=True)
def _own_trainer_home(tmp_path_factory, monkeypatch):
    """No test reads or writes the real user's storage.json (the chosen save folders, rulztrainer/storage.py)."""
    monkeypatch.setenv("RULZ_TRAINER_HOME", str(tmp_path_factory.mktemp("rulz_trainer_home")))


@pytest.fixture(autouse=True)
def _no_real_drive(tmp_path_factory, monkeypatch):
    """No test reads or writes the user's Google Drive sign-in, the library of files in Google Drive or the saved zip
    passwords: each test has a folder of its own for them. (Two of the paths are made when their module is imported.)"""
    home = tmp_path_factory.mktemp("rulz_own_files")
    monkeypatch.setenv("RULZ_DRIVE_LIBRARY_FILE", str(home / "drive_library.json"))
    vast = str(Path(__file__).resolve().parents[1] / "scripts" / "vast")
    if vast not in sys.path:
        sys.path.insert(0, vast)
    import rulz_drive

    from rulztrainer import drivezip, hfzip

    monkeypatch.setattr(rulz_drive, "CONFIG", home / "google_drive.json")
    monkeypatch.setattr(drivezip, "_roots", {})  # (the datasets folders of the tests before)
    monkeypatch.setattr(hfzip, "PASSWORDS", home / "zip_passwords.json")


@pytest.fixture(autouse=True)
def _no_real_vast_or_hugging_face(tmp_path_factory, monkeypatch):
    """No test reaches the real vast.ai API, Hugging Face, or the user's saved keys: the API key variables are gone
    and the home folder (where the vastai CLI and huggingface_hub keep their keys, and ~/.ssh) is an empty one, and
    rulz_market's own HTTP opener refuses (a test that wants an answer hands its Api a fake opener, or sets
    VAST_API_KEY itself). It works whether or not scripts/vast is on sys.path yet."""
    home = tmp_path_factory.mktemp("rulz_home")
    for name in ("VAST_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "RULZ_VAST_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("HF_HOME", str(home / "hf"))
    monkeypatch.setenv("RULZ_VAST_MACHINES_FILE", str(home / "vast-machines.json"))  # never the user's list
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
