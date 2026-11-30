"""Paths an instance or a status.json names are checked as text before any file system call (review 0.9.0): besides
roots, drives, UNC shares and `..`, a Windows alternate data stream (a colon in a part) and device names are refused,
in both copies of the rule (scripts/vast/rulz_remote.py for downloads, rulzmusic/webui/jobs.py for the WebUI)."""
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "scripts" / "vast"))

import rulz_remote  # noqa: E402
from rulzmusic.webui import jobs  # noqa: E402

CHECKS = [rulz_remote.safe_relative, jobs.safe_relative]

GOOD = ["run/status.json", "run/samples/step-000150/in_style_s42.wav", ".rulz_stems/a.flac", "run/con_song.wav",
        "run/console.txt", "run/nullable.json", "run/com10.txt", "run/my song (2).flac", "a"]
BAD = ["run/status.json:payload", "run/status.json:Zone.Identifier", "run/CON", "run/con.txt", "run/Nul.wav",
       "run/AUX.json", "run/PRN", "run/COM1", "run/lpt9.log", "run/CONIN$", "run/a.", "run/a ", "run/a\x01b",
       "C:x", "C:/x", "../x", "run/../../x", "/etc/passwd", "//server/share/x", "\\\\server\\share\\x", ""]


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("name", GOOD)
def test_plain_names_pass(check, name):
    assert check(name) is True


@pytest.mark.parametrize("check", CHECKS)
@pytest.mark.parametrize("name", BAD)
def test_streams_devices_and_escapes_are_refused(check, name):
    assert check(name) is False


def test_both_copies_use_the_same_device_list():
    assert rulz_remote.WINDOWS_DEVICES == jobs.WINDOWS_DEVICES


def test_a_listing_naming_a_stream_or_a_device_is_refused_before_anything_is_touched():
    assert rulz_remote.listing_problem([{"path": "run/status.json:x", "size": 1}], under="run")
    assert rulz_remote.listing_problem([{"path": "run/CON", "size": 1}], under="run")
    assert rulz_remote.listing_problem([{"path": "run/status.json", "size": 1}], under="run") == ""


def _link_tar(kind):
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        data = b"real"
        info = tarfile.TarInfo("run/status.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("run/train.log")
        link.type = tarfile.SYMTYPE if kind == "sym" else tarfile.LNKTYPE
        link.linkname = "status.json" if kind == "sym" else "run/status.json"
        tar.addfile(link)
    buf.seek(0)
    return buf


@pytest.mark.parametrize("kind", ["sym", "hard"])
def test_a_listed_name_sent_as_a_link_stops_the_download(tmp_path, kind):
    """Review 0.9.0: a link member that stays inside the folder (the data filter allows it) would point a listed name
    at another file; only plain files and folders are unpacked."""
    import tarfile
    with pytest.raises(tarfile.TarError, match="link or a special file"):
        rulz_remote.extract(_link_tar(kind), tmp_path / "d", allowed={"run/status.json", "run/train.log"})
    assert not (tmp_path / "d" / "run" / "train.log").exists()
