"""Paths a vast.ai instance names are checked as text before this Windows PC's file system sees them (review 4.14.1, the
rule RulZ Music Trainer 0.9.0 added): besides roots, drives, UNC shares and `..`, a Windows alternate data stream (a colon
in a part: run/status.json:x is a hidden stream of status.json), device names (CON, NUL, COM1, ... with any extension and
case), a trailing dot or space and control characters are refused. One rule (rulztrainer/safenames.py), used by the
downloads (rulz_remote.py: listings and tar members; rulz_fleet.py; rulz_send.py), remote render rounds
(remoterender.safe_relative), the LoRA test export and the WebUI's test downloads."""
import io
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_remote as remote  # noqa: E402
import rulz_send as send_module  # noqa: E402

from rulztrainer import loratest_export, remoterender, safenames  # noqa: E402

GOOD = ["run/status.json", "run/samples/step-000150/probe_s42.png", ".rulz_cache/a.bin", "run/con_song.png",
        "run/console.txt", "run/nullable.json", "run/com10.txt", "run/my lora (2).safetensors", "a", "run\\a.png",
        "run/./a.png"]
BAD = ["run/status.json:payload", "run/status.json:Zone.Identifier", "run/CON", "run/con.txt", "run/Nul.png",
       "run/AUX.json", "run/PRN", "run/COM1", "run/lpt9.log", "run/CONIN$", "run/conout$.txt", "run/CON .txt",
       "run/COM" + chr(0xB9), "run/lpt" + chr(0xB3) + ".log", "run/a.", "run/a ", "run/a\x01b", "run/a\x7fb",
       "C:x", "C:/x", "c:\\x", "../x", "run/../../x", "/etc/passwd", "\\x", "//server/share/x",
       "\\\\server\\share\\x", "\\\\?\\C:\\x", "", ".", None, 3]


# rulz_remote.py keeps its own copy (it stays standard library only at its top level): both copies are checked
COPIES = [pytest.param(safenames, id="safenames"), pytest.param(remote, id="rulz_remote")]


@pytest.mark.parametrize("rule", COPIES)
@pytest.mark.parametrize("name", GOOD)
def test_plain_names_pass(rule, name):
    assert rule.safe_relative(name) is True


@pytest.mark.parametrize("rule", COPIES)
@pytest.mark.parametrize("name", BAD)
def test_streams_devices_and_escapes_are_refused(rule, name):
    assert rule.safe_relative(name) is False


def test_the_device_list_is_the_one_windows_has_in_both_copies():
    devices = safenames.WINDOWS_DEVICES
    assert {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} <= devices
    assert {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)} <= devices
    assert "COM0" not in devices and "COM10" not in devices
    assert remote.WINDOWS_DEVICES == devices and len(devices) == 30


@pytest.mark.parametrize("rule", COPIES)
def test_a_listing_naming_a_stream_a_device_or_another_run_is_refused(rule):
    ok = [{"path": "run/status.json", "size": 1}]
    assert rule.listing_problem(ok, under="run") == ""
    assert rule.listing_problem([{"path": "run/status.json:x", "size": 1}], under="run")
    assert rule.listing_problem([{"path": "run/CON", "size": 1}])
    assert rule.listing_problem([{"path": "other/status.json", "size": 1}], under="run")
    assert rule.listing_problem([{"path": "run/a", "size": "1"}])
    assert rule.listing_problem([{"path": "run/a\nb", "size": 1}])
    assert rule.listing_problem("not a list")


# ---------------------------------------------------------------- the downloads


def tar_stream(name: str, data: bytes = b"x", link: str | None = None) -> io.BytesIO:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        info = tarfile.TarInfo(name)
        if link is not None:
            info.type, info.linkname = tarfile.SYMTYPE, link
            tar.addfile(info)
        else:
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    out.seek(0)
    return out


@pytest.mark.parametrize("progress", [None, lambda b, f: None])
@pytest.mark.parametrize("name", ["run/status.json:x", "run/CON", "run/nul.txt", "run/a."])
def test_a_tar_member_naming_a_stream_or_a_device_is_not_written(tmp_path, name, progress):
    dest = tmp_path / "d"
    with pytest.raises(tarfile.TarError):
        remote.extract(tar_stream(name), dest, progress=progress)
    assert not (dest / "run").exists() or not any((dest / "run").iterdir())


def test_a_tar_link_to_a_stream_is_not_written(tmp_path):
    with pytest.raises(tarfile.TarError):
        remote.extract(tar_stream("run/a.json", link="status.json:x"), tmp_path / "d")


def test_a_plain_tar_member_still_lands(tmp_path):
    remote.extract(tar_stream("run/samples/a.png", b"png"), tmp_path / "d")
    assert (tmp_path / "d" / "run" / "samples" / "a.png").read_bytes() == b"png"


def test_a_tar_member_the_listing_did_not_name_is_not_written(tmp_path):
    """The tar stream comes from the instance too: with the checked listing given (fetch gives it), a member it did
    not name, such as another run's file under the same instance folder, is refused."""
    dest = tmp_path / "d"
    with pytest.raises(tarfile.TarError):
        remote.extract(tar_stream("other/status.json"), dest, allowed=["run/status.json"])
    assert not (dest / "other").exists()
    remote.extract(tar_stream("run/status.json", b"{}"), dest, allowed=["run\\status.json"])
    assert (dest / "run" / "status.json").read_bytes() == b"{}"


def tar_of(*members) -> io.BytesIO:
    """members: (name, data) for a file, (name, None, type, linkname) for a link."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for m in members:
            info = tarfile.TarInfo(m[0])
            if m[1] is None:
                info.type, info.linkname = m[2], m[3]
                tar.addfile(info)
            else:
                info.size = len(m[1])
                tar.addfile(info, io.BytesIO(m[1]))
    out.seek(0)
    return out


def test_listed_links_and_repeats_cannot_write_elsewhere(tmp_path):
    allowed = ["run/a.png", "run/b.png"]
    for stream in (tar_of(("run/a.png", None, tarfile.SYMTYPE, "b.png")),  # a symlink, even to a listed file
                   tar_of(("run/a.png", None, tarfile.LNKTYPE, "run/b.png")),  # a hard link to a file not yet written
                   tar_of(("run/b.png", b"1"), ("run/a.png", None, tarfile.LNKTYPE, "run/b.png"),
                          ("run/a.png", b"2"))):  # a second copy of a name would write through the link
        with pytest.raises(tarfile.TarError):
            remote.extract(stream, tmp_path / "d", allowed=allowed)
    assert not (tmp_path / "d" / "run" / "b.png").exists() or (tmp_path / "d" / "run" / "b.png").read_bytes() == b"1"


def test_a_hard_link_to_a_file_already_written_lands(tmp_path):
    remote.extract(tar_of(("run/b.png", b"1"), ("run/a.png", None, tarfile.LNKTYPE, "run/b.png")), tmp_path / "d",
                   allowed=["run/a.png", "run/b.png"])
    assert (tmp_path / "d" / "run" / "a.png").read_bytes() == b"1"


def test_fetch_gives_extract_the_listed_files(tmp_path, monkeypatch):
    seen = {}

    class Proc:
        stdin, stdout, returncode = io.BytesIO(), io.BytesIO(), 0

        def poll(self):
            return 0

    monkeypatch.setattr(remote.subprocess, "Popen", lambda *a, **k: Proc())
    monkeypatch.setattr(remote, "extract", lambda stream, dest, progress=None, allowed=None: seen.update(a=allowed))
    remote.fetch(SimpleNamespace(command=lambda *a, **k: ["true"]), "/out", ["run/a.png"], tmp_path)
    assert seen["a"] == ["run/a.png"]


class ListingRemote:
    def __init__(self, files):
        self.files, self.conn = files, {"id": 7}

    def agent_json(self, *args):
        return {"base": "/out", "files": self.files}


def pull_args(tmp_path, files, name="run", tests=None):
    return SimpleNamespace(dest=str(tmp_path / "pulls"), remote=ListingRemote(files), tests=tests, name=name,
                           what=None, step=None, show=10)


@pytest.mark.parametrize("bad", ["run/status.json:x", "run/CON", "other/status.json", "//server/share/x"])
def test_pull_refuses_a_bad_listing_before_fetching(tmp_path, monkeypatch, bad):
    fetched = []
    monkeypatch.setattr(remote, "fetch", lambda *a, **k: fetched.append(a))
    monkeypatch.setattr(remote, "pull_plan", lambda *a, **k: pytest.fail("pull_plan looked at the files"))
    with pytest.raises(SystemExit, match="Nothing was downloaded"):
        remote.cmd_pull(pull_args(tmp_path, [{"path": bad, "size": 1}]))
    assert not fetched


@pytest.mark.parametrize("bad", ["status.json:x", "CON", "images/a.png:x"])
def test_pull_of_a_test_refuses_a_stream_or_a_device(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(remote, "fetch", lambda *a, **k: pytest.fail("fetched"))
    with pytest.raises(SystemExit, match="Unsafe test file path"):
        remote.cmd_pull(pull_args(tmp_path, [{"path": bad, "size": 1}], name=None, tests="t1"))


def test_pull_of_a_plain_listing_still_fetches(tmp_path, monkeypatch):
    fetched = []
    monkeypatch.setattr(remote, "fetch", lambda remote_, base, files, dest, **k: fetched.append(files))
    assert remote.cmd_pull(pull_args(tmp_path, [{"path": "run/status.json", "size": 1}])) == 0
    assert fetched == [["run/status.json"]]


def test_the_tree_check_before_a_destroy_refuses_a_bad_listing(tmp_path):
    with pytest.raises(ValueError):
        send_module.tree_missing({"files": [{"path": "job/status.json:x", "size": 1}]}, tmp_path)
    assert send_module.tree_missing({"files": [{"path": "job/a.bin", "size": 1}]}, tmp_path) == ["job/a.bin"]


# ---------------------------------------------------------------- remote render and the LoRA test export


@pytest.mark.parametrize("bad", ["probe_0.png:x", "samples/CON.png", "samples/a.png."])
def test_a_round_picture_path_naming_a_stream_or_a_device_is_refused(bad):
    with pytest.raises(ValueError):
        remoterender.safe_relative(bad)
    assert remoterender.safe_relative("samples\\step-1\\probe_0.png") == "samples/step-1/probe_0.png"


def test_an_export_cell_image_naming_a_stream_or_a_device_is_left_out(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "a.png").write_bytes(b"png")
    cell = loratest_export._cell_image_path
    assert cell(tmp_path, "c", 1.0, 0, 1, {"image": "images/a.png"}) == (tmp_path / "images" / "a.png").resolve()
    assert cell(tmp_path, "c", 1.0, 0, 1, {"image": "images/a.png:x"}) is None
    assert cell(tmp_path, "c", 1.0, 0, 1, {"image": "images/CON.png"}) is None
