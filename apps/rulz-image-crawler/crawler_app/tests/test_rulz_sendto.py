"""rulz_sendto.py, the Send to module every app shares (docs/send-to-contract.md): the contract's own test cases
(tests/fixtures/send-to.json at the suite's root), sending, and receiving. Every folder here is a temporary one."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from crawler_app import rulz_sendto as rs


def _fixture() -> dict:
    for parent in Path(__file__).resolve().parents:
        found = parent / "tests" / "fixtures" / "send-to.json"
        if found.is_file():
            return json.loads(found.read_text(encoding="utf-8"))
    return {}  # a source install of this app alone has no suite repository around it


FIXTURE = _fixture()
for _key in ("paths", "loraNames", "requests"):
    FIXTURE.setdefault(_key, [])


def test_the_contract_fixture_is_there_when_run_inside_the_suite():
    if not FIXTURE["paths"]:
        pytest.skip("tests/fixtures/send-to.json is in the suite repository only: the contract cases are not run here")


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A send folder as the launcher leaves it: the shortcut, the requests folder, and an inbox for the Preparer."""
    folder = tmp_path / "send"
    (folder / "requests").mkdir(parents=True)
    (folder / "inbox" / "image-preparer").mkdir(parents=True)
    (folder / "launcher.lnk").write_bytes(b"shortcut")
    monkeypatch.setenv("RULZ_SEND_DIR", str(folder))
    return folder


def _requests(root: Path) -> list[Path]:
    return sorted((root / "requests").iterdir())


# ---- the contract's cases ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", FIXTURE["paths"], ids=lambda c: f"{c['kind']}-{c['why']}")
def test_path_rule(case):
    assert rs.valid_path(case["kind"], case["path"]) is case["ok"], case["why"]
    assert (rs.path_problem(case["kind"], case["path"]) is None) is case["ok"]


@pytest.mark.parametrize("case", FIXTURE["loraNames"], ids=lambda c: c["name"][:20] or "empty")
def test_lora_name_rule(case):
    assert rs.valid_lora_name(case["name"]) is case["ok"]


@pytest.mark.parametrize("case", FIXTURE["requests"], ids=lambda c: c["why"])
def test_request_rule(case):
    assert rs.is_valid_request(case["data"]) is case["ok"], case["why"]
    if case["ok"]:
        got = rs.parse_request(case["data"])
        assert got.sender == case["data"]["from"] and got.to == case["data"]["to"]
        assert list(got.paths) == case["data"]["paths"]
    else:
        with pytest.raises(rs.Refused):  # only Refused, whatever the data is
            rs.parse_request(case["data"])


def test_every_pair_in_the_table_is_accepted_and_nothing_else():
    pairs = {(s, r, k) for s, to in rs.PAIRS.items() for r, kinds in to.items() for k in kinds}
    assert pairs == {
        ("rulz-image-crawler", "image-preparer", "pictures"), ("image-organizer", "image-preparer", "pictures"),
        ("image-organizer", "image-preparer", "folder"), ("image-tournament", "image-preparer", "pictures"),
        ("image-preparer", "training-captioner", "folder"), ("training-captioner", "rulz-trainer", "folder"),
        ("rulz-trainer", "rulz-studio", "lora"),
    }
    every = [(s, r, k) for s in rs.NAMES for r in rs.NAMES for k in rs.KINDS]
    paths = {"folder": ["F:\\cats"], "pictures": ["F:\\cats\\a.jpg"], "lora": ["F:\\x.safetensors"]}
    for s, r, k in every:
        data = {"version": 1, "from": s, "to": r, "kind": k, "paths": paths[k], "at": 1, "lora": "x.safetensors"}
        assert rs.is_valid_request(data) is ((s, r, k) in pairs), (s, r, k)


def test_more_than_20000_pictures_are_refused():
    ok = {"version": 1, "from": "rulz-image-crawler", "to": "image-preparer", "kind": "pictures", "at": 1}
    assert rs.is_valid_request({**ok, "paths": [f"F:\\c\\{i}.jpg" for i in range(20000)]})
    assert not rs.is_valid_request({**ok, "paths": [f"F:\\c\\{i}.jpg" for i in range(20001)]})


def test_booleans_and_floats_are_not_numbers():
    base = {"from": "rulz-image-crawler", "to": "image-preparer", "kind": "pictures", "paths": ["F:\\a.jpg"]}
    assert rs.is_valid_request({**base, "version": 1, "at": 5})
    for bad in (True, 1.0, "1", None):
        assert not rs.is_valid_request({**base, "version": bad, "at": 5}), bad
        assert not rs.is_valid_request({**base, "version": 1, "at": bad}), bad


def test_the_text_of_a_path_is_all_that_is_looked_at():
    """No file system call: a path that does not exist, or whose drive is not there, is judged by its text."""
    assert rs.valid_path("folder", "Q:\\no\\such\\folder")
    assert not rs.valid_path("folder", "Q:\\no\\such\\folder\\")


# ---- where, and whether there is a launcher ------------------------------------------------------------------------


def test_tests_have_no_send_folder_by_default(monkeypatch):
    monkeypatch.setenv("RULZ_SEND_DIR", "")
    assert rs.send_dir() is None and rs.launcher_link() is None
    assert rs.available() is False and rs.can_receive() is False
    assert rs.poll("image-preparer") == []


def test_the_variable_names_the_folder_and_unset_means_the_windows_one(monkeypatch, tmp_path):
    monkeypatch.setenv("RULZ_SEND_DIR", str(tmp_path / "x"))
    assert rs.send_dir() == tmp_path / "x"
    monkeypatch.delenv("RULZ_SEND_DIR")
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    monkeypatch.setattr(sys, "platform", "win32")
    assert rs.send_dir() == tmp_path / "roaming" / "RulZ AI Tools Suite" / "send"
    monkeypatch.setattr(sys, "platform", "linux")
    assert rs.send_dir() is None  # not Windows: quietly nothing
    assert rs.available() is False and rs.poll("image-preparer") == []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("APPDATA")
    assert rs.send_dir() is None
    assert not (tmp_path / "roaming").exists()  # nothing was made


def test_available_follows_the_shortcut(root):
    assert rs.available() is True
    (root / "launcher.lnk").unlink()
    assert rs.available() is False


def test_a_folder_without_the_shortcut_is_not_a_launcher(root):
    (root / "launcher.lnk").unlink()
    (root / "launcher.lnk").mkdir()  # a folder of that name is no shortcut
    assert rs.available() is False


# ---- sending ----------------------------------------------------------------------------------------------------


def test_send_writes_the_request_then_opens_the_shortcut(root):
    opened = []

    def start(link):
        opened.append((link, [p.name for p in _requests(root)]))

    name = rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\cats\\a.jpg"], start=start,
                   now_ms=1765780000000)
    assert re.fullmatch(r"1765780000000-rulz-image-crawler-[0-9a-f]{8}\.json", name)
    assert opened == [(root / "launcher.lnk", [name])]  # the file was there, whole, when the shortcut was opened
    raw = (root / "requests" / name).read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert json.loads(raw.decode("utf-8")) == {"version": 1, "from": "rulz-image-crawler", "to": "image-preparer",
                                               "kind": "pictures", "paths": ["F:\\cats\\a.jpg"], "at": 1765780000000}
    assert [p.name for p in _requests(root)] == [name]  # no .tmp left


def test_send_keeps_non_ascii_text_as_utf8_and_a_lora_name(root):
    rs.send("rulz-trainer", "rulz-studio", "lora", ["F:\\out\\caf\u00e9\\x.safetensors"], lora="krea2/x.safetensors",
            start=lambda link: None)
    (path,) = _requests(root)
    data = json.loads(path.read_bytes().decode("utf-8"))
    assert data["paths"] == ["F:\\out\\caf\u00e9\\x.safetensors"] and data["lora"] == "krea2/x.safetensors"
    assert "caf\u00e9".encode("utf-8") in path.read_bytes()


def test_a_start_that_fails_removes_the_request_and_says_so_plainly(root):
    def start(link):
        raise OSError(2, "explorer.exe is not there", "C:\\Windows\\explorer.exe")

    with pytest.raises(rs.SendError) as e:
        rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"], start=start)
    assert _requests(root) == []
    text = str(e.value)
    assert "launcher" in text and "Traceback" not in text and "explorer.exe" not in text and "\n" not in text


def test_nothing_is_made_when_there_is_no_launcher(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZ_SEND_DIR", str(tmp_path / "send"))
    calls = []
    with pytest.raises(rs.SendError) as e:
        rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"], start=calls.append)
    assert "launcher" in str(e.value) and calls == []
    assert not (tmp_path / "send").exists()  # only the launcher makes the folders


def test_a_shortcut_without_a_requests_folder_makes_none(root):
    (root / "requests").rmdir()
    with pytest.raises(rs.SendError):
        rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"], start=lambda link: None)
    assert not (root / "requests").exists()


def test_a_refused_request_writes_nothing_and_starts_nothing(root):
    calls = []
    for to, kind, paths in [
        ("image-preparer", "pictures", ["\\\\server\\share\\a.jpg"]),  # network
        ("image-preparer", "pictures", ["F:/cats/a.jpg"]),
        ("image-preparer", "folder", ["F:\\cats"]),  # not allowed from the Crawler
        ("rulz-trainer", "pictures", ["F:\\a.jpg"]),  # a pair that does not exist
        ("image-preparer", "pictures", []),
    ]:
        with pytest.raises(rs.SendError) as e:
            rs.send("rulz-image-crawler", to, kind, paths, start=calls.append)
        assert "Traceback" not in str(e.value)
    assert calls == [] and _requests(root) == []


def test_a_network_path_is_refused_in_plain_words(root):
    with pytest.raises(rs.SendError) as e:
        rs.send("image-preparer", "training-captioner", "folder", ["\\\\nas\\photos\\done"], start=lambda link: None)
    assert "network" in str(e.value)


def test_a_list_over_8_mb_is_refused_before_anything_is_written(root):
    calls = []
    paths = [f"F:\\{'d' * 500}\\{i:05d}{'f' * 480}.jpg" for i in range(20000)]
    assert max(map(len, paths)) <= 1024
    with pytest.raises(rs.SendError) as e:
        rs.send("rulz-image-crawler", "image-preparer", "pictures", paths, start=calls.append)
    assert "too long" in str(e.value) and calls == [] and _requests(root) == []


def test_two_sends_leave_two_files_with_different_names(root):
    a = rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"], start=lambda link: None, now_ms=1765780000000)
    b = rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"], start=lambda link: None, now_ms=1765780000000)
    assert a != b and len(_requests(root)) == 2


def test_the_real_starter_refuses_in_tests(root):
    """The conftest swaps rulz_sendto's Explorer starter for one that stops the test: no test can start explorer.exe."""
    with pytest.raises(BaseException) as e:  # not an Exception: send() does not swallow it as "could not open"
        rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"])
    assert not isinstance(e.value, Exception) and "explorer.exe" in str(e.value)


# ---- receiving ----------------------------------------------------------------------------------------------------


def _handover(root: Path, data, *, at: int | None = None, receiver="image-preparer", sender="rulz-image-crawler",
              raw: bytes | None = None, token="0a1b2c3d") -> Path:
    import time

    at = int(time.time() * 1000) if at is None else at
    path = root / "inbox" / receiver / f"{at:013d}-{sender}-{token}.json"
    path.write_bytes(raw if raw is not None else json.dumps(data).encode("utf-8"))
    return path


def _good(paths, kind="pictures", **extra) -> dict:
    return {"version": 1, "from": "rulz-image-crawler", "to": "image-preparer", "kind": kind, "paths": list(paths),
            "at": 1765780000000, **extra}


def test_poll_takes_reads_and_deletes_the_file(root, tmp_path):
    pic = tmp_path / "a.jpg"
    pic.write_bytes(b"x")
    file = _handover(root, _good([str(pic)]))
    got = rs.poll("image-preparer")
    assert len(got) == 1 and got[0].problem is None and got[0].missing == 0
    assert got[0].request.paths == (str(pic),) and got[0].request.kind == "pictures"
    assert got[0].sender == "rulz-image-crawler" and rs.display_name(got[0].sender) == "RulZ Image Crawler"
    assert not file.exists() and list(file.parent.iterdir()) == []  # no .taken left either
    assert rs.poll("image-preparer") == []


def test_poll_checks_again_and_counts_what_is_gone(root, tmp_path):
    here = tmp_path / "a.jpg"
    here.write_bytes(b"x")
    _handover(root, _good([str(here), str(tmp_path / "gone.jpg")]))
    (got,) = rs.poll("image-preparer")
    assert got.request.paths == (str(here),) and got.missing == 1


def test_poll_reports_what_cannot_be_used_in_plain_words(root, tmp_path):
    pic = tmp_path / "a.jpg"
    pic.write_bytes(b"x")
    cases = [
        _handover(root, None, raw=b"{not json", token="00000001"),
        _handover(root, None, raw=b"\xff\xfe\x00", token="00000002"),
        _handover(root, _good([str(pic)]) | {"version": 2}, token="00000003"),
        _handover(root, _good(["\\\\server\\share\\a.jpg"]), token="00000004"),  # fails the path rule
        _handover(root, _good([str(tmp_path / "gone.jpg")]), token="00000005"),  # nothing is there any more
        _handover(root, _good([str(pic)]) | {"to": "training-captioner", "from": "image-preparer", "kind": "folder"}, token="00000006"),
        _handover(root, None, raw=b"x" * (8 * 1024 * 1024 + 1), token="00000007"),
    ]
    got = rs.poll("image-preparer")
    assert len(got) == len(cases) and all(g.request is None and g.problem for g in got)
    for g in got:
        assert "RulZ Image Crawler" in g.problem and "Traceback" not in g.problem and "\n" not in g.problem
    assert [p for p in cases if p.exists()] == []  # every file was taken and deleted: the launcher counts it arrived


def test_poll_leaves_a_file_another_copy_took_first(root, tmp_path, monkeypatch):
    pic = tmp_path / "a.jpg"
    pic.write_bytes(b"x")
    file = _handover(root, _good([str(pic)]))

    def lost(src, dst):
        raise FileNotFoundError(src)

    monkeypatch.setattr(rs.os, "replace", lost)
    assert rs.poll("image-preparer") == []
    assert list(file.parent.iterdir()) == [file]  # not ours: nothing was shown, deleted or left behind


def test_two_polls_at_once_share_one_file(root, tmp_path):
    """Only one process wins the rename: the second finds the .taken file (not a hand-over file) and does nothing."""
    pic = tmp_path / "a.jpg"
    pic.write_bytes(b"x")
    file = _handover(root, _good([str(pic)]))
    file.rename(str(file) + ".taken")  # another copy is reading it
    assert rs.poll("image-preparer") == []
    assert Path(str(file) + ".taken").exists()


def test_poll_deletes_old_files_unread_and_ignores_others(root, tmp_path):
    import time

    now = int(time.time() * 1000)
    pic = tmp_path / "a.jpg"
    pic.write_bytes(b"x")
    old = _handover(root, _good([str(pic)]), at=now - 11 * 60 * 1000)
    old_taken = _handover(root, _good([str(pic)]), at=now - 12 * 60 * 1000, token="0a1b2c3e")
    old_taken = old_taken.rename(str(old_taken) + ".taken")
    fresh_tmp = root / "inbox" / "image-preparer" / f"{now:013d}-rulz-image-crawler-0a1b2c3f.json.tmp"
    fresh_tmp.write_bytes(b"{")
    stranger = root / "inbox" / "image-preparer" / "notes.txt"
    stranger.write_text("mine")
    assert rs.poll("image-preparer") == []
    assert not old.exists() and not old_taken.exists()
    assert fresh_tmp.exists() and stranger.exists()


def test_poll_takes_the_oldest_first_and_each_app_reads_only_its_own_inbox(root, tmp_path):
    import time

    now = int(time.time() * 1000)
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    (root / "inbox" / "training-captioner").mkdir()
    _handover(root, _good([str(b)]), at=now - 1000, token="00000002")
    _handover(root, _good([str(a)]), at=now - 2000, token="00000001")
    other = _handover(root, _good([str(a)]), receiver="training-captioner")
    got = rs.poll("image-preparer")
    assert [g.request.paths for g in got] == [(str(a),), (str(b),)]
    assert other.exists()


def test_a_folder_hand_over_needs_the_folder(root, tmp_path):
    folder = tmp_path / "set"
    folder.mkdir()
    _handover(root, {"version": 1, "from": "image-organizer", "to": "image-preparer", "kind": "folder",
                     "paths": [str(folder)], "at": 5}, sender="image-organizer")
    (got,) = rs.poll("image-preparer")
    assert got.request.kind == "folder" and got.request.paths == (str(folder),)


def test_poll_never_raises(root, monkeypatch):
    def broken(*a, **k):
        raise PermissionError("denied")

    assert rs.poll("../../x") == [] and rs.poll("") == [] and rs.poll(None) == []  # not an app id
    monkeypatch.setattr(rs.os, "listdir", broken)
    assert rs.poll("image-preparer") == []


def test_poll_without_an_inbox_makes_none(root):
    (root / "inbox" / "image-preparer").rmdir()
    assert rs.poll("image-preparer") == []
    assert not (root / "inbox" / "image-preparer").exists()
