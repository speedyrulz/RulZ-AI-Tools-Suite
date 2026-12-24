"""Restore points (captioner/restore.py), the lock they use, and putting captions back in the list with undo."""
import errno
import itertools
import json
import os
import subprocess
import sys
import time

import pytest

from captioner import config, filelock, model as model_mod, restore, vast
from captioner.model import ERROR, IDLE, ImageModel, caption_path, read_caption
from test_review_undo import _file, _model

DAY = 86400


@pytest.fixture(autouse=True)
def app_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "APP_DIR", tmp_path / "app")
    monkeypatch.setattr(restore, "WAIT", 0.001)
    return tmp_path / "app"


def _img(tmp_path, name, caption=None):
    """An image (its content doesn't matter here) with this caption file; None: no caption file."""
    p = tmp_path / name
    p.write_bytes(b"image")
    if caption is not None:
        p.with_suffix(".txt").write_bytes(caption.encode("utf-8"))
    return str(p)


def _point(changes=(("a.png", "old", True, "new", True),), **kw):
    p = restore.begin(kw.pop("kind", restore.RUN), kw.pop("label", "captioning"), len(changes), **kw)
    p.log(changes)
    p.close()
    return p.id


def _dir(id):
    return config.APP_DIR / "restore" / id


def _age(id, days):
    meta = json.loads((_dir(id) / "meta.json").read_text("utf-8"))
    (_dir(id) / "meta.json").write_text(json.dumps(dict(meta, created=time.time() - days * DAY)), "utf-8")


def _tuples(id):
    return [tuple(c) for c in restore.load(id)]


# ------------------------------------------------------------------ writing and loading
def test_a_point_round_trip(app_dir):
    before = time.time()
    p = restore.begin(restore.EDIT, "find and replace", 2)
    p.log([("a.png", "old", True, "new", True), ("b.png", "", False, "b", True)])
    assert p.count == 2
    p.close()
    p.close()  # a second time does nothing
    [info] = restore.points()
    assert info == (p.id, info.created, "find and replace", "edit", 2, False) and info.created >= before
    assert _tuples(p.id) == [("a.png", "old", True, "new", True), ("b.png", "", False, "b", True)]
    assert sorted(os.listdir(_dir(p.id))) == ["log.jsonl", "meta.json", "point.lock"]
    with pytest.raises(OSError):
        p.log([("a.png", "", True, "", True)])


@pytest.mark.parametrize("text", ["a\nline\r\n", "\r", "\u2028 \x85\x00", "日本🐈", "\udce9 lone", '"\\{', " \n"])
def test_any_text_and_path_is_kept_exactly(text):
    path = f"C:\\x\udcff\\{text}.png"
    assert _tuples(_point([(path, text, True, text + "!", True)])) == [(path, text, True, text + "!", True)]


def test_a_crash_keeps_every_logged_change(tmp_path):
    code = ("import sys, os; sys.path.insert(0, sys.argv[1]); from captioner import restore\n"
            "p = restore.begin('run', 'captioning', 9)\n"
            "for i in range(5): p.log([(f'{i}.png', 'old', True, 'new', True)])\n"
            "os._exit(1)")
    env = dict(os.environ, RULZ_CAPTIONER_DIR=str(config.APP_DIR))
    root = os.path.dirname(os.path.dirname(os.path.abspath(restore.__file__)))
    assert subprocess.run([sys.executable, "-c", code, root], env=env).returncode == 1
    [info] = restore.points()
    assert info.count == 5 and not info.active  # counted from the log; the system freed the lock
    assert [c.path for c in restore.load(info.id)] == [f"{i}.png" for i in range(5)]


def test_a_torn_last_line_and_broken_lines_are_passed_over():
    id = _point()
    log = _dir(id) / "log.jsonl"
    good = log.read_bytes()
    junk = [b"[1]", b"{}", b'{"p": 1, "b": "", "bf": true, "a": "", "af": true}', b"\xff\xfe", b"\x00\x00",
            b'{"p": "x", "b": null, "bf": true, "a": "", "af": true}',
            b'{"p": "x", "b": "", "bf": 1, "a": "", "af": 1}',
            b'{"p": "x", "skip": true}', b'{"p": "a.png", "skip": 1}', b"[" * 100_000]
    log.write_bytes(b"\n".join(junk) + b"\n" + good + good[:-20])
    assert _tuples(id) == [("a.png", "old", True, "new", True)]


def test_chains():
    id = _point([("a", "1", True, "2", True), ("b", "", False, "x", True), ("a", "2\n", True, "3", True),
                 ("a", "3", True, "", False), ("b", "", False, "y", True)])  # (b: its first write never came)
    assert _tuples(id) == [("a", "1", True, "", False), ("b", "", False, "y", True)]
    # a caption that came from elsewhere in between is the one to go back to
    assert _tuples(_point([("a", "1", True, "2", True), ("a", "by hand", True, "3", True),
                           ("a", "3", True, "4", True)])) == [("a", "by hand", True, "4", True)]
    # an empty caption file is not a missing one
    assert _tuples(_point([("a", "1", True, "", True), ("a", "", False, "3", True)])) == [("a", "", False, "3", True)]


def test_skip_takes_off_the_newest_line_of_its_path():
    p = restore.begin(restore.EDIT, "x")
    p.log([("a", "1", True, "2", True), ("b", "1", True, "2", True), ("a", "2", True, "3", True)])
    p.skip("a")
    p.skip("never logged")
    assert p.count == 2
    p.skip("b")
    p.skip("b")
    assert p.count == 1
    p.close()
    assert _tuples(p.id) == [("a", "1", True, "2", True)] and restore.points()[0].count == 1


def test_a_point_with_nothing_left_is_deleted():
    p = restore.begin(restore.EDIT, "x")
    p.log([("a", "1", True, "2", True)])
    p.skip("a")
    p.close()
    restore.begin(restore.EDIT, "y").close()
    assert restore.points() == [] and os.listdir(config.APP_DIR / "restore") == []


def test_20000_changes_are_fast():
    changes = [(f"C:\\data\\set\\{i}.png", "old caption " * 40, True, "new caption " * 40, True) for i in range(20_000)]
    start = time.perf_counter()
    p = restore.begin(restore.EDIT, "find and replace", len(changes))
    p.log(changes)
    p.close()
    logged = time.perf_counter() - start
    assert restore.points()[0].count == 20_000 and len(restore.load(p.id)) == 20_000
    print(f"logged in {logged:.2f} s, all in {time.perf_counter() - start:.2f} s")
    assert logged < 5


# ------------------------------------------------------------------ going on with a vast.ai run's point
def test_a_vast_point_is_gone_on_with():
    id = _point([("a", "1", True, "2", True)], kind=restore.VAST, label="vast.ai run", run_id="v1")
    assert id == "vast-v1"
    _age(id, 40)
    with open(_dir(id) / "log.jsonl", "ab") as f:
        f.write(b'{"p": "torn')  # the crash
    p = restore.begin(restore.VAST, "recovered", 5, run_id="v1")
    assert p.count == 1
    p.log([("b", "", False, "x", True), ("a", "2", True, "3", True)])
    assert p.count == 2 and [(i.count, i.active) for i in restore.points()] == [(2, True)]
    p.close()
    [info] = restore.points()
    assert info[2:] == ("vast.ai run", "vast", 2, False) and time.time() - info.created < 60
    assert _tuples(id) == [("a", "1", True, "3", True), ("b", "", False, "x", True)]
    restore.begin(restore.VAST, "nothing new", run_id="v1").close()  # what it held stays
    assert restore.points()[0].count == 2


def test_two_holders():
    p = restore.begin(restore.VAST, "x", run_id="v1")
    p.log([("a", "1", True, "2", True)])
    with pytest.raises(restore.PointInUse) as e:
        restore.begin(restore.VAST, "x", run_id="v1")
    assert isinstance(e.value, OSError) and "Another open window" in str(e.value)
    p.log([("b", "1", True, "2", True)])  # the first one is not disturbed
    p.close()
    assert len(restore.load(p.id)) == 2
    restore.begin(restore.VAST, "x", run_id="v1").close()


@pytest.mark.parametrize("run_id", ["../x", "a/b", "a\\b", "", ".", "v1.", "x" * 200])
def test_a_run_id_that_is_no_folder_name_is_refused(run_id):
    with pytest.raises(OSError):
        restore.begin(restore.VAST, "x", run_id=run_id)
    assert restore.load("vast-" + run_id) == [] and restore.load("../restore") == []


def test_filelock(tmp_path):
    path = tmp_path / "x.lock"
    assert filelock.take(path, create=False) is None and not path.exists()
    fd = filelock.take(path)
    with pytest.raises(filelock.Held):
        filelock.take(path)
    filelock.release(fd)
    filelock.release(None)
    fd = filelock.take(path, create=False)
    assert fd is not None
    filelock.release(fd)
    held = vast.lock_run("v9")  # vast.ai runs use the same lock
    with pytest.raises(vast.RunInUse):
        vast.lock_run("v9")
    vast.unlock_run(held)
    assert not vast.run_in_use("v9")


# ------------------------------------------------------------------ a full disk
def _full(*a):
    raise OSError(errno.ENOSPC, "No space left on device")


class HalfFull:
    """The log file on a disk that fills up: it takes part of a write, then fails."""

    def __init__(self, f, takes, truncates=True):
        self.f, self.takes, self.truncates = f, takes, truncates

    def write(self, data):
        if not self.takes:
            _full()
        n = self.f.write(bytes(data[:self.takes]))
        self.takes = 0
        return n

    def truncate(self, size):
        return self.f.truncate(size) if self.truncates else _full()

    def fileno(self):
        return self.f.fileno()

    def close(self):
        self.f.close()


@pytest.mark.parametrize("truncates", [True, False])
@pytest.mark.parametrize("takes", [0, 1, 30, 75, 100])
def test_a_full_disk_while_logging(takes, truncates):
    p = restore.begin(restore.RUN, "x")
    p.log([("a", "1", True, "2", True)])
    real = p._f
    p._f = HalfFull(real, takes, truncates)
    with pytest.raises(OSError, match="No space"):
        p.log([("b", "1", True, "2", True), ("c", "1", True, "2", True)])
    assert p.count == 1
    p._f = real  # room again: the next line must not be glued to the torn one
    p.log([("d", "1", True, "2", True)])
    assert p.count == 2
    p.close()
    paths = [c.path for c in restore.load(p.id)]
    # a whole line that could not be taken back is harmless (its caption was never written)
    assert paths in ([["a", "d"]] if truncates else [["a", "d"], ["a", "b", "d"]])
    assert restore.points()[0].count == len(paths)


def test_a_failed_fsync_takes_the_lines_back(monkeypatch):
    p = restore.begin(restore.RUN, "x")
    with monkeypatch.context() as m:
        m.setattr(os, "fsync", _full)
        with pytest.raises(OSError):
            p.log([("a", "1", True, "2", True)])
    p.log([("b", "1", True, "2", True)])
    p.close()
    assert [c.path for c in restore.load(p.id)] == ["b"]


def test_begin_on_a_full_disk_leaves_nothing_behind(monkeypatch):
    monkeypatch.setattr(os, "fsync", _full)
    with pytest.raises(OSError, match="No space"):
        restore.begin(restore.RUN, "x")
    assert os.listdir(config.APP_DIR / "restore") == []


def test_begin_that_cannot_go_on_leaves_the_point_as_it_was(monkeypatch):
    id = _point(kind=restore.VAST, run_id="v1")
    was = {n: (_dir(id) / n).read_bytes() for n in os.listdir(_dir(id))}
    with monkeypatch.context() as m:
        m.setattr(os, "fsync", _full)
        with pytest.raises(OSError):
            restore.begin(restore.VAST, "x", run_id="v1")
    assert {n: (_dir(id) / n).read_bytes() for n in os.listdir(_dir(id))} == was
    assert [i.active for i in restore.points()] == [False]


def test_begin_without_a_lock_or_a_folder(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(filelock, "take", lambda *a, **k: None)
        with pytest.raises(OSError, match="locked"):
            restore.begin(restore.RUN, "x")
    assert os.listdir(config.APP_DIR / "restore") == []
    (config.APP_DIR / "restore").rmdir()
    (config.APP_DIR / "restore").write_text("a file of that name")
    with pytest.raises(OSError):
        restore.begin(restore.RUN, "x")
    assert restore.points() == [] and restore.prune() == 0 and restore.delete_all() == (0, 0)


def test_close_never_raises_and_the_log_is_counted_then(monkeypatch):
    p = restore.begin(restore.RUN, "x")
    p.log([("a", "1", True, "2", True)])
    with monkeypatch.context() as m:
        m.setattr(os, "replace", _full)
        p.close()
    [info] = restore.points()
    assert (info.count, info.active) == (1, False)
    assert "meta.json.tmp" not in os.listdir(_dir(p.id))


# ------------------------------------------------------------------ the list, and deleting
def test_points_leaves_broken_folders_out():
    root = config.APP_DIR / "restore"
    good = _point()
    for i, meta in enumerate((None, "", "[]", "{}", '{"created": "x", "label": "", "kind": ""}',
                              '{"created": NaN, "label": "", "kind": ""}', '{"created": 1, "label": 2, "kind": ""}')):
        d = root / f"20260101-00000{i}-abcdef"
        d.mkdir()
        (d / "log.jsonl").write_bytes((_dir(good) / "log.jsonl").read_bytes())
        if meta is not None:
            (d / "meta.json").write_text(meta)
    no_log = _point()
    (_dir(no_log) / "log.jsonl").unlink()
    (root / "a file").write_text("x")
    assert [i.id for i in restore.points()] == [good]


def test_a_point_another_look_has_locked_for_a_moment_is_not_in_use(monkeypatch):
    p = restore.begin(restore.RUN, "captioning")
    p.log([("/x/a.png", "old", True, "new", True)])
    assert restore.points()[0].active
    p.close()
    real, held = filelock.take, []

    def take(path, create=True):
        if not held:
            held.append(path)
            raise filelock.Held(path)
        return real(path, create)
    monkeypatch.setattr(filelock, "take", take)
    assert not restore.points()[0].active and held


def test_points_are_newest_first():
    a, b, c = _point(), _point(), _point()
    for id, days in ((a, 2), (b, 1), (c, 3)):
        _age(id, days)
    assert [i.id for i in restore.points()] == [b, a, c]


def test_prune(monkeypatch):
    old = [_point() for _ in range(12)]
    for n, id in enumerate(old):
        _age(id, 31 + n)
    assert restore.prune() == 2  # the last 10 stay, however old
    assert {i.id for i in restore.points()} == set(old[:10])
    new = _point()
    assert restore.prune() == 1 and not _dir(old[9]).exists()
    assert restore.prune(now=time.time() + 100 * DAY) == 0 and _dir(new).exists()


def test_prune_leaves_active_points_foreign_files_and_new_ones(monkeypatch):
    monkeypatch.setattr(restore, "KEEP_LAST", 0)
    root = config.APP_DIR / "restore"
    active = restore.begin(restore.VAST, "x", run_id="v1")
    active.log([("a", "1", True, "2", True)])
    _age(active.id, 90)
    mixed, recent = _point(), _point()
    _age(mixed, 90)
    (_dir(mixed) / "mine.txt").write_text("keep")
    (root / "my own folder").mkdir()
    (root / "my own folder" / "log.jsonl").write_text("keep")
    broken = root / "20200101-000000-abcdef"
    broken.mkdir()
    (broken / "log.jsonl").write_text("")
    os.utime(broken, (1e9, 1e9))
    os.utime(root / "my own folder", (1e9, 1e9))
    assert restore.prune() == 2  # `mixed` and the broken one
    assert {i.id for i in restore.points()} == {active.id, recent}
    assert os.listdir(_dir(mixed)) == ["mine.txt"] and not broken.exists()
    assert (root / "my own folder" / "log.jsonl").read_text() == "keep"
    active.close()
    assert len(restore.load(active.id)) == 1


def test_prune_leaves_what_it_cannot_look_at(monkeypatch):
    monkeypatch.setattr(restore, "KEEP_LAST", 0)
    id = _point()
    _age(id, 90)

    def denied(folder):
        raise PermissionError(errno.EACCES, "denied")
    with monkeypatch.context() as m:
        m.setattr(restore, "_read_meta", denied)
        assert restore.prune() == 0 and restore.points() == []
    assert restore.points()[0].id == id


def test_a_point_gone_on_with_since_it_was_looked_at_is_not_pruned(monkeypatch):
    monkeypatch.setattr(restore, "KEEP_LAST", 0)
    id = _point(kind=restore.VAST, run_id="v1")
    _age(id, 90)
    real = restore._delete

    def late(folder, created):  # another window goes on with the run just before it is deleted
        p = restore.begin(restore.VAST, "x", run_id="v1")
        p.log([("b", "1", True, "2", True)])
        p.close()
        return real(folder, created)
    monkeypatch.setattr(restore, "_delete", late)
    assert restore.prune() == 0 and len(restore.load(id)) == 2


def test_delete_all_skips_active_points_and_foreign_files(tmp_path):
    root = config.APP_DIR / "restore"
    a, b = _point(), _point()
    (_dir(b) / "mine.txt").write_text("keep")
    active = restore.begin(restore.RUN, "x")
    active.log([("a", "1", True, "2", True)])
    being_made = root / "20260101-000000-abcdef"  # by another window, this moment
    being_made.mkdir()
    img = _img(tmp_path, "a.png", "caption")
    assert restore.delete_all() == (2, 1)
    assert not _dir(a).exists() and os.listdir(_dir(b)) == ["mine.txt"] and being_made.exists()
    assert [i.id for i in restore.points()] == [active.id]
    active.log([("b", "1", True, "2", True)])
    active.close()
    assert len(restore.load(active.id)) == 2 and read_caption(img) == ("caption", True)
    assert restore.delete_all() == (1, 0) and restore.points() == []


def test_deleting_never_follows_a_link(tmp_path):
    id = _point()
    outside = tmp_path / "outside"
    _dir(id).rename(outside)
    try:
        os.symlink(outside, _dir(id), target_is_directory=True)
    except OSError:
        pytest.skip("no right to make links here")
    assert restore.points() == [] and restore.delete_all() == (0, 0)
    assert restore.prune(now=time.time() + 100 * DAY) == 0
    assert sorted(os.listdir(outside)) == ["log.jsonl", "meta.json", "point.lock"]


# ------------------------------------------------------------------ state and put_file
@pytest.mark.parametrize("before, after, disk, want", [
    (("old", True), ("new", True), "new", "changed"),
    (("old", True), ("new", True), "new\r\n", "changed"),
    (("old", True), ("new", True), "old", "same"),
    (("old", True), ("new", True), "else", "other"),
    (("old", True), ("new", True), None, "other"),
    (("old", True), ("new", True), "", "other"),
    (("same\n", True), ("same", True), "same", "same"),
    (("", False), ("new", True), None, "same"),
    (("", False), ("new", True), "", "same"),
    (("", False), ("new", True), "new", "changed"),
    (("", True), ("new", True), None, "other"),
    (("", True), ("new", True), " \n", "same"),
    (("old", True), ("", False), None, "changed"),
    (("", True), ("", False), None, "changed"),
    (("", True), ("", False), "", "same"),
    (("old", True), ("", True), None, "other"),
])
def test_state(tmp_path, before, after, disk, want):
    p = _img(tmp_path, "a.png", disk)
    assert restore.state(restore.Change(p, *before, *after)) == (want, disk or "", disk is not None)


def test_state_of_what_cannot_be_read(tmp_path):
    p = _img(tmp_path, "a.png")
    (tmp_path / "a.txt").mkdir()  # a folder of that name
    assert restore.state(restore.Change(p, "", False, "x", True))[0] == restore.UNREADABLE
    assert restore.state(restore.Change("a\0b.png", "", False, "x", True))[0] == restore.UNREADABLE
    assert restore.state(restore.Change(str(tmp_path / "no.png"), "", False, "x", True)) == ("gone", "", False)


def test_put_file(tmp_path):
    p = _img(tmp_path, "a.png", "x")
    restore.put_file(p, "two\nlines\n", True)
    assert (tmp_path / "a.txt").read_bytes() == b"two\nlines\n"
    with pytest.raises(OSError):
        restore.put_file(p, "\ud800", True)
    assert (tmp_path / "a.txt").read_bytes() == b"two\nlines\n"
    restore.put_file(p, "", False)
    restore.put_file(p, "", False)  # missing is fine
    assert not (tmp_path / "a.txt").exists() and os.path.exists(p)
    restore.put_file(p, "text without a file", False)  # can't be: never thrown away
    assert (tmp_path / "a.txt").read_bytes() == b"text without a file"


# ------------------------------------------------------------------ the list: put_back, undo, redo
def test_put_back_and_its_undo(tmp_path):
    m = _model(tmp_path, ["old"])
    m.set_caption(0, "new")
    stats = []
    m.stats_changed.connect(lambda: stats.append(1))
    assert m.put_back(0, "old", True, "new", True) == "" and _file(tmp_path, 0) == "old" and len(stats) == 1
    assert m.undo() == ("edit", 1, 0) and _file(tmp_path, 0) == "new"
    assert m.redo() == ("edit", 1, 0) and _file(tmp_path, 0) == "old"
    n = len(m.history.undo)
    assert m.put_back(0, "old", True, "old", True) == "" and len(m.history.undo) == n  # nothing to change


def test_put_back_to_no_file(tmp_path):
    m = _model(tmp_path, [None])
    m.set_caption(0, "new")
    assert m.put_back(0, "", False, "new", True) == ""
    assert _file(tmp_path, 0) is None and not m.items[0]["has_file"] and m.captioned == 0
    assert m.undo() == ("edit", 1, 0) and _file(tmp_path, 0) == "new" and m.captioned == 1
    assert m.redo() == ("edit", 1, 0) and _file(tmp_path, 0) is None and m.captioned == 0  # removed again
    assert m.put_back(0, "new", True, "", False) == "" and _file(tmp_path, 0) == "new"
    assert m.undo() == ("edit", 1, 0) and _file(tmp_path, 0) is None
    # an empty caption file is something else than none
    assert m.put_back(0, "", True, "", False) == "" and _file(tmp_path, 0) == ""
    assert m.undo() == ("edit", 1, 0) and _file(tmp_path, 0) is None
    assert m.redo() == ("edit", 1, 0) and _file(tmp_path, 0) == ""


def test_put_back_of_many_is_one_step(tmp_path):
    m = _model(tmp_path, ["a", None, "c"])
    for row in range(3):
        m.set_caption(row, f"new {row}")
    m.history.clear()
    g = m.history.group("restore")
    for row, (text, had) in enumerate((("a", True), ("", False), ("c", True))):
        assert m.put_back(row, text, had, f"new {row}", True, group=g) == ""
    assert [_file(tmp_path, i) for i in range(3)] == ["a", None, "c"]
    assert m.undo() == ("restore", 3, 0) and [_file(tmp_path, i) for i in range(3)] == ["new 0", "new 1", "new 2"]
    assert m.redo() == ("restore", 3, 0) and [_file(tmp_path, i) for i in range(3)] == ["a", None, "c"]


def _refused(m, tmp_path, *args):
    """put_back refuses, says why, and neither the file nor the undo steps change."""
    was, steps = _file(tmp_path, 0), len(m.history.undo)
    why = m.check_put_back(0, *args[2:])
    assert why and m.put_back(0, *args)
    assert _file(tmp_path, 0) == was and len(m.history.undo) == steps
    return why


def test_put_back_refuses_a_caption_that_is_not_the_expected_one(tmp_path):
    m = _model(tmp_path, ["new"])
    assert "changed since" in _refused(m, tmp_path, "old", True, "something else", True)
    assert "changed since" in _refused(m, tmp_path, "old", True, "", False)
    m.items[0]["unsaved"] = "typed"
    assert "typed" in _refused(m, tmp_path, "old", True, "new", True) and m.items[0]["unsaved"] == "typed"
    m.items[0]["unsaved"] = ""  # everything deleted in the box is typing too
    assert _refused(m, tmp_path, "old", True, "new", True)


@pytest.mark.parametrize("has_file", [True, False])
def test_put_back_refuses_and_shows_a_caption_changed_on_disk(tmp_path, has_file):
    m = _model(tmp_path, ["new"])
    (tmp_path / "0.txt").write_text("another program", encoding="utf-8")
    assert "another program" in _refused(m, tmp_path, "", has_file, "new", True)
    assert m.items[0]["caption"] == "another program"
    (tmp_path / "0.txt").unlink()
    assert _refused(m, tmp_path, "old", True, "another program", True)
    assert m.items[0]["caption"] == "" and not m.items[0]["has_file"]
    assert m.put_back(0, "old", True, "", False) == "" and _file(tmp_path, 0) == "old"


def test_put_back_goes_by_the_file_when_the_list_is_behind(tmp_path):
    """The user was shown what the file holds (a write that failed half way emptied it), not what the list says."""
    m = _model(tmp_path, ["old"])
    (tmp_path / "0.txt").write_text("", encoding="utf-8")
    assert m.put_back(0, "old", True, "", True) == "" and _file(tmp_path, 0) == "old"
    assert m.items[0]["caption"] == "old" and m.captioned == 1
    assert m.undo() == ("edit", 1, 0) and _file(tmp_path, 0) == ""


def test_holds(tmp_path):
    p = _img(tmp_path, "a.png", "old")
    assert restore.holds(p, "old\n", True) and not restore.holds(p, "older", True) and not restore.holds(p, "", False)
    (tmp_path / "a.txt").write_text("", encoding="utf-8")
    assert not restore.holds(p, "old", True) and restore.holds(p, "", True)
    (tmp_path / "a.txt").unlink()
    assert not restore.holds(p, "old", True) and restore.holds(p, "", False)
    (tmp_path / "a.txt").mkdir()  # can't be read: nobody knows
    assert not restore.holds(p, "old", True) and not restore.holds(p, "", False)


def test_put_back_knows_an_empty_file_from_none(tmp_path):
    m = _model(tmp_path, [""])
    (tmp_path / "0.txt").unlink()
    assert _refused(m, tmp_path, "old", True, "", True) and not m.items[0]["has_file"]
    m = _model(tmp_path, [""])
    assert m.put_back(0, "old", True, "", False) == ""  # an empty one holds nothing to lose


def test_put_back_refuses_an_unreadable_caption(tmp_path):
    m = _model(tmp_path, [None])
    (tmp_path / "0.txt").mkdir()
    assert m.check_put_back(0, "", False) and m.put_back(0, "x", True, "", False)  # since it was added
    m = ImageModel()
    m.add_paths([str(tmp_path / "0.png")])
    assert m.items[0]["unreadable"]
    assert "read" in m.check_put_back(0, "", False) and m.put_back(0, "x", True, "", False)
    assert (tmp_path / "0.txt").is_dir() and m.history.undo == []


def test_put_back_says_why_it_could_not_write(tmp_path, monkeypatch):
    m = _model(tmp_path, ["new"])
    with monkeypatch.context() as c:
        c.setattr(model_mod, "write_caption", _full)
        assert "No space" in m.put_back(0, "old", True, "new", True)
        c.setattr(model_mod.os, "remove", _full)
        assert "No space" in m.put_back(0, "", False, "new", True)
    assert m.items[0]["caption"] == "new" and m.items[0]["status"] == ERROR
    assert "can't be saved" in m.put_back(0, "\ud800", True, "new", True)
    assert _file(tmp_path, 0) == "new" and m.history.undo == [] and m._recording
    assert m.put_back(0, "old", True, "new", True) == "" and m.items[0]["status"] == IDLE


def test_changes_recorded_without_the_last_field_still_undo(tmp_path):
    m = _model(tmp_path, ["new"])
    m.history.record(None, (m.items[0]["path"], "", False, "new"))
    assert m.undo() == ("edit", 1, 0) and _file(tmp_path, 0) is None
    assert m.redo() == ("edit", 1, 0) and _file(tmp_path, 0) == "new"


@pytest.mark.parametrize("start", [None, "", "start"])
def test_undo_and_redo_in_every_order(tmp_path, start):
    """Every sequence of four of: an edit, a removal, a new text put back, undo, redo. After each step the list and the
    disk hold what a plain list of versions says."""
    path = str(tmp_path / "0.png")
    for n, ops in enumerate(itertools.product("erpUR", repeat=4)):
        if start is None:
            if os.path.exists(caption_path(path)):
                os.remove(caption_path(path))
            m = _model(tmp_path, [None])
        else:
            m = _model(tmp_path, [start])
        versions, at = [start], 0
        for i, op in enumerate(ops):
            now = versions[at]
            if op == "U":
                assert (m.undo() is None) == (at == 0)
                at = max(0, at - 1)
            elif op == "R":
                assert (m.redo() is None) == (at == len(versions) - 1)
                at = min(len(versions) - 1, at + 1)
            else:
                new = None if op == "r" else f"{op}{i}"
                if op == "e":
                    m.set_caption(0, new)
                else:
                    assert m.put_back(0, new or "", new is not None, now or "", now is not None) == ""
                if new != now:
                    versions, at = versions[:at + 1] + [new], at + 1
            it = m.items[0]
            assert _file(tmp_path, 0) == versions[at] == (it["caption"] if it["has_file"] else None), (ops, i)
            assert m.captioned == bool(versions[at])


def test_a_restore_from_start_to_end(tmp_path):
    """A run over three images, then back: one in the list, one off it, one changed since."""
    m = _model(tmp_path, ["a", None, "c"])
    paths = [it["path"] for it in m.items]
    p = restore.begin(restore.RUN, "captioning", 3)
    for row, path in enumerate(paths):
        p.log([(path, *read_caption(path), f"run {row}", True)])
        m.set_caption(row, f"run {row}")
    p.close()
    m.set_caption(2, "mine")
    m.remove_rows([1])
    changes = restore.load(p.id)
    assert [restore.state(c)[0] for c in changes] == ["changed", "changed", "other"]
    assert m.put_back(0, changes[0].before, changes[0].had_file, changes[0].after, changes[0].has_file) == ""
    restore.put_file(changes[1].path, changes[1].before, changes[1].had_file)
    assert m.put_back(1, changes[2].before, changes[2].had_file, changes[2].after, changes[2].has_file)
    assert [_file(tmp_path, i) for i in range(3)] == ["a", None, "mine"]
    assert [restore.state(c)[0] for c in changes] == ["same", "same", "other"]
