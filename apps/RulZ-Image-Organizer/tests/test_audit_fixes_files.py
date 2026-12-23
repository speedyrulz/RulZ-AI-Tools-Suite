"""Copy, move, export and XMP sidecars: a folder that can't be written, a destination on another volume behind the same
drive letter, a photo that is a link, a library that is busy at the end of a move, and very long file names."""
import errno
import os
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rulz import export, transfer, xmp
from rulz.faces import DetectedFace, FaceAttrs

EMB = np.ones(128, np.float32) / np.sqrt(128)


def _photo(db, folder, name):
    """A photo in the library as the scan saw it: ``(id, path)``. An existing file (a link) is used as it is."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if not os.path.lexists(path):
        Image.new("RGB", (64, 48), (120, 90, 160)).save(path, "JPEG")
    if db.one("SELECT id FROM folders WHERE path=?", (str(folder),)) is None:
        db.add_folder(str(folder))
    fid = db.one("SELECT id FROM folders WHERE path=?", (str(folder),))[0]
    st = path.stat()
    pid = db.x("INSERT INTO photos(folder_id, path, size, mtime, fp, width, height, faces_done) "
               "VALUES(?,?,?,?,?,64,48,1)", (fid, str(path), st.st_size, st.st_mtime, f"fp-{name}")).lastrowid
    return pid, path


def _person(db, name, *photo_ids):
    person = db.create_person(name)
    for pid in photo_ids:
        fid = db.insert_face(pid, DetectedFace((0.2, 0.2, 0.5, 0.5), 0.9, EMB, FaceAttrs()))
        db.x("UPDATE faces SET person_id=?, assigned_by='user' WHERE id=?", (person, fid))
    return person


def _length(name):
    """In the units the limit of 255 counts in."""
    return len(name.encode("utf-16-le")) // 2 if os.name == "nt" else len(os.fsencode(name))


# ---- 16: a folder that can be listed but not written ---------------------------------------------------------------
def _refuse_new_files(monkeypatch, folder):
    """Every new file in ``folder`` is refused; the names that were tried."""
    tried, real = [], os.open

    def refuse(path, *a, **kw):
        if os.path.dirname(os.fspath(path)) == str(folder):
            tried.append(path)
            if len(tried) > 50:
                pytest.fail("still trying new names in a folder that can't be written")
            raise PermissionError(errno.EACCES, "Permission denied", path)
        return real(path, *a, **kw)

    monkeypatch.setattr(os, "open", refuse)
    return tried


def test_a_folder_that_cannot_be_written_is_tried_once(db, tmp_path, monkeypatch):
    pid, path = _photo(db, tmp_path / "pics", "a.jpg")
    _person(db, "Anna", pid)
    dest = tmp_path / "protected"
    dest.mkdir()
    # What decides in tempfile.mkstemp whether "permission denied" means "try another name": true for every folder on
    # Windows, whatever its permissions say. mkstemp is not to be used in a user's folder.
    monkeypatch.setattr("tempfile.mkstemp", lambda *a, **kw: pytest.fail("mkstemp can hang on Windows"))
    tried = _refuse_new_files(monkeypatch, dest)
    res = transfer.transfer_photos(db, [pid], str(dest), True)
    assert len(tried) == 1 and (res.copied, res.skipped) == (0, 1)
    assert res.problems == [(str(path), "Permission denied")]
    tried = _refuse_new_files(monkeypatch, path.parent)
    got = xmp.write_sidecars(db)
    assert len(tried) == 1 and got.failed == 1 and "Permission denied" in got.problems[0][1]


def test_a_taken_temporary_name_is_never_opened(tmp_path, monkeypatch):
    names = iter(["taken", "taken", "free"])
    monkeypatch.setattr("secrets.token_urlsafe", lambda n=None: next(names))
    theirs = tmp_path / ".x.taken.rulz-part"
    theirs.write_bytes(b"someone else's")
    made = transfer._new_temp(str(tmp_path), "x")
    assert made == str(tmp_path / ".x.free.rulz-part") and theirs.read_bytes() == b"someone else's"


@pytest.mark.skipif(sys.platform != "win32", reason="folder permissions as Windows has them")
def test_copying_to_a_folder_windows_protects_ends_at_once(tmp_path):
    dest = tmp_path / "protected"
    dest.mkdir()
    src = tmp_path / "a.jpg"
    Image.new("RGB", (64, 48)).save(src)
    # In a process of its own, with a time limit: with the bug it hangs.
    code = textwrap.dedent("""
        import os, sys
        from rulz import transfer, xmp
        from rulz.db import Database
        src, dest, library = sys.argv[1:]
        db = Database(library)
        folder = db.x("INSERT INTO folders(path) VALUES(?)", (os.path.dirname(src),)).lastrowid
        photo = db.x("INSERT INTO photos(folder_id, path, size, mtime, fp) VALUES(?,?,1,1,'x')",
                     (folder, src)).lastrowid
        res = transfer.transfer_photos(db, [photo], dest, True)
        print(res.copied, res.skipped, len(res.problems))
        try:
            xmp.write_sidecar(db, os.path.join(dest, "a.xmp"), b"x")
        except PermissionError:
            print("denied")
    """)
    everyone = "*S-1-1-0"
    subprocess.run(["icacls", str(dest), "/deny", f"{everyone}:(WD,AD)"], check=True, capture_output=True, timeout=30)
    try:
        assert os.listdir(dest) == [] and os.access(dest, os.W_OK)  # looks fine until a file is made
        done = subprocess.run([sys.executable, "-c", code, str(src), str(dest), str(tmp_path / "l.db")],
                              capture_output=True, text=True, timeout=60, cwd=Path(__file__).resolve().parent.parent)
    finally:
        subprocess.run(["icacls", str(dest), "/remove:d", everyone], check=True, capture_output=True, timeout=30)
    assert done.stdout.split() == ["0", "1", "1", "denied"], done.stderr
    assert os.listdir(dest) == []


# ---- 17: the same drive letter, another volume -----------------------------------------------------------------------
def _other_volume(monkeypatch, src, code=errno.EXDEV):
    """A rename of ``src`` fails as it does between two volumes; one inside the destination works."""
    real = transfer._claim

    def claim(a, b):
        if a == str(src):
            raise OSError(code, "Invalid cross-device link")
        real(a, b)

    monkeypatch.setattr(transfer, "_claim", claim)


def test_a_move_to_a_mounted_folder_copies_and_deletes(db, tmp_path, monkeypatch):
    pid, src = _photo(db, tmp_path / "pics", "a.jpg")
    data = src.read_bytes()
    _other_volume(monkeypatch, src)
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "mounted"), False)
    assert (res.moved, res.copied, res.skipped, res.problems) == (1, 0, 0, [])
    assert os.listdir(tmp_path / "mounted") == ["a.jpg"] and (tmp_path / "mounted" / "a.jpg").read_bytes() == data
    assert not src.exists() and res.deleted_photos == [pid]


def test_a_move_to_a_mounted_library_folder_keeps_the_row(db, tmp_path, monkeypatch):
    pid, src = _photo(db, tmp_path / "pics", "a.jpg")
    dest = tmp_path / "mounted"
    dest.mkdir()
    db.add_folder(str(dest))
    _other_volume(monkeypatch, src)
    res = transfer.transfer_photos(db, [pid], str(dest), False)
    assert (res.moved, res.problems) == (1, []) and not src.exists()
    assert db.one("SELECT path FROM photos WHERE id=?", (pid,))[0] == str(dest / "a.jpg")


def test_any_other_error_of_the_rename_is_still_told(db, tmp_path, monkeypatch):
    pid, src = _photo(db, tmp_path / "pics", "a.jpg")
    _other_volume(monkeypatch, src, errno.EACCES)
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "out"), False)
    assert (res.moved, res.skipped) == (0, 1) and src.exists() and os.listdir(tmp_path / "out") == []


# ---- 18: a photo that is a link --------------------------------------------------------------------------------------
def _linked(db, tmp_path, target):
    real = tmp_path / "real" / "z.jpg"
    real.parent.mkdir()
    Image.new("RGB", (64, 48)).save(real)
    (tmp_path / "pics").mkdir()
    link = tmp_path / "pics" / "a.jpg"
    try:
        os.symlink(target or real, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks can't be made here")
    return _photo(db, tmp_path / "pics", "a.jpg")


def test_a_relative_link_is_not_moved_into_nothing(db, tmp_path, monkeypatch):
    pid, link = _linked(db, tmp_path, os.path.join("..", "real", "z.jpg"))
    out = tmp_path / "out" / "deep"
    res = transfer.transfer_photos(db, [pid], str(out), False)
    assert (res.moved, res.skipped) == (0, 1) and "link" in res.problems[0][1]
    assert link.exists() and os.listdir(out) == []
    assert db.one("SELECT COUNT(*) FROM photos")[0] == 1
    # To another drive the picture itself is copied, so that move works.
    monkeypatch.setattr(transfer, "_same_drive", lambda a, b: False)
    res = transfer.transfer_photos(db, [pid], str(out), False)
    assert res.moved == 1 and (out / "a.jpg").is_file() and not (out / "a.jpg").is_symlink()


def test_an_absolute_link_still_moves(db, tmp_path):
    pid, link = _linked(db, tmp_path, None)
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "out"), False)
    assert (res.moved, res.problems) == (1, []) and (tmp_path / "out" / "a.jpg").exists()


# ---- 19: a library that is busy at the end -------------------------------------------------------------------------
def test_a_busy_library_at_the_end_of_a_move_keeps_the_report(db, tmp_path, monkeypatch):
    pid, src = _photo(db, tmp_path / "pics", "a.jpg")

    def busy():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(db, "cleanup_people", busy)
    res = transfer.transfer_photos(db, [pid], str(tmp_path / "out"), False)
    assert res.summary() == "1 photo moved" and res.deleted_photos == [pid] and not src.exists()


# ---- 20: very long names ---------------------------------------------------------------------------------------------
def test_the_family_export_shortens_a_name_that_is_too_long(db, tmp_path, monkeypatch):
    # The library says the name is long; the file itself is found under a short one, as a path over 260 characters
    # can't be made on every Windows PC.
    pid, src = _photo(db, tmp_path / "p", "a.jpg")
    person = _person(db, "Jane", pid)
    given = []

    def copy_in(src, dest, name, taken, sidecars=None, should_stop=None):
        given.append(name)
        return os.path.join(dest, name)

    monkeypatch.setattr(transfer, "_copy_in", copy_in)
    monkeypatch.setattr(export.checks, "row_reason", lambda row: None)
    for name in ("n" * 245 + ".jpg", "\u00e9" * 120 + ".jpg", "holiday . 1.jpg"):
        db.x("UPDATE photos SET path=? WHERE id=?", (str(tmp_path / "p" / name), pid))
        export.export_family_tree(db, person, str(tmp_path / "out"))
    long, accents, normal = given
    assert long.startswith("Jane_undated_nnn") and long.endswith("n.jpg") and _length(long) == 255
    assert accents.startswith("Jane_undated_\u00e9") and accents.endswith("\u00e9.jpg") and _length(accents) <= 255
    assert normal == "Jane_undated_holiday . 1.jpg"


@pytest.mark.skipif(sys.platform == "win32", reason="the path is over 260 characters")
def test_a_photo_with_a_long_name_is_exported(db, tmp_path):
    ids = [_photo(db, tmp_path / "pics", "n" * 245 + end + ".jpg")[0] for end in ("a", "b")]
    res = export.export_family_tree(db, _person(db, "Jane", *ids), str(tmp_path / "out"))
    assert res.written == 2 and res.reasons["not copied"] == 0
    names = sorted(n for n in os.listdir(tmp_path / "out") if n.startswith("Jane_"))  # the second gets " (2)"
    assert len(names) == 2 and all(_length(n) <= 255 for n in names) and any(n.endswith(" (2).jpg") for n in names)


def test_a_second_name_fits_as_well():
    def first(name, n=3):
        it = transfer._candidates(name)
        return [next(it) for _ in range(n)]

    assert first("a.jpg") == ["a.jpg", "a (2).jpg", "a (3).jpg"]
    assert first("a .jpg")[1] == "a  (2).jpg"        # a name that fits is never touched
    exact = "n" * 247 + ".jpg"                       # "n (2).jpg" is 255: it just fits
    assert first(exact, 2)[1] == "n" * 247 + " (2).jpg"
    # cut right after " .", which goes too
    long = "m" * 245 + " ." + "m" * 3 + ".jpg"
    assert first(long)[0] == long and first(long)[1] == "m" * 245 + " (2).jpg"
    wide = "\U0001f600" * 60 + "x" * 11 + ".jpg"     # one character, more than one unit
    assert all(_length(n) <= 255 for n in first(wide))
    assert transfer._fit_name("\ud800" * 300, ".jpg").endswith("\ud800.jpg")  # half a character, as Windows allows


# ---- Show in folder: Explorer splits an unquoted path at its commas ----------------------------------------------
@pytest.mark.parametrize("name", ["Paris,2019", "Paris, 2019", "plain", "Zoë & Ünal"])
def test_show_in_folder_gives_explorer_the_path_in_quotes(tmp_path, monkeypatch, name):
    from rulz.ui import common

    photo = tmp_path / name / "a,b.jpg"
    photo.parent.mkdir()
    photo.write_bytes(b"x")
    calls = []
    monkeypatch.setattr(common.subprocess, "Popen", lambda *a, **k: calls.append((a, k)))
    common.show_in_explorer(str(photo))
    assert calls == [((f'explorer /select,"{os.path.normpath(photo)}"',), {})]
