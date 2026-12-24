"""Fixes from the stability and security audit (2.6.0): what a scan takes in, pictures with long texts, exports, a library
that is damaged, full or busy, names in buttons and labels, the AI server's odd answers, and running on Python 3.10."""
import http.server
import io
import json
import os
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, PngImagePlugin

import test_duplicates_find as dup_kit
import test_xmp as xmp_kit
from rulz import app as app_mod
from rulz import config, duplicates, export, imaging, scanner, search, transfer, xmp
from rulz.ai import client, server
from rulz.ai import settings as ai_settings
from test_ai import _own, _photos, captioner_dir, stub  # noqa: F401 (fixtures)
from test_audit_ui_pages import _wait, window  # noqa: F401 (fixture)

APP = Path(__file__).resolve().parent.parent


class NoFaces:
    body = None

    def detect(self, bgr):
        return []


def _scan(db):
    return scanner.full_scan(db, NoFaces, lambda *a: None, lambda: None, lambda: False)


def _picture(path, colour=(90, 120, 40), **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 240), colour).save(path, **kw)
    return path


# ---- the source --------------------------------------------------------------------------------------------------
def test_no_f_string_needs_a_newer_python_than_3_10():
    """The README and the .bat say 3.10. Before 3.12 the quote and line rules of f-strings are stricter, and newer
    Pythons compile what those refuse without a word."""
    if sys.version_info < (3, 12):  # these refuse it themselves
        for f in APP.glob("rulz/**/*.py"):
            compile(f.read_text(encoding="utf-8"), str(f), "exec")
        return
    bad = []
    for f in [*APP.glob("rulz/**/*.py"), APP / "run.py"]:
        open_ones = []
        with open(f, "rb") as src:
            for t in tokenize.tokenize(src.readline):
                if t.type == tokenize.FSTRING_START:
                    quote = t.string.lstrip("fFrRbB")
                    if any(q == quote for q, _ in open_ones):
                        bad.append(f"{f.name}:{t.start[0]}")
                    open_ones.append((quote, t.start[0]))
                elif t.type == tokenize.FSTRING_END:
                    quote, line = open_ones.pop()
                    if len(quote) == 1 and line != t.end[0]:
                        bad.append(f"{f.name}:{line}")
                elif t.type == tokenize.STRING and any(q in t.string for q, _ in open_ones):
                    bad.append(f"{f.name}:{t.start[0]}")
    assert not bad


# ---- scanning ----------------------------------------------------------------------------------------------------
def test_a_library_folder_with_the_data_folder_in_it_does_not_take_in_the_thumbnails(db, tmp_path, data_dir):
    for i in range(3):
        _picture(tmp_path / "Pictures" / f"{i}.jpg", (40 * i, 90, 10))
    for name in ("thumbs", "faces", "undo"):
        _picture(data_dir / name / "01" / "1.jpg")
    _picture(data_dir / "My scans" / "thumbs" / "own.jpg", (1, 2, 3))  # only RulZ's own folders are left out
    db.add_folder(str(tmp_path))
    for _ in range(3):
        _scan(db)
        assert {Path(r[0]).name for r in db.q("SELECT path FROM photos")} == {"0.jpg", "1.jpg", "2.jpg", "own.jpg"}


def test_thumbnails_an_older_version_took_in_go_at_the_next_scan(db, tmp_path, data_dir):
    _picture(tmp_path / "Pictures" / "a.jpg")
    db.add_folder(str(tmp_path))
    _scan(db)
    folder, thumb = db.one("SELECT id FROM folders")[0], _picture(data_dir / "thumbs" / "07" / "7.jpg", (9, 9, 9))
    db.x("INSERT INTO photos(folder_id, path, size, mtime, faces_done) VALUES(?,?,?,?,1)",
         (folder, str(thumb), thumb.stat().st_size, thumb.stat().st_mtime))
    _scan(db)
    assert [Path(r[0]).name for r in db.q("SELECT path FROM photos")] == ["a.jpg"]


def _long_text_png(path, key, size):
    info = PngImagePlugin.PngInfo()
    info.add_text(key, "x" * size, zip=True)
    return _picture(path, pnginfo=info)


def test_pngs_with_long_texts_are_read_and_the_ones_given_up_on_are_tried_again(db, tmp_path):
    long_text = _long_text_png(tmp_path / "p" / "workflow.png", "workflow", 2 << 20)
    comment = _long_text_png(tmp_path / "p" / "comment.png", "comment", 70_000)  # too long for a JPEG's comment
    db.add_folder(str(tmp_path / "p"))
    _scan(db)
    want = [(320, None), (320, None)]
    assert [tuple(r) for r in db.q("SELECT width, error FROM photos")] == want
    for path, error in ((long_text, "ValueError: Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK"),
                        (comment, "ValueError: Comment is too long")):  # as 2.5.6 left them
        db.x("UPDATE photos SET width=NULL, faces_done=1, error=? WHERE path=?", (error, str(path)))
    db.x("DELETE FROM settings WHERE key='png_text_retried'")
    _scan(db)
    assert [tuple(r) for r in db.q("SELECT width, error FROM photos")] == want


# ---- exports, sidecars, copies -----------------------------------------------------------------------------------
def test_an_exported_picture_has_no_comment_of_the_photo(tmp_path):
    src = _picture(tmp_path / "a.jpg", comment=b"12 Private Street")
    assert b"Private" in src.read_bytes()
    for crop in ("face", "photo"):
        _, (im,) = export.render(str(src), [(.3, .3, .2, .3)], crop, 0)
        im.info["comment"] = b"Private too"
        export._save_jpeg(im, str(tmp_path / "out.jpg"))
        assert b"Private" not in (tmp_path / "out.jpg").read_bytes()
    buf = io.BytesIO()
    imaging.load(str(src), 100).image.save(buf, "JPEG")  # what thumbnails and the AI server get
    assert b"Private" not in buf.getvalue()


@pytest.mark.parametrize("name, folder", [("Con", "_Con"), ("aux", "_aux"), ("NUL.x", "_NUL.x"), ("Lpt1", "_Lpt1"),
                                          ("Connie", "Connie"), ("Anna", "Anna"), ("", "Person")])
def test_an_export_folder_is_never_called_like_a_device(name, folder):
    assert export.folder_name(name) == folder


def test_a_sidecar_is_not_left_behind_when_the_library_cannot_record_it(db, tmp_path):
    _, _, person = xmp_kit._named(db, tmp_path, "a.jpg", "Anna")
    sidecar = tmp_path / "p" / "a.xmp"

    def with_a_busy_library():
        db.x("PRAGMA busy_timeout=50")
        other = sqlite3.connect(db.path)
        other.execute("BEGIN IMMEDIATE")
        try:
            assert xmp.write_sidecars(db).failed == 1
        finally:
            other.rollback()
            other.close()
        assert xmp_kit._leftovers(tmp_path / "p") == []

    with_a_busy_library()
    assert not sidecar.exists()
    assert xmp.write_sidecars(db).written == 1 and xmp_kit._names(sidecar) == ["Anna"]
    db.x("UPDATE people SET name='Anne' WHERE id=?", (person,))
    with_a_busy_library()
    assert xmp_kit._names(sidecar) == ["Anna"]
    assert xmp.write_sidecars(db).written == 1 and xmp_kit._names(sidecar) == ["Anne"]  # still RulZ's own


def test_a_sidecar_that_cannot_be_put_in_place_leaves_the_record_as_it_was(db, tmp_path, monkeypatch):
    sc = str(tmp_path / "a.xmp")
    xmp.write_sidecar(db, sc, b"one")
    monkeypatch.setattr(xmp.time, "sleep", lambda s: None)
    with monkeypatch.context() as m:
        m.setattr(xmp.os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError(13, "in use")))
        with pytest.raises(PermissionError):
            xmp.write_sidecar(db, sc, b"two")
    assert xmp.recorded(db, sc) == xmp.sha256(b"one") and xmp_kit._leftovers(tmp_path) == []
    assert xmp.write_sidecar(db, sc, b"two") == xmp.REPLACED
    with monkeypatch.context() as m:
        m.setattr(xmp, "_claim", lambda *a: (_ for _ in ()).throw(FileExistsError()))
        assert xmp.write_sidecar(db, str(tmp_path / "b.xmp"), b"x") == xmp.TAKEN
    assert xmp.recorded(db, str(tmp_path / "b.xmp")) is None


class _CommitFails:
    """The library's connection on a full drive: everything works until the changes are saved."""

    def __init__(self, conn):
        self._conn = conn

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def execute(self, sql, *args):
        if sql == "COMMIT":
            raise sqlite3.OperationalError("database or disk is full")
        return self._conn.execute(sql, *args)


def test_a_sidecar_is_taken_back_when_saving_its_record_fails_at_the_end(db, tmp_path):
    a, b = str(tmp_path / "a.xmp"), str(tmp_path / "b.xmp")
    xmp.write_sidecar(db, a, b"one")
    conn = db.conn
    db.conn = _CommitFails(conn)
    try:
        for path in (a, b):
            with pytest.raises(sqlite3.OperationalError, match="full"):
                xmp.write_sidecar(db, path, b"two")
    finally:
        db.conn = conn
    assert Path(a).read_bytes() == b"one" and not os.path.exists(b) and xmp_kit._leftovers(tmp_path) == []
    assert xmp.write_sidecar(db, a, b"two") == xmp.REPLACED and xmp.write_sidecar(db, b, b"two") == xmp.CREATED


def test_a_copy_of_a_read_only_file_can_be_removed_again(tmp_path, monkeypatch):
    f = tmp_path / "copy.jpg"
    f.write_bytes(b"x")
    os.chmod(f, stat.S_IREAD)
    if os.name != "nt":  # Windows does this by itself
        real = os.remove

        def remove(p):
            if not os.stat(p).st_mode & stat.S_IWRITE:
                raise PermissionError(5, "Access is denied")
            real(p)

        monkeypatch.setattr(transfer.os, "remove", remove)
    transfer._remove_quietly(str(f))
    assert not f.exists()


# ---- starting, and a library that can't be written ---------------------------------------------------------------
@pytest.fixture
def told(monkeypatch):
    said = []
    monkeypatch.setattr(app_mod, "_tell", lambda title, text: said.append(text))
    return said


def test_a_damaged_library_is_explained_and_left_alone(qapp, data_dir, told):
    data_dir.mkdir(parents=True)
    config.db_path().write_bytes(b"this is not a library" * 100)
    assert app_mod._open_window() is None
    assert len(told) == 1 and str(config.db_path()) in told[0] and "photos are not affected" in told[0]
    assert config.db_path().read_bytes().startswith(b"this is not a library")


@pytest.mark.parametrize("error, title", [
    (sqlite3.OperationalError("database or disk is full"), "Couldn't save the change"),
    (sqlite3.OperationalError("attempt to write a readonly database"), "Couldn't save the change"),
    (sqlite3.OperationalError("disk I/O error"), "Couldn't save the change"),
    (sqlite3.DatabaseError("database disk image is malformed"), "Couldn't save the change"),
    (sqlite3.OperationalError("database is locked"), "Library is busy"),
    (sqlite3.OperationalError("no such column: x"), None),  # a mistake in the program, not the drive
])
def test_a_change_that_cannot_be_saved_is_said(qapp, data_dir, monkeypatch, error, title):
    from rulz.ui import dialogs

    shown, passed = [], []
    monkeypatch.setattr(sys, "excepthook", lambda *a: passed.append(a))
    monkeypatch.setattr(dialogs, "info", lambda parent, t, text: shown.append(t))
    app_mod._install_busy_handler()
    sys.excepthook(type(error), error, None)
    assert (shown, len(passed)) == (([title], 0) if title else ([], 1))


@pytest.mark.parametrize("value", ["garbage", "", "@ByteArray(broken", "@Size(3 4)"])
def test_a_damaged_settings_file_does_not_stop_the_window(qapp, data_dir, value):
    data_dir.mkdir(parents=True)
    (data_dir / "settings.ini").write_text(f"[General]\ngeometry={value}\n", encoding="utf-8")
    from rulz.ui.main_window import MainWindow

    win = MainWindow()
    try:
        assert win.width() >= 1000
    finally:
        win.close()
        win.db.close()


@pytest.mark.skipif(os.name != "nt", reason="only Windows keeps a held lock file from being deleted")
@pytest.mark.parametrize("left", [b"", b"\0" * 40, b"999999\nRulZ\nOLD-PC-NAME\n"])
def test_a_lock_nobody_holds_is_taken_over(data_dir, left):
    data_dir.mkdir(parents=True)
    (data_dir / "rulz.lock").write_bytes(left)
    lock, problem = app_mod.single_instance_lock()
    assert lock is not None, problem
    try:
        assert app_mod.single_instance_lock() == (None, app_mod.ALREADY_OPEN)
        code = ("import sys; from rulz.app import ALREADY_OPEN, single_instance_lock; "
                "sys.exit(0 if single_instance_lock() == (None, ALREADY_OPEN) else 3)")
        assert subprocess.run([sys.executable, "-c", code], cwd=APP, timeout=60).returncode == 0
    finally:
        lock.unlock()


def test_closing_goes_on_when_the_library_is_busy(window, monkeypatch):
    def busy():
        raise sqlite3.OperationalError("database is locked")

    stopped = []
    monkeypatch.setattr(window.library, "flush_settings", busy)
    monkeypatch.setattr(window.viewer, "shutdown", lambda: stopped.append(1))
    window.close()
    assert stopped and window._closed


def test_the_grouping_slider_is_saved_later_when_the_library_was_busy(window, monkeypatch):
    lib, real = window.library, window.db.set_setting
    lib.slider.setValue(50)
    assert lib._threshold_dirty

    def busy(key, value):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(window.db, "set_setting", busy)
    with pytest.raises(sqlite3.OperationalError):
        lib.flush_settings()
    monkeypatch.setattr(window.db, "set_setting", real)
    lib.flush_settings()
    assert window.db.match_threshold() == 0.5


@pytest.mark.parametrize("job, line, windows", [("remove", "Couldn't remove the folder: ", 1),
                                                ("regroup", "Couldn't regroup the faces: ", 0)])
def test_a_job_that_fails_is_called_by_its_name(db, monkeypatch, job, line, windows):
    from rulz.ui import worker

    def fail(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(worker, "_clear_undo", fail)
    monkeypatch.setattr(worker.Database, "remove_folder", fail)
    done, reported = [], []
    t = worker._Thread(job, 1 if job == "remove" else 0.4)
    t.done.connect(done.append)
    t.reported.connect(lambda *a: reported.append(a))
    t.run()
    assert len(done) == 1 and done[0].startswith(line)
    assert len(reported) == windows
    assert not reported or "nothing" not in reported[0][1]


# ---- names on buttons and labels, files that are gone --------------------------------------------------------------
def test_an_ampersand_in_a_name_is_shown_and_makes_no_shortcut(window):
    db = window.db
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,'x',0)")
    db.x("INSERT INTO photos(id,folder_id,path,faces_done) VALUES(1,1,'x/1.jpg',1)")
    db.x("INSERT INTO people(id,name,created_at) VALUES(1,'Tom & Anna',0)")
    db.x("INSERT INTO faces(photo_id,person_id,score,x,y,w,h) VALUES(1,1,.9,.1,.1,.2,.2)")
    album = db.create_album("Mom & Dad")
    from rulz.ui.albums_page import AlbumPage
    from rulz.ui.people_page import PersonPage

    person = window.findChild(PersonPage)
    person.person_id = 1
    person.refresh()
    page = window.findChild(AlbumPage)
    page.album_id = album
    page.refresh()
    for b, text in ((person.name, "Tom && Anna"), (person.not_btn, "Not Tom && Anna"),
                    (person.yes_btn, "Yes, it's Tom && Anna"), (page.name, "Mom && Dad")):
        assert b.text() == text and b.shortcut().isEmpty()


def test_a_name_with_a_tag_in_it_is_plain_text(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel

    from rulz.ui import dialogs
    from rulz.ui.common import label

    text = "Delete “Holiday <s>old</s>”?\nIt can't be undone."
    dlg = dialogs.info_dialog(None, "Title", text)
    body = next(lb for lb in dlg.findChildren(QLabel) if lb.text() == text)
    assert body.textFormat() == Qt.PlainText and label("Tom <b>").textFormat() == Qt.PlainText


def test_merging_someone_who_went_while_the_dialog_was_open_says_so(window, monkeypatch):
    from rulz.db import Gone
    from rulz.ui import dialogs

    window.db.x("INSERT INTO people(id,name,created_at) VALUES(1,'Mom',0),(2,'Dad',0)")
    monkeypatch.setattr(dialogs, "run", lambda dlg: window.db.x("DELETE FROM people") and True)
    with pytest.raises(Gone):
        dialogs.merge_people(window, window.db, [1, 2])


def test_opening_a_file_that_is_gone_says_so(qapp, tmp_path, monkeypatch):
    from rulz.ui import common, dialogs

    def startfile(path):
        raise FileNotFoundError(2, "The system cannot find the file specified")

    said = []
    monkeypatch.setattr(common.os, "startfile", startfile, raising=False)
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: said.append(text))
    gone = str(tmp_path / "away" / "a.jpg")
    common.open_default(gone)
    common.show_in_explorer(gone)
    assert len(said) == 2 and all(gone in s and "can't be found" in s for s in said)


def test_the_heart_goes_back_when_the_favourite_was_not_saved(window, tmp_path, monkeypatch):
    viewer = window.viewer
    monkeypatch.setattr(viewer, "_photo", lambda: SimpleNamespace(id=1, favorite=False))

    def full(*a, **k):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(viewer.ctx, "toggle_favorites", full)
    viewer.fav_btn.setChecked(True)  # as the click left it
    with pytest.raises(sqlite3.OperationalError):
        viewer._toggle_favorite()
    assert not viewer.fav_btn.isChecked()


# ---- searching and duplicates ------------------------------------------------------------------------------------
@pytest.fixture
def dated(db):
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,'x',0)")
    for i, day in enumerate(("2018-06-10", "2019-06-10", "2019-07-10", "2020-06-10", "2019-04-10"), 1):
        when = time.mktime(time.strptime(day + " 12", "%Y-%m-%d %H"))
        db.x("INSERT INTO photos(id,folder_id,path,taken_at,faces_done) VALUES(?,1,?,?,1)", (i, f"x/{i}.jpg", when))
    return db


@pytest.mark.parametrize("text, found", [
    ("june 2018-2019", {1, 2}), ("June 2019 to 2018", {1, 2}), ("june 2018", {1}), ("2018-2019", {1, 2, 3, 5}),
    ("APR\u0130L", {5}), ("apr\u0131l 2019", {5}), ("april", {5})])
def test_a_month_with_a_range_of_years_and_a_turkish_i(dated, text, found):
    assert search.search(dated, text).photo_ids == found


@pytest.mark.parametrize("text", ["birthday in june", "dog and cat; bird", "favourites", "black hat with band"])
def test_a_look_for_the_search_box_offers_finds_its_photos(window, tmp_path, text):
    pid, = _photos(window.db, tmp_path, ["red"])
    sid = window.db.x("INSERT INTO ai_searches(text, created_at) VALUES(?,0)", (text,)).lastrowid
    window.db.x("INSERT INTO ai_answers(search_id, photo_id, found, fp) VALUES(?,?,1,'fp0')", (sid, pid))
    window.photos.update_names()
    offered, = [n for n in window.photos.names.stringList() if text in n and n != "favourites"]
    assert search.search(window.db, offered).photo_ids == {pid}


@pytest.mark.parametrize("typed, term, box", [
    ('album:"Rome, Ma', 'album:"Rome, Ma', 'album:"Rome, May"'),
    ('Mom, place:"Rome, Ma', 'place:"Rome, Ma', 'Mom, album:"Rome, May"'),
    ("Mom smiling, Da", "Da", 'Mom smiling, album:"Rome, May"'),
    ('album:"Rome, May", Da', "Da", 'album:"Rome, May", album:"Rome, May"')])
def test_a_comma_in_a_quoted_album_does_not_start_a_new_term(qapp, typed, term, box):
    from PySide6.QtCore import QStringListModel

    from rulz.ui.photos_page import _TermCompleter

    model = QStringListModel(['album:"Rome, May"'])
    comp = _TermCompleter(model)
    assert comp.splitPath(typed) == [term]
    assert comp.pathFromIndex(model.index(0)) == box


def test_not_duplicates_also_counts_for_an_identical_copy(db, tmp_path, monkeypatch):
    folder = tmp_path / "p"
    folder.mkdir()
    big = dup_kit.scene(3)
    dup_kit._jpeg(big, folder / "big.jpg", 95)
    small = dup_kit._jpeg(big.resize((600, 450)), folder / "a-small.jpg")
    db.add_folder(str(folder))
    _scan(db)
    pair, = duplicates.find(db).alike
    duplicates.dismiss(db, [m.id for m in pair.members])
    assert duplicates.find(db).alike == []
    copy = folder / "b.jpg"  # a shorter path: it stands for the two from now on
    copy.write_bytes(small.read_bytes())
    os.utime(copy, (1e9, 1e9))
    _scan(db)
    found = duplicates.find(db)
    assert found.alike == [] and len(found.identical) == 1


# ---- the AI server -----------------------------------------------------------------------------------------------
class Answers(http.server.BaseHTTPRequestHandler):
    """Answers every request with ``server.answer``: (status, headers, body); keeps what it was asked."""

    def do_GET(self):
        self.server.asked.append((self.command, self.headers.get("Authorization")))
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        status, headers, body = self.server.answer
        self.send_response(status)
        for k, v in {"Content-Length": str(len(body)), **headers}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    do_POST = do_GET

    def log_message(self, *a):
        pass


@pytest.fixture
def answers():
    made = []

    def make(status=200, headers=None, body=b"{}"):
        s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answers)
        s.answer, s.asked = (status, headers or {}, body), []
        s.url = f"http://127.0.0.1:{s.server_address[1]}/v1"
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return s

    yield make
    for s in made:
        s.shutdown()
        s.server_close()


def _chat(url, key="sk-SECRET"):
    return client.chat({"url": url, "model": "m"}, key, "", "?", "", max_tokens=5, temperature=0,
                       disable_thinking=True, timeout=5)


def test_the_api_key_stays_with_the_server_it_is_for(answers):
    other = answers(body=json.dumps({"data": [{"id": "m"}]}).encode())
    here = answers(302, {"Location": other.url + "/models"})
    assert client.list_models(here.url, "sk-SECRET") == ["m"]
    assert here.asked == [("GET", "Bearer sk-SECRET")] and other.asked == [("GET", None)]
    # Python 3.10 doesn't follow a 308 at all, so the key can't leave there either.
    for status in (302, 307, 308) if sys.version_info >= (3, 11) else (302, 307):
        here.answer = (status, {"Location": other.url + "/chat/completions"}, b"")
        with pytest.raises(client.AIError, match="sent the request on to") as e:
            _chat(here.url)
        assert other.url in str(e.value) and "SECRET" not in str(e.value)
    assert len(other.asked) == 1


def test_a_redirect_on_the_same_server_keeps_the_key(answers):
    s = answers(302)
    s.answer = (302, {"Location": s.url + "/elsewhere"}, b"")
    with pytest.raises(client.AIError):
        client.list_models(s.url, "k")  # goes round in circles until urllib gives up
    assert len(s.asked) > 1 and {a for _, a in s.asked} == {"Bearer k"}


@pytest.mark.parametrize("key", ["sk-SEC\nRET", "sk-SECRET\u2026"])
def test_a_key_that_cannot_be_sent_is_never_shown(answers, key):
    s = answers()
    for ask in (lambda: _chat(s.url, key), lambda: client.list_models(s.url, key)):
        with pytest.raises(client.AIError, match="API key") as e:
            ask()
        assert "SEC" not in str(e.value)
    assert s.asked == []


@pytest.mark.parametrize("text", [
    "I'm sorry, but I can't assist with that.", "I\u2019m really sorry, I can\u2019t help with this image",
    "Sorry, but I cannot tag this", "I can't see any image.", "Unfortunately, I am unable to view it",
    "I am unable to identify people, sorry", "Tags: I'm sorry, I can't do that"])
def test_a_refusal_is_not_kept_as_tags(text):
    with pytest.raises(client.AIError, match="didn't tag"):
        client.parse_tags(text, 20)


@pytest.mark.parametrize("text, tags", [("sorry sign, red", ["sorry sign", "red"]),
                                        ("ice cream, iphone, i voted sticker", ["ice cream", "iphone", "i voted sticker"]),
                                        ("unfortunate haircut, man", ["unfortunate haircut", "man"])])
def test_tags_that_only_look_like_a_refusal_are_kept(text, tags):
    assert client.parse_tags(text, 20) == tags


@pytest.mark.parametrize("text", ["I can't identify the person.\n\nTags: beach, dog",
                                  "Unfortunately I can't name them, but here are tags: beach, dog",
                                  "I'm sorry, I can't name them.\n\n**Here are the tags:**\n\nbeach, dog"])
def test_tags_after_a_disclaimer_are_kept(text):
    assert client.parse_tags(text, 20) == ["beach", "dog"]


def test_a_server_that_repeats_the_key_does_not_get_it_shown(answers):
    said = json.dumps({"error": {"message": "Incorrect API key provided: sk-SECRET"}}).encode()
    for status in (401, 200):
        with pytest.raises(client.AIError) as e:
            client.list_models(answers(status, body=said).url, "sk-SECRET")
        assert "Incorrect API key" in str(e.value) and "SECRET" not in str(e.value)
    assert server._SECRET.sub(r"\1***", "x --api_key SECRET -c 1") == "x --api_key *** -c 1"


def test_a_photo_the_model_refused_is_asked_about_again(window, qapp, tmp_path, stub):
    from rulz.ai.jobs import Job

    _photos(window.db, tmp_path, ["red", "green"])
    _own(stub)
    stub.reply = lambda body, colour, text: "I'm sorry, but I can't assist with that."
    assert window.ai.start(Job("tag"))
    _wait(qapp, lambda: not window.ai.running, 30)
    assert window.db.ai_stats()["tagged"] == 0 and len(window.db.ai_todo_tags(None, False)) == 2


def _reply(content):
    return json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}).encode()


def test_answers_in_parts_and_errors_with_status_200(answers):
    s = answers(body=_reply([{"type": "thinking", "thinking": [{"type": "text", "text": "ok"}]},
                             {"type": "text", "text": "dog, "}, "beach"]))
    assert _chat(s.url) == ("dog, beach", "stop")
    s.answer = (200, {}, b'{"error": {"message": "No models loaded"}}')
    for ask in (lambda: _chat(s.url), lambda: client.list_models(s.url)):
        with pytest.raises(client.AIError, match="No models loaded"):
            ask()
    s.answer = (200, {}, b'{"error": null}')
    with pytest.raises(client.AIError, match="no answer in it"):
        _chat(s.url)
    s.answer = (200, {"Content-Length": "500"}, b"{")  # cut off
    with pytest.raises(client.AIError, match="Nothing answered"):
        client.list_models(s.url, timeout=3)


def test_a_port_of_something_else_is_a_clear_message():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()

        def ssh():
            conn, _ = s.accept()
            conn.sendall(b"SSH-2.0-OpenSSH_9.6\r\n")
            conn.close()

        threading.Thread(target=ssh, daemon=True).start()
        with pytest.raises(client.AIError, match="Check that the server is running and the address is right"):
            client.list_models(f"http://127.0.0.1:{s.getsockname()[1]}/v1", timeout=5)


@pytest.mark.parametrize("url, ok", [
    ("http://127.0.0.1:abc", False), ("http://192.168..5:11434", False), ("127.0.0.1 :11434", False),
    ("http://127.0.0.1:114344", False), ("http://:11434", False), ("http://[::1:11434", False),
    ("127.0.0.1:11434", True), ("http://[::1]:11434/v1", True), ("http://my-pc.local.:80", True), ("localhost", True)])
def test_a_mistyped_address_is_said_before_anything_is_sent(data_dir, url, ok):
    conn = ai_settings.resolve({**ai_settings.DEFAULTS, "mode": "own", "urls": url, "model": "m"})
    assert (conn.problem is None) == ok, conn.problem
    assert ok or "can't be read" in conn.problem


def test_the_captioners_key_goes_with_its_own_server_too(captioner_dir):
    (captioner_dir / "settings.json").write_text(json.dumps(
        {"backend": "managed", "model": "C:\\m\\q.gguf", "api_key": " k1 "}), encoding="utf-8")
    conn = ai_settings.resolve({**ai_settings.DEFAULTS, "mode": "captioner"})
    assert conn.kind == "managed" and conn.api_key == "k1"


@pytest.mark.parametrize("text, args", [  # as in the Captioner's tests: what works there must work here
    ("", []), ("--flash-attn  --mlock", ["--flash-attn", "--mlock"]),
    (r'--chat-template-kwargs "{\"enable_thinking\": false}"', ["--chat-template-kwargs", '{"enable_thinking": false}']),
    (r"--lora 'C:\My Loras\a.gguf'", ["--lora", r"C:\My Loras\a.gguf"]),
    (r'--lora "C:\My Loras\a.gguf" -v', ["--lora", r"C:\My Loras\a.gguf", "-v"]),
    (r'--lora C:\l\a.gguf', ["--lora", r"C:\l\a.gguf"]), (r'--dir "C:\models\" -v', ["--dir", "C:\\models\\", "-v"]),
    ('--x {"a":1}', ["--x", '{"a":1}'])])
def test_extra_arguments_are_split_as_in_the_captioner(text, args):
    assert server.split_args(text) == args


def test_an_open_quote_in_the_extra_arguments_is_said():
    with pytest.raises(server.ServerError, match="quote is not closed"):
        server.split_args('--x "abc')


def test_keys_in_the_extra_arguments_are_not_logged():
    line = subprocess.list2cmdline(["C:\\l\\llama-server.exe", "--api-key", "sk-ONE", "--hf-token", "hf two", "-hft",
                                    "hf-THREE", "--api-key=sk-FOUR", "--api-key-file", "C:\\keys.txt", "--port", "1"])
    out = server._SECRET.sub(r"\1***", line)
    assert not any(s in out for s in ("ONE", "two", "THREE", "FOUR")) and "C:\\keys.txt --port 1" in out


def test_settings_that_cannot_be_read_for_a_moment_are_not_replaced(window, monkeypatch):
    s = {**ai_settings.DEFAULTS, "mode": "own", "api_key": "mykey", "tag_system": "MY PROMPT", "timeout": 900}
    ai_settings.save(s)
    card = window.library.ai_card
    card.load()
    real, held = open, [True]

    def locked(path, *a, **k):
        if held[0] and str(path).endswith("ai_settings.json"):
            raise PermissionError(13, "in use")
        return real(path, *a, **k)

    monkeypatch.setattr("builtins.open", locked)
    card.model.setEditText("qwen2")
    card.flush()
    card.load()
    assert card._dirty and "Couldn't save" in card._save_error and card.key.text() == "mykey"
    held[0] = False
    card.flush()
    now = ai_settings.load()
    assert (now["api_key"], now["tag_system"], now["timeout"], now["model"]) == ("mykey", "MY PROMPT", 900, "qwen2")
