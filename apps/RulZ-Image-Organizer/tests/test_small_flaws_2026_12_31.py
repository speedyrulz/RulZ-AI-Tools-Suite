"""Small flaws of 2026-12-31: a count of one said as many, and the viewer's date line wrapping in the middle."""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtGui import QAccessible

from rulz import dates, import_names, places, relocate, scanner
from rulz.duplicates import size_text
from rulz.faces import DetectedFace, FaceAttrs
from rulz.ui import dialogs, worker
from test_albums_gui import window  # noqa: F401 - the fixture
from test_dates_gui import _add, _view, folder  # noqa: F401 - folder is a fixture


def _quiet(*_a):
    pass


def _never():
    return False


def _asked(monkeypatch, answer=False) -> list[str]:
    said: list[str] = []
    monkeypatch.setattr(dialogs, "confirm", lambda _p, _title, text, **_kw: said.append(text) or answer)
    return said


# ---- one of something ----------------------------------------------------------------------------------------------
class _OneFace:
    def detect(self, _bgr):
        vec = np.ones(128, np.float32)
        return [DetectedFace((.2, .2, .4, .4), 0.99, vec / np.linalg.norm(vec), FaceAttrs())]


def test_the_scan_says_one_photo_and_one_person(db, tmp_path, monkeypatch):
    from PIL import Image

    root = tmp_path / "pics"
    root.mkdir()
    Image.new("RGB", (640, 480), (90, 90, 160)).save(root / "a.jpg")
    db.add_folder(str(root))
    stats = db.stats()
    # Whether one face alone already makes a person is clustering's business: the message is what is tested.
    monkeypatch.setattr(db, "stats", lambda: {**stats, "photos": 1, "videos": 0, "people": 1})
    msg = scanner.full_scan(db, _OneFace, _quiet, lambda: None, _never)
    assert msg == "Analyzed 1 photo. 1 photo · 1 person"


@pytest.mark.parametrize("n, said", [(0, "0 bytes"), (1, "1 byte"), (2, "2 bytes")])
def test_one_byte(n, said):
    assert size_text(n) == said


def test_the_dialogs_about_a_folder_with_one_photo(qapp, data_dir):
    one = dialogs.HeldDialog(None, "D:\\Pics", 1, 1, "photos")
    assert one.text.text().startswith("1 of 1 photo in D:\\Pics is not there")
    check = SimpleNamespace(found=1, total=1, new="E:\\Pics", missing=[])
    assert dialogs.FoundDialog(None, check, "items").text.text() == "1 of 1 item found in E:\\Pics."
    restored = dialogs.RestoredDialog(None, "Your library was restored.", [(1, "D:\\Pics", 1, 1)], "photos")
    assert restored.labels[0].text() == "D:\\Pics: 1 of 1 photo found"


def test_a_folder_of_one_photo_that_is_somewhere_else(db, tmp_path):
    from PIL import Image

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    Image.new("RGB", (64, 48)).save(old / "a.jpg")
    db.add_folder(str(old))
    scanner.sync_files(db, _quiet, _never)
    (old / "a.jpg").unlink()
    fid = db.one("SELECT id FROM folders")[0]
    problem = relocate.check(db, fid, str(new)).problem
    assert problem.startswith("None of your photos and videos are there")


def test_reading_the_names_of_one_photo(db, tmp_path):
    from PIL import Image

    root = tmp_path / "pics"
    root.mkdir()
    Image.new("RGB", (64, 48)).save(root / "a.jpg")
    db.add_folder(str(root))
    scanner.sync_files(db, _quiet, _never)
    db.x("UPDATE photos SET faces_done=1")
    said = []
    import_names.find_names(db, lambda _d, _t, text: said.append(text), _never)
    assert "Reading names… 1 of 1 photo" in said


def test_a_regroup_that_finds_one_group(qapp, data_dir, monkeypatch):
    monkeypatch.setattr(worker.clustering, "regroup", lambda _db, _arg: {"new_people": 1})
    job = worker._Thread("regroup", None)
    said = []
    job.done.connect(said.append)
    job.run()  # on this thread
    assert said == ["Grouping updated · 1 group found"]


def test_the_pages_with_one_of_each(qapp, window, tmp_path, monkeypatch):
    from PIL import Image

    db = window.db
    root = tmp_path / "pics"
    root.mkdir()
    Image.new("RGB", (32, 24)).save(root / "a.jpg")
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,?,0)", (str(root),))
    db.x("INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done) "
         "VALUES(1,1,?,1,1,'a',32,24,1,1)", (str(root / "a.jpg"),))
    album = db.create_album("Trip")
    db.add_to_album(album, [1])
    mom = db.create_person("Mom")
    db.x("INSERT INTO faces(photo_id,x,y,w,h,score,embedding,person_id,assigned_by) VALUES(1,.1,.1,.2,.2,.9,?,?,'auto')",
         (np.ones(128, np.float32).tobytes(), mom))
    said = _asked(monkeypatch)

    window.albums.detail.delete(album)
    assert "Its 1 photo stays on your PC" in said[-1]

    monkeypatch.setattr(window.people.overview, "_ids", lambda: [mom])
    window.people.overview._ungroup()
    assert said[-1].startswith("Dissolve 1 group? Its faces become")

    library = window.library
    library._show_held([SimpleNamespace(folder_id=1, path="D:\\Pics", missing=1)])
    texts = [w.text() for w in library.held_rows[0][1].findChildren(type(library.video_state))]
    assert "RulZ kept 1 photo of D:\\Pics whose file is missing." in texts

    one = {"videos": 1, "videos_pending": 1}
    monkeypatch.setattr(db, "video_faces_on", lambda: False)
    library._show_videos(one)
    assert library.video_state.text() == "1 video in your library. Nobody is looked for in it."
    monkeypatch.setattr(db, "video_faces_on", lambda: True)
    library._show_videos(one)
    assert library.video_state.text() == "1 video in your library; people in it haven't been looked for yet."
    library._show_videos({"videos": 1, "videos_pending": 0})
    assert library.video_state.text() == "1 video in your library; people were looked for in it."

    window.places.overview._loaded(places.Overview(total=1, unread=1))
    assert window.places.overview.status.text() == "1 photo not read yet (a scan reads it)"


def test_one_of_two_photos_has_ai_tags(qapp, window, monkeypatch):
    from rulz.ui.ai_panel import AIJobDialog

    monkeypatch.setattr(window.db, "ai_todo_tags_count", lambda ids, force=False: 2 if force else 1)
    dlg = AIJobDialog(window, window, "tag", shown=[])
    assert dlg.info.text() == "1 of 2 already has AI tags. 1 photo to tag."


def test_one_ticked_duplicate_goes_to_the_bin(qapp, window, monkeypatch):
    from rulz.ui.duplicates_page import IDENTICAL, DuplicatesPage

    view = SimpleNamespace(requests=lambda: [SimpleNamespace(photo_id=1)], member={1: SimpleNamespace(size=5)},
                           kind=IDENTICAL)
    page = SimpleNamespace(view=view, ctx=SimpleNamespace(scanner=SimpleNamespace(removing_duplicates=False),
                                                          refused_while_restoring=lambda: False))
    said = _asked(monkeypatch)
    DuplicatesPage.remove(page)
    assert said[-1].endswith("you can restore the file from there.")


# ---- the date line of the viewer -----------------------------------------------------------------------------------
LONG = (2026, 9, 30, 15, 38)
FULL = "Wednesday, September 30, 2026 · 03:38 PM"
SHORT = "Wed, Sep 30, 2026 · 03:38 PM"


def _first_line(label) -> str:
    """The first line of the text, as written (not as wrapped)."""
    from PySide6.QtGui import QTextDocument

    doc = QTextDocument()
    doc.setHtml(label.text())
    return doc.toPlainText().split("\n")[0]


def _one_line(label) -> bool:
    """The first line as written is one line as laid out at the label's width."""
    from PySide6.QtGui import QTextDocument

    doc = QTextDocument()
    doc.setDefaultFont(label.font())
    doc.setDocumentMargin(0)
    doc.setHtml(super(type(label), label).text())
    doc.setTextWidth(label.contentsRect().width())
    doc.size()  # lays it out
    block = doc.firstBlock()
    layout = block.layout()
    assert layout.lineCount()
    line = layout.lineAt(0)
    wrote = block.text()[line.textStart():line.textStart() + line.textLength()]
    return wrote.rstrip("\u2028 ") == _first_line(label).rstrip()


@pytest.mark.parametrize("width", [1280, 1360, 1440, 1920])
def test_a_long_date_is_written_short_and_stays_on_one_line(qapp, window, folder, width):
    _add(window.db, folder, 1, LONG)
    window.resize(width, 860)
    v = _view(qapp, window, [1])
    qapp.processEvents()
    assert _first_line(v.details) == SHORT and _one_line(v.details)
    assert v.details.toolTip() == FULL
    spoken = QAccessible.queryAccessibleInterface(v.details).text(QAccessible.Name)
    assert spoken.startswith(FULL) and "p001.jpg" in spoken


def test_a_date_that_fits_stays_as_it_was(qapp, window, folder):
    _add(window.db, folder, 1, LONG)
    _add(window.db, folder, 2, (1987, 6, 14, 15, 30))
    v = _view(qapp, window, [1, 2])
    v.step(1)
    qapp.processEvents()
    assert _first_line(v.details) == "Sunday, June 14, 1987 · 03:30 PM" and _one_line(v.details)
    assert v.details.toolTip() == "" and v.details.accessibleName() == ""


def test_a_marked_date_stays_whole(qapp, window, folder):
    _add(window.db, folder, 1, LONG, date_user="2026-09-30T15:38:00")
    v = _view(qapp, window, [1])
    qapp.processEvents()
    first = _first_line(v.details).replace("\xa0", " ")
    assert first == f"{SHORT} (corrected)" and v.details.toolTip() == FULL
    from PySide6.QtGui import QTextDocument

    doc = QTextDocument()
    doc.setDefaultFont(v.details.font())
    doc.setDocumentMargin(0)
    doc.setHtml(super(type(v.details), v.details).text())
    doc.setTextWidth(v.details.contentsRect().width())
    doc.size()
    block = doc.firstBlock()
    line = block.layout().lineAt(0)
    assert block.text()[:line.textLength()].startswith(SHORT)  # the mark may go to the next line, the date not


def test_the_pencil_still_changes_the_date_of_the_photo(qapp, window, folder, monkeypatch):
    from rulz.ui import viewer

    _add(window.db, folder, 1, LONG)
    v = _view(qapp, window, [1])
    asked = []
    monkeypatch.setattr(viewer, "change_date", lambda _p, ctx, ids: asked.append(ids) or False)
    v.date_btn.click()
    assert asked == [[1]] and dates.known(v._photo()) == FULL
    assert dates.known(v._photo(), short=True) == SHORT
    assert dates.text(datetime(*LONG).date().isoformat(), short=True) == "Wed, Sep 30, 2026"
