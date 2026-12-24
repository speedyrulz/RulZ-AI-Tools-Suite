"""The thumbnail loader never keeps a photo from being moved or deleted (Windows refuses that for a file Qt opened)."""
import os
import subprocess
import sys

import pytest
from PIL import Image
from PySide6.QtCore import QFile, QIODevice
from PySide6.QtGui import QImageReader

from rulz import duplicates
from rulz.ui import thumbs
from test_duplicates_find import SAME, Lib


@pytest.fixture
def photo(tmp_path):
    p = tmp_path / "Zoë, 1.jpg"
    Image.new("RGB", (900, 600), (200, 30, 40)).save(p)
    return p


def _while_reading(monkeypatch, act):
    """Call ``act`` each time while the loader has a file open, before anything of it is read."""
    real, seen = thumbs._decode, []

    def decode(reader, max_side):
        seen.append(reader.device().isOpen())
        act()
        return real(reader, max_side)

    monkeypatch.setattr(thumbs, "_decode", decode)
    return seen


@pytest.mark.parametrize("move", [os.rename, lambda a, b: os.unlink(a)], ids=["renamed", "deleted"])
def test_a_file_can_go_while_its_picture_is_read(qapp, photo, tmp_path, monkeypatch, move):
    seen = _while_reading(monkeypatch, lambda: photo.exists() and move(photo, tmp_path / "gone.jpg"))
    img = thumbs._read(str(tmp_path / "no thumbnail.jpg"), str(photo), 300)
    assert seen == [True] and not photo.exists() and (img.width(), img.height()) == (450, 300)


@pytest.mark.skipif(os.name != "nt", reason="only Windows locks a file that is open")
def test_windows_does_lock_a_file_that_qt_opened(photo, tmp_path):
    f = QFile(str(photo))
    assert f.open(QIODevice.ReadOnly)
    with pytest.raises(PermissionError):
        os.rename(photo, tmp_path / "gone.jpg")
    f.close()


def test_a_photo_without_a_thumbnail_is_removed_while_it_is_drawn(qapp, db, tmp_path, monkeypatch, fake_bin):
    lib = Lib(db, tmp_path / "photos")
    keep, gone = lib.add("a.jpg", SAME), lib.add("b.jpg", SAME)
    request, results = lib.req(gone, keep), []

    def remove():
        if not results:
            results.append(None)
            results[0] = duplicates.remove_duplicates(db, [request])

    seen = _while_reading(monkeypatch, remove)
    thumbs._read(str(tmp_path / "no thumbnail.jpg"), lib.path(gone), 300)
    assert seen[0] and (results[0].removed, results[0].problems) == (1, []) and lib.ids() == {keep}


@pytest.mark.parametrize("ext", ["jpg", "jpeg", "jpe", "jfif", "png", "bmp", "gif", "webp", "tif", "tiff"])
def test_pictures_look_the_same_as_when_qt_opens_them(qapp, tmp_path, ext):
    p = tmp_path / f"p.{ext}"
    Image.effect_noise((200, 120), 60).convert("RGB").save(p)
    for _ in range(20):
        img = thumbs._read_unlocked(str(p), 480)
    assert not img.isNull() and img == QImageReader(str(p)).read()


def test_a_turned_photo_is_shown_upright(qapp, tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (900, 600)).save(tmp_path / "t.jpg", exif=exif)
    img = thumbs._read(str(tmp_path / "t.jpg"), None, 300)
    assert (img.width(), img.height()) == (300, 450)


def test_what_is_no_picture_or_not_there_gives_nothing(qapp, tmp_path):
    (tmp_path / "x.jpg").write_bytes(b"nope")
    assert thumbs._read(str(tmp_path / "x.jpg"), str(tmp_path / "missing.jpg"), 300).isNull()
    assert thumbs._read_unlocked(str(tmp_path / "missing.jpg"), 300) is None


def test_a_photo_qt_cannot_read_is_never_opened_the_locking_way(qapp, tmp_path, monkeypatch):
    (tmp_path / "x.heic").write_bytes(SAME)
    seen = _while_reading(monkeypatch, lambda: None)
    assert thumbs._read(str(tmp_path / "missing.jpg"), str(tmp_path / "x.heic"), 300).isNull() and len(seen) == 1


def test_a_file_that_only_qt_can_open_is_still_shown(qapp, photo, monkeypatch):
    def fails(path):
        raise OSError("path too long")

    monkeypatch.setattr(thumbs, "open_unlocked", fails)
    assert not thumbs._read(str(photo), None, 300).isNull()


def test_a_video_is_never_read_as_a_picture(qapp, tmp_path, monkeypatch):
    """The cover of an album or a place can be a video without a thumbnail: gigabytes."""
    (tmp_path / "film.mp4").write_bytes(b"x")
    monkeypatch.setattr(thumbs, "open_unlocked", lambda path: pytest.fail(f"opened {path}"))
    assert thumbs._read(str(tmp_path / "missing.jpg"), str(tmp_path / "film.mp4"), 300).isNull()


ICONS_WHILE_READING = """
import faulthandler, sys, time
from PySide6.QtCore import QRunnable, QThreadPool
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication
from rulz.ui import thumbs

faulthandler.dump_traceback_later(40, exit=True)
app = QApplication([])
picture, icon = sys.argv[1:]
going = True

class Reading(QRunnable):
    def run(self):
        while going:
            assert not thumbs._read(picture, None, 200).isNull()

pool = QThreadPool()
pool.setMaxThreadCount(3)
for _ in range(3):
    pool.start(Reading())
end = time.monotonic() + 3
while time.monotonic() < end:
    assert not QIcon(icon).pixmap(16, 16).isNull()
going = False
pool.waitForDone()
print("no freeze", flush=True)
"""


def test_the_window_can_load_an_icon_while_thumbnails_are_read(tmp_path):
    """It waited for Qt's lock on the picture formats with Python's lock in hand, and the thumbnail thread the other
    way round: RulZ hung for good."""
    Image.effect_noise((300, 200), 60).convert("RGB").save(tmp_path / "p.webp")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "RULZ_DATA_DIR": str(tmp_path / "data"), "QT_QPA_PLATFORM": "offscreen", "PYTHONPATH": root}
    got = subprocess.run([sys.executable, "-c", ICONS_WHILE_READING, str(tmp_path / "p.webp"),
                          os.path.join(root, "assets", "icon.ico")], env=env, capture_output=True, text=True,
                         timeout=60)
    assert got.returncode == 0 and "no freeze" in got.stdout, got.stderr[-2000:]


CLOSE_WHILE_READING = """
import sys, time
from PySide6.QtCore import QTimer
from rulz import app
from rulz.ui import thumbs

open_window, decode, photos = app._open_window, thumbs._decode, sys.argv[1:]
del sys.argv[1:]

def slow(reader, max_side):
    time.sleep(0.5)
    return decode(reader, max_side)

thumbs._decode = slow

def opened():
    win = open_window()
    def go():
        for p in photos:
            thumbs.ThumbLoader.instance().get(p + ".missing", p)
        QTimer.singleShot(100, win.close)
    QTimer.singleShot(200, go)
    return win

app._open_window = opened
code = app.main()
print("closed", code, flush=True)
sys.exit(code)
"""


def test_rulz_can_close_while_photos_are_drawn(tmp_path):
    """PySide deletes the file object of a read that is still going on when Python ends, which crashed the app."""
    photos = []
    for i in range(12):
        photos.append(str(tmp_path / f"{i}.jpg"))
        Image.effect_noise((1600, 1200), 60).convert("RGB").save(photos[-1])
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "RULZ_DATA_DIR": str(tmp_path / "data"), "RULZ_THEME": "dark", "QT_QPA_PLATFORM": "offscreen",
           "PYTHONPATH": root}
    got = subprocess.run([sys.executable, "-c", CLOSE_WHILE_READING, *photos], env=env, capture_output=True, text=True,
                         timeout=60)
    assert got.returncode == 0 and "closed 0" in got.stdout, got.stderr[-2000:]
