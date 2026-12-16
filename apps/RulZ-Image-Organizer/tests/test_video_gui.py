"""Videos in the window (2.0.0): tiles, the viewer with a stand-in player, the Library switch, wording, Send to and the
packaged spec. Offscreen, a temporary library, no sound and no real Qt Multimedia except where a test says so."""
import os
import time
from datetime import datetime

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from rulz import config
from rulz.faces import DetectedFace, FaceAttrs
from rulz.ui import common, player as player_module
from rulz.ui.viewer import FRAME_TOLERANCE_MS, AppearanceRow

DURATION = 60000


def _wait(qapp, cond, timeout=30):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.005)


@pytest.fixture(autouse=True)
def no_slot_errors(monkeypatch):
    import sys

    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda t, e, tb: errors.append(e))
    yield
    assert not errors, errors


@pytest.fixture
def window(qapp, data_dir, monkeypatch):
    from PySide6.QtCore import QTimer

    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    monkeypatch.setenv("RULZ_THEME", "dark")
    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    win.scanner.thread = None
    win.close()
    for t in win.findChildren(QTimer):
        t.stop()
    win.db.close()
    win.deleteLater()  # closed windows would pile up, and each new one is slower to style
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)


class FakePlayer(QObject):
    """What the viewer needs of a player, with nothing behind it: the test says when a picture arrives."""
    frame = Signal(int, object, int)
    position_changed = Signal(int, int)
    duration_changed = Signal(int, int)
    state_changed = Signal(int, str)
    failed = Signal(int, str)

    def __init__(self):
        super().__init__()
        self.loads, self.seeks, self.sizes = [], [], []
        self.load_no = 0
        self.plays = self.pauses = self.releases = self.closes = 0
        self._playing, self._muted, self._volume, self._pos = False, False, 1.0, 0
        self.duration_ms = DURATION

    def picture(self, shade=0):
        img = QImage(160, 120, QImage.Format_RGB888)
        img.fill(QColor(30 + shade, 90, 160))
        return img

    def load(self, path, load, start_ms=0):
        self.loads.append((path, load, start_ms))
        self.load_no, self._pos, self._playing = load, start_ms, False
        self.duration_changed.emit(load, self.duration_ms)
        self.state_changed.emit(load, "paused")

    def release(self):
        self.releases += 1
        self._playing = False

    def close(self):
        self.closes += 1
        self.release()

    def play(self):
        self.plays += 1
        self._playing = True
        self.state_changed.emit(self.load_no, "playing")

    def pause(self):
        self.pauses += 1
        self._playing = False
        self.state_changed.emit(self.load_no, "paused")

    def seek(self, ms):
        """Like the real one: asked for the start of a frame plus a millisecond, the frame itself is shown."""
        self.seeks.append(ms)
        self._pos = ms
        self.frame.emit(self.load_no, self.picture(10), ms - 1)

    def position(self):
        return self._pos

    def duration(self):
        return self.duration_ms

    def playing(self):
        return self._playing

    def set_muted(self, m):
        self._muted = m

    def muted(self):
        return self._muted

    def set_volume(self, v):
        self._volume = v

    def volume(self):
        return self._volume

    def set_target_size(self, w, h):
        self.sizes.append((w, h))


def _video(db, vid, path, *, duration=DURATION, faces_done=1, when=None, error=None, folder=1):
    path.write_bytes(b"not really a video")
    Image.new("RGB", (160, 120), (20, 40, 90)).save(_thumb(vid))
    db.x("INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done,kind,duration_ms,error,"
         "meta_done) VALUES(?,?,?,?,1,?,160,120,?,?,1,?,?,1)",
         (vid, folder, str(path), 123456, f"v{vid}", (when or datetime(2022, 3, 4, 12)).timestamp(), faces_done,
          duration, error))


def _thumb(photo_id):
    path = config.thumb_file(photo_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _photo(db, pid, path, day=1):
    Image.new("RGB", (32, 24), (pid * 30, 20, 90)).save(path)
    db.x("INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done) "
         "VALUES(?,1,?,1,1,?,32,24,?,1)", (pid, str(path), f"p{pid}", datetime(2021, 5, day, 12).timestamp()))


def _appear(db, photo_id, frame_ms, from_ms, to_ms, person=None, box=(0.1, 0.1, 0.3, 0.3)):
    face = DetectedFace(box, 0.9, np.ones(128, np.float32) / 128 ** 0.5, FaceAttrs())
    fid = db.insert_face(photo_id, face, when=(frame_ms, from_ms, to_ms))
    if person is not None:
        db.assign_faces([fid], person)
    return fid


@pytest.fixture
def lib(qapp, window, tmp_path):
    """Two photos (ids 1, 2) and two videos (ids 11, 12): 11 has two people in it, 12 nobody."""
    db = window.db
    folder = tmp_path / "pics"
    folder.mkdir()
    db.x("INSERT INTO folders(id,path,added_at) VALUES(1,?,0)", (str(folder),))
    _photo(db, 1, folder / "a.jpg", 1)
    _photo(db, 2, folder / "b.jpg", 2)
    _video(db, 11, folder / "one.mp4")
    _video(db, 12, folder / "two.mp4", when=datetime(2022, 3, 5, 12))
    mom, dad = db.create_person("Mom"), db.create_person("Dad")
    _appear(db, 11, 1000, 1000, 3000, dad)         # Dad 0:01 - 0:03
    _appear(db, 11, 12000, 12000, 48000, mom)      # Mom 0:12 - 0:48
    _appear(db, 11, 52000, 50000, 58000, mom)      # and again 0:50 - 0:58
    window.data_changed()
    return {"folder": folder, "videos": [11, 12], "photos": [1, 2]}


@pytest.fixture
def fake(window):
    f = FakePlayer()
    window.viewer.player_factory = lambda: f
    return f


def _open(qapp, window, ids, index=0, **kw):
    window.open_viewer(ids, index, **kw)
    qapp.processEvents()
    return window.viewer


def _rows(v):
    return v.findChildren(AppearanceRow)


# ---- tiles ---------------------------------------------------------------------------------------------------------
def test_a_video_tile_has_a_play_mark_and_its_length_and_a_photo_tile_has_neither(window, lib):
    t = common.photo_tile(window.db.photo(11))
    assert t.video and t.length == "1:00" and t.fallback is None  # a video is no picture to fall back to
    p = common.photo_tile(window.db.photo(1))
    assert not p.video and p.length is None and p.fallback


def test_a_video_of_unknown_length_has_a_play_mark_only(window, lib):
    window.db.x("UPDATE photos SET duration_ms=NULL WHERE id=11")
    t = common.photo_tile(window.db.photo(11))
    assert t.video and t.length is None


def test_the_badge_is_painted_on_a_video_tile_and_not_on_a_photo_tile(qapp):
    from rulz.ui.tilegrid import Section, Tile, TileGrid

    def shot(**kw):
        g = TileGrid(tile_size=140, spacing=4)
        g.resize(320, 420)  # the tile fills the width: tall enough to see its bottom edge
        g.set_sections([Section("A", [Tile(key=1, image="none", **kw)])])
        g.show()
        qapp.processEvents()
        return g.grab().toImage()

    def changed(a, b):
        return [(x, y) for y in range(a.height()) for x in range(a.width()) if a.pixel(x, y) != b.pixel(x, y)]

    plain, with_length, mark_only = shot(), shot(video=True, length="12:34"), shot(video=True)
    badge, mark = changed(plain, with_length), changed(plain, mark_only)
    assert mark and len(mark) < len(badge), "a video tile gets a play mark, and the length makes the badge longer"
    xs, ys = [d[0] for d in badge], [d[1] for d in badge]
    assert max(xs) - min(xs) < 100 and max(ys) - min(ys) < 30  # one small badge
    assert not changed(plain, shot())  # a photo tile is as it was


def test_sections_say_photos_and_videos_apart_only_when_there_are_videos(window, lib):
    db = window.db
    both = common.month_sections([db.photo(i) for i in (1, 2, 11)], common.photo_tile)
    assert sorted(s.subtitle for s in both) == ["1 video", "2 photos"]
    only_photos = common.month_sections([db.photo(1), db.photo(2)], common.photo_tile)
    assert [s.subtitle for s in only_photos] == ["2 photos"]
    assert common.media_count(5, 2) == "3 photos and 2 videos"
    assert common.media_count(2, 2) == "2 videos"
    assert common.media_count(1, 0) == "1 photo"


def test_the_photos_page_counts_photos_and_videos_apart(qapp, window, lib):
    window.navigate(window.PHOTOS)
    _wait(qapp, lambda: len(window.photos.grid.flat) == 4)
    assert window.photos.count.text() == "2 photos and 2 videos"
    assert "2 photos and 2 videos" in window.side_status.text()
    window.db.x("DELETE FROM photos WHERE kind=1")
    window.data_changed()
    window.photos.refresh()
    _wait(qapp, lambda: len(window.photos.grid.flat) == 2)
    assert window.photos.count.text() == "2 photos"


def test_a_face_in_a_video_has_a_play_mark_on_the_person_page_and_opens_the_video_at_that_moment(
        qapp, window, lib, fake):
    window.navigate(window.PEOPLE, refresh=False)
    window.people.open_person(_person_id(window, "Mom"), tab=1)   # the Faces tab
    page = window.people.detail
    _wait(qapp, lambda: page.faces.flat)
    tiles = page.faces.flat
    assert len(tiles) == 2 and all(t.video for t in tiles)
    first = next(t for t in tiles if window.db.face(t.key).frame_ms == 12000)
    page._open_face(first)
    qapp.processEvents()
    assert fake.loads and fake.loads[-1][2] == 12000 + 1  # at the frame the face was found in
    assert window.viewer.canvas.highlight == first.key


def _person_id(window, name):
    return window.db.one("SELECT id FROM people WHERE name=?", (name,))[0]


# ---- the viewer ----------------------------------------------------------------------------------------------------
def test_a_video_opens_on_its_picture_and_never_plays_by_itself(qapp, window, lib, fake):
    v = _open(qapp, window, [11, 12])
    assert fake.loads == [(str(lib["folder"] / "one.mp4"), v._gen, 0)]
    assert fake.plays == 0 and not v._playing
    assert v.controls.isVisibleTo(v) and not v.notice.isVisibleTo(v)
    assert not v.canvas.image.isNull() and v.canvas.video  # its thumbnail, until the player's picture comes
    assert v.clock_label.text() == "0:00 / 1:00"
    assert v.seek.duration == DURATION
    assert fake.sizes  # told how big the picture is shown


def test_the_controls_are_there_for_a_video_and_gone_for_a_photo(qapp, window, lib, fake):
    v = _open(qapp, window, [11, 1])
    assert v.controls.isVisibleTo(v)
    v.step(1)
    qapp.processEvents()
    assert not v.controls.isVisibleTo(v) and not v.canvas.video
    assert fake.releases >= 1  # the video was let go of


def test_space_plays_and_pauses_a_video_and_goes_to_the_next_photo_for_a_photo(qapp, window, lib, fake):
    v = _open(qapp, window, [11, 12])
    QTest.keyClick(v, Qt.Key_Space)
    assert fake.plays == 1 and v.index == 0 and v._playing
    QTest.keyClick(v, Qt.Key_Space)
    assert fake.pauses == 1 and not v._playing and v.index == 0
    v = _open(qapp, window, [1, 2])
    QTest.keyClick(v, Qt.Key_Space)
    assert v.index == 1  # as before for photos


def test_left_and_right_still_browse_after_the_slider_was_clicked(qapp, window, lib, fake):
    v = _open(qapp, window, [12, 11, 2])
    v.seek.setFocus()
    QTest.mouseClick(v.seek, Qt.LeftButton, pos=v.seek.rect().center())
    assert fake.seeks  # the click went to that moment
    QTest.keyClick(v.seek, Qt.Key_Right)
    assert v.index == 1
    QTest.keyClick(v.seek, Qt.Key_Left)
    assert v.index == 0


def test_a_click_anywhere_on_the_position_bar_goes_there(qapp, window, lib, fake):
    v = _open(qapp, window, [12])
    v.seek.resize(400, 28)
    g = v.seek._groove()
    x = g.left() + g.width() * 0.25
    QTest.mouseClick(v.seek, Qt.LeftButton, pos=v.seek.rect().center().__class__(round(x), 14))
    assert fake.seeks and abs(fake.seeks[-1] - DURATION * 0.25) < 600  # to within a pixel of the bar


def test_comma_and_period_skip_five_seconds_and_m_mutes(qapp, window, lib, fake):
    v = _open(qapp, window, [12])
    fake._pos = 20000
    QTest.keyClick(v, Qt.Key_Period)
    assert fake.seeks[-1] == 25000
    _wait(qapp, lambda: not v._seek_timer.isActive())   # (a seek follows another no sooner than this)
    QTest.keyClick(v, Qt.Key_Comma)
    assert fake.seeks[-1] == 20000
    QTest.keyClick(v, Qt.Key_M)
    assert fake.muted() is True
    QTest.keyClick(v, Qt.Key_M)
    assert fake.muted() is False


def test_a_late_picture_of_the_video_before_never_reaches_the_next(qapp, window, lib, fake):
    v = _open(qapp, window, [11, 12])
    first = v._gen
    v.step(1)
    qapp.processEvents()
    assert v._gen != first
    before = v.canvas.image.cacheKey()
    fake.frame.emit(first, fake.picture(80), 100)       # a picture, a position and a state of the first video
    fake.position_changed.emit(first, 4000)
    fake.state_changed.emit(first, "playing")
    fake.failed.emit(first, "late error")
    assert v.canvas.image.cacheKey() == before and not v._playing and v.seek.position == 0
    assert not v.notice.isVisibleTo(v)
    fake.frame.emit(v._gen, fake.picture(80), 100)       # the current one is shown
    assert v.canvas.image.cacheKey() != before


@pytest.mark.parametrize("how", ["step", "back", "escape", "hide", "move", "close"])
def test_playback_stops_and_the_file_is_let_go_of(qapp, window, lib, fake, monkeypatch, how):
    from rulz.ui import dialogs

    v = _open(qapp, window, [11, 12])
    fake.play()
    before = fake.releases
    if how == "step":
        v.step(1)
    elif how == "back":
        v.close_viewer()
    elif how == "escape":
        QTest.keyClick(v, Qt.Key_Escape)
    elif how == "hide":
        window.root.setCurrentIndex(0)
    elif how == "move":  # Copy to folder…, or a rename: the file must be free before it starts
        monkeypatch.setattr(dialogs, "ask_transfer", lambda *a, **k: ("x", True))
        monkeypatch.setattr(window.scanner, "transfer", lambda *a, **k: None)
        window.copy_photos([11])
    else:
        window.close()
        assert fake.closes >= 1
    qapp.processEvents()
    assert fake.releases > before and not fake.playing()


def test_a_row_for_each_appearance_in_the_order_they_come(qapp, window, lib, fake):
    v = _open(qapp, window, [11])
    rows = _rows(v)
    ids = lib_faces(window)
    assert [r.face.id for r in rows] == [ids["dad"], ids["mom"], ids["mom2"]]
    texts = [[lb.text() for lb in r.findChildren(QLabel)] for r in rows]
    assert "Dad" in texts[0] and "0:01 – 0:03" in texts[0]
    assert "Mom" in texts[1] and "0:12 – 0:48" in texts[1]
    assert "Mom" in texts[2] and "0:50 – 0:58" in texts[2]


def lib_faces(window):
    rows = window.db.q("SELECT id, frame_ms FROM faces WHERE photo_id=11 ORDER BY frame_ms")
    return {"dad": rows[0][0], "mom": rows[1][0], "mom2": rows[2][0]}


def test_a_click_on_a_row_goes_to_that_moment_paused_with_the_box_shown(qapp, window, lib, fake):
    v = _open(qapp, window, [11])
    fake.play()
    assert v._playing
    ids = lib_faces(window)
    row = next(r for r in _rows(v) if r.face.id == ids["mom"])
    QTest.mouseClick(row, Qt.LeftButton)
    assert fake.seeks[-1] == 12000 + 1 and not v._playing  # to the frame, a millisecond in
    assert [f.id for f in v.canvas.faces] == [ids["mom"]] and v.canvas.highlight == ids["mom"]


def test_boxes_show_only_while_paused_on_the_frame_of_the_face(qapp, window, lib, fake):
    v = _open(qapp, window, [11])
    ids = lib_faces(window)
    assert v.canvas.faces == []                            # the thumbnail is no frame of theirs
    fake.frame.emit(v._gen, fake.picture(), 12000)
    assert [f.id for f in v.canvas.faces] == [ids["mom"]]
    fake.frame.emit(v._gen, fake.picture(), 12000 + FRAME_TOLERANCE_MS)
    assert [f.id for f in v.canvas.faces] == [ids["mom"]]
    fake.frame.emit(v._gen, fake.picture(), 12000 + FRAME_TOLERANCE_MS + 5)
    assert v.canvas.faces == []
    fake.frame.emit(v._gen, fake.picture(), 12000)
    fake.play()
    assert v.canvas.faces == []                            # playing: no boxes
    fake.pause()
    assert [f.id for f in v.canvas.faces] == [ids["mom"]]  # paused on that frame again


def test_the_position_bar_marks_where_the_chosen_person_is_on_screen(qapp, window, lib, fake):
    v = _open(qapp, window, [11], highlight_person=_person_id(window, "Mom"))
    assert v.seek.marks == [(12000, 48000), (50000, 58000)]
    v = _open(qapp, window, [11])
    assert v.seek.marks == []


def test_opened_from_a_face_it_waits_at_the_frame_of_that_face(qapp, window, lib, fake):
    ids = lib_faces(window)
    v = _open(qapp, window, [11], highlight_face=ids["mom2"])
    assert fake.loads[-1][2] == 52000 + 1 and fake.plays == 0
    fake.frame.emit(v._gen, fake.picture(), 52000)
    assert [f.id for f in v.canvas.faces] == [ids["mom2"]]


def test_a_row_has_a_correction_menu_by_button_right_click_and_keys(qapp, window, lib, fake, monkeypatch):
    v = _open(qapp, window, [11])
    asked = []
    monkeypatch.setattr(v, "_face_menu", lambda face, pos: asked.append(face.id))
    v._clear_rows()
    v._load_faces()
    ids = lib_faces(window)
    row = next(r for r in _rows(v) if r.face.id == ids["dad"])
    seeks = len(fake.seeks)
    row.more.click()
    assert asked == [ids["dad"]] and len(fake.seeks) == seeks      # the button: the menu, no jump
    row.menu_wanted.emit(row.face, row.mapToGlobal(row.rect().center()))
    QTest.keyClick(row, Qt.Key_Menu)
    QTest.keyClick(row, Qt.Key_F10, Qt.ShiftModifier)
    assert len(asked) == 4 and len(fake.seeks) == seeks
    QTest.keyClick(row, Qt.Key_Return)
    assert len(fake.seeks) == seeks + 1 and fake.seeks[-1] == 1001   # Enter: go there


def test_the_details_give_the_length_size_and_date(qapp, window, lib, fake):
    v = _open(qapp, window, [11])
    text = v.details.text()
    assert "1:00" in text and "160 × 120" in text and "2022" in text


def test_tagging_by_hand_and_the_ai_are_off_for_a_video_and_say_why(qapp, window, lib, fake):
    v = _open(qapp, window, [11, 1])
    assert not v.add_btn.isEnabled() and "video" in v.add_btn.toolTip()
    assert not v.ai_tag_btn.isEnabled() and not v.ai_look_btn.isEnabled()
    assert "photos" in v.ai_tag_btn.toolTip()
    v.step(1)
    _wait(qapp, lambda: not v._loading)
    assert v.add_btn.isEnabled() and v.ai_tag_btn.isEnabled() and v.ai_look_btn.isEnabled()


def test_the_people_hint_says_why_nobody_is_listed(qapp, window, lib, fake):
    db = window.db
    v = _open(qapp, window, [11, 12])
    assert "Click a person" in v.people_hint.text()
    v.step(1)                                         # 12: looked at, nobody there
    qapp.processEvents()
    assert "No people were found" in v.people_hint.text()
    db.x("UPDATE photos SET faces_done=0 WHERE id=12")
    v._load_faces()
    assert "haven't been looked for" in v.people_hint.text()
    db.set_video_faces(False)
    v._load_faces()
    assert "switched off" in v.people_hint.text() and "Library" in v.people_hint.text()
    db.x("UPDATE photos SET error='could not be read' WHERE id=12")
    v._load_faces()
    assert "could not be read" in v.people_hint.text()


def test_a_video_that_cannot_be_played_says_so_and_offers_the_default_app(qapp, window, lib, monkeypatch):
    opened = []
    monkeypatch.setattr("rulz.ui.viewer.open_default", opened.append)

    def nothing():
        raise player_module.PlayerUnavailable("This copy of RulZ was built without video playback.")

    window.viewer.player_factory = nothing
    v = _open(qapp, window, [11, 1])
    assert v.notice.isVisibleTo(v) and not v.controls.isVisibleTo(v)
    assert "built without video playback" in v.notice_text.text() and v.notice_btn.text() == "Open with default app"
    v.notice_btn.click()
    assert opened == [str(lib["folder"] / "one.mp4")]
    QTest.keyClick(v, Qt.Key_Space)     # nothing to play: and no crash
    assert v.index == 0
    v.step(1)
    assert not v.notice.isVisibleTo(v)  # a photo has no notice


def test_a_player_that_fails_on_this_file_shows_the_notice_with_its_reason(qapp, window, lib, fake):
    v = _open(qapp, window, [11])
    fake.failed.emit(v._gen, "Could not open file")
    assert v.notice.isVisibleTo(v) and "Could not open file" in v.notice_text.text()
    assert not v.controls.isVisibleTo(v)


def test_a_video_whose_file_is_gone_says_so(qapp, window, lib, fake):
    os.remove(lib["folder"] / "one.mp4")
    v = _open(qapp, window, [11])
    assert v.notice.isVisibleTo(v) and "isn't there" in v.notice_text.text() and not fake.loads


def test_a_video_that_is_gone_and_has_no_picture_leaves_no_busy_cursor(qapp, window, lib, fake):
    os.remove(lib["folder"] / "one.mp4")
    os.remove(config.thumb_file(11))
    v = _open(qapp, window, [11])
    assert v.notice.isVisible() and not v._loading and v.cursor().shape() != Qt.BusyCursor
    assert "No picture" in v.canvas.message


def test_without_a_player_only_the_picture_asked_for_last_is_shown(qapp, window, lib, monkeypatch):
    """Two rows clicked one after the other while the first picture is still being read."""
    def none():
        raise player_module.PlayerUnavailable("none")

    asked = []
    monkeypatch.setattr("rulz.ui.viewer._PosterJob", lambda no, path, ms, sig: asked.append((no, ms)))
    window.viewer.player_factory = none
    v = _open(qapp, window, [11])
    monkeypatch.setattr(v._pool, "start", lambda job: None)
    dad, mom = _rows(v)[:2]
    v._jump(dad.face)
    v._jump(mom.face)
    img = QImage(16, 12, QImage.Format_RGB888)
    img.fill(QColor(1, 2, 3))
    (first, _), (second, ms) = asked[-2:]
    v._poster_loaded(second, None, img, "")
    assert v._frame_ms == ms == mom.face.frame_ms and [f.id for f in v.canvas.faces] == [mom.face.id]
    img.fill(QColor(200, 2, 3))
    v._poster_loaded(first, None, img, "")  # the older one comes last
    assert v.canvas.image.toImage().pixelColor(5, 5) == QColor(1, 2, 3) and v._frame_ms == ms


def test_photos_in_the_viewer_do_not_touch_the_player(qapp, window, lib, fake):
    v = _open(qapp, window, [1, 2])
    v.step(1)
    assert fake.loads == [] and window.viewer._player is None  # made only when a video is first opened


def test_the_volume_and_mute_are_kept(qapp, window, lib, fake):
    v = _open(qapp, window, [11])
    v.volume.setValue(40)
    assert abs(fake.volume() - 0.4) < 0.001
    v._toggle_mute()
    assert fake.muted()
    v.close_viewer()
    again = FakePlayer()
    window.viewer._player = None
    window.viewer.player_factory = lambda: again
    _open(qapp, window, [11])
    assert abs(again.volume() - 0.4) < 0.001 and again.muted()
    window.viewer._toggle_mute()


# ---- the real player, in the viewer --------------------------------------------------------------------------------
def test_turning_the_volume_up_ends_the_mute_for_good(qapp, window, lib, fake):
    v = _open(qapp, window, [11])
    v._toggle_mute()
    assert config.settings().value("video_muted") == "1"
    v.volume.setValue(40)
    assert not fake.muted() and config.settings().value("video_muted") == "0"


def test_a_copy_that_starts_lets_go_of_a_video_and_leaves_a_photo_alone(qapp, window, lib, fake):
    v = _open(qapp, window, [1, 11])
    gen = v._gen
    v.release_video()
    assert v._gen == gen  # the photo that is being read still arrives
    v.step(1)
    n = fake.releases
    v.release_video()
    assert fake.releases == n + 1 and v._video is None


def test_a_real_clip_plays_in_the_viewer(qapp, window, lib, tmp_path):
    if player_module.multimedia() is None:
        pytest.skip("Qt Multimedia is not available here")
    from test_player import clip

    path = clip(tmp_path / "real.mp4", seconds=1.0)
    window.db.x("UPDATE photos SET path=? WHERE id=12", (path,))
    config.settings().setValue("video_muted", "1")   # no sound from a test
    window.viewer.player_factory = player_module.create_player
    v = _open(qapp, window, [12])
    _wait(qapp, lambda: v._shown_by_player)
    assert v.seek.duration in range(900, 1100) and not v._playing
    QTest.keyClick(v, Qt.Key_Space)
    _wait(qapp, lambda: not v._playing and v.seek.position >= 900)   # played to its end
    assert not v.canvas.image.isNull()
    QTest.keyClick(v, Qt.Key_Space)                                  # and again from the start
    _wait(qapp, lambda: v._playing)
    v.release_video()                                                # what a move or a rename does first
    os.replace(path, tmp_path / "renamed.mp4")                       # a playing video must not block it
    v.close_viewer()


# ---- the Library switch --------------------------------------------------------------------------------------------
def test_the_library_page_has_the_switch_and_it_follows_the_setting(qapp, window, lib):
    page = window.library
    page.refresh()
    assert page.video_faces.text() == "Find people in videos" and page.video_faces.isChecked()
    page.video_faces.setChecked(False)
    assert window.db.video_faces_on() is False
    assert "Nobody is looked for" in page.video_state.text() and "2 videos" in page.video_state.text()
    window.db.set_video_faces(True)
    page.refresh()
    assert page.video_faces.isChecked()


def test_switching_on_starts_a_scan_when_videos_are_waiting_and_not_when_not(qapp, window, lib, monkeypatch):
    scans = []
    monkeypatch.setattr(window.scanner, "scan", lambda *a, **k: scans.append(1))
    page = window.library
    window.db.set_video_faces(False)
    page.refresh()
    window.db.x("UPDATE photos SET faces_done=1 WHERE kind=1")
    page.video_faces.setChecked(True)
    assert scans == []                                          # all looked at already
    page.video_faces.setChecked(False)
    window.db.x("UPDATE photos SET faces_done=0 WHERE id=12")
    page.video_faces.setChecked(True)
    assert scans == [1] and window.db.video_faces_on()
    assert "2 videos" in page.video_state.text() and "1 of them" in page.video_state.text()


def test_the_library_counts_say_photos_and_videos_apart(qapp, window, lib):
    window.library.refresh()
    assert "2 photos and 2 videos" in window.library.stats.text()
    window.db.x("DELETE FROM photos WHERE kind=1")
    window.library.refresh()
    assert window.library.stats.text().startswith("2 photos ·")
    assert "no videos" in window.library.video_state.text()


def test_the_ai_counts_leave_the_videos_out(qapp, window, lib):
    from rulz.ui.ai_panel import AIJobDialog

    dlg = AIJobDialog(None, window, "tag")
    assert dlg.total == 2


# ---- wording -------------------------------------------------------------------------------------------------------
def test_counts_say_items_in_a_library_with_videos_and_photos_without(qapp, window, lib):
    assert window.has_videos()
    assert window.count_of(3, [1, 2, 11]) == "3 items" and window.count_of(2, [1, 2]) == "2 photos"
    window.db.x("DELETE FROM photos WHERE kind=1")
    window.data_changed()
    assert not window.has_videos() and window.count_of(3, [1, 2]) == "3 photos"


def test_the_transfer_dialog_and_the_export_dialog_say_items_and_what_is_left_out(qapp, window, lib):
    from rulz.ui.dialogs import TrainingExportDialog, TransferDialog

    assert TransferDialog(None, window.db, 3, True).ok.text() == "Copy 3 items"
    assert TransferDialog(None, window.db, 3).ok.text() == "Copy 3 photos"
    mom = window.db.person(_person_id(window, "Mom"))
    texts = " ".join(lb.text() for lb in TrainingExportDialog(None, window.db, mom).findChildren(QLabel))
    assert "Faces in videos are left out" in texts
    window.db.x("DELETE FROM photos WHERE kind=1")
    texts = " ".join(lb.text() for lb in TrainingExportDialog(None, window.db, mom).findChildren(QLabel))
    assert "videos" not in texts


# ---- Send to -------------------------------------------------------------------------------------------------------
def _select(window, ids):
    grid = window.photos.grid
    grid.selected = set(ids)
    grid.selectionChanged.emit()


def test_send_to_is_off_for_only_videos_and_leaves_videos_out_of_a_mix(qapp, window, lib, monkeypatch):
    from rulz import rulz_sendto

    monkeypatch.setattr(rulz_sendto, "available", lambda: True)
    window.navigate(window.PHOTOS)
    _wait(qapp, lambda: len(window.photos.grid.flat) == 4)
    page = window.photos
    _select(window, [11, 12])
    assert not page.send_btn.isEnabled() and "pictures only" in page.send_btn.toolTip()
    _select(window, [1, 11])
    assert page.send_btn.isEnabled() and "1 video you selected will be left out" in page.send_btn.toolTip()
    sent = []
    monkeypatch.setattr(window, "send_to_preparer", lambda paths, videos_left_out=0: sent.append((paths, videos_left_out)))
    page.send_btn.click()
    assert sent == [([str(lib["folder"] / "a.jpg")], 1)]
    _select(window, [1])
    assert page.send_btn.isEnabled() and "left out" not in page.send_btn.toolTip()


def test_the_send_message_counts_the_videos_that_were_left_out(qapp, window, lib, monkeypatch, tmp_path):
    told = []
    monkeypatch.setattr(window, "_send", lambda kind, paths: "Asked the launcher.")
    monkeypatch.setattr(window, "_say", told.append)
    window._send_videos_left = 2
    window._send_checking = True
    assert window._send_checked(([str(tmp_path / "a.jpg")], 0, 0)) is True
    assert told == ["Asked the launcher. (2 videos left out because the Image Preparer takes pictures only)"]
    assert window._send_videos_left == 0


# ---- the packaged app ----------------------------------------------------------------------------------------------
def test_the_spec_keeps_what_videos_need_and_checks_for_it(tmp_path):
    """Runs the spec's own code against a stand-in build: nothing is dropped that videos need, and what the build
    analysis missed is added from the installed packages."""
    spec = os.path.join(os.path.dirname(os.path.dirname(__file__)), "RulZImageOrganizer.spec")
    seen = {}

    class Analysis:
        def __init__(self, *a, **k):
            seen["excludes"] = k["excludes"]
            seen["hidden"] = k["hiddenimports"]
            self.binaries = [("PySide6/Qt6Core.dll", "x", "BINARY"),
                             ("PySide6/plugins/platforms/qwindows.dll", "x", "BINARY"),
                             ("opengl32sw.dll", "x", "BINARY"), ("PySide6/Qt6Quick.dll", "x", "BINARY"),
                             ("PySide6/plugins/multimedia/windowsmediaplugin.dll", "x", "BINARY")]
            self.datas, self.pure, self.scripts = [], [], []
            seen["analysis"] = self

    ns = {"Analysis": Analysis, "PYZ": lambda *a: None, "EXE": lambda *a, **k: None, "COLLECT": lambda *a, **k: None}
    with open(spec, encoding="utf-8") as f:
        exec(compile(f.read(), spec, "exec"), ns)
    names = {b[0].replace("\\", "/").lower().split("/")[-1] for b in seen["analysis"].binaries}
    assert "PySide6.QtMultimedia" not in seen["excludes"] and "PySide6.QtMultimedia" in seen["hidden"]
    for need in ("qt6multimedia.dll", "qt6network.dll", "ffmpegmediaplugin.dll"):
        assert need in names, need
    assert any(n.startswith("opencv_videoio_ffmpeg") for n in names) and any(n.startswith("avcodec-") for n in names)
    assert "opengl32sw.dll" not in names and "qt6quick.dll" not in names and "windowsmediaplugin.dll" not in names
    plugin = next(b for b in seen["analysis"].binaries if b[0].lower().endswith("ffmpegmediaplugin.dll"))
    assert plugin[0].replace("\\", "/") == "PySide6/plugins/multimedia/ffmpegmediaplugin.dll"
