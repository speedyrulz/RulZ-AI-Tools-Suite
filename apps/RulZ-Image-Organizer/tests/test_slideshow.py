"""Slideshow and full screen (2.8.0): the real windows with real events, real picture files in a temporary library, a
stand-in player and short times. Offscreen."""
import os
import threading
import time
from datetime import date, datetime

import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from rulz import config, imaging, places
from rulz import search as search_module
from rulz.ui import dialogs, slideshow

PARIS = (48.8566, 2.3522)


def _wait(qapp, cond, timeout=20):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.002)


def _pump(qapp, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.002)


@pytest.fixture(autouse=True)
def no_slot_errors(monkeypatch):
    import sys

    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda t, e, tb: errors.append(e))
    yield
    assert not errors, errors


@pytest.fixture(autouse=True)
def awake(monkeypatch):
    calls = []
    monkeypatch.setattr(slideshow, "keep_awake", calls.append)
    return calls


@pytest.fixture
def window(qapp, data_dir, monkeypatch):
    from PySide6.QtCore import QTimer

    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    monkeypatch.setenv("RULZ_THEME", "dark")
    theme.apply(qapp)
    win = MainWindow()
    win.show()
    win.activateWindow()
    yield win
    win.close_slideshow()
    win.scanner.thread = None
    win.close()
    for t in win.findChildren(QTimer):
        t.stop()
    win.db.close()


class FakePlayer(QObject):
    frame = Signal(int, object, int)
    position_changed = Signal(int, int)
    duration_changed = Signal(int, int)
    state_changed = Signal(int, str)
    failed = Signal(int, str)

    def __init__(self):
        super().__init__()
        self.loads, self.sizes = [], []
        self.plays = self.pauses = self.releases = self.closes = 0
        self.open = None  # the file it holds
        self.no = 0
        self._muted, self._volume = False, 1.0
        self.broken = set()  # names of files that fail to load

    def load(self, path, no, start_ms=0):
        self.loads.append(os.path.basename(path))
        self.no, self.open = no, path
        if os.path.basename(path) in self.broken:
            self.failed.emit(no, "no codec")
            return
        img = QImage(160, 120, QImage.Format_RGB888)
        img.fill(QColor(0, 200, 0))
        self.frame.emit(no, img, 0)

    def end(self):
        self.state_changed.emit(self.no, "ended")

    def release(self):
        self.releases += 1
        self.open = None

    def close(self):
        self.closes += 1
        self.release()

    def play(self):
        self.plays += 1

    def pause(self):
        self.pauses += 1

    def set_muted(self, m):
        self._muted = m

    def muted(self):
        return self._muted

    def set_volume(self, v):
        self._volume = v

    def set_target_size(self, w, h):
        self.sizes.append((w, h))


def _thumb(pid):
    path = config.thumb_file(pid)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (32, 24), (40, 40, 40)).save(path)


def _photo(db, pid, path, when=None, video=False, at=(None, None), size=(320, 240)):
    if video:
        path.write_bytes(b"not really a video")
    else:
        Image.new("RGB", size, (pid * 25 % 255, 60, 120)).save(path)
    _thumb(pid)
    db.x("INSERT INTO photos(id,folder_id,path,size,mtime,fp,width,height,taken_at,faces_done,kind,lat,lon,meta_done) "
         "VALUES(?,1,?,1,1,?,?,?,?,1,?,?,?,1)",
         (pid, str(path), f"p{pid}", *size, (when or datetime(2021, 5, 20 - pid, 12)).timestamp(), int(video), *at))


@pytest.fixture
def lib(window, tmp_path):
    """Photos 1 to 4 and videos 11, 12."""
    folder = tmp_path / "pics"
    folder.mkdir()
    window.db.x("INSERT INTO folders(id,path,added_at) VALUES(1,?,0)", (str(folder),))
    for pid in (1, 2, 3, 4):
        _photo(window.db, pid, folder / f"{pid}.jpg")
    for pid in (11, 12):
        _photo(window.db, pid, folder / f"{pid}.mp4", when=datetime(2020, 1, 20 - pid, 12), video=True)
    window.data_changed()
    window.navigate(window.PHOTOS)
    return folder


def _start(qapp, window, ids, start=0, second_ms=10**6, fake=None, fade_ms=0, idle_ms=10**6, wait=True):
    window.open_slideshow(ids, start)
    s = window.slideshow
    s.second_ms, s.fade_ms, s.idle_ms = second_ms, fade_ms, idle_ms
    fake = fake or FakePlayer()
    s.player_factory = lambda: fake
    if wait:
        _wait(qapp, lambda: s.shown_id is not None or s.stopped)
    return s


def _key(qapp, s, key, mods=Qt.NoModifier, widget=None):
    QTest.keyClick(widget or s, key, mods)
    qapp.processEvents()


def _shows(qapp, s, pid):
    _wait(qapp, lambda: s.shown_id == pid)


def _move(qapp, widget, x, y):
    at = QPointF(x, y)
    QApplication.sendEvent(widget, QMouseEvent(QEvent.MouseMove, at, widget.mapToGlobal(at), Qt.NoButton,
                                               Qt.NoButton, Qt.NoModifier))
    qapp.processEvents()


# ---- playing ---------------------------------------------------------------------------------------------------------
def test_it_is_a_black_full_screen_window_of_the_main_window_and_plays_on_to_the_start(qapp, window, lib):
    s = _start(qapp, window, [1, 2, 3], second_ms=8)
    assert s.isWindow() and s.parentWidget() is window and s.isFullScreen()
    seen = [s.shown_id]

    def note():
        if s.shown_id != seen[-1]:
            seen.append(s.shown_id)
        return len(seen) >= 5

    _wait(qapp, note)
    assert seen[:5] == [1, 2, 3, 1, 2]
    s.toggle_pause()
    qapp.processEvents()
    assert s.grab().toImage().pixelColor(2, 2) == QColor("#000000")


def test_the_start_index_and_the_time_that_begins_when_the_photo_is_on_screen(qapp, window, lib, monkeypatch):
    gate = threading.Event()
    real = imaging.load

    def slow(path, side, **kw):
        if path.endswith("3.jpg"):
            gate.wait(20)
        return real(path, side, **kw)

    monkeypatch.setattr(imaging, "load", slow)
    s = _start(qapp, window, [1, 2, 3, 4], start=1, second_ms=10)
    assert s.shown_id == 2
    before = s.grab().toImage()
    _pump(qapp, 0.3)  # the time is up, but 3 is still being decoded: 2 stays
    assert s.shown_id == 2 and s.at == 2 and not s._time.isActive()
    assert s.grab().toImage().pixel(before.width() // 2, 100) == before.pixel(before.width() // 2, 100)
    s.second_ms = 10**6
    gate.set()
    _shows(qapp, s, 3)
    assert s._time.isActive() and s._time.remainingTime() > 10**6


def test_the_next_photo_is_decoded_ahead_and_sized_for_the_screen(qapp, window, lib, monkeypatch):
    calls = []
    real = imaging.load

    def spy(path, side, **kw):
        calls.append((os.path.basename(path), side, kw.get("quick")))
        return real(path, side, **kw)

    monkeypatch.setattr(imaging, "load", spy)
    s = _start(qapp, window, [1, 2, 3])
    _wait(qapp, lambda: 2 in s._ready)
    side = max(s.screen().size().width(), s.screen().size().height())
    assert calls == [("1.jpg", min(3840, side), True), ("2.jpg", min(3840, side), True)]
    _key(qapp, s, Qt.Key_Right)
    assert s.shown_id == 2  # at once
    _wait(qapp, lambda: 3 in s._ready)
    assert [c[0] for c in calls] == ["1.jpg", "2.jpg", "3.jpg"]


def test_a_small_picture_is_shown_at_most_twice_its_size(qapp, window, lib):
    Image.new("RGB", (40, 30), (200, 0, 0)).save(lib / "1.jpg")
    s = _start(qapp, window, [1])
    s.toggle_pause()
    r = s._target(s._pm)
    assert (r.width(), r.height()) == (80, 60) and r.center().x() == s.width() / 2


def test_fades_between_photos_but_not_on_a_key_step_or_while_paused(qapp, window, lib):
    s = _start(qapp, window, [1, 2, 3, 4], second_ms=200, fade_ms=150)
    _wait(qapp, lambda: s._fading)
    assert not s.grab().isNull()
    _wait(qapp, lambda: not s._fading)
    s.second_ms = 10**6
    s._time.stop()
    _key(qapp, s, Qt.Key_Right)
    _pump(qapp, 0.05)
    assert not s._fading
    s.toggle_pause()
    _key(qapp, s, Qt.Key_Right)
    assert not s._fading


def test_a_pc_too_slow_for_a_fade_goes_without(qapp, window, lib, monkeypatch):
    s = _start(qapp, window, [1, 2, 3], second_ms=10**6, fade_ms=150)
    monkeypatch.setattr(slideshow, "SLOW_PAINT_MS", -1)
    s._advance(1, False)
    _shows(qapp, s, 2)
    _wait(qapp, lambda: not s._fade_ok)


# ---- keys, mouse, bar --------------------------------------------------------------------------------------------------
def test_space_pauses_the_arrows_step_and_restart_the_time(qapp, window, lib):
    s = _start(qapp, window, [1, 2, 3], second_ms=10**5)
    assert s.position.text() == "1 of 3"
    for key, pid in ((Qt.Key_Right, 2), (Qt.Key_PageDown, 3), (Qt.Key_Right, 1), (Qt.Key_Left, 3),
                     (Qt.Key_PageUp, 2)):
        _key(qapp, s, key)
        _shows(qapp, s, pid)
        assert s._time.isActive() and s._time.remainingTime() > 4 * 10**5
    assert s.position.text() == "2 of 3"
    _key(qapp, s, Qt.Key_Space)
    assert s.paused and not s._time.isActive() and s.play_btn.toolTip() == "Play (Space)"
    _key(qapp, s, Qt.Key_Right)
    _shows(qapp, s, 3)
    assert s.paused and not s._time.isActive()
    _key(qapp, s, Qt.Key_Space)
    assert not s.paused and s._time.isActive()


def test_keys_pressed_faster_than_photos_load_are_all_counted(qapp, window, lib):
    s = _start(qapp, window, [1, 2, 3, 4])
    for _ in range(3):
        QTest.keyClick(s, Qt.Key_Right)
    _shows(qapp, s, 4)
    assert s.position.text() == "4 of 4"


@pytest.mark.parametrize("key", [Qt.Key_Escape, Qt.Key_F11])
def test_esc_and_f11_close_it_and_the_focus_goes_back(qapp, window, lib, awake, key):
    window.photos.grid.setFocus()
    qapp.processEvents()
    steps = len(window.db.undo_steps())
    s = _start(qapp, window, [1, 2])
    _key(qapp, s, key)
    assert window.slideshow is None and s._done and not window.isFullScreen()
    assert awake == [True, False]
    _wait(qapp, lambda: QApplication.focusWidget() is window.photos.grid)
    assert len(window.db.undo_steps()) == steps


def test_a_click_pauses_and_a_double_click_neither_closes_nor_undoes_it(qapp, window, lib):
    s = _start(qapp, window, [1, 2])
    QTest.mouseClick(s, Qt.LeftButton, pos=QPoint(100, 100))
    assert s.paused
    QTest.mouseClick(s, Qt.LeftButton, pos=QPoint(100, 100))
    assert not s.paused
    # a double click as Windows sends it: press, release, double click, release
    QTest.mouseClick(s, Qt.LeftButton, pos=QPoint(100, 100))
    QTest.mouseDClick(s, Qt.LeftButton, pos=QPoint(100, 100))
    QTest.mouseRelease(s, Qt.LeftButton, pos=QPoint(100, 100))
    assert s.paused and s.isVisible() and window.slideshow is s
    QTest.mouseClick(s.bar, Qt.LeftButton, pos=QPoint(4, 4))
    assert s.paused  # a click on the bar is not a click on the picture


def test_the_bar_comes_with_a_move_and_goes_again_with_the_pointer(qapp, window, lib):
    s = _start(qapp, window, [1, 2], idle_ms=60)
    assert not s.bar.isVisible()
    _move(qapp, s, 200, 200)
    assert s.bar.isVisible() and s.cursor().shape() != Qt.BlankCursor
    assert s.bar.geometry().bottom() < s.height() and abs(s.bar.geometry().center().x() - s.width() // 2) <= 1
    _wait(qapp, lambda: not s.bar.isVisible())
    assert s.cursor().shape() == Qt.BlankCursor
    _move(qapp, s, 200, 200)  # the pointer did not move: Windows sends such moves by itself
    assert not s.bar.isVisible()
    _key(qapp, s, Qt.Key_Right)
    assert s.bar.isVisible() and s.cursor().shape() != Qt.BlankCursor


def test_the_bar_stays_while_paused_or_while_a_control_has_the_focus(qapp, window, lib):
    s = _start(qapp, window, [1, 2], idle_ms=30)
    _key(qapp, s, Qt.Key_Space)
    _pump(qapp, 0.15)
    assert s.bar.isVisible()
    _key(qapp, s, Qt.Key_Space)
    _wait(qapp, lambda: not s.bar.isVisible())
    s.activateWindow()
    _key(qapp, s, Qt.Key_Tab)
    assert s.bar.isVisible() and s.bar.isAncestorOf(s.focusWidget())
    _pump(qapp, 0.15)
    assert s.bar.isVisible()


def test_every_control_has_a_name_and_the_buttons_a_tooltip(qapp, window, lib):
    s = _start(qapp, window, [1, 2])
    controls = (s.prev_btn, s.play_btn, s.next_btn, s.seconds_box, s.shuffle_btn, s.videos_btn, s.close_btn)
    for w in controls:
        assert w.accessibleName() and w.toolTip() and w.focusPolicy() == Qt.TabFocus


def test_with_a_control_focused_the_arrows_still_step_and_space_presses_it(qapp, window, lib):
    s = _start(qapp, window, [1, 2, 3])
    s.show_bar()
    s.next_btn.setFocus(Qt.TabFocusReason)
    _key(qapp, s, Qt.Key_Right, widget=s.next_btn)
    _shows(qapp, s, 2)
    _key(qapp, s, Qt.Key_Space, widget=s.next_btn)
    _shows(qapp, s, 3)
    assert not s.paused
    _key(qapp, s, Qt.Key_Left, widget=s.seconds_box)
    _shows(qapp, s, 2)
    _key(qapp, s, Qt.Key_Escape, widget=s.seconds_box)
    assert window.slideshow is None


def test_the_buttons_of_the_bar(qapp, window, lib):
    s = _start(qapp, window, [1, 2, 3])
    s.show_bar()
    s.next_btn.click()
    _shows(qapp, s, 2)
    s.prev_btn.click()
    _shows(qapp, s, 1)
    s.play_btn.click()
    assert s.paused
    s.close_btn.click()
    assert window.slideshow is None


# ---- settings, shuffle -------------------------------------------------------------------------------------------------
def test_the_seconds_are_chosen_kept_and_restart_the_time(qapp, window, lib):
    s = _start(qapp, window, [1, 2], second_ms=10**5)
    assert s.seconds == 5 and [s.seconds_box.itemData(i) for i in range(s.seconds_box.count())] == [2, 3, 5, 8, 12, 20]
    s.seconds_box.setCurrentIndex(4)
    assert s._time.remainingTime() > 11 * 10**5
    s.close()
    again = _start(qapp, window, [1, 2])
    assert again.seconds == 12 and again.seconds_box.currentText() == "12 seconds"
    assert str(config.settings().value("slideshow/seconds")) == "12"


def test_shuffle_goes_once_through_from_the_photo_on_screen_and_off_goes_on_in_the_pages_order(qapp, window, lib,
                                                                                              monkeypatch):
    monkeypatch.setattr(slideshow.random, "shuffle", lambda x: x.reverse())
    s = _start(qapp, window, [1, 2, 3, 4], start=1)
    s.show_bar()
    s.shuffle_btn.click()
    assert s.order == [2, 4, 3, 1] and s.position.text() == "1 of 4" and s.shown_id == 2
    for pid in (4, 3, 1):
        _key(qapp, s, Qt.Key_Right)
        _shows(qapp, s, pid)
    _key(qapp, s, Qt.Key_Right)  # a new round, which does not begin with the photo that ended the last
    _wait(qapp, lambda: s.at == 0 and s.shown_id == s.order[0])
    assert s.shown_id != 1 and sorted(s.order) == [1, 2, 3, 4]
    here = s.shown_id
    s.shuffle_btn.click()
    assert s.order == [1, 2, 3, 4] and s.shown_id == here
    _key(qapp, s, Qt.Key_Right)
    _shows(qapp, s, here % 4 + 1)
    s.shuffle_btn.click()
    s.close()
    again = _start(qapp, window, [1, 2, 3, 4], start=2)
    assert again.shuffle and again.shuffle_btn.isChecked() and again.order[0] == 3 == again.shown_id


# ---- videos -------------------------------------------------------------------------------------------------------------
def test_videos_are_left_out_unless_asked_for(qapp, window, lib):
    fake = FakePlayer()
    s = _start(qapp, window, [1, 11, 2], start=1, fake=fake)
    assert s.order == [1, 2] and s.shown_id == 2 and s.position.text() == "2 of 2" and not fake.loads


def test_a_video_plays_to_its_end_with_the_viewers_sound_and_is_let_go_of(qapp, window, lib):
    st = config.settings()
    st.setValue("slideshow/videos", "1")
    st.setValue("video_volume", 40)
    st.setValue("video_muted", "1")
    fake = FakePlayer()
    s = _start(qapp, window, [1, 11, 2], second_ms=10**6, fake=fake)
    _key(qapp, s, Qt.Key_Right)
    _shows(qapp, s, 11)
    assert fake.loads == ["11.mp4"] and fake.plays == 1 and fake.open and fake._volume == 0.4 and fake._muted
    assert not s._time.isActive()  # it ends when the video ends
    _key(qapp, s, Qt.Key_M)
    assert not fake._muted and str(st.value("video_muted")) == "0"
    _key(qapp, s, Qt.Key_Space)
    assert fake.pauses == 1
    fake.end()
    assert s.shown_id == 11  # paused: it stays
    _key(qapp, s, Qt.Key_Space)
    _shows(qapp, s, 2)
    assert fake.open is None


def test_the_end_of_a_video_goes_on_and_closing_closes_the_player(qapp, window, lib):
    config.settings().setValue("slideshow/videos", "1")
    fake = FakePlayer()
    s = _start(qapp, window, [11, 2], fake=fake)
    assert s.shown_id == 11
    fake.end()
    _shows(qapp, s, 2)
    assert fake.open is None
    _key(qapp, s, Qt.Key_Left)
    _shows(qapp, s, 11)
    _key(qapp, s, Qt.Key_Escape)
    assert fake.open is None and fake.closes == 1


def test_a_video_that_fails_is_skipped(qapp, window, lib):
    config.settings().setValue("slideshow/videos", "1")
    fake = FakePlayer()
    fake.broken = {"11.mp4"}
    s = _start(qapp, window, [1, 11, 2], fake=fake)
    _key(qapp, s, Qt.Key_Right)
    _shows(qapp, s, 2)
    assert fake.loads == ["11.mp4"] and fake.open is None


def test_videos_that_cannot_be_played_here_are_skipped(qapp, window, lib):
    config.settings().setValue("slideshow/videos", "1")
    s = _start(qapp, window, [11, 12], wait=False)

    def none():
        raise RuntimeError("no Qt Multimedia")

    s.player_factory = none
    _wait(qapp, lambda: s.stopped)
    assert s.message == slideshow.NOTHING


def test_videos_switched_on_and_off_while_it_runs(qapp, window, lib):
    fake = FakePlayer()
    s = _start(qapp, window, [11, 12], fake=fake)
    assert s.stopped and s.message == slideshow.ONLY_VIDEOS and s.bar.isVisible()
    s.videos_btn.click()
    _shows(qapp, s, 11)
    assert not s.stopped and str(config.settings().value("slideshow/videos")) == "1"
    s.videos_btn.click()
    assert s.stopped and fake.open is None
    s.close()
    s = _start(qapp, window, [1, 11, 2], fake=fake)
    s.videos_btn.click()
    _key(qapp, s, Qt.Key_Right)
    _shows(qapp, s, 11)
    s.videos_btn.click()  # off while a video is on screen: on to the next photo
    _shows(qapp, s, 2)
    assert fake.open is None


# ---- what cannot be shown ------------------------------------------------------------------------------------------------
def test_photos_that_are_gone_or_broken_are_skipped_both_ways(qapp, window, lib):
    os.remove(lib / "2.jpg")
    (lib / "3.jpg").write_bytes(b"not a picture")
    s = _start(qapp, window, [1, 2, 3, 99, 4])
    _key(qapp, s, Qt.Key_Right)
    _shows(qapp, s, 4)
    _key(qapp, s, Qt.Key_Left)
    _shows(qapp, s, 1)


def test_a_photo_removed_from_the_library_meanwhile_is_skipped(qapp, window, lib):
    s = _start(qapp, window, [1, 2, 3])
    _wait(qapp, lambda: 2 in s._ready)
    window.db.x("DELETE FROM photos WHERE id IN (1,2)")
    window.data_changed()
    _key(qapp, s, Qt.Key_H)  # the one on screen is gone: nothing happens
    _key(qapp, s, Qt.Key_Right)
    _shows(qapp, s, 3)


def test_when_nothing_can_be_opened_it_says_so_and_stops(qapp, window, lib, awake, monkeypatch):
    for pid in (1, 2, 3):
        os.remove(lib / f"{pid}.jpg")
    loads = []
    real = slideshow._Load.run
    monkeypatch.setattr(slideshow._Load, "run", lambda self: (loads.append(self.photo_id), real(self)))
    s = _start(qapp, window, [1, 2, 3, 99], second_ms=5)
    assert s.stopped and s.message == "None of these photos can be opened right now." and s.shown_id is None
    _pump(qapp, 0.2)
    assert loads == [1, 2, 3]  # one round and no more
    assert not s._time.isActive() and not s._skip.isActive() and awake[-1] is False and s.bar.isVisible()
    assert not s.grab().isNull()


def test_a_long_list_of_gone_photos_leaves_the_window_answering(qapp, window, lib):
    s = _start(qapp, window, list(range(1000, 6000)), wait=False)
    _wait(qapp, lambda: s.at > 3)
    assert not s.stopped
    _key(qapp, s, Qt.Key_Escape)
    assert window.slideshow is None


# ---- awake, minimize, closing ---------------------------------------------------------------------------------------
def test_the_screen_is_kept_awake_only_while_it_plays(qapp, window, lib, awake):
    s = _start(qapp, window, [1, 2])
    assert awake == [True]
    s.toggle_pause()
    s.toggle_pause()
    assert awake == [True, False, True]
    s.showMinimized()
    qapp.processEvents()
    assert s.paused and awake[-1] is False and not s._time.isActive()
    s.close()
    assert awake[-1] is False


def test_losing_the_focus_does_not_pause(qapp, window, lib):
    s = _start(qapp, window, [1, 2])
    window.activateWindow()
    qapp.processEvents()
    assert not s.paused and s._time.isActive()


def test_keep_awake_never_raises(monkeypatch):
    monkeypatch.undo()
    import importlib

    real = importlib.import_module("rulz.ui.slideshow").keep_awake
    real(True)
    real(False)
    monkeypatch.setattr(slideshow.sys, "platform", "win32")  # no windll here: swallowed
    real(True)


def test_a_second_slideshow_closes_the_first(qapp, window, lib):
    first = _start(qapp, window, [1, 2])
    second = _start(qapp, window, [3, 4])
    assert window.slideshow is second and first._done
    assert second.shown_id == 3


def test_closing_rulz_closes_the_slideshow_first(qapp, window, lib, awake):
    config.settings().setValue("slideshow/videos", "1")
    fake = FakePlayer()
    s = _start(qapp, window, [11, 1], fake=fake)
    window.close()
    assert window.slideshow is None and s._done and fake.closes == 1 and awake[-1] is False
    assert window.slide_pool.activeThreadCount() == 0 and not s._time.isActive()


def test_the_viewers_video_is_released_when_a_slideshow_starts(qapp, window, lib):
    viewers = FakePlayer()
    window.viewer.player_factory = lambda: viewers
    window.open_viewer([11], 0)
    qapp.processEvents()
    assert viewers.open
    _start(qapp, window, [1])
    assert viewers.open is None


def test_a_copy_or_move_makes_it_let_go_of_the_video(qapp, window, lib, monkeypatch, tmp_path):
    config.settings().setValue("slideshow/videos", "1")
    fake = FakePlayer()
    s = _start(qapp, window, [11, 1], fake=fake)
    assert fake.open
    seen = []
    monkeypatch.setattr(dialogs, "ask_transfer", lambda *a: (str(tmp_path), False))
    monkeypatch.setattr(window.scanner, "transfer", lambda *a: seen.append(fake.open))
    assert window.copy_photos([11])
    assert seen == [None] and s.paused and window.slideshow is s
    _key(qapp, s, Qt.Key_Space)  # the user goes on: it is opened again
    _wait(qapp, lambda: fake.open)


def test_while_files_are_being_moved_no_video_is_opened(qapp, window, lib, monkeypatch):
    config.settings().setValue("slideshow/videos", "1")
    fake = FakePlayer()
    s = _start(qapp, window, [1, 11, 2], fake=fake)
    monkeypatch.setattr(s, "_files_busy", lambda: True)
    _key(qapp, s, Qt.Key_Right)
    _shows(qapp, s, 2)
    assert not fake.loads


def test_minimizing_rulz_pauses_it_and_lets_go_of_the_video(qapp, window, lib, awake):
    config.settings().setValue("slideshow/videos", "1")
    fake = FakePlayer()
    s = _start(qapp, window, [11, 1], fake=fake)
    assert fake.open
    window.showMinimized()
    qapp.processEvents()
    assert s.paused and awake[-1] is False and fake.open is None
    window.showNormal()
    qapp.processEvents()
    assert s.paused and fake.open is None
    s.toggle_pause()
    _wait(qapp, lambda: fake.open)


def test_a_minimized_slideshow_holds_no_video_file(qapp, window, lib):
    config.settings().setValue("slideshow/videos", "1")
    fake = FakePlayer()
    s = _start(qapp, window, [11, 1], fake=fake)
    s.showMinimized()
    qapp.processEvents()
    assert s.paused and fake.open is None
    s._go(s.at, 1, False)  # a skip or a retry that was still waiting
    _pump(qapp, 0.2)
    assert fake.open is None and fake.loads == ["11.mp4"]


@pytest.mark.parametrize("ids", [[11, 12], [11]])
def test_videos_wait_while_files_are_moved_and_go_on_after(qapp, window, lib, monkeypatch, ids):
    config.settings().setValue("slideshow/videos", "1")
    fake = FakePlayer()
    s = _start(qapp, window, ids, fake=fake)
    busy = [True]
    monkeypatch.setattr(s, "_files_busy", lambda: busy[0])
    s._retry.setInterval(10)
    s.release_video()  # the copy starts
    _key(qapp, s, Qt.Key_Space)
    _pump(qapp, 0.2)
    assert not s.stopped and not s.message and s.shown_id == 11 and fake.open is None
    _key(qapp, s, Qt.Key_Space)
    _key(qapp, s, Qt.Key_Space)
    busy[0] = False
    _wait(qapp, lambda: fake.open)
    assert not s.paused and not s.stopped


def test_gone_photos_among_videos_that_wait_do_not_end_the_show(qapp, window, lib, monkeypatch):
    config.settings().setValue("slideshow/videos", "1")
    os.remove(lib / "1.jpg")
    fake = FakePlayer()
    s = _start(qapp, window, [11, 1], fake=fake)
    busy = [True]
    monkeypatch.setattr(s, "_files_busy", lambda: busy[0])
    s._retry.setInterval(50)
    s.release_video()
    _key(qapp, s, Qt.Key_Space)
    _wait(qapp, lambda: s._retry.isActive())  # a pause between rounds, not a spin
    _pump(qapp, 0.2)
    assert not s.stopped
    busy[0] = False
    _wait(qapp, lambda: fake.open)


@pytest.mark.parametrize("by_time", [False, True])
def test_shuffle_back_over_the_start_and_forward_again_is_the_same_round(qapp, window, lib, monkeypatch, by_time):
    config.settings().setValue("slideshow/shuffle", "1")
    monkeypatch.setattr(slideshow.random, "shuffle", lambda x: x.reverse())
    s = _start(qapp, window, [1, 2, 3, 4])
    order = list(s.order)
    for pid in (order[-1], order[-2]):
        _key(qapp, s, Qt.Key_Left)
        _shows(qapp, s, pid)
    for pid in (order[-1], order[0]):
        if by_time:
            s._time_up()
        else:
            _key(qapp, s, Qt.Key_Right)
        _shows(qapp, s, pid)
        assert s.order == order
    for pid in order[1:]:
        _key(qapp, s, Qt.Key_Right)
        _shows(qapp, s, pid)
    _key(qapp, s, Qt.Key_Right)  # past the end going forward: a new round
    _wait(qapp, lambda: s.at == 0 and s.shown_id == s.order[0])
    assert s.order != order


def test_closing_rulz_after_h_refreshes_no_page(qapp, window, lib, monkeypatch):
    s = _start(qapp, window, [1, 2])
    _key(qapp, s, Qt.Key_H)
    refreshed = []
    page = window.pages.currentWidget()
    assert page.dirty
    monkeypatch.setattr(page, "refresh", lambda *a: refreshed.append(1))
    window.close()
    assert window.slideshow is None and s._done and not refreshed


# ---- the library and dialogs -----------------------------------------------------------------------------------------
def test_h_marks_the_photo_on_screen_and_nothing_else(qapp, window, lib):
    s = _start(qapp, window, [1, 2])
    _key(qapp, s, Qt.Key_H)
    assert window.db.photo(1).favorite and not window.db.photo(2).favorite
    assert s.note.text() == "Added to favourites" and s.bar.isVisible()
    _key(qapp, s, Qt.Key_Escape)
    assert [t.fav for t in window.photos.grid.flat if t.key == 1] == [True]


def test_what_rulz_asks_or_tells_by_itself_waits_for_the_slideshow(qapp, window, lib, monkeypatch):
    from rulz.ui import main_window

    monkeypatch.setattr(main_window, "DIALOG_WAIT_MS", 20)
    told = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text, **kw: told.append(title))
    s = _start(qapp, window, [1, 2])
    assert window._dialog_open()
    window._relocated(False, "no")
    _pump(qapp, 0.1)
    assert not told
    s.close()
    assert not window._dialog_open()
    _wait(qapp, lambda: told == ["Couldn't move the folder"])


# ---- full screen --------------------------------------------------------------------------------------------------------
def _f11(qapp, window, widget=None):
    window.activateWindow()
    qapp.processEvents()
    QTest.keyClick(widget or QApplication.focusWidget() or window, Qt.Key_F11)
    qapp.processEvents()


@pytest.mark.parametrize("maximized", [False, True])
def test_f11_goes_full_screen_and_back_to_what_it_was(qapp, window, lib, maximized):
    if maximized:
        window.showMaximized()
    qapp.processEvents()
    _f11(qapp, window)
    assert window.isFullScreen()
    _f11(qapp, window)
    assert not window.isFullScreen() and window.isMaximized() == maximized


def test_esc_leaves_full_screen_on_a_page_after_a_selection_is_cleared(qapp, window, lib):
    _f11(qapp, window)
    grid = window.photos.grid
    grid.setFocus()
    grid.select_all()
    _key(qapp, window, Qt.Key_Escape, widget=grid)
    assert window.isFullScreen() and not grid.selected
    _key(qapp, window, Qt.Key_Escape, widget=grid)
    assert not window.isFullScreen()
    _key(qapp, window, Qt.Key_Escape, widget=grid)
    assert not window.isFullScreen()


def test_in_the_viewer_f11_works_and_esc_closes_the_viewer_first(qapp, window, lib):
    window.open_viewer([1, 2], 0)
    qapp.processEvents()
    _f11(qapp, window, window.viewer)
    assert window.isFullScreen()
    window.viewer.add_btn.click()  # tagging
    _key(qapp, window, Qt.Key_Escape, widget=window.viewer)
    assert window.isFullScreen() and not window.viewer.canvas.add_mode
    _key(qapp, window, Qt.Key_Escape, widget=window.viewer)
    assert window.isFullScreen() and window.root.currentWidget() is not window.viewer
    _key(qapp, window, Qt.Key_Escape, widget=window.photos.grid)
    assert not window.isFullScreen()


def test_the_saved_window_is_never_the_full_screen_one(qapp, window, lib):
    from rulz.ui.main_window import MainWindow

    before = window.saveGeometry()
    _f11(qapp, window)
    assert window.saveGeometry() != before
    window.close()
    assert config.settings().value("geometry") == before
    other = MainWindow()
    try:
        assert not other.isFullScreen()
    finally:
        other.close()
        other.db.close()


def test_minimize_and_restore_in_full_screen(qapp, window, lib):
    _f11(qapp, window)
    window.showMinimized()
    qapp.processEvents()
    window.setWindowState(window.windowState() & ~Qt.WindowMinimized)
    qapp.processEvents()
    assert window.isFullScreen() and not window.isMinimized()


# ---- the Slideshow buttons -------------------------------------------------------------------------------------------
@pytest.fixture
def asked(window, monkeypatch):
    calls = []
    monkeypatch.setattr(window, "open_slideshow", lambda ids, start=0: calls.append(ids))
    return calls


def _press(qapp, button):
    assert button.isEnabled() and button.text() == "Slideshow"
    assert button.toolTip() == "Show these photos full screen, one after the other"
    QTest.mouseClick(button, Qt.LeftButton)
    qapp.processEvents()


def test_the_photos_page_plays_what_is_shown_or_several_selected(qapp, window, lib, asked):
    page = window.photos
    _press(qapp, page.play_btn)
    shown = [t.key for t in page.grid.flat]
    assert asked[-1] == shown and len(shown) == 6
    page.grid.selected = {shown[1]}
    _press(qapp, page.play_btn)
    assert asked[-1] == shown  # one selected: all of them
    page.grid.selected = {shown[3], shown[1]}
    _press(qapp, page.play_btn)
    assert asked[-1] == [shown[1], shown[3]]
    page.grid.clear_selection()
    window.db.toggle_favorites([2, 3])
    window.data_changed()
    window.show_search("favourites")
    _press(qapp, page.play_btn)
    assert asked[-1] == [2, 3]
    window.show_search("album:Nothing")
    assert not page.play_btn.isEnabled()


def test_the_person_page_plays_the_tab_it_shows(qapp, window, lib, asked):
    from rulz.faces import DetectedFace, FaceAttrs
    import numpy as np

    mom = window.db.create_person("Mom")
    for pid in (1, 3):
        fid = window.db.insert_face(pid, DetectedFace((0.1, 0.1, 0.3, 0.3), 0.9, np.ones(128, np.float32) / 128 ** 0.5,
                                                      FaceAttrs()))
        window.db.assign_faces([fid], mom)
    window.data_changed()
    window.open_person(mom)
    page = window.people.detail
    _press(qapp, page.play_btn)
    assert asked[-1] == [t.key for t in page.photos.flat] == [1, 3]
    page.tabs.buttons[page.TAB_TIMELINE].click()
    _press(qapp, page.play_btn)
    assert asked[-1] == [t.key for t in page.timeline.flat]
    page.tabs.buttons[page.TAB_FACES].click()
    assert not page.play_btn.isVisible()  # faces, not photos: nothing to play there
    page.tabs.buttons[page.TAB_PHOTOS].click()
    assert page.play_btn.isVisible()


def test_the_album_page_plays_the_album_and_an_empty_one_has_nothing_to_play(qapp, window, lib, asked):
    album = window.db.create_album("Trip")
    window.data_changed()
    window.open_album(album)
    page = window.albums.detail
    assert not page.play_btn.isEnabled()
    window.db.add_to_album(album, [2, 4])
    window.data_changed()
    _press(qapp, page.play_btn)
    assert asked[-1] == [t.key for t in page.grid.flat] and sorted(asked[-1]) == [2, 4]


def test_a_place_plays_its_photos(qapp, window, lib, asked):
    window.db.x("UPDATE photos SET lat=?, lon=? WHERE id IN (2,3)", PARIS)
    window.data_changed()
    window.places.open_place(places.place_at(*PARIS))
    window.navigate(window.PLACES, refresh=False)
    page = window.places.detail
    _wait(qapp, lambda: bool(page.grid.flat))
    _press(qapp, page.play_btn)
    assert asked[-1] == [t.key for t in page.grid.flat] and sorted(asked[-1]) == [2, 3]


def test_on_this_day_has_its_own_button(qapp, window, lib, asked, monkeypatch):
    monkeypatch.setattr(search_module, "current_date", lambda: date(2026, 5, 19))
    window.data_changed()
    page = window.photos
    _wait(qapp, lambda: page.otd_box.isVisible())
    _press(qapp, page.otd_play)
    assert asked[-1] == page.otd.ids == [1]


def test_the_real_button_opens_the_real_slideshow(qapp, window, lib):
    QTest.mouseClick(window.photos.play_btn, Qt.LeftButton)
    s = window.slideshow
    assert s is not None
    s.second_ms = 10**6
    _wait(qapp, lambda: s.shown_id == window.photos.grid.flat[0].key)
