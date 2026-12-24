"""The Loop button: a range is played over and over (the fixed-length box, In to Out, or the whole video), and the
clock that holds the picture while the player's sound goes back to the start.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
The time is made here (no test waits for it): a pretend wall clock and a pretend player go on by half a frame, the
window ticks, and what it shows is noted with the time it stays up.
"""
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_audit_2026_12b_app import make_timed  # noqa: E402
from test_frame_model_window import (_open, _pick, _type, _wait, boxes, make_window, own_settings,  # noqa: F401
                                     shades, window)

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtMultimedia import QMediaPlayer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from simplecut import defaults, theme  # noqa: E402
from simplecut.probe import VideoInfo, have_ffmpeg  # noqa: E402

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not on PATH")
PLAYING, PAUSED, STOPPED = QMediaPlayer.PlayingState, QMediaPlayer.PausedState, QMediaPlayer.StoppedState


# ------------------------------------------------------------------ a pretend player
class Wall:
    """The window's QElapsedTimer, on the time of the test."""

    def __init__(self):
        self.now = self.since = 100.0

    def start(self):
        self.since = self.now

    def elapsed(self):
        return int((self.now - self.since) * 1000 + 1e-6)


class Player:
    """The sound of a file `length` seconds long. A seek lands `late` seconds after play() (None: never); until
    then position() is what it was, or `stale`. The position moves in steps of 50 ms, and after the end play()
    starts from the beginning unless it was sent elsewhere."""

    def __init__(self, wall, length=1000.0, late=0.0, stale=None):
        self.wall, self.length, self.late, self.stale = wall, length, late, stale
        self.at, self.wanted, self.asked, self.state = 0.0, None, 0.0, STOPPED
        self.heard = []             # (where the sound began, on the wall clock)
        self.calls = []

    def _run(self):
        if self.state != PLAYING:
            return
        now = self.wall.now
        if self.wanted is not None:
            if self.late is None or now < self.asked + self.late - 1e-9:
                return
            self.at, self.asked, self.wanted = self.wanted, self.asked + self.late, None
            self.heard.append((self.at, self.asked))
        self.at, self.asked = self.at + now - self.asked, now
        if self.at >= self.length:
            self.at, self.state = self.length, STOPPED

    def setPosition(self, ms):
        self._run()
        self.calls.append(("setPosition", ms))
        self.wanted = ms / 1000

    def play(self):
        self.calls.append(("play",))
        if self.wanted is None and self.state == STOPPED and self.at >= self.length:
            self.wanted = 0.0
        self.state, self.asked = PLAYING, self.wall.now

    def pause(self):
        self._run()
        self.calls.append(("pause",))
        self.state = PAUSED

    stop = pause

    def setSource(self, url):
        pass

    def position(self):
        self._run()
        if self.wanted is not None and self.stale is not None:
            return int(self.stale * 1000)
        return int(self.at * 20 + 1e-6) * 50

    def playbackState(self):
        self._run()
        return self.state


class Stage:
    """A window whose playback is run by hand."""

    def __init__(self, w):
        self.w, self.wall, self.real = w, Wall(), w.player
        self.shown = []             # [frame number, seconds it stayed up]
        w._wall = self.wall
        draw = w._show_current

        def show():
            draw()
            self.shown.append([self.frame, 0.0])
        w._show_current = show

    @property
    def frame(self):
        return round((self.w.dec.time - self.w.info.start_time) * self.w.info.fps)

    @property
    def playing(self):
        return self.w.play_timer.isActive()

    def sound(self, **how):
        self.w.player, self.w._audio_ok = Player(self.wall, **how), True
        return self.w.player

    def play(self):
        self.shown.clear()
        self.w.toggle_play()
        assert self.playing
        if not self.shown:
            self.shown.append([self.frame, 0.0])

    def run(self, seconds, dt=None):
        """The ticks of so many seconds (no events are processed: the window's own timer stays quiet)."""
        dt = dt or self.w.info.frame_duration / 2
        for _ in range(round(seconds / dt)):
            self.wall.now += dt
            self.shown[-1][1] += dt
            self.w._play_tick()
            if not self.playing:
                return

    def rounds(self):
        """The frames of each round that was played to its end."""
        out, last = [], None
        for n, _ in self.shown:
            if last is None or n <= last:
                out.append([])
            out[-1].append(n)
            last = n
        return out[:-1]


@pytest.fixture
def stage(window):  # noqa: F811
    s = Stage(window)
    yield s
    window.stop()
    window.player, window._audio_ok = s.real, False


def _full_rounds(s, first, last, at_least=3):
    """Nothing but whole rounds of first..last, every frame up for its time."""
    rounds, fd = s.rounds(), s.w.info.frame_duration
    assert len(rounds) >= at_least and all(r == list(range(first, last + 1)) for r in rounds), rounds
    # (timed from the second round on: at the very start of the file the player is there before its sound is)
    for n, up in s.shown[last - first + 1:-1]:
        # (a frame comes up to a quarter of a frame early, and the ticks are half a frame apart)
        assert 0.45 * fd <= up <= 1.8 * fd or n == first, (n, up / fd)
        if n == last:
            assert up >= 0.99 * fd, up / fd
    return rounds


def _box(w, first, n):
    w._len_frames_edited(n)
    w.b_fixed.setChecked(True)
    w._set_sel_start(w.info.start_time + first * w.info.frame_duration, seek=True)


def _marks(w, a=None, b=None):
    """In on frame a, Out on frame b (not part of the clip)."""
    w.b_fixed.setChecked(False)
    w.clear_marks()
    for i, mark in ((a, w.set_in), (b, w.set_out)):
        if i is not None:
            w.seek_to(w.info.start_time + i * w.info.frame_duration - 0.001)
            mark()


# ------------------------------------------------------------------ the button
def test_the_button_the_key_and_the_setting(make_window):  # noqa: F811
    w = make_window()
    assert w.b_loop.text() == "Loop  [P]" and w.b_loop.isCheckable() and not w.b_loop.isChecked()
    row = w.b_mute.parentWidget().layout()
    row = next(row.itemAt(i).layout() for i in range(row.count())
               if row.itemAt(i).layout() is not None and row.itemAt(i).layout().indexOf(w.b_mute) >= 0)
    assert row.indexOf(w.b_loop) == row.indexOf(w.vol_slider) + 1 == row.indexOf(w.b_mute) + 2
    w.show()
    w.activateWindow()
    if not _wait(lambda: APP.activeWindow() is w, 5):
        pytest.skip("no active window here")
    w.view.setFocus()
    QTest.keyClick(w.view, Qt.Key_P)
    assert w.b_loop.isChecked() and defaults.load_loop() and make_window().b_loop.isChecked()
    w.aspect_edit.setVisible(True)
    w.aspect_edit.setEnabled(True)
    w.crop_panel.setEnabled(True)
    w.aspect_edit.setFocus()
    if w.aspect_edit.hasFocus():
        QTest.keyClick(w.aspect_edit, Qt.Key_P)
        assert w.b_loop.isChecked()             # (typing in a text box)
    w.b_loop.click()
    assert not defaults.load_loop() and not make_window().b_loop.isChecked()


@pytest.mark.parametrize("value", ["", "abc", "1,2", "@Invalid()", "yes", "17"])
def test_a_damaged_setting_reads_as_off(tmp_path, value):
    (tmp_path / "settings.ini").write_text(f"[General]\nloop={value}\n")
    assert defaults.load_loop() is False


@pytest.mark.parametrize("mode", [theme.DARK, theme.LIGHT])
def test_the_button_does_not_widen_the_window(window, mode):  # noqa: F811
    theme.apply(APP)
    theme.apply_mode(APP, mode)
    try:
        for on in (False, True):
            window.b_loop.setChecked(on)
            window.b_loop.setVisible(True)
            APP.processEvents()
            wide = window.minimumSizeHint().width()
            window.b_loop.setVisible(False)
            APP.processEvents()
            assert window.minimumSizeHint().width() == wide
    finally:
        APP.setStyleSheet("")


# ------------------------------------------------------------------ what is played
@pytest.mark.parametrize("sound", [None, {}, {"late": 0.2}, {"length": 1.0}])
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("rate", [30, "30000/1001", 25])
def test_the_clip_box(stage, shades, ext, rate, sound):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades(ext, rate, 90))
    if sound is not None:
        s.sound(**sound)
    w.b_loop.setChecked(True)
    _box(w, 20, 12)
    s.play()
    s.run(6)
    assert s.playing
    _full_rounds(s, 20, 31, 8)
    assert w.dec.restarts < 60


@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_a_box_in_seconds_or_for_a_model(stage, shades, ext):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades(ext, 30, 90))
    s.sound()
    w.b_loop.setChecked(True)
    w._len_seconds_edited(0.41)                 # 12.3 frames: 13 are in it
    w.b_fixed.setChecked(True)
    w._set_sel_start(w.info.start_time + 40 / 30, seek=True)
    s.play()
    s.run(3)
    _full_rounds(s, 40, 52, 5)
    w.stop()
    _pick(w, "wan22_14b")                       # 17 frames at 16 fps: 31.9 frames at 30
    _type(w.len_frames, "17")
    w._set_sel_start(w.info.start_time + 10 / 30, seek=True)
    s.play()
    s.run(5)
    _full_rounds(s, 10, 41, 3)


@pytest.mark.parametrize("sound", [None, {}, {"late": 0.3}, {"length": 2.9}])
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("a,b,first,last", [(30, 45, 30, 44), (75, None, 75, 89), (None, 15, 0, 14),
                                            (None, None, 0, 89), (75, 88, 75, 87),
                                            (75, 89, 75, 89)])      # (Out on the last frame: to the end)
def test_the_marks_or_the_whole_video(stage, shades, ext, sound, a, b, first, last):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades(ext, 30, 90))
    if sound is not None:
        s.sound(**sound)
    _marks(w, a, b)
    w.go_start()
    w.b_loop.setChecked(True)
    s.play()
    s.run(4 * (last - first + 1) / 30 + 1)
    assert s.playing
    _full_rounds(s, first, last)


def test_off_it_plays_as_ever(stage, shades):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    s.sound()
    _marks(w, 10, 20)
    w.go_start()
    s.play()
    s.run(10)
    assert not s.playing and [n for n, _ in s.shown] == list(range(90))      # (past Out, to the end)
    _box(w, 10, 10)
    s.play()
    s.run(10)
    assert not s.playing and [n for n, _ in s.shown] == list(range(10, 20))


def test_where_play_starts(stage, shades):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    s.sound()
    _marks(w, 30, 40)
    w.b_loop.setChecked(True)
    for at, first in ((5, 30), (30, 30), (34, 34), (39, 30), (40, 30), (80, 30)):
        w.seek_to(at / 30)
        s.play()
        assert s.frame == first and w._wall_origin == pytest.approx(first / 30, abs=2e-3)
        s.run(2)
        assert [n for n, _ in s.shown][:3] == [first, first + 1, first + 2]
        assert {n for n, _ in s.shown} == set(range(30, 40))
        w.toggle_play()
        assert not s.playing


@pytest.mark.parametrize("fixed", [False, True])
def test_a_single_frame_is_not_looped(stage, shades, fixed):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    s.sound()
    w.b_loop.setChecked(True)
    _box(w, 30, 1) if fixed else _marks(w, 30, 31)
    s.play()
    s.run(1)
    assert not s.playing and s.frame == 30 and {n for n, _ in s.shown} == {30}
    assert sum(up for _, up in s.shown) == pytest.approx(1 / 30, abs=1 / 50)


def test_the_last_frame_of_the_video_is_held_as_long_as_it_says(stage, tmp_path):
    s, w = stage, stage.w
    _open(w, make_timed(str(tmp_path / "v.mp4"), [i / 30 for i in range(20)]))
    w.b_loop.setChecked(True)
    for says, up in ((0.0, 1 / 30), (0.5, 0.5), (3600.0, w.LOOP_HOLD_MAX)):
        w.info.duration = 19 / 30 + says
        w.go_start()
        s.play()
        s.run(1 + 2 * up)
        assert s.playing
        assert next(t for n, t in s.shown if n == 19) == pytest.approx(up, abs=1 / 50)
        w.stop()


def test_uneven_frame_times(stage, tmp_path):
    s, w = stage, stage.w
    times = [i / 30 for i in range(10)] + [2 + i / 30 for i in range(10)]
    _open(w, make_timed(str(tmp_path / "v.mp4"), times))
    w.b_loop.setChecked(True)
    w.mark_in, w.mark_out = times[5], times[15]
    got, show = [], w._show_current
    w._show_current = lambda: (show(), got.append(round(w.dec.time, 2)))
    s.play()
    s.run(8, 1 / 60)
    seen = [round(t, 2) for t in times[5:15]]
    assert got[:30] == seen * 3


# ------------------------------------------------------------------ changes while it plays
def test_the_range_can_move_while_it_plays(stage, shades):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    s.sound()
    w.b_loop.setChecked(True)
    _box(w, 10, 10)
    s.play()
    s.run(0.5)
    w.sel_move_frames(40)                       # the box goes, and the loop with it
    assert s.playing
    s.run(1 / 60)
    assert s.frame == 50
    s.shown[:] = s.shown[-1:]
    s.run(2)
    _full_rounds(s, 50, 59)
    w._len_frames_edited(5)
    s.run(1 / 30)
    s.shown[:] = s.shown[-1:]
    s.run(2)
    assert {n for n, _ in s.shown} == set(range(50, 55))
    # marks: Out here means the range ends before this frame, so it goes back at once
    w.b_fixed.setChecked(False)
    _marks(w, 20)
    s.play()
    s.run(0.52)
    here = s.frame
    w.set_out()
    s.run(1 / 60)
    assert here > 30 and s.frame == 20
    s.shown[:] = s.shown[-1:]
    s.run(3)
    _full_rounds(s, 20, here - 1)
    w.clear_marks()
    s.run(4)
    assert s.playing and {n for n, _ in s.shown} == set(range(90))


def test_with_loop_off_moving_the_box_stops_playback(stage, shades):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    _box(w, 10, 10)
    s.play()
    w.sel_move_frames(40)
    assert not s.playing and s.frame == 50


@pytest.mark.parametrize("fixed", [False, True])
def test_the_button_counts_while_it_plays(stage, shades, fixed):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    s.sound()
    _box(w, 30, 10) if fixed else _marks(w, 30, 40)
    w.seek_to(1.0)
    s.play()
    s.run(0.1)
    w.b_loop.click()
    s.run(2)
    assert s.playing and {n for n, _ in s.shown} == set(range(30, 40))
    w.b_loop.click()
    s.run(5)
    assert not s.playing and s.frame == (39 if fixed else 89)
    if not fixed:                               # turned on past the range: back into it
        w.b_loop.click()
        w.b_loop.click()
        w.seek_to(2.0)
        s.play()
        w.b_loop.click()
        s.run(1 / 60)
        assert s.playing and s.frame == 30


def test_the_play_button_stays_and_stop_stops(stage, shades, monkeypatch):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    p = s.sound()
    w.b_loop.setChecked(True)
    _marks(w, 30, 40)
    s.play()
    icons = []
    monkeypatch.setattr(w.b_play, "setIcon", icons.append)
    s.run(1)
    assert len(s.rounds()) >= 2 and not icons
    # each round: quiet while the decoder goes back, then the place, then the sound
    i = p.calls.index(("pause",))
    assert p.calls[i + 1][0] == "setPosition" and abs(p.calls[i + 1][1] - 1000) <= 1 and p.calls[i + 2] == ("play",)
    w.step_forward()
    assert not s.playing and p.state == PAUSED


def test_a_decoder_that_fails_ends_playback(stage, shades, monkeypatch):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    p = s.sound()
    w.b_loop.setChecked(True)
    _marks(w, 30, 40)
    s.play()

    def broken(t):
        raise OSError("the drive is gone")
    monkeypatch.setattr(w.dec, "seek", broken)
    s.run(2)
    assert not s.playing and p.state == PAUSED and "the drive is gone" in w.status.currentMessage()


# ------------------------------------------------------------------ the sound
@pytest.mark.parametrize("sound", [
    {"late": 0.15},                             # still at the end of the round before
    {"late": 0.15, "stale": 0.0},               # at the start of the file
    {"late": 0.15, "stale": 2.9},               # far ahead
    {"late": 0.15, "stale": 1.2},               # inside the range
    {"late": 0.9, "stale": 2.0}])
def test_a_position_from_before_the_seek_does_not_count(stage, shades, sound):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    p = s.sound(**sound)
    w.b_loop.setChecked(True)
    _marks(w, 30, 60)
    s.play()
    s.run(8)
    rounds = _full_rounds(s, 30, 59)
    # each round starts the sound at the start, and picture and sound end it together
    assert len(p.heard) >= len(rounds) and all(at == pytest.approx(1.0, abs=2e-3) for at, _ in p.heard)
    gaps = [b - a for (_, a), (_, b) in zip(p.heard, p.heard[1:])]
    assert all(g == pytest.approx(1.0 + sound["late"], abs=0.09) for g in gaps), gaps
    assert max(gaps) - min(gaps) < 0.05         # (no drift)


@pytest.mark.parametrize("stale", [None, 0.0, 2.9, 1.2])
def test_a_player_that_never_gets_there(stage, shades, stale):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    s.sound(late=None, stale=stale)
    w.b_loop.setChecked(True)
    _marks(w, 30, 60)
    s.play()
    s.run(0.9)
    assert s.frame == 30                        # (waiting for it)
    s.run(6)
    _full_rounds(s, 30, 59, 2)
    assert s.shown[0][1] == pytest.approx(1.0, abs=0.07)


def test_a_short_sound_comes_back_every_round(stage, shades):  # noqa: F811
    """(the file's sound ends before its picture: the player is at its end when the round is over)"""
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    p = s.sound(length=2.8, late=0.2)
    w.b_loop.setChecked(True)
    _box(w, 70, 20)
    s.play()
    s.run(6)
    rounds = _full_rounds(s, 70, 89, 5)
    assert len(p.heard) >= len(rounds) and all(at == pytest.approx(70 / 30, abs=2e-3) for at, _ in p.heard)
    # no sound at all in the range: the wall clock runs it
    w.stop()
    _box(w, 86, 4)
    s.play()
    s.run(2)
    _full_rounds(s, 86, 89, 5)


def test_a_muted_player_keeps_the_time(stage, shades):  # noqa: F811
    s, w = stage, stage.w
    _open(w, shades("mp4", 30, 90))
    s.sound(late=0.1)
    w.b_loop.setChecked(True)
    _marks(w, 30, 45)
    w.b_mute.setChecked(True)
    try:
        s.play()
        s.run(3)
        _full_rounds(s, 30, 44)
        assert w.audio_out.isMuted()
    finally:
        w.b_mute.setChecked(False)


def test_the_clock(stage):
    """Every start of playback, with Loop off too."""
    s, w = stage, stage.w
    w.info = VideoInfo(path="x.mp4", fps=30.0, duration=10.0, fmt_start_time=1.4)
    try:
        p = s.sound(late=None, stale=8.0)
        p.at = 8.0
        w._start_clock(3.4)                     # (2.0 s into the file)
        assert p.calls == [("setPosition", 2000), ("play",)]
        assert w._clock() == 3.4
        s.wall.now += 0.9
        assert w._clock() == 3.4
        for p.stale in (8.05, 4.4, 1.0, 1.9):   # (nor one that moves on from there)
            assert w._clock() == 3.4
        p.late = 0.5                            # it has been playing for 0.4 s
        assert w._clock() == pytest.approx(3.8, abs=0.051)
        s.wall.now += 0.3
        assert w._clock() == pytest.approx(4.1, abs=0.051)
        p.at = 5.0                              # once there, it is believed
        assert w._clock() == pytest.approx(6.4, abs=0.051)
        # the sound ends: on without a step
        before = w._clock()
        p.state = STOPPED
        s.wall.now += 0.5
        assert w._clock() == pytest.approx(before + 0.5, abs=0.002)
        # nothing usable for a second: the wall clock from there, until there is
        p = s.sound(late=None, stale=0.0)
        w._start_clock(3.4)
        s.wall.now += 1.5
        w._start_clock(3.4)
        for dt, want in ((0.99, 3.4), (0.02, 3.42), (0.5, 3.92)):
            s.wall.now += dt
            assert w._clock() == pytest.approx(want, abs=0.002)
        p.late = 1.2                            # (0.31 s ago)
        assert w._clock() == pytest.approx(3.71, abs=0.051)
        # no player: the wall clock at once
        w._audio_ok = False
        w._start_clock(3.4)
        s.wall.now += 0.25
        assert w._clock() == pytest.approx(3.65, abs=0.002)
    finally:
        w.info = None


@pytest.mark.parametrize("lead", [0.04, 0.1, 0.25])
def test_a_player_that_starts_a_little_ahead_stays_in_step(stage, lead):
    """The picture follows the sound at once: it neither waits a second nor stays behind."""
    s, w = stage, stage.w
    w.info = VideoInfo(path="x.mp4", fps=30.0, duration=10.0, fmt_start_time=0.0)
    try:
        for before in (0.0, 6.0):      # (from the start, and back from the end of a loop)
            p = s.sound(late=0.0)
            p.at = before
            w._start_clock(0.0)
            p._run()
            p.at += lead
            s.wall.now += 0.1
            assert w._clock() == pytest.approx(lead + 0.1, abs=0.051)
            s.wall.now += 2.0
            assert w._clock() == pytest.approx(lead + 2.1, abs=0.051)
    finally:
        w.info = None
