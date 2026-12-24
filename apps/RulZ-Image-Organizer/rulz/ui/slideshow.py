"""The slideshow: the photos of a page, full screen, one after the other.

Photos are decoded on a pool thread, one ahead, and the last one stays up until the next is ready. Videos (off unless
asked for) are played by the same player as the viewer's, and their file is let go of as soon as they are off screen.
"""
from __future__ import annotations

import os
import random
import sqlite3
import sys

from PySide6.QtCore import QElapsedTimer, QEvent, QObject, QPoint, QRectF, QRunnable, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QToolButton, QWidget

from .. import config, imaging
from . import player as player_module, theme
from .common import button

SECONDS = (2, 3, 5, 8, 12, 20)
DEFAULT_SECONDS = 5
MAX_SIDE = 3840         # the long side a photo is decoded at, at most, whatever the screen
IDLE_MS = 2500          # the bar and the pointer go away after this long without a move or a key
FADE_MS = 300
SLOW_PAINT_MS = 60      # a PC that needs longer for one step of the fade does without fades
VIDEO_WAIT_MS = 15_000  # a video that shows no picture at all for this long is skipped
BUSY_RETRY_MS = 500     # the library is busy: ask again
NOTE_MS = 2000
MOVING_JOBS = ("transfer", "duplicates", "recycle")  # these move files: no video may be held open meanwhile

NOTHING = "None of these photos can be opened right now."
ONLY_VIDEOS = "There are only videos here. Turn on Videos to play them."
PLAY_TIP = "Show these photos full screen, one after the other"

ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002


def keep_awake(on: bool) -> None:
    """Keep the screen on and the PC awake while a slideshow plays (Windows, from the window's thread: the state
    belongs to the thread that set it). Elsewhere nothing happens."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        flags = ES_CONTINUOUS | (ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))
    except Exception:  # noqa: BLE001 - a screen that goes dark is better than a slideshow that stops
        pass


def play_button(*, flat: bool = False):
    """The Slideshow button of a page."""
    b = button("Slideshow", "play", flat=flat, tooltip=PLAY_TIP)
    b.setAccessibleName("Slideshow")
    b.setEnabled(False)  # until the page knows that there is something to play
    return b


def ids_to_play(grid) -> list[int]:
    """What a page's Slideshow button plays: what its grid shows, or the selected photos when there are several."""
    picked = grid.selected_tiles()
    return [t.key for t in (picked if len(picked) > 1 else grid.flat)]


class _Signals(QObject):
    done = Signal(int, bool, object)  # photo id, can be shown, QImage (None for a video)


class _Load(QRunnable):
    """Decodes one photo (``side`` 0: only looks whether a video's file is there) on a pool thread."""

    def __init__(self, sig: _Signals, photo_id: int, path: str, side: int):
        super().__init__()
        self.sig, self.photo_id, self.path, self.side = sig, photo_id, path, side

    def run(self):
        ok, img = False, None
        try:
            if not self.side:
                ok = os.path.isfile(self.path)
            elif os.path.isfile(self.path):
                pil = imaging.load(self.path, self.side, quick=True).image
                w, h = pil.size
                img = QImage(pil.tobytes(), w, h, 3 * w, QImage.Format_RGB888).copy()
                ok = True
        except Exception:  # noqa: BLE001 - whatever is wrong with this file, the next one is shown
            ok, img = False, None
        try:
            self.sig.done.emit(self.photo_id, ok, img)
        except RuntimeError:  # the slideshow is gone
            pass


def _flag(value) -> bool:
    return str(value).lower() in ("1", "true")


class SlideshowWindow(QWidget):
    closed = Signal()

    def __init__(self, ctx, photo_ids: list[int], start: int = 0):
        super().__init__(ctx, Qt.Window)
        self.ctx = ctx
        self.setWindowTitle(f"Slideshow – {config.APP_NAME}")
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.player_factory = player_module.create_player  # tests give another
        self.second_ms = 1000                              # tests make a second shorter
        self.idle_ms, self.fade_ms = IDLE_MS, FADE_MS

        self.ids = list(dict.fromkeys(photo_ids))
        try:
            self._videos = ctx.db.video_ids() & set(self.ids)
        except sqlite3.Error:
            self._videos = set()
        s = config.settings()
        try:
            seconds = int(s.value("slideshow/seconds", DEFAULT_SECONDS))
        except (TypeError, ValueError):
            seconds = DEFAULT_SECONDS
        self.seconds = seconds if seconds in SECONDS else DEFAULT_SECONDS
        self.shuffle = _flag(s.value("slideshow/shuffle", "0"))
        self.videos_on = _flag(s.value("slideshow/videos", "0"))

        self.paused = False
        self.stopped = False       # nothing can be shown: a message is up
        self.message = ""
        self.shown_id: int | None = None   # whose picture is up
        self.order: list[int] = []
        self.at = 0                        # where in ``order`` the show is (the photo may still be loading)
        self._start = self.ids[max(0, min(start, len(self.ids) - 1))] if self.ids else None
        self._dir = 1
        self._by_hand = False
        self._want: int | None = None      # the photo waited for
        self._ahead: int | None = None     # the one decoded ahead
        self._ready: dict[int, QImage | None] = {}
        self._inflight: set[int] = set()
        self._next_order: list[int] | None = None   # the next round of a shuffled show
        self._behind = 0           # steps back over the start of the round that going forward has not undone yet
        self._fails = 0            # items in a row that could not be shown
        self._busy_skips = 0       # videos in a row passed over because files are being moved
        self._done = False         # closed
        self._begun = False
        self._awake = False

        self._pool = ctx.slide_pool
        self._sig = _Signals(self)
        self._sig.done.connect(self._loaded)

        self._player = None
        self._player_problem = False
        self._video: int | None = None   # the video the player has open
        self._video_no = 0
        self._video_shown = self._video_ended = False

        self._pm = QPixmap()       # the picture that is up
        self._scaled = QPixmap()
        self._old = QPixmap()      # the one fading out
        self._fading = False
        self._fade_clock = QElapsedTimer()
        self._fade_ok = True
        self._fade_timer = QTimer(self, interval=16)
        self._fade_timer.timeout.connect(self._fade_step)

        self._time = QTimer(self, singleShot=True)       # how long a photo stays
        self._time.timeout.connect(self._time_up)
        self._skip = QTimer(self, singleShot=True, interval=0)  # on to the next after one that can't be shown
        self._skip.timeout.connect(lambda: self._advance(self._dir, self._by_hand))
        self._retry = QTimer(self, singleShot=True, interval=BUSY_RETRY_MS)
        self._retry.timeout.connect(lambda: self._go(self.at, self._dir, self._by_hand))
        self._watch = QTimer(self, singleShot=True, interval=VIDEO_WAIT_MS)
        self._watch.timeout.connect(self._video_silent)
        self._idle = QTimer(self, singleShot=True)
        self._idle.timeout.connect(self._hide_bar)
        self._note_timer = QTimer(self, singleShot=True, interval=NOTE_MS)
        self._note_timer.timeout.connect(self._clear_note)
        self._pointer = QPoint(-1, -1)
        self._press = False

        self._build_bar()
        self._show_position()
        self._show_play_state()

    # ---- the bar --------------------------------------------------------------
    def _build_bar(self) -> None:
        bar = QFrame(self)
        bar.setObjectName("SlideBar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        bar.setMouseTracking(True)
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 8, 12, 8)
        h.setSpacing(8)

        def tool(glyph: str, tip: str, slot, text: str = "") -> QToolButton:
            b = QToolButton()
            if glyph:
                b.setIcon(theme.icon(glyph, "#ffffff", 18))
                b.setFixedSize(38, 38)
            else:
                b.setText(text)
                b.setObjectName("SlideToggle")
                b.setCheckable(True)
                b.setFixedHeight(38)
            b.setToolTip(tip)
            b.setAccessibleName(text or tip.split(" (")[0])
            b.setCursor(Qt.PointingHandCursor)
            b.setFocusPolicy(Qt.TabFocus)  # a click leaves the keys with the window
            b.clicked.connect(slot)
            h.addWidget(b)
            return b

        self.prev_btn = tool("prev", "Previous (Left)", lambda: self.step(-1))
        self.play_btn = tool("pause", "Pause (Space)", self.toggle_pause)
        self.play_btn.setObjectName("SlidePlay")
        self.next_btn = tool("next", "Next (Right)", lambda: self.step(1))
        self.position = QLabel()
        self.position.setAlignment(Qt.AlignCenter)
        digits = f"{len(self.ids):,}"
        self.position.setMinimumWidth(self.position.fontMetrics().horizontalAdvance(f"{digits} of {digits}") + 20)
        h.addWidget(self.position)
        self.seconds_box = QComboBox()
        for n in SECONDS:
            self.seconds_box.addItem(f"{n} seconds", n)
        self.seconds_box.setCurrentIndex(SECONDS.index(self.seconds))
        self.seconds_box.setFocusPolicy(Qt.TabFocus)
        self.seconds_box.setCursor(Qt.PointingHandCursor)
        self.seconds_box.setToolTip("How long each photo stays")
        self.seconds_box.setAccessibleName("Seconds for each photo")
        self.seconds_box.currentIndexChanged.connect(self._seconds_changed)
        h.addWidget(self.seconds_box)
        self.shuffle_btn = tool("", "Show the photos in a random order", self._set_shuffle, "Shuffle")
        self.shuffle_btn.setChecked(self.shuffle)
        self.videos_btn = tool("", "Play videos too, with sound (M mutes)", self._set_videos, "Videos")
        self.videos_btn.setChecked(self.videos_on)
        self.note = QLabel()  # what H did
        self.note.hide()
        h.addWidget(self.note)
        self.close_btn = tool("close", "Close (Esc)", self.close)
        self.bar = bar
        for w in (self.prev_btn, self.play_btn, self.next_btn, self.seconds_box, self.shuffle_btn, self.videos_btn,
                  self.close_btn):
            w.installEventFilter(self)
        bar.hide()

    def _place_bar(self) -> None:
        self.bar.adjustSize()
        self.bar.move((self.width() - self.bar.width()) // 2, self.height() - self.bar.height() - 28)

    def show_bar(self) -> None:
        """A move or a key: the bar and the pointer are there, and go again after a moment."""
        self.unsetCursor()
        self._place_bar()
        self.bar.show()
        self.bar.raise_()
        self._idle.start(self.idle_ms)

    def _bar_held(self) -> bool:
        focus = self.focusWidget()
        return (self.paused or self.stopped or self.bar.underMouse() or self.seconds_box.view().isVisible()
                or (focus is not None and self.bar.isAncestorOf(focus)))

    def _hide_bar(self) -> None:
        if self._bar_held():
            self._idle.start(self.idle_ms)
            return
        self.bar.hide()
        self.setCursor(Qt.BlankCursor)

    def _show_position(self) -> None:
        here = self.shown_id if self.shown_id in self.order else None
        n = self.order.index(here) + 1 if here is not None else 0
        self.position.setText(f"{n:,} of {len(self.order):,}" if n else "")

    def _show_play_state(self) -> None:
        playing = not self.paused
        self.play_btn.setIcon(theme.icon("pause" if playing else "play", "#ffffff", 18))
        self.play_btn.setToolTip("Pause (Space)" if playing else "Play (Space)")
        self.play_btn.setAccessibleName("Pause" if playing else "Play")

    def _say(self, text: str) -> None:
        self.note.setText(text)
        self.note.show()
        self._note_timer.start()
        self.show_bar()

    def _clear_note(self) -> None:
        self.note.hide()
        self._place_bar()

    # ---- opening and closing ---------------------------------------------------
    def open(self) -> None:
        screen = self.ctx.screen()
        self.setScreen(screen)
        self.setGeometry(screen.geometry())
        if config.background_mode():  # an agent is testing: nothing comes to the front
            self.showMinimized()
        else:
            self.showFullScreen()
            self.activateWindow()
        self.setFocus()
        QTimer.singleShot(0, self, self._begin)

    def _begin(self) -> None:
        if self._done:
            return
        self._begun = True
        self._sync_awake()
        self._arrange(self._start)
        if not self.order:
            self._halt(ONLY_VIDEOS if self.ids else NOTHING)
        else:
            self._go(self.at, 1, False)

    def shutdown(self) -> None:
        """Timers stopped, queued decodes dropped, the video's file let go of, the screen free to sleep again."""
        if self._done:
            return
        self._done = True
        for t in (self._time, self._skip, self._retry, self._watch, self._idle, self._note_timer, self._fade_timer):
            t.stop()
        self._pool.clear()
        self._leave_video()
        if self._player is not None:
            self._player.close()
            self._player = None
        self._sync_awake()

    def closeEvent(self, e):
        first = not self._done
        self.shutdown()
        super().closeEvent(e)
        if first:
            self.closed.emit()
            self.deleteLater()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == QEvent.WindowStateChange and self.isMinimized():
            self.set_aside()  # losing the focus to another monitor does not pause

    def hideEvent(self, e):
        if e.spontaneous():  # hidden with the main window it belongs to
            self.set_aside()
        super().hideEvent(e)

    def set_aside(self) -> None:
        """Minimized, by itself or with the main window: nobody is watching, so it pauses and holds no video file."""
        self.set_paused(True)
        self.release_video()

    def _sync_awake(self) -> None:
        on = self._begun and not (self._done or self.paused or self.stopped)
        if on != self._awake:
            self._awake = on
            keep_awake(on)

    # ---- the order -------------------------------------------------------------
    def _playable(self) -> list[int]:
        return list(self.ids) if self.videos_on else [i for i in self.ids if i not in self._videos]

    def _shuffled(self, first: int | None, items: list[int]) -> list[int]:
        rest = [i for i in items if i != first]
        random.shuffle(rest)
        return ([first] if first in items else []) + rest

    def _arrange(self, current: int | None) -> None:
        """Make the order anew, staying at ``current`` (or, when that is not played, the next one of the list)."""
        items = self._playable()
        self._next_order = None
        self._behind = 0
        self._ahead = None
        self._ready.clear()
        if not items:
            self.order, self.at = [], 0
            return
        if current not in items:
            start = self.ids.index(current) if current in self.ids else 0
            wanted = set(items)
            current = next(i for i in self.ids[start:] + self.ids[:start] if i in wanted)
        self.order = self._shuffled(current, items) if self.shuffle else items
        self.at = self.order.index(current)

    def _new_round(self) -> list[int]:
        """The next round of a shuffled show. It does not start with the photo that ended this one."""
        order = self._shuffled(None, self.order)
        if len(order) > 1 and order[0] == self.order[-1]:
            order.append(order.pop(0))
        return order

    def _advance(self, direction: int, by_hand: bool) -> None:
        if not self.order:
            return
        n = self.at + direction
        if n < 0:
            self._behind += 1
        elif n >= len(self.order):
            if self._behind:  # going forward again after stepping back over the start: the same round
                self._behind -= 1
            elif self.shuffle and not self._fails:  # (while items fail, one round must look at every one of them)
                self.order = self._next_order or self._new_round()
                self._next_order = None
        self._go(n % len(self.order), direction, by_hand)

    def step(self, direction: int) -> None:
        """Previous or next, asked for: the time starts again."""
        if not self.order:
            return
        self._fails = self._busy_skips = 0
        if self.stopped:
            self.stopped, self.message = False, ""
            self._sync_awake()
            self.update()
        self._advance(direction, True)

    def _time_up(self) -> None:
        if not self.paused:
            self._advance(1, False)

    # ---- loading ---------------------------------------------------------------
    def _side(self) -> int:
        size = self.screen().size() * self.screen().devicePixelRatio()
        return max(16, min(MAX_SIDE, max(size.width(), size.height())))

    def _photo(self, photo_id: int):
        """The Photo, None when it is not in the library any more, False when the library is busy."""
        try:
            return self.ctx.db.photo(photo_id)
        except sqlite3.Error:
            return False

    def _decode(self, ph) -> None:
        if ph.id in self._inflight:
            return
        self._inflight.add(ph.id)
        self._pool.start(_Load(self._sig, ph.id, ph.path, 0 if ph.is_video else self._side()))

    def _go(self, at: int, direction: int, by_hand: bool) -> None:
        self.at, self._dir, self._by_hand = at, direction, by_hand
        self._want = None
        for t in (self._time, self._skip, self._retry, self._watch):
            t.stop()
        self._leave_video()
        photo_id = self.order[at]
        ph = self._photo(photo_id)
        if ph is False:
            self._retry.start()
            return
        if ph is None:
            self._cannot_show()
            return
        self._want = photo_id
        if photo_id in self._ready:
            img = self._ready.pop(photo_id)
            self._arrived(photo_id, img is not None, img)
            return
        if by_hand:  # decodes still queued are for photos already stepped past
            self._pool.clear()
            self._inflight.clear()
        self._decode(ph)

    def _loaded(self, photo_id: int, ok: bool, img) -> None:
        if self._done:
            return
        self._inflight.discard(photo_id)
        if photo_id == self._want:
            self._arrived(photo_id, ok, img)
        elif photo_id == self._ahead:
            self._ready = {photo_id: img}

    def _arrived(self, photo_id: int, ok: bool, img) -> None:
        self._want = None
        if ok and photo_id in self._videos:
            self._start_video(photo_id)
        elif ok and img is not None:
            self._show(photo_id, img)
        else:
            self._cannot_show()

    def _show(self, photo_id: int, img: QImage) -> None:
        fade = (self._fade_ok and self.fade_ms > 0 and not self._by_hand and not self.paused and not self._pm.isNull()
                and photo_id != self.shown_id)
        self._set_picture(photo_id, QPixmap.fromImage(img), fade)
        if not self.paused:
            self._time.start(self.seconds * self.second_ms)
        self._prefetch()

    def _set_picture(self, photo_id: int, pm: QPixmap, fade: bool = False) -> None:
        self._old = self._scaled_picture() if fade else QPixmap()
        self._pm, self._scaled = pm, QPixmap()
        self.shown_id = photo_id
        self._fails = self._busy_skips = 0
        self.stopped, self.message = False, ""
        self._fading = fade
        if fade:
            self._fade_clock.start()
            self._fade_timer.start()
        else:
            self._fade_timer.stop()
        self._show_position()
        if self.bar.isVisible():
            self._place_bar()
        self._sync_awake()
        self.update()

    def _prefetch(self) -> None:
        """Decode the photo that comes next, so it is there when the time is up."""
        n = self.at + 1
        if n >= len(self.order) and self.shuffle and not self._behind:
            self._next_order = self._next_order or self._new_round()
            nxt = self._next_order[0]
        else:
            nxt = self.order[n % len(self.order)]
        self._ahead = None
        if nxt == self.shown_id or nxt in self._videos:
            return
        self._ahead = nxt
        if nxt not in self._ready:
            self._ready.clear()
            ph = self._photo(nxt)
            if ph:
                self._decode(ph)

    def _cannot_show(self) -> None:
        self._fails += 1
        if self._fails >= len(self.order):  # one whole round without a picture
            self._halt(NOTHING)
        else:
            self._skip.start()

    def _halt(self, message: str) -> None:
        for t in (self._time, self._skip, self._retry, self._watch, self._fade_timer):
            t.stop()
        self._leave_video()
        self._want = None
        self.stopped, self.message = True, message
        self._pm, self._scaled, self._old = QPixmap(), QPixmap(), QPixmap()
        self._fading = False
        self.shown_id = None
        self._show_position()
        self._sync_awake()
        self.show_bar()
        self.update()

    # ---- videos ----------------------------------------------------------------
    def _files_busy(self) -> bool:
        t = self.ctx.scanner.thread
        return self.ctx.scanner.running and t is not None and t.job in MOVING_JOBS

    def _get_player(self):
        if self._player is None and not self._player_problem:
            try:
                p = self.player_factory()
            except Exception:  # noqa: BLE001 - videos can't be played here: they are skipped
                self._player_problem = True
                return None
            p.frame.connect(self._frame)
            p.state_changed.connect(self._state)
            p.failed.connect(self._failed)
            self._player = p
        return self._player

    def _sound(self) -> None:
        s = config.settings()
        try:
            volume = int(s.value("video_volume", 100))
        except (TypeError, ValueError):
            volume = 100
        self._player.set_volume(max(0, min(100, volume)) / 100)
        self._player.set_muted(_flag(s.value("video_muted", "0")))

    def _wait_for_files(self) -> None:
        """A video while files are being moved. That is no failure: a photo of the list is shown meanwhile, and when
        there is none to show, the last picture stays and the video is tried again later."""
        self._busy_skips += 1
        if (self._fails + self._busy_skips < len(self.order)
                and any(i not in self._videos for i in self.order)):
            self._skip.start()
        else:
            self._fails = self._busy_skips = 0
            self._retry.start()

    def _start_video(self, photo_id: int) -> None:
        if self.isMinimized() or self.ctx.isMinimized():
            return  # off screen: playing on opens it
        if self._files_busy():
            self._wait_for_files()
            return
        ph = self._photo(photo_id)
        p = self._get_player() if ph else None
        if p is None:
            self._cannot_show()
            return
        self._video, self._video_shown, self._video_ended = photo_id, False, False
        self._video_no += 1
        size = self.screen().size() * self.screen().devicePixelRatio()
        p.set_target_size(size.width(), size.height())
        self._sound()
        self._watch.start()
        p.load(ph.path, self._video_no, 0)
        if not self.paused and self._video == photo_id:  # (load can already have said that it failed)
            p.play()

    def _leave_video(self) -> None:
        """Playback ends and the file is let go of (Windows would not move a file that is still open)."""
        self._video_no += 1  # nothing late of it counts any more
        self._video = None
        self._video_ended = False
        self._watch.stop()
        if self._player is not None:
            self._player.release()

    def release_video(self) -> None:
        """A copy or move of files is about to start: let go of a video and wait for the user."""
        if self._video is None and self._want not in self._videos:
            return
        self._want = None
        self.set_paused(True)
        self._leave_video()

    def _frame(self, no: int, img, ms: int) -> None:
        if no != self._video_no or self._video is None:
            return
        self._watch.stop()
        first = not self._video_shown
        self._video_shown = True
        if first:
            self._set_picture(self._video, QPixmap.fromImage(img))
            self._prefetch()
        else:
            self._pm, self._scaled = QPixmap.fromImage(img), QPixmap()
            self.update()

    def _state(self, no: int, state: str) -> None:
        if no != self._video_no or self._video is None or state != "ended":
            return
        self._fails = 0
        if self.paused:
            self._video_ended = True
        else:
            self._advance(1, False)

    def _failed(self, no: int, why: str) -> None:
        if no != self._video_no or self._video is None:
            return
        shown = self._video_shown
        self._leave_video()
        if not shown:
            self._cannot_show()
        elif not self.paused:  # it broke off: its last picture stays for a photo's time, so this never spins
            self._time.start(self.seconds * self.second_ms)

    def _video_silent(self) -> None:
        if self._video is not None and not self.paused:
            self._leave_video()
            self._cannot_show()

    def _toggle_mute(self) -> None:
        s = config.settings()
        muted = not _flag(s.value("video_muted", "0"))
        s.setValue("video_muted", "1" if muted else "0")
        if self._player is not None:
            self._player.set_muted(muted)
        self._say("Videos muted" if muted else "Videos with sound")

    # ---- what the user asks ------------------------------------------------------
    def toggle_pause(self) -> None:
        self.set_paused(not self.paused)

    def set_paused(self, paused: bool) -> None:
        if paused == self.paused or self._done:
            return
        self.paused = paused
        self._show_play_state()
        self._sync_awake()
        if paused:
            self._time.stop()
            if self._video is not None and self._player is not None:
                self._player.pause()
                self._watch.stop()
            self.show_bar()
            return
        self._idle.start(self.idle_ms)
        if not self._begun or self.stopped or self._want is not None or self._skip.isActive() \
                or self._retry.isActive():
            return
        if self._video is not None:
            if self._video_ended:
                self._advance(1, False)
            else:
                if not self._video_shown:
                    self._watch.start()
                self._player.play()
        elif self.order and self.order[self.at] in self._videos:
            self._go(self.at, 1, False)  # its file was let go of
        elif self.order:
            self._time.start(self.seconds * self.second_ms)

    def _seconds_changed(self, i: int) -> None:
        self.seconds = SECONDS[i]
        config.settings().setValue("slideshow/seconds", self.seconds)
        if self._time.isActive():
            self._time.start(self.seconds * self.second_ms)

    def _set_shuffle(self) -> None:
        self.shuffle = self.shuffle_btn.isChecked()
        config.settings().setValue("slideshow/shuffle", "1" if self.shuffle else "0")
        if self.order:
            self._arrange(self.order[self.at])
            self._show_position()
            if self.shown_id == self.order[self.at]:
                self._prefetch()

    def _set_videos(self) -> None:
        self.videos_on = self.videos_btn.isChecked()
        config.settings().setValue("slideshow/videos", "1" if self.videos_on else "0")
        if not self._begun:
            return
        current = self.order[self.at] if self.order else self._start
        self._arrange(current)
        self._fails = 0
        if not self.order:
            self._halt(ONLY_VIDEOS if self.ids else NOTHING)
            return
        self._show_position()
        if self.stopped or self.order[self.at] != current:
            self.stopped, self.message = False, ""
            self._sync_awake()
            self._go(self.at, 1, False)
            self.update()
        elif self.shown_id == current:
            self._prefetch()

    def toggle_favorite(self) -> None:
        if self.shown_id is None or not self._photo(self.shown_id):
            return
        on = self.ctx.toggle_favorites([self.shown_id], quiet=True)
        self._say("Added to favourites" if on else "Removed from favourites")

    # ---- keys and mouse ------------------------------------------------------------
    def _key(self, e) -> bool:
        """The keys that mean the same wherever the focus is. True: it was one of them."""
        k = e.key()
        if e.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
            return False
        if k in (Qt.Key_Escape, Qt.Key_F11):
            self.close()
        elif k in (Qt.Key_Left, Qt.Key_PageUp):
            self.show_bar()
            self.step(-1)
        elif k in (Qt.Key_Right, Qt.Key_PageDown):
            self.show_bar()
            self.step(1)
        elif k == Qt.Key_M:
            self._toggle_mute()
        elif k == Qt.Key_H:
            self.show_bar()
            if not e.isAutoRepeat():
                self.toggle_favorite()
        else:
            return False
        return True

    def keyPressEvent(self, e):
        if self._key(e):
            return
        self.show_bar()
        if e.key() == Qt.Key_Space:
            self.toggle_pause()
        else:
            super().keyPressEvent(e)

    def eventFilter(self, obj, e):
        # a control of the bar that has the focus keeps Space and Enter; the arrows stay the slideshow's
        if e.type() == QEvent.KeyPress:
            self._idle.start(self.idle_ms)
            if self._key(e):
                return True
        return super().eventFilter(obj, e)

    def focusNextPrevChild(self, next_: bool) -> bool:
        self.show_bar()  # Tab must find the controls
        return super().focusNextPrevChild(next_)

    def mouseMoveEvent(self, e):
        pos = e.globalPosition().toPoint()
        if pos != self._pointer:  # (Windows sends a move of its own when the pointer is hidden)
            self._pointer = pos
            self.show_bar()

    def mousePressEvent(self, e):
        # (the bar passes on the clicks between its controls: they are not clicks on the picture)
        on_bar = self.bar.isVisible() and self.bar.geometry().contains(e.position().toPoint())
        self._press = e.button() == Qt.LeftButton and not on_bar

    def mouseDoubleClickEvent(self, e):
        self._press = False  # the first click has paused or played already

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._press:
            self._press = False
            self.show_bar()
            self.toggle_pause()

    # ---- painting --------------------------------------------------------------------
    def resizeEvent(self, e):
        self._place_bar()
        super().resizeEvent(e)

    def _target(self, pm: QPixmap) -> QRectF:
        """Fitted to the window; a small picture at most twice its size, as in the viewer."""
        scale = min(self.width() / pm.width(), self.height() / pm.height(), 2.0)
        w, h = pm.width() * scale, pm.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _scaled_picture(self) -> QPixmap:
        """The picture at its size on screen, made once."""
        if self._pm.isNull():
            return QPixmap()
        dpr = self.devicePixelRatioF()
        size = (self._target(self._pm).size() * dpr).toSize()
        if self._scaled.size() != size:
            self._scaled = self._pm.scaled(size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            self._scaled.setDevicePixelRatio(dpr)
        return self._scaled

    def _fade_step(self) -> None:
        if self._fade_clock.elapsed() >= self.fade_ms:
            self._fading, self._old = False, QPixmap()
            self._fade_timer.stop()
        self.update()

    def _draw(self, p: QPainter, pm: QPixmap) -> None:
        size = pm.deviceIndependentSize()
        p.drawPixmap(int((self.width() - size.width()) / 2), int((self.height() - size.height()) / 2), pm)

    def paintEvent(self, e):
        clock = QElapsedTimer()
        clock.start()
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#000000"))
        pm = self._scaled_picture()
        if pm.isNull():
            p.setPen(QColor("#9aa0b0"))
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
            return
        if not self._fading:
            self._draw(p, pm)
            return
        t = min(1.0, self._fade_clock.elapsed() / max(1, self.fade_ms))
        p.setOpacity(1.0 - t)
        self._draw(p, self._old)
        p.setCompositionMode(QPainter.CompositionMode_Plus)  # the two add up to one: no dip to black between them
        p.setOpacity(t)
        self._draw(p, pm)
        p.end()
        if clock.elapsed() > SLOW_PAINT_MS:
            self._fade_ok = False
