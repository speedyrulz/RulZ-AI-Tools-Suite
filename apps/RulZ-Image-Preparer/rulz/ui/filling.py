"""The grid's thumbnails of pictures with Remove strokes: each needs its picture at full size and maybe the model, which
takes seconds, so they are filled one after the other on a thread of their own. Until then, and when it can't be done,
the card shows the original's thumbnail and says so (cards.py). Pictures without such strokes never come here."""
from __future__ import annotations

import threading

from PySide6.QtCore import QObject, QRunnable, QThreadPool

from .. import remove
from ..ai_jpeg import Cancelled
from ..remove import RemoveEdit
from .workers import ImageItem, load_filled, make_emitter, without_traceback


class _ThumbFill(QRunnable):
    """Emits ((item, strokes), None or the exception); the thumbnail is on the item by then."""

    def __init__(self, item: ImageItem, edit: RemoveEdit, emitter, stop: threading.Event):
        super().__init__()
        self.item, self.edit, self.emitter, self.stop = item, edit, emitter, stop

    def run(self):
        item, edit, emitter, stop = self.item, self.edit, self.emitter, self.stop
        self.item = self.emitter = None  # as in RenderThumb: PySide6 may never free this job

        def cancel() -> bool:
            return stop.is_set() or item.removed

        result = None
        try:
            if cancel():
                raise Cancelled()
            load_filled(item, edit, cancel)
        except Exception as e:  # noqa: BLE001 - said on the card
            result = without_traceback(e)
        emitter.done.emit((item, edit), result)


class ThumbFills(QObject):
    """One per window, which calls it. While the editor or Auto crop is open it rests: only one picture is filled at a
    time, and that is to be the one the user looks at there. What they fill comes to the thumbnail as well. It rests
    during a save too."""

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self._waiting: dict[int, ImageItem] = {}  # id(item) -> item, in the order they were wanted
        self._running = False
        self._stop = threading.Event()
        self._used = False  # something was filled since the model was let go last
        self._closed = False
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._emitter = make_emitter(self)
        self._emitter.done.connect(self._done)

    def want(self, it: ImageItem) -> None:
        """This card is on screen or near it: have its thumbnail filled if it isn't yet."""
        if it.fill_pending() and not it.fill_problem() and it.thumb is not None and not it.absent:
            self._waiting.setdefault(id(it), it)
            self.go()

    def go(self) -> None:
        """Start the next one, if none runs. The last one lets the model go."""
        if self._running or self._closed or self._resting():
            return
        near = self.win._near_items() if self._waiting else None
        while self._waiting:
            it = self._waiting.pop(next(iter(self._waiting)))
            # One far from the view is wanted again when it comes near
            if it.removed or it.absent or not it.fill_pending() or it.fill_problem() \
                    or near is not None and id(it) not in near:
                continue
            self._running = self._used = True
            self._stop.clear()
            self._pool.start(_ThumbFill(it, it.remove_edit(), self._emitter, self._stop))
            return
        if self._used:
            self._used = False
            remove.release()

    def rest(self) -> None:
        """The editor or Auto crop opens, or a save starts: stop after the run of the model that is going on. Call go()
        afterwards."""
        self._used = True  # they may load the model too
        self._stop.set()

    def try_again(self, all_: bool = False) -> None:
        """Forget why pictures weren't filled, where that can be over by now (the brush is set up, there is memory
        again). all_: whatever the reason, after a save, which has filled them as well."""
        changed = False
        for it in self.win.items:
            if it.unfilled is not None and (all_ or it.unfilled[2] and remove.ready()):
                it.unfilled = None
                changed = True
        if changed:
            self.win._near_changed()  # which wants those near the view
            self.win.grid.viewport().update()

    def clear(self) -> None:
        self._waiting.clear()
        self._stop.set()

    def stop(self) -> None:
        self._closed = True
        self.clear()
        self._pool.clear()
        self._pool.waitForDone()  # its emitter goes away with the window

    def _resting(self) -> bool:
        return self.win.editing() or self.win._crop_screen is not None or self.win._saver is not None

    def _done(self, ident, result) -> None:
        it, edit = ident
        self._running = False
        if self._closed:
            return
        if not it.removed:
            if result is None:
                self.win._queue_render([it])
            elif isinstance(result, Cancelled):
                self.want(it)  # it had to rest: again afterwards, unless the user stopped it in the editor
            else:
                it.not_filled(edit, result)
            self.win._refresh_card(it)
        self.go()
