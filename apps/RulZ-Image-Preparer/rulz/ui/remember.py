"""The main window's memory: the list from last time comes back, and what changes in it is written down (rulz/session.py
has the file). Also what follows from that: pictures whose files aren't there now, a second window, and pictures that
another RulZ app sends while the old list is still showing."""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QMessageBox

from .. import config, session
from .filecheck import FileChecks
from .receive import plural
from .workers import CHANGED, CHECKING, MISSING, ImageItem

WRITE_AFTER_MS = 1000  # after the last change
WRITE_WITHIN_MS = 5000  # while changes go on
RESULTS_MS = 40  # what the file checks find is shown at most this often
LOOK_AGAIN_MS = 2000  # missing pictures are looked for at most this often
CLOSE_WAIT = 10.0  # seconds closing waits for the list to be written, in all

SECOND_WINDOW = ("Another RulZ Image Preparer window is open and keeps the list. This one starts empty and is not "
                 "remembered.")
NOT_WRITTEN = "Your list could not be saved just now. It is tried again at the next change."
TIPS = {
    MISSING: "The file isn't there now. Its settings are kept. It is looked for again when you come back to this "
             "window.",
    CHANGED: "The file changed since you last had it here. Check its painted areas and its crop box. Opening it "
             "removes this mark.",
}


def edited_text(n: int) -> str:
    """Said before pictures are taken off the list: how many of them have work in them."""
    return ("1 picture has painted areas, a crop box or its own values. These are lost." if n == 1 else
            f"{n} pictures have painted areas, crop boxes or their own values. These are lost.")


def dropped_text(n: int) -> str:
    """Said when crop boxes set by hand no longer fit their pictures."""
    return ("The size of 1 picture changed, so its crop box was removed." if n == 1 else
            f"The size of {n} pictures changed, so their crop boxes were removed.")


def loaded_message(got: session.Loaded) -> str:
    """What to tell the user about the remembered list; "" when all is well."""
    if got.status == session.NEWER:
        return ("The remembered list is from a newer version of this app. It is left as it is: this window starts "
                "empty and is not remembered.")
    if got.status == session.UNREADABLE:
        return ("The remembered list can't be read right now. It is left as it is: this window starts empty and is not "
                "remembered.")
    if got.status == session.DAMAGED:
        if got.writable:
            return ("The remembered list was damaged, so this window starts empty. The damaged file is kept as "
                    f"{got.kept_as}.")
        return ("The remembered list is damaged and could not be put aside. It is left as it is: this window starts "
                "empty and is not remembered.")
    lost = []
    if got.left_out:
        lost.append(f"{plural(got.left_out, 'picture')} could not be brought back")
    if got.parts_lost:
        lost.append(f"{plural(got.parts_lost, 'picture')} came back without some of "
                    f"{'its' if got.parts_lost == 1 else 'their'} settings")
    if not lost:
        return ""
    text = f"The remembered list was partly damaged: {' and '.join(lost)}. "
    if got.writable:
        return text + f"The damaged file is kept as {got.kept_as}."
    return text + "It could not be copied, so it is left as it is, and changes in this window are not remembered."


class Remember(QObject):
    """One per window, which calls it. It has no parent: the thread that writes may outlive the window."""

    _wrote = Signal(object)  # an exception, or None; from the writing thread

    def __init__(self, window):
        super().__init__()
        self.win = window
        self.second = False  # another window kept the list when this one started
        # The list from last time is showing and the user has done nothing with it yet in this run
        self.untouched = False
        self._writer: session.Writer | None = None  # None: nothing is written in this run
        self._lock: session.Lock | None = None
        self._dirty = False
        self._dirty_since = 0.0
        self._told_failure = False
        self._dropped, self._dropped_said = 0, ""  # crop boxes that went, and what was said about them last
        self._write_timer = QTimer(self, singleShot=True, timeout=self._write)
        self._wrote.connect(self._on_written)
        self._checks = FileChecks()
        self._results_timer = QTimer(self, singleShot=True, interval=RESULTS_MS, timeout=self._take_results)
        self._checks.ready.connect(self._results_timer.start)
        self._looked_at = float("-inf")
        self._look_timer = QTimer(self, singleShot=True, timeout=self.look_again)
        self._closed = False

    # ---- starting --------------------------------------------------------------------------------------------
    def open(self) -> None:
        """Bring the list from last time back, and remember this one from now on. Whatever fails, the app starts."""
        if self._lock is not None or not config.session_enabled():
            return
        try:
            folder = config.data_path()
            folder.mkdir(parents=True, exist_ok=True)
            self._lock = session.Lock(folder / session.LOCK_NAME)
            self._lock.take()
        except session.Taken:
            self.second = True
            self._say(SECOND_WINDOW)
            return
        except Exception:  # noqa: BLE001 - no folder, no permission, a drive that knows no locks
            self._say("The folder for the remembered list can't be used, so your list is not remembered this time.")
            return
        got = session.load(folder / session.FILE_NAME)
        try:
            self._restore(got.entries)
        except Exception:  # noqa: BLE001 - never met; what is in the file then stays as it is
            self._say("The remembered list could not be brought back. It is left as it is, and changes in this window "
                      "are not remembered.")
            return
        if got.writable:
            self._writer = session.Writer(folder / session.FILE_NAME, self._written)
            if got.left_out or got.parts_lost:
                self.changed()  # or the next start would find the same damage, and keep another copy
        text = loaded_message(got)
        if text:
            self._say(text)

    def _say(self, text: str) -> None:
        self.win.statusBar().showMessage(text, 30000)

    def _restore(self, entries: list[session.Entry]) -> None:
        """All of them at once, in their order, and nothing asked of any disk: the checks do that."""
        items = [ImageItem(Path(e.path), custom=dict(e.custom), shadow=e.shadow, remove=e.remove, box=e.box,
                           key=e.key, stamp=e.stamp, state=CHECKING) for e in entries]
        items = [it for it in items if self.win.add_item(it)]
        if items:
            self.untouched = True
            self.win.list_changed()
            self.look(items)

    # ---- writing ---------------------------------------------------------------------------------------------
    def changed(self) -> None:
        """Something to remember has changed: write it soon."""
        if self._writer is None:
            return
        now = time.monotonic()
        if not self._dirty:
            self._dirty, self._dirty_since = True, now
        left = WRITE_WITHIN_MS - (now - self._dirty_since) * 1000
        self._write_timer.start(int(max(0, min(WRITE_AFTER_MS, left))))

    def acted(self) -> None:
        """The user has done something with the list, so it is theirs again: no question when pictures are sent."""
        self.untouched = False

    def _entries(self, waiting=()) -> list[session.Entry]:
        """The list as it is now; `waiting`: paths that were still to be added to it."""
        entries = [session.Entry(session.full_path(it.path), it.key or session.plain_key(it.path),
                                 it.stamp or it.read_stamp, tuple(it.custom.items()), it.shadow, it.box, it.remove)
                   for it in self.win.items]
        if waiting:
            seen = {e.key for e in entries} | {session.plain_key(e.path) for e in entries}
            for path in waiting:
                key = session.plain_key(path)  # no disk asked; a repeat under another name is found by the checks
                if key not in seen:
                    seen.add(key)
                    entries.append(session.Entry(session.full_path(path), key))
        return entries

    def _write(self, waiting=()) -> None:
        if self._writer is None:
            return
        self._write_timer.stop()
        self._dirty = False
        self._writer.put(self._entries(waiting))

    def _written(self, error: Exception | None) -> None:  # on the writing thread
        try:
            self._wrote.emit(error)
        except RuntimeError:  # the C++ side is gone
            pass

    def _on_written(self, error) -> None:
        if self._closed:
            return
        if error is None:
            self._told_failure = False
        elif not self._told_failure:  # once, not at every change while the drive is full
            self._told_failure = True
            self._say(NOT_WRITTEN)

    # ---- closing ---------------------------------------------------------------------------------------------
    def closing(self, waiting) -> None:
        """The window starts to close, which can take long (a save still finishing its picture): write what there is
        now, with the pictures that were waiting to be added."""
        self._closed = True
        self._checks.stop()
        self._look_timer.stop()
        self._results_timer.stop()
        if self._writer is not None and (self._dirty or waiting or self._writer.unsaved):
            self._write(waiting)

    def close(self, waiting, more) -> None:
        """The last write, waited for. `more`: pictures found waiting since closing() was called with `waiting`."""
        writer = self._writer
        if writer is not None:
            if more:
                self._write([*waiting, *more])
            self._writer = None
        # Still not done after that long: the disk hangs. The lock is kept then, until the program ends: a list that
        # still lands must not land on another window's.
        if (writer is None or writer.wait(CLOSE_WAIT)) and self._lock is not None:
            self._lock.release()

    # ---- are the files there? --------------------------------------------------------------------------------
    def look(self, items) -> None:
        """Look for these pictures' files in the background."""
        self._checks.look([(it.key, str(it.path)) for it in items])

    def look_again(self) -> None:
        """The window came to the front: a drive may be back. Not more often than every two seconds."""
        gone = [it for it in self.win.items if it.absent]
        if self._closed or not gone:
            return
        left = LOOK_AGAIN_MS - (time.monotonic() - self._looked_at) * 1000
        if left > 0:
            if not self._look_timer.isActive():
                self._look_timer.start(int(left) + 1)
            return
        self._looked_at = time.monotonic()
        self.look(gone)

    def forget_checks(self) -> None:
        self._checks.forget()

    def _take_results(self) -> None:
        results = self._checks.take()
        if self._closed:
            return
        there, repeats, moved = [], [], False
        for key, stamp, real in results:
            it = self.win.item_of(key)
            if it is None or not it.absent:
                continue  # taken off the list meanwhile, or found already
            if stamp is None:
                if it.state != MISSING:
                    self.set_state(it, MISSING)
                    moved = True
                continue
            if real is not None:
                if self.win.item_of(real) is None:
                    self.win.set_key(it, real)
                    self.changed()
                elif not it.edited:
                    repeats.append(it)  # the same file, reached another way, is in the list already
                    continue
            self.set_state(it, CHANGED if it.stamp is not None and it.stamp != stamp else "")
            there.append(it)
        if repeats:
            self.win.drop_items(repeats)
            self.changed()
        if there:
            self.win.load_thumbs(there)
        if there or repeats or moved:
            self.win.list_changed()

    def set_state(self, it: ImageItem, state: str) -> None:
        it.state = state
        tip = TIPS.get(state)
        self.win.set_tip(it, f"{it.path}\n\n{tip}" if tip else str(it.path))

    def stamp_learnt(self, it: ImageItem) -> None:
        """A picture's thumbnail was read: note its file's stamp if it had none."""
        if it.stamp is None and it.read_stamp is not None and not it.removed:
            it.stamp = it.read_stamp
            self.changed()

    def box_dropped(self) -> None:
        """A picture's crop box went (ImageItem.drop_misfit). Many can in one start: they are counted while the message
        shows, and another message that is showing (the list was damaged) stays before it."""
        self.changed()
        showing = self.win.statusBar().currentMessage()
        going_on = bool(self._dropped_said) and showing.endswith(self._dropped_said)
        before = showing[:-len(self._dropped_said)].rstrip() if going_on else showing
        self._dropped = self._dropped + 1 if going_on else 1
        self._dropped_said = dropped_text(self._dropped)
        self._say(f"{before}  {self._dropped_said}" if before else self._dropped_said)

    def looked(self, it: ImageItem) -> None:
        """The picture has loaded in the editor: the file as it is now has been seen, and what is painted from here on
        is painted on it. One marked Changed loses its mark."""
        if it.read_stamp is None or it.removed or it.read_stamp == it.stamp and it.state != CHANGED:
            return
        it.stamp = it.read_stamp
        if it.state == CHANGED:
            self.set_state(it, "")
            self.win.list_changed()
        self.changed()

    # ---- other windows, other apps ----------------------------------------------------------------------------
    def may_receive(self) -> bool:
        """Whether this window takes in what other apps send: not while the window that keeps the list is open. Asked at
        every look in the inbox."""
        return not self.second or self._lock is None or not self._lock.taken_elsewhere()

    def must_ask(self, arrived) -> bool:
        """Whether to ask what to do with the old list before these are added. Not for what an app sends that an agent
        is testing, and not when there is nothing to add."""
        return (self.untouched and bool(self.win.items)
                and any(inc.paths and not inc.problem and not inc.background for inc in arrived))

    def ask_start_fresh(self, arrived) -> bool:
        """The question. True: the old list goes, and only what was sent is shown."""
        self.untouched = False  # answered, whatever the answer
        sent = [inc for inc in arrived if inc.paths and not inc.problem]
        names = list(dict.fromkeys(inc.who for inc in sent))
        who = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
        n, old = sum(len(inc.paths) for inc in sent), len(self.win.items)
        text = f"{who} sent {plural(n, 'picture')}. Your list still has {plural(old, 'picture')} from last time."
        edited = sum(1 for it in self.win.items if it.edited)
        if edited:
            has = ("has painted areas, a crop box or its own values" if edited == 1 else
                   "have painted areas, crop boxes or their own values")
            text += f"\n\n{edited} of them {has}. Starting fresh loses these."
        box = QMessageBox(QMessageBox.Question, "Pictures from another app", text, parent=self.win)
        add = box.addButton("Add to the list", QMessageBox.AcceptRole)
        fresh = box.addButton("Start fresh with these", QMessageBox.DestructiveRole)
        box.setDefaultButton(add)
        box.setEscapeButton(add)
        box.exec()
        clicked = box.clickedButton()
        box.deleteLater()
        return clicked is fresh
