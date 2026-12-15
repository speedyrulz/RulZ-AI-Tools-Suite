"""Receiving from Send to (docs/send-to-contract.md): what other RulZ apps hand over is taken at once on a worker
thread (also while a save runs or a dialog is open: taking late would make the launcher open a second window),
listed there, and added to the window on the GUI thread when nothing is in the way."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, QRunnable, Signal

from .. import imageio, rulz_sendto

APP_ID = "image-preparer"
ADD_CHUNK = 500  # pictures added to the window per turn of its event loop: a big folder never freezes it


@dataclass
class Incoming:
    """One hand-over, ready to show: the pictures to add (already listed), or why there is nothing to add."""
    who: str  # the sender's name
    paths: list[Path] = field(default_factory=list)
    unopenable: dict[str, int] = field(default_factory=dict)  # file type -> how many this app cannot open
    missing: int = 0  # listed pictures that were gone when the hand-over was read
    problem: str | None = None  # a sentence for the user when the hand-over cannot be used
    folder: bool = False  # a folder was handed over, so "no pictures" means an empty folder


class _Emitter(QObject):
    arrived = Signal(object)  # [Incoming], possibly empty


def make_emitter(parent: QObject | None = None) -> _Emitter:
    return _Emitter(parent)


def incoming_from(arrival: rulz_sendto.Arrival, list_folder: Callable[[Path], list[Path]]) -> Incoming:
    """A taken hand-over as something to show. `list_folder` lists the pictures in a folder and its subfolders."""
    who = rulz_sendto.display_name(arrival.sender)
    request = arrival.request
    if request is None:
        return Incoming(who, problem=arrival.problem or f"{who} sent something that cannot be used.")
    if request.kind == "folder":
        return Incoming(who, sorted(list_folder(Path(request.paths[0]))), {}, arrival.missing, None, True)
    paths: list[Path] = []
    unopenable: dict[str, int] = {}
    for text in request.paths:
        if imageio.is_image(text):
            paths.append(Path(text))
        else:  # heic, avif, gif, jxl: in the contract's list, but not something this app decodes
            ext = Path(text).suffix.lower()
            unopenable[ext] = unopenable.get(ext, 0) + 1
    return Incoming(who, paths, unopenable, arrival.missing)


class ReceiveJob(QRunnable):
    """Looks in the inbox once: takes what is there, lists folders, and emits the result (always, even when empty)."""

    def __init__(self, emitter: _Emitter, list_folder: Callable[[Path], list[Path]]):
        super().__init__()
        self.emitter, self.list_folder = emitter, list_folder

    def run(self):
        out: list[Incoming] = []
        try:
            for arrival in rulz_sendto.poll(APP_ID):
                try:
                    out.append(incoming_from(arrival, self.list_folder))
                except Exception:  # noqa: BLE001 - one bad hand-over never hides the others
                    out.append(Incoming(rulz_sendto.display_name(arrival.sender),
                                        problem=f"{rulz_sendto.display_name(arrival.sender)} sent something that cannot be used."))
        except Exception:  # noqa: BLE001
            pass
        self.emitter.arrived.emit(out)


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def message(inc: Incoming, added: int) -> str:
    """The sentence for the status bar once a hand-over's pictures have been added."""
    if inc.folder and not inc.paths:
        text = f"There were no pictures in the folder {inc.who} sent"
    elif added:
        text = f"Added {plural(added, 'picture')} from {inc.who}"
    else:
        text = f"No new pictures from {inc.who}"
    notes = []
    already = len(inc.paths) - added
    if already > 0:
        notes.append(f"{already} already in the list")
    opened_not = sum(inc.unopenable.values())
    if opened_not:
        notes.append(f"{opened_not} could not be opened here: {', '.join(sorted(inc.unopenable))} not supported")
    if inc.missing:
        notes.append(f"{inc.missing} not found")
    return text + (f" ({'; '.join(notes)})" if notes else "")
