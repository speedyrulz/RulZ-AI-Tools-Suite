"""What "Each match separately" adds to Auto crop when it saves: the names of the numbered files, the questions about
the ones that are there already, the thread that writes them and the text at the end."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QMessageBox

from .. import ai_jpeg, batch, imageio, remove
from ..crop import CropSettings
from ..handbox import HandBox
from ..matches import _base, all_leftovers, number_names
from .receive import plural
from .saving import confirm_replace
from .workers import _TAKES_NAME, ImageItem, path_key, source_keys

TITLE = "Auto crop"
NAMED = 5  # files of an earlier run that are named in the question


# ---- names ---------------------------------------------------------------------------------------------------
@dataclass
class Names:
    paths: list[list[Path]]  # for each picture its files, number 1 first
    captioned: int = 0  # files that would be replaced and have a caption beside them
    leftovers: list[str] = field(default_factory=list)  # files that may be from an earlier run, which this one doesn't replace


def plan_names(wanted: list[tuple[ImageItem, int]], out_dir: Path, others=(), file_types: str = batch.KEEP, as_png=(),
               ) -> Names:
    """Names for the files of each (picture, how many) in out_dir, by the rules of output_paths(): never over a picture
    in the list (`others`, also one whose file isn't there now) or its caption, and no name without extension beside
    another picture or a video that has it. A file of the very same name is replaced: a second run into the same folder
    does that to the first one's.

    A caption without its picture takes its name too: a new crop must not get it by accident. One beside a picture that
    is replaced stays; how many there are is told, as it describes the crop from before."""
    folders: dict = {}
    sources, _ = source_keys([it for it, _ in wanted], others, folders)
    here = os.path.dirname(path_key(out_dir / "x", folders))
    own = {os.path.splitext(os.path.basename(k))[0].lower() for k in sources if os.path.dirname(k) == here}
    there: dict[str, set[str]] = {}
    texts, names = set(), []
    try:
        with os.scandir(out_dir) as entries:
            for e in entries:
                stem, ext = os.path.splitext(e.name.lower())
                if ext not in _TAKES_NAME and ext != ".txt" or e.is_dir():
                    continue
                names.append(e.name)
                if ext == ".txt":
                    texts.add(stem)
                    continue
                there.setdefault(stem, set()).add(e.name.lower())
                if e.is_symlink() and path_key(out_dir / e.name, folders) in sources:
                    own.add(stem)  # writing through it would replace a picture in the list
    except OSError:  # not there (yet): nothing in it
        pass

    plan = [(it.path.stem, ".png" if it in as_png else batch.output_ext(it.path.suffix, file_types), count)
            for it, count in wanted]
    made = number_names(plan, own | (texts - set(there)), there)
    counts: dict[str, int] = {}
    for (stem, _, count), files in zip(plan, made):
        # the base the names were made with; for a picture that gets none now, the one an earlier run began with
        base = (os.path.splitext(files[0])[0][:-2] if files else stem).lower()
        counts[base] = max(count, counts.get(base, 0))
        # The names have moved on, as one of the first ones is in use: an earlier run can have made the others
        n = 0
        while (earlier := _base(stem, n).lower()) != base and earlier not in counts:
            counts[earlier] = 0
            n += 1
    new = {name.lower() for files in made for name in files}
    old = [n for n in names if n.lower() not in new and os.path.splitext(n)[0].lower() not in own]
    captioned = 0
    for name in new:
        stem = os.path.splitext(name)[0]
        captioned += stem in texts and name in there.get(stem, ())
    return Names([[out_dir / name for name in files] for files in made], captioned, all_leftovers(old, counts))


def confirm_names(parent, names: Names) -> bool:
    """Ask before files are replaced, and when some may be from an earlier run. False: don't save."""
    note = ""
    if names.captioned:
        note = ("1 of the crops there has a caption. It stays as it is, and may not fit the new crop."
                if names.captioned == 1 else
                f"{names.captioned} of the crops there have captions. These stay as they are, and may not fit the new "
                "crops.")
    if not confirm_replace(parent, [p for files in names.paths for p in files], batch.Captions(), note):
        return False
    if not names.leftovers:
        return True
    n = len(names.leftovers)
    them = "it" if n == 1 else "them"
    listed = "\n".join(f"• {name}" for name in names.leftovers[:NAMED])
    if n > NAMED:
        listed += f"\n…and {n - NAMED} more"
    text = (f"{plural(n, 'file')} in that folder may be from an earlier run. The new crops don't replace {them}:\n"
            f"{listed}\n\nNothing is done to {them}. If you don't want {them} among the new crops, delete {them} "
            f"yourself.\n\nGo on?")
    return QMessageBox.question(parent, "Files from an earlier run?", text) == QMessageBox.Yes


# ---- writing -------------------------------------------------------------------------------------------------
@dataclass
class EachJob:
    item: ImageItem
    targets: list  # [(file, box)] in the picture's pixels
    size: tuple[int, int]  # (height, width) of the picture the boxes were made on
    cleanup: dict | None = None
    box: HandBox | None = None  # the picture's own box set by hand: then it is the only target
    as_png: bool = False


class CropEach(QThread):
    """Writes the crops of each picture. Everything was searched and named before."""

    finished_all = Signal(int, int, list)  # files written, pictures they are from, [(name, error)]

    def __init__(self, jobs: list[EachJob], crop: CropSettings, mode: str):
        super().__init__()
        self.jobs, self.crop, self.mode = jobs, crop, mode
        self._cancel = False
        self.release_after = False  # as in FindAll. SAM isn't used here
        self.at = 0, jobs[0].item.path.name if jobs else ""  # what it is at: index, file name
        self.files = 0  # written so far; also read by a screen that closes
        self.misfits: list[EachJob] = []  # those of pictures that have another size now

    @property
    def stopped(self) -> bool:
        return self._cancel

    def cancel(self):
        self._cancel = True

    def _written(self, _dst):
        self.files += 1

    def run(self):
        pictures, errors = 0, []
        stop = lambda: self._cancel  # noqa: E731
        imageio.sweep_parts(dst for job in self.jobs for dst, _ in job.targets)  # what a save killed mid-way left
        for i, job in enumerate(self.jobs):
            if self._cancel:
                break
            it, before = job.item, self.files
            self.at = i, it.path.name
            args = self.mode, job.cleanup, it.shadow_edit()
            try:
                if job.box is not None:  # as with the other Matches choices, but for the name
                    dst = job.targets[0][0]
                    batch.crop_one(imageio.read(it.path), it.path.name, dst, batch.FindSettings(""), self.crop, *args,
                                   cancel=stop, as_png=job.as_png, box=job.box, removed=it.remove_edit())
                    self._written(dst)
                else:
                    batch.crop_each(imageio.read(it.path), it.path.name, job.targets, *args, stop, self._written,
                                    job.as_png, job.size, it.remove_edit())
            except ai_jpeg.Cancelled:  # not a problem to list; the files before it stay
                pass
            except Exception as e:  # noqa: BLE001
                errors.append((it.path.name, batch.problem_text(e)))
                if isinstance(e, batch.BoxMisfit):
                    self.misfits.append(job)
            pictures += self.files > before
        if self.release_after:
            ai_jpeg.release()
            remove.release()
        self.finished_all.emit(self.files, pictures, errors)


def closing_text(files: int, pictures: int, out_dir: Path, stopped: bool = False) -> str:
    text = (f"Saved {plural(files, 'crop')} from {plural(pictures, 'picture')} to\n{out_dir}" if files else
            "No crop was saved.")
    return f"Stopped. {text}" if stopped else text


def nothing_text(nothing: list[tuple[str, str]]) -> str:
    """The pictures that gave no crop, with the reason for each."""
    if not nothing:
        return ""
    return (f"\n\nNo crop from {plural(len(nothing), 'picture')}:\n"
            + "\n".join(f"• {name}: {why}" for name, why in nothing[:10])
            + (f"\n…and {len(nothing) - 10} more" if len(nothing) > 10 else ""))
