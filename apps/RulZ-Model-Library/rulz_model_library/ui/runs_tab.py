"""Runs tab (0.9.0): the RulZ Trainer runs that made several files, with the files to keep ticked.

Each run lists its files in step order with the picture next to the file and the run's sample pictures. The epochs
left unticked go to Holding through the shared batch dialog (at least one stays ticked).

Pictures: `runs_view()` returns file paths. The page never gets a path it could ask for freely: `RunPictures` holds
the paths of the latest `runs_view()` answer, and `/run-picture` serves a path only when it is in that list and
is still a plain picture file of at most 32 MB.
"""

from __future__ import annotations

import copy
import logging
import os
import stat
import threading
from typing import Any
from urllib.parse import quote

from fastapi import Response
from nicegui import app, background_tasks, run, ui

from .. import previews
from .actions import BUSY_TEXT, ActionDialogs
from .common import Pages, fmt_date, fmt_size, in_slot, notify_error

log = logging.getLogger(__name__)

PICTURE_EXTS = ('.png', '.jpg', '.jpeg', '.webp')
PICTURE_MEDIA = ('image/png', 'image/jpeg', 'image/webp')
MAX_PICTURE = 32 * 1024 * 1024
RUNS_DRAWN = 20  # runs drawn at first, and added by each Show more: a run can have hundreds of files and pictures
TABULAR = 'font-variant-numeric: tabular-nums'


class RunPictures:
    """The pictures the Runs view may show: exactly the paths of the latest `runs_view()` answer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paths: dict[str, str] = {}

    @staticmethod
    def _norm(path: str) -> str:
        return os.path.normcase(os.path.normpath(path))

    def set_from_runs(self, runs: list[dict[str, Any]]) -> None:
        found: dict[str, str] = {}
        for r in runs:
            for f in r.get('files') or []:
                for p in [f.get('preview'), *(f.get('samples') or [])]:
                    if isinstance(p, str) and p:
                        found[self._norm(p)] = p
        with self._lock:
            self._paths = found  # replaces the old list: a picture of an older answer is no longer served

    def lookup(self, path: str) -> str | None:
        """The listed path for a path the browser asked for, or None when the answer did not list it."""
        if not isinstance(path, str) or not path:
            return None
        with self._lock:
            return self._paths.get(self._norm(path))

    def __len__(self) -> int:
        with self._lock:
            return len(self._paths)


RUN_PICTURES = RunPictures()


def picture_url(path: str) -> str:
    return f'/run-picture?path={quote(path, safe="")}'


def picture(path: str, classes: str) -> None:
    """A small picture. A plain <img>, not ui.image: Quasar's changes its classes a few times while it loads, and the
    page's Tailwind looks through the whole page after each of them (28 s for 480 pictures)."""
    img = ui.element('img').classes(f'{classes} rounded object-cover').props('loading=lazy decoding=async alt=""')
    img.props['src'] = picture_url(path)  # after loading=lazy, or the browser fetches it at once
    img.on('error', js_handler='(e) => { e.target.style.visibility = "hidden"; }')  # gone: an empty place


def picture_response(pictures: RunPictures, path: str) -> Response:
    """The listed picture, or a 404. The file is opened once and the bytes sent are the ones that were checked."""
    listed = pictures.lookup(path)
    if listed is None or not listed.lower().endswith(PICTURE_EXTS):
        return Response(status_code=404)
    try:
        # no link or junction anywhere in the chain: the real path is the listed one
        if os.path.normcase(os.path.normpath(os.path.realpath(listed))) != \
                os.path.normcase(os.path.normpath(os.path.abspath(listed))):
            return Response(status_code=404)
        before = os.lstat(listed)
        if not stat.S_ISREG(before.st_mode):
            return Response(status_code=404)
        with open(listed, 'rb') as f:
            st = os.fstat(f.fileno())
            # the open handle must be the file that was looked at (not swapped for a link or another file since)
            if (st.st_dev, st.st_ino, st.st_size) != (before.st_dev, before.st_ino, before.st_size):
                return Response(status_code=404)
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_PICTURE:
                return Response(status_code=404)
            data = f.read(MAX_PICTURE + 1)
    except (OSError, ValueError):
        return Response(status_code=404)
    media = previews.sniff(data[:64]) if len(data) <= MAX_PICTURE else None
    if media not in PICTURE_MEDIA:
        return Response(status_code=404)
    return Response(content=data, media_type=media, headers={'Cache-Control': 'private, max-age=300',
                                                             'X-Content-Type-Options': 'nosniff'})


def register_picture_route(pictures: RunPictures = RUN_PICTURES) -> None:
    """GET /run-picture?path=<path>: a picture the latest Runs view lists (see picture_response)."""

    @app.get('/run-picture')
    def run_picture(path: str = '') -> Response:
        return picture_response(pictures, path)


def elsewhere(f: dict[str, Any]) -> bool:
    """A copy outside the run folder linked only by its SHA-256 (how 'hash'): never moved unless ticked for it."""
    return f.get('how') == 'hash'


NO_RUN_FOLDER_FILE = 'No file of this run is in its run folder, so none can be kept'
LIKENESS_HELP = ("Likeness is the smoothed probe score of the Trainer's chart. Compare it only within one run. "
                 'Highest likeness marks the highest among the files listed for a run; no tick changes because of it.')


def likeness_text(score: dict[str, Any]) -> str:
    """One file's likeness score (batch.likeness_for) in words: no percent sign, the scale can differ per run."""
    combined, face, body = score.get('combined'), score.get('face'), score.get('body')
    person = f' of {score["person"]}' if score.get('person') else ''
    if combined is not None:
        text = f'Likeness{person} {combined:.1f}'
        parts = [f'{word} {value:.1f}' for word, value in (('face', face), ('body', body)) if value is not None]
        if parts:
            text += f' ({", ".join(parts)})'
    else:
        word, value = ('Face-only', face) if face is not None else ('Body-only', body)
        text = f'{word} likeness{person} {value:.1f}'
    if score.get('step') is not None:
        text += f' at step {score["step"]:,}'
    return text


def number_label(f: dict[str, Any], job: str = '') -> str:
    stem = str(f.get('name') or '').rsplit('.', 1)[0]
    if job and stem in (job, f'{job}_final'):  # the Trainer's last save
        return 'Final'
    if f.get('step') is not None:
        return f'Step {int(f["step"]):,}'
    if f.get('epoch') is not None:
        return f'Epoch {int(f["epoch"]):,}'
    return 'No number'


class RunsTab:
    """One card per run; a tick per file; Move the others to Holding."""

    def __init__(self, library: Any, actions: ActionDialogs) -> None:
        self.library = library
        self.actions = actions
        self.runs: list[dict[str, Any]] = []
        self.kept: dict[str, set[str]] = {}  # run id -> keys of the run-folder files that stay (ticked)
        self.extra: dict[str, set[str]] = {}  # run id -> copies found elsewhere the user ticked to move too
        self._known: dict[str, set[str]] = {}  # run id -> keys of its files when the ticks were last merged
        self.busy = False
        self._box: Any = None
        self._summary: Any = None
        self._buttons: dict[str, Any] = {}
        self._counts: dict[str, Any] = {}
        self._tips: dict[str, Any] = {}  # run id -> the tooltip of its button
        self._token = 0
        self._drawn = False
        self._pages = Pages(RUNS_DRAWN)
        self._reading = False
        self._again: bool | None = None  # asked again during a read (True: with force)

    def build(self) -> None:
        with ui.column().classes('w-full gap-3'):
            with ui.row().classes('w-full items-start gap-2 rz-banner info no-wrap'):
                ui.icon('info')
                ui.label('RulZ Trainer runs that saved several files. Tick the files to keep; the others go to '
                         'Holding, where each can be restored one at a time.').classes('text-sm')
            with ui.row().classes('w-full items-center justify-between gap-2'):
                self._summary = ui.label('').classes('text-xs rulz-muted')
                ui.button('Refresh', icon='refresh', on_click=lambda: self.refresh(True), color=None) \
                    .props('outline dense no-caps size=sm')
            self._box = ui.column().classes('w-full gap-3')

    def set_busy(self, busy: bool) -> None:
        if busy != self.busy:
            self.busy = busy
            for rid in self._buttons:
                self._update_run(rid)

    def refresh(self, force: bool = False) -> None:
        """Read the runs in the background (runs_view reads the index and the pictures), then draw them."""
        if self._box is None:
            return
        if self._reading:  # one read at a time: it looks into the run folders
            self._again = bool(self._again) or force
            return
        self._reading = True
        background_tasks.create(self._read(force), name='runs-refresh')

    async def _read(self, force: bool) -> None:
        try:
            while True:
                self._again = None
                await self.refresh_async(force)
                if self._again is None:
                    return
                force = self._again
        finally:
            self._reading = False

    async def refresh_async(self, force: bool = False) -> None:
        self._token += 1
        token = self._token
        try:
            runs = await run.io_bound(self.library.runs_view)
        except Exception as exc:
            with in_slot(self._box):
                notify_error(f'Could not read the runs: {exc}')
            return
        if token != self._token:
            return
        runs = list(runs or [])
        RUN_PICTURES.set_from_runs(runs)
        if not force and self._drawn and runs == self.runs:
            return
        self.runs = copy.deepcopy(runs)
        self._merge_ticks()
        self.render()

    def _merge_ticks(self) -> None:
        """Keep the ticks of files still there; a file that is new, or a run with nothing ticked, starts ticked."""
        merged: dict[str, set[str]] = {}
        extra: dict[str, set[str]] = {}
        for r in self.runs:
            keys = {f['key'] for f in r.get('files') or [] if not elsewhere(f)}
            old = self.kept.get(r['run_id'])
            known = self._known.get(r['run_id'], set())
            kept = ((old & keys) | (keys - known)) if old is not None else set(keys)
            merged[r['run_id']] = kept or set(keys)
            copies = {f['key'] for f in r.get('files') or [] if elsewhere(f)}
            extra[r['run_id']] = self.extra.get(r['run_id'], set()) & copies  # a tick to move one stays explicit
        self.kept = merged
        self.extra = extra
        self._known = {r['run_id']: {f['key'] for f in r.get('files') or []} for r in self.runs}

    # ---- drawing

    def render(self) -> None:
        if self._box is None:
            return
        n_files = sum(len(r.get('files') or []) for r in self.runs)
        if self._summary is not None:
            self._summary.set_text(f'{len(self.runs):,} run{"" if len(self.runs) == 1 else "s"} · '
                                   f'{n_files:,} file{"" if n_files == 1 else "s"}')
        self._drawn = True
        self._buttons, self._counts = {}, {}
        self._box.clear()
        with self._box:
            if not self.runs:
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2'):
                    ui.icon('model_training', size='lg').classes('rulz-muted')
                    ui.label('No run with several saved files.').classes('rz-title')
                    ui.label('A run shows here when at least two model files are linked to it. Linking comes from '
                             'the RulZ Trainer run history.').classes('text-xs rulz-muted')
                return
            if any(f.get('likeness') for r in self.runs for f in r.get('files') or []):
                ui.label(LIKENESS_HELP).classes('text-xs rulz-muted likeness-help')
            self._pages.draw(self.runs, self._render_run)

    def _render_run(self, r: dict[str, Any]) -> None:
        rid = r['run_id']
        files = r.get('files') or []
        with ui.card().classes('w-full rulz-card p-4 gap-2'):
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                with ui.row().classes('items-center gap-2 flex-wrap'):
                    ui.label(str(r.get('job') or rid)).classes('text-sm font-semibold')
                    if r.get('started'):
                        ui.label(fmt_date(r['started'])).classes('text-xs rulz-faint')
                    if r.get('trigger_word'):
                        ui.label(str(r['trigger_word'])).classes('rz-badge rz-muted rulz-mono')
                    if r.get('arch'):
                        ui.label(str(r['arch'])).classes('rz-badge rz-muted')
                ui.label(f'{len(files)} files').classes('text-xs rulz-muted').style(TABULAR)
            ui.separator()
            for f in files:
                self._render_file(rid, f, str(r.get('job') or ''))
            with ui.row().classes('w-full items-center justify-between gap-2 pt-1 flex-wrap'):
                self._counts[rid] = ui.label('').classes('text-xs rulz-muted').style(TABULAR)
                self._buttons[rid] = ui.button('Move the others to Holding', icon='inventory', color=None,
                                               on_click=lambda _=None, run_id=rid: self._move_others(run_id)) \
                    .props('outline dense no-caps')
                with self._buttons[rid]:
                    self._tips[rid] = ui.tooltip('')
        self._update_run(rid)

    def _render_file(self, rid: str, f: dict[str, Any], job: str = '') -> None:
        key = f['key']
        with ui.row().classes('w-full items-start gap-3 py-1 rz-file-row no-wrap'):
            if elsewhere(f):  # kept unless the user ticks it: "Move this copy too"
                cb = ui.checkbox('Move this copy too', value=key in self.extra.get(rid, set())) \
                    .props('dense').classes('copy-tick text-xs')
                cb.on_value_change(lambda e, run_id=rid, k=key: self._on_extra(run_id, k, bool(e.value)))
            else:
                cb = ui.checkbox(value=key in self.kept.get(rid, set())).props('dense').classes('epoch-tick')
                cb.props['aria-label'] = f"Keep {f.get('name')}"
                cb.on_value_change(lambda e, run_id=rid, k=key, box=cb: self._on_tick(run_id, k, bool(e.value), box))
            with ui.column().classes('gap-1 min-w-0 flex-1'):
                with ui.row().classes('items-center gap-2 flex-wrap'):
                    ui.label(number_label(f, job)).classes('text-sm font-semibold').style(TABULAR)
                    ui.label(str(f.get('name') or '')).classes('text-sm break-all')
                    found = f.get('found') or ('same file elsewhere' if elsewhere(f) else 'in the run folder')
                    ui.label(found.capitalize()).classes('rz-badge rz-muted found-badge')
                    if f.get('likeness_top'):
                        ui.label('Highest likeness').classes('rz-badge rz-ok likeness-top')
                score = f.get('likeness')
                if score:
                    ui.label(likeness_text(score)).classes('text-sm likeness-line') \
                        .style(f'{TABULAR}; overflow-wrap: anywhere')
                    if score.get('note'):
                        ui.label(score['note']).classes('text-xs rulz-muted likeness-note')
                if f.get('shared_folder'):
                    ui.label('This job folder holds several runs: the file was given to this run by its modified '
                             'time.').classes('text-xs rz-warn shared-note')
                with ui.row().classes('items-center gap-3 flex-wrap'):
                    ui.label(fmt_size(f.get('size'))).classes('text-xs rulz-mono rulz-muted').style(TABULAR)
                    if f.get('mtime'):
                        ui.label(fmt_date(f['mtime'])).classes('text-xs rulz-faint').style(TABULAR)
                ui.label(str(f.get('path') or '')).classes('text-xs rulz-mono rulz-muted break-all')
                samples = [p for p in f.get('samples') or [] if p]
                if samples:
                    with ui.row().classes('items-center gap-1 flex-wrap'):
                        for p in samples:
                            picture(p, 'w-12 h-12 sample-pic')
            if f.get('preview'):
                picture(f['preview'], 'w-20 h-20 preview-pic')

    def _on_extra(self, rid: str, key: str, value: bool) -> None:
        extra = self.extra.setdefault(rid, set())
        if value:
            extra.add(key)
        else:
            extra.discard(key)
        self._update_run(rid)

    def _kept_now(self, rid: str) -> set[str]:
        """The run-folder files of this run that stay (ticked). Move the others needs at least one: the button and
        _move_others both use this, so a run with only copies elsewhere can never move every copy."""
        run_files = next((r.get('files') or [] for r in self.runs if r['run_id'] == rid), [])
        return self.kept.get(rid, set()) & {f['key'] for f in run_files if not elsewhere(f)}

    def _to_move(self, rid: str) -> list[dict[str, Any]]:
        """The files Move the others sends: run-folder files not ticked, and copies elsewhere ticked to move."""
        run_files = next((r.get('files') or [] for r in self.runs if r['run_id'] == rid), [])
        kept, extra = self.kept.get(rid, set()), self.extra.get(rid, set())
        return [f for f in run_files if (f['key'] in extra if elsewhere(f) else f['key'] not in kept)]

    def _on_tick(self, rid: str, key: str, value: bool, box: Any) -> None:
        kept = self.kept.setdefault(rid, set())
        if value:
            kept.add(key)
        elif key in kept and len(kept) <= 1:
            box.set_value(True)  # at least one file stays
            ui.notify('At least one file stays ticked.', type='warning')
            return
        else:
            kept.discard(key)
        self._update_run(rid)

    def _update_run(self, rid: str) -> None:
        run_files = next((r.get('files') or [] for r in self.runs if r['run_id'] == rid), [])
        others = self._to_move(rid)
        keeps_one = bool(self._kept_now(rid))
        label = self._counts.get(rid)
        if label is not None:
            freed = sum(int(f.get('size') or 0) for f in others)
            label.set_text(f'{len(run_files) - len(others):,} kept · {len(others):,} to Holding · '
                           f'{fmt_size(freed)} to free' if keeps_one else NO_RUN_FOLDER_FILE + '.')
        btn = self._buttons.get(rid)
        if btn is not None:
            if others and keeps_one and not self.busy:
                btn.enable()
            else:
                btn.disable()
            why = BUSY_TEXT if self.busy else ('' if keeps_one else NO_RUN_FOLDER_FILE + '.')
            self._tips[rid].set_text(why)  # one tooltip, changed: Element.tooltip() would add another each time
            self._tips[rid].set_visibility(bool(why))

    def _move_others(self, rid: str) -> None:
        if not self._kept_now(rid):  # the same rule as the button: at least one run-folder file stays
            notify_error(NO_RUN_FOLDER_FILE + '.')
            return
        keys = [f['key'] for f in self._to_move(rid)]
        if not keys:
            return
        self.actions.open_batch(
            keys, None, title='Move the other files to Holding',
            intro=[f'Run {next((r.get("job") for r in self.runs if r["run_id"] == rid), rid)}: the ticked files stay '
                   'where they are.'])
