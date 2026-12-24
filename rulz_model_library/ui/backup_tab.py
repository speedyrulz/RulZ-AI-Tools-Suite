"""Backup (0.16.0): checked copies of chosen model files in a folder on another drive.

The top says which folder is used and whether its drive is there. Below, one row per file content with a tick; "Back up
ticked" shows the Library's plan and starts only after the user confirms. A row with a backup has "Copy back" and
"Check". Every Library call that can block (a sleeping drive, 20,000 files) runs off the UI loop, one read at a time.
Names and paths can come from the backup drive: they are shown as plain text only.

The list is read when the view is opened, on "Look again", and when `view_version()` or `missing_version()` changed.
"""

from __future__ import annotations

import ntpath
import posixpath
import time
from collections.abc import Callable
from typing import Any

from nicegui import background_tasks, run, ui

from .actions import BUSY_TEXT, ActionDialogs, PlanDialog
from .batch_dialog import CHANGED_TEXT, POLL_SECONDS, BatchDialog, stopped_by_user
from .common import fmt_date, fmt_size, in_slot, notify_error, page_slot

OP = 'backup-batch'
PAGE_SIZE = 100  # rows drawn at first, and added by each Show more
LEFTOVERS_SHOWN = 50
TABULAR = 'font-variant-numeric: tabular-nums'
SLOW_READ = 0.2  # a read that took longer is not repeated by itself for READ_SPACING times as long
READ_SPACING = 5
READ_WAIT_MAX = 15.0
_UNREAD = object()

USABLE = ('connected', 'read_only')
SHOWN_REASONS = ('trained', 'favourite', 'not_on_civitai')

# state of the backup folder -> (badge words, badge tone, icon)
FOLDER_STATES: dict[str, tuple[str, str, str]] = {
    'connected': ('Connected', 'rz-ok', 'check_circle'),
    'not_connected': ('Not connected', 'rz-warn', 'usb_off'),
    'other_drive': ('Wrong folder', 'rz-warn', 'warning_amber'),
    'copied_drive': ('Copy of the folder', 'rz-warn', 'content_copy'),
    'needs_marker': ('Needs your yes', 'rz-warn', 'help_outline'),
    'read_only': ('Cannot be written to', 'rz-warn', 'lock'),
}

# status of a file -> (badge words, badge tone, icon)
STATUS: dict[str, tuple[str, str, str]] = {
    'none': ('Not backed up', 'rz-muted', 'radio_button_unchecked'),
    'backed_up': ('Backed up', 'rz-ok', 'check_circle'),
    'unconfirmed': ('Not confirmed', 'rz-warn', 'warning_amber'),
    'unchecked': ('Not checked', 'rz-warn', 'help_outline'),
    'missing': ('Missing', 'rz-danger', 'error_outline'),
    'changed': ('Changed', 'rz-danger', 'error_outline'),
    'error': ('Could not be read', 'rz-warn', 'warning_amber'),
}

WHY_LISTED = {'trained': 'You trained it', 'favourite': 'Favourite', 'not_on_civitai': 'Not on Civitai',
              'not_looked_up': 'Not looked up on Civitai', 'other': 'Other'}

PHASE_WORDS = {'copy': 'copying', 'verify': 'reading back', 'hash': 'reading', 'confirming': 'confirming',
               'waiting for the hash queue': 'waiting for hashing to pause'}

OFF_TEXT = ('Choose a folder on another drive, for example a USB drive. The app makes a folder called '
            'RulZ-Model-Backup in it. Your own files are only read, never changed.')
TURN_OFF_TEXT = ('The app forgets this folder. Nothing on the drive is deleted. Your backups stay there, and you can '
                 'choose the folder again at any time.')
LEFTOVER_TEXT = ('These copies were never finished. The app does not delete them. You can delete them yourself in '
                 'File Explorer.')
UNCACHED_TEXT = ('This drive could not be read back directly, so Windows may have compared the copy from memory. '
                 'Unplug the drive, plug it in and run Check: that reads the drive itself.')
NOT_IN_LIBRARY = 'Not in your library any more.'
FACTS = (
    'Your originals stay where they are. They are only read.',
    'A backup on another partition of the same physical disk does not protect you if that disk fails.',
    'WSL\'s own disk is a file on a Windows drive. A backup on that drive does not protect WSL files.',
    'Use "Safely remove" in Windows before you unplug the drive.',
    'You cannot rescan or start another file action while the backup runs.',
)
CANCEL_TEXT = ('Cancel stops the copy, also in the middle of a file. The unfinished copy is removed when the drive '
               'is still connected, and finished backups stay. While the drive is still writing, stopping can '
               'take a moment.')


def _plural(n: int, one: str) -> str:
    return f'{n:,} {one}{"" if n == 1 else "s"}'


def status_of(item: dict[str, Any]) -> tuple[str, str, str]:
    return STATUS.get(str(item.get('status') or 'none'), STATUS['error'])


def why_listed(item: dict[str, Any]) -> str:
    reason = str(item.get('reason') or 'other')
    if reason == 'other' and str(item.get('status') or 'none') != 'none':
        words = 'Has a backup'
    else:
        words = WHY_LISTED.get(reason, 'Other')
    if item.get('favourite') and reason != 'favourite':
        words += ', favourite'
    return words


def in_default_view(item: dict[str, Any]) -> bool:
    return item.get('reason') in SHOWN_REASONS or bool(item.get('favourite')) \
        or str(item.get('status') or 'none') != 'none'


def can_tick(item: dict[str, Any]) -> bool:
    return bool(item.get('sha256')) and not item.get('why_not') and bool(item.get('in_library')) \
        and item.get('status') != 'backed_up'


def original_place(roots: list[Any], side: str, path: str) -> tuple[str, str] | None:
    """(source id, sub-folder) of the folder a file was in, when a source still holds that place; None when not."""
    if not path or side not in ('win', 'wsl'):
        return None
    mod = ntpath if side == 'win' else posixpath
    sep = '\\' if side == 'win' else '/'
    fold = str.lower if side == 'win' else str
    folder = mod.dirname(path.replace('/', sep) if side == 'win' else path).rstrip(sep)
    best: tuple[int, str, str] | None = None
    for root in roots:
        if root.side != side:
            continue
        top = (root.path.replace('/', sep) if side == 'win' else root.path).rstrip(sep)
        if fold(folder) == fold(top) or fold(folder).startswith(fold(top) + sep):
            rest = folder[len(top):].strip(sep).replace('\\', '/')
            if best is None or len(top) > best[0]:
                best = (len(top), root.id, rest)
    return (best[1], best[2]) if best else None


def _badge(word: str, tone: str, icon: str, classes: str = '') -> None:
    with ui.row().classes(f'items-center gap-1 rz-badge {tone} no-wrap {classes}'):
        ui.icon(icon).classes('text-sm')
        ui.label(word)


def _banner(kind: str, icon: str, classes: str = '') -> Any:
    row = ui.row().classes(f'w-full items-start gap-2 rz-banner {kind} no-wrap {classes}')
    with row:
        ui.icon(icon)
        return ui.column().classes('gap-1 min-w-0 flex-1')


# ------------------------------------------------------------------ the backup dialog

class BackupDialog(BatchDialog):
    """Plan, confirm, progress and result of one backup, in the batch dialog's frame."""

    def __init__(self, library: Any, shas: list[str], actions: ActionDialogs, on_done: Any = None) -> None:
        super().__init__(library, [], None, title='Back up to another drive', on_done=on_done)
        self.shas = list(shas)
        self.actions = actions
        self.cached: list[str] = []  # names whose copy could not be read back directly

    @property
    def included(self) -> list[dict[str, Any]]:  # type: ignore[override]
        return [i for i in self.plan.get('items') or [] if i.get('included')]

    def _plan_with_keepers(self, keys: list[str], keep: dict[str, str] | None,
                           include: list[str]) -> tuple[dict[str, Any], dict[str, str]]:
        return self.library.backup_plan(list(self.shas)), {}

    def _render_footer(self) -> None:
        self.footer.clear()
        self.move_btn = None
        with self.footer:
            if self.stage == 'result':
                ui.button('Close', on_click=self.dialog.close, color=None) \
                    .props('unelevated dense no-caps color=primary')
            elif self.stage == 'running':
                ui.button('Cancel', icon='close', on_click=self._cancel_batch, color=None) \
                    .props('outline dense no-caps').tooltip('Stops the copy. Finished backups stay.')
            else:
                ui.button('Cancel', on_click=self.dialog.close, color=None).props('flat dense no-caps')
                self.move_btn = ui.button('Back up', icon='save', on_click=self._start, color=None) \
                    .props('unelevated dense no-caps color=primary')
                self.move_btn.disable()

    def _render_plan(self) -> None:
        if self.notice:
            with _banner('warn', 'warning_amber'):
                ui.label(self.notice).classes('text-sm')
        if self.refusal:
            with _banner('err', 'block', 'plan-refusal'):
                ui.label(self.refusal).classes('text-sm break-words')
            return
        if not self.plan:
            return
        items = list(self.plan.get('items') or [])
        included = self.included
        refused = [i for i in items if not i.get('included')]
        ui.label(f'{_plural(len(included), "file")} to back up · {fmt_size(self.plan.get("total_bytes") or 0)}') \
            .classes('text-sm font-semibold plan-total').style(TABULAR)
        ui.label(f'{fmt_size(self.plan.get("free") or 0)} free on the backup drive') \
            .classes('text-xs rulz-muted plan-free').style(TABULAR)
        for w in self.plan.get('warnings') or []:
            with _banner('warn', 'warning_amber', 'plan-warning'):
                ui.label(str(w)).classes('text-sm')
        if included:
            with ui.column().classes('w-full rz-box p-2 gap-0 max-h-64 overflow-auto no-wrap'):
                for item in included:
                    self._render_item(item)
        if refused:
            with ui.column().classes('w-full gap-1 rz-banner info max-h-48 overflow-auto no-wrap'):
                ui.label(f'Not backed up ({len(refused)})').classes('text-sm font-semibold')
                for item in refused:
                    with ui.column().classes('w-full gap-0 refused-item'):
                        ui.label(str(item.get('name') or item.get('sha256') or '')) \
                            .classes('text-xs font-medium break-all')
                        ui.label(str(item.get('refusal') or '')).classes('text-xs rz-warn break-words')
        if not included and not self.pending:
            ui.label('Nothing is left to back up.').classes('text-sm rulz-muted')
        with ui.column().classes('w-full gap-1 rz-box p-3 plan-facts'):
            for fact in FACTS:
                ui.label(fact).classes('text-xs')

    def _render_item(self, item: dict[str, Any]) -> None:
        with ui.column().classes('w-full gap-0 py-1 rz-file-row plan-item'):
            with ui.row().classes('w-full items-start justify-between gap-2 no-wrap'):
                ui.label(str(item.get('name') or '')).classes('text-sm font-medium break-all min-w-0')
                ui.label(fmt_size(item.get('size'))).classes('text-xs rulz-mono rulz-muted no-wrap').style(TABULAR)
            ui.label(str(item.get('path') or '')).classes('text-xs rulz-mono rulz-muted break-all')
            ui.label('to ' + str(item.get('target') or '')).classes('text-xs rulz-mono break-all plan-target')
            side = [ntpath.basename(str(f.get('path') or '')) for f in item.get('files') or [] if not f.get('model')]
            if side:
                ui.label('Backed up with it: ' + ', '.join(side)).classes('text-xs rulz-muted break-all plan-side')
            for w in item.get('warnings') or []:
                with ui.row().classes('w-full items-start gap-2 no-wrap'):
                    ui.icon('warning_amber').classes('rz-warn text-base')
                    ui.label(str(w)).classes('text-xs rz-warn break-words min-w-0')

    def _render_running(self) -> None:
        self._progress_label = ui.label('Backing up').classes('text-sm font-medium break-all')
        self._progress_sub = ui.label('').classes('text-xs rulz-mono rulz-muted').style(TABULAR)
        self._progress_bar = ui.linear_progress(value=0.0, show_value=False).props('rounded size=6px')
        ui.label(CANCEL_TEXT).classes('text-xs rulz-muted running-cancel')
        ui.label('Do not unplug the drive. You cannot rescan or start another file action until this is '
                 'done. You can close this window: the backup goes on.').classes('text-xs rulz-muted')

    def _render_result(self) -> None:
        last = self.last
        ok = bool(last.get('ok'))
        done = [r for r in last.get('done') or [] if isinstance(r, dict)]
        not_done = [r for r in last.get('not_done') or [] if isinstance(r, dict)]
        refused = [r for r in last.get('refused') or [] if isinstance(r, dict)]
        message = str(last.get('message') or '') or ('Done.' if ok else 'The backup stopped.')
        with ui.row().classes('w-full items-start gap-2 no-wrap'):
            if stopped_by_user(last):  # a Cancel (or the app closing) is not an error
                ui.icon('info').classes('rulz-muted result-icon-stopped')
                with ui.column().classes('gap-0 min-w-0'):
                    ui.label('Stopped').classes('text-sm font-semibold')
                    ui.label(message).classes('text-sm break-words')
            else:
                ui.icon('check_circle' if ok else 'error_outline').classes('rz-ok' if ok else 'rz-err')
                ui.label(message).classes('text-sm break-words min-w-0')
        if last.get('code') == 'backup-mismatch':
            self._render_recheck(not_done)
        if self.cached:
            with _banner('warn', 'warning_amber', 'result-uncached'):
                ui.label(UNCACHED_TEXT).classes('text-sm')
                for name in self.cached[:10]:
                    ui.label(name).classes('text-xs break-all')
        self._result_list(f'Backed up ({len(done)})', done, 'No file was backed up.',
                          lambda r: ' '.join(filter(None, [
                              'It was there already: read and recorded.' if r.get('adopted') else '',
                              str(r.get('note') or ''), f'to {r.get("to")}' if r.get('to') else ''])))
        if not_done:
            self._result_list(f'Not backed up ({len(not_done)})', not_done, '', lambda r: str(r.get('why') or ''))
        if refused:
            self._result_list(f'Refused in the plan ({len(refused)})', refused, '', lambda r: str(r.get('why') or ''))
        if done:
            ui.label('Use "Safely remove" in Windows before you unplug the drive.').classes('text-xs rulz-muted')

    def _result_list(self, title: str, rows: list[dict[str, Any]], empty: str, extra: Callable[[dict], str]) -> None:
        ui.label(title).classes('text-xs font-semibold rulz-muted')
        with ui.column().classes('w-full rz-box p-2 gap-0 max-h-48 overflow-auto no-wrap'):
            for r in rows:
                self._file_line(str(r.get('name') or ''), str(r.get('path') or ''), None, extra(r))
            if not rows:
                ui.label(empty).classes('text-xs rulz-muted')

    def _render_recheck(self, not_done: list[dict[str, Any]]) -> None:
        failed = next((r for r in not_done if not str(r.get('why') or '').startswith('Not started')), None)
        key = self.actions.backup_keys.get(str((failed or {}).get('sha256') or ''))
        if key:
            ui.button('Re-check the original', icon='fact_check', color=None,
                      on_click=lambda _=None, k=key: self._recheck(k)).props('outline dense no-caps')

    def _recheck(self, key: str) -> None:
        try:
            self.library.verify_again(key)
        except ValueError as exc:
            notify_error(str(exc))
            return
        except Exception as exc:
            notify_error(f'Could not start the re-check: {exc}')
            return
        ui.notify('Re-checking the original.', type='info')

    # ---- running

    async def _start(self) -> None:
        if self._starting or self.pending or self.closed or self.stage != 'plan' or not self.included:
            return
        self._starting = True
        self._set_move_enabled()
        fingerprint = self.plan.get('fingerprint')
        try:
            before = self.library.action_status() or {}
            self._base_time = (before.get('last') or {}).get('time') if isinstance(before.get('last'), dict) else None
            self.actions.backup_keys = {str(i.get('sha256')): str(i.get('key') or '') for i in self.included}
            await run.io_bound(self.library.backup_run, list(self.shas), fingerprint)
        except ValueError as exc:
            self._starting = False
            if self.closed:
                return
            if getattr(exc, 'code', '') == 'changed':  # PlanChanged: show the new plan, the user confirms again
                self.notice = CHANGED_TEXT
                await self.replan()
            else:
                notify_error(str(exc))
                self._set_move_enabled()
            return
        except Exception as exc:
            self._starting = False
            with in_slot(self.page):  # the dialog may be closed, and deleted, by now
                notify_error(f'Could not start the backup: {exc}')
            if not self.closed:
                self.refusal = 'Something went wrong, so this list cannot be used. Close this window and open it again.'
                self._render()
            return
        self._starting = False
        self.actions._started()
        if self.closed:  # Cancel was pressed while the plan was made again
            try:
                self.library.cancel_action()
            except Exception as exc:
                with in_slot(self.page):
                    notify_error(f'Could not cancel: {exc}')
            return
        self.stage = 'running'
        self._render()
        with self.dialog:
            self.timer = ui.timer(POLL_SECONDS, self._poll)
        self._poll()

    def _poll(self) -> None:
        if self.closed:
            return
        try:
            st = self.library.action_status() or {}
        except Exception:
            return
        if st.get('running'):
            if self.stage == 'running' and self._progress_label is not None and st.get('op') == OP:
                n, count = int(st.get('batch_done') or 0), int(st.get('batch_total') or 0)
                done, total = int(st.get('done') or 0), int(st.get('total') or 0)
                name = str(st.get('name') or '')
                self._progress_label.set_text(f'Backing up {name}'.strip())
                parts = []
                if count:
                    parts.append(f'File {min(n + 1, count):,} of {count:,}')
                phase = str(st.get('phase') or '')
                if phase:
                    parts.append(PHASE_WORDS.get(phase, phase))
                if total:
                    parts.append(f'{fmt_size(min(done, total))} of {fmt_size(total)}')
                self._progress_sub.set_text(' · '.join(parts))
                if total > 0:
                    self._progress_bar.props(remove='indeterminate')
                    self._progress_bar.set_value(min(max(done / total, 0.0), 1.0))
                else:
                    self._progress_bar.props('indeterminate')
            return
        last = st.get('last') if isinstance(st.get('last'), dict) else None
        if last and last.get('op') == OP and last.get('time') != self._base_time:
            self.last = dict(last)
            self.stage = 'result'
            if self.timer is not None:
                self.timer.deactivate()
            self._render()
            if self.last.get('done'):
                background_tasks.create(self._look_for_cached(), name='backup-result')
            if self.on_done is not None:
                self.on_done()

    async def _look_for_cached(self) -> None:
        """Which of the new backups were not read back from the disk itself: said in the result."""
        shas = {r.get('sha256') for r in self.last.get('done') or [] if isinstance(r, dict)}
        try:
            data = await run.io_bound(self.library.backup_list)
        except Exception:
            return  # the list on the page says it too
        self.cached = [str(i.get('name') or '') for i in (data or {}).get('items') or []
                       if i.get('sha256') in shas and i.get('status') == 'backed_up' and not i.get('uncached')]
        if self.cached and not self.closed:
            self._render()

    def _cancel_batch(self) -> None:
        try:
            self.library.cancel_action()
        except Exception as exc:
            notify_error(f'Could not cancel: {exc}')
            return
        ui.notify('Cancelling. Finished backups stay.', type='info')


# ------------------------------------------------------------------ copy back

class CopyBackDialog(PlanDialog):
    """The usual plan dialog, with words of its own: a copy back never moves anything to Holding."""

    def render(self, plan: dict[str, Any]) -> None:
        super().render(dict(plan, cross=False))
        if plan.get('ok') and not plan.get('refusal'):
            with self.plan_box:
                ui.label('The file is copied and compared with its SHA-256. The backup stays. Nothing is overwritten. '
                         'Afterwards, rescan to see the file in the Library.').classes('text-xs rulz-muted copy-note')


def open_copy_back_dialog(actions: ActionDialogs, item: dict[str, Any]) -> CopyBackDialog | None:
    """item: a row of backup_list() ('origin' and 'backup_name' say where the backup came from; the file in the library
    may be elsewhere by now), and 'directory' (the folder a workflow names) for when that place is not known."""
    library = actions.library
    sha = str(item.get('sha256') or '')
    roots = [r for r in (library.roots() or []) if r.enabled and r.kind != 'hf_cache']
    if not roots:
        notify_error('No source is turned on to copy the file into.')
        return None
    options = {r.id: f'{r.label} ({"WSL" if r.side == "wsl" else "Windows"})' for r in roots}
    name = str(item.get('backup_name') or item.get('name') or '')
    stem, ext = posixpath.splitext(name)
    origin = item.get('origin') or {}
    path = str(origin.get('path') or '')
    home = original_place(roots, str(origin.get('side') or ''), path)
    if home is not None:
        start, folder, note = home[0], home[1], 'The folder it was in is chosen.'
    else:
        start = next((r.id for r in roots if r.kind == 'comfyui'), roots[0].id)
        folder = str(item.get('directory') or '')
        note = 'The folder it was in is not in your sources any more. Choose where to put it.' if path else \
            'Choose where to put it.'
    fields: dict[str, Any] = {}

    def values() -> dict[str, str]:
        new = (fields['name'].value or '').strip()
        return {'root_id': fields['root'].value or '', 'folder': (fields['folder'].value or '').strip(),
                'new_name': new + ext if new else ''}

    def planner(root_id: str, folder: str, new_name: str) -> dict:
        return library.copy_back_plan(sha, root_id, folder, new_name)

    async def confirm(inputs: dict, plan: dict) -> None:
        await run.io_bound(library.copy_back, sha, inputs['root_id'], inputs['folder'], inputs['new_name'],
                           plan.get('fingerprint'))
        actions.last_root_id = inputs['root_id']
        actions.last_backup_sha = sha
        actions.last_key = ''

    pd = CopyBackDialog('Copy back from the backup', 'Copy back', planner, confirm, snapshot=values,
                        intro=[name, note], on_done=actions._started)

    def inputs() -> None:
        fields['root'] = ui.select(options=options, value=start, label='Copy into',
                                   on_change=lambda _=None: pd.schedule()) \
            .props('dense outlined options-dense').classes('w-full')
        fields['folder'] = ui.input(label='Sub-folder (optional)', placeholder='loras/styles', value=folder,
                                    on_change=lambda _=None: pd.schedule()) \
            .props('dense outlined').classes('w-full rulz-mono')
        box = ui.input(label='New name (optional)', placeholder=stem, on_change=lambda _=None: pd.schedule()) \
            .props('dense outlined stack-label').classes('w-full rulz-mono')
        if ext:
            with box.add_slot('append'):
                ui.label(ext).classes('text-sm rulz-mono rulz-muted')
        fields['name'] = box

    actions._open(pd, inputs)
    return pd


# ------------------------------------------------------------------ the tab

class BackupTab:
    """The backup folder and the files to back up, shared by both looks."""

    def __init__(self, library: Any, actions: ActionDialogs) -> None:
        self.library = library
        self.actions = actions
        self.lazy = False  # True (the page): nothing is read before the view is opened
        self.busy = False
        self.folder: dict[str, Any] | None = None  # the last answer of backup_look()
        self.data: dict[str, Any] | None = None  # the last answer of backup_list()
        self.show_all = False
        self.limit = PAGE_SIZE
        self.choice: dict[str, bool] = {}  # sha256 -> the tick the user set (kept across redraws)
        self.editing = False  # "Change folder" is open
        self.typed = ''  # what is in the folder field
        self.error = ''  # why the folder could not be chosen
        self.working = False  # a folder action runs: its buttons are off
        self._seen: Any = _UNREAD  # the versions when the last read started
        self._not_before = 0.0
        self._reading = False
        self._again = False
        self._client: Any = None
        self._top: Any = None
        self._list: Any = None
        self._switch: Any = None
        self._summary: Any = None
        self._why_off: Any = None
        self._back_btn: Any = None
        self._idle_btns: list[Any] = []  # on only while nothing runs and nothing is being changed
        self._top_btns: list[Any] = []
        self._top_sig: Any = None
        self._list_sig: Any = None

    # ---- building

    def build(self) -> None:
        self._client = ui.context.client
        with ui.column().classes('w-full gap-3'):
            self._top = ui.column().classes('w-full gap-3')
            self._list = ui.column().classes('w-full gap-3')
        if not self.lazy:
            self.refresh(True)

    def set_busy(self, busy: bool) -> None:
        if busy != self.busy:
            self.busy = busy
            self._update_buttons()

    # ---- reading

    def _version(self) -> tuple:
        out = []
        for name in ('view_version', 'missing_version'):
            get = getattr(self.library, name, None)
            try:
                out.append(get() if callable(get) else None)
            except Exception:
                out.append(None)
        return tuple(out)

    def refresh(self, force: bool = False) -> None:
        """Read again in the background. force (the view was opened, Look again, an action of this page): always.
        Otherwise (the page's poll) only when something changed, and not while a scan or a file action runs."""
        if self._top is None:
            return
        if self._reading:
            self._again = self._again or force
            return
        if not force and self._seen is not _UNREAD and (
                self.busy or time.monotonic() < self._not_before or self._version() == self._seen):
            return
        self._reading = True
        self._seen = self._version()
        if self.folder is None:
            self._draw_looking()
        background_tasks.create(self._read(), name='backup-refresh')

    def _left(self) -> bool:
        return bool(getattr(self._client, 'is_deleted', False)) or self._top.is_deleted

    def _fetch(self) -> tuple[dict[str, Any], dict[str, Any] | None]:
        folder = dict(self.library.backup_look() or {})
        data = None if folder.get('state') == 'off' else dict(self.library.backup_list() or {})
        return folder, data

    async def _read(self) -> None:
        try:
            while True:
                self._again = False
                started = time.monotonic()
                try:
                    folder, data = await run.io_bound(self._fetch)
                except Exception as exc:
                    if self._left():
                        return
                    self._failed(f'Could not read the backup: {exc}')
                else:
                    if self._left():
                        return
                    took = time.monotonic() - started
                    self._not_before = time.monotonic() + min(READ_SPACING * took, READ_WAIT_MAX) \
                        if took > SLOW_READ else 0.0
                    self.folder, self.data = folder, data
                    self.render()
                if not self._again:
                    return
                self._seen = self._version()
        finally:
            self._reading = False

    def _draw_looking(self) -> None:
        self._top_sig = None
        self._top.clear()
        with self._top:
            with ui.row().classes('items-center gap-2 no-wrap'):
                ui.spinner(size='sm')
                ui.label('Looking at the backup folder...').classes('text-sm rulz-muted')

    def _failed(self, message: str) -> None:
        with in_slot(self._top):
            notify_error(message)
        if self.folder is not None:
            return  # the last answer stays on screen
        self._top.clear()
        with self._top:
            with _banner('err', 'block', 'backup-failed'):
                ui.label(message).classes('text-sm break-words')
            ui.button('Look again', icon='refresh', on_click=lambda _=None: self.refresh(True), color=None) \
                .props('outline dense no-caps')

    # ---- drawing

    def render(self) -> None:
        if self._top is None or self.folder is None:
            return
        self._render_top()
        self._render_list()
        self._update_buttons()

    def _state(self) -> str:
        return str((self.folder or {}).get('state') or 'off')

    def _store(self) -> dict[str, Any]:
        return (self.folder or {}).get('store') or {}

    def _render_top(self) -> None:
        f = self.folder or {}
        free = (fmt_size(f.get('free')), fmt_size(f.get('total'))) if f.get('total') is not None else None
        sig = (self._state(), f.get('path'), f.get('message'), free, repr(f.get('leftovers')), repr(f.get('store')),
               self.editing, self.error)
        if sig == self._top_sig:
            return
        self._top_sig = sig
        self._top_btns = []
        self._top.clear()
        with self._top:
            if self._state() == 'off':
                self._render_off()
            else:
                self._render_folder(free)
            self._render_leftovers()
            self._render_store()

    def _button(self, text: str, icon: str, on_click: Callable[..., Any], props: str = 'outline dense no-caps') -> Any:
        btn = ui.button(text, icon=icon, on_click=on_click, color=None).props(props)
        self._top_btns.append(btn)
        return btn

    def _path_row(self, primary: bool) -> None:
        with ui.row().classes('w-full items-center gap-2'):
            box = ui.input(label='Folder on another drive', value=self.typed, placeholder='E:\\Backups') \
                .props('dense outlined stack-label').classes('flex-1 min-w-[220px] rulz-mono backup-path')
            box.on_value_change(lambda e: setattr(self, 'typed', str(e.value or '')))
            box.on('keydown.enter', lambda _=None: self._set_folder())
            self._button('Use this folder', 'folder', self._set_folder,
                         'unelevated dense no-caps color=primary' if primary else 'outline dense no-caps')
            if not primary:
                self._button('Cancel', 'close', self._stop_editing, 'flat dense no-caps')
        if self.error:
            with _banner('err', 'block', 'backup-folder-error'):
                ui.label(self.error).classes('text-sm break-words')

    def _render_off(self) -> None:
        with ui.card().classes('w-full rulz-card p-5 gap-3 backup-off'):
            with ui.row().classes('items-center gap-2 no-wrap'):
                ui.icon('save', size='md').classes('rulz-muted')
                ui.label('No backup folder yet').classes('rz-title')
            ui.label(OFF_TEXT).classes('text-sm')
            self._path_row(primary=True)

    def _render_folder(self, free: tuple[str, str] | None) -> None:
        f = self.folder or {}
        state = self._state()
        word, tone, icon = FOLDER_STATES.get(state, ('Unknown', 'rz-warn', 'help_outline'))
        with ui.card().classes('w-full rulz-card p-4 gap-2 backup-folder'):
            with ui.row().classes('items-center gap-2 flex-wrap'):
                ui.label('Backup folder').classes('rz-title')
                _badge(word, tone, icon, 'backup-state')
            ui.label(str(f.get('path') or '')).classes('text-xs rulz-mono break-all backup-where')
            if free:
                ui.label(f'{free[0]} free of {free[1]}').classes('text-xs rulz-muted backup-free').style(TABULAR)
            if state != 'connected':
                ui.label(str(f.get('message') or '')).classes('text-sm backup-message')
            with ui.row().classes('items-center gap-2 flex-wrap pt-1'):
                if state == 'needs_marker':
                    self._button('Yes, this is my backup folder', 'check', lambda _=None: self._use(False))
                elif state == 'copied_drive':
                    self._button('Give this drive its own identity', 'fingerprint', lambda _=None: self._use(True))
                if state in USABLE:
                    self._button('Check the backups', 'fact_check', lambda _=None: self._check(None))
                self._button('Look again', 'refresh', lambda _=None: self.refresh(True))
                self._button('Change folder', 'folder_open', self._start_editing)
                self._button('Turn off', 'power_settings_new', self._ask_turn_off)
            if self.editing:
                self._path_row(primary=False)

    def _render_leftovers(self) -> None:
        leftovers = (self.folder or {}).get('leftovers') or []
        if not leftovers:
            return
        with _banner('info', 'info', 'backup-leftovers'):
            ui.label(f'Unfinished copies on the backup drive ({len(leftovers):,})').classes('text-sm font-semibold')
            ui.label(LEFTOVER_TEXT).classes('text-xs')
            with ui.column().classes('w-full gap-0 max-h-40 overflow-auto no-wrap'):
                for x in leftovers[:LEFTOVERS_SHOWN]:
                    ui.label(f'{x.get("path") or ""} · {fmt_size(x.get("size"))}') \
                        .classes('text-xs rulz-mono break-all')
                if len(leftovers) > LEFTOVERS_SHOWN:
                    ui.label(f'and {len(leftovers) - LEFTOVERS_SHOWN:,} more').classes('text-xs')

    def _render_store(self) -> None:
        store = self._store()
        if not store.get('read_only'):
            return
        with _banner('err', 'error_outline', 'backup-store'):
            damaged = store.get('state') == 'damaged'
            ui.label('The list of backups is damaged.' if damaged else 'The list of backups cannot be read.') \
                .classes('text-sm font-semibold')
            ui.label(str(store.get('detail') or '')).classes('text-xs break-words')
            ui.label('New backups are off until this is fixed. Checking and copying back still work, but the '
                     'results of a check are forgotten when the app closes.').classes('text-sm')
            if damaged and 'newer version' in str(store.get('detail') or ''):
                ui.label('Update the app to use this list.').classes('text-sm backup-newer')
                return
            if not damaged:
                ui.label('Close other programs that may be using the file, then start the app again.') \
                    .classes('text-sm')
                return
            ui.label('The damaged file is kept next to the new one.').classes('text-xs')
            with ui.row().classes('items-center gap-2 flex-wrap pt-1'):
                if store.get('backup_ok'):
                    self._button('Use the previous version', 'restore',
                                 lambda _=None: self._store_action('restore_backup_store'))
                if self._state() in USABLE:
                    self._button('Rebuild from the backup drive', 'construction',
                                 lambda _=None: self._store_action('rebuild_backup_store'))
            if self._state() not in USABLE:
                ui.label('Connect the backup drive to rebuild the list from it.').classes('text-xs')

    # ---- the list

    def items(self) -> list[dict[str, Any]]:
        return list((self.data or {}).get('items') or [])

    def shown(self) -> list[dict[str, Any]]:
        items = self.items()
        return items if self.show_all else [i for i in items if in_default_view(i)]

    def is_ticked(self, item: dict[str, Any]) -> bool:
        return can_tick(item) and self.choice.get(item['sha256'], bool(item.get('default')))

    def ticked(self) -> list[dict[str, Any]]:
        return [i for i in self.items() if self.is_ticked(i)]

    def _render_list(self) -> None:
        if self.data is None:
            self._list_sig = self._switch = self._summary = self._why_off = self._back_btn = None
            self._idle_btns = []
            self._list.clear()
            return
        usable = self._state() in USABLE
        sig = (self.data.get('items'), self.show_all, self.limit, usable)
        if sig == self._list_sig:
            return
        self._list_sig = sig
        self._idle_btns = []
        self._list.clear()
        items = self.shown()
        with self._list:
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                self._switch = ui.switch('Show all files', value=self.show_all,
                                         on_change=lambda e: self._set_show_all(bool(e.value))).classes('show-all')
                with ui.row().classes('items-center justify-end gap-3 flex-wrap'):
                    with ui.column().classes('gap-0 items-end'):
                        self._why_off = ui.label('').classes('text-xs rulz-muted why-off')
                        self._summary = ui.label('').classes('text-xs rulz-muted ticked-summary').style(TABULAR)
                    self._back_btn = ui.button('Back up ticked', icon='save', on_click=self._back_up, color=None) \
                        .props('unelevated dense no-caps color=primary')
            if not usable:
                ui.label('The status shows the last result the app has.').classes('text-xs rulz-muted last-known')
            what = 'all files' if self.show_all else \
                'files you trained, favourites, files not on Civitai, and files with a backup'
            ui.label(f'{_plural(len(items), "file")}: {what}').classes('text-xs rulz-muted backup-count')
            if not items:
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2 backup-empty'):
                    ui.icon('inbox', size='lg').classes('rulz-muted')
                    ui.label('No files to show yet.').classes('rz-title')
                    ui.label('Turn on "Show all files" to choose from everything.') \
                        .classes('text-xs rulz-muted text-center')
                return
            with ui.card().classes('w-full rulz-card p-3 gap-0'):
                self._render_head()
                for item in items[:self.limit]:
                    self._render_row(item, usable)
            rest = len(items) - self.limit
            if rest > 0:
                ui.button(f'Show more ({rest:,} not shown)', icon='expand_more', on_click=self._show_more,
                          color=None).props('outline dense no-caps').classes('self-center')

    @staticmethod
    def _render_head() -> None:
        with ui.row().classes('w-full items-center gap-3 pb-2 rz-file-row no-wrap max-xl:hidden backup-head'):
            ui.element('div').classes('w-10 shrink-0')
            for text, width in (('Name and why it is listed', 'flex-1 min-w-0'), ('Size', 'w-24'),
                                ('Status and last backup', 'w-52'), ('', 'w-64')):
                ui.label(text).classes(f'text-xs font-semibold rulz-muted {width}')

    def _render_row(self, item: dict[str, Any], usable: bool) -> None:
        sha = str(item.get('sha256') or '')
        status = str(item.get('status') or 'none')
        with ui.row().classes('w-full items-start gap-3 py-2 rz-file-row no-wrap backup-row'):
            cb = ui.checkbox(value=self.is_ticked(item)).classes('w-10 shrink-0 backup-tick')
            cb.props('aria-label="Back up this file"')
            if can_tick(item):
                cb.on_value_change(lambda e, s=sha: self._on_tick(s, bool(e.value)))
            else:
                cb.disable()
            with ui.row().classes('items-start gap-x-3 gap-y-1 min-w-0 flex-1'):
                with ui.column().classes('gap-0 min-w-0 flex-1 max-xl:basis-full'):
                    ui.label(str(item.get('name') or '')).classes('text-sm font-semibold break-all')
                    ui.label(str(item.get('path') or '')).classes('text-xs rulz-mono rulz-muted break-all')
                    ui.label(why_listed(item)).classes('text-xs why-listed')
                    self._render_notes(item)
                ui.label(fmt_size(item.get('size'))).classes('text-xs rulz-mono rulz-muted w-24 max-xl:w-auto') \
                    .style(TABULAR)
                with ui.column().classes('gap-1 items-start w-52 max-xl:w-auto'):
                    word, tone, icon = status_of(item)
                    _badge(word, tone, icon, 'backup-status')
                    self._render_dates(item)
                with ui.row().classes('items-center gap-2 w-64 max-xl:w-full'
                                      + ('' if status != 'none' else ' max-xl:hidden')):
                    if status != 'none':
                        self._row_buttons(item, usable)

    @staticmethod
    def _render_dates(item: dict[str, Any]) -> None:
        copied, checked = float(item.get('copied_at') or 0), float(item.get('checked_at') or 0)
        if str(item.get('status') or 'none') == 'none':
            return  # the badge says it
        if copied:
            ui.label(f'Backed up {fmt_date(copied)}').classes('text-xs rulz-muted').style(TABULAR)
        if checked and checked > copied + 60:
            ui.label(f'Checked {fmt_date(checked)}').classes('text-xs rulz-muted').style(TABULAR)

    def _row_buttons(self, item: dict[str, Any], usable: bool) -> None:
        for text, icon, fn in (('Copy back', 'settings_backup_restore', self._copy_back),
                               ('Check', 'fact_check', lambda i: self._check([i['sha256']]))):
            btn = ui.button(text, icon=icon, on_click=lambda _=None, f=fn, i=item: f(i), color=None) \
                .props('outline dense no-caps')
            if usable:
                self._idle_btns.append(btn)
            else:
                btn.disable()

    def _render_notes(self, item: dict[str, Any]) -> None:
        status = str(item.get('status') or 'none')
        if item.get('why_not'):
            ui.label(str(item['why_not'])).classes('text-xs rz-warn why-not')
        if not item.get('in_library'):
            ui.label(NOT_IN_LIBRARY).classes('text-xs rz-warn not-in-library')
        if status in ('unconfirmed', 'missing', 'changed', 'error'):
            text = str(item.get('error') or '')
            if not text and status == 'unconfirmed':
                text = 'Back it up again to finish it.'
            if text:
                ui.label(text).classes('text-xs rz-warn break-words backup-error')
        elif status == 'unchecked':
            ui.label('Run Check to make sure it is still good.').classes('text-xs rulz-muted')
        elif status == 'backed_up' and not item.get('uncached'):
            ui.label(UNCACHED_TEXT).classes('text-xs rz-warn uncached')

    # ---- ticks, switches and buttons

    def _on_tick(self, sha: str, value: bool) -> None:
        self.choice[sha] = value
        self._update_buttons()

    def _set_show_all(self, value: bool) -> None:
        if value != self.show_all:
            self.show_all = value
            self.limit = PAGE_SIZE
            self._render_list()
            self._update_buttons()

    def _show_more(self) -> None:
        self.limit += PAGE_SIZE
        self._render_list()
        self._update_buttons()

    def _update_buttons(self) -> None:
        idle = not self.busy and not self.working
        for btn in self._idle_btns:
            btn.set_enabled(idle)
        for btn in self._top_btns:
            btn.set_enabled(not self.working and (not self.busy or btn.text in ('Look again', 'Cancel')))
        if self._back_btn is None:
            return
        ticked = self.ticked()
        shown = {i.get('sha256') for i in self.shown()}
        hidden = sum(1 for i in ticked if i['sha256'] not in shown)
        text = f'{len(ticked):,} ticked · {fmt_size(sum(int(i.get("size") or 0) for i in ticked))}' if ticked else ''
        if hidden:
            text += f' · {hidden:,} of them not shown here'
        self._summary.set_text(text)
        self._summary.set_visibility(bool(text))
        why = ''
        if self._store().get('read_only'):
            why = 'Fix the list of backups first.'
        elif self._state() not in USABLE:
            why = 'The backup folder cannot be used right now.' if self._state() != 'not_connected' else \
                'Connect the backup drive first.'
        elif self.busy:
            why = BUSY_TEXT
        elif not ticked:
            why = 'Tick the files to back up.'
        self._why_off.set_text(why)
        self._why_off.set_visibility(bool(why))
        self._back_btn.set_enabled(not why and not self.working)

    # ---- actions

    def _back_up(self) -> None:
        shas = [i['sha256'] for i in self.ticked()]
        if shas:
            self.actions.open_backup(shas, on_done=self._done)

    def _done(self) -> None:
        self.refresh(True)

    def _copy_back(self, item: dict[str, Any]) -> None:
        self.actions.open_copy_back(item)

    async def _check(self, shas: list[str] | None) -> None:
        if self.busy or self.working:
            return
        try:
            await run.io_bound(self.library.backup_check, shas)
        except ValueError as exc:
            with in_slot(self._top):
                notify_error(str(exc))
            return
        except Exception as exc:
            with in_slot(self._top):
                notify_error(f'Could not start the check: {exc}')
            return
        with in_slot(self._top):
            self.actions._started()  # the page shows the progress and the result

    def _start_editing(self) -> None:
        self.editing = True
        self.error = ''
        self.typed = ''
        self.render()

    def _stop_editing(self) -> None:
        self.editing = False
        self.error = ''
        self.render()

    async def _folder_action(self, fn: Callable[[], Any], failed: str) -> None:
        """One change of the folder or of the list, off the loop. A refusal is shown by the field, or as a message."""
        if self.working:
            return
        self.working = True
        self._update_buttons()
        try:
            await run.io_bound(fn)
        except ValueError as exc:
            self.error = str(exc)
        except Exception as exc:
            self.error = f'{failed}: {exc}'
        else:
            self.error = ''
            self.editing = False
        finally:
            self.working = False
        if self.error and not (self.editing or self._state() == 'off'):
            with in_slot(self._top):
                notify_error(self.error)
            self.error = ''
        self.render()
        self.refresh(True)

    async def _set_folder(self) -> None:
        parent = self.typed.strip()
        if not parent:
            self.error = 'Type the folder first.'
            self.render()
            return
        await self._folder_action(lambda: self.library.set_backup_folder(parent), 'Could not use the folder')

    async def _use(self, new: bool) -> None:
        await self._folder_action(lambda: self.library.use_backup_folder(new), 'Could not use the folder')

    async def _store_action(self, name: str) -> None:
        await self._folder_action(getattr(self.library, name), 'Could not fix the list of backups')

    def _ask_turn_off(self) -> None:
        page = page_slot()
        with page, ui.dialog() as dialog, ui.card().classes('rulz-card p-5 gap-3 w-[560px] max-w-full'):
            ui.label('Turn off backup?').classes('text-lg font-semibold')
            ui.label(TURN_OFF_TEXT).classes('text-sm')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', color=None, on_click=dialog.close).props('flat dense no-caps')

                async def go(_=None) -> None:
                    dialog.close()
                    with page:  # the dialog is deleted once it has closed
                        await self._turn_off()

                ui.button('Turn off', color=None, on_click=go).props('unelevated dense no-caps color=primary')
        dialog.on('hide', lambda _=None: dialog.delete())
        dialog.open()

    async def _turn_off(self) -> None:
        await self._folder_action(self.library.turn_off_backup, 'Could not turn the backup off')
