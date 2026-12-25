"""Inbox tab (0.10.0): finished model downloads in the Downloads folder, ticked and moved into the ComfyUI folders.

The Library notices finished downloads, hashes them and suggests a folder for each (`inbox_list()`). This tab shows
them with a tick, the destination root and an editable subfolder; **Move ticked** asks the Library for one plan
(`inbox_plan_moves`), shows it, and starts the move (`inbox_move_many`) only after the user confirms. Nothing here
moves a file on its own. Planning and starting run off the UI loop (`run.io_bound`): the Library can run the WSL agent.
"""

from __future__ import annotations

import asyncio
import copy
import ntpath
import time
from datetime import datetime
from typing import Any

from nicegui import background_tasks, run, ui

from .actions import BUSY_TEXT, ActionDialogs
from .batch_dialog import (CHANGED_TEXT, POLL_SECONDS, BatchDialog, ref_name, ref_path, result_lists,
                           stopped_by_user)
from .common import fmt_size, hash_state_label, hash_state_tone, in_slot, kind_label, notify_error

REFRESH_SECONDS = 5.0  # the tab asks the Library no more often than this
TABULAR = 'font-variant-numeric: tabular-nums'
OP = 'inbox-batch'
NO_FOLDER_TEXT = 'Enter a folder before this file can be ticked.'
HELP_TEXT = ('Files are only moved when you confirm. A download that is still being written is ignored until it '
             'has been unchanged for 60 seconds.')


def last_check_text(last_poll: Any) -> str:
    if not last_poll:
        return 'Not checked yet'
    try:
        return 'Last checked ' + datetime.fromtimestamp(float(last_poll)).strftime('%H:%M:%S')
    except (OSError, OverflowError, ValueError, TypeError):
        return 'Not checked yet'


def plural(n: int, one: str, many: str | None = None) -> str:
    return f'{n:,} {one if n == 1 else (many or one + "s")}'


# ------------------------------------------------------------------ the move dialog

class InboxMoveDialog(BatchDialog):
    """Plan, confirm, progress and result of one inbox move, in the 0.9.0 batch dialog's frame."""

    def __init__(self, library: Any, items: list[dict[str, Any]], on_done: Any = None) -> None:
        super().__init__(library, [], None, title='Move from Downloads',
                         intro=['Nothing moves until you confirm. Files already moved stay moved if the batch '
                                'stops.'], on_done=on_done)
        self.items = [dict(i) for i in items]
        self.refused_in_plan: list[dict[str, Any]] = []

    @property
    def included(self) -> list[dict[str, Any]]:  # type: ignore[override]
        return [i for i in self.plan.get('items') or [] if i.get('included', not i.get('refusal'))]

    # ---- planning

    def _plan_with_keepers(self, keys: list[str], keep: dict[str, str] | None,
                           include: list[str]) -> tuple[dict[str, Any], dict[str, str]]:
        return self.library.inbox_plan_moves([dict(i) for i in self.items]), {}

    # ---- drawing

    def _render_footer(self) -> None:
        self.footer.clear()
        self.move_btn = None
        with self.footer:
            if self.stage == 'result':
                ui.button('Close', on_click=self.dialog.close, color=None).props('unelevated dense no-caps color=primary')
            elif self.stage == 'running':
                ui.button('Cancel', icon='close', on_click=self._cancel_batch, color=None) \
                    .props('outline dense no-caps').tooltip('Stops after the file that is being moved now.')
            else:
                ui.button('Cancel', on_click=self.dialog.close, color=None).props('flat dense no-caps')
                self.move_btn = ui.button('Move files', icon='drive_file_move', on_click=self._start, color=None) \
                    .props('unelevated dense no-caps color=primary')
                self.move_btn.disable()

    def _render_plan(self) -> None:
        if self.notice:
            with ui.row().classes('w-full items-start gap-2 rz-banner warn no-wrap'):
                ui.icon('warning_amber')
                ui.label(self.notice).classes('text-sm')
        if self.refusal:
            with ui.row().classes('w-full items-start gap-2 rz-banner err no-wrap'):
                ui.icon('block')
                ui.label(self.refusal).classes('text-sm')
            return
        items = list(self.plan.get('items') or [])
        included = self.included
        refused = [i for i in items if i not in included]
        total = self.plan.get('total_bytes')
        if total is None:
            total = sum(int(i.get('size') or 0) for i in included)
        ui.label(f'{plural(len(included), "file")} to move · {fmt_size(total)}') \
            .classes('text-sm font-semibold plan-total').style(TABULAR)
        for w in self.plan.get('warnings') or []:
            with ui.row().classes('w-full items-start gap-2 rz-banner warn no-wrap plan-warning'):
                ui.icon('warning_amber')
                ui.label(str(w)).classes('text-sm')
        if included:
            with ui.column().classes('w-full rz-box p-2 gap-0 max-h-72 overflow-auto'):
                for item in included:
                    self._render_item(item)
        if refused:
            with ui.column().classes('w-full gap-1 rz-banner info'):
                ui.label(f'Left in Downloads ({len(refused)})').classes('text-sm font-semibold')
                for item in refused:
                    with ui.column().classes('w-full gap-0 refused-item'):
                        ui.label(str(item.get('name') or '')).classes('text-xs font-medium break-all')
                        ui.label(str(item.get('refusal') or 'Not moved.')).classes('text-xs rz-warn')
        if not included and not self.pending:
            ui.label('Nothing is left to move.').classes('text-sm rulz-muted')

    def _render_item(self, item: dict[str, Any]) -> None:
        with ui.column().classes('w-full gap-0 rz-file-row plan-item'):
            with ui.row().classes('w-full items-center justify-between gap-2 py-1 no-wrap'):
                with ui.column().classes('gap-0 min-w-0 flex-1'):
                    ui.label(str(item.get('name') or '')).classes('text-sm font-medium break-all')
                    ui.label(str(item.get('path') or '')).classes('text-xs rulz-mono rulz-muted break-all')
                    ui.label('to ' + str(item.get('target') or '')).classes('text-xs rulz-mono break-all plan-target')
                ui.label(fmt_size(item.get('size'))).classes('text-xs rulz-mono rulz-muted').style(TABULAR)
            side = [ntpath.basename(str(f.get('path') or '')) for f in item.get('files') or [] if not f.get('model')]
            if side:
                ui.label('Moves with it: ' + ', '.join(side)).classes('text-xs rulz-muted break-all plan-side')
            if item.get('cross'):
                ui.label('Copied to the other drive, then the original goes to Holding.') \
                    .classes('text-xs rulz-faint plan-cross')
            for w in item.get('warnings') or []:
                with ui.row().classes('w-full items-start gap-2 no-wrap pb-1'):
                    ui.icon('warning_amber').classes('rz-warn text-base')
                    ui.label(str(w)).classes('text-xs rz-warn')

    def _render_running(self) -> None:
        self._progress_label = ui.label('Moving files').classes('text-sm font-medium break-all')
        self._progress_sub = ui.label('').classes('text-xs rulz-mono rulz-muted').style(TABULAR)
        self._progress_bar = ui.linear_progress(value=0.0, show_value=False).props('rounded size=6px')
        ui.label('Cancel stops after the file that is being moved now. Files already moved stay where they are.') \
            .classes('text-xs rulz-muted')

    def _render_result(self) -> None:
        last = self.last
        ok = bool(last.get('ok'))
        done, not_done = result_lists(last)
        message = str(last.get('message') or '') or ('Done.' if ok else 'The move stopped.')
        stopped = stopped_by_user(last)
        with ui.row().classes('w-full items-start gap-2 no-wrap'):
            if stopped:  # a Cancel (or the app closing) is not an error: a neutral status
                ui.icon('info').classes('rulz-muted result-icon-stopped')
                with ui.column().classes('gap-0 min-w-0'):
                    ui.label('Stopped').classes('text-sm font-semibold')
                    ui.label(message).classes('text-sm break-all')
            else:
                ui.icon('check_circle' if ok else 'error_outline').classes('rz-ok' if ok else 'rz-err')
                ui.label(message).classes('text-sm break-all')
        ui.label(f'Moved ({len(done)})').classes('text-xs font-semibold rulz-muted uppercase')
        with ui.column().classes('w-full rz-box p-2 gap-0 max-h-48 overflow-auto'):
            if done:
                for ref in done:
                    to = str(ref.get('to') or '') if isinstance(ref, dict) else ''
                    self._file_line(ref_name(ref), ref_path(ref), None, f'to {to}' if to else '')
            else:
                ui.label('No file was moved.').classes('text-xs rulz-muted')
        if self.refused_in_plan:
            ui.label(f'Not moved: refused in the plan ({len(self.refused_in_plan)})') \
                .classes('text-xs font-semibold rulz-muted uppercase refused-in-plan')
            with ui.column().classes('w-full rz-box p-2 gap-0 max-h-48 overflow-auto'):
                for item in self.refused_in_plan:
                    self._file_line(str(item.get('name') or ''), str(item.get('path') or ''), None,
                                    str(item.get('refusal') or 'Not moved.'))
        ui.label(f'Not moved: the batch stopped ({len(not_done)})') \
            .classes('text-xs font-semibold rulz-muted uppercase batch-stopped')
        with ui.column().classes('w-full rz-box p-2 gap-0 max-h-48 overflow-auto'):
            if not_done:
                for ref in not_done:
                    why = str(ref.get('why') or '') if isinstance(ref, dict) else ''
                    self._file_line(ref_name(ref), ref_path(ref), None, why or message)
                ui.label('They are still in Downloads.').classes('text-xs rulz-muted')
            else:
                ui.label('No file stopped during the run.').classes('text-xs rulz-muted')

    # ---- running

    async def _start(self) -> None:
        if self._starting or self.pending or self.closed or self.stage != 'plan' or not self.included:
            return
        self._starting = True
        self._set_move_enabled()
        fingerprint = self.plan.get('fingerprint')
        refused = [dict(i) for i in self.plan.get('items') or [] if i not in self.included]
        try:
            before = self.library.action_status() or {}
            self._base_time = (before.get('last') or {}).get('time') if isinstance(before.get('last'), dict) else None
            await run.io_bound(self.library.inbox_move_many, [dict(i) for i in self.items], fingerprint)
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
                notify_error(f'Could not start the move: {exc}')
            if not self.closed:
                self.refusal = 'Something went wrong, so this list cannot be used. Close this window and open it again.'
                self._render()
            return
        self._starting = False
        self.refused_in_plan = refused  # shown in the result apart from files that stopped during the run
        if self.closed:  # Cancel was pressed while the plan was made again
            self._cancel_late()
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
                done, total = int(st.get('batch_done') or 0), int(st.get('batch_total') or 0)
                name = str(st.get('name') or '')
                self._progress_label.set_text(f'Moving {name}'.strip() if name else 'Moving files')
                self._progress_sub.set_text(f'{done:,} of {total:,} files' if total else '')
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
            if self.on_done is not None:
                self.on_done()


# ------------------------------------------------------------------ the tab

class InboxTab:
    """The finished downloads, one row each, and Move ticked."""

    def __init__(self, library: Any, actions: ActionDialogs, on_goto: Any = None, on_count: Any = None) -> None:
        self.library = library
        self.actions = actions
        self.on_goto = on_goto
        self.on_count = on_count  # called with the number of ready files (the tab's badge)
        self.info: dict[str, Any] = {}  # inbox_settings()
        self.status: dict[str, Any] = {}  # inbox_status()
        self.rows: list[dict[str, Any]] = []
        self.waiting: list[dict[str, Any]] = []
        self.ticks: dict[str, bool] = {}  # key -> ticked
        self.dest: dict[str, dict[str, str]] = {}  # key -> {'root_id', 'folder'}
        self._ticked_touched: set[str] = set()  # keys whose tick the user set
        self._edits: dict[str, dict[str, str]] = {}  # key -> the root and folder the user edited (kept per key)
        self._edits_path = ''  # the inbox folder those edits belong to
        self.busy = False
        self._box: Any = None
        self._status_label: Any = None
        self._error_box: Any = None
        self._shown_error = ''
        self._move_btn: Any = None
        self._move_tip: Any = None
        self._summary: Any = None
        self._waiting_box: Any = None
        self._typing = ''  # key of the file whose Subfolder box the user is in
        self._boxes: dict[str, Any] = {}  # key -> its checkbox
        self._hints: dict[str, Any] = {}  # key -> the "enter a folder" hint
        self._sig: Any = None
        self._token = 0
        self._last_tick = 0.0
        self._waiting_open = False

    # ---- building

    def build(self) -> None:
        with ui.column().classes('w-full gap-3'):
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                self._status_label = ui.label('').classes('text-xs rulz-muted inbox-status').style(TABULAR)
                with ui.row().classes('items-center gap-2'):
                    ui.button('Check now', icon='refresh', on_click=self._check_now, color=None) \
                        .props('outline dense no-caps size=sm')
            self._error_box = ui.column().classes('w-full gap-2')
            self._box = ui.column().classes('w-full gap-3')

    def set_busy(self, busy: bool) -> None:
        if busy != self.busy:
            self.busy = busy
            self._update_summary()

    # ---- reading

    def tick(self, active: bool) -> None:
        """Called by the page's status poll: a read at most every REFRESH_SECONDS; off the tab only the badge."""
        now = time.monotonic()
        if now - self._last_tick < REFRESH_SECONDS:
            return
        self._last_tick = now
        if active:
            self.refresh()
        else:
            self._update_badge_only()

    def _update_badge_only(self) -> None:
        try:
            st = self.library.inbox_status() or {}
        except Exception:
            return
        if self.on_count is not None:
            self.on_count(int(st.get('ready') or 0) if st.get('on') else 0)

    def refresh(self, force: bool = False) -> None:
        if self._box is None:
            return
        self._last_tick = time.monotonic()
        background_tasks.create(self.refresh_async(force), name='inbox-refresh')

    def _read(self) -> dict[str, Any]:
        info = self.library.inbox_settings() or {}
        status = self.library.inbox_status() or {}
        rows: list[dict[str, Any]] = []
        waiting: list[dict[str, Any]] = []
        if info.get('on'):
            rows = list(self.library.inbox_list() or [])
            waiting = list(self.library.inbox_waiting() or [])
        return {'info': info, 'status': status, 'rows': rows, 'waiting': waiting}

    async def refresh_async(self, force: bool = False) -> None:
        self._token += 1
        token = self._token
        try:
            data = await run.io_bound(self._read)
        except Exception as exc:
            with in_slot(self._box):
                notify_error(f'Could not read the Downloads inbox: {exc}')
            return
        if token != self._token:
            return
        self.apply(data, force)

    def apply(self, data: dict[str, Any], force: bool = False) -> None:
        self.info = dict(data.get('info') or {})
        self.status = dict(data.get('status') or {})
        rows = copy.deepcopy(list(data.get('rows') or []))
        waiting = copy.deepcopy(list(data.get('waiting') or []))
        self._show_status()
        if self.on_count is not None:
            self.on_count(int(self.status.get('ready') or 0) if self.status.get('on') else 0)
        sig = (bool(self.info.get('on')), self.info.get('path'), rows, self.info.get('target_choices'),
               self.info.get('target_root_effective'))
        same = not force and sig == self._sig
        if not same and not force and self._typing and self.info.get('on') \
                and self._typing in {r['key'] for r in rows}:
            same, rows = True, self.rows  # a redraw would cut the typing off: a later read (every few seconds) draws it
        if same and waiting == self.waiting:
            return
        self.waiting = waiting
        if same:  # a download that grows changes only the list of the waiting ones
            self._draw_waiting()
            return
        self._sig = sig
        self.rows = rows
        self._merge(rows)
        self.render()

    def _merge(self, rows: list[dict[str, Any]]) -> None:
        """Keep what the user chose for files still there; a new file starts as the Library suggests."""
        default_root = str(self.info.get('target_root_effective') or '')
        options = set(self._root_options())
        path = str(self.info.get('path') or '')
        if path != self._edits_path:  # another inbox folder: nothing the user typed belongs to it
            self._edits.clear()
            self._edits_path = path
        keys = {r['key'] for r in rows}
        # a file that left the list for a moment (back to waiting) keeps its edits; one that is gone loses them
        seen = keys | {'win:' + str(w.get('path') or '') for w in self.waiting}
        self._edits = {k: v for k, v in self._edits.items() if k in seen}
        for r in rows:
            key = r['key']
            if key in self._edits:
                edit = self._edits[key]
                if edit['root_id'] not in options:  # that source is gone: the choice goes, the row cannot stay ticked
                    edit['root_id'] = ''
                self.dest[key] = dict(edit)
            else:
                root = str(r.get('suggest_root_id') or default_root)
                self.dest[key] = {'root_id': root if root in options else '',
                                  'folder': str(r.get('suggest_folder') or '')}
            if key not in self._ticked_touched:
                self.ticks[key] = bool(r.get('ticked_by_default'))
            if not self._can_tick(r):  # what is shown is what is sent: blocked or without a destination = unticked
                self.ticks[key] = False
        # a tick does not outlive the file's presence in the list: it comes back as the Library suggests
        self.ticks = {k: v for k, v in self.ticks.items() if k in keys}
        self.dest = {k: v for k, v in self.dest.items() if k in keys}
        self._ticked_touched &= keys

    @staticmethod
    def _blocked(r: dict[str, Any]) -> bool:
        return bool(r.get('already_have')) or bool(r.get('maybe_unfinished'))

    def _can_tick(self, r: dict[str, Any]) -> bool:
        d = self.dest.get(r['key']) or {}
        return not self._blocked(r) and d.get('root_id') in self._root_options() \
            and bool(str(d.get('folder') or '').strip())

    # ---- drawing

    def _show_status(self) -> None:
        if self._status_label is not None:
            if not self.status.get('on'):
                self._status_label.set_text('The Downloads inbox is off.')
            else:
                ready, waiting = int(self.status.get('ready') or 0), int(self.status.get('waiting') or 0)
                self._status_label.set_text(f'{last_check_text(self.status.get("last_poll"))} · {ready:,} ready · '
                                            f'{waiting:,} waiting')
        if self._error_box is not None:
            err = str(self.status.get('error') or self.info.get('error') or '')
            if err == self._shown_error:
                return
            self._shown_error = err
            self._error_box.clear()
            if err:
                with self._error_box:
                    with ui.row().classes('w-full items-start gap-2 rz-banner err no-wrap inbox-error'):
                        ui.icon('block')
                        ui.label(err).classes('text-sm')

    def render(self) -> None:
        if self._box is None:
            return
        self._boxes, self._hints, self._move_btn, self._summary = {}, {}, None, None
        self._move_tip = self._waiting_box = None
        self._typing = ''
        self._box.clear()
        with self._box:
            if not self.info.get('on'):
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2 inbox-off'):
                    ui.icon('download', size='lg').classes('rulz-muted')
                    ui.label('The Downloads inbox is off.').classes('rz-title')
                    ui.label('Turn it on in Settings, under Downloads inbox, and choose the folder your browser '
                             'saves models to. Finished downloads then show here, and nothing moves until you '
                             'confirm.').classes('text-xs rulz-muted text-center')
                    ui.button('Open Settings', icon='settings', color=None,
                              on_click=lambda _=None: self.on_goto('settings') if self.on_goto else None) \
                        .props('outline dense no-caps')
                return
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                self._summary = ui.label('').classes('text-xs rulz-muted').style(TABULAR)
                self._move_btn = ui.button('Move ticked', icon='drive_file_move', on_click=self._move_ticked,
                                           color=None).props('unelevated dense no-caps color=primary')
                with self._move_btn:
                    self._move_tip = ui.tooltip(BUSY_TEXT)
            if not self.rows:
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2 inbox-empty'):
                    ui.icon('inbox', size='lg').classes('rulz-muted')
                    ui.label('No finished downloads yet.').classes('rz-title')
                    ui.label(HELP_TEXT).classes('text-xs rulz-muted text-center')
            else:
                ui.label(HELP_TEXT).classes('text-xs rulz-muted')
                with ui.card().classes('w-full rulz-card p-3 gap-0'):
                    for r in self.rows:
                        self._render_row(r)
            self._waiting_box = ui.column().classes('w-full gap-0')
            self._draw_waiting()
        self._update_summary()

    def _root_options(self) -> dict[str, str]:
        return {str(c.get('id')): str(c.get('label') or c.get('id')) for c in self.info.get('target_choices') or []}

    def _render_row(self, r: dict[str, Any]) -> None:
        key = r['key']
        dest = self.dest.get(key) or {'root_id': '', 'folder': ''}
        options = self._root_options()
        with ui.row().classes('w-full items-start gap-3 py-2 rz-file-row no-wrap inbox-row'):
            cb = ui.checkbox(value=bool(self.ticks.get(key))).props('dense').classes('inbox-tick')
            cb.on_value_change(lambda e, k=key: self._on_tick(k, bool(e.value)))
            if not self._can_tick(r):
                cb.disable()
            self._boxes[key] = cb
            with ui.column().classes('gap-1 min-w-0 flex-1'):
                with ui.row().classes('items-center gap-2 flex-wrap'):
                    ui.label(str(r.get('name') or '')).classes('text-sm font-semibold break-all')
                    ui.label(fmt_size(r.get('size'))).classes('text-xs rulz-mono rulz-muted').style(TABULAR)
                    if r.get('maybe_unfinished'):
                        with ui.row().classes('items-center gap-1 rz-badge rz-warn maybe-unfinished no-wrap'):
                            ui.icon('warning_amber').classes('text-sm')
                            ui.label('Maybe unfinished')
                with ui.row().classes('items-center gap-2 flex-wrap'):
                    ui.label(self._kind_text(r)).classes('text-xs rulz-muted inbox-kind')
                    state = str(r.get('hash_state') or 'none')
                    ui.label(hash_state_label(state)).classes(f'rz-badge {hash_state_tone(state)}')
                if r.get('already_have'):
                    self._render_have(r)
                else:
                    self._render_destination(r, key, options, dest)
                self._render_needed(r)
                side = [str(s) for s in r.get('side_files') or []]
                if side:
                    ui.label('Moves with it: ' + ', '.join(side)).classes('text-xs rulz-muted break-all inbox-side')
                if r.get('why_not_ticked'):
                    ui.label(str(r['why_not_ticked'])).classes('text-xs rulz-muted inbox-why')

    @staticmethod
    def _kind_text(r: dict[str, Any]) -> str:
        parts: list[str] = []
        civ = r.get('civitai') if isinstance(r.get('civitai'), dict) else None
        if civ and civ.get('model'):
            name = str(civ['model'])
            if civ.get('version'):
                name += f' {civ["version"]}'
            parts.append(name)
        elif r.get('kind'):
            parts.append(kind_label(str(r['kind'])))
        base = r.get('base_model') or (civ or {}).get('base_model')  # the clean name first
        if base:
            parts.append(str(base))
        return ' · '.join(parts) if parts else 'Unknown kind'

    @staticmethod
    def _render_needed(r: dict[str, Any]) -> None:
        """Which workflows name this file (0.14.0): titles and folders come from workflow files, so plain text only."""
        total = int(r.get('needed_total') or 0)
        if total:
            titles = [str(t) for t in r.get('needed_by') or []]
            rest = total - len(titles)
            more = f' and {rest:,} more' if rest > 0 else ''
            ui.label(f'Needed by: {", ".join(titles)}{more}').classes('text-xs break-all inbox-needed')
        if r.get('needed_note'):
            ui.label(str(r['needed_note'])).classes('text-xs rz-warn inbox-needed-note')
        for choice in r.get('needed_folders') or []:
            titles = ', '.join(str(t) for t in choice.get('workflows') or [])
            ui.label(f'{choice.get("folder") or ""}: {titles}') \
                .classes('text-xs rulz-mono rulz-muted break-all inbox-needed-folder')

    def _render_have(self, r: dict[str, Any]) -> None:
        have = r.get('already_have') or []
        first = have[0] if have else {}
        with ui.row().classes('items-center gap-2 flex-wrap already-have'):
            ui.icon('check_circle').classes('rz-ok text-base')
            ui.label('You already have it at').classes('text-xs')
            ui.label(str(first.get('path') or '')).classes('text-xs rulz-mono break-all')
            if len(have) > 1:
                ui.label(f'and {len(have) - 1:,} more').classes('text-xs rulz-muted')
            ui.button('Move to Holding', icon='inventory', color=None,
                      on_click=lambda _=None, k=r['key']: self.actions.open_delete(k)) \
                .props('outline dense no-caps size=sm').classes('have-holding')

    def _render_destination(self, r: dict[str, Any], key: str, options: dict[str, str],
                            dest: dict[str, str]) -> None:
        with ui.row().classes('w-full items-start gap-2 no-wrap'):
            root = ui.select(options=options, value=dest.get('root_id') if dest.get('root_id') in options else None,
                             label='Put into').props('dense outlined options-dense stack-label') \
                .classes('w-56 inbox-root')
            root.on_value_change(lambda e, k=key: self._on_dest(k, root_id=str(e.value or '')))
            folder = ui.input(label='Subfolder', value=dest.get('folder') or '', placeholder='loras') \
                .props('dense outlined stack-label').classes('flex-1 min-w-[160px] rulz-mono inbox-folder')
            folder.on_value_change(lambda e, k=key: self._on_dest(k, folder=str(e.value or '')))
            folder.on('focus', lambda _=None, k=key: setattr(self, '_typing', k))
            folder.on('blur', lambda _=None, k=key: self._left_folder(k))
        if not self._can_tick(r) and not self._blocked(r):
            self._hints[key] = ui.label(NO_FOLDER_TEXT).classes('text-xs rz-warn inbox-need-folder')

    # ---- ticks and destinations

    def _row(self, key: str) -> dict[str, Any] | None:
        return next((r for r in self.rows if r['key'] == key), None)

    def _on_tick(self, key: str, value: bool) -> None:
        self.ticks[key] = value
        self._ticked_touched.add(key)
        self._update_summary()

    def _left_folder(self, key: str) -> None:
        if self._typing == key:
            self._typing = ''

    def _on_dest(self, key: str, root_id: str | None = None, folder: str | None = None) -> None:
        d = self.dest.setdefault(key, {'root_id': '', 'folder': ''})
        if root_id is not None:
            d['root_id'] = root_id
        if folder is not None:
            d['folder'] = folder
        self._edits[key] = dict(d)
        r = self._row(key)
        cb = self._boxes.get(key)
        if r is not None and cb is not None:
            if self._can_tick(r):
                cb.enable()
                hint = self._hints.pop(key, None)
                if hint is not None:
                    hint.delete()
            else:
                if cb.value:
                    cb.set_value(False)  # a file without a folder cannot stay ticked
                cb.disable()
        self._update_summary()

    def ticked_items(self) -> list[dict[str, Any]]:
        """What Move ticked sends: one {'key', 'root_id', 'folder'} per ticked file, from the user's edits."""
        items: list[dict[str, Any]] = []
        for r in self.rows:
            key = r['key']
            if self.ticks.get(key) and self._can_tick(r):
                d = self.dest[key]
                items.append({'key': key, 'root_id': d['root_id'], 'folder': str(d['folder']).strip()})
        return items

    def _update_summary(self) -> None:
        items = self.ticked_items()
        sizes = {r['key']: int(r.get('size') or 0) for r in self.rows}
        total = sum(sizes.get(i['key'], 0) for i in items)
        if self._summary is not None:
            self._summary.set_text(f'{len(items):,} ticked · {fmt_size(total)}' if items else 'Nothing ticked')
        if self._move_btn is not None:
            if items and not self.busy:
                self._move_btn.enable()
            else:
                self._move_btn.disable()
            self._move_tip.set_visibility(self.busy)

    def _draw_waiting(self) -> None:
        if self._waiting_box is None:
            return
        self._waiting_box.clear()
        if self.waiting:
            with self._waiting_box:
                self._render_waiting()

    def _render_waiting(self) -> None:
        with ui.expansion(f'Waiting for downloads to finish ({len(self.waiting):,})', icon='hourglass_empty',
                          value=self._waiting_open) \
                .classes('w-full rulz-card waiting-list') as exp:
            exp.on_value_change(lambda e: setattr(self, '_waiting_open', bool(e.value)))
            with ui.column().classes('w-full gap-0 p-2'):
                for w in self.waiting:
                    with ui.row().classes('w-full items-start justify-between gap-2 py-1 rz-file-row no-wrap'):
                        with ui.column().classes('gap-0 min-w-0 flex-1'):
                            ui.label(str(w.get('name') or '')).classes('text-sm break-all')
                            ui.label(str(w.get('why') or '')).classes('text-xs rulz-muted')
                        ui.label(fmt_size(w.get('size'))).classes('text-xs rulz-mono rulz-muted').style(TABULAR)

    # ---- actions

    def _check_now(self) -> None:
        try:
            self.library.inbox_check_now()
        except Exception as exc:
            notify_error(f'Could not check the folder: {exc}')
            return
        ui.notify('Checking the Downloads folder.', type='info')
        background_tasks.create(self._refresh_soon(), name='inbox-check-now')

    async def _refresh_soon(self) -> None:
        await asyncio.sleep(1.5)  # the polling thread wakes and looks at the folder
        self.refresh(True)

    def _move_ticked(self) -> None:
        items = self.ticked_items()
        if not items:
            return
        self.actions.open_inbox_move(items)
