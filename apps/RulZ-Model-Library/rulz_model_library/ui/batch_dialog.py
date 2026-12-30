"""The shared batch dialog (0.9.0): many files go to Holding at once.

Opened by "Keep one copy of each" (Duplicates), by the Runs view and, since 0.21.0, for the ticked files of the
Library. It shows the Library's dry run
(`plan_batch`), starts `delete_many` with that plan's fingerprint, follows the batch (files done of total, Cancel)
and ends with what was moved and what was not. Planning and starting run off the UI loop (`run.io_bound`): the
Library can run the WSL agent for them.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from nicegui import background_tasks, run, ui

from .common import PAGE_SIZE, Pages, fmt_size, in_slot, name_dialog, notify_error, page_slot

POLL_SECONDS = 0.5
CHANGED_TEXT = 'The files changed since this list was made'
HOLDING_TEXT = ('The files go to the holding folder on their own drive and can be restored one at a time from the '
                'Holding tab. Side files move with their model unless another model shares them.')
TABULAR = 'font-variant-numeric: tabular-nums'


def item_state(item: dict[str, Any]) -> str:
    """'refused', 'link' (a hard link of its kept copy: frees no space), or 'included'."""
    if item.get('refusal'):
        return 'refused'
    if item.get('frees_no_space'):
        return 'link'
    return 'included'


def is_included(item: dict[str, Any], include_no_space: set[str]) -> bool:
    """A link is only moved when its key is in include_no_space (the dialog's tick)."""
    state = item_state(item)
    return state == 'included' or (state == 'link' and item.get('key') in include_no_space)


def last_copy_lines(items: list[dict[str, Any]]) -> list[str]:
    """0.21.0: said once above the list: of how many files the app knows no other healthy copy, and for how many the app
    cannot tell (the items' last_copy, see Library.plan_batch). [] when neither."""
    last = sum(1 for i in items if i.get('last_copy') in ('only', 'last'))
    unknown = sum(1 for i in items if i.get('last_copy') == 'unknown')
    out = []
    if last:
        out.append(f'The app knows no other healthy copy of {last:,} file{"" if last == 1 else "s"} in this list.')
    if unknown:
        out.append(f'{unknown:,} file{" has" if unknown == 1 else "s have"} no current hash, so the app cannot tell '
                   f'whether another copy of {"it" if unknown == 1 else "them"} exists.')
    return out


def worst_first(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The files to look at before moving them come first in a list too long to be drawn at once: the last known copies,
    then those the app cannot tell of, then any other warning. A shorter list keeps the plan's order."""
    if len(items) <= PAGE_SIZE:
        return items
    rank = {'only': 0, 'last': 0, 'unknown': 1}
    return sorted(items, key=lambda i: rank.get(i.get('last_copy') or '', 2 if i.get('warnings') else 3))


def ref_name(ref: Any) -> str:
    """A name from a done / not_done entry: {name, path, key} (0.9.0) or a plain name."""
    if isinstance(ref, dict):
        return str(ref.get('name') or ref.get('path') or ref.get('key') or '')
    return str(ref or '')


def ref_path(ref: Any) -> str:
    return str(ref.get('path') or '') if isinstance(ref, dict) else ''


def stopped_by_user(last: dict[str, Any]) -> bool:
    """The batch stopped because the user cancelled it or the app is closing (code 'cancelled'): not an error."""
    return not last.get('ok') and last.get('code') == 'cancelled'


def result_lists(last: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    """(done, not_done) of a batch's `last` answer; older answers only have names (done_names, not_done_names)."""
    done = last.get('done')
    not_done = last.get('not_done')
    if not isinstance(done, list):
        done = list(last.get('done_names') or [])
    if not isinstance(not_done, list):
        not_done = list(last.get('not_done_names') or [])
    return list(done), list(not_done)


class BatchDialog:
    """Plan, confirm, progress and result of one batch, in one dialog. The Inbox and Backup dialogs are this one with
    another plan, other words and another call of the Library."""

    op = 'batch'  # what the Library calls this kind of action
    start_text, start_icon = 'Move to Holding', 'inventory'
    start_error = 'Could not start the batch'
    stop_tip = 'Stops after the file that is being moved now.'
    stopping_text = 'Cancelling. The batch stops after the file that is being moved now.'

    def __init__(self, library: Any, keys: list[str], keep: dict[str, str] | None = None,
                 title: str = 'Move to Holding', intro: list[str] | None = None,
                 on_done: Callable[[], None] | None = None) -> None:
        self.library = library
        self.keys = list(keys)
        self.keep = dict(keep) if keep else None
        self.title = title
        self.intro = list(intro or [])
        self.on_done = on_done
        self.include_no_space: set[str] = set()
        self.plan: dict[str, Any] = {}
        self.refusal = ''  # why no plan could be made
        self.keepers: dict[str, str] = {}  # keeper key -> its path, fetched with the plan (off the UI loop)
        self.notice = ''  # shown above the plan (the files changed since the last plan)
        self.stage = 'planning'  # planning | plan | running | result
        self.pending = True  # a plan is being made
        self.page: Any = None  # the page's own layout, for messages after the dialog is gone
        self.closed = False
        self.dialog: Any = None
        self.body: Any = None
        self.footer: Any = None
        self.move_btn: Any = None
        self.timer: Any = None
        self.on_closed: Callable[[BatchDialog], None] | None = None
        self.last: dict[str, Any] = {}  # the batch's own result, once it ended
        self._token = 0
        self._starting = False
        self._base_time: Any = None
        self._progress_label: Any = None
        self._progress_sub: Any = None
        self._progress_bar: Any = None
        self._pages: dict[str, Pages] = defaultdict(Pages)  # how much of each list is drawn

    @property
    def is_open(self) -> bool:
        dlg = self.dialog
        return dlg is not None and not self.closed and bool(dlg.value) and not getattr(dlg, 'is_deleted', False)

    @property
    def included(self) -> list[dict[str, Any]]:
        return [i for i in self.plan.get('items') or [] if is_included(i, self.include_no_space)]

    # ---- building

    def build(self) -> BatchDialog:
        self.page = page_slot()
        with self.page, ui.dialog() as dlg, ui.card().classes('rulz-card w-[760px] max-w-full p-5 gap-3'):
            name_dialog(dlg, self.title)
            ui.label(self.title).classes('text-lg font-semibold')
            for line in self.intro:
                ui.label(line).classes('text-sm rulz-muted')
            self.body = ui.column().classes('w-full gap-2')
            self.footer = ui.row().classes('w-full justify-end gap-2 pt-1')
        self.dialog = dlg
        self._render_footer()
        dlg.on_value_change(self._on_value)
        dlg.on('hide', lambda _=None: (self._mark_closed(), dlg.delete()))
        dlg.open()
        background_tasks.create(self.replan(), name='batch-plan')
        return self

    def _on_value(self, event: Any) -> None:
        if not getattr(event, 'value', True):
            self._mark_closed()

    def _mark_closed(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._token += 1  # a plan that is still being made is dropped when it comes back
        if self.timer is not None:
            self.timer.deactivate()
        if self.on_closed is not None:
            self.on_closed(self)

    # ---- planning

    async def replan(self) -> None:
        if self.closed:
            return
        self._token += 1
        token = self._token
        self.pending = True
        self._set_move_enabled()
        try:
            plan, keepers = await run.io_bound(self._plan_with_keepers, list(self.keys), self.keep,
                                               sorted(self.include_no_space))
            refusal = ''
        except Exception as exc:  # a dialog must never crash
            plan, keepers, refusal = {}, {}, str(exc) or 'The files could not be planned.'
        if self.closed or token != self._token or self.stage in ('running', 'result'):
            return
        self.plan = plan if isinstance(plan, dict) else {}
        self.keepers = keepers
        self.refusal = refusal
        # a tick for a file the new plan does not know as a hard link is dropped
        links = {i.get('key') for i in self.plan.get('items') or [] if i.get('frees_no_space')}
        self.include_no_space &= links
        self.pending = False
        self.stage = 'plan'
        self._render()

    def _plan_with_keepers(self, keys: list[str], keep: dict[str, str] | None,
                           include: list[str]) -> tuple[dict[str, Any], dict[str, str]]:
        """The plan and the paths of its keepers, both worked out off the UI loop (the Library can be busy)."""
        plan = self.library.plan_batch(keys, keep, include)
        paths: dict[str, str] = {}
        for item in (plan.get('items') if isinstance(plan, dict) else None) or []:
            k = item.get('keeper_key')
            if k and k not in paths:
                try:
                    rec = self.library.file(k)
                except Exception:
                    rec = None
                paths[k] = str((rec or {}).get('path') or k)
        return plan, paths

    def _on_link_tick(self, key: str, value: bool) -> None:
        # a tick made while a plan is pending counts too: the newest plan is asked with the whole latest set
        if self.stage != 'plan':
            return
        if value:
            self.include_no_space.add(key)
        else:
            self.include_no_space.discard(key)
        self.notice = ''
        background_tasks.create(self.replan(), name='batch-replan')

    # ---- drawing

    def _set_move_enabled(self) -> None:
        if self.move_btn is None:
            return
        if self.stage == 'plan' and not self.pending and not self._starting and self.included:
            self.move_btn.enable()
        else:
            self.move_btn.disable()

    def _render_footer(self) -> None:
        self.footer.clear()
        self.move_btn = None
        with self.footer:
            if self.stage == 'result':
                ui.button('Close', on_click=self.dialog.close, color=None).props('unelevated dense no-caps color=primary')
            elif self.stage == 'running':
                ui.button('Cancel', icon='close', on_click=self._cancel_batch, color=None) \
                    .props('outline dense no-caps').tooltip(self.stop_tip)
            else:
                ui.button('Cancel', on_click=self.dialog.close, color=None).props('flat dense no-caps')
                self.move_btn = ui.button(self.start_text, icon=self.start_icon, on_click=self._start, color=None) \
                    .props('unelevated dense no-caps color=primary')
                self.move_btn.disable()

    def _file_line(self, name: str, path: str, size: Any = None, extra: str = '') -> None:
        with ui.row().classes('w-full items-center justify-between gap-2 py-1 rz-file-row no-wrap'):
            with ui.column().classes('gap-0 min-w-0 flex-1'):
                ui.label(name).classes('text-sm font-medium break-all')
                if path:
                    ui.label(path).classes('text-xs rulz-mono rulz-muted break-all')
                if extra:
                    ui.label(extra).classes('text-xs rulz-faint break-all')
            if size is not None:
                ui.label(fmt_size(size)).classes('text-xs rulz-mono rulz-muted').style(TABULAR)

    def _keeper_text(self, key: str) -> str:
        return f'Kept: {self.keepers.get(key) or key}'

    def _render(self) -> None:
        if self.body is None or self.closed:
            return
        self._render_footer()
        self.body.clear()
        with self.body:
            if self.stage == 'running':
                self._render_running()
            elif self.stage == 'result':
                self._render_result()
            else:
                self._render_plan()
        self._set_move_enabled()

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
        links = [i for i in items if item_state(i) == 'link']
        refused = [i for i in items if item_state(i) == 'refused']
        total = self.plan.get('total_bytes')
        if total is None:
            total = sum(int(i.get('size') or 0) for i in included)
        n = len(included)
        ui.label(f'{n} file{"" if n == 1 else "s"} to move to Holding · {fmt_size(total)} to free') \
            .classes('text-sm font-semibold').style(TABULAR)
        ui.label(HOLDING_TEXT).classes('text-xs rulz-muted')
        lines = last_copy_lines(included)
        if lines:
            with ui.row().classes('w-full items-start gap-2 rz-banner warn no-wrap last-copy'):
                ui.icon('warning_amber')
                with ui.column().classes('gap-0 min-w-0'):
                    for line in lines:
                        ui.label(line).classes('text-sm')
        if included:
            with ui.column().classes('w-full rz-box p-2 gap-0 max-h-72 overflow-auto'):
                self._pages['included'].draw(worst_first(included), self._included_line)
        if links:
            with ui.column().classes('w-full gap-1 rz-banner info'):
                ui.label(f'Hard links of the kept copy ({len(links)})').classes('text-sm font-semibold')
                ui.label('They are the same data on disk as the kept copy, so moving them frees no space. Tick one '
                         'to move it anyway.').classes('text-xs')
                self._pages['links'].draw(links, self._link_line)
        if refused:
            with ui.column().classes('w-full gap-1 rz-banner info'):
                ui.label(f'Left as they are ({len(refused)})').classes('text-sm font-semibold')
                self._pages['refused'].draw(refused, self._refused_line)
        if not included and not self.pending:
            ui.label('Nothing is left to move.').classes('text-sm rulz-muted')

    def _included_line(self, item: dict[str, Any]) -> None:
        keeper = self._keeper_text(item['keeper_key']) if item.get('keeper_key') else ''
        with ui.column().classes('w-full gap-0 rz-file-row'):
            self._file_line(str(item.get('name') or ''), str(item.get('path') or ''), item.get('size'), keeper)
            for w in item.get('warnings') or []:
                with ui.row().classes('w-full items-start gap-2 no-wrap pb-1'):
                    ui.icon('warning_amber').classes('rz-warn text-base')
                    ui.label(str(w)).classes('text-xs rz-warn')

    def _link_line(self, item: dict[str, Any]) -> None:
        key = str(item.get('key') or '')
        with ui.row().classes('w-full items-start gap-2 no-wrap'):
            ui.checkbox(value=key in self.include_no_space,
                        on_change=lambda e, k=key: self._on_link_tick(k, bool(e.value))) \
                .props('dense').classes('link-tick')
            with ui.column().classes('gap-0 min-w-0 flex-1'):
                ui.label(str(item.get('name') or '')).classes('text-sm font-medium break-all')
                ui.label(str(item.get('path') or '')).classes('text-xs rulz-mono rulz-muted break-all')
                ui.label('Frees no space').classes('text-xs rz-warn')
                for w in item.get('warnings') or []:
                    ui.label(str(w)).classes('text-xs rz-warn')

    @staticmethod
    def _refused_line(item: dict[str, Any]) -> None:
        with ui.column().classes('w-full gap-0'):
            ui.label(str(item.get('name') or '')).classes('text-xs font-medium break-all')
            ui.label(str(item.get('refusal') or '')).classes('text-xs rz-warn')

    def _ref_lines(self, name: str, refs: list[Any]) -> None:
        self._pages[name].draw(refs, lambda ref: self._file_line(ref_name(ref), ref_path(ref)))

    def _render_running(self) -> None:
        self._progress_label = ui.label('Moving files to Holding').classes('text-sm font-medium break-all')
        self._progress_sub = ui.label('').classes('text-xs rulz-mono rulz-muted').style(TABULAR)
        self._progress_bar = ui.linear_progress(value=0.0, show_value=False).props('rounded size=6px')
        ui.label('Cancel stops after the file that is being moved now. Files already moved stay in Holding.') \
            .classes('text-xs rulz-muted')

    def _render_result(self) -> None:
        last = self.last
        ok = bool(last.get('ok'))
        done, not_done = result_lists(last)
        message = str(last.get('message') or '') or ('Done.' if ok else 'The batch stopped.')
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
        ui.label(f'Moved to Holding ({len(done)})').classes('text-xs font-semibold rulz-muted uppercase')
        with ui.column().classes('w-full rz-box p-2 gap-0 max-h-48 overflow-auto'):
            if done:
                self._ref_lines('done', done)
            else:
                ui.label('No file was moved.').classes('text-xs rulz-muted')
        if done:
            ui.label('Restore them one at a time on the Holding tab.').classes('text-xs rulz-muted')
        unchecked = [r for r in last.get('not_checked') or [] if r]  # 0.9.0 round 4: moved, kept copy not confirmed
        if unchecked:
            ui.label(f'Not checked ({len(unchecked)})').classes('text-xs font-semibold rz-warn uppercase not-checked')
            with ui.column().classes('w-full rz-box p-2 gap-0 max-h-48 overflow-auto'):
                self._ref_lines('unchecked', unchecked)
            ui.label('Their kept copy could not be confirmed: they show as Not checked on the Holding tab and are '
                     'never emptied automatically.').classes('text-xs rz-warn')
        ui.label(f'Not moved ({len(not_done)})').classes('text-xs font-semibold rulz-muted uppercase')
        with ui.column().classes('w-full rz-box p-2 gap-0 max-h-48 overflow-auto'):
            if not_done:
                self._ref_lines('not_done', not_done)
            else:
                ui.label('Every file was moved.').classes('text-xs rulz-muted')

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
            await self._run_batch(fingerprint)
        except ValueError as exc:
            self._starting = False
            if self.closed:
                return
            if getattr(exc, 'code', '') == 'changed':  # PlanChanged
                self.notice = CHANGED_TEXT
                await self.replan()  # show what is there now; the user confirms again
            else:
                notify_error(str(exc))
                self._set_move_enabled()
            return
        except Exception as exc:
            self._starting = False
            with in_slot(self.page):  # the dialog may be closed, and deleted, by now
                notify_error(f'{self.start_error}: {exc}')
            if not self.closed:
                self.refusal = 'Something went wrong, so this list cannot be used. Close this window and open it again.'
                self._render()
            return
        self._starting = False
        self._on_started()
        if self.closed:  # Cancel was pressed while the plan was made again
            self._cancel_late()
            return
        self.stage = 'running'
        self._render()
        with self.dialog:
            self.timer = ui.timer(POLL_SECONDS, self._poll)
        self._poll()

    async def _run_batch(self, fingerprint: Any) -> None:
        """Start the plan with this fingerprint. ValueError: refused, with a sentence for the user."""
        await run.io_bound(self.library.delete_many, list(self.keys), self.keep, sorted(self.include_no_space),
                           fingerprint)

    def _on_started(self) -> None:
        """The Library has started it. The dialog may be closed by now."""

    def _cancel_late(self) -> None:
        """The dialog was closed with Cancel before the start had answered: the run that did start is stopped."""
        try:
            self.library.cancel_action()
        except Exception as exc:
            with in_slot(self.page):
                notify_error(f'Could not cancel: {exc}')

    def _poll(self) -> None:
        if self.closed:
            return
        try:
            st = self.library.action_status() or {}
        except Exception:
            return
        if st.get('running'):
            if self.stage == 'running' and self._progress_label is not None:
                self._show_progress(st)
            return
        last = st.get('last') if isinstance(st.get('last'), dict) else None
        if last and last.get('op') == self.op and last.get('time') != self._base_time:
            self.last = dict(last)
            self.stage = 'result'
            if self.timer is not None:
                self.timer.deactivate()
            self._render()
            self._on_ended()

    def _show_progress(self, st: dict[str, Any]) -> None:
        self._show_file_count(st, st.get('done'), st.get('total'), 'Moving files to Holding')

    def _show_file_count(self, st: dict[str, Any], done: Any, total: Any, no_name: str) -> None:
        done, total = int(done or 0), int(total or 0)
        name = str(st.get('name') or '')
        self._progress_label.set_text(f'Moving {name}'.strip() if name else no_name)
        self._progress_sub.set_text(f'{done:,} of {total:,} files' if total else '')
        self._set_bar(done, total)

    def _set_bar(self, done: int, total: int) -> None:
        if total > 0:
            self._progress_bar.props(remove='indeterminate')
            self._progress_bar.set_value(min(max(done / total, 0.0), 1.0))
        else:
            self._progress_bar.props('indeterminate')

    def _on_ended(self) -> None:
        """The result is drawn."""
        if self.on_done is not None:
            self.on_done()

    def _cancel_batch(self) -> None:
        try:
            self.library.cancel_action()
        except Exception as exc:
            notify_error(f'Could not cancel: {exc}')
            return
        ui.notify(self.stopping_text, type='info')
