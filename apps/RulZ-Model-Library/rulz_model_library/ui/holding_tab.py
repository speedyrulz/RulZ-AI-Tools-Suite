"""Holding tab: files deleted or moved by the app, waiting in the holding folders until removed or restored."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable
from typing import Any

from nicegui import background_tasks, run, ui

from ..space import not_checked
from .actions import DEBOUNCE_SECONDS, REASON_LABELS, ActionDialogs, holding_days
from .common import Pages, fmt_date, fmt_size, in_slot, notify_error

HISTORY_COLUMNS: list[dict[str, Any]] = [
    {'name': 'when', 'label': 'When', 'field': 'when', 'align': 'left'},
    {'name': 'what', 'label': 'Action', 'field': 'what', 'align': 'left'},
    {'name': 'name', 'label': 'File', 'field': 'name', 'align': 'left'},
    {'name': 'frm', 'label': 'From', 'field': 'frm', 'align': 'left'},
    {'name': 'to', 'label': 'To', 'field': 'to', 'align': 'left'},
    {'name': 'result', 'label': 'Result', 'field': 'result', 'align': 'left'},
]


def holding_folders(entries: list[dict[str, Any]]) -> list[str]:
    """The holding folders in use, read from the entry strings ('<side>|<folder>|<id>') for display only."""
    out: list[str] = []
    for e in entries:
        parts = str(e.get('entry') or '').split('|', 2)
        if len(parts) == 3 and parts[1] not in out:
            out.append(parts[1])
    return out


def emptiable(e: dict[str, Any]) -> bool:
    """Empty all removes this entry (the Library's rule: not a damaged entry, not one without a journal, not one in a
    holding folder that is not private). Entries from a Library that does not say follow their state."""
    flag = e.get('emptiable')
    return bool(flag) if flag is not None else e.get('state') not in ('damaged', 'orphan')


def empty_all_size(entries: list[dict[str, Any]]) -> int:
    """Bytes Empty all would free: the entries it would remove (always the whole holding list; an entry whose kept
    copy was never confirmed is left out, 0.9.0)."""
    return sum(int(e.get('size') or 0) for e in entries if emptiable(e) and not not_checked(e))


def filter_entries(entries: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """The entries whose file names or original paths hold every word of text (case-insensitive)."""
    words = [w for w in (text or '').lower().split() if w]
    if not words:
        return list(entries)
    out = []
    for e in entries:
        hay = ' '.join(f'{f.get("name") or ""} {f.get("orig_path") or ""}' for f in e.get('files') or []).lower()
        if all(w in hay for w in words):
            out.append(e)
    return out


def history_rows(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The Library's action history as table rows (text only)."""
    out = []
    for n, h in enumerate(raw):
        result = str(h.get('result') or '')
        if result == 'done':
            text = 'Done: nothing was changed' if h.get('unchanged') else 'Done'  # a repair of a file that is fine
        elif result == 'failed':
            text = 'Failed: ' + (str(h.get('reason') or '') or 'no reason given')
        elif result == 'not checked':  # 0.9.0 round 4: moved, but the kept copy could not be confirmed
            text = 'Not checked: ' + (str(h.get('reason') or '') or 'the kept copy was not confirmed')
        elif result == 'running':
            text = 'Running'
        else:
            text = 'Never finished'
        what = str(h.get('label') or h.get('op') or '')
        if h.get('batch') and h.get('op') not in ('batch', 'backup-batch', 'backup-check'):  # not the batch's own row
            what += ' (in a batch)'  # one file of a batch move to Holding
        out.append({'id': n, 'when': fmt_date(h.get('time')), 'what': what,
                    'name': str(h.get('name') or ''), 'frm': str(h.get('from') or ''), 'to': str(h.get('to') or ''),
                    'result': text})
    return out


class HoldingTab:
    """One row per held entry, with Restore and Empty, and Empty all."""

    def __init__(self, library: Any, actions: ActionDialogs, on_count: Callable[[int], None] | None = None) -> None:
        self.library = library
        self.actions = actions
        self.on_count = on_count
        self.entries: list[dict[str, Any]] = []
        self.busy = False
        self._summary: Any = None
        self._list_box: Any = None
        self._empty_all_btn: Any = None
        self._busy_btns: list[Any] = []  # the drawn Restore and Empty buttons only `busy` turns off
        self._drawn_sig: Any = None  # what the list shows now: it is only rebuilt when this changes
        self._token = 0
        self._was_read = False
        self.problems: list[str] = []  # the sides the last read could not list, with the reason
        self.search = ''  # the applied filter of the list (name or original path)
        self._search_input: Any = None
        self._search_handle: Any = None  # the wait before a typed search is applied
        self._client: Any = None
        self._free_label: Any = None
        self._history_btn: Any = None
        self._history_dialog: Any = None
        self._history_table: Any = None
        self._pages = Pages()

    def build(self) -> None:
        self._client = ui.context.client
        with ui.column().classes('w-full gap-3'):
            with ui.row().classes('w-full items-start gap-2 rz-banner info no-wrap'):
                ui.icon('info')
                ui.label('Deleted files wait here, on the same drive, until they are removed for good. '
                         'Deleting frees no space until then.').classes('text-sm')
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                with ui.column().classes('gap-0 min-w-0'):
                    self._summary = ui.label('').classes('text-xs rulz-muted break-all')
                    self._free_label = ui.label('').classes('text-xs rulz-muted')
                    self._free_label.set_visibility(False)
                with ui.row().classes('items-center gap-2'):
                    self._history_btn = ui.button('History', icon='history', on_click=self._open_history, color=None) \
                        .props('outline dense no-caps')
                    self._history_btn.tooltip('The rename, move, delete, restore and empty actions of the past')
                    self._empty_all_btn = ui.button('Empty all', icon='delete_forever', on_click=self._empty_all,
                                                    color=None) \
                        .props('unelevated dense no-caps').classes('rz-danger-btn')
                    self._empty_all_btn.set_visibility(False)
            self._search_input = ui.input(placeholder='Search held files by name or original path...') \
                .props('dense outlined clearable').classes('w-full max-w-[520px]')
            self._search_input.on_value_change(lambda e: self._on_search(e.value))
            self._search_input.on('keydown.enter', lambda _=None: self._search_now())
            self._list_box = ui.column().classes('w-full gap-3')

    def set_busy(self, busy: bool) -> None:
        if busy != self.busy:
            self.busy = busy
            for btn in self._busy_btns + ([self._empty_all_btn] if self._empty_all_btn is not None else []):
                btn.set_enabled(not busy)

    def show(self) -> None:
        """The tab was opened: draw what the last read found, and read again."""
        if self._was_read:
            self.render()
        self.refresh()

    def refresh(self, draw: bool = True) -> None:
        """Read the holding folders in the background (held() can run the WSL agent), then redraw. draw=False (the page
        opens on another tab): the entries are only counted, and drawn when the tab is opened."""
        if self._list_box is None and self.on_count is None:
            return
        background_tasks.create(self.refresh_async(draw), name='holding-refresh')

    async def refresh_async(self, draw: bool = True) -> None:
        self._token += 1
        token = self._token
        try:
            entries = await run.io_bound(self.library.held)
        except ValueError as exc:
            with in_slot(self._list_box):
                notify_error(str(exc))
            return
        except Exception as exc:
            with in_slot(self._list_box):
                notify_error(f'Could not read the holding folders: {exc}')
            return
        if token != self._token:
            return
        self.entries = list(entries or [])
        problems = getattr(self.library, 'held_problems', None)
        self.problems = list(problems()) if callable(problems) else []
        self._was_read = True
        if self.on_count is not None:
            self.on_count(len(self.entries))
        if draw:
            self.render()

    def render(self) -> None:
        if self._list_box is None:
            return
        entries = self.entries
        total = sum(int(e.get('size') or 0) for e in entries)
        folders = holding_folders(entries)
        shown = filter_entries(entries, self.search)
        if self._summary is not None:
            if entries:
                where = ', '.join(folders)
                self._summary.set_text(
                    f'{len(entries):,} held · {fmt_size(total)} in total' + (f' · Holding folders: {where}' if where else '')
                    + (f' · Showing {len(shown):,} of {len(entries):,}' if len(shown) != len(entries) else ''))
            else:
                self._summary.set_text('The list is not complete.' if self.problems else 'Nothing is held.')
        if self._free_label is not None:
            # always the whole holding list: the search only filters what is drawn, Empty all still takes everything
            self._free_label.set_text(f'Emptying all would free {fmt_size(empty_all_size(entries))} of all held files')
            self._free_label.set_visibility(bool(entries))
        if self._empty_all_btn is not None:
            self._empty_all_btn.set_visibility(bool(entries))
            if self.busy:
                self._empty_all_btn.disable()
            else:
                self._empty_all_btn.enable()

        days = holding_days(self.library)
        sig = (entries, self.search, days, self.problems)
        if sig == self._drawn_sig:
            return
        self._drawn_sig = copy.deepcopy(sig)
        self._busy_btns = []
        self._list_box.clear()
        with self._list_box:
            for text in self.problems:
                with ui.row().classes('w-full items-start gap-2 rz-banner err no-wrap'):
                    ui.icon('error_outline')
                    ui.label(f'These holding folders could not be read, so files held there are not shown. {text}. '
                             'The files were not removed: open this tab again to try again.') \
                        .classes('text-sm')
            if not entries and self.problems:
                return
            if not entries:
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2'):
                    ui.icon('inventory', size='lg').classes('rulz-muted')
                    ui.label('Nothing in the holding folder.').classes('rz-title')
                    ui.label('Files you delete or move away from their folder wait here. '
                             + ('They are removed for good after %d day%s.' % (days, '' if days == 1 else 's')
                                if days > 0 else 'They are kept until you empty them.')) \
                        .classes('text-xs rulz-muted')
                return
            if not shown:
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2'):
                    ui.icon('search_off', size='lg').classes('rulz-muted')
                    ui.label('No held file matches the search.').classes('rz-title')
                return
            self._pages.draw(shown, self._render_row)

    def _render_row(self, e: dict[str, Any]) -> None:
        files = e.get('files') or []
        first = files[0] if files else {}
        extra = max(len(files) - 1, 0)
        unusable = e.get('state') in ('damaged', 'orphan')
        with ui.card().classes('w-full rulz-card p-4 gap-2'):
            with ui.row().classes('w-full items-start justify-between gap-2 flex-wrap'):
                with ui.column().classes('gap-1 min-w-0 flex-1').style('flex-basis: 360px'):
                    with ui.row().classes('items-center gap-2 flex-wrap'):
                        ui.label(first.get('name') or e.get('id', '')).classes('text-sm font-medium break-all')
                        ui.label(REASON_LABELS.get(e.get('reason') or '', (e.get('reason') or 'Held').capitalize())) \
                            .classes('rz-badge rz-muted')
                        if extra:
                            ui.label(f'+{extra} side file{"" if extra == 1 else "s"}').classes('rz-badge rz-muted')
                        repaired = e.get('reason') == 'repair'  # 0.17.0: kept until the user empties it
                        if e.get('check_pending') and not repaired:  # 0.9.0: Keep one copy, never confirmed
                            with ui.row().classes('items-center gap-1 no-wrap rz-badge rz-warn') \
                                    .tooltip("This file's kept copy was never confirmed after the move. It may be the "
                                             'only copy. Empty all leaves it out.'):
                                ui.icon('help_outline', size='xs')
                                ui.label('Not checked')
                    if first.get('orig_path'):
                        ui.label(first['orig_path']).classes('text-xs rulz-mono rulz-muted break-all')
                    with ui.row().classes('items-center gap-3 flex-wrap'):
                        ui.label(fmt_size(e.get('size'))).classes('text-xs rulz-mono')
                        if e.get('held_at'):
                            ui.label(f'Held {fmt_date(e["held_at"])}').classes('text-xs rulz-faint')
                        if unusable or e.get('problem') or (e.get('state') or 'held') != 'held' \
                                or (e.get('check_pending') and not repaired):
                            ui.label('Not removed automatically').classes('text-xs rulz-muted')
                        elif repaired:
                            ui.label('Kept until you empty it yourself').classes('text-xs rulz-muted')
                        elif e.get('expires_at'):
                            ui.label(f'Removed for good on {fmt_date(e["expires_at"])[:10]}').classes('text-xs rulz-muted')
                        else:
                            ui.label('Kept until you empty it').classes('text-xs rulz-muted')
                    if e.get('problem'):
                        ui.label(str(e['problem'])).classes('text-xs rz-warn')
                    if e.get('note'):
                        ui.label(str(e['note'])).classes('text-xs rulz-muted')
                with ui.row().classes('items-center gap-1 no-wrap'):
                    restore = ui.button('Restore', icon='restore', on_click=lambda _=None, ent=e: self._restore(ent),
                                        color=None).props('outline dense no-caps size=sm')
                    empty = ui.button('Empty', icon='delete_forever', on_click=lambda _=None, ent=e: self._empty([ent]),
                                      color=None).props('unelevated dense no-caps size=sm').classes('rz-danger-btn')
                    if unusable:  # a damaged or orphan entry: the Library refuses both, so the buttons say why
                        why = str(e.get('problem') or 'This entry cannot be used.')
                        for btn in (restore, empty):
                            btn.disable()
                            btn.tooltip(why)
                    else:
                        if not emptiable(e):  # the Library refuses Empty for it (Restore still works)
                            empty.disable()
                            empty.tooltip('The move into holding did not finish: use Restore.'
                                          if (e.get('state') or 'held') != 'held'
                                          else str(e.get('problem') or 'This entry cannot be emptied.'))
                        usable = [restore, empty] if emptiable(e) else [restore]
                        self._busy_btns += usable
                        if self.busy:
                            for btn in usable:
                                btn.disable()

    # ---- search (the same wait as the Library tab's search)

    def _on_search(self, value: str | None) -> None:
        """Typing waits until the user stops for DEBOUNCE_SECONDS; emptying the box, or no event loop to wait on,
        applies at once."""
        self._cancel_pending_search()
        text = (value or '').strip()
        if not text:
            self._apply_search(text)
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._apply_search(text)
            return
        self._search_handle = loop.call_later(DEBOUNCE_SECONDS, self._apply_pending_search, text)

    def _cancel_pending_search(self) -> None:
        if self._search_handle is not None:
            self._search_handle.cancel()
            self._search_handle = None

    def _apply_pending_search(self, text: str) -> None:
        self._search_handle = None
        if self._client is not None:
            with self._client:
                self._apply_search(text)
        else:
            self._apply_search(text)

    def _search_now(self) -> None:
        """Enter in the search box: apply what is typed without waiting."""
        self._cancel_pending_search()
        self._apply_search(((self._search_input.value if self._search_input is not None else '') or '').strip())

    def _apply_search(self, text: str) -> None:
        if text == self.search:
            return
        self.search = text
        self._pages = Pages()
        self.render()

    # ---- history of file actions (read-only dialog)

    async def _open_history(self) -> None:
        read = getattr(self.library, 'action_history', None)
        if not callable(read):
            notify_error('The history is not available.')
            return
        try:
            raw = await run.io_bound(read)
        except Exception as exc:
            notify_error(f'Could not read the history: {exc}')
            return
        rows = history_rows(list(raw or []))
        with ui.dialog() as dialog, ui.card().classes('rulz-card p-4 gap-3 w-[1100px] max-w-[96vw]'):
            ui.label('History of file actions').classes('rz-title')
            ui.label('Newest first, the last 500 actions. This list only shows what was done; it changes nothing.') \
                .classes('text-xs rulz-muted')
            if rows:
                self._history_table = ui.table(columns=HISTORY_COLUMNS, rows=rows, row_key='id',
                                               pagination={'rowsPerPage': 25}).classes('w-full rulz-table') \
                    .props('flat bordered dense')
            else:
                self._history_table = None
                ui.label('No file action has been done yet.').classes('text-sm rulz-muted')
            with ui.row().classes('w-full justify-end'):
                ui.button('Close', color=None, on_click=dialog.close).props('flat dense no-caps')
        self._history_dialog = dialog
        dialog.on('hide', lambda _=None: dialog.delete())  # made on each click: removed when it closes
        dialog.open()

    def _restore(self, entry: dict[str, Any]) -> None:
        self.actions.open_restore(entry)

    def _empty(self, entries: list[dict[str, Any]]) -> None:
        self.actions.open_empty(entries)

    def _empty_all(self) -> None:
        self.actions.open_empty(list(self.entries), all_=True)
