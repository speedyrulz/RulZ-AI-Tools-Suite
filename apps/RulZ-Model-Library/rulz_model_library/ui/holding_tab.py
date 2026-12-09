"""Holding tab: files deleted or moved by the app, waiting in the holding folders until removed or restored."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import background_tasks, run, ui

from .actions import REASON_LABELS, ActionDialogs, holding_days
from .common import fmt_date, fmt_size, notify_error


def holding_folders(entries: list[dict[str, Any]]) -> list[str]:
    """The holding folders in use, read from the entry strings ('<side>|<folder>|<id>') for display only."""
    out: list[str] = []
    for e in entries:
        parts = str(e.get('entry') or '').split('|', 2)
        if len(parts) == 3 and parts[1] not in out:
            out.append(parts[1])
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
        self._token = 0

    def build(self) -> None:
        with ui.column().classes('w-full gap-3'):
            with ui.row().classes('w-full items-start gap-2 rz-banner info no-wrap'):
                ui.icon('info')
                ui.label('Deleted files wait here, on the same drive, until they are removed for good. '
                         'Deleting frees no space until then.').classes('text-sm')
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                self._summary = ui.label('').classes('text-xs rulz-muted break-all')
                self._empty_all_btn = ui.button('Empty all', icon='delete_forever', on_click=self._empty_all,
                                                color=None) \
                    .props('unelevated dense no-caps').classes('rz-danger-btn')
                self._empty_all_btn.set_visibility(False)
            self._list_box = ui.column().classes('w-full gap-3')

    def set_busy(self, busy: bool) -> None:
        if busy != self.busy:
            self.busy = busy
            self.render()

    def refresh(self) -> None:
        """Read the holding folders in the background (held() can run the WSL agent), then redraw."""
        if self._list_box is None and self.on_count is None:
            return
        background_tasks.create(self.refresh_async(), name='holding-refresh')

    async def refresh_async(self) -> None:
        self._token += 1
        token = self._token
        try:
            entries = await run.io_bound(self.library.held)
        except ValueError as exc:
            notify_error(str(exc))
            return
        except Exception as exc:
            notify_error(f'Could not read the holding folders: {exc}')
            return
        if token != self._token:
            return
        self.entries = list(entries or [])
        if self.on_count is not None:
            self.on_count(len(self.entries))
        self.render()

    def render(self) -> None:
        if self._list_box is None:
            return
        entries = self.entries
        total = sum(int(e.get('size') or 0) for e in entries)
        folders = holding_folders(entries)
        if self._summary is not None:
            if entries:
                where = ', '.join(folders)
                self._summary.set_text(
                    f'{len(entries):,} held · {fmt_size(total)} in total' + (f' · Holding folders: {where}' if where else ''))
            else:
                self._summary.set_text('Nothing is held.')
        if self._empty_all_btn is not None:
            self._empty_all_btn.set_visibility(bool(entries))
            if self.busy:
                self._empty_all_btn.disable()
            else:
                self._empty_all_btn.enable()

        self._list_box.clear()
        with self._list_box:
            if not entries:
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2'):
                    ui.icon('inventory', size='lg').classes('rulz-muted')
                    ui.label('Nothing in the holding folder.').classes('rz-title')
                    days = holding_days(self.library)
                    ui.label('Files you delete or move away from their folder wait here. '
                             + ('They are removed for good after %d day%s.' % (days, '' if days == 1 else 's')
                                if days > 0 else 'They are kept until you empty them.')) \
                        .classes('text-xs rulz-muted')
                return
            for e in entries:
                self._render_row(e)

    def _render_row(self, e: dict[str, Any]) -> None:
        files = e.get('files') or []
        first = files[0] if files else {}
        extra = max(len(files) - 1, 0)
        unusable = e.get('state') in ('damaged', 'orphan')
        with ui.card().classes('w-full rulz-card p-4 gap-2'):
            with ui.row().classes('w-full items-start justify-between gap-2 flex-wrap'):
                with ui.column().classes('gap-1 min-w-0 flex-1'):
                    with ui.row().classes('items-center gap-2 flex-wrap'):
                        ui.label(first.get('name') or e.get('id', '')).classes('text-sm font-medium break-all')
                        ui.label(REASON_LABELS.get(e.get('reason') or '', (e.get('reason') or 'Held').capitalize())) \
                            .classes('rz-badge rz-muted')
                        if extra:
                            ui.label(f'+{extra} side file{"" if extra == 1 else "s"}').classes('rz-badge rz-muted')
                    if first.get('orig_path'):
                        ui.label(first['orig_path']).classes('text-xs rulz-mono rulz-muted break-all')
                    with ui.row().classes('items-center gap-3 flex-wrap'):
                        ui.label(fmt_size(e.get('size'))).classes('text-xs rulz-mono')
                        if e.get('held_at'):
                            ui.label(f'Held {fmt_date(e["held_at"])}').classes('text-xs rulz-faint')
                        if unusable or e.get('problem') or (e.get('state') or 'held') != 'held':
                            ui.label('Not removed automatically').classes('text-xs rulz-muted')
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
                    elif self.busy:
                        restore.disable()
                        empty.disable()

    def _restore(self, entry: dict[str, Any]) -> None:
        self.actions.open_restore(entry)

    def _empty(self, entries: list[dict[str, Any]]) -> None:
        self.actions.open_empty(entries)

    def _empty_all(self) -> None:
        self.actions.open_empty(list(self.entries))
