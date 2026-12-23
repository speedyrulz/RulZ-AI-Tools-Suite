"""Duplicates tab: identical files grouped by SHA-256, biggest waste first."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from nicegui import ui

from .actions import BUSY_TEXT, ActionDialogs, action_block_reason
from .common import copy_path, fmt_date, fmt_size, open_in_explorer


class DuplicatesTab:
    """Shows duplicate model file groups by SHA-256."""

    def __init__(self, library: Any, on_inspect: Callable[[str], None] | None = None,
                 actions: ActionDialogs | None = None) -> None:
        self.library = library
        self.on_inspect = on_inspect
        self.actions = actions or ActionDialogs(library)
        self.busy = False
        self._summary: Any = None
        self._keep_btn: Any = None
        self._list_box: Any = None
        self.lazy = False  # True (the page): nothing is drawn before the tab is opened, which refreshes it
        self._del_btns: list[tuple[Any, Any]] = []  # the drawn delete buttons only `busy` turns off, with their tooltip
        self._drawn_sig: Any = None  # what the cards show now: they are only rebuilt when this changes

    def build(self) -> None:
        with ui.column().classes('w-full gap-3'):
            with ui.row().classes('w-full items-center gap-2 rz-banner info'):
                ui.icon('info')
                ui.label('Delete this copy sends it to the holding folder on its drive. Nothing is removed for good '
                         'until you empty it on the Holding tab (or after the days set in Settings).') \
                    .classes('text-sm')

            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                self._summary = ui.label('').classes('text-xs rulz-muted')
                if callable(getattr(self.library, 'keep_one_plan', None)):
                    self._keep_btn = ui.button('Keep one copy of each', icon='filter_1', color=None,
                                               on_click=self.actions.open_keep_one) \
                        .props('outline dense no-caps size=sm')
                    self._keep_btn.tooltip('Pick which copy of every duplicate stays; the others go to Holding '
                                           'and can be restored one at a time.')
            self._list_box = ui.column().classes('w-full gap-3')

        if not self.lazy:
            self.refresh()

    def set_busy(self, busy: bool) -> None:
        if busy != self.busy:
            self.busy = busy
            if self._keep_btn is not None:
                if busy:
                    self._keep_btn.disable()
                else:
                    self._keep_btn.enable()
            for btn, tip in self._del_btns:  # the cards stay: only the buttons change
                btn.set_enabled(not busy)
                tip.set_visibility(busy)

    def refresh(self) -> None:
        if self._list_box is None:
            return
        groups = self.library.duplicates() or []
        sig = (groups,
               [action_block_reason(self.library, rec) for g in groups if len(g.get('files') or []) > 1
                for rec in g.get('files') or []])
        total_wasted = sum(int(g.get('wasted') or 0) for g in groups)
        total_copies = sum(int(g.get('count') or len(g.get('files') or [])) for g in groups)

        if self._summary is not None:
            if groups:
                self._summary.set_text(
                    f'{len(groups):,} duplicate group{"" if len(groups) == 1 else "s"} ·{fmt_size(total_wasted)} extra across {total_copies:,} copies'
                )
            else:
                self._summary.set_text('0 duplicate groups')

        if sig == self._drawn_sig:
            return  # nothing changed (the page's poll comes every second): the cards stay as they are
        self._drawn_sig = copy.deepcopy(sig)
        self._del_btns = []
        self._list_box.clear()
        with self._list_box:
            if not groups:
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2'):
                    ui.icon('check_circle', size='lg').classes('rz-ok')
                    ui.label('No duplicate files found.').classes('rz-title')
                    ui.label('Run Hash all to compare files by SHA-256 across all folders.').classes('text-xs rulz-muted')
                return

            for group in groups:
                files = group.get('files') or []
                sha = group.get('sha256') or ''
                size = group.get('size') or 0
                wasted = group.get('wasted') or 0
                count = group.get('count') or len(files)

                with ui.card().classes('w-full rulz-card p-4 gap-2'):
                    with ui.row().classes('w-full items-center justify-between flex-wrap gap-2'):
                        with ui.row().classes('items-center gap-2 flex-wrap'):
                            ui.label(f'{count} copies').classes('rz-badge rz-accent')
                            ui.label(f'{fmt_size(size)} each').classes('text-sm font-medium')
                            ui.label(f'{fmt_size(wasted)} extra').classes('text-xs rz-warn')
                        if sha:
                            ui.label(f'SHA-256: {sha[:16]}...').classes('text-xs rulz-mono rulz-muted')

                    ui.separator()

                    for rec in files:
                        key = rec['key']
                        with ui.row().classes('w-full items-center justify-between gap-2 py-1 flex-wrap'):
                            with ui.column().classes('gap-0 min-w-0 flex-1'):
                                with ui.row().classes('items-center gap-2 flex-wrap'):
                                    ui.label(rec.get('name', '')).classes('text-sm font-medium')
                                    ui.label(rec.get('root_label', '')).classes('rz-badge rz-muted')
                                    if rec.get('is_link'):
                                        ui.label('Symlink').classes('rz-badge rz-muted')
                                    if rec.get('mtime'):
                                        ui.label(fmt_date(rec['mtime'])).classes('text-xs rulz-faint')
                                ui.label(rec.get('path', '')).classes('text-xs rulz-mono rulz-muted break-all')

                            with ui.row().classes('items-center gap-1 no-wrap'):
                                if self.on_inspect is not None:
                                    ui.button('Inspect', icon='visibility', on_click=lambda k=key: self.on_inspect(k)) \
                                        .props('flat dense no-caps size=sm')
                                ui.button('Open folder', icon='folder_open',
                                          on_click=lambda k=key: open_in_explorer(self.library, k)) \
                                    .props('flat dense no-caps size=sm')
                                ui.button('Copy path', icon='content_copy',
                                          on_click=lambda k=key: copy_path(self.library, k)) \
                                    .props('flat dense no-caps size=sm')
                                if len(files) > 1:  # never offered on the last remaining copy of a group
                                    reason = action_block_reason(self.library, rec)
                                    del_btn = ui.button('Delete this copy', icon='delete_outline',
                                                        on_click=lambda k=key: self.actions.open_delete(k),
                                                        color=None) \
                                        .props('unelevated dense no-caps size=sm').classes('rz-danger-btn')
                                    if reason:
                                        del_btn.disable()
                                        del_btn.tooltip(reason)
                                    else:
                                        with del_btn:
                                            tip = ui.tooltip(BUSY_TEXT)
                                        tip.set_visibility(self.busy)
                                        del_btn.set_enabled(not self.busy)
                                        self._del_btns.append((del_btn, tip))
