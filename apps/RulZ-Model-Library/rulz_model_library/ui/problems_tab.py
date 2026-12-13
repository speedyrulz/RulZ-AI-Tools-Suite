"""Problems tab: damaged headers, differing copies, and HF cache hash mismatches."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from nicegui import ui

from .common import copy_path, flag_label, flag_tone, fmt_date, fmt_size, kind_label, open_in_explorer


class ProblemsTab:
    """Lists files with flags other than 'duplicate'."""

    def __init__(self, library: Any, on_inspect: Callable[[str], None] | None = None) -> None:
        self.library = library
        self.on_inspect = on_inspect
        self._summary: Any = None
        self._list_box: Any = None
        self._drawn_sig: Any = None  # what the cards show now: they are only rebuilt when this changes

    def build(self) -> None:
        with ui.column().classes('w-full gap-3'):
            with ui.row().classes('w-full items-center gap-2 rz-banner info'):
                ui.icon('info')
                ui.label(
                    'Files listed here are only reported, never changed by this tab, and may be damaged copies. '
                    'Use the Library tab to rename, move or delete one.'
                ).classes('text-sm')

            self._summary = ui.label('').classes('text-xs rulz-muted')
            self._list_box = ui.column().classes('w-full gap-3')

        self.refresh()

    def refresh(self) -> None:
        if self._list_box is None:
            return
        items = self.library.problems() or []
        if self._summary is not None:
            n = len(items)
            self._summary.set_text(f'{n:,} file with issues' if n == 1 else f'{n:,} files with issues')

        if items == self._drawn_sig:
            return  # nothing changed (the page's poll comes every second): the cards stay as they are
        self._drawn_sig = copy.deepcopy(items)
        self._list_box.clear()
        with self._list_box:
            if not items:
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2'):
                    ui.icon('check_circle', size='lg').classes('rz-ok')
                    ui.label('No problems found.').classes('rz-title')
                    ui.label('Damaged headers, differing copies, and Hugging Face hash mismatches appear here.') \
                        .classes('text-xs rulz-muted')
                return

            for rec in items:
                key = rec['key']
                problem_flags = [f for f in (rec.get('flags') or []) if f.lower() != 'duplicate']
                with ui.card().classes('w-full rulz-card p-4 gap-2'):
                    with ui.row().classes('w-full items-start justify-between gap-2 flex-wrap'):
                        with ui.column().classes('gap-1 min-w-0 flex-1'):
                            with ui.row().classes('items-center gap-2 flex-wrap'):
                                for fl in problem_flags:
                                    ui.label(flag_label(fl)).classes(f'rz-badge {flag_tone(fl)}')
                                ui.label(rec.get('name', '')).classes('text-sm font-medium')
                                ui.label(kind_label(rec.get('kind', ''))).classes('rz-badge rz-muted')
                                ui.label(fmt_size(rec.get('size'))).classes('text-xs rulz-mono rulz-muted')
                                ui.label(rec.get('root_label', '')).classes('text-xs rulz-muted')
                                if rec.get('mtime'):
                                    ui.label(fmt_date(rec['mtime'])).classes('text-xs rulz-faint')

                            ui.label(rec.get('path', '')).classes('text-xs rulz-mono rulz-muted break-all')

                            if not rec.get('header_ok', True) and rec.get('error'):
                                ui.label(f"Header error: {rec['error']}").classes('text-xs rz-err')

                            hf = rec.get('hf')
                            if isinstance(hf, dict) and hf.get('ok') is False:
                                expected = hf.get('expected_sha256') or ''
                                actual = rec.get('sha256') or ''
                                ui.label(
                                    f"Hugging Face cache mismatch (expected {expected[:12]}..., got {actual[:12]}...)."
                                ).classes('text-xs rz-err rulz-mono')

                            if any(f.lower() == 'copies differ' for f in problem_flags):
                                ui.label(
                                    'Another file with the same name has different contents. One copy may be incomplete or altered.'
                                ).classes('text-xs rz-warn')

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
