"""Library tab: filter chips, totals line, sortable model table, and detail panel."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from nicegui import run, ui

from .actions import BUSY_TEXT, ActionDialogs, action_block_reason
from .common import (
    copy_path,
    flag_label,
    flag_tone,
    fmt_date,
    fmt_size,
    hash_state_label,
    hash_state_tone,
    kind_label,
    notify_error,
    notify_ok,
    open_in_explorer,
)

TABLE_COLUMNS: list[dict[str, Any]] = [
    {'name': 'name', 'label': 'Name', 'field': 'name', 'align': 'left', 'sortable': True},
    {'name': 'kind_display', 'label': 'Kind', 'field': 'kind_display', 'align': 'left', 'sortable': True},
    {'name': 'base_model', 'label': 'Base model', 'field': 'base_model', 'align': 'left', 'sortable': True},
    {'name': 'size', 'label': 'Size', 'field': 'size', 'align': 'right', 'sortable': True},
    {'name': 'root_label', 'label': 'Source', 'field': 'root_label', 'align': 'left', 'sortable': True},
    {'name': 'hash_display', 'label': 'Hash', 'field': 'hash_display', 'align': 'left', 'sortable': True},
    {'name': 'run_display', 'label': 'Run', 'field': 'run_display', 'align': 'left', 'sortable': True},
    {'name': 'flags_display', 'label': 'Flags', 'field': 'flags_display', 'align': 'left', 'sortable': True},
]


def _to_row(rec: dict[str, Any]) -> dict[str, Any]:
    flags = list(rec.get('flags') or [])
    run_info = rec.get('run')
    run_job = run_info.get('job', '') if isinstance(run_info, dict) else ''
    hash_state = rec.get('hash_state') or 'none'
    return {
        'key': rec['key'],
        'name': rec.get('name', ''),
        'kind_display': kind_label(rec.get('kind', '')),
        'base_model': rec.get('base_model', ''),
        'size': int(rec.get('size') or 0),
        'size_display': fmt_size(rec.get('size')),
        'root_label': rec.get('root_label', ''),
        'hash_state': hash_state,
        'hash_display': hash_state_label(hash_state),
        'hash_tone': hash_state_tone(hash_state),
        'run_display': run_job,
        'flags': [{'label': flag_label(f), 'tone': flag_tone(f)} for f in flags],
        'flags_display': ', '.join(flag_label(f) for f in flags),
    }


class LibraryTab:
    """Main inventory table with facet filter chips and a detail inspector panel."""

    def __init__(self, library: Any, actions: ActionDialogs | None = None) -> None:
        self.library = library
        self.actions = actions or ActionDialogs(library)
        self.busy = False
        self.search: str = ''
        self.root_id: str = ''
        self.kind: str = ''
        self.base_model: str = ''
        self.flag: str = ''
        self.linked_only: bool = False
        self.selected_key: str | None = None

        self._chips_box: Any = None
        self._source_box: Any = None  # source and kind chips
        self._base_box: Any = None  # the base-model select
        self._flags_box: Any = None  # flag chips, "From a RulZ run", "Clear filters"
        self._totals_label: Any = None
        self._export_btn: Any = None
        self._table: Any = None
        self._detail_box: Any = None
        # what is drawn now: a part is only rebuilt (or sent to the browser) when its own data differs from this
        self._source_sig: Any = None
        self._base_sig: Any = None
        self._flags_sig: Any = None
        self._base_select: Any = None
        self._drawn_rows: list[dict[str, Any]] | None = None
        self._detail_sig: Any = None
        # set by the page: empties the top bar search box (the page owns that input)
        self.clear_search_box: Callable[[], None] | None = None

    def build(self) -> None:
        with ui.column().classes('w-full gap-3'):
            self._chips_box = ui.column().classes('w-full gap-2')
            with self._chips_box:
                self._source_box = ui.row().classes('w-full items-center flex-wrap gap-2')
                with ui.row().classes('w-full items-center flex-wrap gap-2'):
                    self._base_box = ui.row().classes('items-center gap-2')
                    self._flags_box = ui.row().classes('items-center flex-wrap gap-2')
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                self._totals_label = ui.label('').classes('text-xs rulz-muted')
                self._export_btn = ui.button('Export CSV', icon='download', on_click=self._export_csv, color=None) \
                    .props('outline dense no-caps size=sm')
                self._export_btn.tooltip('Download the list as it is filtered now, as a spreadsheet file (CSV)')

            with ui.element('div').classes('w-full grid grid-cols-1 lg:grid-cols-12 gap-4 items-start'):
                with ui.column().classes('lg:col-span-8 w-full min-w-0'):
                    self._table = ui.table(
                        columns=TABLE_COLUMNS,
                        rows=[],
                        row_key='key',
                        pagination={'rowsPerPage': 50, 'sortBy': 'name', 'descending': False},
                    ).classes('w-full rulz-table').props('flat bordered dense')
                    self._table.add_slot(
                        'body-cell-size',
                        '<q-td :props="props" class="rulz-mono text-xs">{{ props.row.size_display }}</q-td>',
                    )
                    self._table.add_slot(
                        'body-cell-hash_display',
                        '<q-td :props="props">'
                        '<span :class="\'rz-badge \' + props.row.hash_tone">{{ props.row.hash_display }}</span>'
                        '</q-td>',
                    )
                    self._table.add_slot(
                        'body-cell-flags_display',
                        '<q-td :props="props">'
                        '<div class="row items-center gap-1 no-wrap">'
                        '<span v-for="fl in props.row.flags" :key="fl.label" '
                        ':class="\'rz-badge \' + fl.tone">{{ fl.label }}</span>'
                        '</div>'
                        '</q-td>',
                    )
                    self._table.on('rowClick', self._on_row_click)

                with ui.card().classes('lg:col-span-4 w-full rulz-card p-4 gap-3') as detail_card:
                    self._detail_box = detail_card

        self.refresh()

    def set_busy(self, busy: bool) -> None:
        """An action or a scan is running: file actions stay off until it ends."""
        if busy != self.busy:
            self.busy = busy
            self.refresh_detail()

    def set_search(self, text: str) -> None:
        text = (text or '').strip()
        if text == self.search:
            return
        self.search = text
        self._render_chips()  # "Clear filters" shows while a search is set
        self.refresh_table()

    def select_file(self, key: str) -> None:
        self.selected_key = key
        self.refresh_detail()

    def _has_filters(self) -> bool:
        return bool(self.search or self.root_id or self.kind or self.base_model or self.flag or self.linked_only)

    def _clear_filters(self) -> None:
        self.search = ''
        self.root_id = ''
        self.kind = ''
        self.base_model = ''
        self.flag = ''
        self.linked_only = False
        if self.clear_search_box is not None:
            self.clear_search_box()  # the top bar box shows what is searched: it goes empty too
        self.refresh()

    def _toggle_filter(self, attr: str, value: str) -> None:
        current = getattr(self, attr)
        setattr(self, attr, '' if current == value else value)
        self.refresh()

    def _toggle_linked(self) -> None:
        self.linked_only = not self.linked_only
        self.refresh()

    def refresh(self, force: bool = True) -> None:
        """Redraw all three parts. `force=False` (the status poll): only the parts whose data changed."""
        self._render_chips(force)
        self.refresh_table(force)
        self.refresh_detail(force)

    def refresh_changed(self) -> None:
        self.refresh(force=False)

    def _render_chips(self, force: bool = False) -> None:
        if self._chips_box is None or self._source_box is None:
            return
        facets = self.library.facets() or {}
        roots_by_id = {r.id: r.label for r in self.library.roots()}
        root_counts: dict[str, int] = facets.get('roots') or {}
        kind_counts: dict[str, int] = facets.get('kinds') or {}
        base_counts: dict[str, int] = facets.get('base_models') or {}
        flag_counts: dict[str, int] = facets.get('flags') or {}

        source_sig = (tuple(sorted(root_counts.items())), tuple(sorted(kind_counts.items())),
                      tuple(sorted((rid, roots_by_id.get(rid, rid)) for rid in root_counts)), self.root_id, self.kind)
        if force or source_sig != self._source_sig:
            self._source_sig = source_sig
            self._source_box.clear()
            with self._source_box:
                if root_counts:
                    ui.label('Source').classes('text-xs rulz-muted font-medium')
                    for rid, count in sorted(root_counts.items(), key=lambda x: -x[1]):
                        label = f'{roots_by_id.get(rid, rid)} ({count})'
                        btn = ui.button(
                            label,
                            on_click=lambda _=None, r=rid: self._toggle_filter('root_id', r),
                            color=None,
                        ).props('flat dense no-caps').classes('rz-chip')
                        if self.root_id == rid:
                            btn.classes('rz-on')

                if kind_counts:
                    ui.label('Kind').classes('text-xs rulz-muted font-medium ml-2')
                    for k, count in sorted(kind_counts.items(), key=lambda x: -x[1]):
                        label = f'{kind_label(k)} ({count})'
                        btn = ui.button(
                            label,
                            on_click=lambda _=None, kv=k: self._toggle_filter('kind', kv),
                            color=None,
                        ).props('flat dense no-caps').classes('rz-chip')
                        if self.kind == k:
                            btn.classes('rz-on')

        # the base-model select is a part of its own: it is only replaced when its options change (an open list
        # of a select that is replaced closes in the browser); its value follows self.base_model
        options: dict[str, str] = {}
        if base_counts:
            options = {'': 'All base models'}
            for b, count in sorted(base_counts.items(), key=lambda x: -x[1]):
                if b:
                    options[b] = f'{b} ({count})'
            if len(options) <= 1:
                options = {}
        base_sig = tuple(options.items())
        if force or base_sig != self._base_sig:
            self._base_sig = base_sig
            self._base_select = None
            self._base_box.clear()
            if options:
                with self._base_box:
                    sel = ui.select(
                        options=options,
                        value=self.base_model if self.base_model in options else '',
                        on_change=lambda e: self._set_base_model(e.value),
                    ).props('dense outlined options-dense').classes('min-w-[200px]')
                    sel.tooltip('Filter by base model')
                    self._base_select = sel
        elif self._base_select is not None:
            want = self.base_model if self.base_model in options else ''
            if (self._base_select.value or '') != want:
                self._base_select.set_value(want)

        flags_sig = (tuple(sorted(flag_counts.items())), self.flag, self.linked_only, self._has_filters())
        if force or flags_sig != self._flags_sig:
            self._flags_sig = flags_sig
            self._flags_box.clear()
            with self._flags_box:
                if flag_counts:
                    ui.label('Flags').classes('text-xs rulz-muted font-medium')
                    for fl, count in sorted(flag_counts.items(), key=lambda x: -x[1]):
                        label = f'{flag_label(fl)} ({count})'
                        btn = ui.button(
                            label,
                            on_click=lambda _=None, fv=fl: self._toggle_filter('flag', fv),
                            color=None,
                        ).props('flat dense no-caps').classes('rz-chip')
                        if self.flag == fl:
                            btn.classes('rz-on')

                run_btn = ui.button(
                    'From a RulZ run',
                    icon='auto_awesome',
                    on_click=self._toggle_linked,
                    color=None,
                ).props('flat dense no-caps').classes('rz-chip')
                if self.linked_only:
                    run_btn.classes('rz-on')

                if self._has_filters():
                    ui.button('Clear filters', icon='close', on_click=self._clear_filters, color=None) \
                        .props('flat dense no-caps').classes('rz-icon-btn text-xs')

    def _set_base_model(self, value: str | None) -> None:
        new_val = value or ''
        if new_val != self.base_model:
            self.base_model = new_val
            self._render_chips()  # "Clear filters" shows now
            self.refresh_table()

    def refresh_table(self, force: bool = True) -> None:
        if self._table is None:
            return
        records = self.library.files(
            search=self.search,
            root_id=self.root_id,
            kind=self.kind,
            base_model=self.base_model,
            flag=self.flag,
            linked_only=self.linked_only,
        )
        rows = [_to_row(r) for r in records]
        if force or rows != self._drawn_rows:
            self._drawn_rows = rows
            self._table.rows = rows
            self._table.update()

        totals = self.library.totals() or {}
        total_files = int(totals.get('files') or 0)
        total_bytes = int(totals.get('bytes') or 0)
        hashed = int(totals.get('hashed') or 0)
        dup_bytes = int(totals.get('duplicate_bytes') or 0)

        parts = []
        if len(rows) != total_files:
            parts.append(f'Showing {len(rows):,} of {total_files:,} files')
        else:
            parts.append(f'{total_files:,} files')
        parts.append(f'{fmt_size(total_bytes)} total')
        parts.append(f'{hashed:,} hashed')
        if dup_bytes > 0:
            parts.append(f'{fmt_size(dup_bytes)} in duplicates')
        if self._totals_label is not None:
            self._totals_label.set_text(' · '.join(parts))

    def _export_csv(self) -> None:
        """Download the list as it is filtered now (same search and filters as the table). Nothing is written to disk
        here: the browser receives the bytes."""
        try:
            data = self.library.export_csv(
                search=self.search, root_id=self.root_id, kind=self.kind, base_model=self.base_model,
                flag=self.flag, linked_only=self.linked_only,
            )
        except Exception as exc:
            notify_error(f'Could not export the list: {exc}')
            return
        ui.download(data, 'model-library.csv', 'text/csv')

    def _on_row_click(self, e: Any) -> None:
        args = getattr(e, 'args', None)
        row = args[1] if isinstance(args, list) and len(args) > 1 and isinstance(args[1], dict) else None
        if row and row.get('key'):
            self.selected_key = row['key']
            self.refresh_detail()

    def refresh_detail(self, force: bool = True) -> None:
        if self._detail_box is None:
            return
        rec = self.library.file(self.selected_key) if self.selected_key else None
        reason = (action_block_reason(self.library, rec) or (BUSY_TEXT if self.busy else '')) if rec else ''
        sig = (self.selected_key, rec, reason)
        if not force and sig == self._detail_sig:
            return
        self._detail_sig = (self.selected_key, copy.deepcopy(rec), reason)  # a copy: the Library may edit its own
        self._detail_box.clear()
        with self._detail_box:
            if not self.selected_key:
                with ui.column().classes('w-full items-center py-10 gap-2 rulz-muted'):
                    ui.icon('description', size='lg')
                    ui.label('Select a model file').classes('text-sm font-medium')
                    ui.label('Click any row to inspect its path, metadata, Civitai match, and trainer run.') \
                        .classes('text-xs text-center')
                return

            if not rec:
                ui.label('Selected file is no longer in the library.').classes('text-sm rulz-muted')
                return

            key = rec['key']
            ui.label(rec.get('name', '')).classes('rz-title break-all')

            # Badges
            with ui.row().classes('w-full items-center flex-wrap gap-1'):
                ui.label(kind_label(rec.get('kind', ''))).classes('rz-badge')
                if rec.get('format'):
                    ui.label(str(rec['format']).upper()).classes('rz-badge rz-muted')
                h_state = rec.get('hash_state') or 'none'
                ui.label(hash_state_label(h_state)).classes(f'rz-badge {hash_state_tone(h_state)}')
                for fl in rec.get('flags') or []:
                    ui.label(flag_label(fl)).classes(f'rz-badge {flag_tone(fl)}')

            # Summary facts
            facts = [
                f"{fmt_size(rec.get('size'))}",
                f"Modified {fmt_date(rec.get('mtime'))}" if rec.get('mtime') else '',
                f"{rec['tensors']:,} tensors" if rec.get('tensors') is not None else '',
                rec.get('base_model') or '',
            ]
            ui.label(' · '.join(p for p in facts if p)).classes('text-xs rulz-muted')

            if not rec.get('header_ok', True):
                err_text = rec.get('error') or 'Header could not be read.'
                with ui.row().classes('w-full items-start gap-2 rz-banner info'):
                    ui.icon('warning')
                    ui.label(f'Damaged header: {err_text}').classes('text-xs rz-err')

            # Actions
            with ui.row().classes('w-full items-center flex-wrap gap-2'):
                ui.button('Open folder', icon='folder_open', on_click=lambda k=key: open_in_explorer(self.library, k)) \
                    .props('outline dense no-caps color=primary')
                ui.button('Copy path', icon='content_copy', on_click=lambda k=key: copy_path(self.library, k)) \
                    .props('flat dense no-caps')
                if h_state != 'done':
                    ui.button('Hash file', icon='tag', on_click=lambda k=key: self._hash_one(k)) \
                        .props('flat dense no-caps')

            # File actions (rename, move, delete)
            with ui.row().classes('w-full items-center flex-wrap gap-2'):
                rename_btn = ui.button('Rename', icon='edit', on_click=lambda k=key: self.actions.open_rename(k),
                                       color=None).props('outline dense no-caps')
                move_btn = ui.button('Move', icon='drive_file_move', on_click=lambda k=key: self.actions.open_move(k),
                                     color=None).props('outline dense no-caps')
                delete_btn = ui.button('Delete', icon='delete_outline',
                                       on_click=lambda k=key: self.actions.open_delete(k), color=None) \
                    .props('unelevated dense no-caps').classes('rz-danger-btn')
                if reason:
                    for btn in (rename_btn, move_btn, delete_btn):
                        btn.disable()
                        btn.tooltip(reason)

            ui.separator()

            # Path
            ui.label('Path').classes('text-xs font-semibold rulz-muted uppercase')
            ui.label(rec.get('path', '')).classes('text-xs rulz-mono break-all')
            ui.label(f"Source: {rec.get('root_label', '')} ({rec.get('side', '')}) · {rec.get('rel', '')}") \
                .classes('text-xs rulz-muted break-all')
            if rec.get('is_link') and rec.get('real_path'):
                ui.label(f"Symlink target: {rec['real_path']}").classes('text-xs rulz-mono rulz-muted break-all')

            # SHA-256
            if rec.get('sha256'):
                ui.label('SHA-256').classes('text-xs font-semibold rulz-muted uppercase mt-1')
                ui.label(rec['sha256']).classes('text-xs rulz-mono break-all')

            ui.separator()

            # Civitai
            ui.label('Civitai').classes('text-xs font-semibold rulz-muted uppercase')
            civitai = rec.get('civitai')
            if isinstance(civitai, dict) and civitai.get('model'):
                ui.label(f"{civitai['model']}" + (f" ({civitai.get('version')})" if civitai.get('version') else '')) \
                    .classes('text-sm font-medium')
                if civitai.get('base_model'):
                    ui.label(f"Base model: {civitai['base_model']}").classes('text-xs rulz-muted')
                if civitai.get('url'):
                    ui.link('Open on civitai.com', civitai['url'], new_tab=True).classes('text-xs rz-link')
                if civitai.get('checked_at'):
                    ui.label(f"Checked {fmt_date(civitai['checked_at'])}").classes('text-xs rulz-faint')
            elif isinstance(civitai, dict) and civitai.get('not_found'):
                ui.label('Not found on Civitai.').classes('text-xs rulz-muted')
                if civitai.get('checked_at'):
                    ui.label(f"Checked {fmt_date(civitai['checked_at'])}").classes('text-xs rulz-faint')
            else:
                ui.label('Not checked yet.').classes('text-xs rulz-muted')

            lookup_btn = ui.button(
                'Look up on Civitai',
                icon='travel_explore',
                on_click=lambda k=key: self._lookup_civitai(k),
            ).props('flat dense no-caps')
            if not rec.get('sha256'):
                lookup_btn.disable()
                lookup_btn.tooltip('Hash this file first to look it up on Civitai.')
            ui.label("Only the file's SHA-256 is sent to civitai.com.").classes('text-xs rulz-faint')

            # Hugging Face cache
            hf = rec.get('hf')
            if isinstance(hf, dict):
                ui.separator()
                ui.label('Hugging Face cache').classes('text-xs font-semibold rulz-muted uppercase')
                ui.label(f"Repo: {hf.get('repo', '')}").classes('text-xs rulz-mono break-all')
                if hf.get('file'):
                    ui.label(f"File: {hf['file']}").classes('text-xs rulz-mono rulz-muted break-all')
                if hf.get('expected_sha256'):
                    ui.label(f"Expected SHA-256: {hf['expected_sha256']}").classes('text-xs rulz-mono rulz-faint break-all')
                ok = hf.get('ok')
                if ok is True:
                    ui.label('Hash matches cache blob.').classes('text-xs rz-ok')
                elif ok is False:
                    ui.label('Hash does not match expected cache blob.').classes('text-xs rz-err')

            # RulZ AI Trainer run
            run_info = rec.get('run')
            if isinstance(run_info, dict):
                ui.separator()
                ui.label('RulZ AI Trainer run').classes('text-xs font-semibold rulz-muted uppercase')
                ui.label(f"Job: {run_info.get('job', '')}").classes('text-sm font-medium')
                if run_info.get('started'):
                    ui.label(f"Started: {fmt_date(run_info['started'])}").classes('text-xs rulz-muted')
                if run_info.get('trigger_word'):
                    ui.label(f"Trigger word: {run_info['trigger_word']}").classes('text-xs rulz-mono')
                if run_info.get('arch'):
                    ui.label(f"Architecture: {run_info['arch']}").classes('text-xs rulz-muted')
                if run_info.get('how'):
                    ui.label(f"Linked by: {run_info['how']}").classes('text-xs rulz-faint')

            # Metadata
            ui.separator()
            meta = rec.get('meta') or {}
            ui.label(f'Header metadata ({len(meta)})').classes('text-xs font-semibold rulz-muted uppercase')
            if meta:
                with ui.scroll_area().classes('w-full max-h-64 rz-box p-2'):
                    with ui.column().classes('w-full gap-1'):
                        for mk in sorted(meta.keys()):
                            with ui.column().classes('w-full gap-0 pb-1'):
                                ui.label(str(mk)).classes('rz-meta-key rulz-mono')
                                ui.label(str(meta[mk])).classes('rz-meta-val rulz-mono')
            else:
                ui.label('No metadata keys in header.').classes('text-xs rulz-muted')

    def _hash_one(self, key: str) -> None:
        try:
            self.library.start_hashing([key])
            notify_ok('Queued file for hashing.')
        except Exception as exc:
            notify_error(f'Could not start hashing: {exc}')

    async def _lookup_civitai(self, key: str) -> None:
        try:
            res = await run.io_bound(self.library.civitai_lookup, key)
            if isinstance(res, dict) and res.get('model'):
                notify_ok(f"Found on Civitai: {res['model']}")
            else:
                notify_ok('No match found on Civitai.')
            self.refresh_detail()
            self.refresh_table()
        except Exception as exc:
            notify_error(f'Civitai lookup failed: {exc}')
