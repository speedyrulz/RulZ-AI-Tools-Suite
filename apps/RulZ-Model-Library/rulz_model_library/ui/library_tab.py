"""Library tab: filter chips, totals line, sortable model table, and detail panel. Since 0.21.0 files can be ticked
and favourited, tagged or moved to Holding together: the ticks are only ever of rows the filters and the search show."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
from collections.abc import Callable
from typing import Any

from nicegui import background_tasks, run, ui

from ..headers import file_meta
from ..inbox import ROOT_ID as INBOX_ID, ROOT_LABEL as INBOX_LABEL
from ..overrides import KINDS
from .actions import BUSY_TEXT, ActionDialogs, action_block_reason
from .common import (
    LongList,
    copy_path,
    copy_text,
    flag_label,
    name_dialog,
    flag_tone,
    fmt_date,
    fmt_size,
    hash_state_label,
    hash_state_tone,
    kind_label,
    notify_error,
    notify_ok,
    open_in_explorer,
    page_slot,
    pickle_icon,
    preview_url,
    refocus_element,
    show_links,
)

log = logging.getLogger(__name__)

CHECK_MAX_BYTES = 32 * 1024 * 1024  # "Check a workflow": the largest file that is taken
USED_BY_SHOWN = 20  # the detail panel names at most this many workflows
AUTO_TEXT_SHOWN = 60  # "Automatic (X)": a longer X (a path out of a file's header) is cut
BLUR_WAIT = 0.3  # the click that took the focus from a select arrives before the panel is drawn again
# where the panel says a base model (`base_model_from`) or a kind (`kind_from`) comes from
BASE_FROM = {'you': 'Set by you', 'civitai': 'From Civitai', 'modelspec': "From the file's header",
             'header': "From the file's header", 'raw': "From the file's header",
             'layers': 'From the layer names', 'run': 'From the linked Trainer run', '': 'Nothing says which.'}
KIND_FROM = {'you': 'Set by you', 'folder': 'From the folder', 'header': 'From the file itself'}
CHECK_STATUS = {'have': ('Have', 'rz-ok'), 'possible': ('Possible match', 'rz-warn'), 'missing': ('Missing', 'rz-err')}
NOTES_LOCKED = 'Your notes could not be read, so tags and favourites are read-only until this is fixed.'
PAGE_TICK_TEXT = 'Tick or untick the rows on this page'
PAGE_SIZES = [10, 25, 50, 100, 250]  # no "All": the browser gets one page of the list, never all of a big library
# a click in the checkbox cell is for the checkbox: it never opens the detail panel
ROW_CLICK_JS = ('(evt, row, index) => { const td = evt.target.closest("td"); '
                'if (td && td.cellIndex === 0) return; emit(evt, row, index); }')


def sort_key(value: Any) -> tuple:
    """Sorts a column as Quasar's table does in the browser: numbers as numbers, text in lower case by its UTF-16
    units, nothing at all first."""
    if value is None:
        return (0,)
    if isinstance(value, (int, float)):
        return 1, value
    return 2, str(value).lower().encode('utf-16-be', 'surrogatepass')


def files_text(n: int) -> str:
    return f'{n:,} file' if n == 1 else f'{n:,} files'

TABLE_COLUMNS: list[dict[str, Any]] = [
    {'name': 'fav', 'label': 'Fav', 'field': 'fav_sort', 'align': 'center', 'sortable': True},
    {'name': 'name', 'label': 'Name', 'field': 'name', 'align': 'left', 'sortable': True},
    {'name': 'kind_display', 'label': 'Kind', 'field': 'kind_display', 'align': 'left', 'sortable': True},
    {'name': 'base_model', 'label': 'Base model', 'field': 'base_model', 'align': 'left', 'sortable': True},
    {'name': 'size', 'label': 'Size', 'field': 'size', 'align': 'right', 'sortable': True},
    {'name': 'root_label', 'label': 'Source', 'field': 'root_label', 'align': 'left', 'sortable': True},
    {'name': 'hash_display', 'label': 'Hash', 'field': 'hash_display', 'align': 'left', 'sortable': True},
    {'name': 'run_display', 'label': 'Run', 'field': 'run_display', 'align': 'left', 'sortable': True},
    {'name': 'flags_display', 'label': 'Flags', 'field': 'flags_display', 'align': 'left', 'sortable': True},
]
for _column in TABLE_COLUMNS:  # the stylesheets name the columns, not their positions
    _column['classes'] = 'rz-col-' + _column['name']


def _to_row(rec: dict[str, Any]) -> dict[str, Any]:
    flags = list(rec.get('flags') or [])
    run_info = rec.get('run')
    run_job = run_info.get('job', '') if isinstance(run_info, dict) else ''
    hash_state = rec.get('hash_state') or 'none'
    pickle_tone, pickle_tip = pickle_icon(rec.get('pickle'))
    return {
        'key': rec['key'],
        'fav': bool(rec.get('favourite')),
        'fav_sort': 1 if rec.get('favourite') else 0,
        'pickle_tone': pickle_tone,
        'pickle_tip': pickle_tip,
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
        self._list = LongList(library)
        self.busy = False
        self.search: str = ''
        self.root_id: str = ''
        self.kind: str = ''
        self.base_model: str = ''
        self.flag: str = ''
        self.linked_only: bool = False
        self.favourites_only: bool = False
        self.never_used: bool = False  # files no workflow in the workflow folders names (0.7.0)
        self.update_only: bool = False  # files Civitai has a newer version of (0.8.0)
        self.tag: str = ''
        self.selected_key: str | None = None
        # 0.21.0: the ticked files, always among the rows the filters show; kept by this page only
        self.picked: set[str] = set()
        self._pick_bar: Any = None
        self._pick_label: Any = None
        self._pick_locked: Any = None
        self._notes_btns: list[Any] = []
        self._hold_btn: Any = None
        self._hold_tip: Any = None
        self._pick_all_btn: Any = None
        self._pick_dialog: Any = None
        self._notes_busy = False  # a change of many files is being written

        self._chips_box: Any = None
        self._source_box: Any = None  # source and kind chips
        self._base_box: Any = None  # the base-model select
        self._tag_box: Any = None  # the tag select
        self._tag_sig: Any = None
        self._tag_select: Any = None
        self._revealed: set[str] = set()  # file keys whose mature Civitai picture the user chose to show
        self._note_drafts: dict[str, str] = {}  # text typed in a note box and not saved yet, per file key
        self._tag_drafts: dict[str, str] = {}  # text typed in the "Add a tag" box and not added yet, per file key
        self._tag_locks: dict[str, asyncio.Lock] = {}  # one tag change at a time per file
        self._detail_gen = 0  # counts the panel's rebuilds: a blur from a box that was already replaced is ignored
        self._big_dialog: Any = None
        self._big_parent: Any = None
        self._big_box: Any = None
        self._check_dialog: Any = None  # "Check a workflow"
        self._check_box: Any = None
        self._check_busy = False
        self._flags_box: Any = None  # flag chips, "From a RulZ run", "Clear filters"
        self._totals_label: Any = None
        self._export_btn: Any = None
        self._table: Any = None
        self._detail_box: Any = None
        # what is drawn now: a part is only rebuilt (or sent to the browser) when its own data differs from this
        self._source_sig: Any = None
        self._base_sig: Any = None
        self._flags_sig: Any = None
        self._chips: list[tuple[ui.button, Callable[[], bool]]] = []  # every filter chip, and when it is on
        self._clear_btn: ui.button | None = None
        self._base_select: Any = None
        self._drawn_rows: list[dict[str, Any]] = []  # all rows the filters show; the table has one page of them
        self._pager: dict[str, Any] = {'page': 1, 'rowsPerPage': 50, 'sortBy': 'name', 'descending': False}
        self._detail_sig: Any = None
        # the pictures of the selected file are listed off the event loop (a LoRA linked to a Trainer run can have
        # many sample pictures): (token, list) of the last answer, and the token that was asked for last
        self._pics_cache: tuple[Any, list[dict[str, Any]]] | None = None
        self._pics_want: Any = None
        self._note_saving: set[str] = set()  # files whose note is being written
        # ('base_model' or 'kind', 'focus' or 'popup') while the user is in a select of "Base model and kind"
        self._family_busy: set[tuple[str, str]] = set()
        self._family_locks: dict[str, asyncio.Lock] = {}  # one change of those selects at a time per file
        self._family_saving: dict[str, int] = {}  # file -> its changes that are waiting or being saved
        self._lookups: set[str] = set()  # files whose Civitai lookup is running
        # set by the page: empties the top bar search box (the page owns that input)
        self.clear_search_box: Callable[[], None] | None = None
        self.new_look = False  # 0.12.0: drawn in the new look (its page header holds the totals and the actions)

    def build(self, new_look: bool = False) -> None:
        self.new_look = new_look
        with ui.column().classes('w-full gap-3'):
            self._chips_box = ui.column().classes('w-full gap-2')
            with self._chips_box:
                self._source_box = ui.row().classes('w-full items-center flex-wrap gap-2')
                with ui.row().classes('w-full items-center flex-wrap gap-2'):
                    self._base_box = ui.row().classes('items-center gap-2')
                    self._tag_box = ui.row().classes('items-center gap-2')
                    self._flags_box = ui.row().classes('items-center flex-wrap gap-2')
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap') as totals_row:
                if not new_look:
                    self._totals_label = ui.label('').classes('text-xs rulz-muted')
                if callable(getattr(self.library, 'check_workflow', None)):
                    ui.button('Check a workflow', icon='fact_check', on_click=self._open_check, color=None) \
                        .props('outline dense no-caps size=sm').classes('ml-auto') \
                        .tooltip('Pick a ComfyUI workflow (.json) or picture (.png) and see which of its models '
                                 'you have. The file is only read, never saved.')
                self._export_btn = ui.button('Export CSV', icon='download', on_click=self._export_csv, color=None) \
                    .props('outline dense no-caps size=sm')
                self._export_btn.tooltip('Download the list as it is filtered now, as a spreadsheet file (CSV)')
            if new_look:  # the page header has the totals; Check a workflow and Export CSV are in its More menu
                totals_row.delete()
                self._export_btn = None

            with ui.element('div').classes('w-full grid grid-cols-1 lg:grid-cols-12 gap-4 items-start'
                                           + (' rz-lib-grid' if new_look else '')):
                with ui.column().classes('lg:col-span-8 w-full min-w-0'):
                    self._table = ui.table(
                        columns=TABLE_COLUMNS,
                        rows=[],
                        row_key='key',
                        selection='multiple',
                        pagination={**self._pager, 'rowsNumber': 0},  # rowsNumber: the pages are cut and sorted here
                    ).classes('w-full rulz-table rz-lib-table') \
                        .props(f'flat bordered dense hide-selected-banner :rows-per-page-options="{PAGE_SIZES}"')
                    # Quasar's header box ticks the rows of the page on screen only: it says so
                    self._table.add_slot(
                        'header-selection',
                        '<q-checkbox dense color="primary" v-model="props.selected" '
                        f'aria-label="{PAGE_TICK_TEXT}"><q-tooltip>{PAGE_TICK_TEXT}</q-tooltip></q-checkbox>',
                    )
                    self._table.add_slot(
                        'body-selection',
                        '<q-checkbox dense color="primary" v-model="props.selected" '
                        ':aria-label="\'Tick \' + props.row.name" />',
                    )
                    self._table.add_slot(
                        'body-cell-fav',
                        '<q-td :props="props" auto-width>'
                        '<q-icon v-if="props.row.fav" name="star" size="xs" class="rz-warn" />'
                        '</q-td>',
                    )
                    self._table.add_slot(  # a button for the keyboard: its click goes on to the row's own (rowClick)
                        'body-cell-name',
                        '<q-td :props="props"><button type="button" class="rz-name-btn">{{ props.row.name }}</button>'
                        '</q-td>',
                    )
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
                        '<q-icon v-if="props.row.pickle_tone" name="warning" size="xs" '
                        ':class="props.row.pickle_tone"><q-tooltip>{{ props.row.pickle_tip }}</q-tooltip></q-icon>'
                        '</div>'
                        '</q-td>',
                    )
                    self._table.on('request', self._on_page, ['pagination'])
                    self._table.on('selection', self._on_pick, ['added', 'keys'])
                    self._table.on('rowClick', self._on_row_click, js_handler=ROW_CLICK_JS)
                    self._build_pick_bar()

                with ui.card().classes('lg:col-span-4 w-full rulz-card p-4 gap-3'
                                       + (' rz-detail' if new_look else '')) as detail_card:
                    self._detail_box = detail_card

            self._big_parent = ui.context.slot.parent  # the large-picture dialog is made here when first needed

        self.refresh()

    def set_busy(self, busy: bool, redraw: bool = True) -> None:
        """An action or a scan is running: file actions stay off until it ends. redraw=False: the caller draws the panel
        itself in a moment."""
        if busy != self.busy:
            self.busy = busy
            self._update_bar()
            if redraw:
                self._redraw_detail()  # not over a note or tag the user is typing

    def set_search(self, text: str) -> None:
        text = (text or '').strip()
        if text == self.search:
            return
        self.search = text
        self._list.draw(self._render_chips, self.refresh_table)  # chips: "Clear filters" shows while a search is set

    def select_file(self, key: str) -> None:
        self.selected_key = key
        self._list.draw(self.refresh_detail)

    def _has_filters(self) -> bool:
        return bool(self.search or self.root_id or self.kind or self.base_model or self.flag or self.linked_only
                    or self.favourites_only or self.tag or self.never_used or self.update_only)

    def _clear_filters(self) -> None:
        self.search = ''
        self.root_id = ''
        self.kind = ''
        self.base_model = ''
        self.flag = ''
        self.linked_only = False
        self.favourites_only = False
        self.never_used = False
        self.update_only = False
        self.tag = ''
        if self.clear_search_box is not None:
            self.clear_search_box()  # the top bar box shows what is searched: it goes empty too
        self._list.draw(self.refresh)

    def _toggle_filter(self, attr: str, value: str) -> None:
        current = getattr(self, attr)
        setattr(self, attr, '' if current == value else value)
        self._filter_pressed()

    def _filter_pressed(self) -> None:
        """As refresh(), but the chips stay when they can: a new one would take the focus from the one pressed."""
        self._list.draw(self._render_chips, self.refresh_table, self.refresh_detail)

    def _chip(self, text: str, on_click: Callable[..., Any], is_on: Callable[[], bool], icon: str | None = None,
              ) -> ui.button:
        """A filter chip. `_mark_chips` shows whether it is on."""
        btn = ui.button(text, icon=icon, on_click=on_click, color=None).props('flat dense no-caps').classes('rz-chip')
        self._chips.append((btn, is_on))
        return btn

    def _mark_chips(self) -> None:
        self._chips = [(btn, is_on) for btn, is_on in self._chips if not btn.is_deleted]
        for btn, is_on in self._chips:
            on = is_on()
            btn.classes(add='rz-on') if on else btn.classes(remove='rz-on')
            btn.props(f'aria-pressed={"true" if on else "false"}')

    def _toggle_linked(self) -> None:
        self.linked_only = not self.linked_only
        self._filter_pressed()

    def _toggle_favourites(self) -> None:
        self.favourites_only = not self.favourites_only
        self._filter_pressed()

    def _toggle_never_used(self) -> None:
        self.never_used = not self.never_used
        self._filter_pressed()

    def _toggle_update_only(self) -> None:
        self.update_only = not self.update_only
        self._filter_pressed()

    def _filter_args(self) -> dict[str, Any]:
        """The notes filters, only when set (a Library without notes is never asked for them)."""
        extra: dict[str, Any] = {}
        if self.favourites_only:
            extra['favourites_only'] = True
        if self.tag:
            extra['tag'] = self.tag
        if self.never_used:
            extra['never_used'] = True
        if self.update_only:
            extra['update'] = True
        return extra

    def _set_tag(self, value: str | None) -> None:
        new_val = value or ''
        if new_val != self.tag:
            self.tag = new_val
            self._list.draw(self._render_chips, self.refresh_table)  # chips: "Clear filters" shows now

    def refresh(self, force: bool = True) -> None:
        """Redraw all three parts. `force=False` (the status poll): only the parts whose data changed."""
        self._render_chips(force)
        self.refresh_table(force)
        self.refresh_detail(force)

    def refresh_opened(self) -> None:
        """The tab was opened: as refresh(), but the table is only sent when it differs."""
        self._list.draw(self._draw_opened)

    def _draw_opened(self) -> None:
        self._render_chips(True)
        self.refresh_table(force=False)
        self.refresh_detail()

    def _render_chips(self, force: bool = False) -> None:
        if self._chips_box is None or self._source_box is None:
            return
        facets = self.library.facets() or {}
        scanning = bool((self._lib('scan_status', default={}) or {}).get('running'))
        if facets.get('kinds') and not scanning:  # the list is complete: a filter value none of them has (carried over, or changed by
            # hand) would leave an empty table under a select that says "All"
            if self.kind and self.kind not in facets['kinds']:
                self.kind = ''
            if self.base_model and self.base_model not in (facets.get('base_models') or {}):
                self.base_model = ''
        # the Downloads inbox is not among roots()
        roots_by_id = {INBOX_ID: INBOX_LABEL, **{r.id: r.label for r in self.library.roots()}}
        root_counts: dict[str, int] = facets.get('roots') or {}
        kind_counts: dict[str, int] = facets.get('kinds') or {}
        base_counts: dict[str, int] = facets.get('base_models') or {}
        flag_counts: dict[str, int] = facets.get('flags') or {}
        if kind_counts and self.kind:  # while a scan runs a filter can have no file: it stays in view, with 0
            kind_counts = {self.kind: 0, **kind_counts}
        if base_counts and self.base_model:
            base_counts = {self.base_model: 0, **base_counts}

        source_sig = (tuple(sorted(root_counts.items())), tuple(sorted(kind_counts.items())),
                      tuple(sorted((rid, roots_by_id.get(rid, rid)) for rid in root_counts)))
        if force or source_sig != self._source_sig:
            self._source_sig = source_sig
            self._source_box.clear()
            with self._source_box:
                if root_counts:
                    ui.label('Source').classes('text-xs rulz-muted font-medium')
                    for rid, count in sorted(root_counts.items(), key=lambda x: -x[1]):
                        label = f'{roots_by_id.get(rid, rid)} ({count})'
                        self._chip(label, lambda _=None, r=rid: self._toggle_filter('root_id', r),
                                   lambda r=rid: self.root_id == r)

                if kind_counts:
                    ui.label('Kind').classes('text-xs rulz-muted font-medium ml-2')
                    for k, count in sorted(kind_counts.items(), key=lambda x: -x[1]):
                        label = f'{kind_label(k)} ({count})'
                        self._chip(label, lambda _=None, kv=k: self._toggle_filter('kind', kv),
                                   lambda kv=k: self.kind == kv)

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

        # tags: a select of its own, replaced only when its options change
        tag_counts: dict[str, int] = facets.get('tags') or {}
        tag_options: dict[str, str] = {}
        if tag_counts or self.tag:
            tag_options = {'': 'All tags'}
            for t, count in sorted(tag_counts.items(), key=lambda x: x[0].casefold()):
                tag_options[t] = f'{t} ({count})'
            if self.tag and self.tag not in tag_options:
                tag_options[self.tag] = self.tag
        tag_sig = tuple(tag_options.items())
        if self._tag_box is not None:
            if force or tag_sig != self._tag_sig:
                self._tag_sig = tag_sig
                self._tag_select = None
                self._tag_box.clear()
                if tag_options:
                    with self._tag_box:
                        sel = ui.select(
                            options=tag_options,
                            value=self.tag if self.tag in tag_options else '',
                            on_change=lambda e: self._set_tag(e.value),
                        ).props('dense outlined options-dense').classes('min-w-[160px]')
                        sel.tooltip('Filter by tag')
                        self._tag_select = sel
            elif self._tag_select is not None:
                want = self.tag if self.tag in tag_options else ''
                if (self._tag_select.value or '') != want:
                    self._tag_select.set_value(want)

        fav_count = facets.get('favourites')
        wf_facet = facets.get('workflows')  # present only when a workflow folder is on and has been read
        never_count = int(wf_facet.get('never_used') or 0) if isinstance(wf_facet, dict) else None
        try:
            update_count = int(facets.get('update') or 0)  # 0 while "Check Civitai for newer versions" is off
        except (TypeError, ValueError):
            update_count = 0
        if self.update_only and update_count <= 0:
            self.update_only = False  # nothing is left to show (the check was turned off, or the update was downloaded)
        show_fav = fav_count is not None or self.favourites_only
        show_never = never_count is not None or self.never_used
        flags_sig = (tuple(sorted(flag_counts.items())), show_fav, fav_count, show_never, never_count, update_count)
        if force or flags_sig != self._flags_sig:
            self._flags_sig = flags_sig
            self._flags_box.clear()
            self._clear_btn = None
            with self._flags_box:
                if flag_counts:
                    ui.label('Flags').classes('text-xs rulz-muted font-medium')
                    for fl, count in sorted(flag_counts.items(), key=lambda x: -x[1]):
                        label = f'{flag_label(fl)} ({count})'
                        self._chip(label, lambda _=None, fv=fl: self._toggle_filter('flag', fv),
                                   lambda fv=fl: self.flag == fv)

                self._chip('From a RulZ run', self._toggle_linked, lambda: self.linked_only, icon='auto_awesome')

                if show_fav:
                    self._chip(f'Favourites ({int(fav_count or 0)})', self._toggle_favourites,
                               lambda: self.favourites_only, icon='star')

                if show_never:
                    never_btn = self._chip(f'Never used ({int(never_count or 0)})', self._toggle_never_used,
                                           lambda: self.never_used, icon='block')
                    never_btn.tooltip('Files no workflow in your workflow folders names. It only knows the workflow '
                                      'folders listed in Settings, not models named only in prompt text or loaded '
                                      'by custom nodes that use other file names.')

                if update_count > 0:
                    update_btn = self._chip(f'Update available ({update_count})', self._toggle_update_only,
                                            lambda: self.update_only, icon='system_update_alt')
                    update_btn.tooltip('Files Civitai has a newer version of.')
        self._mark_chips()
        if self._has_filters() != (self._clear_btn is not None):
            if self._clear_btn is not None:
                self._clear_btn.delete()
                self._clear_btn = None
            else:
                with self._flags_box:  # after the chips
                    self._clear_btn = ui.button('Clear filters', icon='close', on_click=self._clear_filters, color=None) \
                        .props('flat dense no-caps').classes('rz-icon-btn text-xs')

    def _set_base_model(self, value: str | None) -> None:
        new_val = value or ''
        if new_val != self.base_model:
            self.base_model = new_val
            self._list.draw(self._render_chips, self.refresh_table)  # chips: "Clear filters" shows now

    def _shown_records(self) -> list[dict[str, Any]]:
        """The records the filters and the search show."""
        return self.library.files(search=self.search, root_id=self.root_id, kind=self.kind,
                                  base_model=self.base_model, flag=self.flag, linked_only=self.linked_only,
                                  **self._filter_args())

    def refresh_table(self, force: bool = True) -> None:
        """Draw the page of the rows the filters and the search show (`force=False`: only when it differs) and untick
        every file that is not among them."""
        if self._table is None:
            return
        rows = [_to_row(r) for r in self._shown_records()]
        if force or rows != self._drawn_rows:
            self._drawn_rows = rows
            self.picked &= {r['key'] for r in rows}  # a hidden file is never acted on
            self._draw_page(force)
        self._update_bar()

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

    def _draw_page(self, force: bool = True) -> None:
        """Sort all rows, cut out the page and send only that to the browser (`force=False`: when it differs)."""
        rows, pager = self._drawn_rows, self._pager
        field = next((c['field'] for c in TABLE_COLUMNS if c['name'] == pager['sortBy']), None)
        if field is not None:  # None: the third click on a header, the library's own order
            rows = sorted(rows, key=lambda r: sort_key(r[field]), reverse=pager['descending'])
        size = pager['rowsPerPage']
        pager['page'] = max(1, min(pager['page'], -(-len(rows) // size)))  # rows may be gone since
        page = rows[(pager['page'] - 1) * size:pager['page'] * size]
        pagination = {**pager, 'rowsNumber': len(rows)}
        if not force and page == self._table.rows and pagination == self._table.pagination:
            self._set_selected()
            return
        with self._table.props.suspend_updates():  # one message for all three
            self._table.rows = page
            self._table.pagination = pagination
            self._set_selected()
        self._table.update()

    def _on_page(self, e: Any) -> None:
        """The browser asks for another page, another number of rows on it, or another order."""
        want = e.args.get('pagination') or {}
        page, size = want.get('page'), want.get('rowsPerPage')
        self._pager = {'page': page if isinstance(page, int) else 1,
                       'rowsPerPage': size if size in PAGE_SIZES else 50,
                       'sortBy': want.get('sortBy'), 'descending': bool(want.get('descending'))}
        self._draw_page()

    def _export_csv(self) -> Any:
        """Download the list as it is filtered now (see _send_csv)."""
        return self._list.act(self._send_csv)

    def _send_csv(self) -> None:
        """Download the list as it is filtered now (same search and filters as the table). Nothing is written to disk
        here: the browser receives the bytes."""
        try:
            data = self.library.export_csv(
                search=self.search, root_id=self.root_id, kind=self.kind, base_model=self.base_model,
                flag=self.flag, linked_only=self.linked_only, **self._filter_args(),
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
            self._list.draw(self.refresh_detail)

    # ---- ticked files (0.21.0)

    def _build_pick_bar(self) -> None:
        """The bar under the table while something is ticked. It sticks to the bottom of the window, so the rows do
        not move under the pointer when it appears. Built once: a refresh only changes its texts."""
        with ui.row().classes('w-full items-center flex-wrap gap-2 rz-box rz-pick-bar p-2') as bar:
            self._pick_bar = bar
            self._pick_label = ui.label('').classes('text-sm font-semibold px-1').style('font-variant-numeric: '
                                                                                      'tabular-nums')
            self._notes_btns = []
            if callable(getattr(self.library, 'set_notes_many', None)):
                for text, icon, do in (('Favourite', 'star', self._favourite_picked),
                                       ('Unfavourite', 'star_border', lambda: self._list.act(self._ask_unfavourite)),
                                       ('Add tag', 'new_label', lambda: self._list.act(self._ask_add_tag)),
                                       ('Remove tag', 'label_off', lambda: self._list.act(self._ask_remove_tag))):
                    self._notes_btns.append(ui.button(text, icon=icon, on_click=lambda _=None, fn=do: fn(),
                                                      color=None).props('outline dense no-caps'))
            if callable(getattr(self.library, 'plan_batch', None)) \
                    and callable(getattr(self.library, 'delete_many', None)):
                self._hold_btn = ui.button('Move to Holding', icon='inventory', color=None,
                                           on_click=lambda: self._list.act(self._hold_picked)) \
                    .props('unelevated dense no-caps').classes('rz-danger-btn')
                with self._hold_btn:
                    self._hold_tip = ui.tooltip(BUSY_TEXT)
            self._pick_all_btn = ui.button('', on_click=lambda: self._list.draw(self._pick_all_shown), color=None) \
                .props('flat dense no-caps')
            ui.button('Clear', on_click=self._clear_picked, color=None).props('flat dense no-caps')
            with ui.row().classes('w-full items-start gap-2 no-wrap') as locked:
                ui.icon('warning_amber').classes('rz-warn text-base')
                ui.label(NOTES_LOCKED).classes('text-xs rz-warn')
            self._pick_locked = locked
        bar.set_visibility(False)

    def _set_selected(self) -> None:
        """The table's ticks are those of `picked` on its page. Keys only, and only sent when they differ."""
        want = [{'key': r['key']} for r in self._table.rows if r['key'] in self.picked]
        if self._table.selected != want:
            self._table.selected = want

    def _on_pick(self, e: Any) -> None:
        """A tick or untick in the browser (one row, or the rows of a page). It names its files: it counts for those,
        also when another page is on its way to the browser already."""
        keys = set(e.args.get('keys') or [])
        if e.args.get('added'):
            self.picked |= keys & {r['key'] for r in self._drawn_rows}
        else:
            self.picked -= keys
        self._set_selected()
        self._update_bar()

    def _picked_rows(self) -> list[dict[str, Any]]:
        return [r for r in self._drawn_rows if r['key'] in self.picked]

    def _update_bar(self) -> None:
        if self._pick_bar is None or self._table is None:
            return
        rows = self._picked_rows()
        self._pick_bar.set_visibility(bool(rows))
        if not rows:
            return
        self._pick_label.set_text(f'{len(rows):,} selected · {fmt_size(sum(r["size"] for r in rows))}')
        locked = bool(self._notes_btns) and bool((self._lib('notes_status', default={}) or {}).get('read_only'))
        self._pick_locked.set_visibility(locked)
        for btn in self._notes_btns:
            btn.set_enabled(not locked and not self._notes_busy)
        if self._hold_btn is not None:
            self._hold_btn.set_enabled(not self.busy)
            self._hold_tip.set_visibility(self.busy)
        self._pick_all_btn.set_text(f'Select all {len(self._drawn_rows):,} shown')
        self._pick_all_btn.set_enabled(len(rows) < len(self._drawn_rows))

    def _pick_all_shown(self) -> None:
        self.refresh_table(force=False)
        self.picked = {r['key'] for r in self._drawn_rows}
        self._set_selected()
        self._update_bar()

    def _clear_picked(self) -> None:
        self.picked = set()
        self._set_selected()
        self._update_bar()

    def _prune_now(self, only: list[str] | None = None) -> list[str]:
        """The ticked files an action may take, at the click: the rows are read again first. `only`: of those, the
        ones a dialog was opened for."""
        self.refresh_table(force=False)
        keys = [r['key'] for r in self._picked_rows() if only is None or r['key'] in only]
        if not keys:
            ui.notify('None of the ticked files is shown any more.', type='warning')
        return keys

    async def _prune(self, only: list[str] | None = None) -> list[str]:
        """_prune_now() that does not hold up the page while a long list is read."""
        with await self._list.fresh():
            return self._prune_now(only)

    def _hold_picked(self) -> None:
        keys = self._prune_now()
        if keys:
            self.actions.open_batch(keys)  # plan, then confirm: nothing moves before

    async def _favourite_picked(self) -> None:
        keys = await self._prune()
        if keys:
            await self._change_many(keys, favourite=True)

    async def _change_many(self, keys: list[str], favourite: bool | None = None, tag: str = '',
                           untag: str = '') -> bool:
        """One change of many files, saved once, off the page's thread; then say what happened. False: refused."""
        if self._notes_busy:
            return False
        self._notes_busy = True
        self._update_bar()
        try:
            result = await run.io_bound(lambda: self.library.set_notes_many(
                keys, favourite=favourite, add_tags=[tag] if tag else None, remove_tags=[untag] if untag else None))
        except Exception as exc:
            if not isinstance(exc, ValueError):
                log.exception('set_notes_many failed')
            with self._pick_bar:  # the dialog that asked may be gone
                notify_error(str(exc) if isinstance(exc, ValueError) else f'Could not save: {exc}')
            return False
        finally:
            self._notes_busy = False
            self._update_bar()
        with await self._list.recent(), self._pick_bar:
            self.refresh_table(force=False)  # a filter or the search may gain or lose files
            self._render_chips()
            self._redraw_detail()
            self._say_changed(result, favourite, tag, untag)
        return True

    @staticmethod
    def _say_changed(result: dict[str, Any], favourite: bool | None, tag: str, untag: str) -> None:
        changed, others = int(result.get('changed') or 0), int(result.get('others') or 0)
        skipped = list(result.get('skipped') or [])
        parts = []
        if changed:
            if tag:
                parts.append(f'Added the tag “{tag}” to {files_text(changed)}.')
            elif untag:
                parts.append(f'Removed the tag “{untag}” from {files_text(changed)}.')
            else:
                parts.append(f'{files_text(changed)} {"added to" if favourite else "removed from"} favourites.')
        else:
            parts.append('Nothing changed.')
        if others:
            parts.append(f'The same change reached {files_text(others)} you did not tick: identical copies share '
                         'tags and favourites.')
        reasons: dict[str, list[str]] = {}
        for one in skipped:
            reasons.setdefault(str(one.get('reason') or ''), []).append(str(one.get('name') or ''))
        for reason, names in reasons.items():
            more = f' and {len(names) - 3:,} more' if len(names) > 3 else ''
            parts.append(f'Skipped {files_text(len(names))}: {reason[:1].lower()}{reason[1:].rstrip(".")} '
                         f'({", ".join(names[:3])}{more}).')
        text = ' '.join(parts)
        if skipped:
            ui.notify(text, type='warning', multi_line=True, close_button=True, timeout=8000)
        elif changed:
            notify_ok(text)
        else:
            ui.notify(text, type='info')

    def _ask(self, title: str, text: str, confirm_label: str, confirm: Callable[[], Any],
             fields: Callable[[Callable[..., Any]], None] | None = None) -> None:
        """A small dialog of the pick bar. `confirm` is awaited; the dialog closes when it gives True."""
        if self._pick_dialog is not None and self._pick_dialog.value and not self._pick_dialog.is_deleted:
            return
        with page_slot(), ui.dialog() as dlg, ui.card().classes('rulz-card p-5 gap-3 w-[440px] max-w-full'):
            name_dialog(dlg, title)
            ui.label(title).classes('text-lg font-semibold')
            ui.label(text).classes('text-sm rulz-muted')

            async def go(_: Any = None) -> None:
                if await confirm():
                    dlg.close()

            if fields is not None:
                fields(go)
            with ui.row().classes('w-full justify-end gap-2 pt-1'):
                ui.button('Cancel', on_click=dlg.close, color=None).props('flat dense no-caps')
                ui.button(confirm_label, on_click=go, color=None).props('unelevated dense no-caps color=primary')
        dlg.on('hide', lambda _=None: dlg.delete())
        self._pick_dialog = dlg
        dlg.open()

    def _ask_unfavourite(self) -> None:
        keys = self._prune_now()
        if not keys:
            return

        async def confirm() -> bool:
            now = await self._prune(keys)
            return not now or await self._change_many(now, favourite=False)

        self._ask(f'Remove {files_text(len(keys))} from favourites?',
                  'Identical copies share the mark, so they lose it too. No file is moved or changed.',
                  'Unfavourite', confirm)

    def _ask_add_tag(self) -> None:
        keys = self._prune_now()
        if not keys:
            return
        box: dict[str, Any] = {}

        async def confirm() -> bool:
            tag = ' '.join((box['tag'].value or '').split())
            if not tag:
                ui.notify('Type a tag first.', type='warning')
                return False
            now = await self._prune(keys)
            return not now or await self._change_many(now, tag=tag)

        def fields(go: Callable[..., Any]) -> None:
            box['tag'] = ui.input(label='Tag', autocomplete=list(self._lib('all_tags', default=[]) or [])) \
                .props('dense outlined autofocus maxlength=40').classes('w-full')
            box['tag'].on('keydown.enter', go)

        self._ask(f'Add a tag to {files_text(len(keys))}',
                  'The tags a file already has stay. Identical copies share tags, so they get it too.', 'Add tag',
                  confirm, fields)

    def _ask_remove_tag(self) -> None:
        keys = self._prune_now()
        if not keys:
            return
        ticked = set(keys)
        spelled: dict[str, str] = {}
        count: dict[str, int] = {}
        for rec in self._shown_records():
            if rec['key'] in ticked:
                for t in rec.get('tags') or []:
                    name = spelled.setdefault(t.casefold(), t)
                    count[name] = count.get(name, 0) + 1
        if not count:
            ui.notify('None of the ticked files has a tag.', type='info')
            return
        options = {t: f'{t} ({files_text(count[t])})' for t in sorted(count, key=str.casefold)}
        box: dict[str, Any] = {}

        async def confirm() -> bool:
            now = await self._prune(keys)
            return not now or await self._change_many(now, untag=box['tag'].value)

        def fields(_go: Callable[..., Any]) -> None:
            box['tag'] = ui.select(options=options, value=next(iter(options)), label='Tag') \
                .props('dense outlined options-dense').classes('w-full')

        self._ask(f'Remove a tag from {files_text(len(keys))}?',
                  'The tag is taken off the ticked files that have it. Identical copies share tags, so they lose it '
                  'too.', 'Remove tag', confirm, fields)

    # ---- the detail panel

    def _lib(self, name: str, *args: Any, default: Any = None) -> Any:
        """Call an optional Library method; a Library without it, or a failing call, gives `default` (a failure in
        the notes, previews or pickle parts never stops the panel)."""
        fn = getattr(self.library, name, None)
        if not callable(fn):
            return default
        try:
            return fn(*args)
        except Exception:
            log.exception('%s failed', name)
            return default

    def _detail_state(self, key: str | None) -> tuple:
        rec = self.library.file(key) if key else None
        reason = (action_block_reason(self.library, rec) or (BUSY_TEXT if self.busy else '')) if rec else ''
        pics = self._cached_pics(key) if rec else []
        hint = (self._lib('preview_hint', key, default={}) or {}) if rec else {}
        # only what the panel shows of it: the first note makes notes.json (state 'missing' -> 'ok'), and that alone must
        # not redraw the panel under the user
        notes = {'read_only': bool((self._lib('notes_status', default={}) or {}).get('read_only'))} if rec else {}
        if rec:  # why no base model or kind can be set, '' when one can (the same: only what the panel shows)
            st = self._lib('overrides_status', default={}) or {}
            notes['family_locked'] = str(st.get('detail') or '') if st.get('read_only') else ''
        return rec, reason, pics, hint, notes

    def _pics_token(self, key: str, rec: dict[str, Any]) -> Any:
        """What the picture list depends on: the file, the Library's change counter (its record when it has none), and
        what the pictures are found by: a click can be drawn from a list that is older than the counter."""
        version = self._lib('view_version')
        return (key, version if version is not None else repr(rec),
                *(rec.get(k) for k in ('sha256', 'hash_state', 'run', 'civitai')))

    def _cached_pics(self, key: str | None) -> list[dict[str, Any]]:
        cache = self._pics_cache
        return list(cache[1]) if cache is not None and cache[0][0] == key else []

    def _ensure_pics(self, key: str, rec: dict[str, Any]) -> None:
        """Ask for the picture list when the file or the Library's view version is not the one the cache has. The
        answer comes back through `_load_pics` (off the event loop); nothing is asked twice for the same token."""
        token = self._pics_token(key, rec)
        if token == self._pics_want:
            return  # cached or already being listed
        self._pics_want = token
        try:
            asyncio.get_running_loop()
        except RuntimeError:  # no event loop (a plain call): nothing to block
            self._pics_cache = (token, list(self._lib('preview_list', key, default=[]) or []))
            return
        background_tasks.create(self._load_pics(key, token), name='preview-list')

    async def _load_pics(self, key: str, token: Any) -> None:
        def listed() -> Any:
            with self._list.now() or contextlib.nullcontext():  # the pictures of what the page shows
                return self._lib('preview_list', key, default=[])

        try:
            pics = await run.io_bound(listed)
        except Exception:
            log.exception('listing the pictures failed')
            if self._pics_want == token:
                self._pics_want = None
            return
        if token != self._pics_want:
            return  # the user selected another file (or the Library changed) meanwhile: this answer is stale
        self._pics_cache = (token, list(pics or []))
        drawn = self._detail_sig
        if isinstance(drawn, tuple) and drawn[0] == key and drawn[3] == self._pics_cache[1]:
            return  # the panel already shows these pictures: nothing to draw (and no rebuild under a typing user)
        with await self._list.recent():
            self.refresh_detail(force=False)

    @staticmethod
    def _same_but_note(new: Any, old: Any) -> bool:
        """Is the panel state `new` the drawn state `old` with only the file's note different?"""
        if not isinstance(old, tuple) or not isinstance(new, tuple) or len(old) != len(new):
            return False
        a, b = new[1], old[1]
        if not isinstance(a, dict) or not isinstance(b, dict):
            return False
        strip = lambda r: {k: v for k, v in r.items() if k != 'note'}  # noqa: E731
        return strip(a) == strip(b) and new[2:] == old[2:] and new[0] == old[0]

    def _has_unsaved_text(self, key: str | None, rec: dict[str, Any] | None) -> bool:
        if not key:
            return False
        if self._family_busy:  # a list is open or a name is being typed: a redraw would take it away
            return True
        if key in self._note_saving:
            return True
        if self._tag_drafts.get(key, '').strip():
            return True
        draft = self._note_drafts.get(key)
        return draft is not None and draft.strip() != ((rec or {}).get('note') or '').strip()

    def refresh_detail(self, force: bool = True) -> None:
        if self._detail_box is None:
            return
        first = self.library.file(self.selected_key) if self.selected_key else None
        if first:
            self._ensure_pics(self.selected_key, first)
        rec, reason, pics, hint, notes_st = self._detail_state(self.selected_key)
        sig = (self.selected_key, rec, reason, pics, hint, notes_st, self.selected_key in self._revealed)
        if not force and sig == self._detail_sig:
            return
        if not force and self._has_unsaved_text(self.selected_key, rec):
            return  # the user is typing in a note or tag box: the poll draws the panel after the text is saved
        self._detail_sig = copy.deepcopy(sig)  # a copy: the Library may edit its own
        self._detail_gen += 1
        self._family_busy.clear()  # the selects it spoke of are replaced now
        self._detail_box.clear()
        if self.new_look:  # under 1240px wide the panel is a sheet from the right, open while a file is selected
            if self.selected_key:
                self._detail_box.classes(add='rz-open')
            else:
                self._detail_box.classes(remove='rz-open')
        with self._detail_box:
            if self.new_look and self.selected_key:
                ui.button('Close', icon='close', on_click=self._close_detail, color=None) \
                    .props('flat dense no-caps').classes('rz-detail-close self-end')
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
            if h_state == 'error' and rec.get('hash_error'):
                with ui.row().classes('w-full items-start gap-2 rz-banner info'):
                    ui.icon('warning')
                    ui.label(f"Hashing failed: {rec['hash_error']}").classes('text-xs rz-err break-all')

            # Summary facts
            facts = [
                f"{fmt_size(rec.get('size'))}",
                f"Modified {fmt_date(rec.get('mtime'))}" if rec.get('mtime') else '',
                f"{rec['tensors']:,} tensors" if rec.get('tensors') is not None else '',
                rec.get('base_model') or '',
            ]
            ui.label(' · '.join(p for p in facts if p)).classes('w-full text-xs rulz-muted break-words')
            if rec.get('kept_copies'):
                with ui.row().classes('w-full items-center gap-2 no-wrap kept-copies'):
                    ui.icon('bookmark').classes('rulz-muted')
                    ui.label('Extra copies kept on purpose').classes('text-xs')

            if not rec.get('header_ok', True):
                err_text = rec.get('error') or 'Header could not be read.'
                with ui.row().classes('w-full items-start gap-2 rz-banner info'):
                    ui.icon('warning')
                    ui.label(f'Damaged header: {err_text}').classes('text-xs rz-err')

            self._pickle_banner(rec)
            if callable(getattr(self.library, 'set_override', None)):
                ui.separator()
                self._family_section(rec, str(notes_st.get('family_locked') or ''))
                ui.separator()
            self._pictures(rec, pics)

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
                rename_btn = ui.button('Rename', icon='edit', color=None,
                                       on_click=lambda k=key: self._list.draw(lambda: self.actions.open_rename(k))) \
                    .props('outline dense no-caps')
                move_btn = ui.button('Move', icon='drive_file_move', color=None,
                                     on_click=lambda k=key: self._list.draw(lambda: self.actions.open_move(k))) \
                    .props('outline dense no-caps')
                delete_btn = ui.button('Delete', icon='delete_outline', color=None,
                                       on_click=lambda k=key: self._list.draw(lambda: self.actions.open_delete(k))) \
                    .props('unelevated dense no-caps').classes('rz-danger-btn')
                if reason:
                    for btn in (rename_btn, move_btn, delete_btn):
                        btn.disable()
                        btn.tooltip(reason)
                elif rec.get('move_allowed') is False:  # 0.10.0: a Downloads file that may be unfinished
                    for btn in (rename_btn, move_btn):
                        btn.disable()
                        btn.tooltip('This download may be unfinished: its format does not show that the whole file '
                                    'is there. Move it by hand if you know it is complete.')

            if callable(getattr(self.library, 'set_notes', None)):
                ui.separator()
                self._notes_section(rec, notes_st)

            ui.separator()

            # Path
            ui.label('Path').classes('text-xs font-semibold rulz-muted uppercase')
            ui.label(rec.get('path', '')).classes('text-xs rulz-mono break-all')
            wsl = ' (WSL)' if rec.get('side') == 'wsl' else ''  # a Windows source says so in its label
            ui.label(f"Source: {rec.get('root_label', '')}{wsl} · {rec.get('rel', '')}") \
                .classes('text-xs rulz-muted break-all')
            if rec.get('is_link') and rec.get('real_path'):
                ui.label(f"Symlink target: {rec['real_path']}").classes('text-xs rulz-mono rulz-muted break-all')

            # SHA-256
            if rec.get('sha256'):
                ui.label('SHA-256').classes('text-xs font-semibold rulz-muted uppercase mt-1')
                ui.label(rec['sha256']).classes('text-xs rulz-mono break-all')
                self._recheck_lines(rec)

            self._used_by_lines(rec)

            ui.separator()

            # Civitai
            ui.label('Civitai').classes('text-xs font-semibold rulz-muted uppercase')
            civitai = rec.get('civitai')
            if isinstance(civitai, dict) and civitai.get('model'):
                ui.label(f"{civitai['model']}" + (f" ({civitai.get('version')})" if civitai.get('version') else '')) \
                    .classes('text-sm font-medium')
                if civitai.get('type'):
                    ui.label(f"Type: {civitai['type']}").classes('text-xs rulz-muted')
                if civitai.get('base_model'):
                    ui.label(f"Base model: {civitai['base_model']}").classes('text-xs rulz-muted')
                self._update_lines(rec.get('update'))
                words = [str(w) for w in (civitai.get('trained_words') or []) if str(w).strip()]
                if words:
                    ui.label('Trigger words').classes('text-xs font-semibold rulz-muted mt-1')
                    with ui.row().classes('w-full items-center flex-wrap gap-1'):
                        for w in words:
                            ui.button(w, icon='content_copy', on_click=lambda _=None, t=w: copy_text(t, 'Copied.'),
                                      color=None).props('flat dense no-caps size=sm').classes('rz-chip')
                        ui.button('Copy all', icon='content_copy',
                                  on_click=lambda _=None, t=', '.join(words): copy_text(t, 'Copied all trigger words.'),
                                  color=None).props('outline dense no-caps size=sm')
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

            lookup_text = 'Look up again to get a preview' if hint.get('lookup_again') else 'Look up on Civitai'
            lookup_btn = ui.button(
                lookup_text,
                icon='travel_explore',
                on_click=lambda k=key: self._lookup_civitai(k),
            ).props('flat dense no-caps')
            if not rec.get('sha256'):
                lookup_btn.disable()
                lookup_btn.tooltip('Hash this file first to look it up on Civitai.')
            ui.label("Only the file's SHA-256 is sent to civitai.com.").classes('text-xs rulz-faint')
            if hint.get('can_download'):
                ui.button('Download the Civitai picture', icon='image', color=None,
                          on_click=lambda _=None, k=key: self._download_preview(k)).props('flat dense no-caps')
            if hint.get('queued'):
                ui.label('Downloading the Civitai picture...').classes('text-xs rulz-muted')
            if hint.get('error'):
                ui.label(f"The Civitai picture could not be downloaded: {hint['error']}").classes('text-xs rz-warn')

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
                    with ui.row().classes('items-center gap-1 no-wrap'):
                        ui.label(f"Trigger word: {run_info['trigger_word']}").classes('text-xs rulz-mono')
                        ui.button(icon='content_copy', color=None,
                                  on_click=lambda _=None, t=str(run_info['trigger_word']): copy_text(t, 'Copied.')) \
                            .props('flat round dense size=xs aria-label="Copy the trigger word"') \
                            .classes('rz-icon-btn').tooltip('Copy the trigger word')
                if run_info.get('arch'):
                    ui.label(f"Architecture: {run_info['arch']}").classes('text-xs rulz-muted')
                if run_info.get('how'):
                    ui.label(f"Linked by: {run_info['how']}").classes('text-xs rulz-faint')

            # Metadata
            ui.separator()
            meta = file_meta(rec.get('meta') or {})  # without the keys this app added
            if self.new_look and meta:  # folded: the keys can fill several screens
                with ui.expansion(f'Header metadata ({len(meta)})', caption='The keys the file\'s header holds') \
                        .classes('w-full rz-fold'):
                    self._meta_lines(meta)
                return
            ui.label(f'Header metadata ({len(meta)})').classes('text-xs font-semibold rulz-muted uppercase')
            if meta:
                self._meta_lines(meta)
            else:
                ui.label('No metadata keys in header.').classes('text-xs rulz-muted')

    @staticmethod
    def _meta_lines(meta: dict[str, Any]) -> None:
        with ui.scroll_area().classes('w-full max-h-64 rz-box p-2'):
            with ui.column().classes('w-full gap-1'):
                for mk in sorted(meta.keys()):
                    with ui.column().classes('w-full gap-0 pb-1'):
                        ui.label(str(mk)).classes('rz-meta-key rulz-mono')
                        ui.label(str(meta[mk])).classes('rz-meta-val rulz-mono')

    def _close_detail(self) -> None:
        """The sheet's Close (new look, narrow window): no file is selected any more."""
        self.selected_key = None
        self.refresh_detail()

    @staticmethod
    def _update_lines(update: Any) -> None:
        """0.8.0: the newer version Civitai has, in words. Only when the record has an update (the setting is on)."""
        if not isinstance(update, dict):
            return
        date = str(update.get('date') or '')[:10]
        name = str(update.get('version') or '')
        ui.label(f"Newer version on Civitai: {name}" + (f' ({date})' if date else '')) \
            .classes('text-xs font-medium rz-warn')
        try:
            more = int(update.get('newer_count') or 0) - 1
        except (TypeError, ValueError):
            more = 0
        if more > 0:
            ui.label(f'+{more} more').classes('text-xs rulz-muted')
        if update.get('other_base') and update.get('base_model'):
            ui.label(f"Different base model: {update['base_model']}").classes('text-xs rulz-muted')
        if update.get('url'):
            ui.link('Open the new version', update['url'], new_tab=True).classes('text-xs rz-link')

    def _recheck_lines(self, rec: dict[str, Any]) -> None:
        """The disk health re-check, in words: when the file was last re-checked, and for a file whose contents changed
        on disk both hashes. Only for a file with a current hash."""
        if (rec.get('hash_state') or '') != 'done':
            return
        v = rec.get('verify')
        if not isinstance(v, dict):
            ui.label('Never re-checked').classes('text-xs rulz-muted')
            return
        when = fmt_date(v.get('checked_at'))
        if v.get('state') == 'changed':
            blocker = str(self._lib('repair_blocker', rec, default='') or '')
            refusal = str(self._lib('repair_refusal', rec, default='') or '')
            if blocker:  # the app may have moved it to Holding, or put the good copy in its place
                ui.label(f'Changed on disk: found at the re-check of {when}.').classes('text-xs rz-err')
                ui.label('A repair of this file is not finished: see the message at the top of the page.') \
                    .classes('text-xs rz-warn')
            else:
                ui.label(f'Changed on disk: found at the re-check of {when}. The app has not changed the file.') \
                    .classes('text-xs rz-err')
                ui.label(('You can accept the new contents on the Problems tab. ' + refusal) if refusal else
                         'You can repair it from a healthy copy, or accept the new contents, on the Problems tab.') \
                    .classes('text-xs rulz-muted')
            ui.label(f"Stored hash: {v.get('expected') or ''}").classes('text-xs rulz-mono rulz-muted break-all')
            ui.label(f"Hash found now: {v.get('found') or ''}").classes('text-xs rulz-mono rz-err break-all')
        elif v.get('state') == 'error':
            ui.label(f"Last re-checked: {when}, but the file could not be read ({v.get('error') or 'unknown error'})") \
                .classes('text-xs rz-warn')
        else:
            ui.label(f'Last re-checked: {when}').classes('text-xs rulz-muted')

    @staticmethod
    def _used_by_lines(rec: dict[str, Any]) -> None:
        """Which workflows in the workflow folders name this file. Nothing when no workflow folder is read."""
        used = rec.get('used_by')
        if used is None:
            return
        ui.label('Used by').classes('text-xs font-semibold rulz-muted uppercase mt-1')
        if not used:
            ui.label('Not used by any workflow in your workflow folders' if rec.get('used_by_complete') else
                     'Not found in the workflows read so far: a workflow folder could not be read fully'
                     ).classes('text-xs rulz-muted')
            return
        n = len(used)
        ui.label(f'Used by {n} workflow{"" if n == 1 else "s"}').classes('text-sm font-medium')
        with ui.column().classes('w-full gap-0'):
            for w in used[:USED_BY_SHOWN]:
                with ui.row().classes('items-center gap-1 no-wrap'):
                    ui.label(str(w.get('workflow') or '')).classes('text-xs break-all')
                    if w.get('match') != 'yes':
                        ui.label('possible').classes('rz-badge rz-warn')
            if n > USED_BY_SHOWN:
                ui.label(f'... and {n - USED_BY_SHOWN} more').classes('text-xs rulz-muted')

    # ---- Check a workflow (0.7.0)

    def _open_check(self) -> None:
        """The dialog: a file picker, then the answer. The file is read in memory, never saved."""
        if self._check_dialog is None:
            parent = self._big_parent if self._big_parent is not None else ui.context.slot.parent
            with parent:
                with ui.dialog() as self._check_dialog, ui.card().classes('rulz-card p-4 gap-3 w-[760px] max-w-[94vw]'):
                    name_dialog(self._check_dialog, 'Check a workflow')
                    ui.label('Check a workflow').classes('rz-title')
                    ui.label('Pick a ComfyUI workflow (.json) or a picture made by ComfyUI (.png), up to 32 MB. It is '
                             'read here and not saved, and nothing is sent anywhere.').classes('text-xs rulz-muted')
                    ui.upload(on_upload=self._on_check_upload, auto_upload=True, max_file_size=CHECK_MAX_BYTES,
                              label='Choose a .json or .png file',
                              on_rejected=lambda _=None: self._show_check_message(
                                  'That file was not taken: it is over 32 MB or not a .json or .png file.', True)) \
                        .props('flat bordered accept=".json,.png"').classes('w-full')
                    self._check_box = ui.column().classes('w-full gap-2')
                    with ui.row().classes('w-full justify-end'):
                        ui.button('Close', color=None, on_click=self._check_dialog.close).props('flat dense no-caps')
        self._check_box.clear()
        self._check_dialog.open()

    def _show_check_message(self, text: str, error: bool = False) -> None:
        if self._check_box is None:
            return
        self._check_box.clear()
        with self._check_box:
            ui.label(text).classes('text-sm ' + ('rz-err' if error else 'rulz-muted'))

    async def _on_check_upload(self, e: Any) -> None:
        file = e.file
        name = str(getattr(file, 'name', '') or '')
        if self._check_busy:
            return
        try:
            if file.size() > CHECK_MAX_BYTES:
                self._show_check_message('That file is over 32 MB, so it was not read.', True)
                return
            self._check_busy = True
            self._show_check_message(f'Reading {name}...')
            data = await file.read()
            result = await run.io_bound(self.library.check_workflow, data, name)
        except Exception as exc:
            log.exception('checking the workflow failed')
            self._show_check_message(f'Could not check that file: {exc}', True)
            return
        finally:
            self._check_busy = False
        self._render_check(name, result or {})

    def _render_check(self, name: str, result: dict[str, Any]) -> None:
        if self._check_box is None:
            return
        self._check_box.clear()
        items = result.get('items') or []
        with self._check_box:
            ui.label(name or 'Workflow').classes('text-sm font-semibold break-all')
            if result.get('error'):
                with ui.row().classes('w-full items-start gap-2 rz-banner info no-wrap'):
                    ui.icon('warning')
                    ui.label(str(result['error'])).classes('text-sm')
            if not items:
                if not result.get('error'):
                    ui.label('This workflow names no model files.').classes('text-sm rulz-muted')
                return
            have, missing = int(result.get('have') or 0), int(result.get('missing') or 0)
            ui.label(f'{len(items)} model name{"" if len(items) == 1 else "s"}: {have} found, {missing} missing') \
                .classes('text-xs rulz-muted')
            with ui.scroll_area().classes('w-full max-h-[55vh]'):
                with ui.column().classes('w-full gap-2'):
                    for item in items:
                        self._check_item(item)

    @staticmethod
    def _check_item(item: dict[str, Any]) -> None:
        word, tone = CHECK_STATUS.get(item.get('status'), CHECK_STATUS['missing'])
        with ui.column().classes('w-full gap-1 rz-box p-2'):
            with ui.row().classes('w-full items-center justify-between gap-2 no-wrap'):
                ui.label(str(item.get('name') or '')).classes('text-xs rulz-mono break-all min-w-0')
                ui.label(word).classes(f'rz-badge {tone}')
            if item.get('node'):
                ui.label(f"Node: {item['node']}").classes('text-xs rulz-faint')
            for h in item.get('have') or []:
                maybe = ' (possible match)' if h.get('match') != 'yes' else ''
                where = 'WSL' if h.get('side') == 'wsl' else 'Windows'
                ui.label(f"{where}: {h.get('path', '')}{maybe}").classes('text-xs rulz-mono break-all')
            if item.get('not_same_place'):
                ui.label('Not in the same place as ComfyUI').classes('text-xs rz-warn')
            show_links(item.get('links'))

    # ---- base model and kind (0.18.0)

    def _family_section(self, rec: dict[str, Any], locked: str) -> None:
        """The two selects and, under each, where its value comes from. `locked`: why the store takes no change ('' =
        it does). Every text here can come from a file or from Civitai, so it is only ever drawn as plain text."""
        key = rec['key']
        ui.label('Base model and kind').classes('text-xs font-semibold rulz-muted uppercase')
        why = ''
        if not rec.get('override_ok'):
            why = 'Hash this file first: the base model and kind you set belong to the content of a file.'
        elif locked:
            why = f'The base models and kinds you set are read-only this time: {locked}'

        auto = str(rec.get('base_model_auto') or '') or 'unknown'
        if len(auto) > AUTO_TEXT_SHOWN:
            auto = auto[:AUTO_TEXT_SHOWN - 3] + '...'
        chosen = str(rec.get('base_model') or '') if rec.get('base_model_from') == 'you' else ''
        options = {'': f'Automatic ({auto})'}
        for name in [*(self._lib('family_choices', default=[]) or []), chosen]:
            if name:
                options.setdefault(name, name)
        base = ui.select(options=options, value=chosen, label='Base model', new_value_mode='add-unique') \
            .props('dense outlined options-dense').classes('w-full')
        self._family_select(base, key, 'base_model', why)
        if not why:  # in words, not as a tooltip: that would lie over the open list
            ui.label('For your own name, type it and press Enter.').classes('text-xs rulz-faint')
        ui.label(BASE_FROM.get(rec.get('base_model_from') or '', '')).classes('text-xs rulz-muted')
        raw = str(rec.get('base_model_raw') or '')
        if raw and raw != rec.get('base_model'):
            ui.label(f'In the file: {raw}').classes('text-xs rulz-muted break-all')

        chosen = str(rec.get('kind') or '') if rec.get('kind_from') == 'you' else ''
        kinds = {'': f"Automatic ({kind_label(rec.get('kind_auto') or '')})"}
        kinds.update((k, kind_label(k)) for k in KINDS)
        kind = ui.select(options=kinds, value=chosen, label='Kind') \
            .props('dense outlined options-dense').classes('w-full')
        self._family_select(kind, key, 'kind', why)
        ui.label(KIND_FROM.get(rec.get('kind_from') or '', '')).classes('text-xs rulz-muted')
        if why:  # in words too: a tooltip needs a mouse
            ui.label(why).classes('text-xs rz-warn' if rec.get('override_ok') else 'text-xs rulz-muted')

    def _family_select(self, box: Any, key: str, field: str, why: str) -> None:
        """A select that takes no change (`why` says why, also as its tooltip), or one that saves at once and holds
        the poll's redraw back while the user is in it."""
        if why:
            box.disable()
            box.tooltip(why)
            return
        gen = self._detail_gen  # an event of a select that was replaced since says nothing about the new one
        box.on_value_change(lambda e, k=key, g=gen: self._set_family(k, field, g, e.value))
        for event, what, on in (('focus', 'focus', True), ('blur', 'focus', False),
                                ('popup-show', 'popup', True), ('popup-hide', 'popup', False)):
            box.on(event, lambda _=None, w=what, o=on, g=gen: self._family_in_use(field, w, o, g))

    def _family_in_use(self, field: str, what: str, on: bool, gen: int) -> None:
        if gen != self._detail_gen:
            return
        if on:
            self._family_busy.add((field, what))
            return
        self._family_busy.discard((field, what))
        if not self._family_busy:  # draw what the poll held back while the user was in the select
            background_tasks.create(self._family_catch_up(gen), name='family-catch-up')

    async def _family_catch_up(self, gen: int) -> None:
        await asyncio.sleep(BLUR_WAIT)
        with await self._list.recent():
            if gen == self._detail_gen and not self._family_busy:
                self.refresh_detail(force=False)

    async def _set_family(self, key: str, field: str, gen: int, value: Any) -> None:
        """Save one select at once (off the page's thread). A change that is refused is said once and the select goes
        back to what is stored."""
        if gen != self._detail_gen:
            return
        self._family_saving[key] = self._family_saving.get(key, 0) + 1
        try:
            saved = await self._save_family(key, field, value)
        finally:
            self._family_saving[key] -= 1
        if saved is None:  # nothing to save
            return
        with await (self._list.fresh() if saved else self._list.recent()):
            if saved:
                self._render_chips()  # first: a filter on the old value is dropped before the table is filtered
                self.refresh_table(force=False)
            if gen != self._detail_gen:  # another file by now
                return
            if self._family_saving[key]:  # a newer pick is on its way: drawn now, its select would jump back
                return
            self._family_busy.clear()  # the choice is made: the panel may be drawn over the select
            if saved:
                self._redraw_detail()
            else:
                self.refresh_detail()  # drawn anew: a refused name is still typed in the box, and in its list

    async def _save_family(self, key: str, field: str, value: Any) -> bool | None:
        """True: saved, False: refused (said to the user), None: that is what is stored already."""
        async with self._family_locks.setdefault(key, asyncio.Lock()):  # a second pick waits for the first
            with await self._list.fresh():
                rec = self.library.file(key) or {}
            old = str(rec.get(field) or '') if rec.get(f'{field}_from') == 'you' else ''
            if value == old:
                return None
            if value is not None:
                try:
                    await run.io_bound(lambda: self.library.set_override(key, **{field: value}))
                    return True
                except ValueError as exc:
                    notify_error(str(exc))
                except Exception as exc:
                    log.exception('set_override failed')
                    notify_error(f'Could not save: {exc}')
            return False

    # ---- pickle check (F8)

    MAX_REFS_SHOWN = 20

    def _pickle_banner(self, rec: dict[str, Any]) -> None:
        """What the pickle check found, in words: a banner for a file that is unsafe or could not be fully checked, a
        quiet line for the rest. Nothing for a file whose name is not a pickle type."""
        pk = rec.get('pickle')
        if not isinstance(pk, dict):
            return
        state, verdict = pk.get('state'), pk.get('verdict')
        if state == 'pending':
            ui.label('Pickle check: not done yet.').classes('text-xs rulz-muted')
            return
        if state == 'not-checked':
            ui.label(f"Pickle check: not checked. {pk.get('error') or ''} It is tried again at the next scan."
                     .replace('  ', ' ')).classes('text-xs rz-warn')
            return
        if pk.get('format') == 'not-pickle':
            ui.label('Pickle check: this file holds no pickle.').classes('text-xs rulz-muted')
            return
        sentence = 'This file can run code when it is loaded. Prefer a .safetensors version.'
        if verdict == 'ok':
            ui.label(f'Pickle check: only the usual tensor code was found. {sentence}').classes('text-xs rulz-muted')
            return
        refs = [(r, 'rz-err') for r in pk.get('dangerous') or []] + [(r, 'rz-warn') for r in pk.get('unknown') or []]
        if verdict == 'danger':
            tone, icon = 'err', 'gpp_bad'
            head = 'Unsafe pickle file: it refers to code that can run commands or reach the network.'
            detail = f'Do not load it unless you trust where it came from. {sentence}'
        elif verdict == 'warn':
            tone, icon = 'warn', 'warning'
            head = 'Pickle file with unusual code references.'
            detail = ('That is often normal for a training checkpoint: check where the file came from. '
                      + sentence)
        else:
            tone, icon = 'warn', 'warning'
            head = 'Pickle file that could not be fully checked.'
            detail = f"{pk.get('error') or ''} {sentence}".strip()
        with ui.column().classes(f'w-full gap-1 rz-banner {tone}'):
            with ui.row().classes('w-full items-start gap-2 no-wrap'):
                ui.icon(icon)
                with ui.column().classes('gap-1 min-w-0 flex-1'):
                    ui.label(head).classes('text-sm font-semibold')
                    ui.label(detail).classes('text-xs')
            for ref, cls in refs[:self.MAX_REFS_SHOWN]:
                ui.label(ref).classes(f'text-xs rulz-mono break-all {cls}')
            if len(refs) > self.MAX_REFS_SHOWN:
                ui.label(f'... and {len(refs) - self.MAX_REFS_SHOWN} more').classes('text-xs')
            if pk.get('unresolved'):
                n = pk['unresolved']
                ui.label(f"{n} reference{'' if n == 1 else 's'} could not be worked out.").classes('text-xs')

    # ---- pictures (F5)

    _SOURCES = {'local': 'Picture next to the file', 'run': 'Sample picture of the RulZ Trainer run',
                'civitai': 'Picture from Civitai'}

    def _pictures(self, rec: dict[str, Any], pics: list[dict[str, Any]]) -> None:
        if not pics:
            return
        key = rec['key']
        main = pics[0]
        blurred = bool(main.get('mature')) and key not in self._revealed
        with ui.column().classes('w-full gap-1'):
            img = ui.image(preview_url(key, 0, main.get('rev'))).classes('w-full rounded cursor-pointer')
            if blurred:
                # no existing class blurs a picture: this inline style is the one exception to "classes only"
                img.style('filter: blur(28px)')
                self._pressable(img, 'Show the picture', lambda _=None, k=key: self._set_revealed(k, True))
            else:
                self._pressable(img, 'Enlarge the picture',
                                lambda _=None, k=key, p=main: self._open_big(k, 0, p.get('rev')))
            with ui.row().classes('w-full items-center justify-between gap-2'):
                ui.label(self._SOURCES.get(main.get('source'), '')).classes('text-xs rulz-faint')
                if main.get('mature'):
                    ui.button('Show' if blurred else 'Hide', icon='visibility' if blurred else 'visibility_off',
                              color=None, on_click=lambda _=None, k=key, b=blurred: self._set_revealed(k, b)) \
                        .props('flat dense no-caps size=sm')
            others = pics[1:]
            if others:
                with ui.row().classes('w-full items-center flex-wrap gap-1'):
                    for i, p in enumerate(others, 2):
                        t = ui.image(preview_url(key, p['n'], p.get('rev'))).classes('w-16 h-16 rounded cursor-pointer')
                        t.props('fit=cover')
                        self._pressable(t, f'Enlarge picture {i}',
                                        lambda _=None, k=key, pp=p: self._open_big(k, pp['n'], pp.get('rev')))

    @staticmethod
    def _pressable(img: ui.image, label: str, on_press: Callable[..., Any]) -> None:
        """A picture that is a button, for the keyboard and a screen reader too."""
        img.props('role=button tabindex=0')
        img.props['aria-label'] = label
        for event in ('click', 'keydown.enter', 'keydown.space.prevent'):
            img.on(event, on_press)

    def _set_revealed(self, key: str, show: bool) -> None:
        (self._revealed.add if show else self._revealed.discard)(key)
        self._list.draw(self._redraw_detail)

    def _open_big(self, key: str, n: int, rev: Any) -> None:
        if self._big_dialog is None:
            if self._big_parent is None:
                return
            with self._big_parent:  # one dialog for the large picture, its content replaced each time it opens
                with ui.dialog() as self._big_dialog, ui.card().classes('rulz-card p-3 gap-2 max-w-[92vw]'):
                    name_dialog(self._big_dialog, 'Picture')
                    self._big_box = ui.column().classes('w-full gap-2')
        self._big_box.clear()
        with self._big_box:
            ui.image(preview_url(key, n, rev)).classes('w-full').style('max-height: 80vh; min-width: 320px')
            with ui.row().classes('w-full justify-end'):
                ui.button('Close', color=None, on_click=self._big_dialog.close).props('flat dense no-caps')
        self._big_dialog.open()

    async def _download_preview(self, key: str) -> None:
        try:
            await run.io_bound(self.library.request_preview, key)
            notify_ok('Downloading the picture in the background.')
        except Exception as exc:
            notify_error(str(exc))
        with await self._list.recent():
            self._redraw_detail()

    # ---- notes, tags, favourites (F6)

    def _notes_section(self, rec: dict[str, Any], status: dict[str, Any]) -> None:
        key = rec['key']
        ui.label('Notes and tags').classes('text-xs font-semibold rulz-muted uppercase')
        if not rec.get('notes_ok'):
            ui.label('Hash this file to add notes').classes('text-xs rulz-muted')
            ui.label('Notes, tags and the favourite star belong to the content of a file, so they follow it when it '
                     'is renamed or moved.').classes('text-xs rulz-faint')
            return
        read_only = bool(status.get('read_only'))
        if read_only:
            ui.label('Your notes could not be read, so they are read-only until this is fixed.') \
                .classes('text-xs rz-warn')
        fav = bool(rec.get('favourite'))
        with ui.row().classes('w-full items-center gap-2'):
            star = ui.button(icon='star' if fav else 'star_border', color=None,
                             on_click=lambda _=None, k=key, f=fav: self._toggle_favourite(k, not f)) \
                .props('flat round dense').classes('rz-warn' if fav else 'rz-icon-btn')
            star.tooltip('Remove from favourites' if fav else 'Add to favourites')
            star.props['aria-label'] = 'Remove from favourites' if fav else 'Add to favourites'
            self._star = star
            ui.label('Favourite' if fav else 'Not a favourite').classes('text-xs rulz-muted')
            if read_only:
                star.disable()
        tags = list(rec.get('tags') or [])
        with ui.row().classes('w-full items-center flex-wrap gap-1'):
            for t in tags:
                chip = ui.button(t, color=None, on_click=lambda _=None, k=key, tt=t: self._remove_tag(k, tt)) \
                    .props('flat dense no-caps size=sm icon-right=close').classes('rz-chip')
                chip.tooltip('Remove this tag')
                if read_only:
                    chip.disable()
        suggestions = [t for t in (self._lib('all_tags', default=[]) or []) if t not in tags]
        tag_input = ui.input(placeholder='Add a tag and press Enter', value=self._tag_drafts.get(key, ''),
                             autocomplete=suggestions).props('dense outlined').classes('w-full')
        self._tag_input = tag_input
        tag_input.on_value_change(lambda e, k=key: self._tag_drafts.__setitem__(k, e.value or ''))
        tag_input.on('keydown.enter', lambda _=None, k=key, box=tag_input: self._add_tag(k, box))
        note = ui.textarea(label='Note', value=self._note_drafts.get(key, rec.get('note') or '')) \
            .props('dense outlined autogrow').classes('w-full')
        note.on_value_change(lambda e, k=key: self._note_drafts.__setitem__(k, e.value or ''))
        gen = self._detail_gen  # a blur that comes after the panel was drawn again is not the user leaving the box
        note.on('blur', lambda _=None, k=key, box=note, g=gen: self._save_note(k, box, loud=False, gen=g))
        save = ui.button('Save note', icon='save', color=None,
                         on_click=lambda _=None, k=key, box=note: self._save_note(k, box, loud=True)) \
            .props('outline dense no-caps size=sm')
        if read_only:
            tag_input.disable()
            note.disable()
            save.disable()

    async def _set_notes(self, key: str, on_ok: Callable[[], None] | None = None, **fields: Any) -> bool:
        """Store a change (off the page's thread). On success `on_ok` runs and the panel and the table are drawn
        again."""
        try:
            await run.io_bound(lambda: self.library.set_notes(key, **fields))
        except ValueError as exc:
            notify_error(str(exc))
            self._list.draw(self._redraw_detail)
            return False
        except Exception as exc:
            log.exception('set_notes failed')
            notify_error(f'Could not save: {exc}')
            return False
        if on_ok is not None:
            on_ok()
        with await self._list.recent():  # notes, tags and favourites are not part of the list: they are always new
            self._redraw_detail()
            self.refresh_table(force=False)  # a note search may gain or lose the file
            self._render_chips()
        return True

    def _redraw_detail(self) -> None:
        """Draw the panel after a tag or favourite change, unless the user has unsaved text in a note or tag box: the
        box must stay under the cursor, and the poll draws the panel once the text is saved."""
        key = self.selected_key
        unsaved = self._has_unsaved_text(key, self.library.file(key) if key else None)
        self.refresh_detail(force=not unsaved)

    async def _change_tags(self, key: str, change: Callable[[list[str]], list[str] | None],
                           on_ok: Callable[[], None] | None = None) -> bool:
        """Change a file's tags one change at a time: each is applied to the list read right before it is written, so
        two quick changes cannot overwrite each other. `change` returns the new list, or None for "nothing to do"."""
        lock = self._tag_locks.setdefault(key, asyncio.Lock())
        async with lock:
            with await self._list.fresh():
                tags = change(list((self.library.file(key) or {}).get('tags') or []))
            if tags is None:
                if on_ok is not None:
                    on_ok()
                    self._list.draw(lambda: self.refresh_detail(force=False))
                return True
            return await self._set_notes(key, on_ok=on_ok, tags=tags)

    def _clear_tag_draft(self, key: str, box: Any = None) -> None:
        self._tag_drafts.pop(key, None)
        if box is not None:
            try:
                box.set_value('')
            except Exception:
                log.debug('tag box already gone', exc_info=True)

    async def _add_tag(self, key: str, box: Any) -> None:
        text = ' '.join(str(box.value or '').split())
        if not text:
            return

        def add(tags: list[str]) -> list[str] | None:
            if any(t.casefold() == text.casefold() for t in tags):
                return None
            return tags + [text]

        if await self._change_tags(key, add, on_ok=lambda: self._clear_tag_draft(key, box)):
            self._focus_in_panel(key, '_tag_input')

    async def _remove_tag(self, key: str, tag: str) -> None:
        if await self._change_tags(key, lambda tags: [t for t in tags if t != tag]):
            self._focus_in_panel(key, '_tag_input')

    async def _toggle_favourite(self, key: str, favourite: bool) -> None:
        if await self._set_notes(key, favourite=favourite):
            self._focus_in_panel(key, '_star')

    def _focus_in_panel(self, key: str, name: str) -> None:
        """The panel was drawn again: the control the user was on is a new one."""
        if self.selected_key == key:
            refocus_element(getattr(self, name, None))

    async def _save_note(self, key: str, box: Any, loud: bool, gen: int | None = None) -> None:
        """Save the note box (when it left the field, or Save was pressed). Nothing is written when the text is what is
        stored. The panel is not redrawn for a note: the box the user is in must stay. `gen` is the panel's draw count
        when the box was made: a blur from a box that has been replaced since is not the user leaving it."""
        if gen is not None and gen != self._detail_gen:
            return
        text = str(box.value or '').strip()
        with await self._list.recent():
            rec = self.library.file(key) or {}
        if text == (rec.get('note') or '').strip():
            self._note_drafts.pop(key, None)
            if loud:
                notify_ok('Note saved.')
            return
        self._note_saving.add(key)  # until the panel's drawn state is updated below, the text counts as unsaved
        try:
            try:
                await run.io_bound(lambda: self.library.set_notes(key, note=text))
            except ValueError as exc:
                notify_error(str(exc))
                return
            except Exception as exc:
                log.exception('set_notes failed')
                notify_error(f'Could not save: {exc}')
                return
            if (self._note_drafts.get(key) or '').strip() == text:  # typing went on meanwhile: keep the newer text
                self._note_drafts.pop(key, None)
            with await self._list.recent():
                if key == self.selected_key:
                    # The panel already shows the saved note, so a poll must not rebuild it for the note alone. Anything
                    # else that changed meanwhile (a hash, a picture, a pickle check) is left for the poll to draw.
                    new = (key, *self._detail_state(key), key in self._revealed)
                    if self._same_but_note(new, self._detail_sig):
                        self._detail_sig = copy.deepcopy(new)
                self.refresh_table(force=False)
            if loud:
                notify_ok('Note saved.')
        finally:
            self._note_saving.discard(key)

    def _hash_one(self, key: str) -> None:
        try:
            self.library.start_hashing([key])
            notify_ok('Queued file for hashing.')
        except Exception as exc:
            notify_error(f'Could not start hashing: {exc}')

    async def _lookup_civitai(self, key: str) -> None:
        if key in self._lookups:
            return  # a double click: one request is enough
        self._lookups.add(key)
        try:
            res = await run.io_bound(self.library.civitai_lookup, key)
            if isinstance(res, dict) and res.get('model'):
                notify_ok(f"Found on Civitai: {res['model']}")
            else:
                notify_ok('No match found on Civitai.')
            with await self._list.fresh():
                self._redraw_detail()
                self.refresh_table(force=False)
        except Exception as exc:
            notify_error(f'Civitai lookup failed: {exc}')
        finally:
            self._lookups.discard(key)
