"""The section "Where each file goes" of the Send dialog: a table of the files with the place of each, and a way to put
ticked ones somewhere else (see ../places.py)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from nicegui import ui

from .. import hub, places, vast
from ..remote_agent import COMFY_DIRS
from .common import SIZE_FORMAT_JS, KeySelectTable

BASE = 'The base folder itself'
CACHE_NOTE = 'The Hugging Face cache has its own places: nothing can be chosen here with that layout.'


def count(n: int, what: str) -> str:
    return f'{n:,} {what}' + ('' if n == 1 else 's')


def clash_text(plan: vast.Plan) -> str:
    """Why the plan's files cannot all be put where they are to go ('' when they can)."""
    if clashes := plan.collisions():
        return (f'{count(len(clashes), "file")} would get the same name (e.g. {clashes[0]}): keep the folders, use a folder '
                'per repo, or choose other places.')
    if blocked := plan.in_the_way():
        return (f'{blocked[0]} would be a file and also the folder of another file: choose another place for one of '
                'them.')
    return ''


@dataclass(slots=True)
class _File:
    name: str
    size: int
    dests: list[str]


class PlacesBox:
    """Built into the open dialog. ``chosen`` holds the places by file; ``changed`` is called after each change of it,
    and the dialog then calls ``show`` with its new plan.

    Only one page of the table is ever in the browser: a repo can have many thousands of files. So the ticks, the
    sorting and the pages are kept here."""

    def __init__(self, overrides: list[dict], changed: Callable[[], None]) -> None:
        self.chosen: dict[places.Key, str] = places.as_table(overrides)
        self._from_kit = frozenset(self.chosen)
        self.ticked: set[places.Key] = set()
        self._changed = changed
        self._plan: vast.Plan | None = None
        self._files: dict[places.Key, _File] = {}
        self._order: list[places.Key] = []
        # A row's number stands for one file as long as the dialog is open: a tick that was on its way while the
        # list changed can then never mean another file.
        self._numbers: dict[places.Key, int] = {}
        self._keys: list[places.Key] = []
        self._view = {'page': 1, 'rowsPerPage': 25, 'sortBy': None, 'descending': False}
        self._sent: tuple | None = None

        with ui.expansion('Where each file goes', icon='account_tree', value=bool(self.chosen)) \
                .classes('w-full rz-box').props('dense') as self.box:
            self.note = ui.label().classes('text-xs rulz-muted')
            with ui.row().classes('w-full items-center gap-2 no-wrap rz-warn') as self.lost_row:
                ui.icon('warning')
                self.lost = ui.label().classes('text-xs flex-1')
                self.forget_btn = ui.button('Forget', on_click=self.forget_gone) \
                    .props('flat dense no-caps size=sm')
            with ui.column().classes('w-full gap-2') as self.tools:
                ui.label('Tick files and put them in a folder below the one above, such as vae or loras/flux. A file '
                         'keeps its name.').classes('text-xs rulz-muted')
                with ui.row().classes('w-full items-center gap-2'):
                    with ui.dropdown_button('Put ticked files in...', icon='drive_file_move', auto_close=True) \
                            .props('no-caps outline') as self.put_btn:
                        for name in COMFY_DIRS:
                            ui.item(name, on_click=lambda n=name: self.put(n)).props('dense').classes('rulz-mono')
                        ui.separator()
                        ui.item(BASE, on_click=lambda: self.put('')).props('dense')
                    with ui.row().classes('items-center gap-1 no-wrap flex-1 min-w-[200px]'):
                        self.folder = ui.input('Or another folder') \
                            .props('outlined dense').classes('flex-1 rulz-mono')
                        self.folder.on('keydown.enter', self.put_typed)
                        self.typed_btn = ui.button('Put', on_click=self.put_typed).props('flat no-caps')
                self.said = ui.label().classes('text-xs break-all')
                with ui.row().classes('w-full items-center gap-1'):
                    self.ticks = ui.label().classes('text-xs rulz-muted mr-auto')
                    self.all_btn = ui.button('Tick all', on_click=self.tick_all)
                    self.none_btn = ui.button('Untick all', on_click=self.untick_all)
                    self.reset_btn = ui.button('Reset ticked', on_click=self.reset_ticked) \
                        .tooltip('Back to where the layout puts them')
                    self.reset_all_btn = ui.button('Reset all', on_click=self.reset_all) \
                        .tooltip('Forget every place chosen here')
                    for b in (self.all_btn, self.none_btn, self.reset_btn, self.reset_all_btn):
                        b.props('flat dense no-caps size=sm')
                self.table = KeySelectTable(columns=[
                    {'name': 'name', 'label': 'File', 'field': 'name', 'align': 'left', 'sortable': True},
                    {'name': 'size', 'label': 'Size', 'field': 'size', 'align': 'right', 'sortable': True,
                     'classes': 'whitespace-nowrap',
                     ':format': SIZE_FORMAT_JS},
                    {'name': 'dest', 'label': 'Goes to', 'field': 'dest', 'align': 'left', 'sortable': True},
                ], rows=[], row_key='id', selection='multiple', pagination={**self._view, 'rowsNumber': 0},
                    on_select=self._on_select).props('flat dense wrap-cells binary-state-sort hide-no-data '
                                                     'hide-selected-banner :rows-per-page-options="[25,50,100]"') \
                    .classes('w-full rz-file-places')
                self.table.add_slot('body-cell-name', r'''
                    <q-td :props="props">
                      <span class="break-all rulz-mono text-xs">{{ props.row.name }}</span></q-td>''')
                self.table.add_slot('body-cell-dest', r'''
                    <q-td :props="props"><span class="break-all rulz-mono text-xs"
                        :class="props.row.bad ? 'rz-err' : props.row.mine ? 'text-weight-bold' : 'rulz-muted'">
                        <q-icon v-if="props.row.mine" name="push_pin" size="14px" class="q-mr-xs"
                            aria-label="Chosen here"/>{{ props.row.dest }}</span></q-td>''')
                # With "rowsNumber" Quasar leaves pages and sorting to the server and asks for them with this.
                self.table.on('request', self._on_request,
                              js_handler='''(e) => emit({page: e.pagination.page, sortBy: e.pagination.sortBy,
                                  descending: e.pagination.descending, rowsPerPage: e.pagination.rowsPerPage})''')
        self.box.on_value_change(lambda e: self._draw() if e.value else None)
        self.show(None)

    # ---------------------------------------------------------------- for the dialog

    @property
    def overrides(self) -> list[dict]:
        return places.as_list(self.chosen)

    def show(self, plan: vast.Plan | None, cache: bool = False) -> None:
        """The dialog has a new plan (None: nothing is planned now). ``cache``: the layout is the cache's."""
        self._plan = plan
        self.tools.set_visibility(plan is not None and not cache)
        self.note.set_visibility(cache or plan is None)
        self.note.set_text((CACHE_NOTE + (f' {count(len(self.chosen), "place")} chosen before '
                                          f'{"is" if len(self.chosen) == 1 else "are"} not used.' if self.chosen
                                          else '')) if cache else 'The list comes when the files are known.')
        gone, filtered = (plan.places_gone, plan.places_filtered) if plan else (set(), set())
        self.lost.set_text(self._lost_text(gone, filtered))
        self.lost_row.set_visibility(bool(gone or filtered))
        self.forget_btn.set_visibility(bool(gone))
        self.box.props['caption'] = self._caption(plan, cache)
        if plan is None:
            self._files, self._order = {}, []
        if self.box.value:
            self._draw()

    def _lost_text(self, gone: set[places.Key], filtered: set[places.Key]) -> str:
        n = len(gone) + len(filtered)
        what = 'saved place' if gone | filtered <= self._from_kit else 'chosen place'
        text = f'{count(n, what)} {"matches" if n == 1 else "match"} no file any more'
        if filtered:
            text += (' (left out by the filter)' if not gone
                     else f' ({len(filtered):,} of them: left out by the filter)')
        return text + '.'

    def _caption(self, plan: vast.Plan | None, cache: bool) -> str:
        if cache:
            return 'Not with this layout'
        if not self.chosen:
            return 'All as set under "How"'
        if plan is None:
            return f'{count(len(self.chosen), "place")} chosen'
        files = {places.key(i.kind, i.repo, i.rev, i.path) for i in plan.items}
        mine = len(files & self.chosen.keys())
        rest = len(files) - mine
        return (f'{count(mine, "file")} with a place of {"its" if mine == 1 else "their"} own'
                + (f', {rest:,} without: as set under "How"' if rest else ''))

    # ---------------------------------------------------------------- what the buttons do

    def _say(self, text: str, bad: bool = False) -> None:
        self.said.classes(remove='rz-err rulz-muted', add='rz-err' if bad else 'rulz-muted')
        self.said.set_text(text)
        self.said.set_visibility(bool(text))

    def put_typed(self) -> None:
        text = (self.folder.value or '').strip()
        if text:
            self.put(text)
        else:
            self._say('Type a folder first.', bad=True)

    def put(self, folder: str) -> None:
        """The ticked files go into ``folder`` below the base folder: all of them, or none when one cannot."""
        if not self.ticked:
            self._say('Tick some files first.', bad=True)
            return
        try:
            new = {k: places.in_folder(folder, k[3]) for k in self.ticked}
        except ValueError as e:
            self._say(str(e), bad=True)
            return
        self.chosen.update(new)
        self.ticked = set()
        where = folder.strip().strip('/')
        self._say(f'{count(len(new), "file")} put in {where or "the base folder"}.')
        self._changed()

    def _forget(self, keys: set[places.Key], text: str) -> None:
        for k in keys:
            self.chosen.pop(k, None)
        self._say(text)
        self._changed()

    def reset_ticked(self) -> None:
        mine = self.ticked & self.chosen.keys()
        if not self.ticked:
            self._say('Tick some files first.', bad=True)
            return
        self.ticked = set()
        self._forget(mine, f'{count(len(mine), "file")} back to where the layout puts '
                           f'{"it" if len(mine) == 1 else "them"}.')

    def forget_gone(self) -> None:
        gone = set(self._plan.places_gone) if self._plan else set()
        self._forget(gone, f'{count(len(gone), "saved place")} forgotten.')

    def reset_all(self) -> None:
        n = len(self.chosen)
        self._forget(set(self.chosen), f'{count(n, "chosen place")} forgotten.')

    def tick_all(self) -> None:
        self.ticked = set(self._files)
        self._page()

    def untick_all(self) -> None:
        self.ticked = set()
        self._page()

    # ---------------------------------------------------------------- the table

    def _on_select(self, e) -> None:
        here = {row['id'] for row in self.table.rows}
        now = {row['id'] for row in e.selection}
        self.ticked = {k for k in self.ticked if self._numbers[k] not in here} | {self._keys[n] for n in here & now}
        self._sent = None  # the browser shows its ticks already, but they are not those sent last
        self._counts()

    def _on_request(self, e) -> None:
        asked = e.args
        sorting = asked.get('sortBy') if asked.get('sortBy') in ('name', 'size', 'dest') else None
        if (sorting, bool(asked.get('descending'))) != (self._view['sortBy'], self._view['descending']):
            self._view.update(sortBy=sorting, descending=bool(asked.get('descending')))
            self._sort()
        per_page = asked.get('rowsPerPage')
        self._view.update(page=int(asked.get('page') or 1), rowsPerPage=per_page if per_page in (25, 50, 100) else 25)
        self._sent = None
        self._page()

    def _draw(self) -> None:
        """Take the files from the plan, and show the page that is open. Only while the section is open: that is the
        part that takes time with thousands of files."""
        plan = self._plan
        if plan is None or not self.tools.visible:
            return
        repos = {(i.kind, i.repo, i.rev or 'main') for i in plan.items}
        ids = [repo for _kind, repo, _rev in repos]
        files: dict[places.Key, _File] = {}
        for i in plan.items:
            k = places.key(i.kind, i.repo, i.rev, i.path)
            if k in files:  # sent twice, once whole and once by a folder: two places, until one is chosen here
                files[k].dests.append(i.dest)
                continue
            name = i.path
            if len(repos) > 1:
                twice = f' ({hub.KIND_LABEL[i.kind].lower()}, {i.rev or "main"})' if ids.count(i.repo) > 1 else ''
                name = f'{i.repo}{twice}/{i.path}'
            files[k] = _File(name, i.size, [i.dest])
        same = files.keys() == set(self._order)
        self._files = files
        self.ticked &= files.keys()  # nothing that is not listed is ever put anywhere
        for k in files:
            if k not in self._numbers:
                self._numbers[k] = len(self._keys)
                self._keys.append(k)
        if not same:  # after a change of places the rows stay where they are, also when sorted by place
            self._sort()
        self._page()

    def _sort(self) -> None:
        by, files = self._view['sortBy'], self._files
        self._order = list(files)
        if by:
            value = {'name': lambda k: files[k].name.lower(), 'size': lambda k: files[k].size,
                     'dest': lambda k: files[k].dests[0].lower()}[by]
            self._order.sort(key=value, reverse=self._view['descending'])

    def _page(self) -> None:
        view = self._view
        last = max(1, -(-len(self._order) // view['rowsPerPage']))
        view['page'] = min(max(1, view['page']), last)
        start = (view['page'] - 1) * view['rowsPerPage']
        bad = {*self._plan.collisions(), *self._plan.in_the_way()} if self._plan else set()
        rows, ticked = [], []
        for k in self._order[start:start + view['rowsPerPage']]:
            f = self._files[k]
            row = {'id': self._numbers[k], 'name': f.name, 'size': f.size, 'dest': ' and '.join(f.dests),
                   'mine': k in self.chosen, 'bad': not bad.isdisjoint(f.dests)}
            rows.append(row)
            if k in self.ticked:
                ticked.append(row)
        pages = {**view, 'rowsNumber': len(self._order)}
        now = (rows, ticked, pages)
        if now != self._sent:  # what the page shows already is not sent again
            self._sent = now
            self.table.pagination = pages
            self.table.update_rows(rows)
            self.table.selected = list(ticked)
        self._counts()

    def _counts(self) -> None:
        n = len(self.ticked)
        self.ticks.set_text(f'{n:,} of {count(len(self._files), "file")} ticked')
        for b in (self.put_btn, self.typed_btn, self.none_btn, self.reset_btn):
            b.set_enabled(n > 0)
        self.all_btn.set_text(f'Tick all {len(self._files):,}')
        self.reset_all_btn.set_enabled(bool(self.chosen))
