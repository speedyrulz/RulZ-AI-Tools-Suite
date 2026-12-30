"""The search results on the file browser page (``browse_page``): the banner over the table, Stop, Close and Tick all.

The results take the place of the folder's rows in the page's own table, with whole paths as names. Everything that acts
on ticked files goes through ``ticked``: those that have a tick and pass the filter box. One that the box hides keeps
its tick, but nothing touches it."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable, Iterable

from nicegui import events, run, ui

from .. import hub
from ..search import Search, matcher
from .common import KeySelectTable, notify_error, replace_rows

RERUN_FILES = 20_000  # after a change a search of up to this many files (20 requests) simply runs again
REST = 5  # and not before this many times as long as the last look took has passed

# The table's filter while results are shown: it holds the numbers of the rows to show ("0-4,9"), worked out here. So
# page and app never differ on what is shown, and * and ? work as in the search. The numbers are not in the filter's
# text: they change with every change of the rows, and the table goes to its first page when that text changes.
_FILTER_JS = '''(rows) => {
    const shown = new Set();
    for (const part of 'NUMBERS'.split(',').filter((p) => p)) {
        const [first, last] = part.split('-').map(Number);
        for (let n = first; n <= (last ?? first); n++) shown.add(n);
    }
    return rows.filter((row) => shown.has(row.n));
}'''


def ranges(numbers: Iterable[int]) -> str:
    """Ascending numbers as "0-4,9"."""
    out: list[list[int]] = []
    for n in numbers:
        if out and out[-1][1] == n - 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ','.join(f'{a}-{b}' if b > a else f'{a}' for a, b in out)


def amount(sizes: list[int | None]) -> str:
    """How many files and how big, short enough for a button."""
    return f'{len(sizes):,} ({hub.human_size(sum(s or 0 for s in sizes))})'


def content(e: hub.Entry) -> tuple:
    """Equal for a file that was not changed."""
    return e.size, e.xet_hash, e.sha256, e.blob_id


def describe(found: Search, place: str) -> tuple[str, list[str]]:
    """What the banner says of an ended search: a title, and everything that is missing from the list."""
    shown, what = len(found.found), f'"{found.query}" in {place}'
    if found.matched > shown:
        title = f'Showing {"the first " if shown else ""}{shown:,} of {found.matched:,} matches for {what}'
    elif found.ended != 'all':  # never as if this were all there is
        title = f'{hub.plural(shown, "match", "matches")} so far for {what}' if shown else f'No match so far for {what}'
    else:
        title = f'{hub.plural(shown, "file")} {"matches" if shown == 1 else "match"} {what}' if shown else f'No file matches {what}'
    notes = []
    if found.ended == 'limit':
        notes.append(f'Stopped after {found.scanned:,} files, so there can be more matches. '
                     'Open a subfolder to search only that.')
    elif found.ended == 'stopped':
        notes.append(f'Stopped after {found.scanned:,} files, so there can be more matches.')
    elif found.ended == 'failed':
        notes.append(f'The search broke off after {found.scanned:,} files, so there can be more matches: '
                     f'{hub.friendly_error(found.error)}')
    if found.matched > shown:
        notes.append(f'The other {found.matched - shown:,} are not in the list, and nothing you do here touches them.')
    if found.unchecked:
        notes.append('Files were changed since this search, and the list could not be updated: some of these files may '
                     'have changed or be gone, and new ones are missing.')
    elif found.outdated:
        notes.append('Files were changed since this search. New ones are not in the list.')
    if found.hidden:
        notes.append(f'{hub.plural(found.hidden, "match", "matches")} in hidden files {"is" if found.hidden == 1 else "are"} '
                     'left out (see Settings).')
    return title, notes


COUNT_FROM = {'bucket': 50, 'repo': 501}  # deleting this many found files asks for their number


def count_box(count: int, is_bucket: bool) -> ui.input | None:
    """For the question before found files are deleted: a box to type their number in, when they are many."""
    if count < COUNT_FROM['bucket' if is_bucket else 'repo']:
        return None
    ui.label(f'Type {count} to confirm:').classes('text-sm')
    return ui.input().props('dense outlined autofocus').classes('w-full rulz-mono')


def is_count(text: str | None, count: int) -> bool:
    return re.sub(r'[\s.,]', '', text or '') == str(count)  # also "5,000", as the page writes it


class SearchView:
    """``state``: the page's own, with the folder that is open and the entries of the table's rows. ``to_row``: a row of
    an entry. ``dates``: shows the date columns the rows need. ``changed``: something the toolbar shows is different.
    ``open_folder``: leaves the results for a folder. ``on_top``: whether the page shows the table now."""

    def __init__(self, fs: hub.RemoteFS, state: dict, table: KeySelectTable, box: ui.input, banner: ui.element, *,
                 to_row: Callable[[hub.Entry], dict], hidden: Callable[[], bool], dates: Callable[[list[dict]], None],
                 changed: Callable[[], None], open_folder: Callable[[str], Awaitable[None]],
                 on_top: Callable[[], bool]) -> None:
        self.fs, self.state, self.table, self.box, self.banner = fs, state, table, box, banner
        self.to_row, self.hidden, self.dates = to_row, hidden, dates
        self.changed, self.open_folder, self.on_top = changed, open_folder, on_top
        self.found: Search | None = None  # its matches are the table's rows
        self.running: Search | None = None  # one the user started
        self._again: Search | None = None  # one that brings the results up to date
        self._ticket = 0  # moves when the user asks for something else: what is on its way then is dropped
        self._visible: set[int] | None = None  # the rows the filter box lets through; None: all
        self._changes = 0  # of the repo, by jobs of this app
        self._shown_at = 0  # how many of them the results on the screen can know of
        self._due = False  # a look after a change is waiting
        self._one = asyncio.Lock()
        self._rest_until = 0.0
        self._progress = self._tick_all = None
        self.client = ui.context.client
        banner.set_visibility(False)
        box.on('keydown.enter', lambda e: self.search(e.args),
               js_handler='(e) => { if (!e.repeat && !e.isComposing) emit(e.target.value) }')
        box.on('keydown.esc', self.close)
        self.client.on_disconnect(self._left)
        self.client.on_connect(lambda: self._pause(False))

    # ---------------------------------------------------------------- searching

    def place(self, folder: str) -> str:
        return folder or ('the whole bucket' if self.fs.is_bucket else 'the whole repo')

    async def search(self, text: str | None = None) -> None:
        """Search the open folder and everything below it for ``text``, or for what is in the box."""
        query = ' '.join(str((self.box.value if text is None else text) or '').split())
        if not query:
            ui.notify('Type what to look for first, e.g. lora or *.safetensors')
            return
        folder = self.state['folder']
        if self.running and (self.running.query, self.running.folder) == (query, folder):
            return
        await self._run(Search(self.fs, query, folder, self.hidden()))

    async def search_again(self) -> None:
        old = self.found
        if not old or self.running:  # its results come in a moment, and are newer than these
            return
        with self.table:  # not in the slot of the banner's own button, which goes when the banner is drawn again
            await self._run(Search(self.fs, old.query, old.folder, self.hidden()), keep=True)

    async def _run(self, new: Search, keep: bool = False) -> None:
        self._drop()
        ticket, self.running, changes = self._ticket, new, self._changes
        self._draw()
        await self._ended(new)
        if ticket != self._ticket or self.table.is_deleted:
            return
        if new.ended == 'failed' and not new.scanned:
            self.running = None
            self._draw()
            notify_error(new.error, prefix='Could not search: ')
        elif not await self._show(new, keep, changes):
            return
        if self._behind:  # (after a failure: the old results, whose own look this search has stopped)
            await self.after_change()

    @staticmethod
    async def _ended(search: Search) -> None:
        """Until the search has ended. Its thread can go on a little: after Stop it may still wait for the Hub."""
        thread = asyncio.ensure_future(run.io_bound(search.run))
        while not search.ended and not thread.done():
            await asyncio.wait({thread}, timeout=0.1)

    async def _show(self, new: Search, keep: bool, changes: int) -> bool:
        """``changes``: how many there had been when ``new`` was started."""
        ticket = self._ticket

        def make() -> list[dict]:
            return [{**self.to_row(e), 'name': e.path, 'n': n} for n, e in enumerate(new.found)]
        rows = await run.io_bound(make)
        if ticket != self._ticket or self.table.is_deleted:
            return False
        table, state = self.table, self.state
        before = {e.path: content(e) for e in self.found.found} if keep and self.found else {}
        if not keep and (dropped := len(table.selected)):  # Enter comes easily, as if it belonged to the filter
            ui.notify(f'These are new results: your {hub.plural(dropped, "tick")} {"was" if dropped == 1 else "were"} dropped', type='info')
        self.found, self.running, self._again, self._shown_at = new, None, None, changes
        state['listing'] = state.get('listing', 0) + 1  # a folder listing or dates still on their way are dropped
        state['entries'], state['entries_folder'] = {e.path: e for e in new.found}, None
        if (self.box.value or '').split() == new.query.split() and not keep:
            self.box.value = ''  # it was the query, and filters the results from now on
        table.row_filter = self._filter
        table.props[':selected-rows-label'] = '() => ""'  # Quasar's counts the hidden ticks too; see ``toolbar``
        table.props['no-data-label'] = 'Nothing found.'
        table.set_loading(False)
        self.dates(rows)
        replace_rows(table, rows, keep_selection=keep)
        # A tick was given to the file as it was then.
        table.selected = [r for r in table.selected if before.get(r['path']) == content(new.found[r['n']])]
        table._handle_filter_change(self.box.value or '')  # the numbers mean other rows now
        if not keep:
            table.pagination = {**table.pagination, 'page': 1}
        table.update()
        self._draw()
        return True

    def stop(self) -> None:
        if self.running:
            self.running.stop()

    async def _left(self) -> None:
        """The page lost its browser: gone for good, or back in a moment. Nobody knows until NiceGUI gives the page up
        (10 s, see main.py; ``leave`` then stops the search), so until then it only makes no more requests."""
        await asyncio.sleep(3)
        if not self.client.has_socket_connection:
            self._pause(True)

    def _pause(self, on: bool) -> None:
        for search in (self.running, self._again):
            if search:
                search.pause(on)

    # ---------------------------------------------------------------- leaving

    def _drop(self) -> None:
        self._ticket += 1
        for search in (self.running, self._again):
            if search:
                search.stop()
        self.running = self._again = None
        if self.found and not self.table.is_deleted:
            self.table.set_loading(False)

    def leave(self) -> None:
        """Before the page shows a folder, and when the tab is closed."""
        self._drop()
        if self.found and not self.table.is_deleted:
            table = self.table
            self.found = self._visible = table.row_filter = None
            for prop in (':filter-method', ':selected-rows-label'):
                table.props.pop(prop, None)
            table.props['no-data-label'] = 'This folder is empty.'
            # At once: the results' rows must not stand there while the page takes them for the folder's.
            self.state['entries'], self.state['entries_folder'] = {}, None
            table.update_rows([])
            table._handle_filter_change(self.box.value or '')
            table.pagination = {**table.pagination, 'page': 1}
            table.update()
            self.changed()
        self.found = None
        if not self.banner.is_deleted:
            self._draw()

    async def close(self) -> None:
        if self.found:
            with self.table:  # not in the slot of the banner's own button: ``leave`` deletes it
                await self.open_folder(self.state['folder'])  # (which calls leave)
        elif self.running:
            if (self.box.value or '').split() == self.running.query.split():
                self.box.value = ''  # it was the query: as a filter it would hide the folder's own rows
            self.leave()

    # ---------------------------------------------------------------- the repo changed

    def repo_changed(self) -> None:
        """A job changed the repo. The page asks for a refresh right after that."""
        self._changes += 1

    @property
    def _behind(self) -> bool:
        return self.found is not None and self._shown_at != self._changes

    async def takes_refresh(self) -> bool:
        """The page is to show what is there now. False when that is the folder's business."""
        if not self.found:
            return False
        if self._behind and not self.running:  # else its results come in a moment
            await self.after_change()
        return True

    def _show_behind(self) -> None:
        """The loading bar, during the wait for a look too: files that are gone are still in the list."""
        if self._behind and not self.running and not self.table.is_deleted:
            self.table.set_loading(True)

    async def after_change(self) -> None:
        """Bring the results on the screen up to date, once for all changes that come while one look waits or runs. A
        search of a huge repo is not run again: only the files in the list are looked at."""
        self._show_behind()
        if self._due:
            return
        self._due = True
        async with self._one:
            self._show_behind()  # (the look before this one took it away)
            await asyncio.sleep(max(0.0, self._rest_until - time.monotonic()))
            self._due = False
            old, ticket, start, changes = self.found, self._ticket, time.monotonic(), self._changes
            if not self._behind or self.running or self.table.is_deleted:
                return
            self.table.set_loading(True)
            try:
                new = await self._look(old)
            except Exception as e:  # noqa: BLE001  (the results stay; the banner says that they are old)
                hub.log.info('Search results not brought up to date: %s', e)
                new = None
            self._rest_until = time.monotonic() + REST * (time.monotonic() - start)
            if ticket != self._ticket or self.table.is_deleted:
                return
            self._again = None
            if new:
                await self._show(new, True, changes)
            else:
                old.outdated = old.unchecked = True
                self.table.set_loading(False)
                self._draw()

    async def _look(self, old: Search) -> Search | None:
        if old.ended != 'all' or old.scanned > RERUN_FILES:
            return await run.io_bound(old.looked_at_again)
        self._again = new = Search(old.fs, old.query, old.folder, old.show_hidden)
        await self._ended(new)
        return new if new.ended == 'all' or new.ended == 'limit' else None

    # ---------------------------------------------------------------- the filter box and the ticks

    def _filter(self, text: str | None) -> str:
        """The box's text as the table gets it, with a filter for the rows it lets through (see _FILTER_JS)."""
        text, self._visible, shown = (text or '').strip(), None, []
        if text:
            match = matcher(text)  # on the whole path, which is what the row shows
            shown = [n for n, e in enumerate(self.found.found) if match(e.path)]
            self._visible = set(shown)
        self.table.props[':filter-method'] = _FILTER_JS.replace('NUMBERS', ranges(shown))
        self.changed()
        return text

    def _shown(self) -> list[dict]:
        return [r for r in self.table.rows if self._visible is None or r['n'] in self._visible]

    def ticked(self) -> list[dict]:
        """The rows an action is for."""
        return list({r['path']: r for r in self.table.selected if self._visible is None
                     or r['n'] in self._visible}.values())

    def tick_all(self) -> None:
        """Tick every row the filter lets through, on all pages (the box in the table's head: this page only), or take
        these ticks away when they are all there."""
        shown, ticked = self._shown(), {r['path'] for r in self.ticked()}
        paths = {r['path'] for r in shown}
        with self.table.same_rows():
            others = [r for r in self.table.selected if r['path'] not in paths]
            self.table.selected = others + ([] if len(ticked) == len(shown) else shown)
        self.changed()

    def toolbar(self) -> str:
        """Sets the Tick all button. Returns the line under the table."""
        shown, ticked = self._shown(), self.ticked()
        if self._tick_all and not self._tick_all.is_deleted:
            self._tick_all.set_text(f'Untick all {len(shown):,}' if shown and len(ticked) == len(shown)
                                    else f'Tick all {len(shown):,}' if shown else 'Tick all')
            self._tick_all.set_enabled(bool(shown))
        text = f'{hub.plural(len(shown), "file")} found, {hub.human_size(sum(r["size"] or 0 for r in shown))}'
        if self._visible is not None:
            text = f'{len(shown):,} of {len(self.table.rows):,} pass the filter'
        if ticked:
            text += f'  |  {amount([r["size"] for r in ticked])} ticked'
        if away := len(self.table.selected) - len(ticked):
            text += (f'  |  {away:,} more ticked file{" is" if away == 1 else "s are"} hidden by the filter: '
                         f'nothing happens to {"it" if away == 1 else "them"}')
        return text

    # ---------------------------------------------------------------- the banner

    def _draw(self) -> None:
        self.banner.clear()
        self.banner.set_visibility(bool(self.running or self.found))
        self._tick_all = self._progress = None
        if not self.running and not self.found:
            return
        with self.banner:
            # Not while a box has the focus: the filter box has its own, and in others Esc means something else.
            ui.keyboard(self._key, ignore=['input', 'select', 'textarea'])
            if self.running:
                ui.spinner(size='sm')
                with ui.column().classes('gap-0 flex-1 min-w-[200px]'):
                    ui.label(f'Searching for "{self.running.query}" in {self.place(self.running.folder)}...') \
                        .classes('break-words w-full')
                    self._progress = ui.label(self._so_far()).classes('text-xs rulz-muted')
                ui.timer(0.5, self._show_progress)
                buttons = ui.row().classes('items-center gap-1 no-wrap')
                with buttons:
                    ui.button('Stop', icon='stop', on_click=self.stop).props('outline dense no-caps').classes('px-3')
            else:
                title, notes = describe(self.found, self.place(self.found.folder))
                ui.icon('manage_search', size='sm')
                with ui.column().classes('gap-0 flex-1 min-w-[200px]'):
                    ui.label(title).classes('font-medium break-words w-full').props('role=status')
                    for note in notes:
                        ui.label(note).classes('text-sm rz-warn break-words w-full')
                    if self.found.complete:
                        ui.label(f'{hub.plural(self.found.scanned, "file")} searched').classes('text-xs rulz-muted')
                buttons = ui.row().classes('items-center gap-1 no-wrap')
                with buttons:
                    if self.found.outdated:
                        ui.button('Search again', icon='refresh', on_click=self.search_again) \
                            .props('flat dense no-caps').classes('px-2')
                    self._tick_all = ui.button('Tick all', icon='done_all', on_click=self.tick_all) \
                        .props('outline dense no-caps').classes('px-3')
            with buttons:
                close = ui.button(icon='close', on_click=self.close).props('flat round dense')
                close.props['aria-label'] = 'Close the search'
                close.tooltip('Back to the folder (Esc)')
        self.changed()  # Tick all is a new button

    def _so_far(self) -> str:
        return f'{hub.plural(self.running.scanned, "file")}, {hub.plural(self.running.matched, "match", "matches")}' if self.running else ''

    def _show_progress(self) -> None:
        if self._progress and not self._progress.is_deleted:
            self._progress.set_text(self._so_far())

    async def _key(self, e: events.KeyEventArguments) -> None:
        if e.action.keydown and e.key.escape and self.on_top() and not any(
                isinstance(x, (ui.dialog, ui.menu)) and x.value for x in list(self.client.elements.values())):
            await self.close()  # an open dialog or menu closes first, and only that
