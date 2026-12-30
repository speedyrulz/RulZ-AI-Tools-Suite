"""Dialogs for picking local files/folders (on this computer) and remote folders (in a repo/bucket)."""

from __future__ import annotations

import asyncio
import os
from datetime import datetime
from pathlib import Path

from nicegui import run, ui

from .. import hub
from ..platform_utils import quick_locations, to_local_path
from .common import SIZE_FORMAT_JS, KeySelectTable, await_dialog, fmt_date, name_error, notify_error

_last_local_dir: Path | None = None


_WIN_HIDDEN = 0x2 | 0x4  # FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM
ROW_LIMIT = 5000  # a folder with more entries sends this many rows at a time (the Filter then works on the server)


class LatestOnly:
    """Tickets for async work: only the result of the newest start() counts, an older one that arrives late is dropped."""

    def __init__(self) -> None:
        self._n = 0

    def start(self) -> int:
        self._n += 1
        return self._n

    def is_current(self, ticket: int) -> bool:
        return ticket == self._n


def created_time(st: os.stat_result) -> float | None:
    """When a file was created, where the system keeps it: st_birthtime (Windows since Python 3.12, macOS), or
    st_ctime on older Windows Pythons (there it is the creation time). Linux / WSL: None (st_ctime is the last
    metadata change there, not the creation)."""
    birth = getattr(st, 'st_birthtime', None)
    if birth:
        return birth
    return st.st_ctime if os.name == 'nt' else None


def _scan(path: Path, folders_only: bool, show_hidden: bool) -> list[dict]:
    if not path.is_dir():  # here, in the worker thread: a slow or gone network drive must not stall the page
        raise NotADirectoryError(f'Not a folder: {path}')
    rows: list[dict] = []
    with os.scandir(path) as it:
        for entry in it:
            if not show_hidden and entry.name.startswith('.'):
                continue
            try:
                entry.path.encode('utf-8')  # an old non-UTF-8 name on Linux would stop the whole page update
                is_dir = entry.is_dir()
                if folders_only and not is_dir:
                    continue
                st = entry.stat()
                if not show_hidden and getattr(st, 'st_file_attributes', 0) & _WIN_HIDDEN:
                    continue
                # Only what the table draws (and 'enter' reads): every row of a big folder goes to the browser.
                row = {
                    'path': entry.path, 'name': entry.name, 'is_dir': is_dir,
                    'modified': fmt_date(datetime.fromtimestamp(st.st_mtime)),
                    'created': fmt_date(datetime.fromtimestamp(c)) if (c := created_time(st)) else '',
                }
                if not is_dir:
                    row['size'] = st.st_size
                rows.append(row)
            except (OSError, UnicodeEncodeError):
                continue
    rows.sort(key=lambda r: (not r['is_dir'], r['name'].lower()))
    return rows


async def pick_local(mode: str = 'any', title: str | None = None, start: str | Path | None = None) -> list[str] | None:
    """Browse this computer's file system.

    mode='any'    -> select any number of files and/or folders, returns their paths
    mode='folder' -> navigate to a folder and confirm it, returns [folder]
    """
    folders_only = mode == 'folder'
    title = title or ('Choose a folder' if folders_only else 'Choose files and folders')
    places = await run.io_bound(quick_locations)
    # os.path.exists, not Path.exists: that one raises for a folder on a drive that is gone (WSL)
    initial = Path(start) if start and await run.io_bound(os.path.exists, start) else (_last_local_dir or Path.home())
    initial = Path(os.path.abspath(initial))
    state: dict = {'cwd': initial, 'hidden': False, 'all': []}
    latest = LatestOnly()
    filtering = LatestOnly()

    with ui.dialog().props('maximized-mobile') as dialog, \
            ui.card().classes('rulz-card w-[980px] max-w-[96vw] h-[82vh] p-0 gap-0 column no-wrap'):
        with ui.row().classes('w-full items-center px-4 py-3 gap-2 no-wrap'):
            ui.icon('computer', size='sm', color='primary')
            ui.label(title).classes('text-lg font-semibold')
            ui.label('(this computer)').classes('text-sm rulz-muted')
            ui.space()
            ui.button(icon='close', on_click=lambda: dialog.submit(None)) \
                .props('flat round dense aria-label="Close"').tooltip('Close')
        ui.separator()
        # items-stretch: NiceGUI rows align children to the top, which let the file list grow to its
        # full content height (clipped, so nothing could scroll). Stretched, it stays the dialog's height.
        with ui.row().classes('w-full flex-1 no-wrap gap-0 overflow-hidden items-stretch min-h-0'):
            with ui.column().classes('w-48 p-2 gap-0 overflow-auto gt-xs'):
                ui.label('Places').classes('text-xs uppercase rulz-muted px-2 pt-1')
                for label, icon, p in places:
                    ui.button(label, icon=icon, on_click=lambda p=p: go(p)) \
                        .props('flat no-caps align=left dense').classes('w-full')
            ui.separator().props('vertical')
            with ui.column().classes('flex-1 p-3 gap-2 overflow-hidden column no-wrap min-h-0'):
                with ui.row().classes('w-full items-center no-wrap gap-1'):
                    ui.button(icon='arrow_upward', on_click=lambda: go(state['cwd'].parent)) \
                        .props('flat round dense aria-label="Parent folder"').tooltip('Parent folder')
                    path_input = ui.input().props('dense outlined').classes('flex-1 rulz-mono')
                    path_input.on('keydown.enter', lambda: go(Path(to_local_path(path_input.value or ''))))
                    ui.button(icon='refresh', on_click=lambda: go(state['cwd'])) \
                        .props('flat round dense aria-label="Refresh"').tooltip('Refresh')
                with ui.row().classes('w-full items-center gap-3'):
                    # debounce: a filter change sends the whole table (up to ROW_LIMIT rows), so not on every key
                    search = ui.input(placeholder='Filter...').props('dense outlined clearable debounce=250') \
                        .classes('w-60')
                    async def set_hidden(e) -> None:
                        state['hidden'] = e.value
                        await go(state['cwd'])
                    ui.checkbox('Show hidden', value=False, on_change=set_hidden).classes('text-sm')
                    if not folders_only:
                        ui.label('Tip: tick files and/or folders, then press Select.').classes('text-xs rulz-muted')
                    note = ui.label().classes('text-xs rulz-muted')
                    note.set_visibility(False)
                columns = [
                    {'name': 'name', 'label': 'Name', 'field': 'name', 'align': 'left', 'sortable': True},
                    {'name': 'size', 'label': 'Size', 'field': 'size', 'align': 'right', 'sortable': True,
                     ':format': SIZE_FORMAT_JS},
                    {'name': 'created', 'label': 'Created', 'field': 'created', 'align': 'left', 'sortable': True},
                    {'name': 'modified', 'label': 'Modified', 'field': 'modified', 'align': 'left', 'sortable': True},
                ]
                table = KeySelectTable(columns=columns, rows=[], row_key='path',
                                       selection=None if folders_only else 'multiple',
                                       pagination={'rowsPerPage': 0}) \
                    .props('flat dense virtual-scroll binary-state-sort') \
                    .classes('w-full flex-1 rulz-table rz-fill-table')
                table.bind_filter_from(search, 'value')
                # virtual-scroll puts a QVirtualScroll between this cell and the table, so $parent is not the
                # component that listens for 'enter'; walk up to the first one that does. Keep it a plain arrow
                # function: Vue evaluates "(() => ...)()" at every render as if it were the handler itself.
                table.add_slot('body-cell-name', r'''
                    <q-td :props="props">
                      <div class="row items-center no-wrap q-gutter-x-sm cursor-pointer rulz-name"
                           role="button" tabindex="0"
                           @keydown.enter="$event.currentTarget.click()" @keydown.space.prevent="$event.currentTarget.click()"
                           @click="() => { let p = $parent; while (p && !(p.$attrs && p.$attrs.onEnter)) p = p.$parent;
                                           if (p) p.$emit('enter', props.row); }">
                        <q-icon :name="props.row.is_dir ? 'folder' : 'insert_drive_file'" size="20px" :class="props.row.is_dir ? 'rz-ic-dir' : 'rz-ic-file'"/>
                        <span>{{ props.row.name }}</span>
                      </div>
                    </q-td>''')
                table.on('enter', lambda e: go(Path(e.args['path'])) if e.args['is_dir'] else toggle(e.args))
        ui.separator()
        with ui.row().classes('w-full items-center px-4 py-3 gap-2 no-wrap'):
            status = ui.label().classes('text-sm rulz-muted ellipsis flex-1 min-w-0 rulz-mono')
            ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat')
            if folders_only:
                select_btn = ui.button('Use this folder', icon='check', on_click=lambda: finish())
            else:
                select_btn = ui.button('Select', icon='check', on_click=lambda: finish())

    def toggle(row: dict) -> None:
        with table.same_rows():  # both changes of ``selected`` too: each asks for an update of its own
            if any(r['path'] == row['path'] for r in table.selected):
                table.selected[:] = [r for r in table.selected if r['path'] != row['path']]
            else:
                table.selected.append(row)
            table.update()
        update_status()

    def update_status() -> None:
        if folders_only:
            status.text = str(state['cwd'])
            return
        n = len(table.selected)
        size = sum(r.get('size') or 0 for r in table.selected if not r['is_dir'])
        dirs = sum(1 for r in table.selected if r['is_dir'])
        status.text = (f'{n} selected' + (f' ({hub.plural(dirs, "folder")})' if dirs else '') +
                       (f', {hub.human_size(size)} in files' if size else '')) if n else 'Nothing selected'
        select_btn.set_enabled(bool(n))

    table.on_select(lambda _: update_status())

    def visible_rows() -> list[dict]:
        """What the table gets: a small folder whole (the table filters it in the browser), a big one filtered here by
        name, cut to ROW_LIMIT, with a note saying so. Rows already ticked stay in, hidden by the browser's filter."""
        rows = state['all']
        if len(rows) <= ROW_LIMIT:
            note.set_visibility(False)
            return rows
        text = (search.value or '').strip().lower()
        # Like the table's own filter, which also matches the dates it shows, not only the name.
        hits = [r for r in rows if text in r['name'].lower() or text in (r.get('modified') or '').lower()
                or text in (r.get('created') or '').lower()] if text else rows
        # The cut follows the table's sort, so sorting by Size or Modified shows the biggest or newest of the whole
        # folder, not of the first ROW_LIMIT names. Unsorted: folders first, then by name (as _scan left them).
        pag = table.pagination if isinstance(table.pagination, dict) else {}
        if (field := pag.get('sortBy')) in ('name', 'size', 'created', 'modified'):
            def key(r: dict):
                v = r.get(field)
                return (v or -1) if field == 'size' else (v or '').lower() if field == 'name' else (v or '')
            hits = sorted(hits, key=key, reverse=bool(pag.get('descending')))
        shown = hits[:ROW_LIMIT]
        if len(hits) > ROW_LIMIT:
            note.text = (f'Showing {ROW_LIMIT:,} of {len(hits):,} {"matches" if text else "items"}: '
                         'type in Filter to narrow them')
        note.set_visibility(len(hits) > ROW_LIMIT)
        have = {r['path'] for r in shown}
        ticked = {r['path'] for r in table.selected} - have
        return shown + ([r for r in rows if r['path'] in ticked] if ticked else [])

    async def refilter(_=None, wait: float = 0.3) -> None:
        if len(state['all']) <= ROW_LIMIT:
            return  # a small folder: the table's own filter and sort do it
        ticket = filtering.start()
        await asyncio.sleep(wait)  # while typing
        if not filtering.is_current(ticket) or dialog.is_deleted:
            return
        keep = {r['path'] for r in table.selected}
        rows = visible_rows()
        table.update_rows(rows)
        table.selected[:] = [r for r in rows if r['path'] in keep]
        update_status()

    search.on_value_change(refilter)
    table.on_pagination_change(lambda _: refilter(wait=0))  # a sort click: cut the whole folder again in that order

    async def go(path: Path) -> None:
        global _last_local_dir
        ticket = latest.start()
        try:
            # A relative name opens below the open folder, and an empty box is the open folder itself: never the
            # app's own working folder. abspath: ".." is resolved, so the Up button goes to the real parent.
            path = Path(os.path.abspath(state['cwd'] / path.expanduser()))
            rows = await run.io_bound(_scan, path, folders_only, state['hidden'])
        except Exception as e:  # noqa: BLE001
            if latest.is_current(ticket) and not dialog.is_deleted:  # not an older folder's late error, not after close
                notify_error(e if isinstance(e, str) else str(e))
            return
        if not latest.is_current(ticket):  # a newer go() started while this folder was scanned: drop this result
            return
        if dialog.is_deleted:  # the picker was closed while the folder was scanned
            return
        state['cwd'] = path
        _last_local_dir = path
        path_input.value = str(path)
        cls = '' if any(r['created'] for r in rows) else 'hidden'  # Linux keeps no creation date
        table.columns[2]['classes'] = table.columns[2]['headerClasses'] = cls
        state['all'] = rows
        filtering.start()  # a filter waiting on the old folder's rows is dropped
        table.update_rows(visible_rows())
        update_status()

    def finish() -> None:
        if folders_only:
            dialog.submit([str(state['cwd'])])
        else:
            dialog.submit([r['path'] for r in table.selected]) if table.selected else None

    await go(state['cwd'])
    return await await_dialog(dialog)


async def pick_remote_folder(fs: hub.RemoteFS, start: str = '', title: str = 'Choose destination folder',
                             disabled: set[str] | None = None) -> str | None:
    """Navigate the folders of a repo/bucket and return the chosen folder path ('' = root)."""
    disabled = disabled or set()
    state = {'folder': start.strip('/'), 'virtual': set(), 'ticket': 0}

    with ui.dialog() as dialog, ui.card().classes('rulz-card w-[640px] max-w-[95vw] h-[70vh] p-0 gap-0 column no-wrap'):
        with ui.row().classes('w-full items-center px-4 py-3 gap-2'):
            ui.icon('drive_file_move', size='sm', color='primary')
            ui.label(title).classes('text-lg font-semibold')
            ui.space()
            ui.button(icon='close', on_click=lambda: dialog.submit(None)) \
                .props('flat round dense aria-label="Close"').tooltip('Close')
        ui.separator()
        crumbs = ui.row().classes('w-full items-center px-3 py-2 gap-0 rulz-crumb')
        listing = ui.column().classes('w-full flex-1 overflow-auto px-2 gap-0')
        ui.separator()
        with ui.row().classes('w-full items-center px-4 py-3 gap-2'):
            ui.button('New folder', icon='create_new_folder', on_click=lambda: new_folder()).props('flat no-caps')
            ui.space()
            ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat')
            choose = ui.button('Move here', icon='check', on_click=lambda: dialog.submit(state['folder']))

    async def new_folder() -> None:
        from .common import prompt
        name = await prompt('New folder', 'Folder name', validation=name_error)
        if name:
            path = hub.join(state['folder'], name)
            state['virtual'].add(path)
            await show(path)

    async def show(folder: str) -> None:
        if dialog.is_deleted:  # a late click or the first timer after the picker was closed
            return
        state['ticket'] += 1
        ticket = state['ticket']
        state['folder'] = folder
        choose.disable()
        crumbs.clear()
        with crumbs:
            ui.button(icon='home', on_click=lambda: show('')) \
                .props('flat dense round size=sm aria-label="Top folder"').tooltip('Top folder')
            acc = ''
            for part in [p for p in folder.split('/') if p]:
                acc = hub.join(acc, part)
                ui.label('/').classes('rulz-muted')
                ui.button(part, on_click=lambda a=acc: show(a)).props('flat dense no-caps size=sm')
        listing.clear()
        with listing:
            ui.spinner().classes('self-center my-6')
        try:
            folders = [] if folder in state['virtual'] else await run.io_bound(fs.list_folders, folder)
        except Exception as e:  # noqa: BLE001
            if ticket != state['ticket'] or dialog.is_deleted:
                return
            folders = []
            notify_error(e)
        if ticket != state['ticket'] or dialog.is_deleted:  # a newer show(), or the picker was closed meanwhile
            return
        folders += [v for v in state['virtual'] if hub.join(folder, v.rsplit('/', 1)[-1]) == v and v not in folders
                    and v != folder]
        listing.clear()
        with listing:
            if not folders:
                ui.label('No subfolders here.').classes('rulz-muted text-sm p-4')
            for f in sorted(folders):
                blocked = f in disabled or any(f.startswith(d + '/') for d in disabled)
                with ui.item(on_click=(lambda f=f: show(f)) if not blocked else None).classes('rounded'):
                    with ui.item_section().props('avatar'):
                        ui.icon('folder').classes('rz-ic-muted' if blocked else 'rz-ic-dir')
                    with ui.item_section():
                        ui.item_label(f.rsplit('/', 1)[-1]).classes('rulz-muted' if blocked else '')
        blocked_here = folder in disabled or any(folder.startswith(d + '/') for d in disabled)
        choose.set_enabled(not blocked_here)
        choose.set_text(f'Choose "{folder or "/ (root)"}"')

    await show(state['folder'])
    return await await_dialog(dialog)
