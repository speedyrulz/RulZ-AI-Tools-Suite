"""The "look inside" dialog of a .safetensors file: precision, parameters, training info and tensors, read from the
file's header (see ``safetensors_info``). Everything from the file is shown as plain text."""

from __future__ import annotations

import logging
import posixpath
import threading
from collections.abc import Awaitable, Callable

from nicegui import app, run, ui

from .. import config, hub, safetensors_info
from .common import delete_when_hidden, warning_row

SHOWN_TENSORS = 1000
SHOWN_DTYPES = 50
SHOWN_FIELDS = 200  # training info entries
SHORT_VALUE = 200
VIEW_VALUE = 200_000  # characters of one value the page shows: megabytes in an editor freeze the browser
SHOWN_PARTS = 100  # missing or unread parts named

log = logging.getLogger(__name__)

_running: set[threading.Event] = set()  # the reads of open dialogs


def _stop_all() -> None:
    for cancel in list(_running):
        cancel.set()


app.on_shutdown(_stop_all)  # else closing the app waits for the headers still on their way


def short_count(n: int) -> str:
    """1.37 B, 45.6 M: the way model sizes are usually named."""
    for limit, unit in ((10 ** 12, 'T'), (10 ** 9, 'B'), (10 ** 6, 'M'), (10 ** 3, 'K')):
        if n >= limit - limit // 2000:  # 999,999 is "1 M", not "1e+03 K"
            return f'{n / limit:.3g} {unit}'
    return str(n)


def _shape(shape: tuple[int, ...]) -> str:
    return safetensors_info.clip('[' + ', '.join(str(n) for n in shape) + ']', 120)


def _rows(tensors: list) -> list[dict]:
    return [{'id': i, 'name': safetensors_info.clip(t.name, 300), 'dtype': t.dtype, 'shape': _shape(t.shape),
             'size': hub.human_size(t.size)} for i, t in enumerate(tensors)]


def _column(name: str, label: str, align: str = 'right', style: str = '') -> dict:
    # Narrow padding: all columns have to fit a narrow window.
    return {'name': name, 'label': label, 'field': name, 'align': align,
            'style': f'padding-left: 4px; padding-right: 4px; {style}',
            'headerStyle': 'padding-left: 4px; padding-right: 4px'}


def show_tensors(fs: hub.RemoteFS, path: str, size: int | None, *,
                 release_with: Callable[[ui.dialog, Callable[[], None]], None],
                 download: Callable[[], Awaitable[None]] | None = None) -> None:
    """Open the dialog for a .safetensors file (or an index of parts). ``release_with`` empties it when it is closed
    or its tab is."""
    index = safetensors_info.is_index(path)
    cancel = threading.Event()
    _running.add(cancel)
    mode = 'whole' if index else 'file'
    done: dict[str, safetensors_info.Summary] = {}
    failed: dict[str, str] = {}
    loading: dict[str, dict] = {}  # mode -> its progress

    with ui.dialog() as dialog, \
            ui.card().classes('rulz-card w-[1100px] max-w-[96vw] h-[85vh] p-0 gap-0 column no-wrap'):
        with ui.row().classes('w-full items-center px-4 py-2 gap-2 no-wrap'):
            ui.icon('memory', color='primary')
            ui.label(path).classes('text-base font-medium rulz-mono ellipsis min-w-0').props['title'] = path
            ui.label(hub.human_size(size)).classes('text-xs rulz-muted whitespace-nowrap')
            ui.space()
            if download is not None:
                async def download_it() -> None:
                    dialog.close()
                    await download()
                button = ui.button(icon='download', on_click=download_it).props('flat round') \
                    .tooltip('Download to my download folder')
                button.props['aria-label'] = 'Download'
            button = ui.button(icon='close', on_click=dialog.close).props('flat round')
            button.props['aria-label'] = 'Close'
        toggle = None
        if not index and safetensors_info.is_part(path):
            with ui.row().classes('w-full items-center px-4 pb-2 gap-3'):
                toggle = ui.toggle({'file': 'This file', 'whole': 'Whole model'}, value=mode) \
                    .props('no-caps dense unelevated').classes('px-1')
                ui.label('This file is one part of a model.').classes('text-xs rulz-muted')
        ui.separator()
        with ui.element('div').classes('w-full flex-1 overflow-auto p-4'):
            body = ui.column().classes('w-full gap-3')

    def progress_text(progress: dict) -> str:
        if progress.get('total'):
            return f'Reading part headers: {progress["done"]} of {progress["total"]}'
        return 'Reading the header...'

    def render() -> None:
        body.clear()
        with body:
            if mode in done:
                _draw(done[mode], mode == 'whole')
            elif mode in failed:
                warning_row(failed[mode])
            else:
                with ui.row().classes('items-center gap-2 no-wrap'):
                    ui.spinner(size='md')
                    note = ui.label(progress_text(loading.get(mode, {})))
                    ui.timer(0.4, lambda: note.set_text(progress_text(loading.get(mode, {}))))

    async def load(wanted: str) -> None:
        if wanted in done or wanted in loading:
            return
        failed.pop(wanted, None)
        progress = loading[wanted] = {}
        render()
        read = safetensors_info.read_model if wanted == 'whole' else safetensors_info.read_file
        try:
            result = await run.io_bound(read, fs, path, cancel, progress)
        except safetensors_info.Cancelled:
            return
        except Exception as e:  # noqa: BLE001
            log.info('No header of %s: %s', path, e)
            failed[wanted] = hub.friendly_error(e)
            result = None
        finally:
            loading.pop(wanted, None)
        if cancel.is_set() or dialog.is_deleted:
            return
        if result is not None:
            done[wanted] = result
        if mode == wanted:
            render()

    async def switch(e) -> None:
        nonlocal mode
        mode = e.value
        render()
        await load(mode)

    def release() -> None:
        cancel.set()
        _running.discard(cancel)
        done.clear()
        if not body.is_deleted:
            body.clear()  # tables hold a thousand rows

    if toggle is not None:
        toggle.on_value_change(switch)
    # At once, not when the closing animation is over: no more requests for a dialog nobody sees.
    dialog.on_value_change(lambda e: None if e.value else cancel.set())
    release_with(dialog, release)
    dialog.open()
    render()
    with dialog:
        ui.timer(0.01, lambda: load(mode), once=True)


def _title(text: str) -> None:
    ui.label(text).classes('rz-title mt-2')


def _stat(label: str, value: str, sub: str = '') -> None:
    with ui.column().classes('rz-box px-3 py-2 gap-0'):
        ui.label(label).classes('text-xs rulz-muted')
        ui.label(value).classes('text-lg font-semibold')
        if sub:
            ui.label(sub).classes('text-xs rulz-muted')


def _draw(s: safetensors_info.Summary, whole: bool) -> None:
    if whole:
        _draw_parts(s)
    if s.short_files:
        warning_row('The tensors need more room than the file has: it is probably cut short or damaged.')
    part = '' if s.complete else ' (parts read only)' if s.parts_read < s.parts else ' (not complete)'
    with ui.row().classes('w-full gap-2 items-stretch'):
        _stat('Parameters' + part, short_count(s.params), f'{s.params:,}')
        _stat('Tensors' + part, f'{len(s.tensors):,}')
        _stat('Tensor data' + part, hub.human_size(s.size))
        if whole:
            _stat('Parts read', f'{s.parts_read} of {s.parts}')

    _title('Precision')
    if not s.dtypes:
        ui.label('No tensors.').classes('text-sm rulz-muted')
    else:
        rows = [{'id': i, 'dtype': d, 'params': f'{params:,}',
                 'share': f'{100 * params / s.params:.1f}%' if s.params else '',
                 'size': hub.human_size(size), 'tensors': f'{count:,}'}
                for i, (d, params, size, count) in enumerate(s.dtypes[:SHOWN_DTYPES])]
        columns = [_column('dtype', 'Type', 'left'), _column('params', 'Parameters'),
                   _column('share', 'Share'), _column('size', 'Size'), _column('tensors', 'Tensors')]
        ui.table(columns=columns, rows=rows, row_key='id').props('flat bordered dense hide-bottom '
                                                                 ':pagination="{rowsPerPage: 0}"').classes('w-full')
        if len(s.dtypes) > SHOWN_DTYPES:
            ui.label(f'... and {len(s.dtypes) - SHOWN_DTYPES:,} more types').classes('text-sm rulz-muted')

    _title('Training info')
    _draw_metadata(s.metadata, s.more_fields)

    _title('Tensors')
    _draw_tensors(s)


def _part_name(path: str) -> str:
    return safetensors_info.clip(posixpath.basename(path), 200)


def _draw_parts(s: safetensors_info.Summary) -> None:
    if s.note:
        ui.label(s.note).classes('text-sm rulz-muted')
    if s.parts_read < s.parts:
        warning_row(f'Not the whole model: only {s.parts_read} of {s.parts} parts could be read, so the totals below '
                    'leave the others out.')
    if s.odd_count:
        warning_row(f'{s.odd_count} The totals below may leave some out.')
    if s.absent:
        names = [safetensors_info.clip(n, 200) for n in s.absent[:SHOWN_PARTS]]
        more = len(s.absent) - len(names)
        warning_row((f'{hub.plural(len(s.absent), "tensor")} of the index {"is" if len(s.absent) == 1 else "are"} in none of the '
                     'parts, so the totals below may be too '
                     'low:', names + ([f'... and {more:,} more'] if more else [])))
    if s.missing:
        names = [_part_name(p) for p in s.missing[:SHOWN_PARTS]]
        more = len(s.missing) - len(names)
        warning_row((f'{hub.plural(len(s.missing), "part")} missing:', names + ([f'... and {more} more'] if more else [])))
    if s.unread:
        names = [f'{_part_name(p)}: {why}' for p, why in s.unread[:SHOWN_PARTS]]
        more = len(s.unread) - len(names)
        warning_row((f'{hub.plural(len(s.unread), "part")} could not be read:', names + ([f'... and {more} more'] if more else [])))


def _draw_metadata(metadata: dict[str, str], more: bool = False) -> None:
    if not metadata:
        ui.label('The file carries no training info.').classes('text-sm rulz-muted')
        return
    with ui.column().classes('w-full gap-0 rz-box p-2'):
        for i, (key, value) in enumerate(metadata.items()):
            if i == SHOWN_FIELDS:
                ui.label(f'... and {"more than " if more else ""}{len(metadata) - SHOWN_FIELDS:,} more entries').classes('text-sm rulz-muted')
                break
            name = safetensors_info.clip(key, 100)
            long = len(value) > SHORT_VALUE
            with ui.row().classes('w-full items-start gap-2 no-wrap py-1'):
                with ui.column().classes('gap-0 flex-1 min-w-0'):
                    ui.label(name).classes('text-xs rulz-muted rulz-mono break-all')
                    ui.label(value[:SHORT_VALUE] + (f'... ({len(value):,} characters)' if long else '')) \
                        .classes('text-sm rulz-mono break-all whitespace-pre-wrap')
                if long or value[:1] in ('{', '['):
                    button = ui.button('Show', on_click=lambda k=key, v=value: _show_value(k, v)) \
                        .props('flat dense no-caps size=sm')
                    button.props['aria-label'] = f'Show {name}'
                button = ui.button(icon='content_copy', on_click=lambda v=value: _copy(v)) \
                    .props('flat round dense size=sm')
                button.props['aria-label'] = f'Copy {name}'


def _copy(value: str) -> None:
    ui.clipboard.write(value)
    ui.notify('Copied')


async def _show_value(key: str, value: str) -> None:
    with ui.dialog() as dialog, \
            ui.card().classes('rulz-card w-[900px] max-w-[94vw] h-[75vh] p-3 gap-2 column no-wrap'):
        ui.label(safetensors_info.clip(key, 200)).classes('text-base font-medium rulz-mono break-all')
        if len(value) > VIEW_VALUE:
            ui.label(f'Showing the start of {len(value):,} characters. Copy takes all of it.') \
                .classes('text-sm rulz-muted')
        body = ui.column().classes('w-full flex-1 overflow-auto p-0 gap-0')
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Copy', icon='content_copy', on_click=lambda: _copy(value)).props('flat no-caps')
            ui.button('Close', on_click=dialog.close).props('flat no-caps')
    delete_when_hidden(dialog)
    dialog.open()
    shown, is_json = await run.io_bound(safetensors_info.readable, value, VIEW_VALUE)
    if dialog.is_deleted:
        return
    with body:
        editor = ui.codemirror(shown, language='JSON' if is_json else None,
                               theme='githubDark' if config.get().dark_mode != 'light' else 'githubLight',
                               line_wrapping=True).classes('w-full h-full').style('min-height: 100%')
        editor.disable()


def _draw_tensors(s: safetensors_info.Summary) -> None:
    find = ui.input(placeholder='Search tensors (name or type)').props('outlined dense clearable debounce=300') \
        .classes('w-full')
    with find.add_slot('prepend'):
        ui.icon('search')
    note = ui.label().classes('text-sm rulz-muted')
    # Long names break anywhere and shapes at their commas, or a narrow window scrolls the other columns away.
    columns = [_column('name', 'Name', 'left', 'white-space: normal; word-break: break-all; min-width: 150px'),
               _column('dtype', 'Type', 'left'), _column('shape', 'Shape', 'left', 'white-space: normal'),
               _column('size', 'Size')]
    table = ui.table(columns=columns, rows=[], row_key='id',
                     pagination={'rowsPerPage': 100}) \
        .props('flat bordered dense :rows-per-page-options="[50,100,250,0]" no-data-label="No tensor matches."') \
        .classes('w-full rulz-mono')
    ticket = [0]

    def show(count: int, found: list, searched: bool) -> None:
        total = hub.plural(count, 'tensor') + ((' matches' if count == 1 else ' match') if searched else '')
        note.set_text(f'Showing the first {len(found):,} of {total}. Search to narrow the list.'
                      if count > len(found) else total)
        table.update_rows(_rows(found))

    async def search(e) -> None:
        ticket[0] += 1
        mine = ticket[0]
        text = e.value or ''
        result = await run.io_bound(safetensors_info.search, s.tensors, text, SHOWN_TENSORS)
        if mine == ticket[0] and result is not None and not table.is_deleted:
            table.pagination = {**table.pagination, 'page': 1}
            show(*result, bool(text.strip()))

    find.on_value_change(search)
    show(len(s.tensors), s.tensors[:SHOWN_TENSORS], False)
