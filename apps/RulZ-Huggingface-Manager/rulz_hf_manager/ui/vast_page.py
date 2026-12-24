"""vast.ai page: attach an instance, collect models, send them straight from Hugging Face to the instance.

Also holds the "Send to vast.ai" dialog that My Hub and the file browser open.
"""

from __future__ import annotations

import asyncio
import posixpath
import threading
import time
from collections import deque
from datetime import datetime, timezone

from nicegui import run, ui

from .. import config, hub, vast
from ..jobs import Job
from ..remote_agent import COMFY_DIRS
from .common import (OnceGuard, await_dialog, browse_url, confirm, delete_when_hidden, fmt_date, fmt_duration, frame,
                     log, masked_hint, notify_error, notify_ok, on_switch_busy, prompt, run_job, save_settings)

# What the user collected to send together (lives as long as the app runs).
BASKET: list[vast.Source] = []
# Command prompt history and each instance's current folder (as long as the app runs).
SHELL: dict = {'history': [], 'cwd': {}}

STATE_LOOK = {
    'queued': ('schedule', 'grey'), 'starting': ('hourglass_top', 'grey'), 'installing': ('build', 'warning'),
    'running': ('downloading', 'primary'), 'done': ('check_circle', 'positive'), 'error': ('error', 'negative'),
    'cancelled': ('block', 'grey'), 'stopped': ('pause_circle', 'warning'),
}


async def look_up_pasted(lines: list[str]) -> tuple[list, list[str]]:
    """Look each pasted line up on the Hub, all at once (one round trip each, not one after the other). Returns the
    sources found and the ``"line: error"`` texts of the lines that failed, both in the order of ``lines``."""
    slots = asyncio.Semaphore(8)  # a huge paste must not fill NiceGUI's shared worker pool for everyone else

    async def look_up(line: str):
        async with slots:
            return await run.io_bound(vast.source_from_text, line)
    results = await asyncio.gather(*(look_up(line) for line in lines), return_exceptions=True)
    added, bad = [], []
    for line, result in zip(lines, results):
        if isinstance(result, Exception):
            bad.append(f'{line}: {result}')
        elif isinstance(result, BaseException):
            raise result
        else:
            added.append(result)
    return added, bad


async def gather_in(element: ui.element, *coros) -> list:
    """asyncio.gather for UI code: each coroutine runs in a task of its own, which starts without the page's
    context, so enter ``element`` in each (otherwise ui.notify and friends fail with "slot stack is empty")."""
    async def inside(coro):
        with element:
            return await coro
    return await asyncio.gather(*(inside(c) for c in coros))


ACTIVE_STATES = {'running', 'installing', 'starting', 'queued'}
FOLLOWED_LIST_SECONDS = 30.0  # how old the transfer list may get while a Follow reports every running transfer


def transfer_shape(st: dict) -> tuple:
    """Everything that decides which elements a transfer's card has. Progress, counts and the like are not in it:
    they change every refresh and are updated in place (``TransferCards.show``)."""
    s = st.get('state') or '?'
    total = st.get('bytes_total') or 0
    # token_was_sent too: a card's Retry keeps the ``st`` it was built with, so a new run that changed only whether the
    # token went (cancelled, then cancelled again) must rebuild it.
    return (st.get('id'), s, st.get('title'), bool(total and s != 'done'),
            bool(s == 'installing' and st.get('message')), st.get('error') or '',
            tuple((f['file'], f['error']) for f in (st.get('failed') or [])[:3]), vast.offers_token_retry(st),
            vast.token_was_sent(st))


LIVE_FIELDS = ('bytes_done', 'partial', 'files_done', 'speed', 'skipped', 'skipped_by_size', 'replaced')


def _done_bytes(st: dict) -> int:
    return (st.get('bytes_done') or 0) + (st.get('partial') or 0)


def with_live(jobs: list[dict], conn: vast.Conn | None) -> list[dict]:
    """The transfer list with the progress a running Follow received since (``vast.watched_status``: every 2 s over
    one ssh connection, while the list itself is read every 5 s with a new ssh call each time). Only the progress
    numbers, only for the same run (``spawned``: set anew by start and by each Retry, kept by the runner; missing on
    either side means no overlay), only while both say the same state, and never backwards."""
    out = []
    for st in jobs:
        live = vast.watched_status(conn, st.get('id') or '')
        if live and live.get('spawned') and live.get('spawned') == st.get('spawned') \
                and live.get('state') == st.get('state') and _done_bytes(live) >= _done_bytes(st) \
                and (live.get('files_done') or 0) >= (st.get('files_done') or 0):
            st = {**st, **{k: live[k] for k in LIVE_FIELDS if k in live}}
        out.append(st)
    return out


def all_followed(jobs: list[dict], conn: vast.Conn | None) -> bool:
    """Whether a running Follow reports everything the page would learn about the running ``jobs`` by reading the list
    again: the same run, in the same state, with the same failed files (which ``with_live`` does not overlay)."""
    for st in jobs:
        if st.get('state') in ACTIVE_STATES:
            live = vast.watched_status(conn, st.get('id') or '')
            if not live or not live.get('spawned') or live.get('spawned') != st.get('spawned') \
                    or live.get('state') != st.get('state') or (live.get('failed') or []) != (st.get('failed') or []):
                return False
    return True


def transfer_progress(st: dict) -> float:
    total = st.get('bytes_total') or 0
    return min(1.0, _done_bytes(st) / total) if total else 0.0


def transfer_line(st: dict) -> str:
    s = st.get('state') or '?'
    total = st.get('bytes_total') or 0
    done = _done_bytes(st)
    bits = [f'{st.get("files_done", 0)}/{st.get("files_total", 0)} files',
            f'{hub.human_size(done)} of {hub.human_size(total)}' if total else '']
    if s == 'running' and (st.get('speed') or 0) > 1024:
        bits.append(f'{hub.human_size(st["speed"])}/s')
    if st.get('skipped'):
        bits.append(f'{st["skipped"]} already there')
    if st.get('replaced'):
        bits.append(f'{st["replaced"]} replaced')
    if st.get('started') and st.get('finished'):
        bits.append(fmt_duration(st['finished'] - st['started']))
    return ' | '.join(b for b in bits if b) + f'  ->  {st.get("dest")}'


class TransferCards:
    """The transfer cards of the vast.ai page. ``show`` is called every few seconds while a transfer runs: it rebuilds
    the cards only when a transfer appeared, went away or changed state (a rebuild every time would replace a
    Cancel or Follow button under the pointer); otherwise it updates the bars and texts in place."""

    def __init__(self, box: ui.element, follow, cancel, retry, forget) -> None:
        self.box, self.actions = box, (follow, cancel, retry, forget)
        self.shape: tuple | None = None
        self.refs: dict = {}

    def reset(self) -> None:
        self.shape = None
        self.refs = {}

    def show(self, jobs: list[dict]) -> bool:
        """Show the transfers; True when the cards were rebuilt."""
        shape = tuple(transfer_shape(st) for st in jobs)
        if shape == self.shape:
            for st in jobs:
                ref = self.refs.get(st.get('id'), {})
                if ref.get('bar') is not None:
                    ref['bar'].set_value(transfer_progress(st))
                ref['line'].set_text(transfer_line(st))
                if ref.get('msg') is not None:
                    ref['msg'].set_text(st.get('message') or '')
            return False
        self.shape, self.refs = shape, {}
        self.box.clear()
        with self.box:
            for st in jobs:
                self._card(st)
        return True

    def _card(self, st: dict) -> None:
        follow, cancel, retry, forget = self.actions
        s = st.get('state') or '?'
        icon, color = STATE_LOOK.get(s, ('help', 'grey'))
        total = st.get('bytes_total') or 0
        ref = self.refs[st.get('id')] = {}
        with ui.column().classes('w-full gap-1 rz-box p-3'):
            with ui.row().classes('w-full items-center gap-2 no-wrap'):
                if s in ACTIVE_STATES:
                    ui.spinner(size='sm', color='primary')
                else:
                    ui.icon(icon, color=color)
                ui.label(st.get('title') or st.get('id')).classes('font-medium ellipsis flex-1')
                ui.label(s).classes('text-xs uppercase rulz-muted')
                if s in ACTIVE_STATES:
                    ui.button('Follow', icon='visibility', on_click=lambda: follow(
                        st['id'], f'To vast.ai: {st.get("title") or st["id"]}')).props('flat dense no-caps size=sm') \
                        .tooltip('Show its progress in the Activity panel')
                    ui.button('Cancel', icon='block', on_click=lambda: cancel(st)) \
                        .props('flat dense no-caps size=sm color=negative')
                else:
                    if s in {'error', 'stopped', 'cancelled'}:
                        ui.button('Retry', icon='replay', on_click=lambda: retry(st)) \
                            .props('flat dense no-caps size=sm').tooltip('Resume: files already there are skipped')
                    if vast.offers_token_retry(st):
                        ui.button('Retry with token', icon='key', on_click=lambda: retry(st, with_token=True)) \
                            .props('flat dense no-caps size=sm') \
                            .tooltip('This transfer ran without your Hugging Face token. Resume it with the token, '
                                     'for a private or gated repo.')
                    ui.button(icon='delete_outline', on_click=lambda: forget(st)) \
                        .props('flat round dense size=sm').tooltip('Remove from this list (files stay)')
            if total and s not in {'done'}:
                ref['bar'] = ui.linear_progress(value=transfer_progress(st), show_value=False) \
                    .props('rounded size=6px')
            ref['line'] = ui.label(transfer_line(st)).classes('text-xs rulz-muted rulz-mono ellipsis')
            if s == 'installing' and st.get('message'):
                ref['msg'] = ui.label(st['message']).classes('text-xs rulz-muted')
            if st.get('error'):
                ui.label(st['error']).classes('text-xs rz-err whitespace-pre-line')
            for f in (st.get('failed') or [])[:3]:
                ui.label(f'{f["file"]}: {f["error"]}').classes('text-xs rz-err rulz-mono ellipsis')


def add_to_basket(sources: list[vast.Source]) -> None:
    added = 0
    for s in sources:
        if s not in BASKET:
            BASKET.append(s)
            added += 1
    ui.notify(f'Added {added} to the vast.ai transfer list ({len(BASKET)} in it)' if added
              else 'Already in the vast.ai transfer list', type='positive' if added else 'info')


def remove_from_basket(source: vast.Source) -> None:
    # A different tab may already have removed this exact item.
    for i, item in enumerate(BASKET):
        if item is source:
            del BASKET[i]
            break


def remove_sent(sent: list[vast.Source]) -> None:
    """After a Send from the transfer list: take out the items that were sent, and only those (items added meanwhile,
    in this tab or another, stay)."""
    for s in sent:
        remove_from_basket(s)


NO_TOKEN_FOR_RETRY = 'No Hugging Face token is configured: add one in Settings, then Retry with token.'


def cache_hub_dir(folder: str | None, info: dict | None) -> str:
    """Where the Hugging Face cache layout puts repos for the folder in the Send dialog: the folder itself when it is
    already named hub, else its hub subfolder (as remote_agent's Runner.cache_dir does). With no folder typed yet, the
    instance's own HF_HOME."""
    base = posixpath.normpath((folder or '').strip() or (((info or {}).get('hf_home') or ['HF_HOME'])[0]))
    return base if posixpath.basename(base) == 'hub' else posixpath.join(base, 'hub')  # normpath, as the instance


def retry_token_problem(with_token: bool | None) -> str:
    """Why a card's Retry cannot go ahead ('' when it can). Retry with token needs a token to send: without one it
    would quietly retry without it, and fail the same way."""
    return NO_TOKEN_FOR_RETRY if with_token is True and not vast.hf_token() else ''


def attached_elsewhere(shown: vast.Conn | None, now: vast.Conn | None) -> bool:
    """Whether the instance attached now (``now``) is no longer the one the page shows (``shown``): another tab
    attached a different one, or detached it."""
    return not ((shown is None and now is None) or vast.same_instance(shown, now))


def switched_note(shown: vast.Conn | None, now: vast.Conn | None, nothing: str) -> str:
    """Why an action of the page was not done ('' when it may go ahead): it was shown for ``shown``, and another tab
    attached a different instance or detached it meanwhile. ``nothing`` says what did not happen."""
    if not attached_elsewhere(shown, now):
        return ''
    if now is None:
        return f'The instance was detached in another tab: {nothing}. Reload the page.'
    if shown is None:
        return f'{now.title} was attached in another tab: {nothing}. Reload the page.'
    return f'The attached instance changed to {now.title} in another tab: {nothing}. Reload the page.'


def shell_refusal(shown: vast.Conn | None, now: vast.Conn | None) -> str:
    """The line the command prompt shows instead of running a command ('' when it may run). The prompt was shown for
    ``shown``; ``now`` is what is attached at Enter. A command typed for one instance must not run on another."""
    note = switched_note(shown, now, 'nothing was run')
    return f'[{note}]' if note else ''


def transfers_elsewhere(shown: vast.Conn | None, now: vast.Conn | None) -> str:
    """The line the transfer list shows instead of switching to another tab's instance ('' when it stays)."""
    if not attached_elsewhere(shown, now):
        return ''
    if now is None:
        return 'The instance was detached in another tab: reload the page.'
    return f'Another tab attached {now.title}: reload the page to see its transfers.'


async def instance_info(conn: vast.Conn | None = None) -> dict | None:
    """An instance's info (folders worth a click, disk...), read now: ``conn``'s (a dialog's own), else the attached
    one's."""
    conn = conn or vast.attached()
    if not conn:
        return None
    return await run.io_bound(lambda: vast.Remote(conn).call('info', timeout=60))


# --------------------------------------------------------------------------------------------------
# Remote folder picker
# --------------------------------------------------------------------------------------------------

def push_lines(log: ui.log, text: str) -> None:
    """``log.push``, but the lines it drops at the top go in one step: one by one, 3,000 of them held every tab up for a
    quarter of a second (a search through all children for each)."""
    lines = log.default_slot.children
    drop = min(len(lines), len(lines) + len(text.splitlines()) - (log.max_lines or 0)) if log.max_lines else 0
    if drop > 1:
        log.client.remove_elements(lines[:drop])
        del lines[:drop]
        log.update()
    log.push(text)


class ShellOutput:
    """What a running command printed since the page last looked: the reader thread puts, the page takes. Only the last
    ``limit`` lines are kept, which is all the log shows: a command that prints faster than the page draws (``yes``)
    filled the memory, and the page never got to the end of it."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._lock = threading.Lock()
        self._clear()

    def _clear(self) -> None:
        self._lines: deque[str] = deque(maxlen=self._limit)
        self._progress: str | None = None
        self._finished = False

    def put(self, kind: str, text: str) -> None:
        with self._lock:
            if kind == 'line':
                self._lines.append(text)
                self._progress = ''
            elif kind == 'cr':
                self._progress = text
            elif kind == 'done':
                self._finished = True

    def take(self) -> tuple[list[str], str | None, bool]:
        """(new lines, the progress line or None when it did not change, whether the command ended)."""
        with self._lock:
            out = list(self._lines), self._progress, self._finished
            if out != ([], None, False):
                self._clear()
        return out


def _stamp(ts: float | None) -> str:
    """A modification time from the instance (seconds since 1970), shown in this computer's time zone."""
    return fmt_date(datetime.fromtimestamp(ts, timezone.utc)) if ts else ''


async def pick_vast_folder(start: str = '/workspace', title: str = 'Choose a folder on the instance',
                           conn: vast.Conn | None = None) -> str | None:
    """Browse ``conn``'s folders (the caller's own instance; the attached one when not given, read once here)."""
    conn = conn or vast.attached()
    if not conn:
        notify_error('No vast.ai instance attached. Attach one on the vast.ai page first.')
        return None
    state = {'path': start or '/workspace', 'hidden': False, 'ticket': 0}

    with ui.dialog() as dialog, ui.card().classes('rulz-card w-[680px] max-w-[95vw] h-[75vh] p-0 gap-0 column no-wrap'):
        with ui.row().classes('w-full items-center px-4 py-3 gap-2 no-wrap'):
            ui.icon('dns', size='sm', color='primary')
            ui.label(title).classes('text-lg font-semibold')
            ui.space()
            ui.button(icon='close', on_click=lambda: dialog.submit(None)).props('flat round dense')
        ui.separator()
        with ui.row().classes('w-full items-center px-3 py-2 gap-1 no-wrap'):
            up_btn = ui.button(icon='arrow_upward', on_click=lambda: go(posixpath.dirname(state['path']) or '/')) \
                .props('flat round dense').tooltip('Up one folder')
            path_input = ui.input(value=state['path']).props('dense outlined').classes('flex-1 rulz-mono')
            path_input.on('keydown.enter', lambda: go(path_input.value or '/'))
            ui.checkbox('Hidden', on_change=lambda e: on_hidden(e)) \
                .props('dense')
        listing = ui.column().classes('w-full flex-1 overflow-auto px-2 gap-0')
        ui.separator()
        with ui.row().classes('w-full items-center px-4 py-3 gap-2'):
            ui.button('New folder', icon='create_new_folder', on_click=lambda: new_folder()).props('flat no-caps')
            free = ui.label().classes('text-xs rulz-muted')
            ui.space()
            ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat')
            choose = ui.button('Choose', icon='check', on_click=lambda: dialog.submit(state['path']))

    async def on_hidden(e) -> None:
        state['hidden'] = e.value
        await go(state['path'])

    async def new_folder() -> None:
        name = await prompt('New folder', 'Folder name',
                            hint='Created when the first file arrives.',
                            validation=lambda v: None if v and '/' not in v and v not in {'.', '..'}
                            else 'One folder name, without "/".')
        if name and not dialog.is_deleted:  # the picker may have been closed while the name was asked
            await go(posixpath.join(state['path'], name))

    async def go(path: str) -> None:
        if dialog.is_deleted:  # a late click, hidden toggle or the first timer after the picker was closed
            return
        state['ticket'] += 1
        ticket = state['ticket']
        choose.disable()
        path = path.strip() or '/'
        listing.clear()
        with listing:
            ui.spinner().classes('self-center my-6')
        try:
            r = await run.io_bound(lambda: vast.Remote(conn).call('ls', timeout=45, path=path, hidden=state['hidden']))
        except Exception as e:  # noqa: BLE001
            if ticket == state['ticket'] and not dialog.is_deleted:
                listing.clear()
                path_input.value = state['path']  # Choose still means the last folder that did open
                choose.enable()
                notify_vast_error(e)
            return
        if ticket != state['ticket'] or dialog.is_deleted:  # a newer go(), or the picker was closed meanwhile
            return
        choose.enable()
        state['path'] = r.get('path') or path
        path_input.value = state['path']
        up_btn.set_enabled(state['path'] != '/')
        free.text = f'{hub.human_size(r["free"])} free' if r.get('free') is not None else ''
        choose.set_text(f'Choose {state["path"]}')
        listing.clear()
        with listing:
            if not r.get('exists', True):
                with ui.row().classes('items-center gap-2 p-4 rz-banner info no-wrap'):
                    ui.icon('create_new_folder')
                    ui.label('This folder does not exist yet: it is created when the transfer starts.')
                return
            if r.get('error'):
                ui.label(r['error']).classes('rz-err p-4')
                return
            dirs, files = r.get('dirs', []), r.get('files', [])
            if not dirs and not files:
                ui.label('Empty folder.').classes('rulz-muted text-sm p-4')
            for d in dirs:
                target = posixpath.join(state['path'], d['name'])
                with ui.item(on_click=lambda t=target: go(t)).classes('rounded'):
                    with ui.item_section().props('avatar'):
                        ui.icon('folder').classes('rz-ic-dir')
                    with ui.item_section():
                        ui.item_label(d['name'])
                    with ui.item_section().props('side'):
                        ui.label(_stamp(d.get('mtime'))).classes('text-xs rulz-muted').tooltip('Last modified')
            for f in files[:300]:
                with ui.item().classes('rounded opacity-60'):
                    with ui.item_section().props('avatar'):
                        ui.icon('description').classes('rz-ic-muted')
                    with ui.item_section():
                        ui.item_label(f['name'])
                    with ui.item_section().props('side'):
                        ui.label(hub.human_size(f['size'])).classes('text-xs rulz-muted')
                    with ui.item_section().props('side'):
                        ui.label(_stamp(f.get('mtime'))).classes('text-xs rulz-muted').tooltip('Last modified')
            if len(files) > 300:
                ui.label(f'... and {len(files) - 300} more files').classes('text-xs rulz-muted p-2')
            if n := r.get('unreadable'):
                ui.label(f'{n} folder(s) not shown: their names are not valid UTF-8.') \
                    .classes('text-xs rulz-muted p-2')

    ui.timer(0.05, lambda: go(state['path']), once=True)
    return await await_dialog(dialog)


# --------------------------------------------------------------------------------------------------
# Send dialog
# --------------------------------------------------------------------------------------------------

async def send_dialog(sources: list[vast.Source], on_started=None) -> None:
    """Choose where on the attached instance the sources go, and how; then start the transfer."""
    if not sources:
        ui.notify('Select something first')
        return
    conn = vast.attached()
    if not conn:
        add_to_basket(sources)
        with ui.dialog() as d, ui.card().classes('rulz-card w-[480px] max-w-[95vw]'):
            ui.label('No vast.ai instance attached').classes('text-lg font-semibold')
            ui.label('Attach one on the vast.ai page first. What you picked is waiting in the transfer list there.')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Later', on_click=d.close).props('flat')
                ui.button('Go to the vast.ai page', icon='dns', on_click=lambda: ui.navigate.to('/vast'))
        delete_when_hidden(d)
        d.open()
        return

    settings = config.get()
    client = ui.context.client  # the page: what start() shows must not hang on the dialog, which can be closed first
    # dest_chosen: the folder box was set by the user, not only filled in when the dialog opened
    # start_done: set when the last press of Send has ended, however it did
    state: dict = {'listed': {}, 'plan': None, 'info': None, 'dest_chosen': False, 'info_done': False,
                   'start_done': None}

    with ui.dialog() as dialog, ui.card().classes('rulz-card w-[760px] max-w-[96vw] gap-3'):
        with ui.row().classes('w-full items-center gap-2 no-wrap'):
            ui.icon('cloud_upload', size='sm', color='primary')
            ui.label('Send to vast.ai').classes('text-lg font-semibold')
            ui.space()
            ui.button(icon='close', on_click=lambda: dialog.submit(None)).props('flat round dense')

        with ui.column().classes('w-full gap-1 rz-box p-3'):
            for s in sources[:8]:
                with ui.row().classes('items-center gap-2 no-wrap'):
                    ui.icon(hub.KIND_ICON[s.kind]).classes('rz-kind-icon')
                    ui.label(s.label).classes('text-sm rulz-mono ellipsis')
            if len(sources) > 8:
                ui.label(f'... and {len(sources) - 8} more').classes('text-xs rulz-muted')
            summary = ui.label('Listing files...').classes('text-sm font-medium mt-1')

        with ui.row().classes('w-full items-center gap-2 no-wrap'):
            ui.icon('dns').classes('rz-sec-icon')
            ui.label(conn.title).classes('font-medium ellipsis')
            inst_note = ui.label().classes('text-xs rulz-muted ellipsis')

        ui.label('Where on the instance').classes('text-sm font-semibold mt-1')
        with ui.row().classes('w-full items-center gap-2 no-wrap'):
            dest = ui.input(value=(settings.vast_recent_dests or ['/workspace/models'])[0]) \
                .props('outlined dense').classes('flex-1 rulz-mono')
            ui.button('Browse...', icon='folder_open', on_click=lambda: browse()).props('flat no-caps')
        free_label = ui.label().classes('text-xs rulz-muted')
        chips = ui.row().classes('w-full gap-1')

        ui.label('How').classes('text-sm font-semibold mt-1')
        layout = ui.radio(vast.LAYOUTS, value=settings.vast_layout if settings.vast_layout in vast.LAYOUTS
                          else 'keep').props('dense')
        example = ui.label().classes('text-xs rulz-muted rulz-mono')

        with ui.expansion('Only some files', icon='filter_alt').classes('w-full rz-box').props('dense'):
            with ui.row().classes('w-full gap-2 no-wrap'):
                # debounce: the plan is rebuilt once typing pauses, not on every key (big repos have many files)
                include = ui.input('Only files matching', placeholder='*.safetensors, *.json') \
                    .props('outlined dense clearable debounce=350').classes('flex-1 rulz-mono')
                exclude = ui.input('Skip files matching', placeholder='*.bin, *.pt, onnx/*') \
                    .props('outlined dense clearable debounce=350').classes('flex-1 rulz-mono')
            ui.label('Patterns match the file name or its path in the repo, in any letter case. Files already on the '
                     'instance with the same size and checksum are skipped, so sending again only fetches what is '
                     'missing; a file of the same size whose content differs is replaced. Bucket files are compared '
                     'by size only.') \
                .classes('text-xs rulz-muted')

        warn = ui.row().classes('w-full items-center gap-2 rz-warn no-wrap')
        warn.set_visibility(False)
        with ui.row().classes('w-full items-center gap-2 no-wrap'):
            token_icon = ui.icon('hourglass_top').classes('rz-ic-muted')
            token_label = ui.label('Checking whether your Hugging Face token is needed...').classes('text-sm')
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Add to transfer list', icon='playlist_add',
                      on_click=lambda: (add_to_basket(sources), dialog.submit(None))).props('flat no-caps')
            ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat')
            start_btn = ui.button('Send', icon='send', on_click=lambda: start())
            start_btn.disable()

    # Work that outlives the dialog (a space check or a listing still running when it is closed) must not touch it
    # once it is deleted: each such callback below starts with ``dialog.is_deleted``.
    def render_chips(info: dict | None) -> None:
        if dialog.is_deleted:
            return
        chips.clear()
        options: list[tuple[str, str]] = []
        for p in settings.vast_recent_dests[:4]:
            options.append((p, p))
        if info:
            for s in info.get('suggestions', []):
                options.append((s['label'], s['path']))
        seen = set()
        with chips:
            for label, path in options:
                if path in seen:
                    continue
                seen.add(path)
                ui.chip(label, icon='history' if label == path else 'folder',
                        on_click=lambda p=path: set_dest(p)).props('clickable outline dense').classes('text-xs')

    def use_hf_home() -> bool:
        """Fill in the instance's HF_HOME, once it is known: that is what the cache layout promises."""
        homes = (state['info'] or {}).get('hf_home')
        if not homes:
            return False
        dest.value = homes[0]
        state['dest_chosen'] = False
        return True

    def on_dest() -> None:
        state['dest_chosen'] = True
        update_warning()  # Send can be waiting for a folder (see waits_for_hf_home)

    dest.on_value_change(on_dest)

    def waits_for_hf_home() -> bool:
        """The cache layout without a chosen folder: its folder is known once the instance has answered."""
        return layout.value == 'cache' and not state['dest_chosen'] and not state['info_done']

    async def set_dest(path: str) -> None:
        dest.value = path
        state['dest_chosen'] = True  # also when the box showed this folder already
        if posixpath.basename(path.rstrip('/')) in COMFY_DIRS and layout.value == 'keep':
            layout.value = 'flat'  # ComfyUI only looks in its model folders and their direct subfolders
        await check_space()

    async def browse() -> None:
        picked = await pick_vast_folder(dest.value or '/workspace', conn=conn)
        if picked and not dialog.is_deleted:  # Send may have been closed while the picker was open
            await set_dest(picked)

    async def check_space() -> None:
        if dialog.is_deleted:
            return
        replan()  # the example line shows the folder in the box, not the one before it was edited
        state['space_ticket'] = state.get('space_ticket', 0) + 1
        ticket = state['space_ticket']
        path = state['space_path'] = (dest.value or '').strip()
        if not path:
            free_label.text = ''
            return
        try:
            r = await run.io_bound(lambda: vast.Remote(conn).call('df', timeout=30, path=path))
        except Exception as e:  # noqa: BLE001
            if dialog.is_deleted:
                return
            if ticket != state['space_ticket']:
                return
            state['space_path'] = None  # leaving the box again tries again
            if path == (dest.value or '').strip():
                free_label.text = f'Could not check the space there: {error_text(e, vast.attached())}'
            return
        if dialog.is_deleted or ticket != state['space_ticket']:
            return
        if path != (dest.value or '').strip():
            state['space_path'] = None  # not shown, so not checked either
            return
        state['free'] = r.get('free')
        free_label.text = (f'{hub.human_size(r["free"])} free there' if r.get('free') is not None else '') + \
            ('' if r.get('exists') else '  (the folder is created)')
        update_warning()

    async def on_blur() -> None:
        # Each check is an ssh login: not for a click in and out of a box whose folder was checked. Enter always checks.
        if (dest.value or '').strip() != state.get('space_path'):
            await check_space()

    dest.on('blur', on_blur)
    dest.on('keydown.enter', check_space)

    def update_warning() -> None:
        if dialog.is_deleted:
            return
        plan: vast.Plan | None = state['plan']
        clashes = plan.collisions() if plan else []
        msgs = []
        if plan and state.get('free') is not None and plan.total > state['free']:
            msgs.append(f'Needs {hub.human_size(plan.total)} but only {hub.human_size(state["free"])} is free there.')
        if clashes:
            msgs.append(f'{len(clashes)} file(s) would get the same name (e.g. {clashes[0]}): '
                        'keep the folders or use a folder per repo.')
        if plan is not None and not plan.items:
            msgs.append('No file matches.')
        warn.clear()
        with warn:
            ui.icon('warning')
            ui.label(' '.join(msgs)).classes('text-sm')
        warn.set_visibility(bool(msgs))
        # Send waits for the token check too: until it is done, nobody knows whether the token should go.
        start_btn.set_enabled(bool(plan and plan.items) and not clashes and not state.get('starting', False)
                              and 'send_token' in state and not waits_for_hf_home())

    def replan() -> None:
        if dialog.is_deleted or len(state['listed']) < len(sources):
            return
        try:
            plan = vast.build_plan(sources, layout.value, vast.split_patterns(include.value),
                                   vast.split_patterns(exclude.value), listed=state['listed'])
        except ValueError as e:
            state['plan'] = None
            summary.text = str(e)
            start_btn.disable()
            return
        state['plan'] = plan
        skipped = f', {plan.skipped_by_filter} left out by the filter' if plan.skipped_by_filter else ''
        summary.text = f'{len(plan.items)} file(s), {hub.human_size(plan.total)}{skipped}'
        if plan.items:
            sample = max(plan.items, key=lambda i: i.size)
            example.text = f'e.g. {sample.repo}/{sample.path}  ->  ' + (
                posixpath.join(cache_hub_dir(dest.value, state['info']),
                               f'{sample.kind}s--{sample.repo.replace("/", "--")}', '...')
                if layout.value == 'cache' else posixpath.join(dest.value or '', sample.dest))
        update_warning()

    def on_layout() -> None:
        save_settings(undo=False, vast_layout=layout.value)
        if layout.value == 'cache':
            if use_hf_home():
                ui.timer(0.01, check_space, once=True)
            else:  # not known yet: info() fills it in, unless a folder is chosen until then
                state.update(dest_chosen=False, cache_picked=True)
        replan()

    layout.on_value_change(on_layout)
    include.on_value_change(replan)
    exclude.on_value_change(replan)

    async def start() -> None:
        if state.get('starting', False):
            return
        plan = state['plan']
        path = (dest.value or '').strip()
        if not plan or 'send_token' not in state or waits_for_hf_home():
            return
        if not path and layout.value == 'cache':  # the example line names HF_HOME for an empty box
            path = ((state['info'] or {}).get('hf_home') or [''])[0]
        if not path:
            notify_error('Choose where the files should go on the instance.')
            return
        title = sources[0].label if len(sources) == 1 else f'{len(sources)} items'
        send_token = state['send_token'] is True
        mode = layout.value
        state['starting'] = True
        done = state['start_done'] = asyncio.Event()
        start_btn.disable()
        try:
            try:
                # To the instance this dialog shows (conn), never to whatever is attached by the time Send is pressed.
                st = await run.io_bound(lambda: vast.start_transfer(plan, path, mode, title, conn, send_token))
            except Exception as e:  # noqa: BLE001
                state['starting'] = False
                update_warning()
                if not client.is_deleted:
                    with client:  # the dialog may have been closed while the call ran
                        notify_vast_error(e, prefix='Could not start: ')
                return
            if mode == 'cache':
                # Only a folder of the user's own is kept for the next time: the next instance has its own HF_HOME.
                settings.vast_cache_dest = '' if path in ((state['info'] or {}).get('hf_home') or []) else path
            try:
                vast.remember_destination(path)
            except OSError:  # the transfer runs: a settings file that cannot be written must not stop here
                log.warning('Could not save the last destination', exc_info=True)
            state['started'] = True  # on_started runs after the dialog is gone, in the caller's slot (see the end)
            if not client.is_deleted:
                with client:
                    follow_job(st['id'], f'To vast.ai: {title}', conn)
            if not dialog.is_deleted:
                dialog.submit(True)
        finally:
            done.set()

    async def load() -> None:
        async def info() -> None:
            # Read afresh, not taken from Attach or Test: free space and running transfers change. The rest of the
            # dialog does not wait for it.
            inst_note.text = 'Checking the instance...'
            try:
                state['info'] = await instance_info(conn)
            except Exception as e:  # noqa: BLE001
                state['info_done'] = True
                update_warning()
                if not dialog.is_deleted:
                    inst_note.text = f'(not reachable: {error_text(e, vast.attached())})'
                return
            if dialog.is_deleted:
                return
            state['info_done'] = True
            i = state['info'] or {}
            ws = i.get('workspace') or i.get('home_disk') or {}
            bits = [', '.join(i.get('gpus', [])[:1])]
            if ws.get('free') is not None:
                bits.append(f'{hub.human_size(ws["free"])} free')
            if i.get('running'):
                bits.append(f'{i["running"]} transfer(s) running')
            inst_note.text = ' | '.join(b for b in bits if b)
            render_chips(i)
            # The cache layout, picked before the instance answered or remembered from last time: its folder is
            # HF_HOME, not the last folder of another layout. A cache folder used last time on purpose stays.
            if layout.value == 'cache' and not state['dest_chosen'] and (
                    state.get('cache_picked') or dest.value != settings.vast_cache_dest) and use_hf_home():
                await check_space()  # replans too
                return
            replan()  # the cache layout's example uses the instance's HF_HOME when the folder box is empty

        async def files() -> None:
            # All sources at once: a transfer list of ten repos is ten Hub listings, not ten in a row.
            results = await asyncio.gather(*(run.io_bound(vast.list_source_files, s) for s in sources),
                                           return_exceptions=True)
            if dialog.is_deleted:
                return
            for n, (s, r) in enumerate(zip(sources, results)):
                if isinstance(r, BaseException):
                    summary.text = f'{s.repo_id}: {hub.friendly_error(r)}'
                    return
                state['listed'][n] = r
            replan()

        async def token() -> None:
            # The token goes to the instance only for a private or gated repo; when that cannot be checked, it does
            # not go (Retry with token on the transfer's card sends it).
            have = bool(vast.hf_token())
            needed, failed = None, None
            if have:
                try:
                    needed, failed = await run.io_bound(vast.token_check, sources)
                except Exception:  # noqa: BLE001
                    needed, failed = None, sources[0].repo_id
            if dialog.is_deleted:
                return
            state['send_token'] = have and needed is True
            token_label.text = vast.token_note(needed, failed, have_token=have)
            token_icon.name = 'key' if state['send_token'] else 'key_off'
            update_warning()

        if dialog.is_deleted:  # closed within the first moments
            return
        render_chips(None)
        await gather_in(chips, info(), files(), check_space(), token())

    ui.timer(0.05, load, once=True)
    await await_dialog(dialog)
    if state['start_done'] is not None:  # closed while Send still ran: the transfer may start all the same
        await state['start_done'].wait()
    if state.get('started') and on_started:
        on_started()  # not from start(): that runs inside the dialog, and what it creates (a timer) dies with it


def host_key_text(e: vast.HostKeyChanged, card: vast.Conn | None) -> str:
    """The text to show for a changed host key. ``card``: the address the attached card shows (it has the "Forget this
    host's key" button when the key changed there), or None. At the card's address the error's own text is right; at
    any other address that button is not there (or would act on the card's address), so name the way that works:
    Attach connects on a route that works or offers "Forget key and connect" for the one whose key changed; Connect
    (a manual address: one route) offers it."""
    if card is not None and (e.conn is None or vast.same_address(e.conn, card)):
        return str(e)
    if e.conn is None or not e.conn.instance_id:
        hint = 'To fix it: Connect with its ssh command again below; that offers "Forget key and connect".'
    elif vast.same_instance(e.conn, card):
        # Attach stops at the first route that answers: when another route works, it connects there and never asks.
        hint = ('To fix it: Detach, then Attach this instance again in the list below: it connects on a route that '
                'works, or offers "Forget key and connect" for the one whose key changed.')
    else:
        hint = ('To fix it: Attach this instance in the list below: it connects on a route that works, or offers '
                '"Forget key and connect" for the one whose key changed.')
    return f'{e.why} {hint}'


def error_text(e: BaseException, card: vast.Conn | None = None) -> str:
    """``str(e)``, except for a changed host key: ``host_key_text``."""
    return host_key_text(e, card) if isinstance(e, vast.HostKeyChanged) else str(e)


def notify_vast_error(e: BaseException, prefix: str = '', card: vast.Conn | None = None) -> None:
    """notify_error, with ``host_key_text`` for a changed host key. ``card``: the attached card's address, default the
    attached instance."""
    if isinstance(e, vast.HostKeyChanged):
        notify_error(host_key_text(e, card if card is not None else vast.attached()), prefix)
    else:
        notify_error(e, prefix)


def follow_outcome(job_id: str, job: Job | None, conn: vast.Conn | None) -> str:
    """Follow the transfer to its end and describe it. A changed host key anywhere but the attached address gets the
    text that works there: the page shows no "Forget this host's key" for it."""
    try:
        return vast.describe_outcome(vast.follow(job_id, job, conn))
    except vast.HostKeyChanged as e:
        text = host_key_text(e, vast.attached())
        if text == str(e):
            raise
        raise vast.VastError(text) from e


_following: dict[tuple[str, str], Job] = {}  # (instance, transfer id) -> the Activity job mirroring it


def follow_job(job_id: str, title: str, conn: vast.Conn | None = None) -> Job:
    """A job in the Activity panel that mirrors a transfer on the instance (one per transfer: pressing Follow on a
    transfer that is already followed does not open a second ssh watch)."""
    conn = conn or vast.attached()
    key = (conn.key if conn else '', job_id)
    if (existing := _following.get(key)) is not None and existing.active:
        ui.notify('Already followed in the Activity panel')
        return existing

    def work(job: Job) -> str:
        job.set(message='Starting on the instance...')
        return follow_outcome(job_id, job, conn)

    job = run_job(title, work, icon='cloud_upload', success=lambda job: f'Sent: {job.result}', limited=False)
    for k in [k for k, j in _following.items() if not j.active]:
        del _following[k]
    _following[key] = job
    return job


# --------------------------------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------------------------------

@ui.page('/vast')
async def vast_page() -> None:
    settings = config.get()
    # state['shown']: the instance this page shows (its attached card). Only this tab's own attach, detach and Test,
    # and the page's start, change it; the transfer list and the command prompt belong to it. Another tab attaching a
    # different instance does not move them (they say so instead).
    # inst_error: what the instance list says instead of instances ('' = the listing worked, None = not listed yet)
    state: dict = {'instances': [], 'inst_error': None, 'inst_ticket': 0, 'jobs': [],
                   'jobs_at': float('-inf'), 'jobs_ticket': 0, 'search_ticket': 0, 'shown': None}
    once = OnceGuard()  # a double click on Connect, Test or Attach must connect (and ask) once

    async def on_page(make) -> None:
        """Await ``make()`` in the page's own column. A button's handler runs in the card or row that holds the button,
        and those are drawn again while it waits: after that every message fails ("parent element deleted") and an
        open question closes by itself. (Not in a card: in the new look those of the other views are not shown.)"""
        with page_column:
            await make()

    with frame('vast') as look:
        page_column = ui.context.slot.parent
        new = look.new
        intro = ('Send models and whole repos from Hugging Face straight to your vast.ai instance. The instance '
                 'downloads them itself, at datacenter speed: nothing passes through this computer, and transfers '
                 'keep going when you close the app.')
        if new:  # the new look: a page header; the attached instance goes under its line (below)
            head_line, _intro, _actions = look.frame.head('vast.ai', intro)
        else:
            ui.label('vast.ai').classes('rz-page-title')
            ui.label(intro).classes('text-sm rulz-muted -mt-2')

        # ------------------------------------------------------------------ instance
        with ui.card().classes('rulz-card w-full p-5 gap-3') as instance_card:
            with ui.row().classes('w-full items-center gap-3 no-wrap'):
                ui.icon('dns').classes('rz-sec-icon')
                ui.label('Instance').classes('rz-title')
                ui.space()
                ui.button(icon='refresh', on_click=lambda: load_instances()).props('flat round') \
                    .tooltip('Refresh the list from vast.ai')
            attached_box = ui.column().classes('w-full gap-2')
            instances_box = ui.column().classes('w-full gap-2')
            with ui.expansion('Connect with an ssh command instead', icon='terminal').classes('w-full rz-box') \
                    .props('dense'):
                ui.label('Paste the command from the instance\'s "Connect" button on vast.ai (or user@host:port). '
                         'Works without an API key, and for any Linux machine you reach with ssh.') \
                    .classes('text-xs rulz-muted')
                with ui.row().classes('w-full items-center gap-2 no-wrap'):
                    ssh_input = ui.input(placeholder='ssh -p 12345 root@ssh4.vast.ai -L 8080:localhost:8080') \
                        .props('outlined dense').classes('flex-1 rulz-mono')
                    ui.button('Connect', icon='link', on_click=lambda: once.run('connect', attach_manual, grace=0))
            with ui.expansion('vast.ai API key and ssh key', icon='key').classes('w-full rz-box').props('dense'):
                key_note = ui.label().classes('text-xs rulz-muted')
                with ui.row().classes('w-full items-center gap-2 no-wrap'):
                    # The saved key never goes to the browser: the box takes a new key only.
                    key_input = ui.input('vast.ai API key', password=True, password_toggle_button=True) \
                        .props('outlined dense stack-label').classes('flex-1 rulz-mono')
                    ui.button('Save', icon='save', on_click=lambda: save_keys())
                    forget_key_btn = ui.button(icon='key_off', on_click=lambda: forget_key()) \
                        .props('flat round').tooltip('Forget the key saved in this app')
                    ui.button('Get a key', icon='open_in_new',
                              on_click=lambda: ui.navigate.to('https://cloud.vast.ai/manage-keys/', new_tab=True)) \
                        .props('flat no-caps')
                ssh_key_input = ui.input('ssh private key file', value=settings.ssh_key,
                                         placeholder='empty: ssh\'s defaults (~/.ssh/id_ed25519, id_rsa...)') \
                    .props('outlined dense').classes('w-full rulz-mono')
                ui.label('The key\'s public half must be in your vast.ai account (Keys) before the instance is '
                         'rented, or added to the instance afterwards. Keys are stored only on this computer.') \
                    .classes('text-xs rulz-muted')

        # ------------------------------------------------------------------ command prompt
        with ui.card().classes('rulz-card w-full p-5 gap-3') as prompt_card:
            with ui.row().classes('w-full items-center gap-3 no-wrap'):
                ui.icon('terminal').classes('rz-sec-icon')
                ui.label('Command prompt').classes('rz-title')
                ui.space()
                ui.button('Clear', icon='clear_all', on_click=lambda: clear_shell()).props('flat no-caps')
                ui.button('Copy ssh command', icon='content_copy', on_click=lambda: copy_ssh()) \
                    .props('flat no-caps').tooltip('To paste into a terminal of your own')
                ui.button('Open terminal', icon='open_in_new', on_click=lambda: open_terminal()) \
                    .props('flat no-caps').tooltip('A terminal window on this computer, logged in to the instance')
            ui.label('Runs one command at a time on the attached instance, in a bash shell with vast\'s Python venv '
                     'on PATH. The folder carries over to the next command (cd works); variables do not. Stopping, '
                     'leaving this page or closing the app ends the command: start long jobs with nohup, or use '
                     'Open terminal (vast keeps that session in tmux).').classes('text-xs rulz-muted')
            shell_log = ui.log(max_lines=3000).classes('w-full h-72 rulz-mono text-xs rz-box p-2')
            shell_progress = ui.label().classes('w-full rulz-mono text-xs rulz-muted ellipsis')
            shell_progress.set_visibility(False)
            with ui.row().classes('w-full items-center gap-2 no-wrap'):
                shell_cwd = ui.label().classes('rulz-mono text-sm whitespace-nowrap')
                shell_input = ui.input(placeholder='nvidia-smi, ls -la, df -h, pip list | grep torch...') \
                    .props('outlined dense autocomplete=off spellcheck=false').classes('flex-1 rulz-mono')
                shell_run_btn = ui.button('Run', icon='play_arrow', on_click=lambda: shell_enter())
                shell_stop_btn = ui.button('Stop', icon='stop', color='negative', on_click=lambda: stop_shell()) \
                    .props('outline')
                shell_stop_btn.set_visibility(False)
            with ui.row().classes('w-full items-center gap-1'):
                for cmd in ('nvidia-smi', 'df -h /workspace', 'ls -la', 'free -h', 'pip list'):
                    ui.button(cmd, on_click=lambda c=cmd: run_shell(c)).props('flat dense no-caps size=sm') \
                        .classes('rulz-mono')
            shell_input.on('keydown.enter', lambda: shell_enter())
            shell_input.on('keydown', lambda e: shell_history(-1 if e.args == 'ArrowUp' else 1),
                           js_handler='(e) => { if (e.key === "ArrowUp" || e.key === "ArrowDown") '
                                      '{ e.preventDefault(); emit(e.key); } }')

        # ------------------------------------------------------------------ pick
        with ui.card().classes('rulz-card w-full p-5 gap-3') as pick_card:
            with ui.row().classes('items-center gap-3 no-wrap'):
                ui.icon('playlist_add').classes('rz-sec-icon')
                ui.label('Pick what to send').classes('rz-title')
            with ui.row().classes('w-full gap-2 items-start text-sm'):
                ui.icon('lightbulb').classes('rz-ic-muted')
                ui.markdown('Tick repos on **My Hub** (yours, an organization\'s, or anyone\'s: type a username '
                            'there), or files and folders in any repo, and press **To vast.ai**. Or paste links '
                            'below, or search the Hub.').classes('flex-1')
            with ui.row().classes('w-full gap-2 items-start no-wrap'):
                paste = ui.textarea(placeholder='One per line: user/model, a huggingface.co link (repo, folder or '
                                                'file), datasets/user/name, hf://...') \
                    .props('outlined dense autogrow').classes('flex-1 rulz-mono')
                ui.button('Add', icon='add', on_click=lambda: add_pasted())
            with ui.row().classes('w-full gap-2 items-center no-wrap'):
                find = ui.input(placeholder='Search Hugging Face (e.g. flux, wan 2.2, qwen image)...') \
                    .props('outlined dense clearable').classes('flex-1')
                with find.add_slot('prepend'):
                    ui.icon('search')
                find_kind = ui.toggle({'model': 'Models', 'dataset': 'Datasets'}, value='model') \
                    .props('no-caps rounded unelevated toggle-color=primary dense')
                ui.button('Search', on_click=lambda: search()).props('flat no-caps')
            find.on('keydown.enter', lambda: search())
            results = ui.column().classes('w-full gap-0')

        # ------------------------------------------------------------------ basket
        with ui.card().classes('rulz-card w-full p-5 gap-3') as basket_card:
            with ui.row().classes('w-full items-center gap-3 no-wrap'):
                ui.icon('shopping_basket').classes('rz-sec-icon')
                ui.label('Transfer list').classes('rz-title')
                ui.space()
                ui.button('Clear', icon='clear_all', on_click=lambda: (BASKET.clear(), render_basket())) \
                    .props('flat no-caps')
                send_btn = ui.button('Send to vast.ai...', icon='send', on_click=lambda: send_basket())
            basket_box = ui.column().classes('w-full gap-1')

        # ------------------------------------------------------------------ remote jobs
        with ui.card().classes('rulz-card w-full p-5 gap-3') as jobs_card:
            with ui.row().classes('w-full items-center gap-3 no-wrap'):
                ui.icon('downloading').classes('rz-sec-icon')
                ui.label('Transfers on the instance').classes('rz-title')
                ui.space()
                ui.button(icon='refresh', on_click=lambda: load_jobs()).props('flat round').tooltip('Refresh')
            jobs_box = ui.column().classes('w-full gap-2')
            # Every card acts on the instance its list was loaded from (state['jobs_conn']), not on whatever is
            # attached when a button is pressed.
            cards = TransferCards(jobs_box, lambda job_id, title: follow_job(job_id, title, state.get('jobs_conn')),
                                  lambda st: on_page(lambda: cancel(st)),
                                  lambda st, with_token=None: on_page(lambda: retry(st, with_token)),
                                  lambda st: on_page(lambda: forget(st)))

        if new:  # the new look: the instance in the header, and three view tabs instead of one long page
            attached_box.move(head_line)
            attached_box.classes('rz-attached')
            view = 'send' if vast.attached() else 'connection'
            counts = look.frame.view_tabs([('send', 'Send'), ('prompt', 'Command prompt'), ('connection', 'Connection')],
                                          view, lambda k: panels.set_value(k), 'vast.ai')
            with ui.tab_panels(value=view, animated=False).classes('w-full rz-panels') as panels:
                for key, page_cards in (('send', (pick_card, basket_card, jobs_card)), ('prompt', (prompt_card,)),
                                        ('connection', (instance_card,))):
                    with ui.tab_panel(key).classes('p-0 gap-4') as tab:
                        pass
                    for c in page_cards:
                        c.move(tab)

            def show_count() -> None:
                n = len(BASKET)
                counts['send'].set_text(str(n) if n else '')
                counts['send'].set_visibility(n > 0)
            show_count()
            ui.timer(1.0, show_count)

    # ======================================================================== instance
    def render_attached(conn: vast.Conn | None, info: dict | None = None, error: str = '',
                        host_key_changed: bool = False) -> None:
        """Draw the attached card for ``conn`` (its info or error belong to it), and make it the page's instance."""
        state['shown'] = conn
        render_shell()
        attached_box.clear()
        with attached_box:
            if not conn:
                with ui.row().classes('w-full items-center gap-2 rz-banner info no-wrap'):
                    ui.icon('link_off')
                    ui.label('No instance attached. Pick a running one under Connection.' if new
                             else 'No instance attached. Pick a running one below.')
                return
            with ui.row().classes('w-full items-center gap-3 rz-box p-3'):
                ui.icon('check_circle' if not error else 'error', color='positive' if not error else 'negative',
                        size='sm')
                with ui.column().classes('gap-0 flex-1 min-w-0'):
                    ui.label(f'Attached: {conn.title}').classes('font-semibold')
                    bits = [f'{conn.user}@{conn.host}:{conn.port} ({conn.route})']
                    if info:
                        bits += info.get('gpus', [])[:2]
                        ws = info.get('workspace') or info.get('home_disk') or {}
                        if ws.get('free') is not None:
                            bits.append(f'{hub.human_size(ws["free"])} free of {hub.human_size(ws["total"])}')
                    ui.label(' | '.join(bits)).classes('text-xs rulz-muted')
                    if error:
                        ui.label(error).classes('text-xs rz-err whitespace-pre-line')
                if host_key_changed:
                    ui.button("Forget this host's key", icon='key_off',
                              on_click=lambda: on_page(lambda: forget_host_key(conn))) \
                        .props('flat no-caps color=negative') \
                        .tooltip('Delete the host key saved for this instance, so ssh accepts the one it shows now')
                ui.button('Test', icon='network_check', on_click=lambda: once.run(
                    'test', lambda: on_page(test_attached), grace=0)) \
                    .props('flat no-caps')
                ui.button('Browse files', icon='folder_open', on_click=lambda: pick_vast_folder(
                    '/workspace', 'Files on the instance', conn=conn)).props('flat no-caps')
                ui.button('Detach', icon='link_off', on_click=lambda: detach()).props('flat no-caps')

    def show_attached_error(e: BaseException, conn: vast.Conn) -> None:
        # Forget only for the card's own address: a changed key at another route (the proxy while the direct one only
        # refused) is shown, but Forget and the Test after it would act on the card's address, not on that route; its
        # text then names the way that works (host_key_text), not the button.
        render_attached(conn, error=hub.friendly_error(e) if not isinstance(e, vast.VastError) else error_text(e, conn),
                        host_key_changed=isinstance(e, vast.HostKeyChanged)
                        and (e.conn is None or vast.same_address(e.conn, conn)))

    def key_changed_at(e: BaseException, now: vast.Conn | None) -> bool:
        """A changed host key at the address attached now: the call found the instance moved and saved its new address,
        which answered with a changed key. Not stale, though the address changed during the call: drawn on the card
        for ``now``, so its Forget acts on the new address (never the old one, maybe another rental by now)."""
        return isinstance(e, vast.HostKeyChanged) and vast.same_address(e.conn, now)

    async def confirm_forget_key(conn: vast.Conn, why: str = '', ok_label: str = 'Forget key') -> bool:
        """Ask, then delete ``conn``'s saved host key. True when it was forgotten."""
        where = f'{conn.title} ({conn.user}@{conn.host}:{conn.port})'
        if not await confirm("Forget this host's key?", f'{why}\n\n{where}' if why else where,
                             ok_label=ok_label, ok_color='negative',
                             warning='Only when you know why the key changed: you restarted or rebuilt this instance, '
                                     'or rented a new one at this address. The next connection trusts whatever key the '
                                     'address shows then.'):
            return False
        try:
            vast.forget_host_key(conn)
        except Exception as e:  # noqa: BLE001
            notify_error(e)
            return False
        return True

    async def forget_host_key(conn: vast.Conn) -> None:
        if await confirm_forget_key(conn):
            notify_ok('Forgot the saved host key. Testing the connection again...')
            await test_attached()

    async def test_attached() -> None:
        # Test shows what is attached now, also when another tab changed it since this page was drawn.
        conn, info, asked = vast.attached(), None, (state['jobs_ticket'], time.monotonic())
        if conn:
            try:
                info, error = await instance_info(conn), None
            except Exception as e:  # noqa: BLE001
                info, error = None, e
            now = vast.attached()
            if not vast.same_instance(conn, now):
                # The attached instance changed while this one was asked: its answer is not drawn on the other one's
                # card (a "Forget this host's key" there would delete the wrong key). When this tab's own Attach or
                # Detach did it, its card is drawn already.
                if attached_elsewhere(state['shown'], now):
                    render_attached(now)
                    ui.notify(f'Another tab attached {now.title} meanwhile: showing it now.' if now
                              else 'The instance was detached in another tab meanwhile.', type='warning')
            elif error is not None and not vast.same_address(conn, now) and not key_changed_at(error, now):
                render_attached(now)  # the error came from the address it left meanwhile: stale, not drawn
            elif error is not None:
                show_attached_error(error, now)
            else:
                render_attached(now, info)
                notify_ok('The instance answers')
        else:
            render_attached(None)
        await jobs_from(conn, info, asked)

    async def jobs_from(conn: vast.Conn | None, info: dict | None, asked: tuple[int, float]) -> None:
        """Show the transfer list that came along with the instance's info (a second ssh login only for it takes over a
        second), or load it when anything about the list or the instance changed since ``asked`` (the list's ticket, the time)."""
        ticket, started = asked
        now = vast.attached()
        if not info or 'jobs' not in info or ticket != state['jobs_ticket'] or not vast.same_instance(conn, now) \
                or attached_elsewhere_shown():
            await load_jobs()
            return
        state['jobs_ticket'] += 1
        vast.keep_jobs(now, started, info['jobs'])
        state['jobs_conn'], state['jobs'], state['jobs_at'] = now, info['jobs'], time.monotonic()
        render_jobs()

    def detach() -> None:
        now = vast.attached()
        if now is not None and (note := switched_note(state['shown'], now, 'nothing was detached')):
            notify_error(note)
            return
        vast.save_attached(None)
        state['jobs_ticket'] += 1
        state['jobs'] = []
        render_attached(None)
        render_instances()
        render_jobs()

    def render_instances() -> None:
        instances_box.clear()
        error = state['inst_error']
        with instances_box:
            if error is None:
                ui.spinner().classes('self-center')
                return
            if error:
                with ui.row().classes('w-full items-center gap-2 rz-banner info no-wrap'):
                    ui.icon('info')
                    ui.label(error).classes('text-sm')
                return
            if not state['instances']:
                ui.label('No instances on your vast.ai account. Rent one on cloud.vast.ai, then refresh.') \
                    .classes('text-sm rulz-muted')
                return
            conn = vast.attached()
            for inst in state['instances']:
                with ui.row().classes('w-full items-center gap-3 rz-box px-3 py-2 no-wrap'):
                    ui.icon('memory', color='primary' if inst.running else 'grey')
                    with ui.column().classes('gap-0 flex-1 min-w-0'):
                        ui.label(inst.title).classes('font-medium ellipsis')
                        bits = [inst.status or '?']
                        if inst.dollars_per_hour:
                            bits.append(f'${inst.dollars_per_hour:.3f}/h')
                        if inst.disk_gb:
                            bits.append(f'{inst.disk_gb:.0f} GB disk')
                        if inst.image:
                            bits.append(inst.image)
                        ui.label(' | '.join(bits)).classes('text-xs rulz-muted ellipsis')
                    if conn and conn.instance_id == inst.id:
                        ui.badge('attached', color='positive')
                    else:
                        b = ui.button('Attach', icon='link',
                                      on_click=lambda i=inst: once.run(
                                          ('attach', i.id), lambda: on_page(lambda: attach(i)), grace=0)) \
                            .props('no-caps')
                        b.set_enabled(inst.running)

    async def load_instances() -> None:
        state['inst_ticket'] += 1  # an older listing (another key, a double refresh) that ends late is dropped
        ticket = state['inst_ticket']
        key_note.text = (f'Using the key from {vast.key_source()}.' if vast.key_source()
                         else 'No key yet: paste one, or run "vastai set api-key <key>" once.')
        if not vast.api_key():
            state['instances'] = []
            state['inst_error'] = ('Add your vast.ai API key below to list your instances, or connect with an ssh '
                                   'command.')
            render_instances()
            return
        state['inst_error'] = None
        render_instances()
        try:
            found, error = await run.io_bound(vast.list_instances), ''
        except Exception as e:  # noqa: BLE001
            found, error = [], str(e) or type(e).__name__
        if ticket != state['inst_ticket']:
            return
        state['instances'], state['inst_error'] = found, error
        render_instances()

    async def attach(inst: vast.Instance) -> None:
        asked = state['jobs_ticket'], time.monotonic()
        n = ui.notification(f'Connecting to {inst.title}...', type='ongoing', spinner=True, timeout=None)
        try:
            conn, info = await run.io_bound(vast.attach_instance, inst)
        except Exception as e:  # noqa: BLE001
            n.dismiss()
            if await offer_forget_key(e):
                await attach(inst)
            return
        n.dismiss()
        notify_ok(f'Attached {inst.title} ({conn.route} route)')
        render_attached(conn, info)
        render_instances()
        await jobs_from(conn, info, asked)

    async def offer_forget_key(e: BaseException) -> bool:
        """A Connect or Attach failed. On a changed host key there is no card with "Forget this host's key" yet: ask
        here, and True means it was forgotten (connect again). Any other error is shown."""
        if isinstance(e, vast.HostKeyChanged) and e.conn is not None:
            return await confirm_forget_key(e.conn, e.why, ok_label='Forget key and connect')
        notify_error(e)
        return False

    async def attach_manual(conn: vast.Conn | None = None) -> None:
        if conn is None:
            try:
                conn = vast.parse_ssh_command(ssh_input.value or '')
            except ValueError as e:
                notify_error(str(e))
                return
        asked = state['jobs_ticket'], time.monotonic()
        n = ui.notification(f'Connecting to {conn.title}...', type='ongoing', spinner=True, timeout=None)
        try:
            conn, info = await run.io_bound(vast.attach_manual, conn)
        except Exception as e:  # noqa: BLE001
            n.dismiss()
            if await offer_forget_key(e):
                await attach_manual(conn)  # the same address again, not whatever the box holds now
            return
        n.dismiss()
        notify_ok(f'Attached {conn.title}')
        render_attached(conn, info)
        render_instances()
        await jobs_from(conn, info, asked)

    def render_key_box() -> None:
        key_input.props['placeholder'] = masked_hint(settings.vast_api_key, 'empty: use the vastai CLI\'s key')
        key_input.update()
        forget_key_btn.set_visibility(bool(settings.vast_api_key))

    async def save_keys() -> None:
        new_key = (key_input.value or '').strip() or settings.vast_api_key  # an empty box keeps the saved key
        if not save_settings(vast_api_key=new_key, ssh_key=(ssh_key_input.value or '').strip()):
            return
        key_input.value = ''
        render_key_box()
        notify_ok('Saved')
        await load_instances()

    async def forget_key() -> None:
        if not save_settings(vast_api_key=''):
            return
        render_key_box()
        notify_ok('Forgot the saved vast.ai key')
        await load_instances()

    # ======================================================================== picking
    async def add_pasted() -> None:
        lines = [x.strip() for x in (paste.value or '').splitlines() if x.strip()]
        if not lines:
            return
        added, bad = await look_up_pasted(lines)
        if added:
            add_to_basket(added)
            render_basket()
        # Only the lines that were added go: whatever was pasted during the lookup stays.
        done = {x for x in lines if not any(b.startswith(x + ': ') for b in bad)}
        paste.value = '\n'.join(x for x in (paste.value or '').splitlines() if x.strip() and x.strip() not in done)
        if bad:
            notify_error('Could not add:\n' + '\n'.join(bad[:5]))

    async def search() -> None:
        state['search_ticket'] += 1
        ticket = state['search_ticket']
        q = (find.value or '').strip()
        results.clear()
        if not q:
            return
        with results:
            ui.spinner().classes('self-center')
        kind = find_kind.value

        def query() -> list:
            a = hub.api()
            if kind == 'dataset':
                return list(a.list_datasets(search=q, sort='downloads', limit=25))
            return list(a.list_models(search=q, sort='downloads', limit=25))
        try:
            found = await run.io_bound(query)
        except Exception as e:  # noqa: BLE001
            if ticket == state['search_ticket']:
                results.clear()
                notify_error(e)
            return
        if ticket != state['search_ticket']:
            return
        results.clear()
        with results:
            if not found:
                ui.label('Nothing found.').classes('text-sm rulz-muted')
            for r in found:
                with ui.row().classes('w-full items-center gap-2 no-wrap px-2 py-1 rz-hover rounded'):
                    ui.icon(hub.KIND_ICON[kind]).classes('rz-kind-icon')
                    ui.label(r.id).classes('font-medium ellipsis flex-1 cursor-pointer') \
                        .on('click', lambda r=r: ui.navigate.to(browse_url(kind, r.id)))
                    bits = []
                    if getattr(r, 'downloads', None) is not None:
                        bits.append(f'{r.downloads:,} downloads')
                    if getattr(r, 'likes', None):
                        bits.append(f'{r.likes} likes')
                    ui.label(' / '.join(bits)).classes('text-xs rulz-muted whitespace-nowrap')
                    ui.button(icon='folder_open', on_click=lambda r=r: ui.navigate.to(browse_url(kind, r.id))) \
                        .props('flat round dense size=sm').tooltip('Browse files (pick single files there)')
                    ui.button(icon='add', on_click=lambda r=r: (add_to_basket([vast.Source(kind, r.id)]),
                                                                 render_basket())) \
                        .props('flat round dense size=sm').tooltip('Add the whole repo to the transfer list')

    # ======================================================================== basket
    def render_basket() -> None:
        basket_box.clear()
        send_btn.set_enabled(bool(BASKET))
        with basket_box:
            if not BASKET:
                ui.label('Nothing yet.').classes('text-sm rulz-muted')
                return
            for s in list(BASKET):
                with ui.row().classes('w-full items-center gap-2 no-wrap rz-box px-3 py-1'):
                    ui.icon(hub.KIND_ICON[s.kind]).classes('rz-kind-icon')
                    ui.label(s.label).classes('rulz-mono text-sm ellipsis flex-1')
                    if s.revision:
                        ui.badge(s.revision).classes('rz-badge')
                    ui.button(icon='folder_open', on_click=lambda s=s: ui.navigate.to(
                        browse_url(s.kind, s.repo_id, rev=s.revision))).props('flat round dense size=sm')
                    ui.button(icon='close', on_click=lambda s=s: (remove_from_basket(s), render_basket())) \
                        .props('flat round dense size=sm').tooltip('Remove')

    async def send_basket() -> None:
        sent = list(BASKET)

        def started() -> None:
            remove_sent(sent)  # not BASKET.clear(): what was added while the dialog was open was not sent
            render_basket()
            ui.timer(1.5, load_jobs, once=True)
        await send_dialog(sent, on_started=started)

    # ======================================================================== remote jobs
    def render_jobs(error: str = '', note: str = '') -> None:
        if state['shown'] and not error and not note and state['jobs']:
            cards.show(with_live(state['jobs'], state.get('jobs_conn')))
            return
        cards.reset()
        jobs_box.clear()
        with jobs_box:
            if note:
                with ui.row().classes('w-full items-center gap-2 rz-banner info no-wrap'):
                    ui.icon('info')
                    ui.label(note).classes('text-sm')
            elif not state['shown']:
                ui.label('Attach an instance to see its transfers.').classes('text-sm rulz-muted')
            elif error:
                ui.label(error).classes('text-sm rz-err')
            else:
                ui.label('No transfers on this instance yet.').classes('text-sm rulz-muted')

    def attached_elsewhere_shown() -> bool:
        """When another tab attached a different instance (or detached) since this page was drawn: say so in the
        transfer list instead of switching it (its cards would act on the other instance), and stop refreshing it
        (auto_refresh follows state['jobs']). True when it did."""
        note = transfers_elsewhere(state['shown'], vast.attached())
        if note:
            state['jobs'], state['jobs_conn'] = [], None
            render_jobs(note=note)
        return bool(note)

    async def load_jobs(shared: bool = False) -> None:
        """``shared``: the 5 s timer's refresh, which may reuse what another tab of this instance just fetched. Every
        refresh a person or an action asks for makes its own call."""
        state['jobs_ticket'] += 1
        ticket = state['jobs_ticket']
        if attached_elsewhere_shown():
            return
        # The page's instance, at its newest address: the same instance by identity (vast.same_instance), not by
        # every field, since a reconnect after a restart (new port or route) saves a different Conn for it.
        conn = vast.attached()
        if not conn:
            state['jobs'] = []
            render_jobs()
            return
        if not vast.same_instance(state.get('jobs_conn'), conn):
            state['jobs'] = []
            render_jobs()
        # Every time, not only when the instance changed: the cards act on this Conn, so it must be the newest
        # address of the instance their list comes from.
        state['jobs_conn'] = conn
        state['jobs_inflight'] = ticket  # the newest request; an older one still hanging does not count
        try:
            r = await run.io_bound(lambda: vast.shared_jobs(conn, fresh=not shared))
            if ticket == state['jobs_ticket'] and not attached_elsewhere_shown():
                state['jobs'], state['jobs_at'] = r.get('jobs', []), time.monotonic()
                render_jobs()
        except Exception as e:  # noqa: BLE001
            # Not when another tab reconnected the instance at a new address meanwhile: the error came from the old
            # one (maybe another rental by now) and is stale; the next refresh uses the new address. Except a changed
            # host key at the new address itself (this call moved the instance there): drawn for the new address.
            now = vast.attached()
            if ticket == state['jobs_ticket']:
                state['jobs_at'] = float('-inf')  # the next refresh reads the list again, also while all are followed
            if ticket == state['jobs_ticket'] and not attached_elsewhere_shown() \
                    and (vast.same_address(conn, now) or key_changed_at(e, now)):
                render_jobs(error_text(e, now))
                # On the card too: a changed key (its Forget button), or a move whose new address is silent (no
                # button: a card that showed Forget for the old address must lose it).
                if isinstance(e, (vast.HostKeyChanged, vast.InstanceMoved)):
                    show_attached_error(e, now)
        finally:
            if state.get('jobs_inflight') == ticket:
                state['jobs_inflight'] = None

    async def cancel(st: dict) -> None:
        conn = state.get('jobs_conn')  # the instance this card came from, read before anything waits
        if conn is None:
            return
        if not await confirm('Cancel this transfer?', st.get('title') or '', ok_label='Cancel transfer',
                             ok_color='negative', warning='Files already finished stay; Retry resumes the rest.'):
            return
        try:
            await run.io_bound(vast.cancel_transfer, st['id'], conn)
        except Exception as e:  # noqa: BLE001
            notify_vast_error(e, card=state['shown'])
        await load_jobs()

    async def retry(st: dict, with_token: bool | None = None) -> None:
        conn = state.get('jobs_conn')
        if conn is None:
            return
        if problem := retry_token_problem(with_token):
            notify_error(problem)
            return
        # Plain Retry sends the token as the transfer's last start did; Retry with token sends it.
        token = vast.token_was_sent(st) if with_token is None else with_token
        try:
            await run.io_bound(vast.retry_transfer, st['id'], conn, token)
        except Exception as e:  # noqa: BLE001
            notify_vast_error(e, card=state['shown'])
            return
        follow_job(st['id'], f'To vast.ai: {st.get("title") or st["id"]}', conn)
        await load_jobs()

    async def forget(st: dict) -> None:
        conn = state.get('jobs_conn')
        if conn is None:
            return
        try:
            await run.io_bound(vast.forget_transfer, st['id'], conn)
        except Exception as e:  # noqa: BLE001
            notify_vast_error(e, card=state['shown'])
        await load_jobs()

    # ======================================================================== command prompt
    # shell['conn'] is the instance the prompt was last shown for: a typed command runs there or nowhere.
    shell: dict = {'run': None, 'output': ShellOutput(shell_log.max_lines), 'hpos': None, 'draft': '', 'conn': None}
    # hpos: the place in the history while the arrow keys walk it, else None. The history is shared by all tabs, so a
    # place kept as "the end" would be wrong once another tab ran a command.

    def shell_folder() -> str:
        conn = shell['conn']
        return SHELL['cwd'].get(conn.key, '/workspace') if conn else '/workspace'

    def render_shell(adopt: bool = True) -> None:
        """Draw the prompt. ``adopt``: for the page's instance (render_attached: an attach, a detach, a Test, the
        page's start); False keeps the one it was shown for, so a command that finishes does not move the prompt to
        another instance without a word."""
        if adopt:
            shell['conn'] = state['shown']
        conn = shell['conn']
        running = shell['run'] is not None
        shell_cwd.text = f'{shell_folder()} $' if conn else 'not attached'
        shell_input.set_enabled(bool(conn))
        shell_run_btn.set_visibility(not running)
        shell_run_btn.set_enabled(bool(conn))
        shell_stop_btn.set_visibility(running)
        shell_input.props['placeholder'] = ('Type an answer for the running command (Enter sends it)' if running
                                            else 'nvidia-smi, ls -la, df -h, pip list | grep torch...')
        shell_input.update()

    def shell_enter() -> None:
        text = shell_input.value or ''
        if shell['run'] is not None:
            shell['run'].send(text)
            shell_input.value = ''
            return
        if text.strip():
            run_shell(text)

    def shell_history(step: int) -> None:
        hist = SHELL['history']
        if not hist or shell['run'] is not None:
            return
        if shell['hpos'] is None:
            shell['draft'] = shell_input.value or ''
        pos = len(hist) if shell['hpos'] is None else min(shell['hpos'], len(hist))
        pos = max(0, min(len(hist), pos + step))
        shell['hpos'] = pos if pos < len(hist) else None
        shell_input.value = hist[pos] if pos < len(hist) else shell['draft']

    def run_shell(command: str) -> None:
        command = command.strip()
        if not command or shell['run'] is not None:
            return
        now = vast.attached()
        if refusal := shell_refusal(shell['conn'], now):
            # The prompt keeps showing the instance it showed (like the attached card above it) until the page is
            # reloaded or Test redraws both: a second Enter must not run the same command on the other instance.
            shell_log.push(refusal)
            render_shell(adopt=False)
            return
        # The instance the prompt shows (``now`` is the same one, at its newest address if vast.ai moved it).
        conn = shell['conn'] = now
        if not conn:
            ui.notify('Attach an instance first', type='warning')
            return
        if command in {'clear', 'cls'}:
            clear_shell()
            shell_input.value = ''
            return
        hist = SHELL['history']
        if not hist or hist[-1] != command:
            hist.append(command)
            del hist[:-200]
        shell['hpos'] = None
        shell_input.value = ''
        shell_log.push(f'{shell_folder()} $ {command}')
        try:
            proc = vast.ShellRun(conn, command, shell_folder())
        except vast.VastError as e:
            shell_log.push(str(e))
            return
        shell['run'] = proc
        output = shell['output']

        def pump() -> None:
            try:
                for kind, text in proc.events():
                    output.put(kind, text)
            except Exception as e:  # noqa: BLE001
                proc.error = str(e)
                output.put('done', '')

        threading.Thread(target=pump, daemon=True, name='rulz-shell').start()
        render_shell(adopt=False)

    def drain_shell() -> None:
        lines, progress, finished = shell['output'].take()
        if lines:
            push_lines(shell_log, '\n'.join(lines))
        if progress is not None:
            shell_progress.text = progress
            shell_progress.set_visibility(bool(progress.strip()))
        if finished and (proc := shell['run']) is not None:
            shell['run'] = None
            shell_progress.set_visibility(False)
            SHELL['cwd'][proc.conn.key] = proc.cwd  # the folder it ended in, on the instance it ran on
            if proc.error:
                shell_log.push(f'[{proc.error}]')
            elif proc.stopped:
                shell_log.push('[stopped]')
            elif proc.code:
                shell_log.push(f'[exit code {proc.code}]')
            render_shell(adopt=False)
            shell_input.run_method('focus')

    def stop_shell() -> None:
        if (proc := shell['run']) is not None:
            threading.Thread(target=proc.stop, daemon=True).start()

    def clear_shell() -> None:
        shell_log.clear()
        shell_progress.set_visibility(False)

    def prompt_conn(nothing: str) -> vast.Conn | None:
        """The prompt's instance at its newest address, for Copy ssh command and Open terminal; None (after saying
        why) when another tab attached a different one or detached it, or nothing is attached."""
        now = vast.attached()
        if note := switched_note(shell['conn'], now, nothing):
            notify_error(note)
            return None
        if not now:
            ui.notify('Attach an instance first', type='warning')
        return now

    def copy_ssh() -> None:
        if conn := prompt_conn('nothing was copied'):
            ui.clipboard.write(vast.ssh_login_text(conn))
            ui.notify('ssh command copied', type='positive')

    async def open_terminal() -> None:
        if not (conn := prompt_conn('no terminal was opened')):
            return
        try:
            what = await run.io_bound(vast.open_terminal, conn)
            notify_ok(f'Opened {what}')
        except Exception as e:  # noqa: BLE001
            notify_error(e)

    def show_live() -> None:
        """Between the list's refreshes: move the cards on with what a running Follow received (no ssh call here)."""
        conn = state.get('jobs_conn')
        if cards.shape is None or not state['shown'] or not state['jobs'] or conn is None:
            return
        if any(j.get('state') in ACTIVE_STATES and vast.watched_status(conn, j.get('id') or '')
               for j in state['jobs']):
            cards.show(with_live(state['jobs'], conn))

    async def auto_refresh() -> None:
        if state.get('jobs_inflight') is not None and state['jobs_inflight'] == state['jobs_ticket']:
            return  # a slow instance: do not stack a new ssh call every 5 s behind the one still running
        if any(j.get('state') in ACTIVE_STATES for j in state['jobs']):
            # Each reading of the list is an ssh login. While a Follow reports every running transfer (show_live shows
            # it), once in a while is enough: for a transfer someone started from another computer.
            if time.monotonic() - state['jobs_at'] < FOLLOWED_LIST_SECONDS \
                    and all_followed(state['jobs'], state.get('jobs_conn')):
                attached_elsewhere_shown()
                return
            await load_jobs(shared=True)

    async def init() -> None:
        render_key_box()
        render_attached(vast.attached())
        render_shell()
        render_basket()
        render_jobs()
        await gather_in(attached_box, load_instances(),
                        test_attached() if vast.attached() else asyncio.sleep(0))

    def page_closed() -> None:
        # The tab is gone for good (NiceGUI waited out its reconnect time): end its command, or the ssh session
        # keeps running a command nobody can see or stop.
        if (proc := shell['run']) is not None:
            shell['run'] = None
            threading.Thread(target=proc.stop, daemon=True).start()

    ui.context.client.on_delete(page_closed)
    on_switch_busy(lambda: 'A command is running in the command prompt. Reloading the page stops it.'
                   if shell['run'] is not None else '')
    ui.timer(0.01, init, once=True)
    ui.timer(5.0, auto_refresh)
    ui.timer(1.0, show_live)
    ui.timer(0.15, drain_shell)
