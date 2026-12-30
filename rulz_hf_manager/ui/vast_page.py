"""vast.ai page: attach an instance, collect models, send them straight from Hugging Face to the instance.

Also holds the "Send to vast.ai" dialog that My Hub and the file browser open, the setup kits saved from it, and the
way back: files of the instance saved to Hugging Face (``save_from_instance``).
"""

from __future__ import annotations

import asyncio
import posixpath
import re
import threading
import time
from collections import deque
from datetime import datetime, timezone

from nicegui import Client, run, ui

from .. import config, hub, kits, places, vast
from ..jobs import Job
from ..remote_agent import COMFY_DIRS
from . import follows
from .common import (SIZE_FORMAT_JS, KeySelectTable, OnceGuard, await_dialog, browse_url, confirm, delete_when_hidden,
                     fmt_date, fmt_duration, frame, log, masked_hint, notify_error, notify_ok, on_switch_busy, prompt,
                     public_warning, run_job, save_settings)
from .pickers import pick_remote_folder
from .places import PlacesBox, clash_text, count
from .repo_actions import _id_error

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


def in_page(action):
    """``action`` of a button in a card or list that is drawn anew, run in the page's own slot and not in the button's.
    That happens when any transfer changes state, or by the action itself (Test), also while it waits for the instance
    or for an answer: a question asked in the card would then close by itself (nothing happens, without a word), and
    what comes after the wait would fail."""
    async def run_it(*args, **kwargs) -> None:
        with ui.context.client.content:
            await action(*args, **kwargs)
    return run_it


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
    return (st.get('id'), s, st.get('title'), bool(total and s != 'done'), shows_message(st), st.get('error') or '',
            tuple((f['file'], f['error']) for f in (st.get('failed') or [])[:3]),
            vast.offers_token_retry(st), vast.token_was_sent(st),
            # A save: its Retry asks about the token and the target its ``st`` names.
            (st.get('token_kind'), str(st.get('target')), vast.verified_note(st), vast.not_saved(st), more_failed(st))
            if vast.is_upload(st) else None)


def more_failed(st: dict) -> int:
    """How many files of a save are not saved beside the three its card names. The instance lists only the first 50, so
    they are counted from the totals; that takes in the files it did not come to."""
    failed = len(st.get('failed') or [])
    if failed <= 3 and st.get('state') in ACTIVE_STATES or not failed:
        return 0
    if st.get('state') in ACTIVE_STATES:  # the rest may still be saved: only what failed so far
        return max(failed, int(st.get('failed_count') or 0)) - 3
    return max(0, max((st.get('files_total') or 0) - (st.get('files_done') or 0), failed) - min(failed, 3))


def shows_message(st: dict) -> bool:
    """Whether the card has a line saying what the instance does now: while it installs, and all through a save, which
    compares big files for minutes while the bar stands still."""
    s = st.get('state')
    return bool(st.get('message') and (s == 'installing' or (vast.is_upload(st) and s in ACTIVE_STATES)))


def state_word(st: dict) -> str:
    """The state on the card. A save is only called saved when every file was checked (``vast.upload_proven``)."""
    s = st.get('state') or '?'
    if vast.is_upload(st) and s == 'done':
        return 'saved' if vast.upload_proven(st) else 'not checked'
    return s


SAVE_PREFIX = 'From vast.ai: '


def follow_title(st: dict) -> str:
    return (SAVE_PREFIX if vast.is_upload(st) else 'To vast.ai: ') + str(st.get('title') or st['id'])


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
            fields = (*LIVE_FIELDS, 'message') if vast.is_upload(st) else LIVE_FIELDS
            st = {**st, **{k: live[k] for k in fields if k in live}}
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
    saved = vast.is_upload(st) and state_word(st) != 'not checked'
    bits = [f'{st.get("files_done", 0)}/{st.get("files_total", 0)} files' + (' saved' if saved else ''),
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
        upload = vast.is_upload(st)
        unproven = upload and s == 'done' and not vast.upload_proven(st)
        if unproven:
            icon, color = 'error', 'negative'
        elif upload and s == 'done' and vast.not_saved(st):  # not the plain green tick: something is not there
            icon, color = 'warning', 'warning'
        total = st.get('bytes_total') or 0
        ref = self.refs[st.get('id')] = {}
        with ui.column().classes('w-full gap-1 rz-box p-3'):
            with ui.row().classes('w-full items-center gap-2 no-wrap'):
                if s in ACTIVE_STATES:
                    ui.spinner(size='sm', color='primary')
                else:
                    ui.icon(icon, color=color)
                if upload:
                    ui.icon('upload').classes('rz-ic-muted').tooltip('From the instance to Hugging Face')
                ui.label(st.get('title') or st.get('id')).classes('font-medium ellipsis flex-1')
                ui.label(state_word(st).capitalize()).classes('text-xs rulz-muted whitespace-nowrap')
                if s in ACTIVE_STATES:
                    ui.button('Follow', icon='visibility', on_click=lambda: follow(st['id'], follow_title(st))) \
                        .props('flat dense no-caps size=sm').tooltip('Show its progress in the Activity panel')
                    ui.button('Cancel', icon='block', on_click=lambda: cancel(st)) \
                        .props('flat dense no-caps size=sm color=negative')
                else:
                    if s in {'error', 'stopped', 'cancelled'} or unproven:
                        ui.button('Retry', icon='replay', on_click=lambda: retry(st)) \
                            .props('flat dense no-caps size=sm') \
                            .tooltip('Check every file again and send what is missing' if upload else
                                     'Resume: files already there are skipped')
                    if vast.offers_token_retry(st):
                        ui.button('Retry with token', icon='key', on_click=lambda: retry(st, with_token=True)) \
                            .props('flat dense no-caps size=sm') \
                            .tooltip('This transfer ran without your Hugging Face token. Resume it with the token, '
                                     'for a private or gated repo.')
                    button = ui.button(icon='delete_outline', on_click=lambda: forget(st)) \
                        .props('flat round dense size=sm').tooltip('Remove from this list (files stay)')
                    button.props['aria-label'] = f'Remove {st.get("title") or st.get("id")} from the list'
            if total and s not in {'done'}:
                ref['bar'] = ui.linear_progress(value=transfer_progress(st), show_value=False) \
                    .props('rounded size=6px')
                ref['bar'].props['aria-label'] = f'Progress of {st.get("title") or st.get("id")}'
            ref['line'] = ui.label(transfer_line(st)).classes('text-xs rulz-muted rulz-mono w-full ' + (
                'break-words' if upload else 'ellipsis'))
            if shows_message(st):
                ref['msg'] = ui.label(st['message']).classes('text-xs rulz-muted')
            if unproven:
                ui.label('The instance says it is done, but not that every file was checked. Press Retry.') \
                    .classes('text-xs rz-err')
            if note := vast.verified_note(st):
                ui.label(note).classes('text-sm rz-ok')
            if st.get('error'):
                ui.label(st['error']).classes('text-xs rz-err whitespace-pre-line')
            failed = st.get('failed') or []
            for f in failed[:3]:
                # A save's reason is what the user has to act on: whole, not cut at the end of the line.
                ui.label(f'{f["file"]}: {f["error"]}').classes(
                    'text-xs rz-err rulz-mono ' + ('break-words w-full' if upload else 'ellipsis'))
            if upload and (more := more_failed(st)):
                ui.label(f'... and {more:,} more file{"" if more == 1 else "s"} not saved').classes('text-xs rz-err')
            if upload and s not in ACTIVE_STATES and (note := vast.not_saved(st)):
                with ui.row().classes('w-full items-start gap-2 no-wrap rz-warn'):
                    ui.icon('warning')
                    ui.label(note).classes('text-sm break-words min-w-0 whitespace-pre-line')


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
            ui.button(icon='close', on_click=lambda: dialog.submit(None)) \
                .props('flat round dense aria-label="Close"').tooltip('Close')
        ui.separator()
        with ui.row().classes('w-full items-center px-3 py-2 gap-1 no-wrap'):
            up_btn = ui.button(icon='arrow_upward', on_click=lambda: go(posixpath.dirname(state['path']) or '/')) \
                .props('flat round dense aria-label="Up one folder"').tooltip('Up one folder')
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
                ui.label(f'{hub.plural(n, "folder")} not shown: {"its name is" if n == 1 else "their names are"} not valid UTF-8.') \
                    .classes('text-xs rulz-muted p-2')

    ui.timer(0.05, lambda: go(state['path']), once=True)
    return await await_dialog(dialog)


# --------------------------------------------------------------------------------------------------
# Setup kits
# --------------------------------------------------------------------------------------------------

NO_KITS = ('A setup kit is a saved Send dialog (what to send, how, and where to): press "Save as kit" there, and on '
           'your next rental you send it all again from here.')
KIT_LAYOUTS = {'keep': "keeps the repo's folders", 'flat': 'files only, no folders', 'repo': 'a folder per repo',
               'cache': 'into the Hugging Face cache'}
# A commit, whole or shortened: a short one needs a letter and a digit, so that a branch named by a date is not one.
_COMMIT = re.compile(r'[0-9a-f]{40}|(?=[a-f]*[0-9])(?=[0-9]*[a-f])[0-9a-f]{7,39}')


def fixed_commit(source: vast.Source) -> str:
    """'fixed at commit abc1234' when the source names one commit, else '': such a source never gets newer files."""
    rev = source.revision or ''
    return f'fixed at commit {rev[:7]}' if _COMMIT.fullmatch(rev) else ''


def version_note(source: vast.Source) -> str:
    """What is to say about the version a source names ('' for the newest files of main). A name does not tell a
    branch from a tag, so neither word is used."""
    rev = source.revision or ''
    if fixed := fixed_commit(source):
        return fixed
    if rev.startswith('refs/pr/'):
        return f'pull request #{rev.removeprefix("refs/pr/")}'
    return f'version {rev}' if rev not in ('', 'main') else ''


def kit_source_text(source: vast.Source) -> str:
    """A source on a kit's card. Only a whole repo's label says what kind it is, so the others get it added."""
    notes = [] if source.whole else [hub.KIND_LABEL[source.kind].lower()]
    if not fixed_commit(source) and (version := version_note(source)):
        notes.append(version)  # a fixed commit has a line of its own
    return source.label + (f' ({", ".join(notes)})' if notes else '')


def kit_name_error(name: str, renaming: str = '') -> str | None:
    """Why the name will not do (None when it does). ``renaming``: the kit being renamed, which may keep its own."""
    try:
        name = kits.check_name(name)
    except ValueError as e:
        return str(e)
    if renaming and name.casefold() != renaming.casefold() and kits.get(name):
        return 'Another kit has this name.'
    return kits.TAKEN if kits.is_taken(name) else None


def kit_dest_text(kit: kits.Kit) -> str:
    if kit.dest:
        return kit.dest
    return "the instance's own HF_HOME" if kit.layout == 'cache' else 'no folder saved'


def kit_how_text(kit: kits.Kit) -> str:
    bits = [KIT_LAYOUTS[kit.layout]]
    if kit.include:
        bits.append(f'only {kit.include}')
    if kit.exclude:
        bits.append(f'skips {kit.exclude}')
    if n := len(kit.overrides):
        bits.append(f'{count(n, "file")} with a place of {"its" if n == 1 else "their"} own')
    return ' | '.join(bits)


def sentence(text: str) -> str:
    """With a full stop, so that the next sentence does not run into it."""
    return text if text.endswith(('.', '!', '?')) else f'{text}.'


def first_of(names: list[str], limit: int = 5) -> str:
    """The names on one line; of many only the first, and how many more there are."""
    more = len(names) - limit
    return ', '.join(names[:limit]) + (f' and {more} more' if more > 0 else '')


def listing_problem(e: BaseException) -> str:
    """In plain words, why a kit's files could not be listed when nothing says that they are gone."""
    status = getattr(getattr(e, 'response', None), 'status_code', None)
    if status == 401:
        return 'Your Hugging Face token was rejected (401). Check it in Settings.'
    if isinstance(e, ConnectionError) or (isinstance(e, hub.HTTP_TRANSPORT) and not isinstance(e, hub.HTTP_TIMEOUTS)):
        return 'Could not reach the Hugging Face Hub. Check your connection and try again.'
    if isinstance(status, int) and status >= 500:
        return f'The Hugging Face Hub has a problem right now ({status}). Try again in a little while.'
    return sentence(hub.friendly_error(e))


def kit_losses(sources: list[vast.Source], results: list) -> tuple[list[str], list[str], list[int]]:
    """What of a kit cannot be sent, from the listings (``results``: ``vast.list_kit_files``'s answer or an error for
    each source): the lines for what could not be checked, the lines for what is gone, and the positions of the
    sources that still have something to send."""
    problems, lines, rest = [], [], []
    for n, (s, found) in enumerate(zip(sources, results)):
        if isinstance(found, BaseException):
            if hub.is_gone(found):
                lines.append(f'{s.label}: {sentence(hub.friendly_error(found))} All of this item is left out.')
            else:
                problems.append(f'{s.label}: {listing_problem(found)}')
            continue
        rows, gone = found
        if gone:
            dirs = set(s.dirs)
            lines.append(f'{s.repo_id}: not there any more: '
                         + first_of([f'{p}/' if p in dirs else p for p in gone], 20))
        elif not rows:
            lines.append(f'{s.label}: there are no files there any more.')
        if rows and (s.whole or set(s.paths) - set(gone)):
            rest.append(n)
    return problems, lines, rest


def kit_dropped(old: list[vast.Source], new: list[vast.Source]) -> list[str]:
    """What the kit's ``old`` sources hold that the ``new`` ones do not, to be named before one replaces the other."""
    def key(s: vast.Source) -> tuple:
        return s.kind, s.repo_id, s.revision or 'main'

    whole = {key(s) for s in new if s.whole}
    paths: dict[tuple, set[str]] = {}
    dirs: dict[tuple, set[str]] = {}
    for s in new:
        paths.setdefault(key(s), set()).update(s.paths)
        dirs.setdefault(key(s), set()).update(s.dirs)

    def kept(k: tuple, path: str) -> bool:
        parts = path.split('/')
        return path in paths[k] or any('/'.join(parts[:i]) in dirs[k] for i in range(1, len(parts)))

    out = []
    for s in old:
        k = key(s)
        if k in whole:
            continue
        label = s.label + (f' ({note})' if (note := version_note(s)) else '')
        if k not in paths:
            out.append(label)
        elif s.whole:
            out.append(f'{label}: only a part of it stays')
        elif lost := [f'{p}/' if p in s.dirs else p for p in s.paths if not kept(k, p)]:
            out.append(f'{s.repo_id}: {first_of(lost)}')
    return out


# --------------------------------------------------------------------------------------------------
# Send dialog
# --------------------------------------------------------------------------------------------------

async def send_dialog(sources: list[vast.Source], on_started=None, kit: kits.Kit | None = None) -> None:
    """Choose where on the attached instance the sources go, and how; then start the transfer. ``kit``: a setup kit
    (``sources`` are its own) that fills in the folder, the layout and the filters; nothing is sent without Send."""
    if not sources:
        ui.notify('Select something first')
        return
    conn = vast.attached()
    if not conn:
        if kit is not None:  # the transfer list would lose its folder, layout and filters
            ui.notify('Attach an instance first, then send the kit.', type='warning')
            return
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
    # known: every listing that came back, also while nothing is planned; listing: set while no listing is on its way
    state: dict = {'listed': {}, 'known': {}, 'plan': None, 'info': None, 'dest_chosen': False, 'info_done': False,
                   'start_done': None, 'token_ticket': 0, 'listing': asyncio.Event()}
    full = list(sources)  # as they were handed in: "Go on with the rest" always shortens from these
    results: list = [None] * len(full)  # a kit's listings, kept for "Try again"
    if kit is not None:
        # The kit's folder counts as chosen. A cache kit without one takes this instance's HF_HOME when it is known.
        state.update(dest_chosen=bool(kit.dest), cache_picked=kit.layout == 'cache' and not kit.dest)
    once = OnceGuard()

    with ui.dialog() as dialog, ui.card().classes('rulz-card w-[760px] max-w-[96vw] gap-3'):
        with ui.row().classes('w-full items-center gap-2 no-wrap'):
            ui.icon('cloud_upload', size='sm', color='primary')
            ui.label('Send to vast.ai').classes('text-lg font-semibold')
            ui.space()
            ui.button(icon='close', on_click=lambda: dialog.submit(None)) \
                .props('flat round dense aria-label="Close"').tooltip('Close')

        with ui.column().classes('w-full gap-1 rz-box p-3'):
            if kit is not None:
                ui.label(f'Setup kit: {kit.name}').classes('text-sm font-semibold break-words')
            source_box = ui.column().classes('w-full gap-1')
            summary = ui.label('Listing files...').classes('text-sm font-medium mt-1')
        lost_box = ui.column().classes('w-full gap-1 rz-box p-3')
        lost_box.set_visibility(False)

        with ui.row().classes('w-full items-center gap-2 no-wrap'):
            ui.icon('dns').classes('rz-sec-icon')
            ui.label(conn.title).classes('font-medium ellipsis')
            inst_note = ui.label().classes('text-xs rulz-muted ellipsis')

        ui.label('Where on the instance').classes('text-sm font-semibold mt-1')
        with ui.row().classes('w-full items-center gap-2 no-wrap'):
            dest = ui.input(value=kit.dest if kit else (settings.vast_recent_dests or ['/workspace/models'])[0]) \
                .props('outlined dense').classes('flex-1 rulz-mono')
            ui.button('Browse...', icon='folder_open', on_click=lambda: browse()).props('flat no-caps')
        free_label = ui.label().classes('text-xs rulz-muted')
        chips = ui.row().classes('w-full gap-1')

        ui.label('How').classes('text-sm font-semibold mt-1')
        layout = ui.radio(vast.LAYOUTS, value=kit.layout if kit else settings.vast_layout
                          if settings.vast_layout in vast.LAYOUTS else 'keep').props('dense')
        example = ui.label().classes('text-xs rulz-muted rulz-mono break-all')

        with ui.expansion('Only some files', icon='filter_alt', value=bool(kit and (kit.include or kit.exclude))) \
                .classes('w-full rz-box').props('dense'):
            with ui.row().classes('w-full gap-2 no-wrap'):
                # debounce: the plan is rebuilt once typing pauses, not on every key (big repos have many files)
                include = ui.input('Only files matching', placeholder='*.safetensors, *.json',
                                   value=kit.include if kit else '') \
                    .props('outlined dense clearable stack-label debounce=350').classes('flex-1 rulz-mono')
                exclude = ui.input('Skip files matching', placeholder='*.bin, *.pt, onnx/*',
                                   value=kit.exclude if kit else '') \
                    .props('outlined dense clearable stack-label debounce=350').classes('flex-1 rulz-mono')
            ui.label('Patterns match the file name or its path in the repo, in any letter case. Files already on the '
                     'instance with the same size and checksum are skipped, so sending again only fetches what is '
                     'missing; a file of the same size whose content differs is replaced. Bucket files are compared '
                     'by size only.') \
                .classes('text-xs rulz-muted')

        chosen_places = PlacesBox(kit.overrides if kit else [], lambda: places_changed())
        state['places_kept'] = dict(chosen_places.chosen)  # as the kit has them

        warn = ui.row().classes('w-full items-center gap-2 rz-warn no-wrap')
        warn.set_visibility(False)
        with ui.row().classes('w-full items-center gap-2 no-wrap'):
            token_icon = ui.icon('hourglass_top').classes('rz-ic-muted')
            token_label = ui.label('Checking whether your Hugging Face token is needed...').classes('text-sm')
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Save as kit', icon='bookmark_add', on_click=lambda: once.run('kit', save_as_kit, grace=0)) \
                .props('flat no-caps').classes('mr-auto') \
                .tooltip('Keep what is sent, how and where to under a name, for your next rental')
            if kit is None:  # the transfer list keeps only what to send: a kit's folder and filters would be lost
                ui.button('Add to transfer list', icon='playlist_add',
                          on_click=lambda: once.run('basket', to_basket, grace=0)).props('flat no-caps')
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

    def draw_sources() -> None:
        source_box.clear()
        with source_box:
            for s in sources[:8]:
                with ui.row().classes('w-full items-center gap-2 no-wrap'):
                    ui.icon(hub.KIND_ICON[s.kind]).classes('rz-kind-icon')
                    ui.label(s.label).classes('text-sm rulz-mono ellipsis min-w-0')
                    if kit is not None and (note := version_note(s)):
                        ui.label(note).classes('text-xs rz-warn whitespace-nowrap')
            if len(sources) > 8:
                ui.label(f'... and {len(sources) - 8} more').classes('text-xs rulz-muted')
                if kit is not None:  # a fixed version further down must not pass for the newest files
                    for s in sources[8:]:
                        if note := fixed_commit(s):
                            ui.label(f'{s.label}: {note}').classes('text-xs rz-warn break-words')

    draw_sources()

    def draw_lost(title: str, lines: list[str], action: tuple | None = None) -> None:
        """What of the kit cannot be sent. ``action``: (hint, button text, icon, what the button does)."""
        lost_box.clear()
        with lost_box:
            with ui.row().classes('w-full items-center gap-2 no-wrap rz-warn'):
                ui.icon('warning')
                ui.label(title).classes('text-sm font-medium')
            with ui.column().classes('w-full gap-1 max-h-40 overflow-auto no-wrap'):
                for line in lines:
                    ui.label(line).classes('text-xs rz-warn break-words w-full shrink-0')
            if action:
                hint, text, icon, handler = action
                with ui.row().classes('w-full items-center justify-end gap-2'):
                    ui.label(hint).classes('text-xs rulz-muted mr-auto')
                    ui.button(text, icon=icon, on_click=handler).props('outline no-caps')
        lost_box.set_visibility(True)

    def guard_places() -> None:
        """Escape or a click beside the dialog does not throw away places that no kit has: they can be the work of many
        minutes. Cancel does."""
        dialog.props(**{'add' if chosen_places.chosen != state['places_kept'] else 'remove': 'persistent'})

    def places_changed() -> None:
        guard_places()
        replan()

    async def to_basket() -> None:
        if n := len(chosen_places.chosen):
            them = 'it' if n == 1 else 'them'
            keep = (f'To keep {them}, choose another layout and then "Save as kit": a kit for the cache has no places.'
                    if layout.value == 'cache' else f'"Save as kit" keeps {them}.')
            if not await confirm('Add without the chosen places?', 'The transfer list keeps only what to send. The '
                                 f'{count(n, "place")} chosen under "Where each file goes" would be lost. {keep}',
                                 ok_label='Add without them'):
                return
        if not dialog.is_deleted:
            add_to_basket(sources)
            dialog.submit(None)

    def never_sendable(chosen: list[vast.Source], mode: str, texts: tuple[str, str], where: dict) -> str | None:
        """Why Send would stay off for these on any instance (None when it would not)."""
        # A source whose files are not known counts as empty: the layout's own rules still apply to it.
        listed = {n: state['known'].get(n, []) for n in range(len(chosen))}
        try:
            plan = vast.build_plan(chosen, mode, *map(vast.split_patterns, texts), listed=listed, overrides=where)
        except ValueError as e:
            return str(e)
        return clash_text(plan) or None

    async def save_as_kit() -> None:
        # What the dialog shows when the button is pressed: the sources left after "Go on", and these boxes.
        path, mode = (dest.value or '').strip(), layout.value
        chosen, texts = list(sources), (include.value or '', exclude.value or '')
        where = shown = dict(chosen_places.chosen)
        if not state['listing'].is_set():
            ui.notify('Listing the files first...')
        await state['listing'].wait()  # which files there are decides whether this can be sent at all
        if dialog.is_deleted:
            return
        if why := never_sendable(chosen, mode, texts, where):
            notify_error(why, prefix='This kit could not be sent, so it was not saved: ')
            return
        if mode == 'cache':
            # The instance's own HF_HOME, or a folder that only waits to be replaced by it, is not saved: the next
            # instance has its own.
            homes = [posixpath.normpath(h) for h in (state['info'] or {}).get('hf_home') or []]
            own = state['dest_chosen'] or path == settings.vast_cache_dest
            if not own or (path and posixpath.normpath(path) in homes):
                path = ''
        elif not path:
            notify_error('Choose where the files should go on the instance.')
            return
        # The places of a repo that is not in the kit ("Go on" left it out) go with it: they could never be used again.
        repos = {places.key(s.kind, s.repo_id, s.revision, '')[:3] for s in chosen}
        where = {k: d for k, d in where.items() if k[:3] in repos}
        hint = 'A kit is kept on this computer. It holds no token and no instance.'
        if mode == 'cache' and where:  # that layout has its own places
            hint += (f' The {count(len(where), "place")} chosen for single files will not be in it: this layout has '
                     'its own.')
            where = {}
        name = await prompt('Save as kit', 'Name of the kit', kit.name if kit else '', ok_label='Save', hint=hint,
                            validation=kit_name_error)
        if not name or dialog.is_deleted:
            return
        if old := kits.get(name):
            question = (f'There is a kit named "{old.name}" already, with {hub.plural(len(old.sources), "item")}. The new one has '
                        f'{hub.plural(len(chosen), "item")} and takes its place.')
            dropped = kit_dropped(old.sources, chosen)  # also after "Go on": the new list is the shorter one
            if n := len(places.as_table(old.overrides).keys() - where.keys()):
                dropped.insert(0, f'the place chosen for {count(n, "file")}')
            if dropped:
                more = [f'... and {len(dropped) - 10} more'] if len(dropped) > 10 else []
                question += '\n\nThe kit would no longer have:\n' + '\n'.join(dropped[:10] + more)
            if not await confirm('Replace the kit?', question, ok_label='Replace', ok_color='negative'):
                return
        if dialog.is_deleted:
            return
        try:
            kits.save(kits.Kit(name, chosen, mode, *texts, dest=path, overrides=places.as_list(where)))
        except (ValueError, OSError) as e:
            notify_error(e, prefix='Could not save the kit: ')
            return
        if mode != 'cache':  # (that kit has none of them)
            state['places_kept'] = shown
            guard_places()
        notify_ok(f'Saved the kit "{name}"')

    def use_hf_home() -> bool:
        """Fill in the instance's HF_HOME, once it is known: that is what the cache layout promises. When the instance
        did not say it, the box is emptied: the folder in it is one for the other layouts."""
        if not state['info_done']:
            return False
        homes = (state['info'] or {}).get('hf_home')
        state['before_cache'] = dest.value
        dest.value = homes[0] if homes else ''
        state['dest_chosen'] = False
        return True

    def leave_cache() -> None:
        """Another layout after the cache's: a folder that was filled in for the cache is no place for these files. Back
        to the one from before, else the last one that was used for files."""
        before = state.pop('before_cache', '')
        homes = (state['info'] or {}).get('hf_home') or []
        if state['dest_chosen'] or (dest.value or '') not in {'', settings.vast_cache_dest, *homes}:
            return
        caches = {settings.vast_cache_dest, *homes}
        dest.value = before if before and before not in homes else next(
            (p for p in settings.vast_recent_dests if p not in caches), '/workspace/models')
        ui.timer(0.01, check_space, once=True)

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
        # A kit's folder comes from another instance: say clearly when this one does not have it.
        new_here = kit is not None and not r.get('exists')
        free_label.text = (f'{hub.human_size(r["free"])} free there' if r.get('free') is not None else '') + \
            ('' if r.get('exists') else '  (this folder is not on this instance yet: it will be made)' if new_here
             else '  (the folder is created)')
        free_label.classes(remove='rulz-muted rz-warn', add='rz-warn' if new_here else 'rulz-muted')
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
        clash = clash_text(plan) if plan else ''
        msgs = []
        if plan and state.get('free') is not None and plan.total > state['free']:
            msgs.append(f'Needs {hub.human_size(plan.total)} but only {hub.human_size(state["free"])} is free there.')
        if clash:
            msgs.append(clash)
        if plan is not None and not plan.items:
            msgs.append('No file matches.')
        warn.clear()
        with warn:
            ui.icon('warning')
            ui.label(' '.join(msgs)).classes('text-sm')
        warn.set_visibility(bool(msgs))
        # Send waits for the token check too: until it is done, nobody knows whether the token should go.
        start_btn.set_enabled(bool(plan and plan.items) and not clash and not state.get('starting', False)
                              and 'send_token' in state and not waits_for_hf_home())

    def replan() -> None:
        if dialog.is_deleted or len(state['listed']) < len(sources):
            return
        try:
            plan = vast.build_plan(sources, layout.value, vast.split_patterns(include.value),
                                   vast.split_patterns(exclude.value), listed=state['listed'],
                                   overrides=chosen_places.chosen)
        except ValueError as e:
            state['plan'] = None
            chosen_places.show(None, cache=layout.value == 'cache')
            summary.text = str(e)
            start_btn.disable()
            return
        state['plan'] = plan
        chosen_places.show(plan, cache=layout.value == 'cache')
        skipped = f', {plan.skipped_by_filter} left out by the filter' if plan.skipped_by_filter else ''
        summary.text = f'{hub.plural(len(plan.items), "file")}, {hub.human_size(plan.total)}{skipped}'
        if plan.items:
            sample = max(plan.items, key=lambda i: i.size)
            example.text = f'e.g. {sample.repo}/{sample.path}  ->  ' + (
                posixpath.join(cache_hub_dir(dest.value, state['info']),
                               f'{sample.kind}s--{sample.repo.replace("/", "--")}', '...')
                if layout.value == 'cache' else posixpath.join(dest.value or '', sample.dest))
        update_warning()

    def on_layout(e) -> None:
        save_settings(undo=False, vast_layout=layout.value)
        if e.previous_value == 'cache':
            leave_cache()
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
            homes = (state['info'] or {}).get('hf_home') or []
            # A folder the kit filled in does not become the next normal Send's default, just as its layout does not.
            if kit is None or path != kit.dest and path not in homes:
                if mode == 'cache':
                    # Only a folder of the user's own is kept: the next instance has its own HF_HOME.
                    settings.vast_cache_dest = '' if path in homes else path
                try:
                    if mode == 'cache' and path in homes:  # nor is it a folder for the next files
                        config.save()
                    else:
                        vast.remember_destination(path)
                except OSError:  # the transfer runs: a settings file that cannot be written must not stop here
                    log.warning('Could not save the last destination', exc_info=True)
            state['started'] = True  # on_started runs after the dialog is gone, in the caller's slot (see the end)
            follow_started(client, st['id'], f'To vast.ai: {title}', conn)
            if not dialog.is_deleted:
                dialog.submit(True)
        finally:
            done.set()

    async def load() -> None:
        def cache_folder() -> bool:
            """The cache layout, picked before the instance answered or remembered from last time: its folder is
            HF_HOME, not the last folder of another layout. A cache folder used last time on purpose stays."""
            return layout.value == 'cache' and not state['dest_chosen'] and (
                state.get('cache_picked') or dest.value != settings.vast_cache_dest) and use_hf_home()

        async def info() -> None:
            # Read afresh, not taken from Attach or Test: free space and running transfers change. The rest of the
            # dialog does not wait for it.
            inst_note.text = 'Checking the instance...'
            try:
                state['info'] = await instance_info(conn)
            except Exception as e:  # noqa: BLE001
                state['info_done'] = True
                if not dialog.is_deleted:
                    if cache_folder():
                        replan()  # the example line
                    update_warning()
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
                bits.append(f'{hub.plural(i["running"], "transfer")} running')
            inst_note.text = ' | '.join(b for b in bits if b)
            render_chips(i)
            if cache_folder():
                await check_space()  # replans too
                return
            replan()  # the cache layout's example uses the instance's HF_HOME when the folder box is empty

        async def files() -> None:
            state['listing'].clear()
            try:
                await (list_all() if kit is None else list_of_kit())
            finally:
                state['listing'].set()

        async def list_all() -> None:
            # All sources at once: a transfer list of ten repos is ten Hub listings, not ten in a row.
            listings = await asyncio.gather(*(run.io_bound(vast.list_source_files, s) for s in sources),
                                            return_exceptions=True)
            if dialog.is_deleted:
                return
            for n, (s, r) in enumerate(zip(sources, listings)):
                if isinstance(r, BaseException):
                    summary.text = f'{s.repo_id}: {hub.friendly_error(r)}'
                    return
                state['listed'][n] = state['known'][n] = r
            replan()

        async def list_of_kit() -> None:
            # "Try again" asks only for what could not be checked: the rest has its answer.
            todo = [n for n, r in enumerate(results)
                    if r is None or isinstance(r, BaseException) and not hub.is_gone(r)]
            got = await asyncio.gather(*(run.io_bound(vast.list_kit_files, full[n]) for n in todo),
                                       return_exceptions=True)
            if dialog.is_deleted:
                return
            for n, r in zip(todo, got):
                results[n] = r
            state['known'] = {n: r[0] for n, r in enumerate(results) if not isinstance(r, BaseException)}
            problems, lines, rest = kit_losses(full, results)
            if problems:
                # Nothing is planned, so Send stays off; what is only unreachable must not be left out as if gone.
                summary.text = 'Could not check all of this kit.'
                draw_lost('Could not check this kit:', problems + lines,
                          ('Send stays off until this works.', 'Try again', 'refresh',
                           try_again))
                return
            if lines:
                # Nothing is planned, so Send stays off, until the user says to go on without what is gone.
                summary.text = 'Not all of this kit can be sent.' if rest else 'Nothing of this kit can be sent.'
                draw_lost('Not there any more, or no access:', lines,
                          ('Go on without that, or press Cancel.', 'Go on with the rest', 'arrow_forward',
                           lambda: go_on(lines, rest)) if rest else None)
                return
            lost_box.set_visibility(False)
            state['listed'] = dict(state['known'])
            replan()

        def check_token_again() -> None:
            state.pop('send_token', None)  # an answer for another list must not decide whether the token goes
            token_label.text = 'Checking whether your Hugging Face token is needed...'
            token_icon.name = 'hourglass_top'

        async def try_again() -> None:
            check_token_again()
            lost_box.set_visibility(False)
            summary.text = 'Listing files...'
            # Only the listing is guarded: the token check can take longer, and its button is there again before that.
            await gather_in(chips, once.run('retry', files, grace=0), token())

        async def go_on(lines: list[str], rest: list[int]) -> None:
            nonlocal sources
            check_token_again()  # a repo that is left out must not decide whether the token goes
            sources = [vast.without_paths(full[n], results[n][1]) for n in rest]
            state['listed'] = {i: results[n][0] for i, n in enumerate(rest)}
            state['known'] = dict(state['listed'])
            draw_lost('Left out of this send:', lines)
            draw_sources()
            replan()
            await token()

        async def token() -> None:
            # The token goes to the instance only for a private or gated repo; when that cannot be checked, it does
            # not go (Retry with token on the transfer's card sends it).
            state['token_ticket'] += 1
            ticket = state['token_ticket']
            have = bool(vast.hf_token())
            needed, failed = None, None
            if have:
                try:
                    needed, failed = await run.io_bound(vast.token_check, sources)
                except Exception:  # noqa: BLE001
                    needed, failed = None, sources[0].repo_id
            if dialog.is_deleted or ticket != state['token_ticket']:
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
    state['listing'].set()  # closed before the listing began: nothing may go on waiting for it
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


def follow_job(job_id: str, title: str, conn: vast.Conn | None = None) -> Job:
    """A job in the Activity panel that mirrors a transfer on the instance (one per transfer: pressing Follow on a
    transfer that is already followed does not open a second ssh watch)."""
    conn = conn or vast.attached()
    if (existing := follows.running(conn, job_id)) is not None:
        ui.notify('Already followed in the Activity panel')
        return existing

    saves = title.startswith(SAVE_PREFIX)

    def left_out(job: Job) -> None:
        for text in job.result.splitlines()[1:]:  # "NOT saved: ...", newer files or left out: not in the green message
            ui.notify(text, type='warning', multi_line=True, close_button=True, timeout=20000)

    return follows.start(job_id, title, conn, saves, lambda work: run_job(
        title, work, icon='cloud_upload', limited=False, after=left_out if saves else None,
        success=lambda job: f'Saved: {job.result.splitlines()[0]}' if saves else f'Sent: {job.result}'))


def follow_started(client: Client, job_id: str, title: str, conn: vast.Conn) -> None:
    """``follow_job`` for what ``client`` has just started, which can take a minute. When its tab was closed meanwhile,
    the transfer is followed all the same: its card and its alert do not need the tab."""
    if not client.is_deleted:
        with client:
            follow_job(job_id, title, conn)
    elif follows.running(conn, job_id) is None:
        follows.start(job_id, title, conn, title.startswith(SAVE_PREFIX))


# --------------------------------------------------------------------------------------------------
# Save from the instance: pick files there, choose where they go on Hugging Face, start
# --------------------------------------------------------------------------------------------------

SAVE_KINDS = ('model', 'dataset', 'bucket')
_last_save_folder: dict[str, str] = {}  # instance -> the folder its picker showed last (as long as the app runs)


def ticked_above(path: str, picked: dict[str, dict]) -> str:
    """The ticked folder that ``path`` is or lies in ('' when none): everything in it is saved with it."""
    at = path
    while at not in ('', '/'):
        if picked.get(at, {}).get('is_dir'):
            return at
        at = posixpath.dirname(at)
    return ''


def one_of_each(files: list[dict]) -> list[dict]:
    """The scanned files without the second copy of one that was ticked along with the folder it is in: the one that
    keeps the most of its folders stays."""
    best: dict[str, dict] = {}
    for f in files:
        if f['src'] not in best or len(f['rel']) > len(best[f['src']]['rel']):
            best[f['src']] = f
    return list(best.values())


def listing_rows(r: dict, hidden: bool) -> tuple[list[dict], list[str]]:
    """The picker's rows for a folder as the instance lists it, and what to say about the items not in them: a tick
    on "all" must not look as if it covered those."""
    base, notes = r.get('path') or '/', []
    dirs, files = r.get('dirs') or [], r.get('files') or []
    entries = [(d, True) for d in dirs] + [(f, False) for f in files]
    # A name that is not UTF-8 arrives with a replacement character in it: nothing on the instance is called that.
    odd = sum('\ufffd' in e['name'] for e, _ in entries) + int(r.get('unreadable') or 0)
    entries = [(e, is_dir) for e, is_dir in entries if '\ufffd' not in e['name']]
    unseen = 0 if hidden else sum(e['name'].startswith('.') for e, _ in entries)
    rows = [{'path': posixpath.join(base, e['name']), 'name': e['name'], 'is_dir': is_dir,
             'modified': _stamp(e.get('mtime')), **({} if is_dir else {'size': e.get('size') or 0})}
            for e, is_dir in entries if hidden or not e['name'].startswith('.')]
    if r.get('more'):
        notes.append('This folder has too many items to show them all. To save everything in it, go up and tick the '
                     'folder itself.')
    if unseen:
        notes.append(f'{hub.plural(unseen, "hidden item")} here {"is" if unseen == 1 else "are"} not shown.')
    if odd:
        notes.append(f'{hub.plural(odd, "item")} cannot be saved: {"its name is" if odd == 1 else "their names are"} not valid UTF-8.')
    return rows, notes


async def pick_vast_items(conn: vast.Conn) -> tuple[list[str], bool] | None:
    """Tick files and folders on ``conn``'s instance, in as many folders as needed: (their full paths, whether hidden
    files are wanted too), None when it was closed."""
    state: dict = {'path': '', 'hidden': False, 'ticket': 0, 'listing': None}
    picked: dict[str, dict] = {}  # path -> its row; ticks stay when another folder is opened

    with ui.dialog() as dialog, \
            ui.card().classes('rulz-card w-[980px] max-w-[96vw] h-[82vh] p-0 gap-0 column no-wrap'):
        with ui.row().classes('w-full items-center px-4 py-3 gap-2 no-wrap'):
            ui.icon('dns', size='sm', color='primary')
            ui.label('Pick what to save').classes('text-lg font-semibold whitespace-nowrap')
            ui.label(conn.title).classes('text-sm rulz-muted ellipsis min-w-0')
            ui.space()
            ui.button(icon='close', on_click=lambda: dialog.submit(None)) \
                .props('flat round dense aria-label="Close"').tooltip('Close')
        ui.separator()
        with ui.column().classes('w-full flex-1 p-3 gap-2 overflow-hidden no-wrap min-h-0'):
            with ui.row().classes('w-full items-center no-wrap gap-1'):
                up_btn = ui.button(icon='arrow_upward', on_click=lambda: go(posixpath.dirname(state['path']) or '/')) \
                    .props('flat round dense aria-label="Up one folder"').tooltip('Up one folder')
                path_input = ui.input().props('dense outlined').classes('flex-1 rulz-mono')
                path_input.on('keydown.enter', lambda: go(path_input.value or '/'))
                ui.button(icon='refresh', on_click=lambda: go(state['path'])) \
                    .props('flat round dense aria-label="Read this folder again"').tooltip('Read this folder again')
            with ui.row().classes('w-full items-center gap-3'):
                search = ui.input(placeholder='Filter...').props('dense outlined clearable debounce=250') \
                    .classes('w-60')
                ui.checkbox('Hidden files too', on_change=lambda e: on_hidden(e.value)).classes('text-sm') \
                    .tooltip('Files and folders whose name starts with a dot: shown here, and saved with their folder')
                ui.label('A ticked folder is saved with everything in it.').classes('text-xs rulz-muted')
            note = ui.label().classes('text-xs rz-warn')
            note.set_visibility(False)
            columns = [
                {'name': 'name', 'label': 'Name', 'field': 'name', 'align': 'left', 'sortable': True},
                {'name': 'size', 'label': 'Size', 'field': 'size', 'align': 'right', 'sortable': True,
                 ':format': SIZE_FORMAT_JS},
                {'name': 'modified', 'label': 'Modified', 'field': 'modified', 'align': 'left', 'sortable': True},
            ]
            table = KeySelectTable(columns=columns, rows=[], row_key='path', selection='multiple',
                                   pagination={'rowsPerPage': 0}) \
                .props('flat dense virtual-scroll binary-state-sort') \
                .classes('w-full flex-1 rulz-table rz-fill-table')
            table.bind_filter_from(search, 'value')
            # As in pick_local: walk up to the component that listens for 'enter', the virtual scroll is in between.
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
            table.on('enter', lambda e: go(e.args['path']) if e.args['is_dir'] else toggle(e.args['path']))
        ui.separator()
        chips = ui.row().classes('w-full items-center px-4 pt-2 gap-1')
        with ui.row().classes('w-full items-center px-4 py-3 gap-2 no-wrap'):
            status = ui.label().classes('text-sm rulz-muted ellipsis flex-1 min-w-0')
            ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat')
            next_btn = ui.button('Next', icon='arrow_forward', on_click=lambda: finish())

    def show_picked() -> None:
        size = sum(r.get('size') or 0 for r in picked.values())
        dirs = sum(1 for r in picked.values() if r['is_dir'])
        status.text = (f'{len(picked)} ticked' + (f' ({hub.plural(dirs, "folder")})' if dirs else '') +
                       (f', {hub.human_size(size)} in files' if size else '')) if picked else 'Nothing ticked'
        next_btn.set_enabled(bool(picked))
        chips.clear()
        with chips:
            for path, row in list(picked.items())[:12]:
                ui.chip(row['name'] + ('/' if row['is_dir'] else ''), icon='close',
                        on_click=lambda p=path: untick(p)).props('clickable outline dense').classes('text-xs') \
                    .tooltip(f'{path}: click to untick')
            if len(picked) > 12:
                ui.label(f'... and {len(picked) - 12} more').classes('text-xs rulz-muted')
            if len(picked) > 1:
                ui.button('Untick all', on_click=lambda: (picked.clear(), show_ticks())).props('flat dense size=sm')

    def show_ticks() -> None:
        with table.same_rows():
            table.selected[:] = [r for r in table.rows if r['path'] in picked]
            table.update()
        show_picked()

    def on_tick(_=None) -> None:
        ticked = {r['path'] for r in table.selected}
        for r in table.rows:
            if r['path'] in ticked:
                picked.setdefault(r['path'], r)
            else:
                picked.pop(r['path'], None)
        show_picked()

    def untick(path: str) -> None:
        picked.pop(path, None)
        show_ticks()

    def toggle(path: str) -> None:
        row = next((r for r in table.rows if r['path'] == path), None)
        if row is None:
            return
        if path in picked:
            del picked[path]
        else:
            picked[path] = row
        show_ticks()

    table.on_select(on_tick)

    def show_listing() -> None:
        r = state['listing']
        if r is None:
            return
        rows, notes = listing_rows(r, state['hidden'])
        if above := ticked_above(state['path'], picked):
            notes.insert(0, f'{above} is ticked: everything in this folder is saved with it.')
        if r.get('error'):
            notes = [r['error']]
        note.text = ' '.join(notes)
        note.set_visibility(bool(notes))
        table.update_rows(rows)
        show_ticks()

    def on_hidden(value: bool) -> None:
        state['hidden'] = value
        show_listing()

    async def go(path: str) -> None:
        if dialog.is_deleted:  # a late click or the first timer after the picker was closed
            return
        state['ticket'] += 1
        ticket = state['ticket']
        table.set_loading(True)
        try:
            # Always with the hidden ones: how many are not shown is said.
            r = await run.io_bound(lambda: vast.Remote(conn).call('ls', timeout=45, path=path.strip(), hidden=True))
        except Exception as e:  # noqa: BLE001
            if ticket == state['ticket'] and not dialog.is_deleted:
                table.set_loading(False)
                path_input.value = state['path']
                notify_vast_error(e)
            return
        if ticket != state['ticket'] or dialog.is_deleted:  # a newer go(), or the picker was closed meanwhile
            return
        table.set_loading(False)
        state['path'], state['listing'] = r.get('path') or path, r
        path_input.value = state['path']
        up_btn.set_enabled(state['path'] != '/')
        if not r.get('error'):
            _last_save_folder[conn.key] = state['path']
        show_listing()

    def finish() -> None:
        if picked:
            dialog.submit((list(picked), state['hidden']))

    show_picked()
    ui.timer(0.05, lambda: go(_last_save_folder.get(conn.key, '')), once=True)  # '': /workspace, or the home folder
    return await await_dialog(dialog)


def save_title(paths: list[str]) -> str:
    first = posixpath.basename(paths[0].rstrip('/')) or paths[0]
    return first if len(paths) == 1 else f'{first} and {len(paths) - 1} more'


def own_targets() -> tuple[str, list[hub.RepoRow], str]:
    """(the user's name, the models, datasets and buckets of the user and their organizations, newest first, what could
    not be listed). Blocking."""
    ident = hub.whoami()
    if not ident:
        return '', [], 'No Hugging Face token is configured: add one in Settings to see your repos here.'

    def listing(namespace: str) -> list[hub.RepoRow] | Exception:
        try:
            return hub.list_namespace(namespace, SAVE_KINDS)
        except Exception as e:  # noqa: BLE001  (one organization must not hide the rest)
            return e
    rows, failed = [], []
    for namespace, found in zip(ident.namespaces, hub.each(listing, ident.namespaces)):
        if isinstance(found, Exception):
            failed.append(f'{namespace} ({hub.friendly_error(found)})')
        else:
            rows += found
    rows.sort(key=lambda r: r.updated.timestamp() if r.updated else 0.0, reverse=True)
    return ident.name, rows, f'Could not list: {", ".join(failed)}' if failed else ''


def target_from_text(text: str) -> tuple[str, str, str]:
    """(kind, repo id, folder) of a pasted link or id. Raises ValueError with a message for the user. Blocking."""
    kind, repo_id, path = hub.parse_location(text)
    if kind is None:
        kind = hub.detect_kind(repo_id)
    if kind not in SAVE_KINDS:
        raise ValueError('Files cannot be saved to a Space. Pick a model, a dataset or a bucket.')
    if rev := hub.parse_revision(text, kind):
        raise ValueError(f'This link is for the branch "{rev}". Files can only be saved to the main branch.')
    path = path.strip('/')
    if path and (hub.bucket_path_is_folder(repo_id, path) is False if kind == 'bucket'
                 else hub.link_route(text) in hub.FILE_ROUTES):
        path = posixpath.dirname(path)  # a link to a file: the folder it is in
    return kind, repo_id, path


async def save_from_instance(conn: vast.Conn, on_started=None) -> None:
    """Pick files on ``conn``'s instance and have it save them to Hugging Face."""
    if picked := await pick_vast_items(conn):
        await save_dialog(conn, *picked, on_started=on_started)


async def save_dialog(conn: vast.Conn, paths: list[str], hidden: bool = False, on_started=None) -> None:
    """Choose where on Hugging Face the ticked ``paths`` of the instance go; then start the save. Everything it shows
    was looked up for exactly what is chosen now: whatever changes makes Save wait for the new answers, and takes back
    the ticks for a public target and for Replace."""
    client = ui.context.client  # the page: what start() shows must not hang on the dialog, which can be closed first
    last = config.get().vast_upload_target
    # files / left: what the scan found; plan: {'items', 'existing', 'folder'} for the target and folder shown now
    # private: 'asking' until the lookup ends; token: the kind the dialog names, None until it was checked
    # listed_at, hidden: when the files were listed, and whether with the hidden ones
    # folder_of: (target, folder) of a folder the dialog itself filled in: it goes when another target is chosen
    state: dict = {'files': None, 'left': {}, 'listed_at': None, 'hidden': False, 'scan_ticket': 0,
                   'folder_of': ((last.get('kind'), last.get('repo')), str(last.get('folder') or '')),
                   'target': None, 'private': 'asking', 'target_ticket': 0,
                   'plan': None, 'plan_ticket': 0, 'plan_error': '', 'token': None, 'token_problem': '',
                   'token_ticket': 0, 'starting': False, 'checking': False, 'start_done': None, 'name': ''}
    once = OnceGuard()

    with ui.dialog() as dialog, \
            ui.card().classes('rulz-card w-[760px] max-w-[96vw] max-h-[94vh] p-0 gap-0 column no-wrap'):
        with ui.row().classes('w-full items-center px-4 py-3 gap-2 no-wrap'):
            ui.icon('upload', size='sm', color='primary')
            ui.label('Save to Hugging Face').classes('text-lg font-semibold')
            ui.space()
            ui.button(icon='close', on_click=lambda: dialog.submit(None)) \
                .props('flat round dense aria-label="Close"').tooltip('Close')
        ui.separator()
        # The middle scrolls: Save, and what it waits for, stay in view.
        with ui.column().classes('w-full flex-auto min-h-0 overflow-auto no-wrap px-4 py-3 gap-3'):
            with ui.column().classes('w-full gap-1 rz-box p-3'):
                with ui.row().classes('w-full items-center gap-2 no-wrap'):
                    ui.icon('dns').classes('rz-ic-muted')
                    ui.label(conn.title).classes('font-medium ellipsis')
                for p in paths[:6]:
                    ui.label(p).classes('text-sm rulz-mono ellipsis w-full')
                if len(paths) > 6:
                    ui.label(f'... and {len(paths) - 6} more').classes('text-xs rulz-muted')
                summary = ui.label().classes('text-sm font-medium mt-1')
                left_box = ui.column().classes('w-full gap-1 max-h-40 overflow-auto no-wrap')
                hidden_box = ui.checkbox('Save hidden files too (names starting with a dot)', value=hidden,
                                         on_change=lambda: scan()).props('dense').classes('text-sm')

            ui.label('Where on Hugging Face').classes('text-sm font-semibold mt-1')
            with ui.row().classes('w-full items-center gap-2'):  # wraps: in a narrow window the box keeps its width
                target_select = ui.select({}, label='Your models, datasets and buckets', with_input=True,
                                          on_change=lambda e: on_select(e.value)) \
                    .props('outlined dense options-dense loading').classes('flex-1 min-w-[260px]')
                ui.button('New private bucket...', icon='add', on_click=lambda: once.run('bucket', new_bucket)) \
                    .props('flat no-caps').classes('whitespace-nowrap')
            with ui.row().classes('w-full items-center gap-2 no-wrap'):
                paste = ui.input(placeholder='or a link or id, e.g. buckets/user/name') \
                    .props('outlined dense').classes('flex-1 rulz-mono')
                ui.button('Use', on_click=lambda: once.run('paste', use_pasted)).props('flat no-caps')
            paste.on('keydown.enter', lambda: once.run('paste', use_pasted))
            targets_note = ui.label().classes('text-xs rulz-muted')
            targets_note.set_visibility(False)
            target_box = ui.row().classes('w-full items-center gap-2 no-wrap rz-box px-3 py-2')
            public_box = ui.column().classes('w-full gap-1 rz-box p-3')
            with public_box:
                with ui.row().classes('w-full items-center gap-2 no-wrap rz-warn'):
                    ui.icon('public')
                    public_text = ui.label().classes('text-sm')
                public = ui.checkbox('', on_change=lambda: update()).props('dense').classes('text-sm')
            public_box.set_visibility(False)
            with ui.row().classes('w-full items-center gap-2 no-wrap'):
                # debounce: each new folder is looked up; leaving the box sends what was typed last at once
                folder = ui.input('Folder there', value=str(last.get('folder') or ''),
                                  placeholder='empty: the top folder') \
                    .props('outlined dense stack-label debounce=600').classes('flex-1 rulz-mono')
                ui.button('Browse...', icon='folder_open', on_click=lambda: once.run('browse', browse)) \
                    .props('flat no-caps')
            example = ui.label().classes('text-xs rulz-muted rulz-mono break-all')

            taken_box = ui.column().classes('w-full gap-1 rz-box p-3')
            with taken_box:
                taken = ui.label().classes('text-sm')
                replace = ui.checkbox('Replace the files there that are different').props('dense').classes('text-sm')
            taken_box.set_visibility(False)

            with ui.row().classes('w-full items-start gap-2 no-wrap'):
                token_icon = ui.icon('hourglass_top').classes('rz-ic-muted')
                token_label = ui.label('Checking your token...').classes('text-sm flex-1')
                ui.button('Settings', icon='open_in_new', on_click=lambda: ui.navigate.to('/settings', new_tab=True)) \
                    .props('flat dense no-caps size=sm')
            bucket_note = ui.label('A bucket keeps no earlier version, and a file that arrives there while this is '
                                   'uploading can be replaced: do not save the same names into it from two places at once.') \
                .classes('text-xs rz-warn')
            bucket_note.set_visibility(False)
            ui.label('The instance uploads the files itself and keeps going when you close this app. Its card then '
                     'says when every file was compared with its copy on the Hub: wait for that before you end the '
                     'rental. Only the files listed above are saved. For ticked folders the card says which '
                     'newer files are not; next to files you ticked one by one it does not look.') \
                .classes('text-xs rulz-muted')
        ui.separator()
        with ui.row().classes('w-full items-center justify-end px-4 py-3 gap-2 no-wrap'):
            hint = ui.label().classes('text-xs rulz-muted flex-1')
            again_btn = ui.button('Check again', icon='refresh', on_click=lambda: once.run('again', check_again)) \
                .props('flat no-caps').tooltip('Read the files, the place and your token again, for example after a '
                                               'change in Settings. The picked files and the place stay chosen.')
            ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat')
            save_btn = ui.button('Save', icon='upload', on_click=lambda: start())

    # Lookups outlive the dialog when it is closed: each callback below checks ``dialog.is_deleted`` before it
    # touches it.
    def waits_for() -> str:
        """What is missing before Save can be pressed ('' when nothing is)."""
        if state['starting']:
            return 'Starting...'
        if state['files'] is None:
            return 'The files are not read yet.'
        if not state['files']:
            return 'There is nothing to save.'
        if state['target'] is None:
            return 'Choose where to save.'
        if state['plan_error']:
            return ''  # said above
        if state['token_problem']:
            return ''
        if state['private'] == 'asking' or state['plan'] is None or state['token'] is None:
            return 'Checking...'
        if state['private'] is not True and public.value is not True:
            return 'Tick the box about public files first.'
        return ''

    def update() -> None:
        if dialog.is_deleted:
            return
        missing = waits_for()
        hint.text = missing
        save_btn.set_enabled(not missing and not state['plan_error'] and not state['token_problem'])
        again_btn.set_enabled(not state['starting'] and not state['checking'])
        bucket_note.set_visibility(bool(state['target']) and state['target'][0] == 'bucket')
        draw_example()

    def draw_example() -> None:
        plan = state['plan']
        example.classes(remove='rz-err rulz-muted', add='rz-err' if state['plan_error'] else 'rulz-muted')
        if state['plan_error']:
            example.text = state['plan_error']
        elif plan and state['target']:
            first = plan['items'][0]
            example.text = f'e.g. {first["src"]}  ->  {hub.hf_uri(*state["target"], first["dest"])}'
        else:
            example.text = ''

    # ---- the files
    async def scan() -> None:
        state['scan_ticket'] += 1
        ticket = state['scan_ticket']
        state.update(files=None, left={}, plan=None)
        public.value = False  # a yes was for the files it was given for
        summary.text = 'Reading the files on the instance...'
        left_box.clear()
        update()
        with_hidden = hidden_box.value is True
        try:
            found = await run.io_bound(vast.scan_instance, conn, paths, with_hidden)
        except Exception as e:  # noqa: BLE001
            if ticket == state['scan_ticket'] and not dialog.is_deleted:
                summary.text = f'Could not read the files: {error_text(e, vast.attached())} Press Check again.'
            return
        if ticket != state['scan_ticket'] or dialog.is_deleted:
            return
        files = one_of_each(found.get('files') or [])
        state.update(files=files, left=found.get('left_out') or {}, listed_at=found.get('at'), hidden=with_hidden)
        summary.text = f'{hub.plural(len(files), "file")}, {hub.human_size(sum(f["size"] for f in files))}'
        show_left_out(found.get('blocked') or [])
        await replan()

    def show_left_out(blocked: list[dict]) -> None:
        notes = [f'{b["path"]}: {b["why"]}' for b in blocked] + vast.left_out_notes(state['left'])
        left_box.clear()
        if not notes:
            return
        with left_box:
            with ui.row().classes('items-center gap-2 no-wrap rz-warn'):
                ui.icon('warning')
                ui.label('Left out, NOT saved:').classes('text-sm font-medium')
            for text in notes:
                ui.label(text).classes('text-xs rz-warn break-words w-full')

    # ---- the target
    def draw_target() -> None:
        target_box.clear()
        with target_box:
            if state['target'] is None:
                ui.icon('help_outline').classes('rz-ic-muted')
                ui.label('No place chosen yet.').classes('text-sm rulz-muted')
                return
            kind, repo_id = state['target']
            ui.icon(hub.KIND_ICON[kind]).classes('rz-kind-icon')
            ui.label(repo_id).classes('font-medium ellipsis min-w-0')
            ui.label(hub.KIND_LABEL[kind]).classes('text-xs rulz-muted')
            private = state['private']
            if private == 'asking':
                ui.spinner(size='xs')
            else:
                word, icon = {True: ('private', 'lock'), False: ('public', 'public')}.get(private, ('unknown', 'help'))
                with ui.element('span').classes('rz-vis' + (' private' if private is True else '')):
                    ui.icon(icon)
                    ui.label(word)
            ui.space()
            ui.button(icon='refresh', on_click=lambda: choose(kind, repo_id)) \
                .props('flat round dense size=sm aria-label="Look it up again"').tooltip('Look it up again')

    def typed_folder() -> str:
        return (folder.value or '').strip().strip('/')

    async def choose(kind: str, repo_id: str) -> None:
        state['target_ticket'] += 1
        ticket = state['target_ticket']
        state.update(target=(kind, repo_id), private='asking')
        owner, filled_in = state['folder_of']
        if owner != (kind, repo_id) and typed_folder() == filled_in.strip(' /'):
            # The folder of the last save (or of a pasted link) belongs to that place, not to this one.
            folder.value = ''
            state['folder_of'] = ((kind, repo_id), '')  # what is typed from here on is for this place
        public.value = False  # a yes was for the place it was given for
        public_box.set_visibility(False)
        key = f'{kind}:{repo_id}'
        target_select.value = key if key in target_select.options else None
        draw_target()
        update()

        async def privacy() -> None:
            private = await run.io_bound(vast.target_privacy, kind, repo_id)
            if ticket != state['target_ticket'] or dialog.is_deleted:
                return
            state['private'] = private
            if warning := public_warning(private, hub.KIND_LABEL[kind].lower()):
                public_text.text = warning
                public.text = ('I want these files to be public' if private is False
                               else 'Save there anyway, also when it is public')
            public_box.set_visibility(private is not True)
            draw_target()
            update()
        await gather_in(target_box.parent_slot.parent, privacy(), replan())

    async def on_select(key: str | None) -> None:
        if key and key != ':'.join(state['target'] or ()):
            await choose(*key.split(':', 1))

    async def use_pasted() -> None:
        text = (paste.value or '').strip()
        if not text:
            return
        try:
            kind, repo_id, path = await run.io_bound(target_from_text, text)
        except Exception as e:  # noqa: BLE001
            notify_error(e)
            return
        if dialog.is_deleted:
            return
        paste.value = ''
        if path:
            state['folder_of'] = ((kind, repo_id), path)
            folder.value = path
        await choose(kind, repo_id)

    async def new_bucket() -> None:
        owner = state['name']
        name = await prompt('New private bucket', 'Name (owner/name)', f'{owner}/' if owner else '',
                            ok_label='Create', validation=_id_error,
                            hint='A bucket is plain storage without a history. This one is private: only you (and your '
                                 'organization) can see it.')
        if not name or dialog.is_deleted:
            return
        try:
            await run.io_bound(hub.create_repo, 'bucket', name, True)
        except Exception as e:  # noqa: BLE001
            notify_error(e, prefix='Could not create the bucket: ')
            return
        if dialog.is_deleted:
            return
        notify_ok(f'Created the private bucket {name}')
        target_select.set_options({f'bucket:{name}': f'{name}  (Bucket, private)', **target_select.options})
        await choose('bucket', name)

    async def browse() -> None:
        if state['target'] is None:
            ui.notify('Choose where to save first', type='warning')
            return
        target = state['target']
        start = typed_folder()
        found = await pick_remote_folder(hub.open_fs(*target), start, 'Choose the folder to save into')
        if found is not None and not dialog.is_deleted and state['target'] == target:
            state['folder_of'] = (target, found)
            folder.value = found

    # ---- names there
    async def replan() -> None:
        """What each file will be called there, and which of those names are taken."""
        state['plan_ticket'] += 1
        ticket = state['plan_ticket']
        state.update(plan=None, plan_error='')
        replace.value = False  # a yes to Replace was for the files and the place it was given for
        taken_box.set_visibility(False)
        update()
        if not state['files'] or state['target'] is None:
            return
        files, (kind, repo_id), inside = state['files'], state['target'], typed_folder()

        def look() -> tuple[list[dict], dict[str, str]]:
            items = vast.upload_items(files, kind, inside)
            return items, vast.existing_files(kind, repo_id, [i['dest'] for i in items])
        try:
            items, existing = await run.io_bound(look)
        except Exception as e:  # noqa: BLE001
            if ticket == state['plan_ticket'] and not dialog.is_deleted:
                state['plan_error'] = str(e) or type(e).__name__
                update()
            return
        if ticket != state['plan_ticket'] or dialog.is_deleted:
            return
        state['plan'] = {'items': items, 'existing': existing, 'folder': inside}
        if existing:
            taken.text = (f'{len(existing):,} of the {len(items):,} names exist there already. Files that are the same '
                          'are skipped. One that is different stays as it is there, and yours is NOT saved, unless you '
                          'tick Replace. ' + ('A bucket keeps no earlier version.' if kind == 'bucket' else
                                              'The earlier version stays in the history of the repo.'))
            taken_box.set_visibility(True)
        update()

    folder.on_value_change(replan)

    # ---- the token
    async def check_token(force: bool = False) -> None:
        state['token_ticket'] += 1
        ticket = state['token_ticket']
        kind, problem = await run.io_bound(vast.upload_token_problem, force)
        if ticket != state['token_ticket'] or dialog.is_deleted:
            return
        state.update(token=kind, token_problem=problem)
        token_label.text = problem or vast.upload_token_note() + (
            ' It must be allowed to write to the place you choose.' if kind == 'limited' else '')
        token_label.classes(remove='rz-err rz-warn',
                            add='rz-err' if problem else 'rz-warn' if kind == 'normal' else '')
        token_icon.name = 'key_off' if problem else 'key'
        update()

    async def targets() -> None:
        try:
            name, rows, problem = await run.io_bound(own_targets)
        except Exception as e:  # noqa: BLE001
            name, rows, problem = '', [], f'Could not list your repos: {hub.friendly_error(e)}'
        if dialog.is_deleted:
            return
        state['name'] = name
        options = {f'{r.kind}:{r.id}': f'{r.id}  ({hub.KIND_LABEL[r.kind]}, {r.visibility})' for r in rows}
        chosen = ':'.join(state['target'] or ())
        # A bucket made here meanwhile is in the box already, and may be missing from the listing.
        target_select.set_options({**target_select.options, **options}, value=chosen if chosen in {
            **target_select.options, **options} else None)
        target_select.props(remove='loading')
        targets_note.text = problem
        targets_note.set_visibility(bool(problem))

    async def check_again() -> None:
        """Everything the dialog looked up, once more: a token added in Settings, or an ssh connection that is back,
        must not cost the user the ticks of the picker."""
        if state['starting'] or dialog.is_deleted:
            return
        state.update(checking=True, token=None, token_problem='')
        token_label.text = 'Checking your token...'
        token_label.classes(remove='rz-err rz-warn')
        token_icon.name = 'hourglass_top'
        target_select.props('loading')
        update()
        try:
            await gather_in(target_box.parent_slot.parent, scan(), targets(), check_token(True),
                            choose(*state['target']) if state['target'] else asyncio.sleep(0))
        finally:
            state['checking'] = False
            update()

    # ---- start
    async def start() -> None:
        plan, target = state['plan'], state['target']
        if waits_for() or state['plan_error'] or state['token_problem'] or not plan or not target:
            return  # also the second click of a double click
        if plan['folder'] != typed_folder():
            return  # typed on: the new folder is being looked up
        kind, repo_id = target
        title, public_ok, replacing = save_title(paths), public.value is True, replace.value is True
        left_out, listed_at, with_hidden = state['left'], state['listed_at'], state['hidden']
        state['starting'] = True
        done = state['start_done'] = asyncio.Event()
        update()
        try:
            while True:
                if vast.upload_token()[1] != state['token']:  # Settings changed in another tab: show it first
                    ui.notify('The token in Settings changed: look at the line about it, then press Save again.',
                              type='warning')
                    state['token'] = None
                    await check_token()
                    return
                try:
                    # To the instance and the place this dialog shows, never to whatever is attached or chosen later.
                    st = await run.io_bound(lambda: vast.start_upload(
                        plan['items'], kind, repo_id, title, conn, folder=plan['folder'], left_out=left_out,
                        replace=replacing, public_ok=public_ok, existing=plan['existing'], paths=paths,
                        hidden=with_hidden, listed_at=listed_at))
                    break
                except vast.UploadNeedsOk as e:  # it was private a moment ago, when the dialog looked
                    if dialog.is_deleted or public_ok or not e.public:
                        raise
                    if not await confirm('Save to a public place?', str(e), ok_label='Save anyway',
                                         ok_color='negative') or dialog.is_deleted:
                        return
                    public_ok = True
            try:
                vast.remember_upload_target(kind, repo_id, plan['folder'])
            except OSError:  # the save runs: a settings file that cannot be written must not stop here
                log.warning('Could not save the last place for saves', exc_info=True)
            state['started'] = True
            follow_started(client, st['id'], SAVE_PREFIX + title, conn)
            if not dialog.is_deleted:
                dialog.submit(True)
        except Exception as e:  # noqa: BLE001
            state['tried'] = True  # no answer in time does not mean that it did not start: the list will tell
            if not client.is_deleted:
                with client:  # the dialog may have been closed while the call ran
                    notify_vast_error(e, prefix='Could not start: ')
        finally:
            state['starting'] = False
            update()
            done.set()

    async def load() -> None:
        if dialog.is_deleted:  # closed within the first moments
            return
        kind, repo_id = last.get('kind'), last.get('repo')
        remembered = kind in SAVE_KINDS and isinstance(repo_id, str) and hub._ID_RE.match(repo_id)
        await gather_in(target_box.parent_slot.parent, scan(), targets(), check_token(),
                        choose(kind, repo_id) if remembered else asyncio.sleep(0))

    draw_target()
    update()
    ui.timer(0.05, load, once=True)
    await await_dialog(dialog)
    if state['start_done'] is not None:  # closed while Save still ran: it may start all the same
        await state['start_done'].wait()
    if (state.get('started') or state.get('tried')) and on_started:
        on_started()  # not from start(): what it creates (a timer) would die with the dialog


async def retry_save(st: dict, conn: vast.Conn) -> bool:
    """Start a save again after the checks of its first start: the token, and whether the target is private. Asks when
    the user has to agree to something (again); False when they did not. Raises when it cannot start."""
    problem = (await run.io_bound(vast.upload_token_problem))[1]
    if problem:
        raise vast.VastError(problem)
    public_ok = normal_token_ok = False
    while True:
        try:
            await run.io_bound(lambda: vast.retry_upload(st, conn, public_ok, normal_token_ok))
            return True
        except vast.UploadNeedsOk as e:
            if not await confirm('Retry this save?', str(e), ok_label='Retry anyway', ok_color='negative'):
                return False
            if (e.public and public_ok) or (e.normal_token and normal_token_ok) or not (e.public or e.normal_token):
                raise vast.VastError('Nothing was started.') from e  # asked for the same thing twice
            public_ok, normal_token_ok = public_ok or e.public, normal_token_ok or e.normal_token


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

    with frame('vast') as look:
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
                ui.button(icon='refresh', on_click=lambda: load_instances()) \
                    .props('flat round aria-label="Refresh the list from vast.ai"').tooltip('Refresh the list from vast.ai')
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
                        .props('flat round aria-label="Forget the key saved in this app"') \
                        .tooltip('Forget the key saved in this app')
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
            with ui.row().classes('w-full items-center gap-3 no-wrap rz-prompt-head'):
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
                if not new:  # the old look shows it on the same page as Send, the one main button there
                    shell_run_btn.props('outline')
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
                ui.button('Add', icon='add', on_click=lambda: add_pasted()).props('outline no-caps')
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

        # ------------------------------------------------------------------ setup kits
        with ui.card().classes('rulz-card w-full p-5 gap-3') as kits_card:
            with ui.row().classes('w-full items-center gap-3 no-wrap'):
                ui.icon('bookmarks').classes('rz-sec-icon')
                ui.label('Setup kits').classes('rz-title')
            # Many kits scroll in their box: the transfers below stay within reach.
            kits_box = ui.column().classes('w-full gap-2 max-h-[520px] overflow-auto no-wrap')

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

        # ------------------------------------------------------------------ save
        with ui.card().classes('rulz-card w-full p-5 gap-3') as save_card:
            with ui.row().classes('w-full items-center gap-3 no-wrap'):
                ui.icon('save').classes('rz-sec-icon')
                ui.label('Save from the instance').classes('rz-title')
                ui.space()
                ui.button('Pick files to save...', icon='upload', on_click=lambda: open_save()).props('outline no-caps')
            ui.label('Tick files and folders on the instance, such as outputs or a trained model: the instance uploads '
                     'them itself to a model, dataset or bucket of yours, then compares every file with its copy '
                     'there.').classes('text-sm rulz-muted')

        # ------------------------------------------------------------------ remote jobs
        with ui.card().classes('rulz-card w-full p-5 gap-3') as jobs_card:
            with ui.row().classes('w-full items-center gap-3 no-wrap'):
                ui.icon('downloading').classes('rz-sec-icon')
                ui.label('Transfers on the instance').classes('rz-title')
                ui.space()
                ui.button(icon='refresh', on_click=lambda: load_jobs()) \
                    .props('flat round aria-label="Refresh the transfers"').tooltip('Refresh')
            jobs_box = ui.column().classes('w-full gap-2')
            # Every card acts on the instance its list was loaded from (state['jobs_conn']), not on whatever is
            # attached when a button is pressed.
            cards = TransferCards(jobs_box, lambda job_id, title: follow_job(job_id, title, state.get('jobs_conn')),
                                  in_page(lambda st: cancel(st)),
                                  in_page(lambda st, with_token=None: retry(st, with_token)),
                                  in_page(lambda st: forget(st)))

        if new:  # the new look: the instance in the header, and three view tabs instead of one long page
            attached_box.move(head_line)
            attached_box.classes('rz-attached')
            view = 'send' if vast.attached() else 'connection'
            counts = look.frame.view_tabs([('send', 'Send'), ('prompt', 'Command prompt'), ('connection', 'Connection')],
                                          view, lambda k: panels.set_value(k), 'vast.ai')
            with ui.tab_panels(value=view, animated=False).classes('w-full rz-panels') as panels:
                for key, page_cards in (('send', (pick_card, kits_card, basket_card, save_card, jobs_card)),
                                        ('prompt', (prompt_card,)), ('connection', (instance_card,))):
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
                # The buttons go under the text before it gets narrower than this.
                with ui.column().classes('gap-0 flex-1 min-w-0').style('flex-basis: 260px; min-width: min(260px, 80%)'):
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
                              on_click=in_page(lambda: forget_host_key(conn))) \
                        .props('flat no-caps color=negative') \
                        .tooltip('Delete the host key saved for this instance, so ssh accepts the one it shows now')
                ui.button('Test', icon='network_check',
                          on_click=in_page(lambda: once.run('test', test_attached, grace=0))).props('flat no-caps')
                ui.button('Browse files', icon='folder_open', on_click=in_page(lambda: pick_vast_folder(
                    '/workspace', 'Files on the instance', conn=conn))).props('flat no-caps')
                ui.button('Save files', icon='upload', on_click=lambda: open_save()).props('flat no-caps') \
                    .tooltip('Upload files of the instance to Hugging Face')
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
        conn, info, asked = vast.attached(), None, (state['jobs_ticket'], time.monotonic(), time.perf_counter())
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

    async def jobs_from(conn: vast.Conn | None, info: dict | None, asked: tuple[int, float, float]) -> None:
        """Show the transfer list that came along with the instance's info (a second ssh login only for it takes over a
        second), or load it when anything about the list or the instance changed since ``asked`` (the list's ticket, and
        the time on two clocks: see ``Job.clock``)."""
        ticket, started, clock = asked
        now = vast.attached()
        if not info or 'jobs' not in info or ticket != state['jobs_ticket'] or not vast.same_instance(conn, now) \
                or attached_elsewhere_shown():
            await load_jobs()
            return
        state['jobs_ticket'] += 1
        vast.keep_jobs(now, started, info['jobs'])
        follows.heard(conn, info['jobs'], clock)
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
                        ui.label(inst.title).classes('w-full font-medium ellipsis')
                        bits = [inst.status or '?']
                        if inst.dollars_per_hour:
                            bits.append(f'${inst.dollars_per_hour:.3f}/h')
                        if inst.disk_gb:
                            bits.append(f'{inst.disk_gb:.0f} GB disk')
                        if inst.image:
                            bits.append(inst.image)
                        ui.label(' | '.join(bits)).classes('w-full text-xs rulz-muted ellipsis')
                    if conn and conn.instance_id == inst.id:
                        ui.badge('attached', color='positive')
                    else:
                        b = ui.button('Attach', icon='link',
                                      on_click=in_page(lambda i=inst: once.run(('attach', i.id), lambda: attach(i),
                                                                               grace=0))) \
                            .props('no-caps' if new else 'outline no-caps')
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
        asked = state['jobs_ticket'], time.monotonic(), time.perf_counter()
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
        asked = state['jobs_ticket'], time.monotonic(), time.perf_counter()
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
                        bits.append(hub.plural(r.downloads, 'download'))
                    if getattr(r, 'likes', None):
                        bits.append(hub.plural(r.likes, 'like'))
                    ui.label(' / '.join(bits)).classes('text-xs rulz-muted whitespace-nowrap')
                    button = ui.button(icon='folder_open', on_click=lambda r=r: ui.navigate.to(browse_url(kind, r.id))) \
                        .props('flat round dense size=sm').tooltip('Browse files (pick single files there)')
                    button.props['aria-label'] = f'Browse files of {r.id}'
                    button = ui.button(icon='add', on_click=lambda r=r: (add_to_basket([vast.Source(kind, r.id)]),
                                                                          render_basket())) \
                        .props('flat round dense size=sm').tooltip('Add the whole repo to the transfer list')
                    button.props['aria-label'] = f'Add {r.id} to the transfer list'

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
                    button = ui.button(icon='folder_open', on_click=lambda s=s: ui.navigate.to(
                        browse_url(s.kind, s.repo_id, rev=s.revision))) \
                        .props('flat round dense size=sm').tooltip('Browse files')
                    button.props['aria-label'] = f'Browse files of {s.repo_id}'
                    button = ui.button(icon='close', on_click=lambda s=s: (remove_from_basket(s), render_basket())) \
                        .props('flat round dense size=sm').tooltip('Remove')
                    button.props['aria-label'] = f'Remove {s.label} from the transfer list'

    async def send_basket() -> None:
        sent = list(BASKET)

        def started() -> None:
            remove_sent(sent)  # not BASKET.clear(): what was added while the dialog was open was not sent
            render_basket()
            ui.timer(1.5, load_jobs, once=True)
        await send_dialog(sent, on_started=started)
        render_kits()  # "Save as kit" in the dialog

    # ======================================================================== setup kits
    def render_kits() -> None:
        kits_box.clear()
        found, broken = kits.list_kits(), kits.unreadable()
        with kits_box:
            if not found:
                ui.label(NO_KITS).classes('text-sm rulz-muted')
            for kit in found:
                kit_row(kit)
            if broken:
                ui.label(f'{hub.plural(broken, "kit")} cannot be read (damaged, or saved by a newer version of this app). '
                         f'{"It stays" if broken == 1 else "They stay"} in the settings file.').classes('text-xs rz-warn shrink-0')

    def kit_row(kit: kits.Kit) -> None:
        name = kit.name
        # Wraps: in a narrow window the buttons go under the text.
        with ui.row().classes('w-full items-center gap-3 rz-box px-3 py-2 shrink-0'):
            with ui.column().classes('gap-0 flex-1 min-w-[220px]'):
                ui.label(name).classes('font-medium break-words w-full')
                for s in kit.sources[:3]:
                    ui.label(kit_source_text(s)).classes('text-xs rulz-mono break-words w-full')
                if len(kit.sources) > 3:
                    ui.label(f'... and {len(kit.sources) - 3} more ({len(kit.sources)} items)') \
                        .classes('text-xs rulz-muted') \
                        .tooltip(', '.join(s.label for s in kit.sources[3:13]) + (', ...' * (len(kit.sources) > 13)))
                fixed = [f'{s.repo_id}: {fixed_commit(s)}' for s in kit.sources if fixed_commit(s)]
                for line in fixed[:3]:
                    ui.label(line).classes('text-xs rz-warn break-words w-full')
                if len(fixed) > 3:
                    ui.label(f'... and {len(fixed) - 3} more fixed at a commit').classes('text-xs rz-warn')
                ui.label(f'To: {kit_dest_text(kit)}').classes('text-xs rulz-muted rulz-mono break-words w-full')
                ui.label(kit_how_text(kit)).classes('text-xs rulz-muted break-words w-full')
            with ui.row().classes('items-center gap-1 no-wrap'):
                # in_page: the list is drawn anew after each of these, and a dialog inside a row would go with it.
                def pressed(what: str, action):  # one at a time: the second click of a double click does nothing
                    return in_page(lambda: once.run((what, name), lambda: action(name), grace=0))
                ui.button('Send', icon='send', on_click=pressed('kit', send_kit))
                button = ui.button(icon='edit', on_click=pressed('rename', rename_kit)) \
                    .props('flat round dense size=sm').tooltip('Rename')
                button.props['aria-label'] = f'Rename {name}'
                button = ui.button(icon='delete_outline', on_click=pressed('delete', delete_kit)) \
                    .props('flat round dense size=sm').tooltip('Delete this kit')
                button.props['aria-label'] = f'Delete {name}'

    async def send_kit(name: str) -> None:
        kit = kits.get(name)  # as it is stored now: another tab may have changed it
        if kit is None:
            ui.notify('That kit is not there any more.', type='warning')
        else:
            await send_dialog(kit.sources, on_started=lambda: ui.timer(1.5, load_jobs, once=True), kit=kit)
        render_kits()

    async def rename_kit(name: str) -> None:
        new_name = await prompt('Rename kit', 'Name of the kit', name, ok_label='Rename',
                                validation=lambda v: kit_name_error(v, renaming=name))
        if not new_name or new_name == name:
            return
        try:
            if not kits.rename(name, new_name):
                ui.notify('That kit is not there any more.', type='warning')
        except (ValueError, OSError) as e:
            notify_error(e, prefix='Could not rename the kit: ')
        render_kits()

    async def delete_kit(name: str) -> None:
        if not await confirm('Delete this setup kit?', name, ok_label='Delete', ok_color='negative',
                             warning='Only the saved kit goes. No files are deleted.'):
            return
        try:
            kits.delete(name)
        except OSError as e:
            notify_error(e, prefix='Could not delete the kit: ')
        render_kits()

    async def open_save() -> None:
        async def go() -> None:
            conn = vast.attached()
            if note := switched_note(state['shown'], conn, 'nothing was opened'):
                notify_error(note)
                return
            if conn is None:
                ui.notify('Attach an instance first', type='warning')
                return
            await save_from_instance(conn, on_started=lambda: ui.timer(1.5, load_jobs, once=True))
        # In the page's own slot: the card with the button is drawn anew (Test, an error), and a dialog in it would go.
        with ui.context.client.content:
            await once.run('save', go)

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
                # Another tab may have asked for it, some time ago. Not known when: then it says nothing about a
                # transfer that was followed already.
                follows.heard(conn, state['jobs'], r.get('asked', float('-inf')))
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
                             ok_color='negative',
                             warning='Files already saved stay on the Hub; Retry sends the rest.' if vast.is_upload(st)
                             else 'Files already finished stay; Retry resumes the rest.'):
            return
        try:
            await run.io_bound(vast.cancel_transfer, st['id'], conn)
        except Exception as e:  # noqa: BLE001
            notify_vast_error(e, card=state['shown'])
        await load_jobs()

    async def retry(st: dict, with_token: bool | None = None) -> None:
        client = ui.context.client
        conn = state.get('jobs_conn')
        if conn is None:
            return
        if vast.is_upload(st):  # asks (public target, other token) before it starts: once at a time
            await once.run(('retry', st['id']), lambda: retry_the_save(st, conn))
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
        follow_started(client, st['id'], f'To vast.ai: {st.get("title") or st["id"]}', conn)
        if not client.is_deleted:
            await load_jobs()

    async def retry_the_save(st: dict, conn: vast.Conn) -> None:
        client = ui.context.client
        try:
            started = await retry_save(st, conn)
        except Exception as e:  # noqa: BLE001
            notify_vast_error(e, card=state['shown'])
            return
        if started:
            follow_started(client, st['id'], follow_title(st), conn)
            if not client.is_deleted:
                await load_jobs()

    async def forget(st: dict) -> None:
        conn = state.get('jobs_conn')
        if conn is None:
            return
        try:
            await run.io_bound(vast.forget_transfer, st['id'], conn)
            follows.forget(conn, st['id'])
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
        render_kits()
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
