"""Shared UI building blocks: page frame, theme, dialogs, formatting helpers."""

from __future__ import annotations

import asyncio
import logging
import posixpath
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from nicegui import Client, run, ui

from .. import APP_NAME, config, hub, unfinished
from ..jobs import Job, manager
from ..platform_utils import open_folder
from .theme import LOGO_DARK, LOGO_LIGHT, PageLook, choose_look

log = logging.getLogger('rulz_hf_manager')

# --------------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------------

def fmt_date(dt: datetime | None) -> str:
    if not dt:
        return ''
    if dt.tzinfo is not None:
        dt = dt.astimezone()
    return dt.strftime('%Y-%m-%d %H:%M')


def fmt_ago(dt: datetime | None) -> str:
    if not dt:
        return ''
    now = datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    s = max(0.0, (now - dt).total_seconds())  # a PC clock behind the Hub's: not "-300 s ago"
    for limit, div, unit in ((60, 1, 's'), (3600, 60, 'min'), (86400, 3600, 'h'), (86400 * 30, 86400, 'd'),
                             (86400 * 365, 86400 * 30, 'mo')):
        if s < limit:
            return f'{int(s // div)} {unit} ago'
    return f'{int(s // (86400 * 365))} y ago'


def fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f'{seconds}s'
    if seconds < 3600:
        return f'{seconds // 60}m {seconds % 60:02d}s'
    return f'{seconds // 3600}h {(seconds % 3600) // 60:02d}m'


SIZE_FORMAT_JS = ('(v, row) => (row && row.is_dir) || v === null || v === undefined ? "" : '
                  '(v < 1024 ? v + " B" : v < 1048576 ? (v/1024).toFixed(1) + " KB" : '
                  'v < 1073741824 ? (v/1048576).toFixed(1) + " MB" : v < 1099511627776 ? '
                  '(v/1073741824).toFixed(2) + " GB" : (v/1099511627776).toFixed(2) + " TB")')


def masked_hint(secret: str, empty: str = '') -> str:
    """What a key box shows instead of the saved key itself (which never goes to the browser)."""
    secret = (secret or '').strip()
    if not secret:
        return empty
    shown = f'{secret[:3]}...{secret[-4:]}' if len(secret) > 12 else '****'
    return f'Saved: {shown} (type a new one to replace it)'


def name_error(v: str) -> str | None:
    """Why ``v`` cannot be a file or folder name on the Hub (None when it can): the ``validation`` of a prompt."""
    try:
        hub.validate_name(v)
    except ValueError as e:
        return str(e)
    return None


def repo_privacy(summary: dict) -> bool | None:
    """True / False when the repo is known to be private / public, None when that is not known."""
    value = summary.get('private')
    return value if isinstance(value, bool) else None


def public_warning(private: bool | None, what: str = 'repo') -> str | None:
    """The warning shown before files go to a repo or bucket (``what``): none for a private one, and a warning when it
    is public or could not be checked (not knowing must not read as private)."""
    if private is True:
        return None
    if private is False:
        return f'This {what} is public: anyone can see these files.'
    return f'Could not check whether this {what} is public. If it is, anyone can see these files.'


def browse_url(kind: str, repo_id: str, path: str = '', rev: str | None = None) -> str:
    url = f'/browse/{kind}/{quote(repo_id)}'
    params = {k: v for k, v in (('path', path.strip('/')), ('rev', rev or '')) if v}
    return f'{url}?{urlencode(params)}' if params else url


def storage_url(kind: str, repo_id: str) -> str:
    return f'/storage/{kind}/{quote(repo_id)}'


# --------------------------------------------------------------------------------------------------
# Notifications & client-safe callbacks
# --------------------------------------------------------------------------------------------------

def notify_error(e: BaseException | str, prefix: str = '') -> None:
    msg = e if isinstance(e, str) else hub.friendly_error(e)
    ui.notify(f'{prefix}{msg}', type='negative', multi_line=True, close_button=True, timeout=10000)


def save_settings(undo: bool = True, **values: Any) -> bool:
    """Change settings and write the file. When it cannot be written (read-only, disk full, held by another program):
    say so and return False. With ``undo`` the old values come back, so the app does not go on with a token that is
    gone after a restart, or without one that is still in the file; without it the change holds until then."""
    settings = config.get()
    before = {k: getattr(settings, k) for k in values}
    for k, v in values.items():
        setattr(settings, k, v)
    try:
        config.save()
    except OSError as e:
        if undo:
            for k, v in before.items():
                setattr(settings, k, v)
        notify_error(e, prefix='Could not save the settings: ')
        return False
    return True


def notify_ok(msg: str) -> None:
    ui.notify(msg, type='positive')


def start_early(fn: Callable[..., Any], *args: Any) -> asyncio.Task:
    """Ask the Hub now, in a worker thread, for something the page needs in a moment. Its error is raised where the
    task is awaited; one nobody awaits is dropped silently."""
    task = asyncio.create_task(run.io_bound(fn, *args))
    task.add_done_callback(lambda t: t.cancelled() or t.exception())
    return task


def in_client(client: Client, fn: Callable[[], Any]) -> bool:
    """Run UI code for a specific browser tab from a background callback. Skips closed tabs, and those that lost their
    connection, maybe only for a moment: False then."""
    try:
        if client.is_deleted or not client.has_socket_connection:
            return False
        with client:
            fn()
    except Exception:
        log.debug('UI callback skipped', exc_info=True)
    return True


def when_connected(client: Client, fn: Callable[[], Any]) -> None:
    """``in_client``, but a tab that is away for a moment gets it when it is back."""
    waiting = [fn]

    def back() -> None:
        if waiting:
            in_client(client, waiting.pop())
    if not client.is_deleted and not client.has_socket_connection:
        client.on_connect(back)
    else:
        in_client(client, fn)


_repo_pages: dict[str, tuple[str, str, Callable[[], Any]]] = {}  # client id -> the repo it shows, and its refresh
_missed_change: set[str] = set()  # ids of clients that were away when their repo changed


def esc_was_used(client: Client) -> bool:
    """Whether something that lies on top (the new look's Activity panel) has just closed at this press of Esc."""
    return time.monotonic() - getattr(client, 'rz_esc_used', -1.0) < 0.5


def shows_repo(kind: str, repo_id: str, refresh: Callable[[], Any]) -> None:
    """The current tab shows this repo: ``refresh`` runs in it after a job that was started elsewhere changed it."""
    client = ui.context.client
    _repo_pages[client.id] = (kind, repo_id, refresh)

    def back() -> None:
        if client.id in _missed_change:
            _missed_change.discard(client.id)
            in_client(client, refresh)

    def gone() -> None:
        _repo_pages.pop(client.id, None)
        _missed_change.discard(client.id)
    client.on_connect(back)
    client.on_delete(gone)


def _in_repo_page(client: Client, fn: Callable[[], Any]) -> None:
    """``in_client`` for news of a change. A tab that is away for a moment is refreshed when it comes back: it would
    go on showing files that are gone."""
    if not in_client(client, fn) and client.id in _repo_pages:
        _missed_change.add(client.id)


def refresh_repo(kind: str, repo_id: str, but: Client | None = None) -> None:
    for client_id, (k, r, refresh) in list(_repo_pages.items()):
        if (k, r) == (kind, repo_id) and (client := Client.instances.get(client_id)) not in (None, but):
            _in_repo_page(client, refresh)


def run_job(title: str, fn: Callable[[Job], Any], *, icon: str = 'sync',
            success: str | Callable[[Job], str] | None = None,
            after: Callable[[Job], Any] | None = None, after_cancel: Callable[[Job], Any] | None = None,
            after_failed: Callable[[Job], Any] | None = None,
            limited: bool = True, stoppable: bool = False, dropped: Callable[[], Any] | None = None,
            redo: dict | None = None, no_retry: str = '', instead_of: Job | None = None,
            pinned: tuple[str | None, str] | None = None, changes: tuple[str, str] | None = None,
            for_browser: bool = False) -> Job:
    """Submit a background job and notify the current tab when it finishes (not when it is cancelled: its card says
    so). ``after_cancel`` and ``after_failed`` are called in the tab when a cancelled or failed job may have changed
    something. ``changes``: the (kind, id) of the repo it writes to: every tab that shows it is refreshed, except this
    one when ``after`` (or the like) is given, which does that itself. ``for_browser``: ``fn`` returns (path, name) of a
    file for this tab to save, instead of ``success`` and ``after`` (see ``hand_over``). The others: see
    ``JobManager.submit``."""
    client = ui.context.client
    ui.notify(f'Started: {title}', type='ongoing', timeout=2500)

    def ok(job: Job) -> None:
        if for_browser:  # a tab that is gone by now leaves it to the Save button in Activity
            when_connected(client, lambda: hand_over(job))
            return

        def show() -> None:
            text = success(job) if callable(success) else (success or f'Done: {title}')
            ui.notify(text, type='positive', multi_line=True)
            if after:
                after(job)
        (_in_repo_page if after else in_client)(client, show)
        if changes:
            refresh_repo(*changes, but=client if after else None)

    def failed(job: Job) -> None:
        if job.status == 'interrupted':  # how it ends is not known: not called a failure
            in_client(client, lambda: ui.notify(f'{title}: {job.message}', type='warning', multi_line=True,
                                                close_button=True, timeout=10000))
        else:
            in_client(client, lambda: notify_error(job.error, prefix=f'{title} failed: '))
        if after_failed:
            _in_repo_page(client, lambda: after_failed(job))
            if changes:
                refresh_repo(*changes, but=client)

    def cancelled(job: Job) -> None:
        if after_cancel:
            _in_repo_page(client, lambda: after_cancel(job))
        if changes:
            refresh_repo(*changes, but=client if after_cancel else None)

    job = manager.submit(title, fn, icon=icon, on_success=ok, on_error=failed, on_cancel=cancelled, limited=limited,
                         stoppable=stoppable, dropped=dropped, redo=redo, no_retry=no_retry, instead_of=instead_of,
                         pinned=pinned)
    job.repo = changes or (_repo_pages[client.id][:2] if client.id in _repo_pages else None)
    return job


def _waiting_file(job: Job) -> tuple[Path, str] | None:
    """(path, name) of the file a job made for the browser, while no tab has got it. (No other job returns a pair.)"""
    return job.result if job.status == 'done' and isinstance(job.result, tuple) else None


def hand_over(job: Job) -> None:
    """Let the current tab save the file that a job made for the browser. Once: the first tab that asks gets it."""
    if (found := _waiting_file(job)) is None:
        return
    path, name = found
    try:
        ui.download.file(path, name)
        ui.notify(f'{name} is downloading in your browser', type='positive', multi_line=True)
    except FileNotFoundError:
        ui.notify(f'{name} is not kept any more. Download it again.', type='warning', multi_line=True)
    job.result = None
    manager.bump()  # its card has no Save button now


async def show_folder(path: Path) -> None:
    """Open a folder in the file manager. In a worker thread: a sleeping network drive (or wslpath) can take seconds,
    and on the event loop that stops every tab."""
    client = ui.context.client  # the button can be gone by then: the list it sits in is rebuilt
    if not await run.io_bound(open_folder, path) and not client.is_deleted:
        with client:
            ui.notify('Could not open the folder')


# --------------------------------------------------------------------------------------------------
# Dialogs
# --------------------------------------------------------------------------------------------------

def discard_dialog(dialog: ui.dialog) -> None:
    """Delete a dialog with everything in it. Closing a NiceGUI dialog only hides it: without this every confirm,
    picker and preview stays in the tab for good (an image preview holds its picture as base64 text) and is sent
    again on every reconnect. Safe to call twice, and after the tab has gone."""
    if dialog.is_deleted:
        return
    try:
        dialog.delete()
    except Exception:  # noqa: BLE001  (the tab went away first)
        log.debug('Dialog already gone', exc_info=True)


async def await_dialog(dialog: ui.dialog) -> Any:
    """``await dialog``, then delete it. A deleted input still answers ``.value`` with what it held, but nothing may
    *change* the dialog's elements any more (NiceGUI warns), so a callback that can outlive the dialog (a task still
    running when it is closed) checks ``dialog.is_deleted`` first."""
    try:
        return await dialog
    finally:
        discard_dialog(dialog)


def delete_when_hidden(dialog: ui.dialog, delay: float = 0.3, release: Callable[[], None] | None = None) -> None:
    """For a dialog that is opened without awaiting it (a preview): delete it once it has been hidden and its closing
    animation is over. ``release`` runs right before that, to empty what holds much memory: a deleted element and its
    handlers refer to each other, so Python frees them only at its next full garbage collection, maybe much later."""
    def end() -> None:
        try:
            if release and not dialog.is_deleted:
                release()
        finally:
            discard_dialog(dialog)

    def later() -> None:
        ui.timer(delay, end, once=True)
    dialog.on('hide', later)


class OnceGuard:
    """Ignore a second start of the same thing (a double click) while the first is still running, or for a moment
    after it ended: the second click of a double click arrives after the first handler's first await."""

    def __init__(self) -> None:
        self._until: dict = {}

    def acquire(self, key, hold: float | None = None, now: float | None = None) -> bool:
        """True when the caller may go on. With ``hold`` the key stays taken that many seconds; without, until
        ``release``."""
        now = time.monotonic() if now is None else now
        until = self._until.get(key, 0.0)
        if until is None or until > now:
            return False
        self._until[key] = None if hold is None else now + hold
        return True

    def release(self, key, hold: float = 0.6, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self._until[key] = now + hold  # a short grace period covers the second click of a double click
        for k in [k for k, u in self._until.items() if u is not None and u <= now]:
            del self._until[k]

    def busy(self, key) -> bool:
        """True while what took ``key`` without a hold is still running."""
        return key in self._until and self._until[key] is None

    async def run(self, key, make: Callable[[], Awaitable[Any]], grace: float = 0.6) -> None:
        """Await ``make()`` unless the same ``key`` is already running, or ended less than ``grace`` seconds ago."""
        if not self.acquire(key):
            return
        try:
            await make()
        finally:
            self.release(key, hold=grace)


class KeySelectTable(ui.table):
    """A ``ui.table`` whose selection events send the row keys, not the rows. Ticking the header checkbox of a table
    with thousands of rows sent every row back, over the 1 MB the page may send in one message: the message was
    dropped and nothing was selected. The rows are looked up here by key and handed to NiceGUI's own handler.

    The other way round, every change of the table sent all its rows to the browser: one tick in a folder of 3,000
    files was 0.75 MB. A change made inside ``same_rows()`` (a tick, the sorting, the filter, the loading bar) tells the
    browser to keep the rows it has. So a selection or pagination handler must not edit the rows in place."""

    _same_rows = False  # inside same_rows()
    _light = False  # the update waiting to be sent goes without the rows
    _light_props: dict | None = None  # the props of every update sent without rows (see _to_dict)
    # Makes the ``filter`` sent to the browser from the filter's text; the table then needs a ``filter-method`` that
    # reads it. For a page that has to know here which rows the browser shows (see search_view.py).
    row_filter: Callable[[str], str] | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Quasar names every row's checkbox "Select row". The rest is its own checkbox, unchanged.
        self.add_slot('body-selection', r'''
            <q-checkbox v-model="props.selected" :dense="props.dense" :color="props.color" :dark="props.dark"
                        :aria-label="'Tick ' + (props.row.name || props.row.id || props.key)"/>''')

    @contextmanager
    def same_rows(self) -> Iterator[None]:
        before, self._same_rows = self._same_rows, True
        try:
            yield
        finally:
            self._same_rows = before

    def update(self) -> None:
        client = self._client()
        if client is not None and not client.is_deleted:
            # Without the rows only when the browser has them: the page is connected, and no update that carries rows
            # is still waiting (this one takes its place).
            waiting = client.outbox.updates.get(self.id) is self
            self._light = self._same_rows and client.has_socket_connection and (self._light or not waiting)
        super().update()

    def _to_dict(self) -> dict[str, Any]:
        light, self._light = self._light, False
        if light and self._light_props is None:
            self._light_props = {}
        if self._light_props is not None:
            # After a dropped connection NiceGUI sends lost messages again, behind newer updates. So they must hold
            # what is true then, not when they were made: all of them share this one dict, brought up to date here.
            now = {k: v for k, v in self._props.items() if k != 'rows'}
            # The browser tells ticked rows by their key alone: 5,000 whole ones are 1.5 MB with every tick.
            now['selected'] = [{self.row_key: row.get(self.row_key)} for row in self.selected]
            self._light_props.clear()
            self._light_props.update(now)
        if not light:
            return super()._to_dict()
        out = super(ui.table, self)._to_dict()  # ui.table's own step only looks through the rows
        out['props'] = self._light_props
        out['preserved_props'] = [*out.get('preserved_props', []), 'rows']
        return out

    def _handle_filter_change(self, filter_: str) -> None:
        with self.same_rows():
            super()._handle_filter_change(self.row_filter(filter_) if self.row_filter else filter_)

    def set_loading(self, loading: bool) -> None:
        with self.same_rows():
            self.props('loading') if loading else self.props(remove='loading')

    def on(self, type: str, handler=None, args=None, *rest, **kwargs):  # noqa: A002
        if type == 'selection' and handler is not None and args and 'rows' in args:
            args = [a for a in args if a != 'rows']
            inner = handler

            def with_rows(e):
                keys = e.args.get('keys') or []
                if e.args.get('added'):  # the key -> row map is only needed to add rows
                    by_key = {row.get(self.row_key): row for row in self.rows}
                    e.args['rows'] = [by_key[k] for k in keys if k in by_key]
                else:
                    e.args['rows'] = []
                # NiceGUI's handler drops unticked rows with ``row[key] not in keys``: on a list that is O(n^2).
                e.args['keys'] = set(keys)
                with self.same_rows():
                    return inner(e)
            handler = with_rows
        elif type == 'update:pagination' and handler is not None:
            change = handler

            def without_rows(e):
                with self.same_rows():
                    return change(e)
            handler = without_rows
        return super().on(type, handler, args, *rest, **kwargs)


def replace_rows(table: ui.table, rows: list[dict], *, keep_selection: bool = False) -> None:
    """``table.update_rows`` that can keep the ticked rows that are still in ``rows`` (NiceGUI clears them)."""
    key = table.row_key
    kept = {r.get(key) for r in table.selected} if keep_selection else set()
    table.update_rows(rows)
    if kept:
        table.selected[:] = [r for r in rows if r.get(key) in kept]


Caution = str | tuple[str, list[str]]  # a text, or one with the names it is about


def warning_row(text: Caution) -> None:
    text, names = (text, []) if isinstance(text, str) else text
    with ui.row().classes('items-center gap-2 rz-warn no-wrap'):
        ui.icon('warning')
        ui.label(text).classes('text-sm')
    if names:  # all of them, and as one text: they can be thousands
        # Not a scroll area: that is always as high as it may get, also for one name. (shrink-0: in a dialog higher than
        # the window it would be pressed flat, and the names could not be read.)
        with ui.element('div').classes('max-h-32 shrink-0 w-full overflow-auto rz-box p-2'):
            ui.label('\n'.join(names)).classes('rulz-mono text-sm whitespace-pre-line')


async def confirm(title: str, message: str = '', *, ok_label: str = 'OK', ok_color: str = 'primary',
                  items: list[str] | None = None, require_text: str | None = None,
                  warning: str | list[Caution] = '', cancel_label: str = 'Cancel', focus_cancel: bool = False) -> bool:
    with ui.dialog() as dialog, ui.card().classes('rulz-card w-[560px] max-w-[95vw]'):
        ui.label(title).classes('text-lg font-semibold')
        if message:
            ui.label(message).classes('whitespace-pre-line')
        if items:
            with ui.scroll_area().classes('max-h-48 w-full rz-box'):
                for it in items[:200]:
                    ui.label(it).classes('rulz-mono text-sm')
                if len(items) > 200:
                    ui.label(f'... and {len(items) - 200} more').classes('text-sm rulz-muted')
        for text in [warning] if isinstance(warning, str) else warning:
            if text:
                warning_row(text)
        typed = None
        if require_text:
            ui.label(f'Type "{require_text}" to confirm:').classes('text-sm')
            typed = ui.input().props('dense outlined autofocus').classes('w-full rulz-mono')
            # Set, not put in the props text, which is parsed: a name can hold quotes and backslashes.
            typed.props['aria-label'] = f'Type "{require_text}" to confirm'
        with ui.row().classes('w-full justify-end gap-2'):
            cancel = ui.button(cancel_label, on_click=lambda: dialog.submit(False)).props('flat')
            if focus_cancel:  # the safe answer is the one Enter gives
                cancel.props('autofocus')
            ok = ui.button(ok_label, color=ok_color, on_click=lambda: dialog.submit(True))
            if typed is not None:
                ok.bind_enabled_from(typed, 'value', backward=lambda v: v.strip() == require_text)
    return bool(await await_dialog(dialog))


async def prompt(title: str, label: str = '', value: str = '', *, ok_label: str = 'OK', hint: str = '',
                 validation: Callable[[str], str | None] | None = None, select_stem: bool = False) -> str | None:
    with ui.dialog() as dialog, ui.card().classes('rulz-card w-[520px] max-w-[95vw]'):
        ui.label(title).classes('text-lg font-semibold')
        inp = ui.input(label, value=value).props('outlined autofocus').classes('w-full')
        if hint:
            ui.label(hint).classes('text-xs rulz-muted')
        error = ui.label().classes('rz-err text-sm')

        def submit() -> None:
            v = (inp.value or '').strip()
            msg = validation(v) if validation else None
            if msg:
                error.text = msg
                return
            dialog.submit(v)
        inp.on('keydown.enter', submit)
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Cancel', on_click=lambda: dialog.submit(None)).props('flat')
            ui.button(ok_label, on_click=submit)
    if select_stem and '.' in value.lstrip('.'):
        stem_len = value.rfind('.')
        ui.timer(0.25, lambda: ui.run_javascript(
            f'const el = getHtmlElement({inp.id})?.querySelector("input"); '
            f'if (el) {{ el.focus(); el.setSelectionRange(0, {stem_len}); }}'), once=True)
    return await await_dialog(dialog)


def commit_fields(fs: hub.RemoteFS, default_message: str) -> tuple[ui.input | None, ui.checkbox | None]:
    """Commit message + 'open as pull request' inputs (only meaningful for git repos)."""
    if fs.is_bucket:
        ui.label('Buckets have no history: changes apply immediately.').classes('text-xs rulz-muted')
        return None, None
    msg = ui.input('Commit message', value=default_message).props('outlined dense').classes('w-full')
    pr = ui.checkbox('Open as a pull request instead of committing directly')
    return msg, pr


# --------------------------------------------------------------------------------------------------
# Page frame
# --------------------------------------------------------------------------------------------------

async def open_location(text: str) -> None:
    try:
        kind, repo_id, path = hub.parse_location(text)
        if kind is None:
            kind = await run.io_bound(hub.detect_kind, repo_id)
        if path and not text.strip().startswith('hf://'):
            # a huggingface.co link to a file: open the folder holding it
            if kind == 'bucket':  # /tree/ links name bucket files too: only the Hub knows
                is_file = await run.io_bound(hub.bucket_path_is_folder, repo_id, path) is False
            else:
                is_file = hub.link_route(text) in hub.FILE_ROUTES
            if is_file:
                path = posixpath.dirname(path)
        ui.navigate.to(browse_url(kind, repo_id, path, hub.parse_revision(text, kind)))
    except Exception as e:  # noqa: BLE001
        notify_error(e)


JOBS_SHOWN = 60  # the drawer lists so many (see _shown_jobs); the others stay in memory until "Clear finished"


def _shown_jobs() -> tuple[list[Job], int]:
    """The jobs the drawer lists, newest first, and how many exist in all. When there are too many: the ones that run
    first, then results to read or to save and what can be tried again, then what waits (the next to start first), then
    what ended last."""
    jobs = list(manager.jobs)
    if len(jobs) <= JOBS_SHOWN:
        return sorted(jobs, key=lambda j: -j.id), len(jobs)

    def place(j: Job) -> tuple[int, int]:
        if j.status == 'queued':
            return 2, j.id
        return (0 if j.active else 1 if j.report is not None or j.can_retry or _waiting_file(j) else 3), -j.id
    return sorted(jobs, key=place)[:JOBS_SHOWN], len(jobs)


def _result_folder(job: Job) -> Path | None:
    """The folder a finished job produced, for its "Open folder" button. The worker thread checked that it is a folder
    (``job.result_is_dir``): asking the disk here, on the event loop every tick, hangs the app on a sleeping NAS."""
    if job.status == 'done' and getattr(job, 'result_is_dir', False) and isinstance(job.result, Path):
        return job.result
    return None


def _job_shape(job: Job) -> tuple:
    """Everything that decides which elements a job's card has. Progress, elapsed time and the message text are
    not in it: they change every tick and are updated in place (see ``_update_job_cards``)."""
    result_dir = _result_folder(job) is not None
    return (job.id, job.status, job.title, bool(job.started), job.progress is None,
            bool(job.message or job.detail), job.error, job.can_cancel, job.cancelling,
            job.can_retry, _waiting_file(job) is not None, str(job.result) if result_dir else '')


def _jobs_shape() -> tuple:
    shown, total = _shown_jobs()
    return (total if total > JOBS_SHOWN else 0, tuple(_job_shape(j) for j in shown))


def _job_time(job: Job) -> str:
    if job.earlier:  # how long it ran says nothing any more
        return fmt_ago(datetime.fromtimestamp(job.finished or job.started or job.created, timezone.utc))
    return fmt_duration(job.elapsed) if job.started else 'queued' if job.status == 'queued' else ''


def _update_job_cards(refs: dict) -> None:
    """Refresh the changing texts and bars of the cards built by ``_job_list`` without rebuilding any element."""
    for job in _shown_jobs()[0]:
        ref = refs.get(job.id)
        if not ref:
            continue
        if ref.get('time') is not None:
            ref['time'].set_text(_job_time(job))
        if ref.get('bar') is not None and job.progress is not None:
            ref['bar'].set_value(job.progress)
        if ref.get('msg') is not None:
            ref['msg'].set_text(' / '.join(x for x in (job.message, job.detail) if x))


def mention_interrupted() -> None:
    """Once for each interruption, in the first tab that looks: the list they are in is closed."""
    if manager.news:
        n = manager.mention()
        ui.notify(('1 transfer was' if n == 1 else f'{n} transfers were') + ' interrupted when the app closed. '
                  'See Activity.', type='warning', timeout=10000, close_button=True)


async def _retry(job: Job) -> None:
    from .retry import retry  # here: it uses the file browser's questions, and that module imports this one

    await retry(job)


def _show_report(job: Job) -> None:
    if job.report.action == 'purge':
        from .purge import show_result  # here: these modules import this one

        show_result(ui.context.client, job.report)
        return
    from .bulk import show_report

    show_report(ui.context.client, job.report)


_ENDED_ICON = {'done': ('check_circle', 'positive'), 'error': ('error', 'negative'),
               'interrupted': ('pause_circle', 'warning')}


def _job_list(refs: dict | None = None) -> None:
    refs = {} if refs is None else refs
    refs.clear()
    manager.saw()  # (drawn only while the list is open)
    if not manager.jobs:
        with ui.column().classes('w-full items-center py-10 rulz-muted'):
            ui.icon('inbox', size='lg')
            ui.label('No activity yet')
        return
    shown, total = _shown_jobs()
    if total > JOBS_SHOWN:
        ui.label(f'Showing {JOBS_SHOWN} of {total}. "Clear finished" tidies up.') \
            .classes('text-xs rulz-muted')
    for job in shown:
        ref = refs[job.id] = {}
        with ui.card().classes('w-full rulz-card rz-job p-3 gap-1').props('flat'):
            with ui.row().classes('w-full items-center no-wrap gap-2'):
                if job.status == 'running':
                    ui.spinner(size='sm', color='primary')
                elif job.status in ('queued', 'cancelled'):
                    ui.icon('schedule' if job.status == 'queued' else 'block').classes('rz-ic-muted')
                else:
                    icon, color = _ENDED_ICON[job.status]
                    ui.icon(icon, color=color)
                ui.label(job.title).classes('text-sm font-medium flex-1 ellipsis').props['title'] = job.title
                ref['time'] = ui.label(_job_time(job)).classes('text-xs rulz-muted')
                if job.can_cancel:
                    button = ui.button('Cancel', on_click=lambda j=job: manager.cancel(j), color=None) \
                        .props('flat dense no-caps size=sm').classes('rz-icon-btn')
                    # Set, not put in the text above, which is parsed: a title can hold quotes and backslashes.
                    button.props['aria-label'] = f'Cancel {job.title}'
                elif job.status == 'running' and job.cancelling:
                    ui.label('Cancelling...').classes('text-xs rulz-muted')
                if job.report is not None and not job.active:
                    button = ui.button('Show result', on_click=lambda j=job: _show_report(j), color=None) \
                        .props('flat dense no-caps size=sm').classes('rz-icon-btn')
                    button.props['aria-label'] = f'Show the result of {job.title}'
                if job.can_retry:
                    button = ui.button('Retry', on_click=lambda j=job: _retry(j)) \
                        .props('outline dense no-caps size=sm').classes('px-2')
                    button.props['aria-label'] = f'Retry {job.title}'
                if (waiting := _waiting_file(job)) is not None:
                    button = ui.button('Save', on_click=lambda j=job: hand_over(j)) \
                        .props('outline dense no-caps size=sm').classes('px-2')
                    button.props['aria-label'] = f'Save {waiting[1]}'
                if job.status in ('error', 'cancelled', 'interrupted'):
                    button = ui.button(icon='close', on_click=lambda j=job: manager.dismiss(j), color=None) \
                        .props('flat round dense size=sm').classes('rz-icon-btn')
                    button.props['aria-label'] = f'Remove {job.title} from the list'
            if job.status == 'running':
                if job.progress is not None:
                    bar = ref['bar'] = ui.linear_progress(value=job.progress, show_value=False) \
                        .props('rounded size=6px')
                else:
                    bar = ui.linear_progress(show_value=False).props('indeterminate rounded size=6px')
                bar.props['aria-label'] = f'Progress of {job.title}'
            if job.message or job.detail:
                ref['msg'] = ui.label(' / '.join(x for x in (job.message, job.detail) if x)) \
                    .classes('text-xs rulz-muted'
                             + ('' if job.status in ('cancelled', 'interrupted') else ' ellipsis w-full'))
            if job.error:
                ui.label(job.error).classes('text-xs rz-err whitespace-pre-line')
            if job.no_retry and job.report is None and (
                    job.status == 'interrupted' or job.status in ('error', 'cancelled')
                    and job.no_retry not in ('purge', 'purge_sent')):  # (its own text says what is known)
                ui.label(unfinished.NO_RETRY[job.no_retry]).classes('text-xs rulz-muted')
            if (result := _result_folder(job)) is not None:
                with ui.row().classes('items-center gap-1'):
                    ui.label(str(result)).classes('text-xs rulz-mono rulz-muted ellipsis max-w-[250px]')
                    ui.button('Open folder', icon='folder_open',
                              on_click=lambda r=result: show_folder(r)).props('flat dense size=sm no-caps')


# --------------------------------------------------------------------------------------------------
# The look: old or new (1.14.0 preview)
# --------------------------------------------------------------------------------------------------

_page_hooks: dict[str, dict[str, list]] = {}  # client id -> {'busy': [...], 'switch': [...]}


def _hooks() -> dict[str, list]:
    client = ui.context.client
    if client.id not in _page_hooks:
        _page_hooks[client.id] = {'busy': [], 'switch': []}
        client.on_delete(lambda: _page_hooks.pop(client.id, None))
    return _page_hooks[client.id]


def on_switch_busy(check: Callable[[], str]) -> None:
    """The page has work a reload would stop: ``check()`` says what (empty when there is none)."""
    _hooks()['busy'].append(check)


def on_switch(keep: Callable[[], None]) -> None:
    """``keep()`` runs just before the page reloads in the other look, to keep what the address does not."""
    _hooks()['switch'].append(keep)


async def switch_look(new: bool) -> None:
    """Save the look for every tab and the next start, and reload this page in it (same address). Asks first when
    the reload would stop something on the page."""
    hooks = _page_hooks.get(ui.context.client.id, {'busy': [], 'switch': []})
    reasons = [r for check in hooks['busy'] if (r := check())]
    if reasons and not await confirm('Switch the look now?', '\n'.join(reasons) +
                                     '\n\nSwitching reloads this page.', ok_label='Switch anyway'):
        return
    settings = config.get()
    before = settings.ui
    settings.ui = 'new' if new else 'old'
    try:
        config.save()
    except OSError as e:
        settings.ui = before
        notify_error(e, prefix='Could not save the look: ')
        return
    for keep in hooks['switch']:
        try:
            keep()
        except Exception:  # noqa: BLE001
            log.debug('keeping page state for the switch failed', exc_info=True)
    ui.navigate.reload()


@contextmanager
def frame(active: str = '', repo: tuple[str, str] | None = None) -> Iterator[PageLook]:
    """The page's frame in the look the user chose. Yields the tab's look (dark or light); in the new look its
    ``new`` is True and its ``frame`` draws page headers. ``repo``: (kind, id) on a repo's page."""
    if config.get().ui == 'new':
        from .new.frame import NewFrame
        look = PageLook()
        look.new = True
        look.frame = NewFrame(look, active, repo)
        content = look.frame.build()
        if not config.get().look_chosen:
            ui.timer(0.2, lambda: choose_look(look), once=True)
        with content:
            yield look
        return
    with old_frame(active) as look:
        yield look


def account_menu(ident: hub.Identity, small: str = 'text-xs') -> None:
    """The menu of the account button, in both looks. ``small``: the size of its second lines."""
    with ui.menu():
        with ui.column().classes('p-3 gap-0'):
            ui.label(ident.fullname or ident.name).classes('font-semibold')
            ui.label(f'@{ident.name}').classes(f'{small} rulz-muted')
            if ident.token_role:
                ui.label(f'Token: {ident.token_name or "unnamed"} ({ident.token_role})').classes(f'{small} rulz-muted')
            elif ident.is_oauth:
                until = f' until {ident.expires:%d %b %Y}' if ident.expires else ''
                ui.label(f'Login token (OAuth){until}').classes(f'{small} rulz-muted')
        ui.separator()
        ui.menu_item('Settings', on_click=lambda: ui.navigate.to('/settings'))
        ui.menu_item('Open my profile on huggingface.co',
                     on_click=lambda: ui.navigate.to(f'{hub.endpoint()}/{ident.name}', new_tab=True))


@contextmanager
def old_frame(active: str = '') -> Iterator[PageLook]:
    """Header + activity drawer + centered content column. Yields the tab's look (dark or light)."""
    look = PageLook()
    ui.page_title(APP_NAME)
    state = {'version': -1, 'active': 0, 'shown': -1, 'shape': None}

    with ui.right_drawer(value=False, fixed=True).props('width=400 bordered').classes('p-3 gap-3') as drawer:
        with ui.row().classes('w-full items-center no-wrap gap-2'):
            ui.icon('pending_actions').classes('rz-sec-icon')
            ui.label('Activity').classes('rz-title')
            ui.space()
            ui.button('Clear finished', on_click=manager.clear_finished, color=None) \
                .props('flat dense no-caps size=sm').classes('rz-icon-btn')
            ui.button(icon='close', on_click=drawer.hide, color=None) \
                .props('flat round dense aria-label="Close the activity list"').classes('rz-icon-btn').tooltip('Close')
        # Empty until the drawer is first opened (tick sets the shape then): up to 60 cards nobody sees went out with
        # every page.
        jobs_view = ui.refreshable(lambda refs: _job_list(refs) if state['shape'] is not None else None)
        job_refs: dict = {}
        jobs_view(job_refs)

    with ui.header().classes('rz-header'):
        with ui.row().classes('rz-header-row items-center gap-2 no-wrap'):
            with ui.link(target='/').classes('rz-brand row items-center gap-3 no-wrap'):
                ui.element('img').props(f'src="{LOGO_DARK}" alt="RulZ"').classes('rz-logo rz-dark-only')
                ui.element('img').props(f'src="{LOGO_LIGHT}" alt="RulZ"').classes('rz-logo rz-light-only')
                ui.label('HUGGINGFACE MANAGER').classes('rz-wordmark gt-sm')  # narrower, it ran under the open box
            ui.element('div').classes('w-3')
            for label, icon, target, key in (('My Hub', 'space_dashboard', '/', 'hub'),
                                             ('vast.ai', 'dns', '/vast', 'vast'),
                                             ('Settings', 'settings', '/settings', 'settings')):
                btn = ui.button(label, icon=icon, on_click=lambda t=target: ui.navigate.to(t), color=None) \
                    .props('flat no-caps dense').classes('rz-nav-btn')
                btn.props['aria-label'] = label
                with btn:
                    ui.tooltip(label).classes('lt-md')  # only the icon shows then (theme.FIXES_CSS)
                if key != 'vast':  # a phone: the logo goes to My Hub, Settings is in the account menu
                    btn.classes('gt-xs')
                if key == active:
                    btn.classes('rz-on')
            ui.space()
            open_input = ui.input(placeholder='Open repo / bucket / URL ...') \
                .props('dense outlined clearable').classes('rz-open-input w-[340px] max-w-[40vw] min-w-0 shrink')
            with open_input.add_slot('prepend'):
                ui.icon('search')
            open_input.on('keydown.enter', lambda: open_location(open_input.value or ''))
            ui.button('Try the new UI', icon='auto_awesome', on_click=lambda: switch_look(True), color=None) \
                .props('flat dense no-caps').classes('rz-icon-btn rz-try-new gt-xs') \
                .tooltip('A preview of the new RulZ look. Settings in it has "Back to the old UI".')
            with ui.button(icon='pending_actions', on_click=drawer.toggle, color=None) \
                    .props('flat round aria-label="Activity"').classes('rz-icon-btn'):
                badge = ui.badge('', color='primary').props('floating rounded')
                ui.tooltip('Activity (uploads, downloads, moves...)')
            # The sun shows in the dark look (switch to light), the moon in the light look. CSS picks the icon,
            # so it is right from the first paint.
            with ui.button(on_click=look.toggle, color=None) \
                    .props('flat round aria-label="Switch between the dark and the light look"').classes('rz-icon-btn'):
                ui.icon('light_mode').classes('rz-dark-only')
                ui.icon('dark_mode').classes('rz-light-only')
                ui.tooltip('Switch between the dark and the light look')
            avatar_slot = ui.row().classes('items-center')

    def tick() -> None:
        version, n = manager.version, manager.active_count
        mention_interrupted()
        if version != state['version']:
            state['version'] = version
            badge.set_text(str(n) if n else '')
            badge.set_visibility(bool(n))
            if n > state['active'] and not drawer.value:
                drawer.show()
            state['active'] = n
        # Rebuilding the list is the expensive part (every job card, every tab, several times a second while a
        # transfer reports progress): only while the drawer is open. Opening it catches up at the next tick.
        if drawer.value and (state['shown'] != version or n):
            state['shown'] = version
            # Rebuild only when a job was added, removed or changed what its card shows; otherwise just update the
            # progress bars and texts (a rebuild every tick also replaces a button under the pointer).
            shape = _jobs_shape()
            if shape != state['shape']:
                state['shape'] = shape
                jobs_view.refresh()
            else:
                _update_job_cards(job_refs)
    ui.timer(0.7, tick)
    drawer.on_value_change(lambda e: tick() if e.value else None)  # opened: show the list at once

    async def load_identity() -> None:
        try:
            ident = await run.io_bound(hub.whoami)
        except Exception:  # noqa: BLE001
            ident = None
        avatar_slot.clear()
        with avatar_slot:
            if ident:
                with ui.button(color=None).props('flat round dense aria-label="Account"').classes('rz-icon-btn'):
                    if ident.avatar:
                        ui.image(ident.avatar).classes('w-8 h-8 rounded-full')
                    else:
                        ui.icon('account_circle', size='md')
                    account_menu(ident)
            else:
                ui.button('Add token', icon='key', on_click=lambda: ui.navigate.to('/settings')) \
                    .props('unelevated color=primary no-caps dense').classes('px-3')
    ui.timer(0.01, load_identity, once=True)

    if not config.get().look_chosen:
        ui.timer(0.2, lambda: choose_look(look), once=True)

    with ui.column().classes('w-full max-w-[1400px] mx-auto p-4 gap-4'):
        yield look
