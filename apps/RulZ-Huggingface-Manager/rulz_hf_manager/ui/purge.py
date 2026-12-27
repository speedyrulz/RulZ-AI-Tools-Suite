"""Deleting old large files for good, from the storage report: the questions, the job and the result. What it does and
what it looks at is in ../purge.py.

What is deleted is a snapshot of the ticked files and of the report they were ticked in, from the moment the button was
pressed. The dialog lists exactly the files that are sent."""

from __future__ import annotations

import logging
from collections.abc import Callable

from nicegui import Client, ui

from .. import hub, purge, storage, vast
from ..jobs import Job, JobCancelled, manager, own_thread
from ..purge import NoAnswer, NothingSent, Order, Result, amount, count
from ..storage import BigFile
from .bulk import running_change
from .common import (SIZE_FORMAT_JS, OnceGuard, await_dialog, delete_when_hidden, fmt_date, storage_url, warning_row,
                     when_connected)
from .follows import _key

log = logging.getLogger('rulz_hf_manager')

_once = OnceGuard()
_pages: dict[str, tuple[Client, Callable[[str, str], bool], Callable[[], None]]] = {}  # see watch
_asker: list[Client] = []  # the page that shows the result of the last deletion (there is one at a time)

ALONE = ('Nothing else is uploading to this repo: no other computer, notebook, vast.ai instance or second copy of '
         'this app.')


async def start(client: Client, report: storage.Report, chosen: list[BigFile]) -> None:
    """``chosen``: the ticked files of ``report``."""
    await _once.run(client.id, lambda: _start(client, report, tuple(chosen)))


def watch(client: Client, about: Callable[[str, str], bool], again: Callable[[], None]) -> None:
    """``again()`` makes the report of this page anew: called when old files of a repo were sent to be deleted, by
    whichever page, and that has ended. ``about(kind, repo_id)``: whether the page shows this repo."""
    _pages[client.id] = client, about, again
    client.on_delete(lambda: _pages.pop(client.id, None))


def under_way(about: Callable[[str, str], bool]) -> bool:
    return any(j.active and getattr(j.report, 'action', '') == 'purge' and about(*j.repo) for j in manager.jobs)


def asked_by(client: Client) -> bool:
    """Whether this page is going to show the result of the deletion that runs now."""
    return _asker[-1:] == [client] and under_way(lambda kind, repo_id: True)


def hand_over(client: Client) -> None:
    """``client`` is the same tab after a reload: it shows the result, unless that has come meanwhile."""
    if under_way(lambda kind, repo_id: True):
        _asker[:] = [client]


def _say(client: Client, text: str) -> None:
    if not client.is_deleted:
        with client.content:  # (not the slot of the button: the report can be drawn anew meanwhile)
            ui.notify(text, type='warning', multi_line=True, close_button=True, timeout=10000)


def _one_at_a_time(client: Client) -> bool:
    if job := running_change():
        _say(client, f'"{job.title}" is still running. Wait until it has ended.')
    return job is None


async def _start(client: Client, report: storage.Report, chosen: tuple[BigFile, ...]) -> None:
    if why := purge.why_not_these(report, chosen):
        _say(client, why)
        return
    if not _one_at_a_time(client):
        return
    if why := _why_not_noted():  # said here only to say it before the question: see write_down in _run
        _say(client, why)
        return
    order = Order(report, chosen, vast.attached())
    waiting = None
    if order.conn is not None:
        with client.content:
            waiting = ui.notification('Asking the vast.ai instance whether it saves to this repo...', spinner=True,
                                      timeout=None)
    silent = ''
    try:  # all of that is looked at again right before it is sent; here only to say it before the question
        await own_thread(lambda: purge.look_for_writers(order, _other_jobs(), lambda: client.is_deleted), 'purge-look')
    except NoAnswer as e:
        silent = str(e)
    except NothingSent as e:
        _say(client, str(e))
        return
    except storage.Stopped:
        return
    finally:
        if waiting is not None and not client.is_deleted:
            waiting.dismiss()
    if not await ask(client, order, silent) or not _one_at_a_time(client):
        return
    _run(client, Order(report, chosen, order.conn, bool(silent)))


def _why_not_noted() -> str:
    """Why this app cannot write down that files are being deleted. Without that nothing is sent."""
    return manager.store.why_not() if manager.store else 'This app keeps no list in which it could note that.'


def _other_jobs(but: Job | None = None) -> Callable[[], list[Job]]:
    return lambda: [j for j in list(manager.jobs) if j is not but]


def _run(client: Client, order: Order) -> None:
    shown = order.shown
    result = Result(shown.kind, shown.repo_id, order.chosen)

    def work(job: Job) -> None:
        def about_to_send() -> bool:
            job.stoppable = False  # first: who presses Cancel now is told that it is too late
            manager.bump()
            return not (job.cancelling or manager.closing)

        def write_down(close: Callable[[], None]) -> str:
            if why := _why_not_noted():
                return why
            with manager.store.at_once():  # the card never says "nothing was deleted" of a repo that is closed
                close()
                job.no_retry = 'purge_sent'
                job.save(no_retry=job.no_retry)
            return manager.store.flush()

        purge.run(order, result, _other_jobs(job), lambda: job.cancelling or manager.closing, lambda: manager.closing,
                  lambda text, n, m: job.set(n / m if m else 0, text, f'{n:,} of {count(m, "commit")}' if m else ''),
                  about_to_send, write_down)
        if not result.sent:
            job.no_retry = 'purge'
        if result.cancelled:
            raise JobCancelled(result.summary(), changed=False)
        if not result.all_good:
            job.message = job.detail = ''  # the error says it
            raise hub.FriendlyError(result.summary())
        job.set(message=result.summary(), detail='')

    def ended(job: Job) -> None:
        page = _asker[-1]
        when_connected(page, lambda: show_result(page, result))
        if result.sent:
            for other, about, again in list(_pages.values()):
                if about(shown.kind, shown.repo_id):
                    when_connected(other, again)
    title = f'Delete {count(len(order.chosen), "old file")} for good: {shown.repo_id}'
    # Not one of the three slots: behind long uploads it would begin hours after it was confirmed.
    job = manager.submit(title, work, icon='delete_forever', limited=False, stoppable=True, no_retry='purge',
                         on_success=ended, on_error=ended)
    job.report, job.repo = result, (shown.kind, shown.repo_id)
    _asker[:] = [client]
    with client.content:
        ui.notify(f'Started: {title}', type='ongoing', timeout=2500)


# --------------------------------------------------------------------------------------------------
# Dialogs
# --------------------------------------------------------------------------------------------------

def _files(files: list[BigFile] | tuple[BigFile, ...]) -> None:
    """All of them, up to a thousand: a table draws only the rows that are in sight."""
    table = ui.table(
        columns=[{'name': 'name', 'label': 'File', 'field': 'name', 'align': 'left'},
                 {'name': 'size', 'label': 'Size', 'field': 'size', 'align': 'right', ':format': SIZE_FORMAT_JS}],
        rows=[{'sha': f.sha, 'name': f.name, 'size': f.size, 'pushed': fmt_date(f.pushed)} for f in files],
        row_key='sha', pagination=0).props('flat dense hide-header hide-bottom virtual-scroll') \
        .classes('w-full shrink-0 rulz-table rz-box').style('max-height: 34vh')
    table.add_slot('body-cell-name', r'''
        <q-td :props="props" style="white-space: normal; overflow-wrap: anywhere">
          <div>{{ props.row.name || 'Name not known' }}</div>
          <div class="text-xs rulz-muted"><span class="rulz-mono" :title="props.row.sha">
            sha256 {{ props.row.sha.slice(0, 12) }}</span>, pushed {{ props.row.pushed }}</div>
        </q-td>''')


def other_saves(conn: vast.Conn | None) -> list[str]:
    """The saves from vast.ai instances that the app remembers, without those of ``conn``, which said what it does:
    nobody can say from here whether they still run."""
    if manager.store is None:
        return []
    return [f'{f["title"]} (instance {f["instance"] or f["host"]})' for key, f in manager.store.follows().items()
            if f['kind'] == 'save' and (conn is None or key != _key(conn, f['id']))]


async def ask(client: Client, order: Order, silent: str = '') -> bool:
    """The question, with every file it is about. ``silent``: that the attached instance did not answer, and why."""
    if client.is_deleted:
        return False
    repo_id, chosen = order.shown.repo_id, order.chosen
    size = storage.hub_size(sum(f.size for f in chosen))
    with client.content, ui.dialog() as dialog, ui.card().classes('rulz-card w-[640px] max-w-[95vw] gap-3'):
        ui.label(f'Delete {count(len(chosen), "old file")} for good?').classes('text-lg font-semibold')
        ui.label(f'From: {repo_id}\nTogether: {amount(chosen)} (the Hub writes {size})') \
            .classes('whitespace-pre-line').style('overflow-wrap: anywhere')
        _files(chosen)
        ui.label('The names are the ones the Hub gives. A file may have had others too.').classes('text-sm rulz-muted')
        warning_row('This cannot be undone. These versions can never be downloaded again, also not from an old commit '
                    'that still shows them.')
        ui.label('Commit IDs, branches, tags and pull requests do not change. Copies you have made elsewhere are not '
                 'touched. The storage number on the Hub can lag behind.').classes('text-sm rulz-muted')
        if silent:
            warning_row(f'{silent} Go on only if you know that it does not.')
        if saves := other_saves(None if silent else order.conn):
            warning_row((f'{"This save" if len(saves) == 1 else "These saves"} from {"" if silent else "other "}'
                         'vast.ai instances may still be running, and this app cannot see where to:', saves))
        alone = ui.checkbox(ALONE)
        ui.label(f'Type "{repo_id}" to confirm:').classes('text-sm').style('overflow-wrap: anywhere')
        typed = ui.input().props('dense outlined').classes('w-full rulz-mono')
        typed.props['aria-label'] = 'The name of the repo'

        def ready() -> bool:
            return bool(alone.value) and (typed.value or '').strip() == repo_id

        def go() -> None:
            if ready():
                dialog.submit(True)
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat')
            ok = ui.button('Delete for good', icon='delete_forever', color='negative', on_click=go)
        ok.disable()
        for box in (alone, typed):
            box.on_value_change(lambda: ok.set_enabled(ready()))
    return bool(await await_dialog(dialog)) and not client.is_deleted


def _head(icon: str, color: str, text: str, files: list[BigFile] | tuple[BigFile, ...] = (), more: str = '') -> None:
    with ui.row().classes('items-center gap-2 no-wrap'):
        ui.icon(icon, size='20px').classes(color)
        ui.label(text).classes('text-sm font-semibold')
    if more:
        ui.label(more).classes('text-sm rulz-muted').style('overflow-wrap: anywhere')
    if files:
        _files(files)


def show_result(client: Client, r: Result) -> None:
    """What became of each file. Also opened from the job's card in Activity, which stays when the tab is closed."""
    with client.content, ui.dialog(value=True) as dialog, \
            ui.card().classes('rulz-card w-[640px] max-w-[95vw] gap-3'):
        ui.label(_title(r)).classes('text-lg font-semibold')
        ui.label(r.repo_id).classes('text-sm rulz-mono rulz-muted').style('overflow-wrap: anywhere')
        for warning in r.warnings:
            warning_row(warning)
        if not r.sent:
            ui.label(f'Nothing was sent to the Hub. {r.stopped}').style('overflow-wrap: anywhere')
        if r.unchecked:
            warning_row(f'The last look at the result failed. {r.unchecked}' if r.seen else
                        f'{purge.NOT_CHECKED}{r.unchecked} Make the storage report again in a few minutes to see '
                        'which files are gone.')
        if r.keep_off:
            warning_row(r.keep_off)
        if r.refusal:
            warning_row(r.refusal)
        if r.gone:
            _head('check_circle', 'rz-ok', f'Gone for good: {amount(r.gone)}', r.gone)
        if r.left:
            _head('error', 'rz-err', f'Not deleted: {amount(r.left)}', r.left)
        if r.unknown:
            said = f'The Hub gave no clear answer: {r.unclear} ' if r.unclear else ''
            _head('help', 'rz-warn', f'Still there: {amount(r.unknown)}', r.unknown, said + purge.LATER)
        if r.sent and not r.seen:
            if r.unclear:
                ui.label(f'The Hub gave no clear answer: {r.unclear}').classes('text-sm rulz-muted')
            _head('help', 'rz-warn', f'Not known: {amount(r.files)}', r.files)
        if r.notes:
            with ui.column().classes('gap-1'):
                for note in r.notes:
                    ui.label(note).classes('text-sm rulz-muted').style('overflow-wrap: anywhere')
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Storage report', icon='donut_large',
                      on_click=lambda: ui.navigate.to(storage_url(r.kind, r.repo_id))).props('flat')
            ui.button('Close', on_click=dialog.close).props('flat')
    delete_when_hidden(dialog)


def _title(r: Result) -> str:
    if not r.sent:
        return 'Nothing was deleted'
    if r.warnings:
        return 'Old files: something needs a look'
    if not r.seen:
        return 'It is not known what was deleted'
    if len(r.gone) == len(r.files):
        return f'{count(len(r.gone), "old file")} {"is" if len(r.gone) == 1 else "are"} gone for good'
    return f'{len(r.gone):,} of {count(len(r.files), "old file")} gone for good'
