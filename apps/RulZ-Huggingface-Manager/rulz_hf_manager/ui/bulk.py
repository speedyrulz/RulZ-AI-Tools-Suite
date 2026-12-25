"""The Actions button of My Hub: one action on all ticked repos. What it does is in ../bulk.py; here are the button, the
questions and the list of results.

What is acted on is a snapshot of the ticked rows from the moment the action was chosen. The dialog lists exactly the
repos that are sent, also when the table behind it is loaded again, sorted, filtered or shows another namespace."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from nicegui import Client, run, ui

from .. import bulk, config, hub
from ..bulk import Item, Report
from ..jobs import Job, JobCancelled, manager
from .browser import check_room, download_folder, download_to_folder
from .common import OnceGuard, await_dialog, delete_when_hidden, discard_dialog, in_client, notify_error, notify_ok, \
    warning_row

log = logging.getLogger('rulz_hf_manager')

_once = OnceGuard()

ACTIONS = {  # action -> (name, icon)
    'download': ('Download', 'download'),
    'private': ('Make private', 'lock'),
    'public': ('Make public', 'public'),
    'delete': ('Delete', 'delete_forever'),
}
_OUTCOME_ICON = {bulk.DONE: ('check_circle', 'rz-ok'), bulk.SAME: ('check_circle', 'rz-ic-muted'),
                 bulk.LEFT: ('block', 'rz-warn'), bulk.UNTRIED: ('schedule', 'rz-ic-muted'),
                 bulk.FAILED: ('error', 'rz-err'), bulk.UNKNOWN: ('help', 'rz-warn')}


def size_shown(n: int | None) -> str:
    """A size as the table shows it (SIZE_FORMAT_JS)."""
    if n is None:
        return ''
    for unit, digits, below in (('B', 0, 1024), ('KB', 1, 1024 ** 2), ('MB', 1, 1024 ** 3), ('GB', 2, 1024 ** 4)):
        if n < below:
            return f'{n / (below / 1024):.{digits}f} {unit}'
    return f'{n / 1024 ** 4:.2f} TB'


def hidden_by_filter(columns: list[dict], row: dict, text: str) -> bool:
    """Whether the table's filter hides this row. The browser filters, so its rule is repeated here: the text is looked
    for in every column as it is shown."""
    def shown(column: dict) -> str:
        value = row.get(column['field'])
        return size_shown(value) if column['field'] == 'size' else '' if value is None else str(value)
    return not any(text.lower() in shown(c).lower() for c in columns)


def running_change() -> Job | None:
    """The bulk change, or the deletion of old files (purge.py), that runs now: only one of them at a time."""
    return next((j for j in manager.jobs if j.active and j.report is not None and j.report.action != 'download'), None)


_opened_meanwhile: list[BulkActions] = []  # pages that listed the repos while they were being changed


class BulkActions:
    """The button with its menu. ``ticked``: the repos to act on, ``why_not``: why they may only be downloaded ('' when
    they may be changed), ``listed_at``: when the table's rows were read, ``reload``: shows the table anew."""

    def __init__(self, ticked: Callable[[], list[Item]], why_not: Callable[[], str],
                 listed_at: Callable[[], float | None], reload: Callable[[], Awaitable[None]]) -> None:
        self.ticked, self.why_not, self.listed_at, self.reload = ticked, why_not, listed_at, reload
        self.client = ui.context.client
        self._locked: list[tuple[ui.menu_item, ui.tooltip]] = []
        if (job := running_change()) and job.report.action != 'purge':  # (that one changes nothing in the table)
            _opened_meanwhile.append(self)
        with ui.button('Actions', icon='checklist').props('flat no-caps') as self.button:
            ui.tooltip('Tick repos in the table, then download, change or delete them together')
            with ui.menu():
                for action, (name, icon) in ACTIONS.items():
                    item = ui.menu_item(on_click=lambda a=action: self.start(a))
                    with item:
                        with ui.item_section().props('avatar'):
                            ui.icon(icon, color='negative' if action == 'delete' else None)
                        with ui.item_section():
                            ui.label(f'{name}...').classes('text-negative' if action == 'delete' else '')
                        if action != 'download':
                            self._locked.append((item, ui.tooltip('')))
                    if action == 'download':
                        ui.separator()

    def update(self, n: int) -> None:
        """``n`` repos are ticked now."""
        self.button.set_text(f'Actions ({n})' if n else 'Actions')
        self.button.set_enabled(n > 0)
        why = self.why_not()
        for item, tip in self._locked:
            item.props('disable') if why else item.props(remove='disable')
            tip.set_text(why)
            tip.set_visibility(bool(why))

    # Everything is drawn into the page itself (``client.content``), not into the slot the click came from.

    def _say(self, text: str) -> None:
        if not self.client.is_deleted:
            with self.client.content:
                ui.notify(text, type='warning', multi_line=True, close_button=True, timeout=10000)

    async def start(self, action: str) -> None:
        items = self.ticked()  # the snapshot: nothing below looks at the table again
        await _once.run(self.client.id, lambda: self._start(action, items))

    async def _start(self, action: str, items: list[Item]) -> None:
        if not items:
            return
        most = bulk.MAX_DOWNLOADS if action == 'download' else bulk.MAX_CHANGES
        left = bulk.places_left(manager.jobs) if action == 'download' else most
        if len(items) > left:
            busy = f' Jobs that run or wait already count too: {most - left}.' if left < most else ''
            self._say(f'At most {most} repos at a time. Ticked: {len(items)}.{busy}')
            return
        try:
            if action == 'download':
                await self._download(items)
            elif why := self.why_not():
                self._say(why)
            else:
                await self._change(action, items)
        except Exception as e:  # noqa: BLE001
            log.info('Bulk action not started: %s', hub.friendly_error(e))
            if not self.client.is_deleted:
                with self.client.content:
                    notify_error(e, prefix='Not started. ')

    def _one_at_a_time(self) -> bool:
        if job := running_change():
            self._say(f'"{job.title}" is still running. Wait until it has ended.')
        return job is None

    # ---------------------------------------------------------------- delete, private, public
    async def _change(self, action: str, items: list[Item]) -> None:
        if not self._one_at_a_time():
            return
        others: list[bulk.Result] = []
        if action != 'private':  # (that is sent for every one of them, whatever the list says)
            listed_at = self.listed_at()
            found = await working(self.client, items, lambda stop, tell: bulk.look_first(
                action, items, listed_at, stop, tell))
            if found is None:
                return
            items, others = found
            if not items:
                show_report(self.client, Report(action, [], before=others), 'Nothing to do')
                return
        if await ask(self.client, action, items, others) and self._one_at_a_time():
            self._run(action, items, others)

    def _run(self, action: str, items: list[Item], others: list[bulk.Result]) -> None:
        report = Report(action, items, before=others)

        def work(job: Job) -> None:
            bulk.run(report, lambda: job.cancelling or manager.closing, lambda n, item: job.set(
                n / len(items), f'{n + 1} of {len(items)}', item.id))
            if report.cancelled:
                raise JobCancelled(f'Cancelled. {report.summary()}')
            _close(job, report)

        def ended(job: Job) -> None:
            when_connected(self.client, lambda: self._ended(job))
            while _opened_meanwhile:
                page = _opened_meanwhile.pop()
                when_connected(page.client, page.load_again)
        # Not one of the three slots: behind long downloads a delete would start hours after it was confirmed.
        job = manager.submit(f'{ACTIONS[action][0]}: {bulk.counted(items)}', work, icon=ACTIONS[action][1],
                             limited=False, stoppable=True, no_retry='bulk', on_success=ended, on_error=ended,
                             on_cancel=ended)
        job.report = report

    def load_again(self) -> None:
        with self.client.content:
            ui.timer(0.01, self.reload, once=True)

    def _ended(self, job: Job) -> None:
        self.load_again()
        if job.report.plain:
            with self.client.content:
                notify_ok(f'{job.title}. {job.report.summary()}')
        else:
            show_report(self.client, job.report)

    # ---------------------------------------------------------------- download
    async def _download(self, items: list[Item]) -> None:
        root = config.get().effective_download_dir()
        if not await ask(self.client, 'download', items, []):
            return
        jobs = list(manager.jobs)
        found = await working(self.client, items, lambda stop, tell: bulk.look_at_downloads(
            items, download_folder, jobs, stop, tell))
        if found is None or found[1].cancelled:
            return
        ready, report = found
        checked: list[tuple[bulk.Download, str]] = []  # with its drive
        for folder, some in await run.io_bound(bulk.by_drive, ready, root) or []:
            need = bulk.total(some)
            go_on, _, volume = await check_room(self.client, f'Download {bulk.counted([d.item for d in some])}', folder,
                                                lambda need=need: need)
            if not go_on:
                if self.client.is_deleted:  # nobody saw the question
                    for d in ready:
                        report.add(d.item, bulk.LEFT, 'Nothing was started: there is not enough free space.')
                    self._keep(report)
                return
            checked += [(d, volume) for d in some]
        # All of that took a while: another tab may have started downloads since. (No await from here on.)
        targets, left = bulk.targets_of(manager.jobs), bulk.places_left(manager.jobs)
        for d, volume in checked:
            why = bulk.folder_taken(d.item, d.target, targets)
            if not why and left <= 0:
                why = f'{bulk.MAX_DOWNLOADS} transfers are running or waiting already. Download it afterwards.'
            if why:
                report.add(d.item, bulk.LEFT, why)
                continue
            download_to_folder(self.client, (d.need.bytes, volume), d.fs, d.entries, d.target,
                               f'Download {d.item.id}', quiet=True)
            left -= 1
            report.add(d.item, bulk.DONE, d.note)
        if not report.plain:
            self._keep(report)
        elif not self.client.is_deleted:
            with self.client.content:
                notify_ok(f'{len(ready)} download{"s" if len(ready) != 1 else ""} started. See Activity.')

    def _keep(self, report: Report) -> None:
        """What was not started has no job of its own. This one has nothing left to do: its card in Activity has the
        result, also when this page is closed by now."""
        def shown(job: Job) -> None:
            when_connected(self.client, lambda: show_report(self.client, report))
        job = manager.submit(f'Download: {bulk.counted(report.items)}', lambda job: _close(job, report),
                             icon='download', limited=False, on_success=shown, on_error=shown)
        job.report = report


def _close(job: Job, report: Report) -> None:
    """End the job of a bulk action with its summary, as an error when something was not done."""
    if not report.all_good:
        job.message = job.detail = ''  # the error says it
        raise hub.FriendlyError(report.summary() + (f' {report.stopped}' if report.stopped else ''))
    job.set(message=report.summary(), detail='')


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


# --------------------------------------------------------------------------------------------------
# Dialogs
# --------------------------------------------------------------------------------------------------

async def working(client: Client, items: list[Item], work: Callable[[bulk.Stop, bulk.Tell], Any]) -> Any:
    """Run ``work(stop, tell)`` in a thread behind a small dialog with a Cancel button. None when it was cancelled: at
    once, also when the thread still waits for an answer about one repo. What it finds is not used then."""
    cancelled = asyncio.Event()
    at: dict[str, Any] = {'n': 0, 'id': '', 'stop': False}

    def tell(n: int, item: Item) -> None:
        at.update(n=n, id=item.id)

    def show() -> None:
        label.set_text(f'{at["n"] + 1} of {len(items)}: {at["id"]}' if at['id'] else '')
        bar.set_value(at['n'] / len(items))

    def cancel() -> None:
        at['stop'] = True
        cancelled.set()
        discard_dialog(dialog)

    with client.content, ui.dialog(value=True).props('persistent') as dialog, \
            ui.card().classes('rulz-card w-[460px] max-w-[95vw] gap-3'):
        ui.label('Looking at the repos on the Hub...').classes('text-lg font-semibold')
        bar = ui.linear_progress(value=0, show_value=False).props('rounded size=6px')
        label = ui.label().classes('text-sm rulz-muted ellipsis w-full')
        with ui.row().classes('w-full justify-end'):
            ui.button('Cancel', on_click=cancel).props('flat')
        ui.timer(0.3, show)
    try:
        looking = asyncio.ensure_future(run.io_bound(work, lambda: at['stop'], tell))
        looking.add_done_callback(lambda t: t.cancelled() or t.exception())  # one that nobody waits for may fail
        stopped = asyncio.ensure_future(cancelled.wait())
        await asyncio.wait({looking, stopped}, return_when=asyncio.FIRST_COMPLETED)
        stopped.cancel()
    finally:
        at['stop'] = at['stop'] or not looking.done()
        discard_dialog(dialog)
    return None if at['stop'] else looking.result()


def _line(item: Item) -> None:
    ui.icon(hub.KIND_ICON[item.kind], size='20px').classes('rz-kind-icon').tooltip(hub.KIND_LABEL[item.kind])
    ui.label(item.id).classes('rulz-mono text-sm min-w-0 flex-1').style('overflow-wrap: anywhere; flex-basis: 180px')


def _list(rows: list[Callable[[], None]]) -> None:
    with ui.element('div').classes('w-full overflow-auto rz-box px-3 py-1').style('max-height: 38vh'):
        for draw in rows:
            with ui.row().classes('w-full items-center gap-x-3 gap-y-0 py-1'):
                draw()


def _repo(item: Item) -> None:
    _line(item)
    with ui.row().classes('items-center gap-3 no-wrap ml-auto'):  # together, also below the name on a phone
        if item.hidden:
            ui.label('hidden by the filter').classes('text-sm rz-warn')
        if item.visibility:
            with ui.element('span').classes(f'rz-vis {item.visibility}'):
                ui.icon('public' if item.visibility == 'public' else 'lock')
                ui.label(item.visibility)
        ui.label(hub.human_size(item.size) or 'size not known').classes('text-sm rulz-muted')


def _result(r: bulk.Result) -> None:
    _line(r.item)
    if r.text:
        ui.label(r.text).classes('text-sm rulz-muted w-full pl-8').style('overflow-wrap: anywhere')


def _texts(action: str, items: list[Item]) -> tuple[str, list[str]]:
    """What the dialog says above the list, and its warnings."""
    protected = sum(i.visibility == 'protected' for i in items)
    if action == 'delete':
        return ('This permanently deletes them and all of their files from the Hub, with their history. '
                f'This cannot be undone.\nTogether: {bulk.sizes(items)}.', [])
    if action == 'download':  # (no total: the Hub's sizes are what a repo stores, not what is downloaded)
        return ('All files of each repo, each into its own folder under:\n'
                f'{config.get().effective_download_dir()}', [])
    if action == 'public':
        return ('Public: anyone on the internet can see and download them.',
                [f'{protected} protected Space(s): the app is open to all already, now the code is too.']
                if protected else [])
    return ('Private: only you (and your organization) can see them.\nThis is sent for every repo below, also for '
            'those that look private here, and then checked.',
            [f'{protected} protected Space(s): the app, open to all until now, is closed to others too.']
            if protected else [])


async def ask(client: Client, action: str, items: list[Item], others: list[bulk.Result]) -> bool:
    """The question, with every repo it is about. ``others``: ticked ones that are left out, and why."""
    if client.is_deleted:
        return False
    text, warnings = _texts(action, items)
    if hidden := sum(i.hidden for i in items):
        warnings.append(f'{hidden} of them {"is" if hidden == 1 else "are"} hidden by the name filter.')
    if action != 'download' and (titles := bulk.jobs_with(items, manager.jobs)):
        warnings.append('This app is still busy with them: ' + '; '.join(titles[:5])
                        + (f' and {len(titles) - 5} more' if len(titles) > 5 else '') + '.')
    typed_text = {'delete': f'delete {len(items)}', 'public': 'public'}.get(action, '')
    name, icon = ACTIONS[action]
    with client.content, ui.dialog() as dialog, ui.card().classes('rulz-card w-[640px] max-w-[95vw] gap-3'):
        count = bulk.counted(items)
        ui.label({'delete': f'Delete {count}?', 'download': f'Download {count}?'}.get(
            action, f'Make {count} {action}?')).classes('text-lg font-semibold')
        ui.label(text).classes('whitespace-pre-line').style('overflow-wrap: anywhere')
        _list([lambda i=i: _repo(i) for i in items])
        for warning in warnings:
            warning_row(warning)
        for title, some in (('Public already, so left out:', [r for r in others if r.outcome == bulk.SAME]),
                            ('Left out:', [r for r in others if r.outcome != bulk.SAME])):
            if some:
                ui.label(title).classes('text-sm font-semibold')
                _list([lambda r=r: _result(r) for r in some])
        typed = None
        if typed_text:
            ui.label(f'Type "{typed_text}" to confirm:').classes('text-sm')
            typed = ui.input().props('dense outlined autofocus').classes('w-full rulz-mono')

        def go() -> None:
            if typed is None or (typed.value or '').strip() == typed_text:
                dialog.submit(True)
        with ui.row().classes('w-full justify-end gap-2'):
            ui.button('Cancel', on_click=lambda: dialog.submit(False)).props('flat')
            ok = ui.button('Delete forever' if action == 'delete' else name, icon=icon, on_click=go,
                           color={'delete': 'negative', 'public': 'warning'}.get(action, 'primary'))
            if typed is not None:
                ok.bind_enabled_from(typed, 'value', backward=lambda v: (v or '').strip() == typed_text)
    return bool(await await_dialog(dialog)) and not client.is_deleted


def show_report(client: Client, report: Report, title: str = '') -> None:
    """What became of each repo. Also opened from the job's card in Activity, which stays when the tab is closed."""
    with client.content, ui.dialog(value=True) as dialog, \
            ui.card().classes('rulz-card w-[640px] max-w-[95vw] gap-3'):
        ui.label(title or f'{ACTIONS[report.action][0]}: {report.summary()}').classes('text-lg font-semibold')
        if report.stopped:
            warning_row(f'It ended before the last repo. {report.stopped}')
        for outcome, word, some in report.groups():
            icon, color = _OUTCOME_ICON[outcome]
            with ui.row().classes('items-center gap-2 no-wrap'):
                ui.icon(icon, size='20px').classes(color)
                ui.label(f'{len(some)} {word}').classes('text-sm font-semibold')
            _list([lambda r=r: _result(r) for r in some])
        with ui.row().classes('w-full justify-end'):
            ui.button('Close', on_click=dialog.close).props('flat')
    delete_when_hidden(dialog)
