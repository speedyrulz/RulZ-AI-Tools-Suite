"""The storage report of one repo: how much its large files take, and which ones nothing uses any more. How they are
found is in ../storage.py. Deleting ticked ones is in purge.py."""

from __future__ import annotations

import logging
import time
from datetime import timedelta
from urllib.parse import unquote

from nicegui import run, ui

from .. import hub, purge, storage
from ..jobs import manager
from . import purge as purge_ui
from .common import SIZE_FORMAT_JS, KeySelectTable, browse_url, fmt_date, frame, on_switch, on_switch_busy, \
    warning_row

log = logging.getLogger('rulz_hf_manager')

Words = tuple[str, str, str, str]  # title, text, icon, its color

# Kept over the reload that switches the look, and shown once: (when, what the page showed, why nothing in it can be
# deleted, whether it shows the result of the running deletion). No longer than that: a branch or a pull request made
# since could use a file that the report calls unused. While old files are being deleted, no report is kept.
_carry: dict[tuple[str, str], tuple[float, storage.Report | Words | None, str, bool]] = {}
RELOAD = 20  # seconds
GONE = 60  # seconds without a browser until the check gives up


LAG = 'The Hub\'s own numbers can lag behind.'
AS_HUB = 'As the Hub writes it'


def _count(n: int, one: str, many: str = '') -> str:
    return f'{n:,} {one if n == 1 else many or one + "s"}'


def looked_at(report: storage.Report) -> str:
    """'Looked at 1 branch, 2 tags and 3 pull requests (6 commits).'"""
    c = report.counts
    parts = [_count(c['branches'], 'branch', 'branches'), _count(c['tags'], 'tag'),
             _count(c['pullRequests'], 'pull request')]
    if c['converts']:
        parts.append(_count(c['converts'], 'automatic conversion'))
    gone = (f' The Hub has no files any more of {_count(report.gone, "other pull request")}: '
            f'{"its" if report.gone == 1 else "their"} branch was deleted there.') if report.gone else ''
    return (f'Looked at {", ".join(parts[:-1])} and {parts[-1]} '
            f'({_count(len(set(report.refs.values())), "commit")}), {fmt_date(report.at)}.{gone}')


class _Run:
    """One check, from Start to its end. The thread writes, the page reads."""

    def __init__(self) -> None:
        self.stopped = False
        self.at = ('Looking at the repo', 0, 0)

    def tell(self, *at) -> None:
        self.at = at


class StorageView:
    """What stands below the header. Everything is drawn into ``box``, which stays, never into the slot of a button."""

    def __init__(self, kind: str, repo_id: str, box: ui.element, again: ui.button) -> None:
        self.kind, self.repo_id, self.box, self.again = kind, repo_id, box, again
        self.names = {repo_id.casefold()}  # what the repo is called (the page can be open under an old name)
        self.client = ui.context.client
        self.running: _Run | None = None
        self.report: storage.Report | None = None
        self.why_not = ''  # why its old files cannot be deleted
        self.words: Words | None = None  # what the page says instead of a report
        again.on_click(self.start)
        self.client.on_delete(self.stop)
        purge_ui.watch(self.client, self.about, self.start_anew)

    def about(self, kind: str, repo_id: str) -> bool:
        return kind == self.kind and repo_id.casefold() in self.names

    def stop(self) -> None:
        """The thread asks for nothing more after the answer it waits for now."""
        if self.running:
            self.running.stopped = True
            self.running = None

    def _over(self, mine: _Run) -> bool:
        """Asked by the thread before each request. While the page has no browser, that waits here: gone for good, or
        back in a moment, nobody knows until NiceGUI gives the page up (10 s, see main.py; that calls ``stop``)."""
        until = time.monotonic() + GONE  # not for ever: this thread is one of the few that all pages share
        while not mine.stopped and not manager.closing and not self.client.has_socket_connection:
            if time.monotonic() > until:
                return True
            time.sleep(0.1)
        return mine.stopped or manager.closing

    def cancel(self) -> None:
        if self.running:
            self.stop()
            self.said('Cancelled', 'There is no report.', 'block', 'rz-ic-muted', focus=True)

    async def start(self) -> None:
        if self.running or self.client.is_deleted:  # (a second click, or a second tick of the timer)
            return
        mine = self.running = _Run()
        self.report = self.words = None
        self.again.set_enabled(False)
        self.progress(mine)

        def work() -> tuple[storage.Report, str]:
            # Not one of the transfers: it writes nothing, and nobody needs it once this page is gone.
            ident = hub.whoami()
            if why := storage.why_not(self.repo_id.split('/')[0], ident.namespaces if ident else []):
                raise storage.NoReport(why)
            report = storage.look(self.kind, self.repo_id, lambda: self._over(mine), mine.tell)
            return report, purge.why_not(report, ident.namespaces, ident.token_role)
        found, why = None, ''
        try:
            found = await run.io_bound(work)
        except storage.Stopped:
            why = '' if manager.closing else 'This page had no connection for too long, so the check was stopped.'
        except Exception as e:  # noqa: BLE001
            log.info('No storage report for %s %s: %s', self.kind, self.repo_id, e, exc_info=not isinstance(
                e, storage.NoReport))
            why = str(e) if isinstance(e, storage.NoReport) else hub.friendly_error(e)
        if self.running is not mine or self.client.is_deleted:  # cancelled, and maybe started again since
            return
        self.running = None
        if found is None:
            self.said('No report', why or 'The app is closing.', 'error', 'rz-err')
        else:
            self.show(*found)

    def start_anew(self) -> None:
        """Old files were deleted: what the page shows, or is reading, is not true any more."""
        self.stop()
        with self.client.content:
            ui.timer(0.01, self.start, once=True)

    # ---------------------------------------------------------------- what the box holds

    def progress(self, mine: _Run) -> None:
        def show() -> None:
            text, n, m = mine.at
            label.set_text(f'{text}: {n:,} of {_count(m, "commit")}' if m else f'{text}...')
            bar.set_value(n / m if m else 0)
        self.box.clear()
        with self.box, ui.card().classes('rulz-card w-full p-4 gap-3'):
            ui.label('Looking at the repo on the Hub...').classes('text-lg font-semibold').props('role=status')
            bar = ui.linear_progress(value=0, show_value=False).props('rounded size=6px')
            bar.props['aria-label'] = 'Looking at the repo on the Hub'
            with ui.row().classes('w-full items-center gap-3'):
                label = ui.label().classes('text-sm rulz-muted flex-1 min-w-0')
                ui.button('Cancel', on_click=self.cancel).props('flat')
            show()
            ui.timer(0.3, show)

    def said(self, title: str, text: str, icon: str, color: str, focus: bool = False) -> None:
        """``focus``: the button with the keyboard's focus is gone now. The title gets it, not "Check again": Enter
        pressed twice on Cancel would start the check again."""
        self.words = title, text, icon, color
        self.again.set_enabled(True)
        self.box.clear()
        with self.box, ui.card().classes('rulz-card w-full p-4 gap-2'):
            with ui.row().classes('items-center gap-2 no-wrap'):
                ui.icon(icon, size='24px').classes(color)
                head = ui.label(title).classes('text-lg font-semibold').props('role=status tabindex=-1')
            ui.label(text).style('overflow-wrap: anywhere')
            if focus:
                ui.run_javascript(f'getHtmlElement({head.id})?.focus()')

    def show(self, report: storage.Report, why_not: str) -> None:
        self.report, self.why_not = report, why_not
        self.names.add(report.repo_id.casefold())
        self.again.set_enabled(True)
        self.box.clear()
        with self.box:
            if report.repo_id.casefold() != self.repo_id.casefold():  # (capitals make no other name)
                warning_row(f'This repo is called {report.repo_id} now.')
            if not report.trusted:
                warning_row(f'The Hub\'s two lists do not agree: {_count(report.missing, "large file")} in use '
                            f'{"is" if report.missing == 1 else "are"} missing from its list of large files. The '
                            'numbers below may be wrong, and a file listed as not used may be in use.')
            self._sums(report)
            self._files(report)

    def _sums(self, report: storage.Report) -> None:
        days = storage.MIN_AGE // timedelta(days=1)
        rows: list[tuple[str, storage.Amount]] = [
            ('All large files', report.total), ('In use', report.used), ('Not used any more', report.unused),
            (f'Not used, but younger than {days} days', report.young)]
        with ui.card().classes('rulz-card w-full p-4 gap-3'):
            ui.label('Large files').classes('rz-title')
            # The Hub's way to write a size stands beside the app's: they are up to a tenth apart, and these numbers
            # are there to be compared with its page.
            with ui.element('div').classes('w-full').style(
                    'display: grid; grid-template-columns: minmax(0, 1fr) auto auto fit-content(84px); gap: 6px 18px; '
                    'max-width: 680px; align-items: baseline'):
                for head in ('', 'Files', 'Size', AS_HUB):
                    ui.label(head).classes('text-xs rulz-muted').style('text-align: right; align-self: end')
                for name, amount in rows:
                    weight = 'font-semibold' if amount is rows[2][1] else ''
                    ui.label(name).classes(weight)
                    for text in (f'{amount.files:,}', hub.human_size(amount.bytes), storage.hub_size(amount.bytes)):
                        ui.label(text).classes(f'whitespace-nowrap {weight}').style('text-align: right')
                if report.stored is not None:
                    ui.label('The whole repo, says the Hub').classes('rulz-muted')
                    for text in ('', hub.human_size(report.stored), storage.hub_size(report.stored)):
                        ui.label(text).classes('whitespace-nowrap rulz-muted').style('text-align: right')
            ui.label(f'{looked_at(report)} A file is in use when any of these has it. Files with the same content '
                     'count as one.').classes('text-sm rulz-muted')
            undated = (f' {_count(report.undated, "file")} without a date that can be read '
                       f'{"counts" if report.undated == 1 else "count"} as younger too.') if report.undated else ''
            ui.label(f'Files younger than {days} days are left out of the list below: they may belong to an upload '
                     f'that is not finished.{undated}').classes('text-sm rulz-muted')
            ui.label('Compare these numbers with the storage shown in the repo\'s settings on the Hub. The last '
                     f'column has the same sizes as the Hub writes them: 1 GB is 1000 MB there. {LAG}') \
                .classes('text-sm rulz-muted')
            ui.button('Open the repo\'s settings on the Hub', icon='open_in_new', on_click=lambda: ui.navigate.to(
                f'{hub.web_url(report.kind, report.repo_id)}/settings', new_tab=True)) \
                .props('outline no-caps').classes('px-3')

    def _files(self, report: storage.Report) -> None:
        with ui.card().classes('rulz-card w-full p-4 gap-3'):
            ui.label('Not used any more').classes('rz-title')
            if not report.old:
                ui.label('None: every large file is in use, or too young to tell.')
                return
            ui.label('No branch, tag or pull request has these files now. They are old versions: with them, an earlier '
                     'commit can still be downloaded. Tick the ones you want to delete for good.') \
                .classes('text-sm rulz-muted')

            def chosen() -> list[storage.BigFile]:
                ticked = {row['sha'] for row in table.selected}
                return [f for f in report.old if f.sha in ticked]

            def ticks() -> None:
                files = chosen()
                # (Nothing ticked is no fault: it is said only by the button.)
                why = self.why_not or (purge.why_not_these(report, files) if files else '')
                total.set_text(f'{len(files):,} ticked, {hub.human_size(sum(f.size for f in files))}' if files else
                               'None ticked')
                delete.set_enabled(bool(files) and not why)
                reason.set_text(why)
                reason.set_visibility(bool(why))
            with ui.row().classes('w-full items-center gap-3'):
                delete = ui.button('Delete for good...', icon='delete_forever', color='negative',
                                   on_click=lambda: purge_ui.start(self.client, report, chosen())) \
                    .props('outline no-caps').classes('px-3')
                total = ui.label().classes('text-sm').props('role=status')
            reason = ui.label().classes('text-sm rz-warn').style('overflow-wrap: anywhere')
            table = KeySelectTable(  # (this one does not send all rows again when a page is turned)
                columns=[
                    {'name': 'name', 'label': 'Possible name', 'field': 'name', 'align': 'left', 'sortable': True},
                    {'name': 'size', 'label': 'Size', 'field': 'size', 'align': 'right', 'sortable': True,
                     ':format': SIZE_FORMAT_JS},
                    {'name': 'hub', 'label': AS_HUB, 'field': 'hub', 'align': 'right',
                     'headerStyle': 'white-space: normal; min-width: 84px'},  # (room for the name on a phone)
                    {'name': 'pushed', 'label': 'Pushed', 'field': 'pushed', 'align': 'left', 'sortable': True}],
                rows=[{'sha': f.sha, 'name': f.name, 'size': f.size, 'hub': storage.hub_size(f.size),
                       'pushed': fmt_date(f.pushed)}
                      for f in report.old],
                row_key='sha', selection='multiple', on_select=ticks,
                pagination={'rowsPerPage': 50, 'sortBy': 'size', 'descending': True}) \
                .props('flat bordered binary-state-sort :rows-per-page-options="[25,50,100]"') \
                .classes('w-full rulz-table')
            table.add_slot('body-cell-name', r'''
                <q-td :props="props" style="white-space: normal; overflow-wrap: anywhere; min-width: 150px">
                  <div>{{ props.row.name || 'Name not known' }}</div>
                  <div class="text-xs rulz-muted rulz-mono" :title="props.row.sha">
                    sha256 {{ props.row.sha.slice(0, 12) }}</div>
                </q-td>''')
            ticks()
            ui.label('The Hub tells files apart by their content (sha256) and gives one possible name for each. The '
                     'file may have had others.').classes('text-sm rulz-muted')


@ui.page('/storage/{kind}/{namespace}/{name}')
async def storage_page(kind: str, namespace: str, name: str) -> None:
    if kind not in storage.KINDS:
        ui.navigate.to('/')
        return
    repo_id = f'{unquote(namespace)}/{unquote(name)}'
    with frame('browse', repo=(kind, repo_id)) as look:
        if look.new:
            with ui.link(target='/').classes('rz-back').props('aria-label="Back to My Hub"'):
                ui.icon('arrow_back')
                ui.label('My Hub')
        with ui.card().classes('rulz-card w-full p-4 gap-2' + (' rz-repo-head' if look.new else '')):
            with ui.row().classes('w-full items-center gap-3'):
                with ui.row().classes('items-center gap-3 no-wrap min-w-0 flex-1').style('flex-basis: 260px'):
                    ui.icon(hub.KIND_ICON[kind], size='28px').classes('rz-kind-tile')
                    with ui.column().classes('gap-0 min-w-0 flex-1'):
                        ui.label('Storage report').classes('text-xs uppercase rulz-muted tracking-wider')
                        ui.label(repo_id).classes('text-xl font-semibold ellipsis w-full').tooltip(repo_id)
                with ui.row().classes('items-center gap-1 no-wrap ml-auto'):
                    ui.button('Browse files', icon='folder_open',
                              on_click=lambda: ui.navigate.to(browse_url(kind, repo_id))).props('flat no-caps')
                    # Here and not beside Cancel: a double click on one of them must not reach the other.
                    again = ui.button('Check again', icon='refresh').props('flat no-caps')
        view = StorageView(kind, repo_id, ui.column().classes('w-full gap-4'), again)

    def keep() -> None:
        # (also "No report": the switch must not ask the Hub again after a 429)
        shown = None if purge_ui.under_way(view.about) else view.report or view.words
        asker = purge_ui.asked_by(view.client)
        if shown or asker:
            _carry[kind, repo_id] = time.monotonic(), shown, view.why_not, asker
    on_switch(keep)
    # (A check during a deletion starts anew after it anyway.)
    on_switch_busy(lambda: 'The storage check is still running. Reloading the page starts it from the beginning.'
                   if view.running and not purge_ui.under_way(view.about) else '')

    async def init() -> None:
        # There is one when the page was reloaded for the look.
        at, shown, why_not, asker = _carry.pop((kind, repo_id), (0, None, '', False))
        if time.monotonic() - at > RELOAD:
            shown, asker = None, False
        if asker:
            purge_ui.hand_over(view.client)
        if isinstance(shown, storage.Report):
            view.show(shown, why_not)
        elif shown:
            view.said(*shown)
        else:
            await view.start()
    ui.timer(0.01, init, once=True)
