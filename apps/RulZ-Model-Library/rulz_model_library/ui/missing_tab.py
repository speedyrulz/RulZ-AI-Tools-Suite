"""Missing (0.14.0): models the saved ComfyUI workflows name that ComfyUI may not find, one card each with the
workflows that need it and one action. It only reads: Restore opens the usual confirm dialog.

`Library.missing_models()` can run the WSL agent, so it runs off the UI loop, one read at a time, when the view is
opened, on Refresh, and when `missing_version()` changed. Names, folders and workflow titles come from workflow files:
they are shown as plain text only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

from nicegui import background_tasks, run, ui

from .common import fmt_date, in_slot, notify_error, show_links

PAGE_SIZE = 100  # cards drawn at first, and added by each Show more
WORKFLOWS_SHOWN = 10
FILES_SHOWN = 5
INTRO = 'Models your saved ComfyUI workflows name that ComfyUI may not find.'
LOOKING_TEXT = 'Looking for missing models...'
FOOTNOTE = ('Files under 1 MB in .bin, .pt or .pth are not listed by this app, and switched-off nodes in a workflow '
            'still count.')
_UNREAD = object()

# reason -> (badge words, badge tone, what it means). 'other_side' depends on the side: see _status.
STATUS: dict[str, tuple[str, str, str]] = {
    'holding': ('In Holding', 'rz-warn', 'The file is in Holding. Restore puts it back where it was.'),
    'inbox': ('In your Downloads inbox', 'rz-warn',
              'The file is in your Downloads folder, not yet in a model folder.'),
    'elsewhere': ('In another folder', 'rz-warn',
                  'A file with this name is in a different folder from the one the workflows name.'),
    'backup': ('In your backup', 'rz-warn', 'The file was not found, but you have a backup of it.'),
    'holding_elsewhere': ('In Holding, from another folder', 'rz-warn',
                          'A file with this name is in Holding, but it came from a different folder. Restore puts it '
                          'back where it was, so it may still need to be moved.'),
    'not_found': ('Not found', 'rz-danger', 'No file with this name was found in the scanned folders.'),
}


def _status(item: dict[str, Any]) -> tuple[str, str, str]:
    reason = str(item.get('reason') or '')
    if reason == 'elsewhere' and not item.get('directory'):
        word, tone, _meaning = STATUS[reason]
        return word, tone, 'A file with this name was found, but not where ComfyUI is expected to look for it.'
    if reason != 'other_side':
        return STATUS.get(reason, STATUS['not_found'])
    files = item.get('files') or [{}]
    if files[0].get('side') == 'wsl':
        return ('Only in WSL', 'rz-warn',
                'The file is only in WSL, but ComfyUI was found on Windows, so it may not see it.')
    return ('Only on Windows', 'rz-warn',
            'The file is only on Windows, but ComfyUI was found in WSL, so it may not see it.')


def workflow_titles(workflows: list[dict[str, Any]]) -> list[str]:
    """The first WORKFLOWS_SHOWN titles; the folder is added only to titles that two of them share."""
    shown = workflows[:WORKFLOWS_SHOWN]
    counts = Counter(str(w.get('workflow') or '') for w in shown)
    out = []
    for w in shown:
        title = str(w.get('workflow') or '')
        if counts[title] > 1 and w.get('folder_label'):
            title = f'{title} ({w["folder_label"]})'
        out.append(title)
    return out


class MissingTab:
    """The missing models, shared by both looks."""

    def __init__(self, library: Any, actions: Any = None, on_inspect: Callable[[str], None] | None = None,
                 on_goto: Callable[[str], None] | None = None) -> None:
        self.library = library
        self.actions = actions
        self.on_inspect = on_inspect
        self.on_goto = on_goto
        self.lazy = False  # True (the page): nothing is read before the view is opened
        self.busy = False
        self.data: dict[str, Any] | None = None  # the last answer of missing_models()
        self.limit = PAGE_SIZE
        self._seen: Any = _UNREAD  # missing_version() when the last read started
        self._reading = False
        self._again = False  # Refresh or a reopening asked while a read ran: read once more after it
        self._client: Any = None
        self._box: Any = None
        self._refresh_btn: Any = None
        self._restore_btns: list[Any] = []  # the drawn Restore buttons only `busy` turns off
        self._drawn_sig: Any = None  # what the list shows now: it is only rebuilt when this changes

    def build(self) -> None:
        self._client = ui.context.client
        with ui.column().classes('w-full gap-3'):
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                ui.label(INTRO).classes('text-sm')
                self._refresh_btn = ui.button('Refresh', icon='refresh', on_click=lambda _=None: self.refresh(True),
                                              color=None).props('outline dense no-caps size=sm')
            self._box = ui.column().classes('w-full gap-3')
            ui.label(FOOTNOTE).classes('text-xs rulz-muted')
        if not self.lazy:
            self.refresh(True)

    def set_busy(self, busy: bool) -> None:
        if busy != self.busy:
            self.busy = busy
            for btn in self._restore_btns:
                btn.set_enabled(not busy)

    # ---- reading

    def _version(self) -> Any:
        get = getattr(self.library, 'missing_version', None)
        try:
            return get() if callable(get) else None
        except Exception:
            return None

    def refresh(self, force: bool = False) -> None:
        """Read again in the background. force (the view was opened, Refresh): always. Otherwise (the page's poll) only
        when missing_version() changed, and not while a scan or a file action runs: the read follows when it ends."""
        if self._box is None:
            return
        if self._reading:
            self._again = self._again or force
            return
        if not force and self._seen is not _UNREAD and (self.busy or self._version() == self._seen):
            return
        self._reading = True
        self._seen = self._version()  # set before the task starts, so the next poll does not ask again
        self._refresh_btn.disable()
        if self.data is None:
            self._draw_looking()
        background_tasks.create(self._read(), name='missing-refresh')

    def _left(self) -> bool:
        """The page was closed while a read ran."""
        return bool(getattr(self._client, 'is_deleted', False)) or self._box.is_deleted

    async def _read(self) -> None:
        try:
            while True:
                self._again = False
                try:
                    data = await run.io_bound(self.library.missing_models)
                except Exception as exc:
                    if self._left():
                        return
                    self._failed(f'Could not look for missing models: {exc}')
                else:
                    if self._left():
                        return
                    self.data = dict(data or {})
                    self.render()
                if not self._again:
                    return
                self._seen = self._version()
        finally:
            self._reading = False
            if not self._left():
                self._refresh_btn.enable()

    # ---- drawing

    def _draw_looking(self) -> None:
        self._drawn_sig = None
        self._box.clear()
        with self._box:
            with ui.row().classes('items-center gap-2 no-wrap'):
                ui.spinner(size='sm')
                ui.label(LOOKING_TEXT).classes('text-sm rulz-muted')

    def _failed(self, message: str) -> None:
        with in_slot(self._box):
            notify_error(message)
        if self.data is not None:
            return  # the last answer stays on screen
        self._box.clear()
        with self._box:
            with ui.row().classes('w-full items-start gap-2 rz-banner err no-wrap'):
                ui.icon('block')
                ui.label(message).classes('text-sm break-all')

    def render(self) -> None:
        if self._box is None or self.data is None:
            return
        sig = (self.data, self.limit)
        if sig == self._drawn_sig:
            return
        self._drawn_sig = sig  # each read is a new answer, never changed here
        items = list(self.data.get('items') or [])
        notes = [str(n) for n in self.data.get('notes') or []]
        if not items and not self.data.get('workflow_folders'):
            notes = []  # nothing can be listed: the empty card says why
        self._restore_btns = []
        self._box.clear()
        with self._box:
            if notes:
                with ui.row().classes('w-full items-start gap-2 rz-banner warn no-wrap missing-notes'):
                    ui.icon('warning_amber')
                    with ui.column().classes('gap-1 min-w-0'):
                        for note in notes:
                            ui.label(note).classes('text-sm break-all')
            if not items:
                self._render_empty(notes)
                return
            n = len(items)
            ui.label(f'{n:,} model{"" if n == 1 else "s"} ComfyUI may not find') \
                .classes('text-xs rulz-muted missing-count')
            for item in items[:self.limit]:
                self._render_item(item)
            rest = n - self.limit
            if rest > 0:
                ui.button(f'Show more ({rest:,} not shown)', icon='expand_more', on_click=self._show_more,
                          color=None).props('outline dense no-caps').classes('self-center')

    def _show_more(self) -> None:
        self.limit += PAGE_SIZE
        self.render()

    def _render_empty(self, notes: list[str]) -> None:
        read = int(self.data.get('workflows_read') or 0)
        with ui.card().classes('w-full rulz-card p-6 items-center gap-2 missing-empty'):
            if not self.data.get('workflow_folders'):
                ui.icon('folder_off', size='lg').classes('rulz-muted')
                ui.label('No workflow folder is turned on.').classes('rz-title')
                ui.label('Turn one on in Settings, under Workflow folders, so the app can see which models your '
                         'workflows name.').classes('text-xs rulz-muted text-center')
                if self.on_goto is not None:
                    ui.button('Open Settings', icon='settings', on_click=lambda _=None: self.on_goto('settings'),
                              color=None).props('outline dense no-caps')
                return
            if notes or not read:
                ui.icon('info', size='lg').classes('rulz-muted')
            else:
                ui.icon('check_circle', size='lg').classes('rz-ok')
            ui.label(f'Nothing missing among the {read:,} workflow{"" if read == 1 else "s"} read.') \
                .classes('rz-title')

    def _render_item(self, item: dict[str, Any]) -> None:
        word, tone, meaning = _status(item)
        with ui.card().classes('w-full rulz-card p-4 gap-2 missing-item'):
            with ui.row().classes('w-full items-start justify-between gap-2 flex-wrap'):
                with ui.column().classes('gap-1 min-w-0 flex-1'):
                    with ui.row().classes('items-center gap-2 flex-wrap'):
                        ui.label(str(item.get('name') or '')).classes('text-sm font-semibold rulz-mono break-all')
                        if item.get('directory'):
                            ui.label(str(item['directory'])).classes('rz-badge rz-muted missing-folder')
                        ui.label(word).classes(f'rz-badge {tone} missing-status')
                    ui.label(meaning).classes('text-sm')
                    self._render_paths(item)
                    self._render_needed(item)
                    show_links(item.get('links'))
                self._render_action(item)

    @staticmethod
    def _render_paths(item: dict[str, Any]) -> None:
        files = item.get('files') or []
        for f in files[:FILES_SHOWN]:
            where = 'WSL' if f.get('side') == 'wsl' else 'Windows'
            ui.label(f'{where}: {f.get("path") or ""}').classes('text-xs rulz-mono rulz-muted break-all')
        rest = max(int(item.get('files_total') or 0), len(files)) - FILES_SHOWN
        if rest > 0:
            ui.label(f'and {rest:,} more file{"" if rest == 1 else "s"}').classes('text-xs rulz-muted')
        backup = item.get('backup') or {}
        if backup.get('copied_at'):
            ui.label(f'Backed up {fmt_date(backup["copied_at"])}').classes('text-xs rulz-muted missing-backup')
        if backup and not backup.get('connected'):
            ui.label('Connect the backup drive to copy it back.').classes('text-xs rz-warn missing-not-connected')
        entry = item.get('entry') or {}
        held = entry.get('files') or []
        if held and held[0].get('orig_path'):
            ui.label(f'Was at: {held[0]["orig_path"]}').classes('text-xs rulz-mono rulz-muted break-all')
        for key in ('problem', 'note'):  # as on the Holding tab; with a note, Restore says why it refuses
            if entry.get(key):
                ui.label(str(entry[key])).classes(f'text-xs rulz-muted break-all missing-entry-{key}')

    @staticmethod
    def _render_needed(item: dict[str, Any]) -> None:
        workflows = item.get('workflows') or []
        if not workflows:
            return
        with ui.column().classes('gap-0 missing-needed'):
            ui.label('Needed by').classes('text-xs font-semibold rulz-muted')
            for title in workflow_titles(workflows):
                ui.label(title).classes('text-xs break-all')
            if len(workflows) > WORKFLOWS_SHOWN:
                ui.label(f'and {len(workflows) - WORKFLOWS_SHOWN:,} more').classes('text-xs rulz-muted')

    def _render_action(self, item: dict[str, Any]) -> None:
        reason = item.get('reason')
        files = item.get('files') or []
        entry = item.get('entry')
        listed = [f for f in files if not f.get('restored')]  # a restored file has no Library row before a scan
        if reason in ('other_side', 'elsewhere') and listed and self.on_inspect is not None:
            key = str(listed[0].get('key') or '')
            ui.button('Show in Library', icon='visibility', on_click=lambda _=None, k=key: self.on_inspect(k),
                      color=None).props('outline dense no-caps size=sm')
        elif reason == 'inbox' and self.on_goto is not None:
            ui.button('Open the Inbox', icon='download', on_click=lambda _=None: self.on_goto('inbox'),
                      color=None).props('outline dense no-caps size=sm')
        elif reason == 'backup' and item.get('backup') and self.actions is not None:
            btn = ui.button('Copy back', icon='settings_backup_restore', color=None,
                            on_click=lambda _=None, i=item: self.actions.open_copy_back_missing(i)) \
                .props('outline dense no-caps size=sm')
            if not item['backup'].get('connected'):
                btn.disable()
                return
            self._restore_btns.append(btn)
            if self.busy:
                btn.disable()
        elif reason in ('holding', 'holding_elsewhere') and entry and self.actions is not None:
            btn = ui.button('Restore', icon='restore', on_click=lambda _=None, e=entry: self.actions.open_restore(e),
                            color=None).props('outline dense no-caps size=sm')
            if entry.get('state') in ('damaged', 'orphan'):  # the Library refuses these, as on the Holding tab
                btn.disable()
                btn.tooltip(str(entry.get('problem') or 'This entry cannot be used.'))
                return
            self._restore_btns.append(btn)
            if self.busy:
                btn.disable()
