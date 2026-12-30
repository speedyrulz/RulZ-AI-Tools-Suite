"""Keep one copy of each (0.9.0): pick a rule, review what would stay and what would go, then hand the chosen files to
the shared batch dialog.

`keep_one_plan` only names the keeper and the copies per duplicate group; nothing is checked on disk until the batch
dialog's `plan_batch` runs. The plan and the file records are fetched off the UI loop (`run.io_bound`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import background_tasks, run, ui

from .common import Pages, fmt_size, name_dialog, page_slot

RULES: dict[str, str] = {
    'folder': 'Keep the copy in a folder',
    'oldest': 'Oldest',
    'newest': 'Newest',
    'shortest': 'Shortest path',
}
TABULAR = 'font-variant-numeric: tabular-nums'


def keep_roots(library: Any) -> dict[str, str]:
    """The folders a kept copy can live in: turned on, and not a Hugging Face cache (it can remove files by itself)."""
    out: dict[str, str] = {}
    for r in library.roots() or []:
        if r.enabled and r.kind != 'hf_cache':
            out[r.id] = f'{r.label} ({"WSL" if r.side == "wsl" else "Windows"})'
    return out


def fetch_plan(library: Any, rule: str, root_id: str) -> dict[str, Any]:
    """keep_one_plan plus the records of the keepers and the copies (name, path, size), for display. Off the loop."""
    groups = library.keep_one_plan(rule, root_id if rule == 'folder' else '')
    files: dict[str, dict[str, Any]] = {}
    for g in groups:
        for key in [g.get('keeper_key'), *(g.get('delete_keys') or [])]:
            if key and key not in files:
                rec = library.file(key)
                if rec:
                    files[key] = rec
    return {'groups': list(groups), 'files': files}


class KeepOneDialog:
    """Rule, folder, the groups with a tick each, and Continue."""

    def __init__(self, library: Any, open_batch: Callable[[list[str], dict[str, str]], Any]) -> None:
        self.library = library
        self.open_batch = open_batch
        self.rule = 'oldest'
        self.root_id = ''
        self.groups: list[dict[str, Any]] = []
        self.files: dict[str, dict[str, Any]] = {}
        self.ticked: dict[str, bool] = {}  # sha256 -> ticked
        self.refusal = ''
        self.pending = True
        self.closed = False
        self.dialog: Any = None
        self.body: Any = None
        self.total_label: Any = None
        self.folder_select: Any = None
        self.continue_btn: Any = None
        self.open_error: Any = None  # why the batch dialog could not open (0.9.0): shown above the buttons
        self.on_closed: Callable[[KeepOneDialog], None] | None = None
        self._token = 0
        self._pages = Pages()

    @property
    def is_open(self) -> bool:
        dlg = self.dialog
        return dlg is not None and not self.closed and bool(dlg.value) and not getattr(dlg, 'is_deleted', False)

    def build(self) -> KeepOneDialog:
        roots = keep_roots(self.library)
        self.root_id = next(iter(roots), '')
        with page_slot(), ui.dialog() as dlg, ui.card().classes('rulz-card w-[820px] max-w-full p-5 gap-3'):
            name_dialog(dlg, 'Keep one copy of each')
            ui.label('Keep one copy of each').classes('text-lg font-semibold')
            ui.label('Pick which copy of every duplicate stays. The others go to Holding, where they can be restored '
                     'one at a time. You see the exact list before anything moves.').classes('text-sm rulz-muted')
            with ui.row().classes('w-full items-center gap-3 flex-wrap'):
                ui.select(options=RULES, value=self.rule, label='Which copy to keep',
                          on_change=lambda e: self._on_rule(e.value)).props('dense outlined options-dense') \
                    .classes('min-w-[240px]')
                self.folder_select = ui.select(options=roots, value=self.root_id or None, label='Folder',
                                               on_change=lambda e: self._on_folder(e.value)) \
                    .props('dense outlined options-dense').classes('min-w-[280px]')
                self.folder_select.set_visibility(self.rule == 'folder')
            self.total_label = ui.label('').classes('text-sm font-semibold').style(TABULAR)
            self.body = ui.column().classes('w-full gap-2 max-h-[55vh] overflow-auto')
            self.open_error = ui.label('').classes('text-sm rz-warn break-all')
            self.open_error.set_visibility(False)
            with ui.row().classes('w-full justify-end gap-2 pt-1'):
                ui.button('Cancel', on_click=dlg.close, color=None).props('flat dense no-caps')
                self.continue_btn = ui.button('Continue', icon='arrow_forward', on_click=self._continue, color=None) \
                    .props('unelevated dense no-caps color=primary')
                self.continue_btn.disable()
        self.dialog = dlg
        dlg.on_value_change(self._on_value)
        dlg.on('hide', lambda _=None: (self._mark_closed(), dlg.delete()))
        dlg.open()
        background_tasks.create(self.replan(), name='keep-one-plan')
        return self

    def _on_value(self, event: Any) -> None:
        if not getattr(event, 'value', True):
            self._mark_closed()

    def _mark_closed(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._token += 1
        if self.on_closed is not None:
            self.on_closed(self)

    def _on_rule(self, value: str) -> None:
        self.rule = value or 'oldest'
        if self.folder_select is not None:
            self.folder_select.set_visibility(self.rule == 'folder')
        background_tasks.create(self.replan(), name='keep-one-plan')

    def _on_folder(self, value: str) -> None:
        self.root_id = value or ''
        if self.rule == 'folder':
            background_tasks.create(self.replan(), name='keep-one-plan')

    async def replan(self) -> None:
        if self.closed:
            return
        self._token += 1
        token = self._token
        self.pending = True
        self._update_buttons()
        rule, root_id = self.rule, self.root_id
        try:
            got = await run.io_bound(fetch_plan, self.library, rule, root_id)
            refusal = ''
        except Exception as exc:
            got, refusal = {'groups': [], 'files': {}}, str(exc) or 'The plan could not be made.'
        if self.closed or token != self._token:
            return
        self.groups, self.files, self.refusal = got['groups'], got['files'], refusal
        for g in self.groups:  # a new group is ticked; a group the user unticked stays unticked (another rule, folder)
            if self._usable(g):
                self.ticked.setdefault(g['sha256'], True)
        self.pending = False
        self._render()

    @staticmethod
    def _usable(group: dict[str, Any]) -> bool:
        return bool(group.get('delete_keys')) and not group.get('skipped')

    def _chosen(self) -> list[dict[str, Any]]:
        return [g for g in self.groups if self._usable(g) and self.ticked.get(g['sha256'])]

    def _update_buttons(self) -> None:
        chosen = self._chosen()
        if self.total_label is not None:
            n_files = sum(len(g['delete_keys']) for g in chosen)
            total = sum(int(g.get('size') or 0) * len(g['delete_keys']) for g in chosen)
            self.total_label.set_text(
                '' if self.pending or self.refusal else
                f'{len(chosen):,} of {len(self.groups):,} group{"" if len(self.groups) == 1 else "s"} ticked · '
                f'{n_files:,} file{" goes" if n_files == 1 else "s go"} to Holding · up to {fmt_size(total)} to free')
        if self.continue_btn is not None:
            if chosen and not self.pending and not self.refusal:
                self.continue_btn.enable()
            else:
                self.continue_btn.disable()

    def _on_tick(self, sha: str, value: bool) -> None:
        self.ticked[sha] = bool(value)
        self._update_buttons()

    def _line(self, key: str, fallback: str = '') -> tuple[str, str, Any]:
        rec = self.files.get(key) or {}
        return str(rec.get('name') or fallback or key), str(rec.get('path') or ''), rec.get('size')

    def _render(self) -> None:
        if self.body is None or self.closed:
            return
        self.body.clear()
        with self.body:
            if self.refusal:
                with ui.row().classes('w-full items-start gap-2 rz-banner err no-wrap'):
                    ui.icon('block')
                    ui.label(self.refusal).classes('text-sm')
            elif not self.groups:
                ui.label('There are no duplicate files.').classes('text-sm rulz-muted')
            self._pages.draw(self.groups, self._render_group)  # the total above counts every group
        self._update_buttons()

    def _render_group(self, g: dict[str, Any]) -> None:
        sha = str(g.get('sha256') or '')
        usable = self._usable(g)
        with ui.card().classes('w-full rulz-card p-3 gap-1'):
            with ui.row().classes('w-full items-center gap-2 no-wrap'):
                if usable:
                    tick = ui.checkbox(value=self.ticked.get(sha, True),
                                       on_change=lambda e, s=sha: self._on_tick(s, e.value)) \
                        .props('dense').classes('group-tick')
                    kept_name = self._line(g.get('keeper_key') or '')[0]
                    tick.props['aria-label'] = f'Move the extra copies of {kept_name} to Holding'
                n = len(g.get('delete_keys') or [])
                ui.label(f'{fmt_size(g.get("size"))} each').classes('text-sm font-medium').style(TABULAR)
                if usable:
                    ui.label(f'{n} to Holding').classes('rz-badge rz-accent')
                ui.label(f'SHA-256: {sha[:16]}...').classes('text-xs rulz-mono rulz-muted ml-auto')
            if g.get('skipped'):
                with ui.row().classes('w-full items-start gap-2 no-wrap'):
                    ui.icon('info').classes('text-base rulz-muted')
                    ui.label(str(g['skipped'])).classes('text-xs rz-warn')
            if g.get('keeper_key'):
                name, path, _size = self._line(g['keeper_key'])
                with ui.row().classes('w-full items-start gap-2 no-wrap'):
                    ui.icon('push_pin').classes('rz-ok text-base')
                    with ui.column().classes('gap-0 min-w-0 flex-1'):
                        ui.label(f'Kept: {name}').classes('text-sm font-medium break-all')
                        ui.label(path).classes('text-xs rulz-mono rulz-muted break-all')
            for key in g.get('delete_keys') or []:
                name, path, _size = self._line(key)
                with ui.row().classes('w-full items-start gap-2 no-wrap'):
                    ui.icon('inventory').classes('text-base rulz-muted')
                    with ui.column().classes('gap-0 min-w-0 flex-1'):
                        ui.label(f'To Holding: {name}').classes('text-sm break-all')
                        ui.label(path).classes('text-xs rulz-mono rulz-muted break-all')
            for left in g.get('left_alone') or []:
                with ui.row().classes('w-full items-start gap-2 no-wrap'):
                    ui.icon('lock').classes('text-base rulz-muted')
                    with ui.column().classes('gap-0 min-w-0 flex-1'):
                        ui.label(f'Left alone: {left.get("name") or left.get("key") or ""}') \
                            .classes('text-sm break-all')
                        ui.label(str(left.get('path') or '')).classes('text-xs rulz-mono rulz-muted break-all')
                        ui.label(str(left.get('reason') or '')).classes('text-xs rz-warn')

    def _continue(self) -> None:
        chosen = self._chosen()
        if self.pending or self.closed or not chosen:
            return
        keys: list[str] = []
        keep: dict[str, str] = {}
        for g in chosen:
            for dk in g['delete_keys']:
                keys.append(dk)
                keep[dk] = g['keeper_key']
        # the batch dialog opens first; this dialog closes only when it did, else it stays with its ticks
        got = self.open_batch(keys, keep)
        if got is None or isinstance(got, str):
            why = got or 'The list of files to move could not be opened.'
            if self.open_error is not None:
                self.open_error.set_text(why)
                self.open_error.set_visibility(True)
            return
        self._mark_closed()
        self.dialog.close()
