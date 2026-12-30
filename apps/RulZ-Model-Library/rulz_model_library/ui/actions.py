"""Dialogs for the file actions (rename, move, delete, restore, empty) and their shared pieces.

Every dialog shows the Library's dry-run plan (`plan_action`) before anything changes, and the confirm button stays
off while there is a refusal. The Library methods can run the WSL agent, so they are always called through
`run.io_bound`. The UI only ever sends keys, root ids, entry ids and names.
"""

from __future__ import annotations

import asyncio
import posixpath
from collections.abc import Callable
from typing import Any

from nicegui import background_tasks, run, ui

from .batch_dialog import BatchDialog
from .common import DEBOUNCE_SECONDS, fmt_size, in_slot, keep_focus, name_dialog, notify_error, page_slot
from .keep_one_dialog import KeepOneDialog

BUSY_TEXT = 'Another file action or a scan is running: wait for it to finish.'

OP_LABELS: dict[str, str] = {
    'rename': 'Renaming',
    'move': 'Moving',
    'delete': 'Deleting',
    'restore': 'Restoring',
    'batch': 'Moving to Holding',
    'inbox-batch': 'Moving from Downloads',
    'empty': 'Emptying the holding folder',
    'auto-empty': 'Removing expired held files',
    'backup': 'Backing up',
    'backup-batch': 'Backing up',
    'backup-check': 'Checking the backups',
    'copy-back': 'Copying back',
    'repair': 'Repairing',
}

REASON_LABELS: dict[str, str] = {'delete': 'Deleted', 'move-source': 'Moved: original',
                                 'repair': 'Repaired: the changed file'}


def holding_days(library: Any) -> int:
    try:
        return int(getattr(library.settings(), 'holding_days', 30))
    except (TypeError, ValueError):
        return 30


def holding_sentence(days: int) -> str:
    if days > 0:
        return f'They are removed for good after {days} day{"" if days == 1 else "s"}.'
    return 'They are kept until you empty them on the Holding tab.'


def action_block_reason(library: Any, rec: dict[str, Any]) -> str:
    """Why file actions are off for this record ('' = allowed). Mirrors the Library's own refusal texts."""
    blocker = getattr(library, 'repair_blocker', None)  # 0.17.0: a repair of this file is open
    why = str(blocker(rec) or '') if callable(blocker) else ''
    if why:
        return why
    if rec.get('actions_allowed'):
        return ''
    root = next((r for r in (library.roots() or []) if r.id == rec.get('root_id')), None)
    if (root is not None and root.kind == 'hf_cache') or isinstance(rec.get('hf'), dict):
        return 'Hugging Face cache files are look-only.'
    if rec.get('is_link') and not rec.get('size') and rec.get('error'):
        return 'This link points to a missing file.'
    if root is not None and not root.enabled:
        return 'That source is turned off.'
    if rec.get('side') == 'wsl':
        return 'WSL is not available.'
    return 'File actions are not available for this file.'


def sort_files(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The model file first, side files after (the sort keeps each group's own order)."""
    return sorted(files, key=lambda f: 0 if f.get('model') else 1)


def _takes(fn: Any, name: str) -> bool:
    """fn accepts the keyword `name` (a Library of this version; older stand-ins in tests do not)."""
    import inspect
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# codes of a refused start after which the dialog plans again: the files changed, or (a repair, 0.17.0) the chosen
# healthy copy cannot be used any more
REPLAN_CODES = ('changed', 'donor-gone')
PENDING_LEFT_OUT = 'never confirmed'  # in the Library's refusal of a pending entry for Empty all (0.9.0)


def plan_empty(library: Any, entry_ids: list[str], names: dict[str, str] | None = None,
               all_: bool = False) -> dict[str, Any]:
    """Plan emptying many held entries at once: the usable ones go into the plan, the refused ones are listed.

    `entry_ids`, `fingerprint` (one per usable entry, same order), `files` and `warnings` cover only the usable
    entries, so a confirm sends exactly those. `skipped` is `[{entry, name, reason}]`. The plan is ok when at least
    one entry is usable. With none usable it is a refusal: for a single entry that entry's own reason.

    A library with `plan_empty_entries` plans them all in one call (each holding folder listed once, the same answer
    per entry); otherwise `plan_action` runs per entry. all_ (Empty all, 0.9.0): entries whose kept copy was never
    confirmed after a Keep one copy move are left out, and a warning says how many and why."""
    names = names or {}
    merged: dict[str, Any] = {'ok': False, 'refusal': '', 'files': [], 'target': '', 'cross': False,
                              'needs_hash': False, 'warnings': [], 'fingerprint': [], 'entry_ids': [],
                              'skipped': []}
    entry_ids = list(entry_ids)
    answers: list[dict[str, Any]] | None = None
    plan_many = getattr(library, 'plan_empty_entries', None)
    if callable(plan_many):
        try:
            answers = list(plan_many(entry_ids, empty_all=True) if all_ and _takes(plan_many, 'empty_all')
                           else plan_many(entry_ids))
            if len(answers) != len(entry_ids):
                raise ValueError('The plan did not answer for every entry.')
        except Exception as exc:  # counts as a refusal of every entry
            answers = [{'ok': False, 'refusal': str(exc)} for _ in entry_ids]
    for n, eid in enumerate(entry_ids):
        if answers is not None:
            one = answers[n]
        else:
            try:
                one = library.plan_action('empty', entry=eid)
            except Exception as exc:  # one entry that cannot be planned must not stop the others
                one = {'ok': False, 'refusal': str(exc)}
        if one.get('ok'):
            merged['entry_ids'].append(eid)
            merged['files'] += one.get('files') or []
            merged['fingerprint'].append(one.get('fingerprint'))  # one per entry, in order
            for w in one.get('warnings') or []:
                if w not in merged['warnings']:
                    merged['warnings'].append(w)
        else:
            reason = one.get('refusal') or 'Cannot empty this entry.'
            fallback = str(eid).rsplit('|', 1)[-1]
            merged['skipped'].append({'entry': eid, 'name': names.get(eid) or fallback, 'reason': reason})
    pending = sum(1 for s in merged['skipped'] if PENDING_LEFT_OUT in str(s.get('reason') or ''))
    if all_ and pending:
        merged['warnings'].insert(0, ('%d held entr%s left out: %s kept copy was never confirmed after the move. '
                                      'Check it, then empty %s on %s own.')
                                  % (pending, 'y is' if pending == 1 else 'ies are', 'its' if pending == 1 else 'their',
                                     'it' if pending == 1 else 'them', 'its' if pending == 1 else 'their'))
    n = len(merged['entry_ids'])
    if n:
        merged['ok'] = True
        merged['title'] = 'Remove for good' if n == 1 else f'Remove {n} held entries for good'
        if merged['skipped']:
            k = len(merged['skipped'])
            rest = ('The other one cannot be removed and is left as it is.' if k == 1
                    else f'The other {k} cannot be removed and are left as they are.')
            merged['summary'] = f'{n} of {len(entry_ids)} held entries will be removed for good. {rest}'
    elif len(entry_ids) == 1 and merged['skipped']:
        merged['refusal'] = merged['skipped'][0]['reason']
    else:
        merged['refusal'] = 'None of these held entries can be removed.'
    return merged


class PlanDialog:
    """One confirm dialog: optional inputs, the plan, Cancel and one confirm button.

    `snapshot()` reads the inputs (on the event loop) and returns the keyword arguments for `planner`, which is run
    off the loop. `confirm(inputs, plan)` starts the action with exactly the inputs that produced the plan on screen
    and that plan (its 'fingerprint'); a ValueError from it is shown and the dialog stays open. When the Library
    answers that the files changed since the plan (a code of REPLAN_CODES), the dialog plans again and shows the new
    plan, and the user has to confirm again. Confirm stays off while an input change waits for its new plan.
    `cancel()` stops the running action: it is called when Cancel was pressed before the start had answered.
    """

    def __init__(self, title: str, confirm_label: str, planner: Callable[..., dict],
                 confirm: Callable[[dict, dict], Any],
                 snapshot: Callable[[], dict] | None = None, danger: bool = False,
                 intro: list[str] | None = None, on_done: Callable[[], None] | None = None) -> None:
        self.title = title
        self.confirm_label = confirm_label
        self.planner = planner
        self.confirm_fn = confirm
        self.snapshot = snapshot or (lambda: {})
        self.danger = danger
        self.intro = intro or []
        self.on_done = on_done
        self.dialog: Any = None
        self.title_label: Any = None
        self.plan_box: Any = None
        self.confirm_btn: Any = None
        self.plan: dict[str, Any] = {}
        self.plan_inputs: dict[str, Any] = {}  # the snapshot that produced the plan on screen
        self.pending = False  # an input changed and its new plan is not on screen yet
        self._token = 0
        self._confirming = False
        self.initial: Any = None  # the first plan, started when the dialog opens
        self.page: Any = None  # the page's own layout, for messages after the dialog is gone
        self.closed = False  # the dialog was closed: nothing is drawn into it any more
        self.on_closed: Callable[[PlanDialog], None] | None = None
        self.cancel: Callable[[], None] | None = None  # set by ActionDialogs._open
        self.untrusted = False  # an unexpected error: Confirm stays off, the user closes the dialog and opens it again

    @property
    def is_open(self) -> bool:
        dlg = self.dialog
        return dlg is not None and not self.closed and bool(dlg.value) and not getattr(dlg, 'is_deleted', False)

    def _on_dialog_value(self, event: Any) -> None:
        if not getattr(event, 'value', True):
            self._mark_closed()

    def _mark_closed(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._token += 1  # a plan that is still being worked out is dropped when it returns
        if self.on_closed is not None:
            self.on_closed(self)

    def build(self, inputs: Callable[[], None] | None = None) -> PlanDialog:
        self.page = page_slot()
        with self.page, ui.dialog() as dlg, ui.card().classes('rulz-card w-[680px] max-w-full p-5 gap-3'):
            name_dialog(dlg, self.title)
            self.title_label = ui.label(self.title).classes('text-lg font-semibold')
            for line in self.intro:
                ui.label(line).classes('text-sm rulz-muted')
            if inputs is not None:
                inputs()
            self.plan_box = ui.column().classes('w-full gap-2')
            with ui.row().classes('w-full justify-end gap-2 pt-1'):
                ui.button('Cancel', on_click=dlg.close, color=None).props('flat dense no-caps')
                self.confirm_btn = ui.button(self.confirm_label, on_click=self._confirm, color=None)
                if self.danger:
                    self.confirm_btn.props('unelevated dense no-caps').classes('rz-danger-btn')
                else:
                    self.confirm_btn.props('unelevated dense no-caps color=primary')
        self.dialog = dlg
        self.confirm_btn.disable()
        dlg.on_value_change(self._on_dialog_value)
        dlg.on('hide', lambda _=None: (self._mark_closed(), dlg.delete()))
        dlg.open()
        self.initial = background_tasks.create(self.replan(), name='plan-dialog')
        return self

    def schedule(self) -> Any:
        """Called when an input changes: wait a moment for more typing, then plan again."""
        return self._debounced()

    async def _debounced(self) -> None:
        self._token += 1
        token = self._token
        self.pending = True
        if self.confirm_btn is not None:
            self.confirm_btn.disable()
        await asyncio.sleep(DEBOUNCE_SECONDS)
        if token == self._token and not self.closed:
            await self.replan()

    async def replan(self) -> None:
        if self.closed:
            return
        self._token += 1
        token = self._token
        if self.confirm_btn is None:
            return
        self.pending = True
        self.confirm_btn.disable()
        kwargs: dict[str, Any] = {}
        try:
            kwargs = self.snapshot()
            plan = await run.io_bound(self.planner, **kwargs)
        except Exception as exc:  # a dialog must never crash
            plan = {'ok': False, 'refusal': str(exc), 'files': [], 'target': '', 'cross': False,
                    'needs_hash': False, 'warnings': []}
        if self.closed or token != self._token or self.plan_box is None:
            return
        self.plan_inputs = dict(kwargs)
        self.pending = False
        self.render(plan)

    def render(self, plan: dict[str, Any]) -> None:
        self.plan = plan
        if plan.get('title') and self.title_label is not None:
            self.title_label.set_text(str(plan['title']))  # the count of what will really be removed
            name_dialog(self.dialog, str(plan['title']))
        self.plan_box.clear()
        with self.plan_box:
            refusal = plan.get('refusal') or ''
            if refusal:
                with ui.row().classes('w-full items-start gap-2 rz-banner err no-wrap'):
                    ui.icon('block')
                    ui.label(refusal).classes('text-sm')
            skipped = list(plan.get('skipped') or [])
            if plan.get('summary'):
                ui.label(str(plan['summary'])).classes('text-sm font-medium')
            if skipped and (plan.get('ok') or len(skipped) > 1):
                with ui.column().classes('w-full gap-1 rz-banner info'):
                    ui.label(f'Left as they are ({len(skipped)})').classes('text-sm font-semibold')
                    for s in skipped:
                        with ui.column().classes('w-full gap-0'):
                            ui.label(str(s.get('name') or '')).classes('text-xs font-medium break-all')
                            ui.label(str(s.get('reason') or '')).classes('text-xs rz-warn')
            files = sort_files(list(plan.get('files') or []))
            if files:
                total = sum(int(f.get('size') or 0) for f in files)
                ui.label(f'{len(files)} file{"" if len(files) == 1 else "s"} · {fmt_size(total)}') \
                    .classes('text-xs font-semibold rulz-muted uppercase')
                with ui.column().classes('w-full rz-box p-2 gap-0 max-h-56 overflow-auto'):
                    for f in files:
                        with ui.row().classes('w-full items-center justify-between gap-2 py-1 rz-file-row no-wrap'):
                            with ui.column().classes('gap-0 min-w-0 flex-1'):
                                ui.label(str(f.get('path') or '')).classes('text-xs rulz-mono break-all')
                                if not f.get('model'):
                                    ui.label('Side file').classes('text-xs rulz-faint')
                            ui.label(fmt_size(f.get('size'))).classes('text-xs rulz-mono rulz-muted')
            if plan.get('target'):
                ui.label('Target').classes('text-xs font-semibold rulz-muted uppercase')
                ui.label(str(plan['target'])).classes('text-xs rulz-mono break-all')
            if plan.get('cross'):
                with ui.column().classes('w-full gap-1 rz-banner info'):
                    ui.label('Copy and verify').classes('text-sm font-semibold')
                    ui.label('The file is copied, the copy is read back and compared with the original, and only '
                             'then does the original go to the holding folder. That reads the whole file twice and '
                             'can take minutes for big files.').classes('text-xs')
                    if plan.get('needs_hash'):
                        ui.label('The original has no current hash yet, so it is hashed first.').classes('text-xs')
            for w in plan.get('warnings') or []:
                with ui.row().classes('w-full items-start gap-2 no-wrap'):
                    ui.icon('warning_amber').classes('rz-warn text-base')
                    ui.label(str(w)).classes('text-xs rz-warn')
        if plan.get('ok') and not refusal and not self.untrusted:
            self.confirm_btn.enable()
        else:
            self.confirm_btn.disable()

    async def _confirm(self) -> None:
        if self._confirming or self.pending or self.closed or self.untrusted or not self.plan.get('ok'):
            return
        self._confirming = True
        self.confirm_btn.disable()
        try:
            await self.confirm_fn(dict(self.plan_inputs), dict(self.plan))
        except ValueError as exc:
            with in_slot(self.page):  # the dialog may be closed, and deleted, by now
                notify_error(str(exc))
            self._confirming = False
            if self.closed:
                return
            if getattr(exc, 'code', '') in REPLAN_CODES:
                await self.replan()  # show what is there now; the user confirms again
            elif self.plan.get('ok') and not self.pending:
                self.confirm_btn.enable()
            return
        except Exception as exc:
            # Unexpected: it is not known what state the Library is in, so this plan is not trusted any more.
            # Confirm stays off; the user closes the dialog and opens it again for a fresh plan.
            with in_slot(self.page):  # the dialog may be closed, and deleted, by now
                notify_error(f'Could not start the action: {exc}')
            self._confirming = False
            self.untrusted = True
            if not self.closed:
                self.confirm_btn.disable()
                with self.plan_box:
                    with ui.row().classes('w-full items-start gap-2 rz-banner err no-wrap'):
                        ui.icon('block')
                        ui.label('Something went wrong, so this plan cannot be used. Close this window and open '
                                 'it again.').classes('text-sm')
            return
        self._confirming = False
        if self.closed:  # Cancel was pressed while the plan was made again
            self._cancel_late()
        else:
            self.dialog.close()
        if self.on_done is not None:
            with in_slot(self.page):  # the dialog, and the button that was clicked in it, may be deleted by now
                self.on_done()

    def _cancel_late(self) -> None:
        """The dialog was closed with Cancel before the start had answered: the run that did start is stopped."""
        try:
            if self.cancel is not None:
                self.cancel()
        except Exception as exc:
            with in_slot(self.page):
                notify_error(f'Could not cancel: {exc}')


class ActionDialogs:
    """Opens the action dialogs. One instance is shared by the Library, Duplicates and Holding tabs."""

    def __init__(self, library: Any, on_started: Callable[[], None] | None = None) -> None:
        self.library = library
        self.on_started = on_started
        self.busy = False
        self.last_key = ''  # key of the file the latest rename/move/delete was started on
        self.last_root_id = ''  # root of the entry the latest restore or copy back was started on
        self.last_backup_sha = ''  # content of the latest copy back (0.16.0)
        self.backup_keys: dict[str, str] = {}  # content -> file key, of the latest backup (for Re-check)
        self.dialogs: list[PlanDialog] = []
        self.refusal = ''  # why the latest dialog could not open

    def _guard(self, opener: Any = None) -> bool:
        """May a dialog open now? opener: the dialog that opens this one and closes once it is open (Keep one copy
        of each opens the batch dialog). The reason of a refusal is in self.refusal."""
        self.refusal = ''
        if self.busy:
            self.refusal = BUSY_TEXT
            notify_error(BUSY_TEXT)
            return False
        # one dialog at a time: a double click on a button opens the dialog once
        self.dialogs = [d for d in self.dialogs if d.is_open]
        if any(d is not opener for d in self.dialogs):
            self.refusal = 'Another dialog is open: close it first.'
            return False
        return True

    def _forget(self, pd: PlanDialog) -> None:
        if pd in self.dialogs:
            self.dialogs.remove(pd)

    def _started(self) -> None:
        if self.on_started is not None:
            self.on_started()
        keep_focus()

    def _record(self, key: str) -> dict[str, Any] | None:
        rec = self.library.file(key)
        if not rec:
            notify_error('That file is not in the library any more.')
        return rec

    def _open(self, pd: PlanDialog, inputs: Callable[[], None] | None = None) -> PlanDialog:
        pd.on_closed = self._forget
        pd.cancel = lambda: self.library.cancel_action()
        self.dialogs.append(pd)
        pd.build(inputs)
        return pd

    def open_rename(self, key: str) -> PlanDialog | None:
        if not self._guard():
            return None
        rec = self._record(key)
        if rec is None:
            return None
        stem, ext = posixpath.splitext(rec.get('name', ''))
        fields: dict[str, Any] = {}

        def new_name() -> str:
            return (fields['name'].value or '').strip() + ext

        async def confirm(inputs: dict, plan: dict) -> None:
            await run.io_bound(self.library.rename, key, inputs['new_name'], plan.get('fingerprint'))
            self.last_key = key

        pd = PlanDialog('Rename file', 'Rename', self.library.plan_action, confirm,
                        snapshot=lambda: {'op': 'rename', 'key': key, 'new_name': new_name()},
                        intro=[f'The file stays in its folder. Its extension ({ext}) is kept.' if ext
                               else 'The file stays in its folder.'],
                        on_done=self._started)

        def inputs() -> None:
            inp = ui.input(label='New name', value=stem, on_change=lambda _=None: pd.schedule()) \
                .props('dense outlined autofocus').classes('w-full rulz-mono')
            if ext:
                with inp.add_slot('append'):
                    ui.label(ext).classes('text-sm rulz-mono rulz-muted')
            fields['name'] = inp

        return self._open(pd, inputs)

    def open_move(self, key: str) -> PlanDialog | None:
        if not self._guard():
            return None
        rec = self._record(key)
        if rec is None:
            return None
        roots = [r for r in (self.library.roots() or []) if r.enabled and r.kind != 'hf_cache']
        if not roots:
            notify_error('No source is turned on to move the file to.')
            return None
        options = {r.id: f'{r.label} ({"WSL" if r.side == "wsl" else "Windows"})' for r in roots}
        other = next((r.id for r in roots if r.id != rec.get('root_id')), '')
        start = other or (rec.get('root_id') if rec.get('root_id') in options else roots[0].id)
        fields: dict[str, Any] = {}

        def values() -> dict:
            return {'op': 'move', 'key': key, 'root_id': fields['root'].value or '',
                    'folder': (fields['folder'].value or '').strip()}

        async def confirm(inputs: dict, plan: dict) -> None:
            await run.io_bound(self.library.move, key, inputs['root_id'], inputs['folder'], plan.get('fingerprint'))
            self.last_key = key

        pd = PlanDialog('Move file', 'Move', self.library.plan_action, confirm, snapshot=values,
                        intro=['Pick the source to move the file to, and an optional sub-folder inside it. '
                               'Hugging Face caches are not offered.'],
                        on_done=self._started)

        def inputs() -> None:
            fields['root'] = ui.select(options=options, value=start, label='Move to source',
                                       on_change=lambda _=None: pd.schedule()) \
                .props('dense outlined options-dense').classes('w-full')
            fields['folder'] = ui.input(label='Sub-folder (optional)', placeholder='loras/styles',
                                        on_change=lambda _=None: pd.schedule()) \
                .props('dense outlined stack-label').classes('w-full rulz-mono')

        return self._open(pd, inputs)

    def open_delete(self, key: str) -> PlanDialog | None:
        if not self._guard():
            return None
        rec = self._record(key)
        if rec is None:
            return None
        days = holding_days(self.library)

        async def confirm(inputs: dict, plan: dict) -> None:
            await run.io_bound(self.library.delete, key, plan.get('fingerprint'))
            self.last_key = key

        pd = PlanDialog('Delete file', 'Delete', self.library.plan_action, confirm,
                        snapshot=lambda: {'op': 'delete', 'key': key}, danger=True,
                        intro=[f'{rec.get("name", "")}',
                               'The file goes to the holding folder on the same drive. That frees no space yet. '
                               + holding_sentence(days)],
                        on_done=self._started)
        return self._open(pd)

    def open_batch(self, keys: list[str], keep: dict[str, str] | None = None, title: str = 'Move to Holding',
                   intro: list[str] | None = None, opener: Any = None) -> BatchDialog | None:
        """The shared batch dialog (Keep one copy of each, the Runs view, the Library's ticked files): plan, Move to
        Holding, progress, result.
        opener: the dialog that asked for it (it stays open until this one is open)."""
        if not self._guard(opener):
            return None
        if not keys:
            self.refusal = 'Choose at least one file.'
            notify_error('Choose at least one file.')
            return None
        bd = BatchDialog(self.library, keys, keep, title=title, intro=intro, on_done=self._started)
        bd.on_closed = self._forget
        self.dialogs.append(bd)  # type: ignore[arg-type]
        return bd.build()

    def open_inbox_move(self, items: list[dict[str, Any]]) -> BatchDialog | None:
        """The Inbox tab's Move ticked: one plan for the ticked downloads, a confirm, progress, result.
        items: [{'key', 'root_id', 'folder'}]."""
        if not self._guard():
            return None
        if not items:
            self.refusal = 'Choose at least one file.'
            notify_error('Choose at least one file.')
            return None
        from .inbox_tab import InboxMoveDialog  # the Inbox tab imports this module
        bd = InboxMoveDialog(self.library, items, on_done=self._started)
        bd.on_closed = self._forget
        self.dialogs.append(bd)  # type: ignore[arg-type]
        return bd.build()

    def open_backup(self, shas: list[str], on_done: Callable[[], None] | None = None) -> BatchDialog | None:
        """The Backup tab's Back up ticked: one plan for the ticked contents, a confirm, progress, result."""
        if not self._guard():
            return None
        if not shas:
            self.refusal = 'Choose at least one file.'
            notify_error('Choose at least one file.')
            return None
        from .backup_tab import BackupDialog  # the Backup tab imports this module
        bd = BackupDialog(self.library, shas, self, on_done=on_done or self._started)
        bd.on_closed = self._forget
        self.dialogs.append(bd)  # type: ignore[arg-type]
        return bd.build()

    def open_repair(self, key: str) -> PlanDialog | None:
        """The Problems tab's Repair from a healthy copy (0.17.0)."""
        if not self._guard():
            return None
        rec = self._record(key)
        if rec is None:
            return None
        from .repair_dialog import open_repair_dialog  # the repair dialog imports this module
        return open_repair_dialog(self, rec)

    def open_copy_back(self, item: dict[str, Any]) -> PlanDialog | None:
        """Copy one backup back. item: see backup_tab.open_copy_back_dialog."""
        if not self._guard():
            return None
        from .backup_tab import open_copy_back_dialog  # the Backup tab imports this module
        return open_copy_back_dialog(self, item)

    async def open_copy_back_missing(self, missing: dict[str, Any]) -> PlanDialog | None:
        """Copy back from the Missing view: the folder the file was in is read from the backup list first."""
        backup = missing.get('backup') or {}
        sha = str(backup.get('sha256') or '')
        if not sha or not self._guard():
            return None
        page = page_slot()  # the card that was clicked may be drawn again while the list is read
        try:
            data = await run.io_bound(self.library.backup_list)
        except Exception:
            data = {}  # the folder is then chosen by hand
        found = next((i for i in (data or {}).get('items') or [] if i.get('sha256') == sha), {})
        with page:
            return self.open_copy_back({'sha256': sha, 'name': found.get('backup_name') or backup.get('name') or '',
                                        'origin': found.get('origin'),
                                        'directory': missing.get('directory') or ''})

    def open_keep_one(self) -> KeepOneDialog | None:
        """Keep one copy of each duplicate group: rule, groups with a tick each, then the shared batch dialog."""
        if not self._guard():
            return None
        def open_after(keys: list[str], keep: dict[str, str]) -> BatchDialog | str:
            bd = self.open_batch(keys, keep, title='Keep one copy of each', opener=kd,
                                 intro=['The kept copy of each group stays where it is. The other copies go to '
                                        'Holding.'])
            return bd if bd is not None else (self.refusal or 'The list of files to move could not be opened.')

        kd = KeepOneDialog(self.library, open_after)
        kd.on_closed = self._forget
        self.dialogs.append(kd)  # type: ignore[arg-type]
        return kd.build()

    def open_restore(self, entry: dict[str, Any]) -> PlanDialog | None:
        if not self._guard():
            return None
        entry_id = entry.get('entry', '')
        files = entry.get('files') or []
        title_name = files[0]['name'] if files else entry.get('id', '')
        fields: dict[str, Any] = {}

        def new_name() -> str:
            return (fields['name'].value or '').strip() if 'name' in fields else ''

        async def confirm(inputs: dict, plan: dict) -> None:
            await run.io_bound(self.library.restore, entry_id, inputs['new_name'], plan.get('fingerprint'))
            self.last_root_id = entry.get('root_id') or ''

        pd = PlanDialog('Restore file', 'Restore', self.library.plan_action, confirm,
                        snapshot=lambda: {'op': 'restore', 'entry': entry_id, 'new_name': new_name()},
                        intro=[str(title_name), 'The files go back to where they were. Nothing is overwritten.'],
                        on_done=self._started)

        def inputs() -> None:
            fields['name'] = ui.input(label='New name (only if the original name is taken)',
                                      on_change=lambda _=None: pd.schedule()) \
                .props('dense outlined').classes('w-full rulz-mono')

        return self._open(pd, inputs)

    def open_empty(self, entries: list[dict[str, Any]], all_: bool = False) -> PlanDialog | None:
        """Remove held entries for good: lists every file with the total size; cannot be undone. all_ (Empty all):
        entries whose kept copy was never confirmed are left out."""
        if not self._guard():
            return None
        if not entries:
            notify_error('Nothing is held.')
            return None
        ids = [e['entry'] for e in entries]
        library = self.library

        names: dict[str, str] = {}
        for e in entries:
            files = e.get('files') or []
            names[e['entry']] = str((files[0].get('name') if files else '') or e.get('id') or '')

        def planner(entry_ids: list[str]) -> dict:
            return plan_empty(library, entry_ids, names, all_=all_)

        async def confirm(inputs: dict, plan: dict) -> None:
            # only the entries that were usable when planned, with their own fingerprints: the Library refuses
            # the whole call at the first unusable entry
            if all_ and _takes(library.empty, 'empty_all'):
                await run.io_bound(library.empty, list(plan['entry_ids']), plan.get('fingerprint'), True)
            else:
                await run.io_bound(library.empty, list(plan['entry_ids']), plan.get('fingerprint'))

        n = len(ids)
        pd = PlanDialog('Remove for good' if n == 1 else f'Remove {n} held entries for good', 'Remove for good',
                        planner, confirm, snapshot=lambda: {'entry_ids': ids}, danger=True,
                        intro=['These files are deleted from the holding folder. This cannot be undone.'],
                        on_done=self._started)
        return self._open(pd)
