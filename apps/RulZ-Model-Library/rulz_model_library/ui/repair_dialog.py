"""Repair from a healthy copy (0.17.0): the dialog of the Problems tab, and the words of a running and an ended repair.

Which healthy copy, and everything that would happen, comes from the Library (repair_donors, repair_plan). Both can run
the WSL agent and read a backup drive, so they are only called off the UI loop, and only while the dialog is open. Names
and paths are shown as plain text only. Both looks use the same code.
"""

from __future__ import annotations

from typing import Any

from nicegui import run, ui

from .actions import REPLAN_CODES, ActionDialogs, PlanDialog
from .common import fmt_size

TITLE = 'Repair from a healthy copy'
SIDE_WORDS = {'win': 'Windows', 'wsl': 'WSL'}
TOP_TEXT = 'Progress and Cancel are at the top of the page. Cancel works until the damaged file is moved.'
RECOVERY_NAME = 'an unfinished repair'  # the name the Library gives the look at open repairs when it starts

PHASE_WORDS = {'check': 'reading the damaged file', 'copy': 'copying the healthy copy', 'verify': 'reading back',
               'place': 'putting it in place', 'record': 'updating the library list',
               'look': 'reading the files to see what is there'}
CANCELLABLE = ('check', 'copy', 'verify')  # the long part: nothing has been moved yet
WITH_AMOUNT = CANCELLABLE + ('look',)  # 'look': a look at an open repair, which reads whole files

# the state of an open repair -> the word its notice starts with
STATE_WORDS = {'waiting': 'Not looked at yet', 'unclear': 'Not known', 'busy': 'Still busy',
               'unreachable': 'Cannot be reached', 'stuck': 'Stopped half way', 'other-file': 'Another file is there',
               'name-taken': 'Name taken', 'repaired': 'Waits for a scan', 'undone': 'Waits for a scan',
               'put-back': 'Waits for a scan', 'index': 'List not updated', 'moved-away': 'Not there any more',
               'unsaved': 'Ended, but not saved'}

DONOR_WENT = 'That healthy copy cannot be used any more, so the copies were looked up again. Check the choice.'
ONLY_FAILED = ('Every copy that is left gave wrong contents when it was used for a repair. Choose one to try it again: '
               'it is compared while it is copied, and only a copy that matches is used.')

STILL_OPEN_END = 'The repair stays open.'


def progress_label(name: str) -> str:
    if name == RECOVERY_NAME:
        return 'Looking at ' + name
    return f'Repairing {name}'.strip()


def progress_text(act: dict[str, Any]) -> str:
    """The line under the running repair: the step in words, and how far a long part is (it reads or writes the file
    up to three times, so bytes would confuse)."""
    phase = str(act.get('phase') or '')
    words = PHASE_WORDS.get(phase, phase)
    done, total = int(act.get('done') or 0), int(act.get('total') or 0)
    if has_amount(act) and total > 0:
        words += f' · {min(done * 100 // total, 100)}%'
    return words


def has_amount(act: dict[str, Any]) -> bool:
    return str(act.get('phase') or '') in WITH_AMOUNT


def can_cancel(act: dict[str, Any]) -> bool:
    return str(act.get('phase') or '') in CANCELLABLE


def result_look(ok: bool, code: str, message: str) -> tuple[str, str, str, str]:
    """(status word, icon, tone class, toast type) of an ended repair, or of a look at one."""
    if ok:
        if code == 'healthy':
            return 'Nothing changed', 'info', 'rulz-muted', 'info'
        if code == 'stopped':  # Stop tracking
            return 'Not tracked any more', 'info', 'rulz-muted', 'info'
        return 'Repaired', 'check_circle', 'rz-ok', 'positive'
    if message.endswith(STILL_OPEN_END):
        return 'Still open', 'error_outline', 'rz-err', 'negative'
    if code == 'cancelled':
        return 'Cancelled', 'info', 'rulz-muted', 'info'
    if code == 'unclear':
        return 'Not known', 'help_outline', 'rz-warn', 'warning'
    if code == 'moved-away':
        return 'Not there any more', 'help_outline', 'rz-warn', 'warning'
    if code == 'several':  # the look at the start: several repairs that ended differently
        return 'Unfinished repairs', 'info', 'rz-warn', 'warning'
    if code == 'stuck':
        return 'Stopped half way', 'error_outline', 'rz-err', 'negative'
    if code == 'index':  # the file is right, or as it was: only the library list is behind
        return 'List not updated', 'warning_amber', 'rz-warn', 'warning'
    if code == 'busy':
        return 'Still busy', 'warning_amber', 'rz-warn', 'warning'
    return 'Not repaired', 'error_outline', 'rz-err', 'negative'


def without_word(word: str, message: str) -> str:
    """The message under a heading that already says its first word ('Not repaired', 'Cancelled')."""
    for sep in (': ', '. '):
        rest = message[len(word) + len(sep):]
        if rest and message.startswith(word + sep):
            return rest[0].upper() + rest[1:] if rest.split(' ')[0].isalpha() else rest  # never a file name
    return message


def choice_text(donor: dict[str, Any], side: str) -> str:
    """One healthy copy in the list: where it is from and what is known of it, then its path (two lines)."""
    if donor.get('kind') == 'backup':
        head = str(donor.get('status') or 'Backup')
    else:
        parts = [str(donor.get('source') or ''), str(donor.get('status') or '')]
        if donor.get('side') != side:
            parts.insert(1, SIDE_WORDS.get(str(donor.get('side')), ''))
        head = ' · '.join(p for p in parts if p)
    return f'{head}\n{donor.get("path") or ""}'


def _head(text: str) -> None:
    ui.label(text).classes('text-xs font-semibold rulz-muted uppercase')


# a long path or name wraps inside its box, at 390px too (inline: the old look's stylesheet stays as it is)
WRAP = 'overflow-wrap: anywhere; min-width: 0; max-width: 100%'


def _banner(kind: str, icon: str, text: str, classes: str = '') -> None:
    with ui.row().classes(f'w-full items-start gap-2 rz-banner {kind} no-wrap {classes}'):
        ui.icon(icon)
        ui.label(text).classes('text-sm flex-1').style(WRAP)


class RepairDialog(PlanDialog):
    """The plan dialog with a choice of healthy copy. The list is looked up when the dialog opens, and again after a
    plan that was refused or a change of the files."""

    def __init__(self, actions: ActionDialogs, record: dict[str, Any]) -> None:
        self.actions = actions
        self.library = actions.library
        self.key = str(record.get('key') or '')
        self.record = dict(record)
        self.donor_id = ''  # the chosen healthy copy ('' = the first the Library lists)
        self.found: dict[str, Any] | None = None  # the last answer of repair_donors
        self.choice: Any = None
        super().__init__(TITLE, 'Repair', self._work_out, self._run,
                         snapshot=lambda: {'donor_id': self.donor_id, 'found': self.found}, on_done=actions._started)

    def build(self, inputs: Any = None) -> RepairDialog:
        super().build(inputs)
        with self.plan_box:
            with ui.row().classes('items-center gap-2 no-wrap looking'):
                ui.spinner(size='sm')
                ui.label('Looking for a healthy copy...').classes('text-sm rulz-muted')
        return self

    # ---- the plan (off the UI loop)

    def _work_out(self, donor_id: str, found: dict[str, Any] | None) -> dict[str, Any]:
        if found is None:
            found = self.library.repair_donors(self.key)
        donor_id = self._pick(donor_id, found)
        if not donor_id:
            return {'ok': False, 'refusal': str(found.get('refusal') or ''), 'found': found, 'donor_id': ''}
        plan = self.library.repair_plan(self.key, donor_id)
        if plan.get('code') == 'donor-gone':  # it went since the list was made: the others are still there
            found = self.library.repair_donors(self.key)
            donor_id = self._pick('', found)
            plan = self.library.repair_plan(self.key, donor_id) if donor_id else \
                {'ok': False, 'refusal': str(found.get('refusal') or '')}
            plan = dict(plan, note=DONOR_WENT)
        return dict(plan, found=found, donor_id=donor_id)

    @staticmethod
    def _pick(donor_id: str, found: dict[str, Any]) -> str:
        """The chosen copy while it is listed, else the first that did not give wrong contents before ('' = none)."""
        donors = list(found.get('donors') or []) if found.get('ok') else []
        if donor_id and any(d.get('id') == donor_id for d in donors):
            return donor_id
        return next((str(d.get('id') or '') for d in donors if not d.get('failed')), '')

    def render(self, plan: dict[str, Any]) -> None:
        self.plan = plan
        found = plan.get('found')
        if found is None:  # the planner itself failed: the list on screen stays, with the reason under it
            found, self.found = self.found or {}, None
        else:
            # looked up again after a refusal; a list without a preselected copy waits for the choice
            self.found = found if plan.get('ok') or not (plan.get('refusal') or plan.get('donor_id')) else None
            self.donor_id = str(plan.get('donor_id') or '')
        self.plan_box.clear()
        with self.plan_box:
            self._file_box(found.get('file') or self.record)
            refusal = str(plan.get('refusal') or '')
            donors = list(found.get('donors') or [])
            if donors:
                self._donor_choice(donors, str((found.get('file') or self.record).get('side') or ''))
            if plan.get('note'):
                _banner('warn', 'warning_amber', str(plan['note']), 'plan-note')
            if refusal:
                _banner('err', 'block', refusal, 'plan-refusal')
            elif not donors:
                _banner('warn', 'warning_amber', str(found.get('none_text') or 'No healthy copy was found.'),
                        'no-donor')
            elif not self.donor_id:
                _banner('warn', 'warning_amber', ONLY_FAILED, 'only-failed')
            if plan.get('ok') and not refusal:
                self._plan_lines(plan)
        if plan.get('ok') and not plan.get('refusal') and not self.untrusted:
            self.confirm_btn.enable()
        else:
            self.confirm_btn.disable()

    def _file_box(self, file: dict[str, Any]) -> None:
        _head('Damaged file')
        with ui.column().classes('w-full gap-1 rz-box p-3 no-wrap damaged-file'):
            with ui.row().classes('items-center gap-2'):
                with ui.row().classes('items-center gap-1 rz-badge rz-danger no-wrap'):
                    ui.icon('error_outline').classes('text-sm')
                    ui.label('Changed on disk')
                ui.label(str(file.get('name') or '')).classes('text-sm font-medium break-all min-w-0')
            ui.label(str(file.get('path') or '')).classes('text-xs rulz-mono rulz-muted break-all')
            where = SIDE_WORDS.get(str(file.get('side') or ''), '')
            ui.label(' · '.join(p for p in (fmt_size(file.get('size')), where) if p)).classes('text-xs rulz-muted')

    def _donor_choice(self, donors: list[dict[str, Any]], side: str) -> None:
        _head('Healthy copy to use')
        self.choice = ui.radio({d['id']: choice_text(d, side) for d in donors},
                               value=self.donor_id or None, on_change=lambda e: self._choose(e.value)) \
            .props('dense').classes('w-full rz-donors [&_.q-radio]:items-start [&_.q-radio]:pb-2')
        # two lines per choice, and a long path wraps inside the dialog
        self.choice.style('white-space: pre-line; overflow-wrap: anywhere')

    def _choose(self, donor_id: str | None) -> Any:
        if not donor_id or donor_id == self.donor_id:
            return None
        self.donor_id = donor_id
        return self.schedule()

    def _plan_lines(self, plan: dict[str, Any]) -> None:
        _head('What happens')
        with ui.column().classes('w-full gap-1 no-wrap steps'):
            for n, step in enumerate(plan.get('steps') or [], 1):
                ui.label(f'{n}. {step}').classes('text-sm').style(WRAP)
        room = f'{fmt_size(plan.get("size"))} to copy'
        if plan.get('free') is not None:
            room += f' · {fmt_size(plan.get("free"))} free next to the file'
        ui.label(room).classes('text-xs rulz-muted plan-free')
        for w in plan.get('warnings') or []:
            _banner('warn', 'warning_amber', str(w), 'plan-warning')
        ui.label(TOP_TEXT).classes('text-xs rulz-muted')

    # ---- starting

    async def _run(self, inputs: dict[str, Any], plan: dict[str, Any]) -> None:
        try:
            await run.io_bound(self.library.repair, self.key, str(plan.get('donor_id') or ''), plan.get('fingerprint'))
        except ValueError as exc:
            if getattr(exc, 'code', '') in REPLAN_CODES:
                self.found = None  # the plan is made again: with a new look for healthy copies
            raise
        self.actions.last_key = ''  # never "Hash the original again" for this file


def open_repair_dialog(actions: ActionDialogs, record: dict[str, Any]) -> RepairDialog:
    """record: a row of problems() or file()."""
    dialog = RepairDialog(actions, record)
    actions._open(dialog)
    return dialog
