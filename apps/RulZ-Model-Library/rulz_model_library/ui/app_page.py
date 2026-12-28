"""Main single-page shell: top bar, progress strip, tabs, and 1 s status poller."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from typing import Any

from fastapi import Response
from nicegui import app, background_tasks, run, ui

from .. import previews
from .actions import DEBOUNCE_SECONDS, OP_LABELS, ActionDialogs
from .backup_tab import PHASE_WORDS, BackupTab
from .batch_dialog import ref_name, result_lists, stopped_by_user
from .common import APP_NAME, fmt_size, notify_error, notify_ok, page_slot
from .duplicates_tab import DuplicatesTab
from .holding_tab import HoldingTab
from .inbox_tab import InboxTab
from .library_tab import LibraryTab
from .missing_tab import MissingTab
from .new.frame import NewFrame
from .problems_tab import ProblemsTab
from .repair_dialog import (STATE_WORDS, WRAP, can_cancel, has_amount, progress_label, progress_text, result_look,
                            without_word)
from .runs_tab import RunsTab, register_picture_route
from .settings_tab import SettingsTab
from .space_tab import SpaceTab
from .theme import ICON_URL, STATIC, PageLook

log = logging.getLogger(__name__)

# While a scan, hashing or a file action runs: a redraw that took longer than REDRAW_SLOW seconds is followed by a pause
# of REDRAW_SPACING times its length (at most REDRAW_WAIT_MAX seconds).
REDRAW_SLOW = 0.2
REDRAW_SPACING = 5
REDRAW_WAIT_MAX = 15.0
PAGE_TIMEOUT = 120.0  # seconds a big library may take to be read before the page is drawn (NiceGUI's own limit is 3)


class ModelLibraryPage:
    """Builds and coordinates the top bar, tabs, and live scan/hash progress."""

    def __init__(self, library: Any) -> None:
        self.library = library
        self.look: PageLook | None = None
        self.tabs: Any = None
        self.library_tab: LibraryTab | None = None
        self.duplicates_tab: DuplicatesTab | None = None
        self.problems_tab: ProblemsTab | None = None
        self.missing_tab: MissingTab | None = None
        self.holding_tab: HoldingTab | None = None
        self.space_tab: SpaceTab | None = None
        self.runs_tab: RunsTab | None = None
        self.inbox_tab: InboxTab | None = None
        self.backup_tab: BackupTab | None = None
        self.actions = ActionDialogs(library, on_started=self._on_action_started)
        self.settings_tab: SettingsTab | None = None

        self._rescan_btn: Any = None
        self._hash_btn: Any = None
        self._dup_badge: Any = None
        self._prob_badge: Any = None
        self._hold_badge: Any = None
        self._inbox_badge: Any = None
        self._cancel_btn: Any = None
        self._result_card: Any = None
        self._progress_card: Any = None
        self._progress_label: Any = None
        self._progress_bar: Any = None
        self._progress_sub: Any = None

        self._last_scan_running = False
        self._shown_scan_errors: tuple[str, ...] = ()  # the scan errors already reported to this page
        self._last_hash_running = False
        self._seen_action_time: float | None = None
        self._busy = False
        self._notice_box: Any = None
        self._notice_sig: Any = None
        self._hidden_notices: set[str] = set()

        self._client: Any = None
        self._search_input: Any = None
        self._search_handle: Any = None  # the wait before a typed search is applied
        self._search_applied = ''
        self._last_view_version: Any = None
        self._redraw_not_before = 0.0  # monotonic: a big library's redraws are spaced out while a job runs
        self._draw_due = False  # a job or a file action ended: redraw, whatever the pause
        self._after_action = False  # the next redraw is the one after a file action
        self._reading = False  # the records of a big library are being read in a worker thread: see _read_then_draw

        # 0.12.0: the look (the new one is a preview). The frame of the new look, its running card's Pause button
        self.frame: NewFrame | None = None
        self.new_look = False
        self._ui_seen: str | None = None  # the look in settings.json when this page was drawn
        self._run_pause_btn: Any = None
        self._more_btn: Any = None

    def build(self, carry: dict[str, Any] | None = None) -> None:
        """Draw the page in the look settings.json names (or the one a switch carried over), then put back what the
        switch carried: the place, the search, the Library's filters and selected file."""
        self._draw_page(carry)
        self._start_polling()

    async def build_after_reading(self, carry: dict[str, Any] | None = None) -> None:
        """build() for a big library whose records must be read first: in a worker thread, so the other browser tabs and
        the running card are served meanwhile."""
        version = self._view_version()
        try:
            read = await run.io_bound(self.library.read_records)
        except Exception:
            log.exception('reading the library failed')
            self.build(carry)  # says what is wrong, or works by now
            return
        with self.library.shown_from(read):
            self._draw_page(carry)
        self._last_view_version = version  # not what changed while the records were read: the poll draws that
        self._start_polling()

    def _draw_page(self, carry: dict[str, Any] | None) -> None:
        version = self._view_version()
        self.look = PageLook(self.library)
        self._client = ui.context.client
        ui.page_title(APP_NAME)
        self._ui_seen = self._ui_setting()
        look = (carry or {}).get('look') or self._ui_seen
        self.new_look = look == 'new'
        self._make_tabs()
        if self.new_look:
            self.frame = NewFrame(self)
            self.frame.build()
        else:
            self._build_old()
        self._update_badges()
        self.holding_tab.refresh(draw=False)
        if carry:
            self._apply_carry(carry)
        self._last_view_version = version  # what is drawn now; the poll redraws when it changes

    def _start_polling(self) -> None:
        self.poll_status()
        ui.timer(1.0, self.poll_status)

    def _make_tabs(self) -> None:
        """The pages' content, the same in both looks (made before either frame: they draw nothing yet)."""
        self.library_tab = LibraryTab(self.library, actions=self.actions)
        self.library_tab.clear_search_box = self._clear_search_box
        self.duplicates_tab = DuplicatesTab(self.library, on_inspect=self._inspect_file, actions=self.actions)
        self.problems_tab = ProblemsTab(self.library, on_inspect=self._inspect_file, actions=self.actions)
        self.duplicates_tab.lazy = self.problems_tab.lazy = True  # their cards are drawn when the tab is opened
        if callable(getattr(self.library, 'missing_models', None)):
            self.missing_tab = MissingTab(self.library, self.actions, on_inspect=self._inspect_file,
                                          on_goto=self._switch_tab)
            self.missing_tab.lazy = True
        self.space_tab = SpaceTab(self.library, on_inspect=self._inspect_file, on_goto=self._switch_tab)
        self.holding_tab = HoldingTab(self.library, self.actions, on_count=self._set_holding_count)
        if callable(getattr(self.library, 'runs_view', None)):
            self.runs_tab = RunsTab(self.library, self.actions)
        if self._has_inbox():
            self.inbox_tab = InboxTab(self.library, self.actions, on_goto=self._switch_tab,
                                      on_count=self._set_inbox_count)
        if callable(getattr(self.library, 'backup_look', None)):
            self.backup_tab = BackupTab(self.library, self.actions)
            self.backup_tab.lazy = True
        self.settings_tab = SettingsTab(self.library, self.look, on_roots_changed=self._on_roots_changed)

    def _build_old(self) -> None:
        """The old look: top bar, progress strip and tabs, as in 0.11.1, with Try the new UI."""
        # Top bar
        with ui.header().classes('rz-header'):
            with ui.row().classes('rz-header-row items-center gap-3 no-wrap'):
                with ui.row().classes('rz-brand items-center gap-2 no-wrap'):
                    if (STATIC / 'icon.png').is_file():
                        ui.element('img').props(f'src="{ICON_URL}" alt="RulZ"').classes('rz-brand-icon')
                    else:
                        ui.label('R').classes('rz-brand-mark')
                    with ui.column().classes('gap-0'):
                        ui.label('AI TOOLS SUITE').classes('rz-wordmark')
                        ui.label('Model Library').classes('rz-app-name')

                ui.space()

                search_input = ui.input(placeholder='Search models, base model, path...') \
                    .props('dense outlined clearable').classes('rz-search-input w-[320px] max-w-[34vw]')
                with search_input.add_slot('prepend'):
                    ui.icon('search')
                self._search_input = search_input
                search_input.on_value_change(lambda e: self._on_search(e.value))
                search_input.on('keydown.enter', lambda _=None: self._search_now())

                try_new = ui.button('Try the new UI', icon='auto_awesome', on_click=lambda: self._switch_look(True),
                                    color=None).props('flat dense no-caps').classes('rz-try-new')
                try_new.tooltip('A preview of the new look. Settings, Appearance has the way back.')

                self._rescan_btn = ui.button('Rescan', icon='refresh', on_click=self._on_rescan) \
                    .props('unelevated dense no-caps color=primary')
                self._hash_btn = ui.button('Hash all', icon='fingerprint', on_click=self._on_hash_toggle) \
                    .props('outline dense no-caps color=primary')

                with ui.button(on_click=self.look.toggle, color=None) \
                        .props('flat round dense aria-label="Switch between dark and light theme"') \
                        .classes('rz-icon-btn'):
                    ui.icon('light_mode').classes('rz-dark-only')
                    ui.icon('dark_mode').classes('rz-light-only')
                    ui.tooltip('Switch between dark and light theme')

                with ui.button(icon='settings', on_click=lambda: self._switch_tab('settings'), color=None) \
                        .props('flat round dense aria-label="Settings"').classes('rz-icon-btn'):
                    ui.tooltip('Settings')

        # Main container
        with ui.column().classes('w-full max-w-[1480px] mx-auto p-4 gap-3'):
            # Progress strip (hidden when idle)
            with ui.card().classes('w-full rulz-card p-3 gap-2') as progress_card:
                self._progress_card = progress_card
                with ui.row().classes('w-full items-center justify-between gap-2'):
                    self._progress_label = ui.label('').classes('text-sm font-medium').style(WRAP)
                    self._progress_sub = ui.label('').classes('text-xs rulz-mono rulz-muted')
                    self._cancel_btn = ui.button('Cancel', icon='close', on_click=self._on_cancel_action, color=None) \
                        .props('flat dense no-caps')
                    self._cancel_btn.tooltip('Stops a copy and removes the partial copy. Other steps finish first.')
                    self._cancel_btn.set_visibility(False)
                self._progress_bar = ui.linear_progress(value=0.0, show_value=False).props('rounded size=6px')
            progress_card.set_visibility(False)

            # Result of the last file action (hidden until one finishes)
            self._result_card = ui.card().classes('w-full rulz-card p-3 gap-2')
            self._result_card.set_visibility(False)

            # Settings that could not be read, an index that was rebuilt (empty when all is well)
            self._notice_box = ui.column().classes('w-full gap-2')
            self._render_notices()

            # Tabs
            with ui.tabs(value='library').classes('w-full rz-tabs').props('align=left') as tabs:
                self.tabs = tabs
                ui.tab('library', label='Library', icon='inventory_2')
                if self._has_inbox():
                    with ui.tab('inbox', label='Inbox', icon='download'):
                        self._inbox_badge = ui.badge('', color='primary').props('rounded').classes('ml-1')
                        self._inbox_badge.set_visibility(False)
                with ui.tab('duplicates', label='Duplicates', icon='content_copy'):
                    self._dup_badge = ui.badge('', color='primary').props('rounded').classes('ml-1')
                    self._dup_badge.set_visibility(False)
                with ui.tab('problems', label='Problems', icon='warning_amber'):
                    self._prob_badge = ui.badge('', color='negative').props('rounded').classes('ml-1')
                    self._prob_badge.set_visibility(False)
                if self.missing_tab is not None:
                    ui.tab('missing', label='Missing', icon='link_off')
                ui.tab('space', label='Space', icon='pie_chart')
                if callable(getattr(self.library, 'runs_view', None)):
                    ui.tab('runs', label='Runs', icon='model_training')
                if self.backup_tab is not None:
                    ui.tab('backup', label='Backup', icon='save')
                with ui.tab('holding', label='Holding', icon='inventory'):
                    self._hold_badge = ui.badge('', color='primary').props('rounded').classes('ml-1')
                    self._hold_badge.set_visibility(False)
                ui.tab('settings', label='Settings', icon='settings')

            with ui.tab_panels(tabs, value='library').classes('w-full bg-transparent').props('animated=false'):
                with ui.tab_panel('library').classes('p-0 pt-2'):
                    self.library_tab.build()
                if self.inbox_tab is not None:
                    with ui.tab_panel('inbox').classes('p-0 pt-2'):
                        self.inbox_tab.build()
                with ui.tab_panel('duplicates').classes('p-0 pt-2'):
                    self.duplicates_tab.build()
                with ui.tab_panel('problems').classes('p-0 pt-2'):
                    self.problems_tab.build()
                if self.missing_tab is not None:
                    with ui.tab_panel('missing').classes('p-0 pt-2'):
                        self.missing_tab.build()
                with ui.tab_panel('space').classes('p-0 pt-2'):
                    self.space_tab.build()
                if self.runs_tab is not None:
                    with ui.tab_panel('runs').classes('p-0 pt-2'):
                        self.runs_tab.build()
                if self.backup_tab is not None:
                    with ui.tab_panel('backup').classes('p-0 pt-2'):
                        self.backup_tab.build()
                with ui.tab_panel('holding').classes('p-0 pt-2'):
                    self.holding_tab.build()
                with ui.tab_panel('settings').classes('p-0 pt-2'):
                    self.settings_tab.build()

            tabs.on_value_change(lambda e: self._on_tab_change(e.value))

    # ---- the look (0.12.0): switching saves the choice and draws the page again, keeping where the user was

    def _ui_setting(self) -> str:
        try:
            value = str(getattr(self.library.settings(), 'ui', 'old') or 'old')
        except Exception:
            return 'old'
        return value if value in ('old', 'new') else 'old'

    async def _switch_look(self, new: bool) -> None:
        value = 'new' if new else 'old'
        try:
            await run.io_bound(lambda: self.library.update_settings(ui=value))
        except Exception as exc:  # the settings are locked or could not be written: this tab still switches
            log.warning('saving the look failed: %s', exc)
            ui.notify(f'The choice could not be saved ({exc}). It applies to this browser tab only.',
                      type='warning')
        else:
            self._ui_seen = value
        self._redraw(value)

    def carry_state(self, look: str) -> dict[str, Any]:
        """What the page shows now, to put back after it is drawn again in `look`."""
        lib = self.library_tab
        state: dict[str, Any] = {'look': look, 'place': self.tabs.value if self.tabs is not None else 'library',
                                 'search': self._search_applied}
        if lib is not None:
            state['library'] = {name: getattr(lib, name) for name in CARRIED_FILTERS}
            state['selected'] = lib.selected_key
        return state

    def _redraw(self, look: str) -> None:
        token = secrets.token_urlsafe(12)
        CARRY[token] = self.carry_state(look)
        while len(CARRY) > CARRY_KEPT:  # tokens nobody came back for
            CARRY.pop(next(iter(CARRY)))
        ui.navigate.to(f'/?carry={token}')

    def _apply_carry(self, carry: dict[str, Any]) -> None:
        lib = self.library_tab
        if lib is not None:
            for name, value in (carry.get('library') or {}).items():
                if name in CARRIED_FILTERS:
                    setattr(lib, name, value)
            if carry.get('selected'):
                lib.selected_key = str(carry['selected'])
        text = str(carry.get('search') or '')
        if text and self._search_input is not None:
            self._search_input.set_value(text)
            self._cancel_pending_search()
        self._apply_search(text)
        if lib is not None:
            lib.refresh()
        place = str(carry.get('place') or 'library')
        absent = (place == 'runs' and self.runs_tab is None) or (place == 'inbox' and self.inbox_tab is None) \
            or (place == 'missing' and self.missing_tab is None) \
            or (place == 'backup' and self.backup_tab is None)
        if place != 'library' and not absent:
            self._switch_tab(place)
        # the address bar loses the token, so a reload draws the page plainly
        ui.add_head_html('<script>history.replaceState(null, "", location.pathname)</script>')

    def _follow_look(self) -> None:
        """Another browser tab switched the look: this one follows, keeping where it is."""
        now = self._ui_setting()
        if self._ui_seen is None or now == self._ui_seen:
            return
        self._ui_seen = now
        if (now == 'new') != self.new_look:
            self._redraw(now)

    def _has_inbox(self) -> bool:
        """The Library of this version has the Downloads inbox (0.10.0)."""
        return all(callable(getattr(self.library, n, None)) for n in ('inbox_status', 'inbox_list'))

    def _set_inbox_count(self, count: int) -> None:
        if self._inbox_badge is not None:
            self._inbox_badge.set_text(str(count) if count else '')
            self._inbox_badge.set_visibility(count > 0)

    def _switch_tab(self, name: str) -> None:
        if self.tabs is not None:
            self.tabs.set_value(name)

    def _inspect_file(self, key: str) -> None:
        if self.library_tab is None:
            return
        if self.tabs is not None and self.tabs.value != 'library':
            self.library_tab.selected_key = key  # opening the tab draws the panel
            self._switch_tab('library')
        else:
            self.library_tab.select_file(key)

    def _on_search(self, value: str | None) -> None:
        """The search box changed. Typing waits until the user stops for DEBOUNCE_SECONDS (each keystroke starts the
        wait again, on the server); emptying the box, or no event loop to wait on, applies at once."""
        self._cancel_pending_search()
        text = (value or '').strip()
        if not text:
            self._apply_search(text)
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._apply_search(text)
            return
        self._search_handle = loop.call_later(DEBOUNCE_SECONDS, self._apply_pending_search, text)

    def _cancel_pending_search(self) -> None:
        if self._search_handle is not None:
            self._search_handle.cancel()
            self._search_handle = None

    def _apply_pending_search(self, text: str) -> None:
        self._search_handle = None
        client = self._client
        if client is not None:
            with client:
                self._apply_search(text)
        else:
            self._apply_search(text)

    def _search_now(self) -> None:
        """Enter in the search box: apply what is typed without waiting."""
        self._cancel_pending_search()
        text = ((self._search_input.value if self._search_input is not None else '') or '').strip()
        self._apply_search(text)

    def _apply_search(self, text: str) -> None:
        self._search_applied = text
        if self.library_tab is not None:
            self.library_tab.set_search(text)
        if text and self.tabs is not None and self.tabs.value != 'library':
            self._switch_tab('library')

    def _clear_search_box(self) -> None:
        """"Clear filters" on the Library tab: the search box goes empty too."""
        self._cancel_pending_search()
        if self._search_input is not None and (self._search_input.value or ''):
            self._search_input.set_value('')

    def _on_tab_change(self, tab_name: str | None) -> None:
        if self.settings_tab is not None:
            self.settings_tab.set_active(tab_name == 'settings')
        if tab_name == 'library' and self.library_tab is not None:
            self.library_tab.refresh_opened()
        elif tab_name == 'duplicates' and self.duplicates_tab is not None:
            self.duplicates_tab.refresh()
        elif tab_name == 'problems' and self.problems_tab is not None:
            self.problems_tab.refresh()
        elif tab_name == 'missing' and self.missing_tab is not None:
            self.missing_tab.refresh(True)
        elif tab_name == 'space' and self.space_tab is not None:
            self.space_tab.refresh(force=True)
        elif tab_name == 'runs' and self.runs_tab is not None:
            self.runs_tab.refresh()  # drawn again only when a run differs
        elif tab_name == 'inbox' and self.inbox_tab is not None:
            self.inbox_tab.refresh(True)
        elif tab_name == 'backup' and self.backup_tab is not None:
            self.backup_tab.refresh(True)
        elif tab_name == 'holding' and self.holding_tab is not None:
            self.holding_tab.show()
        elif tab_name == 'settings' and self.settings_tab is not None:
            self.settings_tab.refresh()

    def _on_rescan(self) -> None:
        try:
            self.library.rescan()
            notify_ok('Scan started.')
            self.poll_status()
        except ValueError as exc:  # e.g. a file action is running
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not start scan: {exc}')

    def _on_hash_toggle(self) -> None:
        try:
            hs = self.library.hash_status() or {}
            if hs.get('running') and not hs.get('paused'):
                self.library.pause_hashing()
                notify_ok('Hashing paused.')
            else:
                self.library.start_hashing()
                notify_ok('Hashing started.')
            self.poll_status()
        except Exception as exc:
            notify_error(f'Hashing action failed: {exc}')

    def _set_holding_count(self, count: int) -> None:
        if self._hold_badge is not None:
            self._hold_badge.set_text(str(count) if count else '')
            self._hold_badge.set_visibility(count > 0)

    def _on_action_started(self) -> None:
        self.poll_status()

    def _on_cancel_action(self) -> None:
        try:
            self.library.cancel_action()
            notify_ok('Cancelling. A copy stops at its next step; other steps finish first.')
        except Exception as exc:
            notify_error(f'Could not cancel: {exc}')

    def _hash_again(self, key: str) -> None:
        try:
            self.library.start_hashing([key])
            notify_ok('Hashing the original again.')
            self.poll_status()
        except ValueError as exc:
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not start hashing: {exc}')

    def _backup_mismatch_button(self, op: str, last: dict[str, Any]) -> None:
        """A copy did not match its stored SHA-256 (0.16.0). Never "hash again": that would accept what is there now.
        For a backup the original is re-checked, for a copy back the backup is."""
        if op == 'copy-back':
            sha = self.actions.last_backup_sha
            if sha:
                ui.button('Check the backup', icon='fact_check', color=None,
                          on_click=lambda _=None, s=sha: self._check_backup(s)).props('outline dense no-caps')
            return
        failed = next((r for r in result_lists(last)[1] if isinstance(r, dict)
                       and not str(r.get('why') or '').startswith('Not started')), None)
        key = self.actions.backup_keys.get(str((failed or {}).get('sha256') or ''))
        if key:
            ui.button('Re-check the original', icon='fact_check', color=None,
                      on_click=lambda _=None, k=key: self._recheck_original(k)).props('outline dense no-caps')

    def _recheck_original(self, key: str) -> None:
        try:
            self.library.verify_again(key)
            notify_ok('Re-checking the original.')
            self.poll_status()
        except ValueError as exc:
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not start the re-check: {exc}')

    async def _check_backup(self, sha: str) -> None:
        page = page_slot()  # the strip with the button may be drawn again meanwhile
        try:
            await run.io_bound(self.library.backup_check, [sha])
        except Exception as exc:
            with page:
                notify_error(str(exc) if isinstance(exc, ValueError) else f'Could not start the check: {exc}')
            return
        with page:
            notify_ok('Checking the backup.')
            self.poll_status()

    def _rescan_source(self, root_id: str) -> None:
        try:
            self.library.rescan([root_id] if root_id else None)
            notify_ok('Scan started.')
            self.poll_status()
        except ValueError as exc:
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not start scan: {exc}')

    def _show_result(self, last: dict[str, Any], code: str) -> None:
        """Toast and a result strip for the file action that just ended."""
        op = str(last.get('op') or '')
        ok = bool(last.get('ok'))
        message = str(last.get('message') or '')
        if op == 'auto-empty' and ok:
            return
        if op == 'repair':
            self._show_repair_result(last, code)
            return
        mismatch = (not ok) and code == 'mismatch' and op not in BACKUP_OPS
        if mismatch:
            message = f'The copy did not match the original, so the original was kept. {message}'.strip()
        stopped = op in BATCH_OPS and stopped_by_user(last)  # 0.9.0: a Cancel is not an error
        stopped = stopped or (op == 'copy-back' and not ok and code == 'cancelled')
        if ok:
            notify_ok(message or 'Done.')
        elif stopped:
            ui.notify(message or 'Stopped.', type='info')
        else:
            notify_error(message or 'The action failed.')
        if self._result_card is None:
            return
        self._result_card.clear()
        with self._result_card:
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                with ui.row().classes('items-center gap-2 min-w-0 flex-1 no-wrap'):
                    if stopped:
                        ui.icon('info').classes('rulz-muted')
                    else:
                        ui.icon('check_circle' if ok else 'error_outline').classes('rz-ok' if ok else 'rz-err')
                    ui.label(message or ('Done.' if ok else 'The action failed.')).classes('text-sm break-all')
                    if op in BATCH_OPS:
                        not_moved = [ref_name(r) for r in result_lists(last)[1]]
                        if not_moved:
                            words = 'Not backed up: ' if op == 'backup-batch' else 'Not moved: '
                            ui.label(words + not_moved_text(not_moved)).classes('text-xs rz-warn break-all')
                        unchecked = [ref_name(r) for r in last.get('not_checked') or [] if r]
                        if unchecked:  # 0.9.0 round 4: moved, but the kept copy could not be confirmed
                            ui.label('Not checked: ' + not_moved_text(unchecked)) \
                                .classes('text-xs rz-warn break-all not-checked')
                with ui.row().classes('items-center gap-1'):
                    if mismatch and self.actions.last_key and not self._changed_on_disk(self.actions.last_key):
                        ui.button('Hash the original again', icon='fingerprint', color=None,
                                  on_click=lambda _=None, k=self.actions.last_key: self._hash_again(k)) \
                            .props('outline dense no-caps')
                    if not ok and code == 'backup-mismatch':
                        self._backup_mismatch_button(op, last)
                    if ok and op in ('restore', 'copy-back'):
                        ui.button('Rescan that source', icon='refresh', color=None,
                                  on_click=lambda _=None, r=self.actions.last_root_id: self._rescan_source(r)) \
                            .props('outline dense no-caps')
                    ui.button('Dismiss', color=None, on_click=lambda _=None: self._result_card.set_visibility(False)) \
                        .props('flat dense no-caps')
        self._result_card.set_visibility(True)

    def _changed_on_disk(self, key: str) -> bool:
        """The re-check found this file changed: its stored hash is what it should be, never to be made again."""
        try:
            rec = self.library.file(key) or {}
        except Exception:
            return True  # not known: the button is not offered
        return 'changed on disk' in (rec.get('flags') or [])

    def _show_repair_result(self, last: dict[str, Any], code: str) -> None:
        """A repair, or a look at an open one, ended (0.17.0): the status in one word, then what the Library says."""
        ok = bool(last.get('ok'))
        code = str(last.get('code') or code)  # a success has one too ('healthy')
        message = str(last.get('message') or '') or ('Done.' if ok else 'The action failed.')
        word, icon, tone, toast = result_look(ok, code, message)
        text = f'{word}. {message}' if word != 'Repaired' and not message.startswith(word) else message
        stays = {'close_button': True, 'timeout': 8000} if toast == 'negative' else {}
        ui.notify(text, type=toast, multi_line=True, attrs={'style': 'overflow-wrap: anywhere'}, **stays)  # long paths
        if self._result_card is None:
            return
        self._result_card.clear()
        with self._result_card:
            with ui.row().classes('w-full items-start gap-2 no-wrap'):
                ui.icon(icon).classes(f'{tone} text-xl')
                with ui.column().classes('gap-1 min-w-0 flex-1'):
                    ui.label(word).classes('text-sm font-semibold repair-word')
                    ui.label(without_word(word, message)).classes('text-sm').style(WRAP)
            with ui.row().classes('w-full items-center justify-end gap-1'):
                if last.get('holding_id'):
                    ui.button('Show in Holding', icon='inventory', color=None,
                              on_click=lambda _=None: self._switch_tab('holding')).props('outline dense no-caps')
                ui.button('Dismiss', color=None,
                          on_click=lambda _=None, seen=bool(last.get('at_start')): self._close_repair_result(seen)) \
                    .props('flat dense no-caps')
        self._result_card.set_visibility(True)

    def _close_repair_result(self, at_start: bool) -> None:
        self._result_card.set_visibility(False)
        if at_start:  # a page opened later does not show it again
            try:
                self.library.dismiss_notice('repairs-at-start')
            except Exception as exc:
                notify_error(f'Could not close the message: {exc}')

    # ---- notices above the tabs: settings that could not be read, an index that was rebuilt

    def _settings_status(self) -> dict[str, Any]:
        get = getattr(self.library, 'settings_status', None)
        try:
            return dict(get() or {}) if callable(get) else {}
        except Exception:
            return {}

    def _notices(self) -> list[dict[str, Any]]:
        get = getattr(self.library, 'notices', None)
        try:
            return [n for n in (get() or []) if isinstance(n, dict)] if callable(get) else []
        except Exception:
            return []

    def _render_notices(self) -> None:
        if self._notice_box is None:
            return
        status = self._settings_status()
        every = self._notices()
        # A notice that is gone is forgotten as closed: when the same kind of problem comes back, it shows again.
        gone = {i for i in self._hidden_notices if i != 'settings-invalid' and i not in {str(n.get('id')) for n in every}}
        self._hidden_notices -= gone
        notices = [n for n in every if str(n.get('id')) not in self._hidden_notices]
        repairs = self._open_repairs()
        sig = (repr(repairs), self._busy if repairs else False,
               tuple(sorted((k, repr(v)) for k, v in status.items())),
               tuple((str(n.get('id')), repr(sorted(n.items(), key=lambda kv: str(kv[0])))) for n in notices),
               tuple(sorted(self._hidden_notices)))
        if sig == self._notice_sig:
            return
        self._notice_sig = sig
        self._notice_box.clear()
        with self._notice_box:
            if status.get('problem'):
                self._settings_problem_banner(status)
            elif status.get('state') == 'invalid' and 'settings-invalid' not in self._hidden_notices:
                self._settings_invalid_banner(status)
            for r in repairs:
                self._open_repair_banner(r)
            for n in notices:
                if n.get('id') == 'index-rebuilt':
                    self._index_rebuilt_banner(n)
                elif n.get('id') == 'index-replaced':
                    self._index_replaced_banner(n)
                elif n.get('id') == 'index-rebuild-failed':
                    self._index_rebuild_failed_banner(n)
                elif n.get('id') == 'notes-problem':
                    self._notes_problem_banner(n)
                elif n.get('id') == 'overrides-problem':
                    self._overrides_problem_banner(n)
                elif n.get('id') == 'keeps-problem':
                    self._keeps_problem_banner(n)
                elif n.get('id') == 'repairs-problem':
                    self._repairs_problem_banner(n)

    def _settings_problem_banner(self, status: dict[str, Any]) -> None:
        state = str(status.get('state') or '')
        if status.get('resolved'):
            with ui.row().classes('w-full items-start gap-2 rz-banner info no-wrap'):
                ui.icon('info')
                with ui.column().classes('gap-1 min-w-0'):
                    ui.label('Restart RulZ Model Library.').classes('text-sm font-semibold')
                    ui.label('The new settings file is ready. It is read when the app starts again; until then '
                             'nothing is scanned, changed or removed.').classes('text-sm')
            return
        if state == 'unreadable':
            title = 'The settings file could not be opened. Another program may be using it.'
        elif state == 'damaged':
            title = 'The settings file is damaged and could not be read.'
        elif state == 'missing' and status.get('backup_at'):
            title = f'The settings file is missing, but a backup from {self._when(status.get("backup_at"))} exists.'
        elif state == 'missing':
            title = 'The settings file is missing, and its backup could not be read.'
        else:
            title = 'The list of folders in the settings file could not be read.'
        left = 'the backup was left as it is' if state == 'missing' else 'the settings file was left as it is'
        with ui.row().classes('w-full items-start gap-2 rz-banner err no-wrap'):
            ui.icon('warning_amber')
            with ui.column().classes('gap-1 min-w-0'):
                ui.label(title).classes('text-sm font-semibold')
                ui.label('Nothing was removed or changed: no folders are scanned, deleted files stay in the holding '
                         f'folders, and {left}.').classes('text-sm')
                if status.get('index_damaged'):
                    ui.label('The library index could not be checked or looks damaged; it was left as it is. It is '
                             'checked again at the next start.').classes('text-sm')
                close_other = 'Close the other program (for example a backup, sync or editing program) and start ' \
                              'RulZ Model Library again.'
                if state == 'unreadable':
                    ui.label(close_other).classes('text-sm')
                    return
                if status.get('backup_state') == 'unreadable':
                    # the backup may only be held for now: after a restart "Use the backup" may be offered
                    ui.label(f'The backup could not be opened; another program may be using it. {close_other}') \
                        .classes('text-sm')
                backup_at = status.get('backup_at')
                with ui.row().classes('items-center gap-2 flex-wrap pt-1'):
                    if backup_at:
                        ui.button(f'Use the backup from {self._when(backup_at)}', icon='restore', color=None,
                                  on_click=lambda _=None: self._confirm_way_out('backup', status)) \
                            .props('unelevated dense no-caps color=primary')
                    ui.button('Start with default settings', icon='restart_alt', color=None,
                              on_click=lambda _=None: self._confirm_way_out('reset', status)) \
                        .props('outline dense no-caps')
                if backup_at:
                    ui.label(self._backup_text(status)).classes('text-xs')

    @staticmethod
    def _when(ts: Any) -> str:
        try:
            return time.strftime('%Y-%m-%d %H:%M', time.localtime(float(ts)))
        except (TypeError, ValueError, OverflowError, OSError):
            return 'an earlier start'

    def _backup_text(self, status: dict[str, Any]) -> str:
        n = status.get('backup_roots')
        days = status.get('backup_holding_days')
        folders = f'{n} folder' + ('' if n == 1 else 's') if isinstance(n, int) else 'its folders'
        if isinstance(days, int):
            keep = 'keeps deleted files until you empty them' if days == 0 else \
                f'keeps deleted files for {days} day' + ('' if days == 1 else 's')
        else:
            keep = 'keeps its own setting for deleted files'
        return f'The backup from {self._when(status.get("backup_at"))} lists {folders} and {keep}.'

    _FIELD_NAMES = {'host': 'address', 'port': 'port', 'dark': 'theme', 'wsl_distro': 'WSL distro',
                    'hash_auto': 'automatic hashing', 'civitai_auto': 'automatic Civitai lookup',
                    'civitai_previews': 'Civitai preview pictures', 'civitai_updates': 'Civitai update check',
                    'holding_days': 'days to keep deleted files', 'roots': 'folders'}

    def _settings_invalid_banner(self, status: dict[str, Any]) -> None:
        fields = [str(f) for f in status.get('invalid_fields') or []]
        names = ', '.join(self._FIELD_NAMES.get(f, f) for f in fields)
        with ui.row().classes('w-full items-start gap-2 rz-banner info no-wrap'):
            ui.icon('info')
            with ui.column().classes('gap-1 min-w-0 flex-1'):
                if 'holding_days' in fields:
                    ui.label(f'These settings could not be read: {names}. The app uses the defaults for them, '
                             'except that deleted files are now kept until you empty them.').classes('text-sm')
                    ui.label('To keep it that way, or to choose a number of days, confirm the days on the Settings '
                             'tab (press Enter in the field). Automatic removal uses it from the next start.') \
                        .classes('text-sm')
                else:
                    ui.label(f'These settings could not be read: {names}. The app uses the defaults for them.') \
                        .classes('text-sm')
                    ui.label('Old deleted files are not removed automatically until the settings are saved again: '
                             'change any setting on the Settings tab, then start the app again.').classes('text-sm')
            ui.button(icon='close', color=None, on_click=lambda _=None: self._close_notice('settings-invalid')) \
                .props('flat round dense aria-label="Close this message"').classes('rz-icon-btn').tooltip('Close')

    def _index_rebuilt_banner(self, n: dict[str, Any]) -> None:
        kept = str(n.get('kept') or '')
        kept_name = kept.replace('\\', '/').rsplit('/', 1)[-1]
        with ui.row().classes('w-full items-start gap-2 rz-banner info no-wrap'):
            ui.icon('info')
            with ui.column().classes('gap-1 min-w-0 flex-1'):
                ui.label('The library index was damaged, so a new one was made.').classes('text-sm font-semibold')
                hashing = 'Every file is hashed again after the scan.' if n.get('hash_auto') else \
                    'Every file needs to be hashed again: use Hash all.'
                civ = ' Civitai details are fetched again, because the automatic lookup is on.' \
                    if n.get('civitai_auto') else ''
                ui.label(f'Your folders are scanned again. {hashing}{civ}').classes('text-sm')
                if kept_name:
                    ui.label(f'The damaged file was kept as {kept_name}, next to the new one.').classes('text-xs')
            ui.button(icon='close', color=None, on_click=lambda _=None: self._close_notice('index-rebuilt')) \
                .props('flat round dense aria-label="Close this message"').classes('rz-icon-btn').tooltip('Close')

    def _index_replaced_banner(self, n: dict[str, Any]) -> None:
        """After a start that made the new index the user asked for on the Settings tab (not the damaged-index
        notice: nothing was wrong)."""
        kept = str(n.get('kept') or '')
        kept_name = kept.replace('\\', '/').rsplit('/', 1)[-1]
        with ui.row().classes('w-full items-start gap-2 rz-banner info no-wrap'):
            ui.icon('info')
            with ui.column().classes('gap-1 min-w-0 flex-1'):
                ui.label('The library index was rebuilt as you asked.').classes('text-sm font-semibold')
                hashing = 'Every file is hashed again after the scan.' if n.get('hash_auto') else \
                    'Every file needs to be hashed again: use Hash all.'
                civ = ' Civitai details are fetched again, because the automatic lookup is on.' \
                    if n.get('civitai_auto') else ''
                ui.label(f'Your folders are scanned again. {hashing}{civ}').classes('text-sm')
                if kept_name:
                    ui.label(f'The old index was kept as {kept_name}.').classes('text-xs')
            ui.button(icon='close', color=None, on_click=lambda _=None: self._close_notice('index-replaced')) \
                .props('flat round dense aria-label="Close this message"').classes('rz-icon-btn').tooltip('Close')

    def _index_rebuild_failed_banner(self, n: dict[str, Any]) -> None:
        """A rebuild was asked for, but this start could not make it: the old index is in use, nothing changed."""
        reason = str(n.get('reason') or 'an unknown error').rstrip('.')
        with ui.row().classes('w-full items-start gap-2 rz-banner warn no-wrap'):
            ui.icon('warning_amber')
            ui.label(f'The index could not be rebuilt: {reason}. Nothing was changed; you can ask again in '
                     'Settings.').classes('text-sm flex-1 min-w-0')
            ui.button(icon='close', color=None, on_click=lambda _=None: self._close_notice('index-rebuild-failed')) \
                .props('flat round dense aria-label="Close this message"').classes('rz-icon-btn').tooltip('Close')

    def _notes_problem_banner(self, n: dict[str, Any]) -> None:
        """notes.json could not be read: notes, tags and favourites are read-only until that is fixed. With a clean
        backup of a damaged file, one button puts it back (the damaged file is kept aside)."""
        with ui.row().classes('w-full items-start gap-2 rz-banner warn no-wrap'):
            ui.icon('warning_amber')
            with ui.column().classes('gap-1 min-w-0 flex-1'):
                ui.label('Your notes could not be read; they are read-only until this is fixed.') \
                    .classes('text-sm font-semibold')
                if n.get('detail'):
                    ui.label(str(n['detail'])).classes('text-xs')
                if n.get('state') == 'damaged' and n.get('backup_ok'):
                    ui.label('A clean backup of the notes exists. Using it keeps the damaged file next to it.') \
                        .classes('text-xs')
                    ui.button('Use the backup', icon='restore', color=None,
                              on_click=lambda _=None: self._restore_notes_backup()) \
                        .props('unelevated dense no-caps size=sm color=primary')
            ui.button(icon='close', color=None, on_click=lambda _=None: self._close_notice('notes-problem')) \
                .props('flat round dense aria-label="Close this message"').classes('rz-icon-btn').tooltip('Close')

    async def _restore_notes_backup(self) -> None:
        try:
            await run.io_bound(self.library.restore_notes_backup)
        except ValueError as exc:
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not use the backup: {exc}')
        else:
            notify_ok('The notes backup is in use again.')
        self._render_notices()
        if self.library_tab is not None:
            self.library_tab.refresh()

    def _overrides_problem_banner(self, n: dict[str, Any]) -> None:
        """overrides.json could not be read: no base model or kind can be set until that is fixed. With a clean backup
        of a damaged file, one button puts it back (the damaged file is kept aside)."""
        with ui.row().classes('w-full items-start gap-2 rz-banner warn no-wrap'):
            ui.icon('warning_amber')
            with ui.column().classes('gap-1 min-w-0 flex-1'):
                ui.label('The base models and kinds you set could not be read; they are read-only until this is '
                         'fixed.').classes('text-sm font-semibold')
                if n.get('detail'):
                    ui.label(str(n['detail'])).classes('text-xs')
                if n.get('state') == 'damaged' and n.get('backup_ok'):
                    ui.label('A clean backup exists. Using it keeps the damaged file next to it.').classes('text-xs')
                    ui.button('Use the backup', icon='restore', color=None,
                              on_click=lambda _=None: self._restore_overrides_backup()) \
                        .props('unelevated dense no-caps size=sm color=primary')
            ui.button(icon='close', color=None, on_click=lambda _=None: self._close_notice('overrides-problem')) \
                .props('flat round dense aria-label="Close this message"').classes('rz-icon-btn').tooltip('Close')

    async def _restore_overrides_backup(self) -> None:
        try:
            await run.io_bound(self.library.restore_overrides_backup)
        except ValueError as exc:
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not use the backup: {exc}')
        else:
            notify_ok('The backup of your base models and kinds is in use again.')
        self._render_notices()
        if self.library_tab is not None:
            self.library_tab.refresh()

    def _keeps_problem_banner(self, n: dict[str, Any]) -> None:
        """keep-both.json could not be read: no group counts as kept on purpose until that is fixed. With a clean
        backup of a damaged file, one button puts it back (the damaged file is kept aside)."""
        with ui.row().classes('w-full items-start gap-2 rz-banner warn no-wrap'):
            ui.icon('warning_amber')
            with ui.column().classes('gap-1 min-w-0 flex-1'):
                ui.label('The groups you keep on purpose could not be read; none counts as kept until this is fixed.') \
                    .classes('text-sm font-semibold')
                if n.get('detail'):
                    ui.label(str(n['detail'])).classes('text-xs')
                if n.get('state') == 'damaged' and n.get('backup_ok'):
                    ui.label('A clean backup exists. Using it keeps the damaged file next to it.').classes('text-xs')
                    ui.button('Use the backup', icon='restore', color=None,
                              on_click=lambda _=None: self._restore_keeps_backup()) \
                        .props('unelevated dense no-caps size=sm color=primary')
            ui.button(icon='close', color=None, on_click=lambda _=None: self._close_notice('keeps-problem')) \
                .props('flat round dense aria-label="Close this message"').classes('rz-icon-btn').tooltip('Close')

    async def _restore_keeps_backup(self) -> None:
        try:
            await run.io_bound(self.library.restore_keeps_backup)
        except ValueError as exc:
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not use the backup: {exc}')
        else:
            notify_ok('The backup of the groups you keep on purpose is in use again.')
        self._render_notices()
        if self.duplicates_tab is not None:
            self.duplicates_tab.refresh()

    # ---- repairs (0.17.0): the ones that are not finished, and a list of them that cannot be used

    def _open_repairs(self) -> list[dict[str, Any]]:
        get = getattr(self.library, 'repair_open', None)  # from memory: asked on every poll
        try:
            return [r for r in (get() or []) if isinstance(r, dict)] if callable(get) else []
        except Exception:
            return []

    def _repairs_problem_banner(self, n: dict[str, Any]) -> None:
        with ui.row().classes('w-full items-start gap-2 rz-banner warn no-wrap'):
            ui.icon('warning_amber')
            with ui.column().classes('gap-1 min-w-0 flex-1'):
                ui.label('The list of open repairs cannot be used, so no repair can start.') \
                    .classes('text-sm font-semibold')
                for text in (n.get('detail'), n.get('path')):
                    if text:
                        ui.label(str(text)).classes('text-xs').style(WRAP)
            ui.button(icon='close', color=None, on_click=lambda _=None: self._close_notice('repairs-problem')) \
                .props('flat round dense aria-label="Close this message"').classes('rz-icon-btn').tooltip('Close')

    def _open_repair_banner(self, r: dict[str, Any]) -> None:
        """One repair that is not finished. It cannot be closed: it goes when the repair ends or is given up."""
        rid, state = str(r.get('id') or ''), str(r.get('state') or '')
        text, held = str(r.get('text') or ''), str(r.get('held_path') or '')
        with ui.row().classes('w-full items-start gap-2 rz-banner warn no-wrap rz-open-repair'):
            ui.icon('warning_amber')
            with ui.column().classes('gap-1 min-w-0 flex-1'):
                with ui.row().classes('items-center gap-2').style(WRAP):
                    ui.label(STATE_WORDS.get(state, 'Not finished')).classes('rz-badge rz-warn')
                    ui.label(f'Repair not finished: {r.get("name") or ""}').classes('text-sm font-semibold').style(WRAP)
                ui.label(text).classes('text-sm').style(WRAP)
                if held and held not in text:
                    ui.label(f'The damaged file is in Holding: {held}').classes('text-xs').style(WRAP)
                if not r.get('can_try'):
                    ui.label('It cannot be looked at from here now. Another copy of the app may be using this library, '
                             'or this one is closing.').classes('text-xs')
                    return
                with ui.row().classes('items-center gap-2 pt-1'):
                    again = ui.button('Try again', icon='refresh', color=None,
                                      on_click=lambda _=None, i=rid: self._repair_try_again(i)) \
                        .props('outline dense no-caps')
                    stop = ui.button('Stop tracking', icon='link_off', color=None,
                                     on_click=lambda _=None, rec=dict(r): self._confirm_repair_stop(rec)) \
                        .props('unelevated dense no-caps').classes('rz-danger-btn')
                    if self._busy:  # another action or a scan: the Library would refuse
                        again.disable()
                        stop.disable()

    async def _repair_call(self, name: str, rid: str, failed: str) -> None:
        """repair_try_again or repair_stop, off the loop. The notice with the button may be drawn again meanwhile."""
        page = page_slot()
        try:
            await run.io_bound(getattr(self.library, name), rid)
        except Exception as exc:
            with page:
                notify_error(str(exc) if isinstance(exc, ValueError) else f'{failed}: {exc}')
                self.poll_status()
            return
        with page:
            self.poll_status()

    async def _repair_try_again(self, rid: str) -> None:
        await self._repair_call('repair_try_again', rid, 'Could not try again')

    def _confirm_repair_stop(self, r: dict[str, Any]) -> None:
        page = page_slot()
        with page, ui.dialog() as dialog, ui.card().classes('rulz-card p-4 gap-3 max-w-[560px]'):
            ui.label('Stop tracking this repair?').classes('rz-title')
            ui.label(str(r.get('path') or '')).classes('text-xs rulz-mono rulz-muted break-all')
            for line in ('No model file is overwritten. The damaged file stays where it is now: in Holding, if it was '
                         'moved there.',
                         'The file is read first, which takes a while for a large one. If it is the good copy, its '
                         'flag is cleared. If it is still the damaged one, its flag stays. If it is neither or cannot '
                         'be read, the app gives up the hash this file should have and hashes it as it is.',
                         'The complete copy next to the file is removed only when the damaged file was found, or when '
                         'the good one is in its place.',
                         'The app cannot finish or undo this repair after that. The message that follows names every '
                         'place and the hash.'):
                ui.label(line).classes('text-sm')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', color=None, on_click=dialog.close).props('flat dense no-caps')

                async def go(_=None) -> None:
                    dialog.close()
                    with page:  # the dialog is deleted once it has closed
                        await self._repair_call('repair_stop', str(r.get('id') or ''), 'Could not stop tracking')

                ui.button('Stop tracking', color=None, on_click=go).props('unelevated dense no-caps') \
                    .classes('rz-danger-btn')
        dialog.on('hide', lambda _=None: dialog.delete())
        dialog.open()

    def _close_notice(self, notice_id: str) -> None:
        self._hidden_notices.add(notice_id)
        dismiss = getattr(self.library, 'dismiss_notice', None)
        if callable(dismiss) and notice_id != 'settings-invalid':
            try:
                dismiss(notice_id)
            except Exception:
                pass
        self._render_notices()

    def _confirm_way_out(self, which: str, status: dict[str, Any]) -> None:
        if status.get('state') == 'missing':
            kept_line = 'There is no settings file now, so nothing is kept aside.'
        elif status.get('state') == 'damaged':
            kept_line = 'The damaged settings file is kept next to it as settings.json.broken-<date>.'
        else:
            kept_line = 'The current settings file is kept next to it as settings.json.broken-<date>.'
        if which == 'backup':
            title = 'Use the backup?'
            lines = [self._backup_text(status), kept_line, 'Then restart RulZ Model Library.']
            label = 'Use the backup'
        else:
            # "Start with default settings" keeps a copy of any backup file next to it (config.settings_reset)
            if status.get('backup_exists') and status.get('state') == 'missing':
                kept_lines = ['There is no settings file now. A copy of its backup is kept as '
                              'settings.json.bak.broken-<date>.']
            elif status.get('backup_exists'):
                kept_lines = [kept_line, 'A copy of its backup is kept as settings.json.bak.broken-<date>.']
            else:
                kept_lines = [kept_line]
            title = 'Start with default settings?'
            lines = ['Your folders are detected again, as on a first start.',
                     'Deleted files are not removed automatically until you set the number of days on the '
                     'Settings tab.',
                     *kept_lines,
                     'Then restart RulZ Model Library.']
            label = 'Start with default settings'
        page = page_slot()
        with page, ui.dialog() as dialog, ui.card().classes('rulz-card p-4 gap-3 max-w-[560px]'):
            ui.label(title).classes('rz-title')
            for line in lines:
                ui.label(line).classes('text-sm')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('Cancel', color=None, on_click=dialog.close).props('flat dense no-caps')

                async def go(_=None) -> None:
                    dialog.close()
                    with page:  # the dialog is deleted once it has closed, and a slow write ends after that
                        await self._settings_way_out(which)

                ui.button(label, color=None, on_click=go).props('unelevated dense no-caps color=primary')
        dialog.on('hide', lambda _=None: dialog.delete())  # made on each click: removed when it closes
        dialog.open()

    async def _settings_way_out(self, which: str) -> None:
        fn = getattr(self.library, 'settings_use_backup' if which == 'backup' else 'settings_reset', None)
        if not callable(fn):
            return
        try:
            await run.io_bound(fn)
        except ValueError as exc:
            notify_error(str(exc))
        except Exception as exc:
            notify_error(f'Could not write the settings file: {exc}')
        else:
            notify_ok('Done. Restart RulZ Model Library.')
        self._render_notices()

    MAX_SCAN_ERRORS_SHOWN = 5

    def _report_scan_errors(self, scan: dict[str, Any], scan_running: bool) -> None:
        """Say what went wrong in a scan that has ended ("WSL did not answer", "folder not found", ...): the first few
        errors and how many more there are. Each set of errors is reported once per page."""
        if scan_running:
            return
        errors = tuple(str(e) for e in (scan.get('errors') or []) if str(e).strip())
        if errors == self._shown_scan_errors:
            return
        self._shown_scan_errors = errors
        if not errors:
            return
        shown = list(errors[:self.MAX_SCAN_ERRORS_SHOWN])
        if len(errors) > len(shown):
            shown.append(f'and {len(errors) - len(shown)} more')
        notify_error('The scan had problems:\n' + '\n'.join(shown))

    def _update_badges(self) -> None:
        dup_count = sum(1 for g in self.library.duplicates() or [] if not g.get('kept'))
        prob_count = len(self.library.problems() or [])
        if self._dup_badge is not None:
            self._dup_badge.set_text(str(dup_count) if dup_count else '')
            self._dup_badge.set_visibility(dup_count > 0)
        if self._prob_badge is not None:
            self._prob_badge.set_text(str(prob_count) if prob_count else '')
            self._prob_badge.set_visibility(prob_count > 0)
        if self.frame is not None:
            self.frame.set_counts(dup_count, prob_count)

    def _view_version(self) -> Any:
        """The Library's change counter (None when it has none: then every poll compares what it would draw)."""
        get = getattr(self.library, 'view_version', None)
        try:
            return get() if callable(get) else None
        except Exception:
            return None

    def _records_to_read(self) -> bool:
        """A big library whose records must be read again: that freezes the page when it is done here."""
        ask = getattr(self.library, 'records_to_read', None)
        return bool(ask()) if callable(ask) else False

    def _on_roots_changed(self) -> None:
        if self._records_to_read():
            self._draw_due = True
            self.poll_status()  # reads them in a worker thread, then draws
        else:
            self._refresh_all_data()

    def _refresh_all_data(self, force: bool = True) -> None:
        """Redraw the open tab. `force=False` (the status poll): the Library tab redraws only the parts whose data
        changed, so an open list stays open and nothing flickers."""
        self._update_badges()
        active = self.tabs.value if self.tabs is not None else 'library'
        if active == 'library' and self.library_tab is not None:
            self.library_tab.refresh(force)
        elif active == 'duplicates' and self.duplicates_tab is not None:
            self.duplicates_tab.refresh()
        elif active == 'problems' and self.problems_tab is not None:
            self.problems_tab.refresh()
        elif active == 'missing' and self.missing_tab is not None:
            self.missing_tab.refresh()  # read again only when missing_version() changed
        elif active == 'space' and self.space_tab is not None:
            self.space_tab.refresh()
        elif active == 'runs' and self.runs_tab is not None:
            self.runs_tab.refresh()
        elif active == 'inbox' and self.inbox_tab is not None:
            self.inbox_tab.refresh()
        elif active == 'backup' and self.backup_tab is not None:
            self.backup_tab.refresh()  # read again only when something changed

    def poll_status(self) -> None:
        scan = self.library.scan_status() or {}
        hashing = self.library.hash_status() or {}
        act = self.library.action_status() or {}

        act_running = bool(act.get('running'))
        scan_running = bool(scan.get('running'))
        hash_running = bool(hashing.get('running'))
        hash_paused = bool(hashing.get('paused'))
        done_bytes = int(hashing.get('done_bytes') or 0)
        total_bytes = int(hashing.get('total_bytes') or 0)

        # File actions stay off while an action or a scan runs
        busy = act_running or scan_running
        if busy != self._busy:
            self._busy = busy
            self.actions.busy = busy
            if self.library_tab is not None:
                late = self._records_to_read()
                self.library_tab.set_busy(busy, redraw=not late)
                self._draw_due = self._draw_due or late  # its panel is drawn when the records are read
            if self.duplicates_tab is not None:
                self.duplicates_tab.set_busy(busy)
            if self.holding_tab is not None:
                self.holding_tab.set_busy(busy)
            if self.missing_tab is not None:
                self.missing_tab.set_busy(busy)
            if self.runs_tab is not None:
                self.runs_tab.set_busy(busy)
            if self.inbox_tab is not None:
                self.inbox_tab.set_busy(busy)
            if self.backup_tab is not None:
                self.backup_tab.set_busy(busy)
            if self.settings_tab is not None:
                self.settings_tab.set_busy(busy)  # the folders' Rescan buttons

        self._report_scan_errors(scan, scan_running)

        # Settings that could not be read: nothing may be scanned or hashed in this run
        self._render_notices()
        settings_problem = bool(self._settings_status().get('problem'))

        # Update top bar buttons
        if self._rescan_btn is not None:
            if scan_running or act_running or settings_problem:
                self._rescan_btn.disable()
            else:
                self._rescan_btn.enable()
        if self._hash_btn is not None:
            if settings_problem:
                self._hash_btn.disable()
            else:
                self._hash_btn.enable()

        if self._hash_btn is not None:
            if hash_running and not hash_paused:
                self._hash_btn.set_text('Pause')
                if not self.new_look:
                    self._hash_btn.props('icon=pause')
            elif hash_paused:
                self._hash_btn.set_text('Resume hash')
                if not self.new_look:
                    self._hash_btn.props('icon=play_arrow')
            else:
                self._hash_btn.set_text('Hash all')
                if not self.new_look:
                    self._hash_btn.props('icon=fingerprint')
        if self._run_pause_btn is not None:  # the new look's running card pauses and resumes hashing too
            self._run_pause_btn.set_visibility((hash_running or hash_paused) and not act_running and not scan_running)
            self._run_pause_btn.set_text('Resume' if hash_paused else 'Pause')

        # Update progress strip
        if self._cancel_btn is not None:  # a repair can only be cancelled before anything is moved
            self._cancel_btn.set_visibility(act_running and (act.get('op') != 'repair' or can_cancel(act)))
        if self._progress_card is not None:
            if act_running:
                op = str(act.get('op') or '')
                name = str(act.get('name') or '')
                label = OP_LABELS.get(op, 'Working')
                self._progress_label.set_text(progress_label(name) if op == 'repair' else f'{label} {name}'.strip())
                a_done = int(act.get('done') or 0)
                a_total = int(act.get('total') or 0)
                if op == 'inbox-batch':  # the bar counts files; `done` and `total` are the current copy's bytes
                    a_done, a_total = int(act.get('batch_done') or 0), int(act.get('batch_total') or 0)
                phase = str(act.get('phase') or '')
                sub = phase
                if op == 'repair':  # a step in words; the two short last steps have no amount
                    sub = progress_text(act)
                    a_total = a_total if has_amount(act) else 0
                elif op in BACKUP_OPS:  # the bar shows bytes: of the current file (backup), of all of them (check)
                    sub = backup_progress(act)
                elif op in BATCH_OPS:  # a batch counts files, not bytes
                    sub = f'{a_done:,} of {a_total:,} files'
                elif a_total > 0:
                    sub = (sub + ' · ' if sub else '') + f'{fmt_size(a_done)} of {fmt_size(a_total)}'
                self._progress_sub.set_text(sub)
                if a_total > 0:
                    self._progress_bar.props(remove='indeterminate')
                    self._progress_bar.set_value(min(max(a_done / a_total, 0.0), 1.0))
                else:
                    self._progress_bar.props('indeterminate')
                self._progress_card.set_visibility(True)
            elif scan_running:
                root_name = scan.get('root') or 'folders'
                files_found = int(scan.get('files') or 0)
                self._progress_label.set_text(f'Scanning {root_name}...')
                self._progress_sub.set_text(f'{files_found:,} files found')
                self._progress_bar.props('indeterminate')
                self._progress_card.set_visibility(True)
            elif hash_running or hash_paused:
                current = hashing.get('current') or ''
                queue = int(hashing.get('queue') or 0)
                verifying = hashing.get('mode') == 'verify'  # the disk health re-check shares the worker
                state_word = ('Re-checking paused' if hash_paused else 'Re-checking') if verifying else \
                    ('Hashing paused' if hash_paused else 'Hashing')
                label = f'{state_word}: {current}' if current else state_word
                self._progress_label.set_text(label)
                sub = f'{fmt_size(done_bytes)} of {fmt_size(total_bytes)}'
                if queue:
                    sub += f' · {queue:,} queued'
                self._progress_sub.set_text(sub)
                self._progress_bar.props(remove='indeterminate')
                ratio = (done_bytes / total_bytes) if total_bytes > 0 else 0.0
                self._progress_bar.set_value(min(max(ratio, 0.0), 1.0))
                self._progress_card.set_visibility(True)
            else:
                self._progress_card.set_visibility(False)

        if self.frame is not None:
            self.frame.tick()
        self._follow_look()

        if self.inbox_tab is not None:  # at most every few seconds: the badge, and the open Inbox tab
            self.inbox_tab.tick(self.tabs is not None and self.tabs.value == 'inbox')
        if self.missing_tab is not None and self.tabs is not None and self.tabs.value == 'missing':
            self.missing_tab.refresh()  # missing_version() can change when view_version() does not
        if self.backup_tab is not None and self.tabs is not None and self.tabs.value == 'backup':
            self.backup_tab.refresh()  # as above: a backup or a check changes it

        # Redraw data only when the Library says what the tabs show may have changed (or a job or a file action just
        # ended). Hash progress bytes are not part of that: a tick while hashing touches the progress strip only.
        job_ended = (self._last_scan_running and not scan_running) or (self._last_hash_running and not hash_running)
        self._last_scan_running = scan_running
        self._last_hash_running = hash_running

        # A file action ended (not one that was already over when the page loaded, except the look at unfinished repairs
        # at the start, until the user closes that result): say how it went, redraw
        last = act.get('last') if isinstance(act.get('last'), dict) else None
        last_time = float(last.get('time') or 0) if last else 0.0
        action_ended = False
        if self._seen_action_time is None:
            self._seen_action_time = last_time
            if last and last.get('at_start'):  # 0.17.0: unfinished repairs, looked at before this page was opened
                self._show_result(last, str(act.get('error_code') or ''))
        elif last and last_time != self._seen_action_time and not act_running:
            action_ended = True
            self._seen_action_time = last_time
            self._show_result(last, str(act.get('error_code') or ''))
            # a renamed or moved file has a new key: keep it selected under that key
            if last.get('ok') and last.get('key') and self.library_tab is not None \
                    and self.library_tab.selected_key and self.library_tab.selected_key == last.get('from_key'):
                self.library_tab.selected_key = str(last['key'])
            if self.holding_tab is not None:  # a closed Holding tab only counts them, and draws them when it is opened
                self.holding_tab.refresh(draw=self.tabs is not None and self.tabs.value == 'holding')
            # a backup action may have found the drive gone, which changes no version: look again
            if str(last.get('op') or '') in BACKUP_OPS and self.backup_tab is not None and self.tabs is not None \
                    and self.tabs.value == 'backup':
                self.backup_tab.refresh(True)
        self._draw_due = self._draw_due or job_ended or action_ended
        self._after_action = self._after_action or action_ended

        # A running job changes the version all the time (every hashed or moved file). A redraw that took long is then
        # not repeated on each tick: the version stays "not drawn", so the change is drawn a little later, and at the
        # latest when the job ends.
        version = self._view_version()
        started = time.monotonic()
        wait = (scan_running or hash_running or act_running) and started < self._redraw_not_before
        if self._draw_due or ((version is None or version != self._last_view_version) and not wait):
            self._draw_changes(version, started)

    def _draw_changes(self, version: Any, started: float) -> None:
        """Redraw what changed, once the records of a big library are read again."""
        if self._reading:
            return  # the read that runs ends with a redraw
        if self._records_to_read():
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass  # no event loop (a plain call): nothing to freeze
            else:
                self._reading = True
                background_tasks.create(self._read_then_draw(), name='read-records')
                return
        self._draw_due = False
        self._draw_now(version, started)

    async def _read_then_draw(self) -> None:
        """Have the records read in a worker thread, then redraw from them. The page answers clicks and shows progress
        meanwhile. What changes during the read is drawn after the next one: a later poll sees another version."""
        version = self._last_view_version
        try:
            while True:
                self._draw_due = False
                version, started = self._view_version(), time.monotonic()
                read = await run.io_bound(self.library.read_records)
                if self._client is None or getattr(self._client, 'is_deleted', False):
                    return  # the page was closed meanwhile
                if not self._draw_due:
                    break
                read = None  # a file action or a job ended during the read: these records may not have its result
            with self._client, self.library.shown_from(read):
                self._draw_now(version, started)
        except Exception:
            log.exception('the page could not be redrawn')
            self._last_view_version = version  # the next change tries again, not every poll
        finally:
            self._reading = False

    def _draw_now(self, version: Any, started: float) -> None:
        after_action, self._after_action = self._after_action, False
        self._last_view_version = version
        self._refresh_all_data(force=False)
        if after_action and self.library_tab is not None and self.tabs is not None and self.tabs.value == 'library':
            self.library_tab.refresh_detail()  # also what the file's record does not say
        ended = time.monotonic()
        took = ended - started
        self._redraw_not_before = ended + min(REDRAW_SPACING * took, REDRAW_WAIT_MAX) if took > REDRAW_SLOW else 0.0


CARRY: dict[str, dict[str, Any]] = {}  # switching the look: token -> what the page showed (taken once)
CARRY_KEPT = 50
CARRIED_FILTERS = ('root_id', 'kind', 'base_model', 'flag', 'linked_only', 'favourites_only', 'never_used',
                   'update_only', 'tag')

# ops over many files: they count files, and Cancel is not an error
BATCH_OPS = ('batch', 'inbox-batch', 'backup-batch', 'backup-check')
BACKUP_OPS = ('backup', 'backup-batch', 'backup-check', 'copy-back')
NOT_MOVED_SHOWN = 5  # the result strip names at most this many files that were not moved (0.9.0)


def not_moved_text(names: list[str]) -> str:
    """'a, b, c, d, e and 3 more': the strip stays short whatever the batch size."""
    shown = ', '.join(names[:NOT_MOVED_SHOWN])
    rest = len(names) - NOT_MOVED_SHOWN
    return f'{shown} and {rest} more' if rest > 0 else shown


def backup_progress(act: dict[str, Any]) -> str:
    """The line under the running card for a backup, a check or a copy back."""
    op = str(act.get('op') or '')
    n, count = int(act.get('batch_done') or 0), int(act.get('batch_total') or 0)
    done, total = int(act.get('done') or 0), int(act.get('total') or 0)
    parts = []
    if op == 'backup-batch' and count:
        parts.append(f'File {min(n + 1, count):,} of {count:,}')
    elif op == 'backup-check' and count:
        parts.append(f'{n:,} of {count:,} backups')
    phase = str(act.get('phase') or '')
    if phase:
        parts.append(PHASE_WORDS.get(phase, phase))
    if total > 0:
        parts.append(f'{fmt_size(min(done, total))} of {fmt_size(total)}')
    return ' · '.join(parts)


def preview_response(library: Any, key: str, n: int) -> Response:
    """The n-th picture of the file with this key, or a 404. Only a picture the Library lists for that key is ever
    opened: the browser sends a key and a number, never a path. Anything that is not a picture of at most 20 MiB is a
    404 too. The file is opened once: its size and first bytes are checked on that handle and the bytes sent are the
    ones checked, so the file cannot be swapped for another between the check and the send."""
    try:
        found = library.preview_file(key, n)
    except Exception:
        log.exception('looking up a preview failed')
        found = None
    if not found:
        return Response(status_code=404)
    try:
        picture = previews.read_picture(found[0])
    except Exception:
        log.exception('reading a preview failed')
        picture = None
    if picture is None:
        return Response(status_code=404)
    data, media = picture
    return Response(content=data, media_type=media, headers={'Cache-Control': 'private, max-age=300',
                                                             'X-Content-Type-Options': 'nosniff'})


def register_preview_route(library: Any) -> None:
    """GET /preview/<n>?key=<file key>: the pictures of the detail panel (see preview_response)."""

    @app.get('/preview/{n}')
    def preview(n: str, key: str = '') -> Response:
        try:
            number = int(n)
        except ValueError:
            return Response(status_code=404)  # not a number: a 404, not a validation error
        return preview_response(library, key, number)


def register_pages(library: Any) -> None:
    """Register the main NiceGUI route for RulZ Model Library."""
    register_preview_route(library)
    register_picture_route()

    @ui.page('/', response_timeout=PAGE_TIMEOUT)
    def index_page(carry: str = '') -> Any:
        page = ModelLibraryPage(library)
        state = CARRY.pop(carry, None) if carry else None
        if page._records_to_read():
            return page.build_after_reading(state)  # NiceGUI waits for it before it answers the browser
        page.build(state)
        return None
