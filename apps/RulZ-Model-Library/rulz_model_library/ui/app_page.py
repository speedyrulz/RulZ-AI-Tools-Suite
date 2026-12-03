"""Main single-page shell: top bar, progress strip, tabs, and 1 s status poller."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from .common import APP_NAME, fmt_size, notify_error, notify_ok
from .duplicates_tab import DuplicatesTab
from .library_tab import LibraryTab
from .problems_tab import ProblemsTab
from .settings_tab import SettingsTab
from .theme import ICON_URL, STATIC, PageLook


class ModelLibraryPage:
    """Builds and coordinates the top bar, tabs, and live scan/hash progress."""

    def __init__(self, library: Any) -> None:
        self.library = library
        self.look: PageLook | None = None
        self.tabs: Any = None
        self.library_tab: LibraryTab | None = None
        self.duplicates_tab: DuplicatesTab | None = None
        self.problems_tab: ProblemsTab | None = None
        self.settings_tab: SettingsTab | None = None

        self._rescan_btn: Any = None
        self._hash_btn: Any = None
        self._dup_badge: Any = None
        self._prob_badge: Any = None
        self._progress_card: Any = None
        self._progress_label: Any = None
        self._progress_bar: Any = None
        self._progress_sub: Any = None

        self._last_scan_running = False
        self._last_hash_running = False
        self._last_hash_done = -1

    def build(self) -> None:
        self.look = PageLook(self.library)
        ui.page_title(APP_NAME)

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
                search_input.on_value_change(lambda e: self._on_search(e.value))

                self._rescan_btn = ui.button('Rescan', icon='refresh', on_click=self._on_rescan) \
                    .props('unelevated dense no-caps color=primary')
                self._hash_btn = ui.button('Hash all', icon='fingerprint', on_click=self._on_hash_toggle) \
                    .props('outline dense no-caps color=primary')

                with ui.button(on_click=self.look.toggle, color=None).props('flat round dense').classes('rz-icon-btn'):
                    ui.icon('light_mode').classes('rz-dark-only')
                    ui.icon('dark_mode').classes('rz-light-only')
                    ui.tooltip('Switch between dark and light theme')

                with ui.button(icon='settings', on_click=lambda: self._switch_tab('settings'), color=None) \
                        .props('flat round dense').classes('rz-icon-btn'):
                    ui.tooltip('Settings')

        # Main container
        with ui.column().classes('w-full max-w-[1480px] mx-auto p-4 gap-3'):
            # Progress strip (hidden when idle)
            with ui.card().classes('w-full rulz-card p-3 gap-2') as progress_card:
                self._progress_card = progress_card
                with ui.row().classes('w-full items-center justify-between gap-2'):
                    self._progress_label = ui.label('').classes('text-sm font-medium')
                    self._progress_sub = ui.label('').classes('text-xs rulz-mono rulz-muted')
                self._progress_bar = ui.linear_progress(value=0.0, show_value=False).props('rounded size=6px')
            progress_card.set_visibility(False)

            # Tabs
            with ui.tabs(value='library').classes('w-full rz-tabs').props('align=left') as tabs:
                self.tabs = tabs
                ui.tab('library', label='Library', icon='inventory_2')
                with ui.tab('duplicates', label='Duplicates', icon='content_copy'):
                    self._dup_badge = ui.badge('', color='primary').props('rounded').classes('ml-1')
                    self._dup_badge.set_visibility(False)
                with ui.tab('problems', label='Problems', icon='warning_amber'):
                    self._prob_badge = ui.badge('', color='negative').props('rounded').classes('ml-1')
                    self._prob_badge.set_visibility(False)
                ui.tab('settings', label='Settings', icon='settings')

            self.library_tab = LibraryTab(self.library)
            self.duplicates_tab = DuplicatesTab(self.library, on_inspect=self._inspect_file)
            self.problems_tab = ProblemsTab(self.library, on_inspect=self._inspect_file)
            self.settings_tab = SettingsTab(self.library, self.look, on_roots_changed=self._refresh_all_data)

            with ui.tab_panels(tabs, value='library').classes('w-full bg-transparent').props('animated=false'):
                with ui.tab_panel('library').classes('p-0 pt-2'):
                    self.library_tab.build()
                with ui.tab_panel('duplicates').classes('p-0 pt-2'):
                    self.duplicates_tab.build()
                with ui.tab_panel('problems').classes('p-0 pt-2'):
                    self.problems_tab.build()
                with ui.tab_panel('settings').classes('p-0 pt-2'):
                    self.settings_tab.build()

            tabs.on_value_change(lambda e: self._on_tab_change(e.value))

        self._update_badges()
        self.poll_status()
        ui.timer(1.0, self.poll_status)

    def _switch_tab(self, name: str) -> None:
        if self.tabs is not None:
            self.tabs.set_value(name)

    def _inspect_file(self, key: str) -> None:
        if self.library_tab is not None:
            self.library_tab.select_file(key)
        self._switch_tab('library')

    def _on_search(self, value: str | None) -> None:
        if self.library_tab is not None:
            self.library_tab.set_search(value or '')
        if value and self.tabs is not None and self.tabs.value != 'library':
            self._switch_tab('library')

    def _on_tab_change(self, tab_name: str | None) -> None:
        if tab_name == 'library' and self.library_tab is not None:
            self.library_tab.refresh()
        elif tab_name == 'duplicates' and self.duplicates_tab is not None:
            self.duplicates_tab.refresh()
        elif tab_name == 'problems' and self.problems_tab is not None:
            self.problems_tab.refresh()
        elif tab_name == 'settings' and self.settings_tab is not None:
            self.settings_tab.refresh()

    def _on_rescan(self) -> None:
        try:
            self.library.rescan()
            notify_ok('Scan started.')
            self.poll_status()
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

    def _update_badges(self) -> None:
        dup_count = len(self.library.duplicates() or [])
        prob_count = len(self.library.problems() or [])
        if self._dup_badge is not None:
            self._dup_badge.set_text(str(dup_count) if dup_count else '')
            self._dup_badge.set_visibility(dup_count > 0)
        if self._prob_badge is not None:
            self._prob_badge.set_text(str(prob_count) if prob_count else '')
            self._prob_badge.set_visibility(prob_count > 0)

    def _refresh_all_data(self) -> None:
        self._update_badges()
        active = self.tabs.value if self.tabs is not None else 'library'
        if active == 'library' and self.library_tab is not None:
            self.library_tab.refresh()
        elif active == 'duplicates' and self.duplicates_tab is not None:
            self.duplicates_tab.refresh()
        elif active == 'problems' and self.problems_tab is not None:
            self.problems_tab.refresh()

    def poll_status(self) -> None:
        scan = self.library.scan_status() or {}
        hashing = self.library.hash_status() or {}

        scan_running = bool(scan.get('running'))
        hash_running = bool(hashing.get('running'))
        hash_paused = bool(hashing.get('paused'))
        done_bytes = int(hashing.get('done_bytes') or 0)
        total_bytes = int(hashing.get('total_bytes') or 0)

        # Update top bar buttons
        if self._rescan_btn is not None:
            if scan_running:
                self._rescan_btn.disable()
            else:
                self._rescan_btn.enable()

        if self._hash_btn is not None:
            if hash_running and not hash_paused:
                self._hash_btn.set_text('Pause')
                self._hash_btn.props('icon=pause')
            elif hash_paused:
                self._hash_btn.set_text('Resume hash')
                self._hash_btn.props('icon=play_arrow')
            else:
                self._hash_btn.set_text('Hash all')
                self._hash_btn.props('icon=fingerprint')

        # Update progress strip
        if self._progress_card is not None:
            if scan_running:
                root_name = scan.get('root') or 'folders'
                files_found = int(scan.get('files') or 0)
                self._progress_label.set_text(f'Scanning {root_name}...')
                self._progress_sub.set_text(f'{files_found:,} files found')
                self._progress_bar.props('indeterminate')
                self._progress_card.set_visibility(True)
            elif hash_running or hash_paused:
                current = hashing.get('current') or ''
                queue = int(hashing.get('queue') or 0)
                state_word = 'Hashing paused' if hash_paused else 'Hashing'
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

        # Refresh data when a scan or hash completes, or when hash bytes advance
        should_refresh = (
            (self._last_scan_running and not scan_running)
            or (self._last_hash_running and not hash_running)
            or (hash_running and done_bytes != self._last_hash_done)
        )
        self._last_scan_running = scan_running
        self._last_hash_running = hash_running
        self._last_hash_done = done_bytes

        if should_refresh:
            self._refresh_all_data()


def register_pages(library: Any) -> None:
    """Register the main NiceGUI route for RulZ Model Library."""

    @ui.page('/')
    def index_page() -> None:
        ModelLibraryPage(library).build()
