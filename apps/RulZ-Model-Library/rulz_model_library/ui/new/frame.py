"""The new look's frame (0.12.0 preview): the left rail with the five places, the running card, the disk meters,
search and the foot; a page header on every place; Help as a side panel. The pages themselves are the same tab
classes the old look uses, so every action behaves the same in both looks.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable

from nicegui import run, ui

from ..common import fmt_size, focus_element
from ..theme import ICON_URL, STATIC
from . import style
from .icons import svg

if TYPE_CHECKING:
    from ..app_page import ModelLibraryPage

log = logging.getLogger(__name__)

CLEAN_UP = ('duplicates', 'problems', 'missing', 'runs', 'backup')  # the views of the Clean up place
METER_SECONDS = 60.0  # how often the disk meters ask for free space
LOW_FREE = 0.10  # a disk with less than this part free shows its meter in the warning colour

SETTINGS_SECTIONS = (  # (title of the section's card, icon of its tile)
    ('Folders to scan', 'library'), ('Workflow folders', 'file-check'), ('WSL distro', 'hard-drive'),
    ('Hashing and Civitai', 'fingerprint'), ('Deleted files', 'archive'), ('Disk health re-check', 'history'),
    ('Downloads inbox', 'download'), ('Index', 'refresh-cw'), ('Appearance', 'sun'),
)

HELP = (
    ('What each place is for', [
        '<b>Library</b> lists every model file in the folders you scan. Click a file to see its path, SHA-256, '
        'header, Civitai match, pictures, the workflows that use it, and to rename, move or delete it.',
        '<b>Inbox</b> shows finished downloads with the model folder each one should go to.',
        '<b>Clean up</b> has five views: <b>Duplicates</b> (the same file more than once), <b>Problems</b> '
        '(damaged, changed on disk, copies that differ, hash mismatches), <b>Missing</b> (models your saved '
        'workflows name that ComfyUI may not find), <b>Runs</b> (training runs with several saved files: keep '
        'the ones you want) and <b>Backup</b> (checked copies of chosen models on another drive).',
        '<b>Space</b> shows where the disk space goes.',
        '<b>Holding</b> keeps deleted and moved-away files for the days set in Settings, so you can restore them.',
    ]),
    ('How Holding keeps files safe', [
        'Delete moves a file to a holding folder on the same disk; nothing is removed for good until its days are '
        'over or you press Empty. Restore puts it back where it was.',
        'A repair moves the damaged file there too, and keeps it until you empty it yourself.',
    ]),
    ('Backup', [
        'Choose a folder on another drive. Tick files and press <b>Back up ticked</b>: every copy is read back and '
        'compared before it counts. Your own files are only read.',
        '<b>Check</b> reads a backup again. <b>Copy back</b> puts a copy into a folder you choose and never '
        'overwrites. Use Safely remove in Windows before you unplug the drive.',
    ]),
    ('What the flags mean', [
        '<b>Damaged?</b> the header could not be read: the file may be cut short.',
        '<b>Changed on disk</b> the file is not the one that was hashed: on Problems, repair it from a healthy copy '
        'or accept the new contents.',
        '<b>Copies differ</b> two files with the same name and size have different contents.',
        '<b>Unsafe pickle</b> an old-style file with code references that are not the usual tensor code.',
    ]),
    ('Keys', [
        '<b>Ctrl+K</b> search. <b>Esc</b> closes this panel. <b>Tab</b> moves through the page; the first stop '
        'skips to the page.',
    ]),
    ('The look', [
        'This is the new look, a preview. Settings, Appearance has the page size and <b>Back to the old UI</b>. '
        'Your folders, files and settings are the same in both looks.',
    ]),
)


class NewFrame:
    """Builds the new look around the page's tabs and keeps the rail in step with the current place."""

    def __init__(self, page: ModelLibraryPage) -> None:
        self.page = page
        self.library = page.library
        self._places: dict[str, Any] = {}  # place -> its row in the rail
        self._settings_buttons: list[Any] = []
        self._view_tabs: list[tuple[str, Any, Any]] = []  # (view, button, count label), one set per Clean up view
        self._counts: dict[str, int] = {}
        self._cleanup_view = 'duplicates'  # the view the Clean up place opens on: the last one shown
        self._meters: Any = None
        self._meters_sig: Any = None
        self._help: Any = None
        self._search_box: Any = None
        self._inbox_place: Any = None
        self._zoom_label: Any = None
        self._zoom_slider: Any = None

    # ------------------------------------------------------------------ build

    def build(self) -> None:
        page = self.page
        ui.add_css(style.css())
        ui.add_head_html(style.head_html())
        ui.query('body').classes('rz-new')
        ui.html('<a class="rz-skip" href="#rz-main">Skip to the page</a>', sanitize=False)
        self._build_rail()
        self._build_topbar()
        with ui.element('main').classes('rz-main').props('id=rz-main tabindex=-1'):
            page._result_card = ui.card().classes('w-full rulz-card p-3 gap-2 rz-result')
            page._result_card.set_visibility(False)
            page._notice_box = ui.element('div').classes('rz-notices')
            page._render_notices()
            self._build_panels()
        self._build_help()
        # not the default, which ignores keys from buttons: Esc must close Help with one focused
        ui.keyboard(on_key=self._on_key, ignore=['input', 'select', 'textarea'])
        self.set_current('library')
        ui.timer(0.2, self.refresh_meters, once=True)
        ui.timer(METER_SECONDS, self.refresh_meters)

    def _mark(self) -> None:
        if (STATIC / 'icon.png').is_file():
            ui.element('img').props(f'src="{ICON_URL}" alt=""').classes('rz-mark')
        else:
            ui.label('R').classes('rz-mark').props('aria-hidden=true')

    def _icon_button(self, icon: str, label: str, on_click: Callable[..., Any], classes: str = '') -> Any:
        with ui.button(on_click=on_click, color=None).props(f'flat aria-label="{label}"').classes(classes) as b:
            ui.html(svg(icon), sanitize=False)
            ui.tooltip(label)
        return b

    def _theme_button(self, classes: str = '') -> Any:
        with ui.button(on_click=self.page.look.toggle, color=None) \
                .props('flat aria-label="Switch between dark and light theme"').classes(classes) as b:
            ui.html(f'<span class="rz-dark-only">{svg("sun")}</span>', sanitize=False)
            ui.html(f'<span class="rz-light-only">{svg("moon")}</span>', sanitize=False)
            ui.tooltip('Switch between dark and light theme')
        return b

    def _build_topbar(self) -> None:
        """Under 700px wide: the mark, the name and the foot's buttons in a 48px bar (the places go to the bottom)."""
        with ui.element('header').classes('rz-topbar'):
            self._mark()
            ui.label('Model Library').classes('rz-app')
            with ui.element('button').classes('rz-top-ring').props('type=button aria-label="What runs now"') as top_ring:
                ring = ui.circular_progress(value=0, show_value=False, size='28px', color='primary') \
                    .props('track-color=grey-8')
                ring.bind_value_from(self.page._progress_bar, 'value')
                self._run_menu()
            top_ring.bind_visibility_from(self.page._progress_card, 'visible')
            self._icon_button('search', 'Search', self._open_search)
            self._icon_button('circle-help', 'Help', self.toggle_help)
            self._theme_button()
            self._settings_buttons.append(
                self._icon_button('settings', 'Settings', lambda: self.page._switch_tab('settings')))

    def _build_rail(self) -> None:
        page = self.page
        with ui.element('nav').classes('rz-rail').props('aria-label="Places"'):
            with ui.element('div').classes('rz-brand-row'):
                self._mark()
                with ui.element('div').classes('rz-brand-name rz-wide-only'):
                    ui.label('Model Library').classes('rz-app')
            with ui.element('div').classes('rz-places'):
                self._place('library', 'Library', 'library')
                if page._has_inbox():
                    self._inbox_place = self._place('inbox', 'Inbox', 'download')
                    page._inbox_badge = self._count_label(self._inbox_place)
                    self._inbox_place.set_visibility(self._inbox_on())
                cleanup = self._place('cleanup', 'Clean up', 'sparkles')
                page._prob_badge = self._count_label(cleanup, danger=True)
                self._place('space', 'Space', 'chart-pie')
                holding = self._place('holding', 'Holding', 'archive')
                page._hold_badge = self._count_label(holding)
            ui.element('div').classes('rz-rail-fill')
            self._build_running_card()
            self._meters = ui.element('div').classes('rz-meters rz-wide-only').props('aria-label="Free disk space"')
            self._build_search()
            with ui.element('div').classes('rz-foot'):
                self._icon_button('search', 'Search (Ctrl+K)', self._open_search, 'rz-search-btn')
                self._icon_button('circle-help', 'Help', self.toggle_help)
                self._theme_button()
                self._settings_buttons.append(
                    self._icon_button('settings', 'Settings', lambda: self.page._switch_tab('settings')))

    def _place(self, place: str, name: str, icon: str) -> Any:
        with ui.element('button').classes('rz-place').props(f'type=button aria-label="{name}"') as row:
            ui.html(svg(icon, 24), sanitize=False)
            ui.label(name).classes('rz-place-name rz-wide-only')
            ui.tooltip(name).classes('rz-rail-tip').props('anchor="center right" self="center left"')
        row.on('click', lambda _=None, p=place: self.go(p))
        self._places[place] = row
        return row

    @staticmethod
    def _count_label(row: Any, danger: bool = False) -> Any:
        with row:
            label = ui.label('').classes('rz-count' + (' rz-danger' if danger else ''))
        label.set_visibility(False)
        return label

    def _build_running_card(self) -> None:
        """What runs now (a scan, hashing, a re-check, a file action), in sight on every place. Replaces the old look's
        progress strip: the page's poll fills it through the same attributes."""
        page = self.page
        with ui.element('div').classes('rz-run-card').props('role=status aria-live=polite') as card:
            page._progress_card = card
            page._progress_label = ui.label('').classes('rz-run-title')
            page._progress_label.on('click', lambda _=None: page._switch_tab('library'))
            page._progress_sub = ui.label('').classes('rz-run-sub rulz-mono')
            page._progress_bar = ui.linear_progress(value=0.0, show_value=False).props('rounded size=6px')
            with ui.row().classes('gap-2 no-wrap'):
                page._run_pause_btn = ui.button('Pause', on_click=page._on_hash_toggle, color=None) \
                    .props('outline dense no-caps')
                page._run_pause_btn.set_visibility(False)
                page._cancel_btn = ui.button('Cancel', on_click=page._on_cancel_action, color=None) \
                    .props('outline dense no-caps')
                page._cancel_btn.tooltip('Stops a copy and removes the partial copy. Other steps finish first.')
                page._cancel_btn.set_visibility(False)
        card.set_visibility(False)
        with ui.element('button').classes('rz-run-ring').props('type=button aria-label="What runs now"') as ring_box:
            ring = ui.circular_progress(value=0, show_value=False, size='40px', color='primary')
            ring.bind_value_from(page._progress_bar, 'value')
            ui.tooltip('').bind_text_from(page._progress_label, 'text').classes('rz-rail-tip')
            self._run_menu()
        ring_box.bind_visibility_from(card, 'visible')

    def _run_menu(self) -> None:
        """In a narrow window the running card is a ring: a click on it shows the card's text and its buttons."""
        page = self.page
        with ui.menu(), ui.column().classes('rz-run-menu gap-2'):
            ui.label('').bind_text_from(page._progress_label, 'text').classes('font-semibold break-all')
            ui.label('').bind_text_from(page._progress_sub, 'text').classes('text-sm rulz-muted')
            with ui.row().classes('gap-2 no-wrap'):
                pause = ui.button('Pause', on_click=page._on_hash_toggle, color=None).props('outline dense no-caps')
                pause.bind_text_from(page._run_pause_btn, 'text')
                pause.bind_visibility_from(page._run_pause_btn, 'visible')
                ui.button('Cancel', on_click=page._on_cancel_action, color=None).props('outline dense no-caps') \
                    .bind_visibility_from(page._cancel_btn, 'visible')

    def _build_search(self) -> None:
        page = self.page
        with ui.element('div').classes('rz-rail-search rz-wide-only'):
            box = ui.input(placeholder='Search').props('outlined clearable aria-label="Search"') \
                .classes('w-full')
            with box.add_slot('prepend'):
                ui.html(svg('search'), sanitize=False)
            with box.add_slot('append'):
                ui.label('Ctrl K').classes('rz-kbd')
        page._search_input = box
        self._search_box = box
        box.on_value_change(lambda e: page._on_search(e.value))
        box.on('keydown.enter', lambda _=None: page._search_now())
        box.on('blur', lambda _=None: ui.query('body').classes(remove='rz-search-open'))

    def _open_search(self) -> None:
        ui.query('body').classes(add='rz-search-open')
        if self._search_box is not None:
            self._search_box.run_method('focus')

    # ------------------------------------------------------------------ the pages

    def _head(self, title: str, sub: str = '') -> tuple[Any, Any]:
        """A page header: the title, one line under it, and a box at the right for the place's actions."""
        with ui.element('div').classes('rz-page-head'):
            with ui.element('div'):
                ui.html(f'<h1>{title}</h1>', sanitize=False)
                sub_label = ui.label(sub).classes('rz-page-sub')
            actions = ui.element('div').classes('rz-head-actions')
        return sub_label, actions

    def _build_panels(self) -> None:
        page = self.page
        with ui.tab_panels(value='library', animated=False).classes('w-full rz-panels') as panels:
            page.tabs = panels
            with ui.tab_panel('library').classes('p-0'):
                sub, actions = self._head('Library')
                page.library_tab._totals_label = sub
                with actions:
                    self._library_actions()
                page.library_tab.build(new_look=True)
            if page.inbox_tab is not None:
                with ui.tab_panel('inbox').classes('p-0'):
                    self._head('Inbox', 'Finished downloads, each with the model folder it should go to')
                    page.inbox_tab.build()
            views = self._views()
            missing = 'missing models, ' if 'missing' in views else ''
            for view, tab in views.items():
                with ui.tab_panel(view).classes('p-0'):
                    self._head('Clean up', 'Checked copies of your chosen models on another drive' if view == 'backup'
                               else f'Copies of the same file, files with problems, {missing}and training runs '
                                    'with saved files to clear')
                    self._build_view_tabs(view)
                    tab.build()
            with ui.tab_panel('space').classes('p-0'):
                self._head('Space', 'Where the disk space goes')
                page.space_tab.build()
            with ui.tab_panel('holding').classes('p-0'):
                self._head('Holding', 'Deleted and moved-away files wait here before they are removed for good')
                page.holding_tab.build()
            with ui.tab_panel('settings').classes('p-0'):
                self._head('Settings', 'Folders, hashing, Civitai, deleted files and the look')
                self._build_settings()
        panels.on_value_change(lambda e: self._on_panel(e.value))

    def _views(self) -> dict[str, Any]:
        """The Clean up views this Library has, in the order of their tabs."""
        page = self.page
        tabs = {'duplicates': page.duplicates_tab, 'problems': page.problems_tab, 'missing': page.missing_tab,
                'runs': page.runs_tab, 'backup': page.backup_tab}
        return {view: tabs[view] for view in CLEAN_UP if tabs[view] is not None}

    def _library_actions(self) -> None:
        page = self.page
        page._rescan_btn = ui.button('Rescan', on_click=page._on_rescan).props('unelevated no-caps color=primary')
        page._hash_btn = ui.button('Hash all', on_click=page._on_hash_toggle, color=None).props('outline no-caps')
        lib_tab = page.library_tab
        with ui.button(color=None).props('flat aria-label="More actions"').classes('rz-icon-btn') as more:
            ui.html(svg('ellipsis'), sanitize=False)
            ui.tooltip('More')
            with ui.menu():
                if callable(getattr(self.library, 'check_workflow', None)):
                    ui.menu_item('Check a workflow', on_click=lambda: lib_tab._open_check())
                ui.menu_item('Export CSV', on_click=lambda: lib_tab._export_csv())
        page._more_btn = more

    def _build_view_tabs(self, current: str) -> None:
        page = self.page
        names = {'duplicates': 'Duplicates', 'problems': 'Problems', 'missing': 'Missing', 'runs': 'Runs',
                 'backup': 'Backup'}
        with ui.element('div').classes('rz-view-tabs').props('role=tablist aria-label="Clean up"'):
            for view in self._views():
                on = view == current
                with ui.element('button').classes('rz-view-tab' + (' rz-current' if on else '')) \
                        .props(f'type=button role=tab aria-selected={"true" if on else "false"}') as b:
                    ui.label(names[view])
                    count = ui.label('').classes('rz-count' + (' rz-danger' if view == 'problems' else ''))
                    count.set_visibility(False)
                b.on('click', lambda _=None, v=view: page._switch_tab(v))
                self._view_tabs.append((view, b, count))

    def _build_settings(self) -> None:
        page = self.page
        with ui.element('div').classes('rz-set-tiles'):
            for title, icon in SETTINGS_SECTIONS:
                if title == 'Downloads inbox' and not page._has_inbox():
                    continue
                with ui.element('button').classes('rz-set-tile').props('type=button') as tile:
                    ui.html(svg(icon, 24), sanitize=False)
                    ui.label(title)
                tile.on('click', lambda _=None, t=title: self._scroll_to_section(t))
        page.settings_tab.appearance_extra = self._appearance_extra
        with ui.element('div').classes('rz-settings w-full'):
            page.settings_tab.build()

    @staticmethod
    def _scroll_to_section(title: str) -> None:
        safe = title.replace('\\', '\\\\').replace("'", "\\'")
        ui.run_javascript(
            "for (const t of document.querySelectorAll('.rz-settings .rz-title')) {"
            f" if (t.textContent.trim() === '{safe}') {{"
            " const card = t.closest('.q-card') || t; card.scrollIntoView({behavior: 'smooth', block: 'start'});"
            " break; } }")

    def _appearance_extra(self) -> None:
        """Settings, Appearance in the new look: the page size and the way back to the old look."""
        ui.label('Page size').classes('text-base font-semibold mt-2')
        ui.label('Makes everything on the page larger or smaller. Kept for this browser.').classes('text-sm rulz-muted')
        with ui.element('div').classes('rz-zoom-row'):
            self._zoom_slider = ui.slider(min=style.ZOOM_MIN, max=style.ZOOM_MAX, step=style.ZOOM_STEP,
                                          value=style.ZOOM_DEFAULT) \
                .props('label markers snap aria-label="Page size"')
            self._zoom_label = ui.label(f'{style.ZOOM_DEFAULT}%').classes('rz-zoom-value')
            self._zoom_slider.on('change', lambda e: self._set_zoom(e.args))
            ui.button('Reset', on_click=lambda: self._set_zoom(style.ZOOM_DEFAULT), color=None) \
                .props('outline dense no-caps')
        ui.timer(0.3, self._load_zoom, once=True)
        ui.label('The look').classes('text-base font-semibold mt-2')
        ui.label('This is the new look, a preview. You can go back at any time; nothing else changes.') \
            .classes('text-sm rulz-muted')
        ui.button('Back to the old UI', on_click=lambda: self.page._switch_look(False), color=None) \
            .props('outline no-caps').classes('self-start rz-old-ui-btn')

    async def _load_zoom(self) -> None:
        try:
            size = await ui.run_javascript('window.rzGetZoom ? window.rzGetZoom() : null', timeout=3.0)
        except Exception:
            return  # no browser (tests) or it went away: the slider stays at 90%
        self._show_zoom(size)

    def _show_zoom(self, size: Any) -> None:
        try:
            size = int(size)
        except (TypeError, ValueError):
            return
        if self._zoom_slider is not None:
            self._zoom_slider.set_value(size)
        if self._zoom_label is not None:
            self._zoom_label.set_text(f'{size}%')

    def _set_zoom(self, size: Any) -> None:
        try:
            size = int(size)
        except (TypeError, ValueError):
            return
        size = max(style.ZOOM_MIN, min(style.ZOOM_MAX, round(size / style.ZOOM_STEP) * style.ZOOM_STEP))
        self._show_zoom(size)
        ui.run_javascript(f'window.rzSetZoom && window.rzSetZoom({size})')

    # ------------------------------------------------------------------ Help

    def _build_help(self) -> None:
        with ui.element('aside').classes('rz-help').props('role=dialog aria-label="Help"') as panel:
            with ui.row().classes('w-full items-center justify-between no-wrap'):
                ui.html('<h2>Help</h2>', sanitize=False)
                self._help_close = self._icon_button('x', 'Close help', self.close_help, 'rz-icon-btn')
            for title, lines in HELP:
                ui.html(f'<h3>{title}</h3>', sanitize=False)
                ui.html('<ul>' + ''.join(f'<li>{line}</li>' for line in lines) + '</ul>', sanitize=False)
        panel.set_visibility(False)
        self._help = panel

    def toggle_help(self) -> None:
        if self._help is None:
            return
        if self._help.visible:
            self.close_help()
            return
        self._help.client.run_javascript('window.rzHelpFrom = document.activeElement')
        self._help.set_visibility(True)
        focus_element(self._help_close)

    def close_help(self) -> None:
        """The focus goes back to the button that opened the panel (the rail's or the top bar's)."""
        if self._help is None or not self._help.visible:
            return
        self._help.set_visibility(False)
        self._help.client.run_javascript('window.rzHelpFrom && window.rzHelpFrom.focus()')

    def _on_key(self, e: Any) -> None:
        if getattr(e.action, 'keydown', False) and getattr(e.key, 'escape', False):
            self.close_help()

    # ------------------------------------------------------------------ state

    def go(self, place: str) -> None:
        """A place in the rail was pressed."""
        if place == 'cleanup':
            view = self._cleanup_view
            if view not in self._views():
                view = 'duplicates'
            self.page._switch_tab(view)
        else:
            self.page._switch_tab(place)

    def _on_panel(self, value: str | None) -> None:
        self.page._on_tab_change(value)
        self.set_current(value or 'library')
        ui.run_javascript('window.scrollTo(0, 0)')  # another page starts at its top

    def set_current(self, value: str) -> None:
        if value in CLEAN_UP:
            self._cleanup_view = value
        place = 'cleanup' if value in CLEAN_UP else value
        for name, row in self._places.items():
            if name == place:
                row.classes(add='rz-current')
                row.props('aria-current=page')
            else:
                row.classes(remove='rz-current')
                row.props(remove='aria-current')
        for b in self._settings_buttons:
            if value == 'settings':
                b.classes(add='rz-current')
            else:
                b.classes(remove='rz-current')

    def set_counts(self, duplicates: int, problems: int) -> None:
        """The counts on the Clean up views (the rail's Clean up place shows the problems)."""
        self._counts = {'duplicates': duplicates, 'problems': problems}
        for view, _b, label in self._view_tabs:
            n = self._counts.get(view, 0)
            label.set_text(str(n) if n else '')
            label.set_visibility(n > 0)

    def _inbox_on(self) -> bool:
        try:
            return bool(getattr(self.library.settings(), 'inbox_path', '') or '')
        except Exception:
            return False

    def tick(self) -> None:
        """From the page's 1-second poll: the Inbox place shows only while the Downloads inbox is on."""
        if self._inbox_place is not None:
            on = self._inbox_on() or self.page.tabs.value == 'inbox'
            if on != self._inbox_place.visible:
                self._inbox_place.set_visibility(on)

    async def refresh_meters(self) -> None:
        """One meter per disk that holds a turned-on folder: free space in words, the bar filled with what is used.
        WSL's entry also says the free space of the Windows drive holding its disk file, when that is known."""
        get = getattr(self.library, 'disk_space', None)
        if self._meters is None:
            return
        if not callable(get):
            self._meters.set_visibility(False)
            return
        try:
            disks = await run.io_bound(get)
        except Exception:
            log.debug('reading free space failed', exc_info=True)
            disks = []
        sig = [(d.get('label'), d.get('free') // 2**30, d.get('total'), d.get('host_label'),
                None if d.get('host_free') is None else d['host_free'] // 2**30) for d in disks or []]
        if sig == self._meters_sig:
            return
        self._meters_sig = sig
        self._meters.clear()
        with self._meters:
            for d in disks or []:
                total = int(d.get('total') or 0)
                free = int(d.get('free') or 0)
                if total <= 0:
                    continue
                used = max(0.0, min(1.0, 1 - free / total))
                host, host_low = '', False
                if d.get('host_free') is not None and d.get('host_total'):
                    host_low = d['host_free'] / d['host_total'] < LOW_FREE
                    host = f'{d.get("host_label")} {fmt_size(d["host_free"])} free' + (', low' if host_low else '')
                low = free / total < LOW_FREE or host_low
                with ui.element('div').props(
                        f'role=meter aria-valuemin=0 aria-valuemax=100 aria-valuenow={round(used * 100)} '
                        f'aria-label="{d.get("label")}: {fmt_size(free)} free of {fmt_size(total)}'
                        f'{". " + host if host else ""}"'):
                    with ui.element('div').classes('rz-meter-row'):
                        ui.label(str(d.get('label') or '')).classes('rz-meter-name')
                        ui.label(f'{fmt_size(free)} free').classes('rz-meter-free')
                    if host:
                        with ui.element('div').classes('rz-meter-row').style('justify-content: flex-end'):
                            ui.label(host).classes('rz-meter-free')
                    with ui.element('div').classes('rz-meter-bar' + (' rz-low' if low else '')):
                        ui.element('div').style(f'width: {used * 100:.1f}%')
        self._meters.set_visibility(bool(disks))
