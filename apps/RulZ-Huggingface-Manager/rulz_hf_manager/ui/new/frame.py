"""The new look's frame (1.14.0 preview): the left rail with My Hub and vast.ai, the pinned repos, the Activity card,
the download folder's free space, Open and the foot; Activity as a side panel; a page header for every page. The pages
build their own content as in the old look, so every action behaves the same in both looks.
"""

from __future__ import annotations

import html
import logging
import time
from typing import Any, Callable

from nicegui import run, ui

from ... import config, hub
from ...jobs import manager
from ...platform_utils import disk_room
from ..theme import STATIC, STATIC_URL, PageLook
from . import style
from .icons import svg

log = logging.getLogger('rulz_hf_manager')

METER_SECONDS = 60.0  # how often the download folder's free space is read
LOW_FREE = 0.10  # under this part free, the meter turns red
PINNED_RECENT = 5  # recent repos shown under the favourites
PINNED_MAX = 12  # favourites shown in the rail at most (My Hub shows them all)
TICK_SECONDS = 0.7

PLACES = (  # (key, name, icon, address)
    ('hub', 'My Hub', 'layout-dashboard', '/'),
    ('vast', 'vast.ai', 'server', '/vast'),
)


def download_space() -> tuple[int, int] | None:
    """(free, total) bytes on the drive of the download folder (or of its nearest folder that exists)."""
    room = disk_room(config.get().effective_download_dir())
    return None if room is None else (room.free, room.total)


def pinned_items(settings: config.Settings) -> list[tuple[str, dict]]:
    """The rail's pinned repos: ('fav', item) for the favourites, then ('recent', item) for up to five others."""
    out: list[tuple[str, dict]] = []
    for it in settings.favorites[:PINNED_MAX]:
        if it.get('kind') in hub.KIND_ICON and it.get('id'):
            out.append(('fav', it))
    recent = [r for r in settings.recent if r not in settings.favorites and r.get('kind') in hub.KIND_ICON
              and r.get('id')]
    out += [('recent', it) for it in recent[:PINNED_RECENT]]
    return out


class NewFrame:
    """Builds the new look around one page and keeps the rail up to date while the page is open."""

    def __init__(self, look: PageLook, active: str = '', repo: tuple[str, str] | None = None) -> None:
        self.look = look
        self.active = active  # 'hub', 'browse', 'vast' or 'settings'
        self.repo = repo  # (kind, id) of the repo whose page this is
        self.content: Any = None
        self._pins: Any = None
        self._pins_sig: Any = None
        self._run_card: Any = None
        self._run_title: Any = None
        self._run_sub: Any = None
        self._run_bar: Any = None
        self._rings: list[Any] = []
        self._panel: Any = None
        self._close_btn: Any = None
        self._jobs_view: Any = None
        self._job_refs: dict = {}
        self._state: dict = {'version': -1, 'shown': -1, 'shape': None}
        self._meter: Any = None
        self._meter_sig: Any = None
        self._open_box: Any = None
        self._account: Any = None
        self._zoom_slider: Any = None
        self._zoom_label: Any = None

    # ------------------------------------------------------------------ build

    def build(self) -> Any:
        """Draw the frame; returns the column the page puts its content in."""
        ui.add_css(style.css())
        ui.add_head_html(style.head_html())
        ui.query('body').classes('rz-new')
        ui.html('<a class="rz-skip" href="#rz-main">Skip to the page</a>', sanitize=False)
        self._build_rail()
        self._build_topbar()
        self._build_activity_panel()
        with ui.element('main').classes('rz-main').props('id=rz-main tabindex=-1'):
            self.content = ui.element('div').classes('rz-content')
        # Esc must work while a button has focus too (the Activity card that opened the panel is one)
        ui.keyboard(on_key=self._on_key, ignore=['input', 'select', 'textarea'])
        ui.timer(TICK_SECONDS, self.tick)
        ui.timer(0.01, self._load_identity, once=True)
        ui.timer(0.3, self.refresh_meter, once=True)
        ui.timer(METER_SECONDS, self.refresh_meter, immediate=False)  # the line above did the first one
        return self.content

    def _mark(self) -> None:
        if (STATIC / 'icon.png').is_file():
            ui.element('img').props(f'src="{STATIC_URL}/icon.png" alt=""').classes('rz-mark')
        else:
            ui.label('R').classes('rz-mark').props('aria-hidden=true')

    def _icon_button(self, icon: str, label: str, on_click: Callable[..., Any], classes: str = '') -> Any:
        with ui.button(on_click=on_click, color=None).props(f'flat aria-label="{label}"').classes(classes) as b:
            ui.html(svg(icon), sanitize=False)
            ui.tooltip(label)
        return b

    def _theme_button(self) -> Any:
        with ui.button(on_click=self.look.toggle, color=None) \
                .props('flat aria-label="Switch between dark and light theme"') as b:
            ui.html(f'<span class="rz-dark-only">{svg("sun")}</span>', sanitize=False)
            ui.html(f'<span class="rz-light-only">{svg("moon")}</span>', sanitize=False)
            ui.tooltip('Switch between dark and light theme')
        return b

    def _settings_button(self) -> Any:
        b = self._icon_button('settings', 'Settings', lambda: ui.navigate.to('/settings'))
        if self.active == 'settings':
            b.classes('rz-current').props('aria-current=page')
        return b

    def _ring(self) -> Any:
        with ui.element('div').classes('rz-run-ring') as box:
            ring = ui.circular_progress(value=0, show_value=False, size='40px', color='primary') \
                .props('aria-label="Activity"')
            tip = ui.tooltip('').classes('rz-rail-tip')
        box.on('click', lambda _=None: self.open_activity())
        box.set_visibility(False)
        self._rings.append((box, ring, tip))
        return box

    def _build_topbar(self) -> None:
        """Under 700px wide: the mark, the name and the foot's buttons in a 48px bar (the places go to the bottom)."""
        with ui.element('header').classes('rz-topbar'):
            self._mark()
            ui.label('Huggingface Manager').classes('rz-app')
            self._ring()
            self._icon_button('search', 'Open a repo or URL', self._open_search)
            self._theme_button()
            self._settings_button()

    def _build_rail(self) -> None:
        with ui.element('nav').classes('rz-rail').props('aria-label="Places"'):
            with ui.link(target='/').classes('rz-brand-row').style('text-decoration: none'):
                self._mark()
                with ui.element('div').classes('rz-brand-name rz-wide-only'):
                    ui.label('Huggingface Manager').classes('rz-app')
            current = 'hub' if self.active in ('hub', 'browse') else self.active
            with ui.element('div').classes('rz-places'):
                for key, name, icon, url in PLACES:
                    with ui.link(target=url).classes('rz-place').style('text-decoration: none') \
                            .props(f'aria-label="{name}"') as row:
                        ui.html(svg(icon, 24), sanitize=False)
                        ui.label(name).classes('rz-place-name rz-wide-only')
                        ui.tooltip(name).classes('rz-rail-tip').props('anchor="center right" self="center left"')
                    if key == current:
                        row.classes('rz-current').props('aria-current=page')
            self._pins = ui.element('div').classes('rz-pins rz-wide-only').props('aria-label="Pinned repos"')
            self.render_pins()
            ui.element('div').classes('rz-rail-fill')
            self._build_activity_card()
            self._meter = ui.element('div').classes('rz-meters rz-wide-only')
            self._meter.set_visibility(False)
            self._build_open_box()
            with ui.element('div').classes('rz-foot'):
                self._icon_button('search', 'Open a repo or URL (Ctrl+K)', self._open_search, 'rz-search-btn')
                self._account = ui.element('div').classes('contents')
                self._theme_button()
                self._settings_button()

    # ------------------------------------------------------------------ pinned repos

    def render_pins(self) -> None:
        settings = config.get()
        items = pinned_items(settings)
        self._pins_sig = [(k, it.get('kind'), it.get('id')) for k, it in items]
        self._pins.clear()
        with self._pins:
            if not items:
                return
            ui.label('Pinned').classes('rz-rail-label')
            for which, it in items:
                kind, repo_id = it['kind'], it['id']
                with ui.link(target=_browse(kind, repo_id)).classes('rz-pin' + (' rz-fav' if which == 'fav' else '')) \
                        .style('text-decoration: none') \
                        .props(f'aria-label="{html.escape(repo_id, quote=True)}"') as row:
                    ui.html(svg('star' if which == 'fav' else 'history', 16), sanitize=False)
                    ui.label(repo_id.split('/')[-1]).classes('rz-pin-name')
                    ui.tooltip(f'{hub.KIND_LABEL[kind]}: {repo_id}' + ('' if which == 'fav' else ' (recent)'))
                if self.repo == (kind, repo_id):
                    row.classes('rz-current').props('aria-current=page')

    # ------------------------------------------------------------------ Activity

    def _build_activity_card(self) -> None:
        """What runs now, in sight on every page. A click opens the Activity panel. Left out while nothing runs and
        nothing waits for a Retry."""
        with ui.element('button').classes('rz-run-card rz-wide-only') \
                .props('type=button role=status aria-live=polite aria-label="Activity"') as card:
            self._run_title = ui.label('').classes('rz-run-title')
            self._run_bar = ui.linear_progress(value=0.0, show_value=False).props('rounded size=6px')
            self._run_bar.props['aria-label'] = 'Progress of the running job'
            self._run_sub = ui.label('').classes('rz-run-sub')
        card.on('click', lambda _=None: self.open_activity())
        card.set_visibility(False)
        self._run_card = card
        self._ring()

    def _build_activity_panel(self) -> None:
        from ..common import _job_list  # the old look's drawer list, unchanged
        with ui.element('aside').classes('rz-side').props('role=dialog aria-label="Activity"') as panel:
            with ui.row().classes('w-full items-center no-wrap gap-2'):
                ui.html('<h2>Activity</h2>', sanitize=False)
                ui.space()
                ui.button('Clear finished', on_click=manager.clear_finished, color=None) \
                    .props('flat dense no-caps').classes('rz-icon-btn')
                self._close_btn = self._icon_button('x', 'Close Activity', self.close_activity, 'rz-icon-btn')
            ui.label('Uploads, downloads, moves and copies. They keep running when you change pages.') \
                .classes('text-sm rulz-muted')
            with ui.column().classes('w-full gap-3 mt-2'):
                # empty until the panel is first opened, as in the old look's drawer
                self._jobs_view = ui.refreshable(
                    lambda refs: _job_list(refs) if self._state['shape'] is not None else None)
                self._jobs_view(self._job_refs)
        panel.set_visibility(False)
        self._panel = panel

    def open_activity(self) -> None:
        if self._panel is not None:
            self._state['shown'] = -1  # catch up at once
            self._panel.set_visibility(True)
            self.tick()
            if self._close_btn is not None:  # the keyboard goes to the panel
                ui.run_javascript(f'getHtmlElement({self._close_btn.id})?.focus()')

    def close_activity(self) -> None:
        if self._panel is not None:
            self._panel.set_visibility(False)

    def _on_key(self, e: Any) -> None:
        if getattr(e.action, 'keydown', False) and getattr(e.key, 'escape', False):
            if self._panel is not None and self._panel.visible:
                self._panel.client.rz_esc_used = time.monotonic()  # what lies under the panel leaves this one alone
            self.close_activity()

    def tick(self) -> None:
        """Every 0.7 s: the Activity card, the panel's list while it is open, and the pinned repos."""
        from ..common import _jobs_shape, _update_job_cards, mention_interrupted
        version = manager.version
        mention_interrupted()
        if version != self._state['version']:
            self._state['version'] = version
            self._show_running()
        if self._panel is not None and self._panel.visible and (self._state['shown'] != version or manager.active_count):
            self._state['shown'] = version
            shape = _jobs_shape()
            if shape != self._state['shape']:
                self._state['shape'] = shape
                self._jobs_view.refresh()
            else:
                _update_job_cards(self._job_refs)
        if self._pins is not None:
            sig = [(k, it.get('kind'), it.get('id')) for k, it in pinned_items(config.get())]
            if sig != self._pins_sig:
                self.render_pins()

    def _show_running(self) -> None:
        from ..common import _waiting_file
        active = [j for j in manager.jobs if j.active]
        # What can be tried again keeps the way to the panel open, and so does a file to save. The rest that failed does
        # so until it was seen there, and a job with a list of results too: the tab that started it may be closed.
        left = [] if active else [j for j in manager.jobs if j.can_retry or _waiting_file(j) or (
            (j.status in ('error', 'interrupted') or j.report is not None) and not j.seen)]
        ended_badly = [j for j in left if j.status != 'done']
        cancelled = all(j.status == 'cancelled' for j in ended_badly)  # the user's own doing: nothing to warn of
        on = bool(active or left)
        if self._run_card is not None and self._run_card.visible != on:
            self._run_card.set_visibility(on)
        for box, _ring, _tip in self._rings:
            if box.visible != on:
                box.set_visibility(on)
        if not on:
            return
        self._run_bar.set_visibility(not left)
        for _box, ring, _tip in self._rings:
            ring.props(f'color={"primary" if not left else "grey" if cancelled else "warning"}')
        if left:
            n = len(ended_badly or left)
            if not ended_badly:
                title = '1 job finished' if n == 1 else f'{n} jobs finished'
            elif cancelled:
                title = '1 job cancelled' if n == 1 else f'{n} jobs cancelled'
            elif any(j.unsure for j in ended_badly):  # nobody knows whether those failed
                title = '1 job needs a look' if n == 1 else f'{n} jobs need a look'
            else:
                title = '1 job did not finish' if n == 1 else f'{n} jobs did not finish'
            self._run_title.set_text(title)
            self._run_sub.set_text('Open Activity')
            self._run_sub.set_visibility(True)
            for _box, ring, tip in self._rings:
                ring.set_value(1)
                tip.set_text(title)
            return
        newest = max(active, key=lambda j: j.id)
        title = newest.title if len(active) == 1 else f'{len(active)} running'
        sub = ' / '.join(x for x in (newest.message, newest.detail) if x)
        if len(active) > 1:
            sub = newest.title + (f': {sub}' if sub else '')
        elif newest.status == 'queued':
            sub = 'Waiting for its turn'
        elif newest.cancelling:
            sub = 'Cancelling...'
        self._run_title.set_text(title)
        self._run_sub.set_text(sub)
        self._run_sub.set_visibility(bool(sub))
        if newest.progress is None:
            self._run_bar.props('indeterminate')
        else:
            self._run_bar.props(remove='indeterminate')
            self._run_bar.set_value(newest.progress)
        for _box, ring, tip in self._rings:
            ring.set_value(newest.progress or 0)
            tip.set_text(title)

    # ------------------------------------------------------------------ the download folder's meter

    async def refresh_meter(self) -> None:
        if self._meter is None:
            return
        try:
            space = await run.io_bound(download_space)
        except Exception:  # noqa: BLE001
            log.debug('reading free space failed', exc_info=True)
            space = None
        sig = None if not space else (space[0] // 2**28, space[1])
        if sig == self._meter_sig:
            return
        self._meter_sig = sig
        self._meter.clear()
        if not space or space[1] <= 0:
            self._meter.set_visibility(False)
            return
        free, total = space
        used = max(0.0, min(1.0, 1 - free / total))
        low = free / total < LOW_FREE
        with self._meter:
            with ui.element('div').props(
                    f'role=meter aria-valuemin=0 aria-valuemax=100 aria-valuenow={round(used * 100)} '
                    f'aria-label="Download folder: {hub.human_size(free)} free of {hub.human_size(total)}"'):
                with ui.element('div').classes('rz-meter-row'):
                    ui.label('Download folder').classes('rz-meter-name')
                    ui.label(f'{hub.human_size(free)} free').classes('rz-meter-free')
                with ui.element('div').classes('rz-meter-bar' + (' rz-low' if low else '')):
                    ui.element('div').style(f'width: {used * 100:.1f}%')
                ui.tooltip(f'{config.get().effective_download_dir()}: {hub.human_size(free)} free of '
                           f'{hub.human_size(total)}')
        self._meter.set_visibility(True)

    # ------------------------------------------------------------------ Open

    def _build_open_box(self) -> None:
        from ..common import open_location
        with ui.element('div').classes('rz-rail-search rz-wide-only'):
            box = ui.input(placeholder='Open a repo') \
                .props('outlined clearable aria-label="Open a repo, a huggingface.co link or an hf:// path"') \
                .classes('w-full')
            with box.add_slot('prepend'):
                ui.html(svg('search'), sanitize=False)
            with box.add_slot('append'):
                ui.label('Ctrl K').classes('rz-kbd')
            box.tooltip('user/name, a huggingface.co link or an hf:// path, then Enter')
        box.on('keydown.enter', lambda _=None: open_location(box.value or ''))
        box.on('blur', lambda _=None: ui.query('body').classes(remove='rz-search-open'))
        self._open_box = box

    def _open_search(self) -> None:
        ui.query('body').classes(add='rz-search-open')
        if self._open_box is not None:
            self._open_box.run_method('focus')

    # ------------------------------------------------------------------ the account

    async def _load_identity(self) -> None:
        try:
            ident = await run.io_bound(hub.whoami)
        except Exception:  # noqa: BLE001
            ident = None
        self.show_account(ident)

    def show_account(self, ident: Any) -> None:
        from ..common import account_menu
        if self._account is None:
            return
        self._account.clear()
        with self._account:
            if not ident:
                with ui.button(on_click=lambda: ui.navigate.to('/settings')) \
                        .props('unelevated color=primary no-caps aria-label="Add your Hugging Face token"') \
                        .classes('rz-add-token'):
                    ui.html(svg('key-round'), sanitize=False)
                    ui.label('Add token').classes('rz-wide-only')
                    ui.tooltip('Add your Hugging Face token in Settings')
                return
            name = ident.name
            with ui.button(color=None).props(f'flat no-caps aria-label="Account: @{html.escape(name, quote=True)}"') \
                    .classes('rz-account'):
                if ident.avatar:
                    ui.element('img').props(f'src="{html.escape(ident.avatar, quote=True)}" alt=""').classes('rz-avatar')
                else:
                    ui.html(svg('circle-user', 24), sanitize=False)
                ui.label(f'@{name}').classes('rz-account-name rz-wide-only')
                account_menu(ident, small='text-sm')

    # ------------------------------------------------------------------ for the pages

    def head(self, title: str, sub: str = '') -> tuple[Any, Any, Any]:
        """A page header: the title, a line under it, and a box at the right for the page's actions. Returns
        (the line, the label in it, the actions box)."""
        return self.head_parts(title, sub)[1:]

    def head_parts(self, title: str, sub: str = '') -> tuple[Any, Any, Any, Any]:
        """``head`` with the header element itself first, for a page that moves it into place."""
        with ui.element('div').classes('rz-page-head') as head:
            with ui.element('div').classes('rz-head-left'):
                ui.html(f'<h1>{html.escape(title)}</h1>', sanitize=False)
                with ui.element('div').classes('rz-head-line') as line:
                    sub_label = ui.label(sub).classes('rz-page-sub')
                sub_label.set_visibility(bool(sub))
            actions = ui.element('div').classes('rz-head-actions')
        return head, line, sub_label, actions

    def view_tabs(self, tabs: list[tuple[str, str]], current: str, on_change: Callable[[str], Any],
                  label: str) -> dict[str, Any]:
        """The guide's view tabs: [(key, name)]. Returns {key: its count label} (hidden while empty)."""
        buttons: dict[str, Any] = {}
        counts: dict[str, Any] = {}

        def select(key: str) -> None:
            for k, b in buttons.items():
                on = k == key
                if on:
                    b.classes(add='rz-current')
                else:
                    b.classes(remove='rz-current')
                b.props(f'aria-selected={"true" if on else "false"}')
            on_change(key)

        with ui.element('div').classes('rz-view-tabs').props(f'role=tablist aria-label="{label}"'):
            for key, name in tabs:
                with ui.element('button').classes('rz-view-tab').props('type=button role=tab') as b:
                    ui.label(name)
                    count = ui.label('').classes('rz-count')
                    count.set_visibility(False)
                b.on('click', lambda _=None, k=key: select(k))
                buttons[key], counts[key] = b, count
        for k, b in buttons.items():
            on = k == current
            if on:
                b.classes(add='rz-current')
            b.props(f'aria-selected={"true" if on else "false"}')
        counts['_select'] = select
        return counts

    def appearance_extra(self, switch_look: Callable[[bool], Any]) -> None:
        """Settings, Appearance in the new look: the page size and the way back to the old look."""
        ui.label('Page size').classes('text-base font-semibold mt-2')
        ui.label('Makes everything on the page larger or smaller. Kept for this browser.').classes('text-sm rulz-muted')
        with ui.element('div').classes('rz-zoom-row'):
            self._zoom_slider = ui.slider(min=style.ZOOM_MIN, max=style.ZOOM_MAX, step=style.ZOOM_STEP,
                                          value=style.ZOOM_DEFAULT) \
                .props('label markers snap aria-label="Page size"')
            self._zoom_label = ui.label(f'{style.ZOOM_DEFAULT}%').classes('rz-zoom-value')
            self._zoom_slider.on('change', lambda e: self.set_zoom(e.args))
            ui.button('Reset', on_click=lambda: self.set_zoom(style.ZOOM_DEFAULT), color=None) \
                .props('outline dense no-caps')
        ui.timer(0.3, self._load_zoom, once=True)
        ui.label('The look').classes('text-base font-semibold mt-2')
        ui.label('This is the new look, a preview. You can go back at any time; nothing else changes.') \
            .classes('text-sm rulz-muted')
        ui.button('Back to the old UI', on_click=lambda: switch_look(False), color=None) \
            .props('outline no-caps').classes('self-start rz-old-ui-btn')

    async def _load_zoom(self) -> None:
        try:
            size = await ui.run_javascript('window.rzGetZoom ? window.rzGetZoom() : null', timeout=3.0)
        except Exception:  # noqa: BLE001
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

    def set_zoom(self, size: Any) -> None:
        try:
            size = int(size)
        except (TypeError, ValueError):
            return
        size = max(style.ZOOM_MIN, min(style.ZOOM_MAX, round(size / style.ZOOM_STEP) * style.ZOOM_STEP))
        self._show_zoom(size)
        ui.run_javascript(f'window.rzSetZoom && window.rzSetZoom({size})')


def _browse(kind: str, repo_id: str) -> str:
    from ..common import browse_url
    return browse_url(kind, repo_id)
