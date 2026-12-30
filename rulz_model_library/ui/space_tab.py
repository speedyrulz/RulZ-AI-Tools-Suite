"""Space tab: where the disk space goes. Totals, sizes by source, kind and base model, the biggest files, the space
duplicates waste and what Empty all would free. Nothing on this tab changes a file."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import background_tasks, run, ui

from .common import fmt_size, in_slot, kind_label, notify_error

COUNT = 'text-xs rulz-muted tabular-nums text-right'
LOW_FREE = 0.10  # the Windows drive with less than this part free is shown as low (as the new look's meters)


def share(part: int | float | None, whole: int | float | None) -> float:
    """part as a fraction of whole, 0.0 to 1.0 (0 when whole is 0)."""
    try:
        return min(max(float(part or 0) / float(whole), 0.0), 1.0) if whole else 0.0
    except (TypeError, ValueError):
        return 0.0


def percent_text(frac: float) -> str:
    """'12%', '0.4%' for a tiny share, '0%' for none."""
    if frac <= 0:
        return '0%'
    pct = frac * 100
    return f'{pct:.0f}%' if pct >= 1 else '<1%'


def base_label(base: str | None) -> str:
    return base if base else 'Unknown'


class SpaceTab:
    """The Space overview. `on_inspect(key)` opens a file in the Library detail panel; `on_goto(tab)` switches tab."""

    def __init__(self, library: Any, on_inspect: Callable[[str], None] | None = None,
                 on_goto: Callable[[str], None] | None = None) -> None:
        self.library = library
        self.on_inspect = on_inspect
        self.on_goto = on_goto
        self.data: dict[str, Any] | None = None
        self._summary: Any = None
        self._box: Any = None
        self._token = 0
        self._reading = False
        self._again: bool | None = None  # asked again during a read (True: with force)
        self._drawn_version: Any = None  # the Library's view version the drawn data was read at

    def build(self) -> None:
        with ui.column().classes('w-full gap-3'):
            with ui.row().classes('w-full items-start gap-2 rz-banner info no-wrap'):
                ui.icon('info')
                ui.label('Each real file is counted once. A link to another listed file adds nothing, and hard '
                         'links count as copies. Only the folders that are turned on are counted. Nothing on this '
                         'tab changes a file.').classes('text-sm')
            self._summary = ui.label('').classes('text-xs rulz-muted')
            self._box = ui.column().classes('w-full gap-3')
            with self._box:
                ui.label('Loading...').classes('text-sm rulz-muted')

    def _version(self) -> Any:
        get = getattr(self.library, 'view_version', None)
        try:
            return get() if callable(get) else None
        except Exception:
            return None

    def refresh(self, force: bool = False) -> None:
        """Read the numbers off the UI loop (space() lists the holding folders, which can run the WSL agent), then
        redraw. Without force it only reads again when the Library's view version changed since the last draw."""
        if self._box is None or not callable(getattr(self.library, 'space', None)):
            return
        version = self._version()
        if not force and self.data is not None and version is not None and version == self._drawn_version:
            return
        if self._reading:  # one read at a time: it can list the holding folders through WSL
            self._again = bool(self._again) or force
            return
        self._reading = True
        background_tasks.create(self._read(version), name='space-refresh')

    async def _read(self, version: Any) -> None:
        try:
            while True:
                self._again = None
                await self.refresh_async(version)
                if self._again is None:
                    return
                version = self._version()
                if not self._again and version is not None and version == self._drawn_version:
                    return
        finally:
            self._reading = False

    async def refresh_async(self, version: Any = None) -> None:
        self._token += 1
        token = self._token
        try:
            data = await run.io_bound(self.library.space)
        except ValueError as exc:
            with in_slot(self._box):
                notify_error(str(exc))
            return
        except Exception as exc:
            with in_slot(self._box):
                notify_error(f'Could not work out the space: {exc}')
            return
        if token != self._token:
            return  # a newer read is on its way
        self._drawn_version = version
        if data == self.data:
            return
        self.data = data
        self.render()

    def _goto(self, tab: str) -> None:
        if self.on_goto is not None:
            self.on_goto(tab)

    def render(self) -> None:
        if self._box is None or self.data is None:
            return
        d = self.data
        total = d.get('total') or {'files': 0, 'bytes': 0}
        if self._summary is not None:
            n = int(total.get('files') or 0)
            self._summary.set_text(f"{n:,} file{'' if n == 1 else 's'} · {fmt_size(total.get('bytes') or 0)} in total")
        self._box.clear()
        with self._box:
            if d.get('wsl_disk'):
                self._wsl_disk_card(d['wsl_disk'])
            if not int(total.get('files') or 0):
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2'):
                    ui.icon('pie_chart', size='lg').classes('rulz-muted')
                    ui.label('No files are listed yet.').classes('rz-title')
                    ui.label('Rescan to list your model files. The space they take shows here.') \
                        .classes('text-xs rulz-muted')
                self._holding_card(d.get('holding') or {})
                return
            whole = int(total.get('bytes') or 0)
            self._list_card('By source', 'folder', d.get('by_source') or [], whole,
                            lambda e: e.get('label') or '', lambda e: 'WSL' if e.get('side') == 'wsl' else 'Windows')
            self._list_card('By kind', 'category', d.get('by_kind') or [], whole, lambda e: kind_label(e.get('kind') or ''))
            self._list_card('By base model', 'hub', d.get('by_base') or [], whole,
                            lambda e: base_label(e.get('base_model')))
            self._biggest_card(d.get('biggest') or [])
            self._duplicates_card(d.get('duplicates') or {})
            self._holding_card(d.get('holding') or {})

    @staticmethod
    def _title(icon: str, text: str) -> None:
        with ui.row().classes('items-center gap-2'):
            ui.icon(icon).classes('rz-sec-icon')
            ui.label(text).classes('rz-title')

    def _wsl_disk_card(self, disk: dict[str, Any]) -> None:
        drive = disk.get('host_label') or 'the Windows drive'
        free = fmt_size(disk.get('host_free') or 0)
        total = disk.get('host_total') or 0
        with ui.card().classes('w-full rulz-card p-4 gap-2'):
            self._title('storage', 'WSL disk')
            if total and share(disk.get('host_free'), total) < LOW_FREE:
                with ui.row().classes('items-center gap-2 no-wrap rz-warn wsl-low'):
                    ui.icon('warning')
                    ui.label(f'Low space on {drive} (less than 10% free)').classes('text-sm min-w-0')
            for name, value in (
                    (f'Disk file size on {drive}', fmt_size(disk.get('vhdx_bytes') or 0)),
                    ('Used inside WSL', fmt_size(disk.get('used') or 0)),
                    (f'Free on {drive}', free),
                    ('Still held by Windows for files deleted inside WSL (estimate)',
                     f"about {fmt_size(disk.get('held_back') or 0)}")):
                with ui.row().classes('w-full items-center justify-between gap-2 no-wrap rz-file-row py-1'):
                    ui.label(name).classes('text-sm min-w-0 flex-1')
                    ui.label(value).classes('text-sm tabular-nums text-right')
            ui.label(f"WSL reports {fmt_size(disk.get('free_inside') or 0)} free, but new data in WSL also needs room "
                     f'on {drive}, which has {free} free.').classes('text-sm')
            ui.label('Deleting files or emptying Holding inside WSL does not make the disk file smaller.') \
                .classes('text-xs rulz-muted')

    def _list_card(self, title: str, icon: str, items: list[dict[str, Any]], whole: int,
                   name_of: Callable[[dict[str, Any]], str], badge_of: Callable[[dict[str, Any]], str] | None = None) -> None:
        with ui.card().classes('w-full rulz-card p-4 gap-2'):
            self._title(icon, title)
            for e in items:
                frac = share(e.get('bytes'), whole)
                with ui.row().classes('w-full items-center gap-3'):  # wraps in a narrow window
                    with ui.row().classes('items-center gap-2 w-[240px] max-w-full min-w-0 no-wrap'):
                        ui.label(name_of(e)).classes('text-sm font-medium truncate')
                        if badge_of is not None:
                            ui.label(badge_of(e)).classes('rz-badge rz-muted')
                    bar = ui.linear_progress(value=frac, show_value=False).props('rounded size=8px') \
                        .classes('flex-1 min-w-[100px]')
                    bar.props['aria-label'] = f"{name_of(e)}: {fmt_size(e.get('bytes') or 0)}"
                    n = int(e.get('files') or 0)
                    ui.label(f"{n:,} file{'' if n == 1 else 's'}").classes(COUNT + ' w-[90px]')
                    ui.label(fmt_size(e.get('bytes') or 0)).classes(COUNT + ' w-[84px]')
                    ui.label(percent_text(frac)).classes(COUNT + ' w-[44px]')

    def _biggest_card(self, items: list[dict[str, Any]]) -> None:
        with ui.card().classes('w-full rulz-card p-4 gap-2'):
            self._title('sort', f'The {len(items)} biggest file{"" if len(items) == 1 else "s"}')
            ui.label('Click a file to open it in the Library.').classes('text-xs rulz-muted')
            for e in items:
                key = e.get('key') or ''
                with ui.row().classes('w-full items-center justify-between gap-2 no-wrap rz-file-row py-1'):
                    with ui.column().classes('gap-0 min-w-0 flex-1'):
                        with ui.row().classes('w-full min-w-0 items-center gap-2 no-wrap'):
                            link = ui.label(e.get('name') or '') \
                                .classes('min-w-0 text-sm font-medium rz-link cursor-pointer truncate')
                            link.props('role=link tabindex=0')
                            for event in ('click', 'keydown.enter'):
                                link.on(event, lambda _=None, k=key: self.on_inspect(k) if self.on_inspect else None)
                            ui.label(kind_label(e.get('kind') or '')).classes('rz-badge rz-muted')
                        ui.label(e.get('path') or '').classes('w-full text-xs rulz-mono rulz-muted truncate')
                    ui.label(fmt_size(e.get('size') or 0)).classes(COUNT + ' w-[84px]')

    def _duplicates_card(self, dup: dict[str, Any]) -> None:
        with ui.card().classes('w-full rulz-card p-4 gap-2'):
            self._title('content_copy', 'Duplicates')
            groups = int(dup.get('groups') or 0)
            kept = int(dup.get('kept') or 0)
            if not groups and not kept:
                ui.label('No duplicate files found. Hash all compares files by SHA-256 across all folders.') \
                    .classes('text-xs rulz-muted')
                return
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                ui.label(f"{groups:,} duplicate group{' wastes' if groups == 1 else 's waste'} "
                         f"{fmt_size(dup.get('bytes') or 0)}" if groups else 'No extra copies to sort out.') \
                    .classes('text-sm')
                ui.button('Open the Duplicates tab', icon='content_copy', on_click=lambda _=None: self._goto('duplicates'),
                          color=None).props('flat dense no-caps size=sm')
            if kept:
                ui.label(f"{kept:,} group{' you keep on purpose is' if kept == 1 else 's you keep on purpose are'} "
                         'not counted here. The files are still in the total.').classes('text-xs rulz-muted kept-note')
            for g in dup.get('top') or []:
                with ui.row().classes('w-full items-center justify-between gap-2 no-wrap rz-file-row py-1'):
                    ui.label(g.get('name') or '').classes('text-sm truncate min-w-0 flex-1')
                    ui.label(f"{int(g.get('count') or 0):,} copies").classes(COUNT + ' w-[90px]')
                    ui.label(f"{fmt_size(g.get('wasted') or 0)} extra").classes(COUNT + ' w-[110px]')

    def _holding_card(self, holding: dict[str, Any]) -> None:
        with ui.card().classes('w-full rulz-card p-4 gap-2'):
            self._title('inventory', 'Holding')
            entries = int(holding.get('entries') or 0)
            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                if entries:
                    ui.label(f"{entries:,} held entr{'y' if entries == 1 else 'ies'}: Empty all would free "
                             f"{fmt_size(holding.get('bytes') or 0)}").classes('text-sm')
                elif not holding.get('unread'):
                    ui.label('Nothing in the holding folder would be freed.').classes('text-sm rulz-muted')
                for text in holding.get('unread') or []:
                    ui.label(f'Some holding folders could not be read, so they are not counted. {text}.') \
                        .classes('text-sm rz-warn')
                unchecked = int(holding.get('not_checked') or 0)
                if unchecked:  # 0.9.0 round 4: left out of Empty all, never emptied automatically
                    ui.label(f"{unchecked:,} not checked ({fmt_size(holding.get('not_checked_bytes') or 0)}): their "
                             'kept copy was never confirmed, so Empty all leaves them out') \
                        .classes('text-sm rz-warn not-checked')
                repaired = int(holding.get('repairs') or 0)
                if repaired:  # 0.17.0: kept until the user empties them
                    size = fmt_size(holding.get('repairs_bytes') or 0)
                    ui.label(f"{repaired:,} left out of Empty all ({size}): the damaged file"
                             f"{' of a repair' if repaired == 1 else 's of repairs'}, kept until you empty "
                             f"{'it' if repaired == 1 else 'them'} yourself") \
                        .classes('text-sm rulz-muted repairs-kept')
                ui.button('Open the Holding tab', icon='inventory', on_click=lambda _=None: self._goto('holding'),
                          color=None).props('flat dense no-caps size=sm')
