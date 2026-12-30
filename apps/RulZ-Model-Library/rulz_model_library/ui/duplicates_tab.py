"""Duplicates tab: identical files grouped by SHA-256, biggest waste first. A group the user keeps on purpose (0.20.0)
is listed apart, in a section that starts closed. Keeping or not keeping a group changes no file."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import run, ui

from .actions import BUSY_TEXT, ActionDialogs, action_block_reason
from .common import (LongList, Pages, copy_path, fmt_date, fmt_size, focus_element, in_slot, notify_error,
                     notify_ok, open_in_explorer)


class DuplicatesTab:
    """Shows duplicate model file groups by SHA-256."""

    def __init__(self, library: Any, on_inspect: Callable[[str], None] | None = None,
                 actions: ActionDialogs | None = None) -> None:
        self.library = library
        self.on_inspect = on_inspect
        self.actions = actions or ActionDialogs(library)
        self._list = LongList(library)
        self.busy = False
        self._summary: Any = None
        self._keep_btn: Any = None
        self._list_box: Any = None
        self.lazy = False  # True (the page): nothing is drawn before the tab is opened, which refreshes it
        self._del_btns: list[tuple[Any, Any]] = []  # the drawn buttons only `busy` turns off, with their tooltip
        self._keep_buttons: list[tuple[str, bool, Any]] = []  # (sha256, kept, button) in the order drawn
        self._drawn_sig: Any = None  # what the cards show now: they are only rebuilt when this changes
        self._kept_open = False  # the kept section stays as the user left it over a redraw
        self._pages, self._kept_pages = Pages(), Pages()

    def build(self) -> None:
        with ui.column().classes('w-full gap-3'):
            with ui.row().classes('w-full items-center gap-2 rz-banner info no-wrap'):
                ui.icon('info')
                text = ('Delete this copy sends it to the holding folder on its drive. Nothing is removed for good '
                        'until you empty it on the Holding tab (or after the days set in Settings).')
                if self._can_keep():
                    text += (' Keep these on purpose takes a group out of the duplicate figures, until one of its '
                             'files is added, moved or renamed.')
                ui.label(text).classes('text-sm min-w-0 flex-1')

            with ui.row().classes('w-full items-center justify-between gap-2 flex-wrap'):
                self._summary = ui.label('').classes('text-xs rulz-muted')
                if callable(getattr(self.library, 'keep_one_plan', None)):
                    self._keep_btn = ui.button('Keep one copy of each', icon='filter_1', color=None,
                                               on_click=self.actions.open_keep_one) \
                        .props('outline dense no-caps size=sm')
                    self._keep_btn.tooltip('Pick which copy of every duplicate stays; the others go to Holding '
                                           'and can be restored one at a time.')
            self._list_box = ui.column().classes('w-full gap-3')

        if not self.lazy:
            self.refresh()

    def set_busy(self, busy: bool) -> None:
        if busy != self.busy:
            self.busy = busy
            if self._keep_btn is not None:
                if busy:
                    self._keep_btn.disable()
                else:
                    self._keep_btn.enable()
            for btn, tip in self._del_btns:  # the cards stay: only the buttons change
                btn.set_enabled(not busy)
                tip.set_visibility(busy)

    def _can_keep(self) -> bool:
        return callable(getattr(self.library, 'keep_copies', None))

    def _keep_locked(self) -> str:
        """Why nothing can be kept on purpose or given up now ('' = it can)."""
        get = getattr(self.library, 'keeps_status', None)
        status = (get() or {}) if callable(get) else {}
        return str(status.get('detail') or 'Its file cannot be used.') if status.get('read_only') else ''

    def refresh(self) -> None:
        if self._list_box is None:
            return
        groups = self.library.duplicates() or []
        extra = [g for g in groups if not g.get('kept')]
        kept = [g for g in groups if g.get('kept')]
        locked = self._keep_locked() if self._can_keep() else ''
        sig = (locked, [self._shown(g) for g in groups])
        total_wasted = sum(int(g.get('wasted') or 0) for g in extra)
        total_copies = sum(int(g.get('count') or len(g.get('files') or [])) for g in extra)

        if self._summary is not None:
            if extra:
                self._summary.set_text(
                    f'{len(extra):,} duplicate group{"" if len(extra) == 1 else "s"} · {fmt_size(total_wasted)} extra '
                    f'across {total_copies:,} copies'
                )
            else:
                self._summary.set_text('No duplicate groups to sort out' if kept else '0 duplicate groups')

        if sig == self._drawn_sig:
            return  # nothing changed (the page's poll comes every second): the cards stay as they are
        self._drawn_sig = sig
        self._del_btns = []
        self._keep_buttons = []
        self._list_box.clear()
        with self._list_box:
            if locked:
                with ui.row().classes('w-full items-start gap-2 rz-banner warn no-wrap keep-locked'):
                    ui.icon('warning_amber')
                    ui.label(f'Nothing counts as kept on purpose, and the buttons for it are off. {locked}') \
                        .classes('text-sm min-w-0 flex-1 break-words')
            if not extra:
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2'):
                    ui.icon('check_circle', size='lg').classes('rz-ok')
                    if kept:
                        ui.label('No extra copies to sort out.').classes('rz-title')
                        ui.label('Every group of identical files is one you keep on purpose. They are listed below.') \
                            .classes('text-xs rulz-muted text-center')
                    else:
                        ui.label('No duplicate files found.').classes('rz-title')
                        ui.label('Run Hash all to compare files by SHA-256 across all folders.') \
                            .classes('text-xs rulz-muted')
            self._pages.draw(extra, lambda group: self._group_card(group, locked))
            if kept:
                with ui.expansion(f'Kept on purpose ({len(kept):,})', icon='bookmark', value=self._kept_open) \
                        .classes('w-full rulz-card kept-list') as section:
                    section.on_value_change(lambda e: setattr(self, '_kept_open', bool(e.value)))
                    with ui.column().classes('w-full gap-3'):
                        ui.label('These groups do not count as duplicates. A copy in a new place, also a moved '
                                 'or renamed one, brings the whole group back.').classes('text-xs rulz-muted')
                        self._kept_pages.draw(kept, lambda group: self._group_card(group, locked))

    def _shown(self, group: dict[str, Any]) -> tuple:
        """All that the card of a group shows, and nothing else: a record has much more in it."""
        files = group.get('files') or []
        return (group.get('sha256'), group.get('size'), group.get('wasted'), group.get('count'), group.get('kept'),
                [(f['key'], f.get('name'), f.get('root_label'), f.get('is_link'), f.get('mtime'), f.get('path'),
                  action_block_reason(self.library, f) if len(files) > 1 else '') for f in files])

    def _group_card(self, group: dict[str, Any], locked: str) -> None:
        files = group.get('files') or []
        sha = group.get('sha256') or ''
        size = group.get('size') or 0
        wasted = group.get('wasted') or 0
        count = group.get('count') or len(files)
        is_kept = bool(group.get('kept'))

        with ui.card().classes('w-full rulz-card p-4 gap-2' + (' rz-subcard' if is_kept else '')):
            with ui.row().classes('w-full items-center justify-between flex-wrap gap-2'):
                with ui.row().classes('items-center gap-2 flex-wrap'):
                    ui.label(f'{count} copies').classes('rz-badge rz-accent' if not is_kept else 'rz-badge')
                    ui.label(f'{fmt_size(size)} each').classes('text-sm font-medium')
                    if is_kept:
                        with ui.element('span').classes('rz-badge rz-ok'):
                            ui.icon('check')
                            ui.label('Kept')
                    else:
                        ui.label(f'{fmt_size(wasted)} extra').classes('text-xs rz-warn')
                with ui.row().classes('items-center gap-2 flex-wrap'):
                    if sha:
                        ui.label(f'SHA-256: {sha[:16]}...').classes('text-xs rulz-mono rulz-muted')
                    if self._can_keep() and sha:
                        self._keep_button(sha, [f['key'] for f in files], is_kept, locked)

            ui.separator()

            for rec in files:
                self._file_row(rec, len(files))

    def _keep_button(self, sha: str, keys: list[str], is_kept: bool, locked: str) -> None:
        """"Keep these on purpose", or "Stop keeping" for a kept group. keys: the files this card shows."""
        if is_kept:
            btn = ui.button('Stop keeping', icon='bookmark_remove', color=None)
        else:
            btn = ui.button('Keep these on purpose', icon='bookmark_add', color=None)
        btn.props('outline dense no-caps size=sm').classes('keep-btn')
        self._keep_buttons.append((sha, is_kept, btn))
        if locked:
            btn.disable()
            btn.tooltip(locked)
            return
        if is_kept:
            btn.on_click(lambda: self._set_kept(btn, self.library.unkeep_copies, (sha,),
                                                'No longer kept: these copies count as duplicates again.'))
        else:
            btn.on_click(lambda: self._set_kept(btn, self.library.keep_copies, (sha, keys),
                                                'Kept on purpose: these copies no longer count as duplicates.'))
            self._off_while_busy(btn)  # refused while files move

    def _off_while_busy(self, btn: Any) -> None:
        with btn:
            tip = ui.tooltip(BUSY_TEXT)
        tip.set_visibility(self.busy)
        btn.set_enabled(not self.busy)
        self._del_btns.append((btn, tip))

    async def _set_kept(self, btn: Any, call: Callable[..., None], args: tuple, done: str) -> None:
        if not btn.enabled:
            return
        btn.disable()  # one save per click: the card is drawn again below
        sha = args[0]
        place = [s for s, kept, _b in self._keep_buttons if not kept]
        place = place.index(sha) if sha in place else None  # None: it was a kept group
        try:
            await run.io_bound(call, *args)
        except ValueError as exc:
            with in_slot(self._list_box):  # the card may be drawn again meanwhile
                notify_error(str(exc))
        except Exception as exc:
            with in_slot(self._list_box):
                notify_error(f'Could not save your choice: {exc}')
        else:
            with in_slot(self._list_box):
                notify_ok(done)
        with await self._list.fresh(), in_slot(self._list_box):
            self._drawn_sig = None  # also after a refusal: the button of an unchanged card is on again
            self.refresh()
            self._focus_after_keep(sha, place)

    def _focus_after_keep(self, sha: str, place: int | None) -> None:
        """The card left its list: on to the group that took its place, or, after Stop keeping, to the group itself."""
        open_groups = [b for _s, kept, b in self._keep_buttons if not kept]
        if place is None:
            first = [b for s, _kept, b in self._keep_buttons if s == sha]
        else:
            first = open_groups[place:] + open_groups[:place][::-1]
        focus_element(*first, *open_groups, self._list_box)

    def _file_row(self, rec: dict[str, Any], copies: int) -> None:
        key = rec['key']
        with ui.row().classes('w-full items-center justify-between gap-2 py-1 flex-wrap'):
            with ui.column().classes('gap-0 min-w-0 flex-1'):
                with ui.row().classes('items-center gap-2 flex-wrap'):
                    ui.label(rec.get('name', '')).classes('text-sm font-medium break-all')
                    ui.label(rec.get('root_label', '')).classes('rz-badge rz-muted')
                    if rec.get('is_link'):
                        ui.label('Symlink').classes('rz-badge rz-muted')
                    if rec.get('mtime'):
                        ui.label(fmt_date(rec['mtime'])).classes('text-xs rulz-faint')
                ui.label(rec.get('path', '')).classes('text-xs rulz-mono rulz-muted break-all')

            with ui.row().classes('items-center gap-1 no-wrap'):
                if self.on_inspect is not None:
                    ui.button('Inspect', icon='visibility', on_click=lambda k=key: self.on_inspect(k)) \
                        .props('flat dense no-caps size=sm')
                ui.button('Open folder', icon='folder_open',
                          on_click=lambda k=key: open_in_explorer(self.library, k)) \
                    .props('flat dense no-caps size=sm')
                ui.button('Copy path', icon='content_copy',
                          on_click=lambda k=key: copy_path(self.library, k)) \
                    .props('flat dense no-caps size=sm')
                if copies > 1:  # never offered on the last remaining copy of a group
                    reason = action_block_reason(self.library, rec)
                    del_btn = ui.button('Delete this copy', icon='delete_outline',
                                        on_click=lambda k=key: self._list.draw(lambda: self.actions.open_delete(k)),
                                        color=None) \
                        .props('unelevated dense no-caps size=sm').classes('rz-danger-btn')
                    if reason:
                        del_btn.disable()
                        del_btn.tooltip(reason)
                    else:
                        self._off_while_busy(del_btn)
