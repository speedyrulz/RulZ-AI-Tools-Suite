"""Problems tab: damaged headers, differing copies, and HF cache hash mismatches."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import run, ui

from .common import (PAGE_SIZE, LongList, Pages, copy_path, flag_label, flag_tone, fmt_date, fmt_size, kind_label,
                     name_dialog, notify_error, notify_ok, page_slot, open_in_explorer)

SERIOUS = {'changed on disk': 0, 'hash mismatch': 1, 'unsafe pickle': 1, 'damaged?': 2}  # the order of a long list


def shown(rec: dict[str, Any]) -> tuple:
    """All that the card of a file shows, and nothing else: a record has much more in it."""
    hf = rec.get('hf') if isinstance(rec.get('hf'), dict) else {}
    found = rec.get('verify') or {}
    return (rec['key'], rec.get('name'), rec.get('kind'), rec.get('size'), rec.get('root_label'), rec.get('mtime'),
            rec.get('path'), rec.get('is_link'), tuple(rec.get('flags') or []), rec.get('header_ok'), rec.get('error'),
            rec.get('sha256'), hf.get('ok'), hf.get('expected_sha256'), found.get('expected'), found.get('found'),
            found.get('checked_at'), rec.get('repairable'), rec.get('repair_refusal'), rec.get('repair_blocker'))


class ProblemsTab:
    """Lists files with flags other than 'duplicate'."""

    def __init__(self, library: Any, on_inspect: Callable[[str], None] | None = None,
                 actions: Any = None) -> None:
        self.library = library
        self._list = LongList(library)
        self.actions = actions  # ActionDialogs: without it there is no Repair button
        self.on_inspect = on_inspect
        self._summary: Any = None
        self._list_box: Any = None
        self.lazy = False  # True (the page): nothing is drawn before the tab is opened, which refreshes it
        self._drawn_sig: Any = None  # what the cards show now: they are only rebuilt when this changes
        self._accept_dialog: Any = None
        self._accept_text: Any = None
        self._accept_key = ''
        self._pages = Pages()

    def build(self) -> None:
        with ui.column().classes('w-full gap-3'):
            with ui.row().classes('w-full items-center gap-2 rz-banner info no-wrap'):
                ui.icon('info')
                ui.label(
                    'These files may be damaged copies. Nothing is done to them until you choose to. A file that is '
                    'Changed on disk can be repaired from a healthy copy. Use the Library tab to rename, move or '
                    'delete one.'
                ).classes('text-sm min-w-0')

            self._summary = ui.label('').classes('text-xs rulz-muted')
            self._list_box = ui.column().classes('w-full gap-3')

        if not self.lazy:
            self.refresh()

    def refresh(self) -> None:
        if self._list_box is None:
            return
        items = self.library.problems() or []
        if self._summary is not None:
            n = len(items)
            self._summary.set_text(f'{n:,} file with issues' if n == 1 else f'{n:,} files with issues')

        sig = [shown(rec) for rec in items]
        if sig == self._drawn_sig:
            return  # nothing changed (the page's poll comes every second): the cards stay as they are
        self._drawn_sig = sig
        self._list_box.clear()
        with self._list_box:
            if not items:
                with ui.card().classes('w-full rulz-card p-6 items-center gap-2'):
                    ui.icon('check_circle', size='lg').classes('rz-ok')
                    ui.label('No problems found.').classes('rz-title')
                    ui.label('Damaged headers, differing copies, and Hugging Face hash mismatches appear here.') \
                        .classes('text-xs rulz-muted')
                return

            if len(items) > PAGE_SIZE:  # not all are drawn at once: the most serious ones first
                items = sorted(items, key=lambda r: min([9] + [SERIOUS.get(f.lower(), 9)
                                                               for f in r.get('flags') or []]))
            self._pages.draw(items, self._problem_card)

    def _problem_card(self, rec: dict[str, Any]) -> None:
        key = rec['key']
        blocker = str(rec.get('repair_blocker') or '')  # 0.17.0: a repair of it is open
        problem_flags = [f for f in (rec.get('flags') or []) if f.lower() != 'duplicate']
        with ui.card().classes('w-full rulz-card p-4 gap-2'):
            with ui.row().classes('w-full items-start justify-between gap-2 flex-wrap'):
                # the buttons go under the text when there is no room for both side by side
                with ui.column().classes('gap-1 min-w-0 flex-1').style('flex-basis: 360px'):
                    with ui.row().classes('items-center gap-2 flex-wrap'):
                        for fl in problem_flags:
                            ui.label(flag_label(fl)).classes(f'rz-badge {flag_tone(fl)}')
                        ui.label(rec.get('name', '')).classes('text-sm font-medium') \
                            .style('overflow-wrap: anywhere; min-width: 0')
                        ui.label(kind_label(rec.get('kind', ''))).classes('rz-badge rz-muted')
                        ui.label(fmt_size(rec.get('size'))).classes('text-xs rulz-mono rulz-muted')
                        ui.label(rec.get('root_label', '')).classes('text-xs rulz-muted')
                        if rec.get('mtime'):
                            ui.label(fmt_date(rec['mtime'])).classes('text-xs rulz-faint')

                    ui.label(rec.get('path', '')).classes('text-xs rulz-mono rulz-muted break-all')

                    if not rec.get('header_ok', True) and rec.get('error'):
                        ui.label(f"Header error: {rec['error']}").classes('text-xs rz-err')

                    hf = rec.get('hf')
                    if isinstance(hf, dict) and hf.get('ok') is False:
                        expected = hf.get('expected_sha256') or ''
                        actual = rec.get('sha256') or ''
                        ui.label(
                            f"Hugging Face cache mismatch (expected {expected[:12]}..., got {actual[:12]}...)."
                        ).classes('text-xs rz-err rulz-mono')

                    if any(f.lower() == 'changed on disk' for f in problem_flags):
                        self._changed_on_disk_text(rec)

                    if any(f.lower() == 'copies differ' for f in problem_flags):
                        ui.label(
                            'Another file with the same name has different contents. One copy may be incomplete or altered.'
                        ).classes('text-xs rz-warn')

                with ui.row().classes('items-center gap-1 flex-wrap rz-problem-actions'):
                    if rec.get('repairable') and self.actions is not None:
                        ui.button('Repair from a healthy copy', icon='healing',
                                  on_click=lambda _=None, k=key: self._list.draw(
                                      lambda: self.actions.open_repair(k))) \
                            .props('outline dense no-caps size=sm')
                    if self.on_inspect is not None:
                        ui.button('Inspect', icon='visibility', on_click=lambda k=key: self.on_inspect(k)) \
                            .props('flat dense no-caps size=sm')
                    if any(f.lower() == 'changed on disk' for f in problem_flags):
                        if callable(getattr(self.library, 'verify_again', None)):
                            again = ui.button('Hash again', icon='refresh',
                                              on_click=lambda k=key: self._hash_again(k)) \
                                .props('outline dense no-caps size=sm').tooltip(
                                    blocker or
                                    'Read this file from the disk again, to rule out a one-off read error.')
                            again.set_enabled(not blocker)
                        if callable(getattr(self.library, 'accept_new_contents', None)):
                            accept = ui.button('Accept the new contents', icon='check',
                                               on_click=lambda k=key: self._ask_accept(k), color=None) \
                                .props('unelevated dense no-caps size=sm').classes('rz-danger-btn')
                            if blocker:
                                accept.disable()
                                accept.tooltip(blocker)
                    ui.button('Open folder', icon='folder_open',
                              on_click=lambda k=key: open_in_explorer(self.library, k)) \
                        .props('flat dense no-caps size=sm')
                    ui.button('Copy path', icon='content_copy',
                              on_click=lambda k=key: copy_path(self.library, k)) \
                        .props('flat dense no-caps size=sm')

    @staticmethod
    def _changed_on_disk_text(rec: dict[str, Any]) -> None:
        v = rec.get('verify') or {}
        ui.label('The contents of this file changed on the disk while its size and date stayed the same. This can '
                 'point to a failing disk or to memory errors.').classes('text-xs rz-err')
        ui.label(f"Stored hash: {str(v.get('expected') or '')[:16]}...  Hash found at the re-check of "
                 f"{fmt_date(v.get('checked_at'))}: {str(v.get('found') or '')[:16]}...") \
            .classes('text-xs rulz-mono rulz-muted')
        ui.label('Repair from a healthy copy moves this file to Holding and puts a checked copy in its place. Accept '
                 'keeps this file as it is and stores its new hash.').classes('text-xs rulz-muted')
        if rec.get('repairable') is False:  # a link, a look-only file, a repair of it that is not finished, ...
            ui.label(str(rec.get('repair_refusal') or '') or
                     ('This is a link: repair the file it points to.' if rec.get('is_link') else
                      'A repair of this file is not finished: see the message at the top of the page.')) \
                .classes('text-xs rz-warn')

    async def _hash_again(self, key: str) -> None:
        try:
            await run.io_bound(self.library.verify_again, key)
        except ValueError as exc:
            notify_error(str(exc))
            return
        except Exception as exc:
            notify_error(f'Could not start the re-check: {exc}')
            return
        notify_ok('Re-checking this file now. The result shows here when it is done.')

    def _ask_accept(self, key: str) -> None:
        """Confirm first: say what happens (the hash changes, the notes are copied) and what does not (the file)."""
        text = ('The hash found at the re-check becomes this file\'s checksum, so it is no longer reported as changed. '
                'Notes, tags and the favourite flag of the old checksum are copied to the new one when it has none '
                '(the old checksum keeps its own: other copies may still have the old contents). Accept does not '
                'repair, move or delete the file: to get the old contents back, use Repair from a healthy copy '
                'instead.')
        self._accept_key = key
        if self._accept_dialog is None:  # made once and reused
            with page_slot(), ui.dialog() as dialog, ui.card().classes('rulz-card p-4 gap-3 max-w-[560px]'):
                name_dialog(dialog, 'Accept the new contents?')
                ui.label('Accept the new contents?').classes('rz-title')
                self._accept_text = ui.label(text).classes('text-sm')
                with ui.row().classes('w-full justify-end gap-2'):
                    ui.button('Cancel', color=None, on_click=dialog.close).props('flat dense no-caps')

                    async def go(_=None) -> None:
                        dialog.close()
                        await self._accept(self._accept_key)

                    ui.button('Accept the new contents', color=None, on_click=go).props('unelevated dense no-caps') \
                        .classes('rz-danger-btn')
            self._accept_dialog = dialog
        else:
            self._accept_text.set_text(text)
        self._accept_dialog.open()

    async def _accept(self, key: str) -> None:
        try:
            res = await run.io_bound(self.library.accept_new_contents, key)
        except ValueError as exc:
            notify_error(str(exc))
            return
        except Exception as exc:
            notify_error(f'Could not accept the new contents: {exc}')
            return
        notify_ok(str((res or {}).get('message') or 'Done.'))
        with await self._list.fresh():
            self._drawn_sig = None
            self.refresh()
