"""0.16.0: the Backup view, its two dialogs, and the places the backup shows elsewhere. A fake Library only: no file and
no drive is touched."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import backups
from rulz_model_library.ui import backup_tab
from rulz_model_library.ui.actions import OP_LABELS
from rulz_model_library.ui.app_page import BATCH_OPS, backup_progress
from rulz_model_library.ui.backup_tab import original_place
from rulz_model_library.ui.holding_tab import history_rows
from test_030_wiring_ui import click
from test_060_ui import find_button
from test_090_ui import until
from test_0140_ui import Lib140, answer, done
from test_0140_ui import item as missing_item
from test_ui_actions import _page, texts
from test_ui_new_look import open_page
from test_ui_pages import FakeLibrary, FakeRoot

BOTH_LOOKS = ('old', 'new')
HOSTILE = '<img src=x onerror=alert(1)>.safetensors'
FOLDER = 'E:\\Backups\\RulZ-Model-Backup'
MIB = 1024 ** 2


def item(n: int, name: str, **over: Any) -> dict[str, Any]:
    sha = f'{n:064x}'
    path = '/home/user/ComfyUI/models/loras/styles/' + name
    out = {'sha256': sha, 'key': 'wsl:' + path, 'name': name, 'path': path, 'side': 'wsl', 'size': 150 * MIB,
           'kind': 'lora', 'copies': 1, 'in_library': True, 'reason': 'trained', 'favourite': False, 'default': True,
           'why_not': '', 'status': 'none', 'backup_name': '', 'folder': '', 'copied_at': 0, 'checked_at': 0,
           'origin': None, 'uncached': True, 'error': ''}
    out.update(over)
    return out


def backed(n: int, name: str, status: str = 'backed_up', **over: Any) -> dict[str, Any]:
    origin = {'side': 'wsl', 'path': '/home/user/ComfyUI/models/loras/styles/' + name}
    kw = dict(status=status, backup_name=name, folder=f'{n:016x}', copied_at=1766000000.0,
              checked_at=1766000000.0, origin=origin)
    return item(n, name, **dict(kw, **over))


def every_item() -> list[dict[str, Any]]:
    return [
        item(1, 'new.safetensors'),
        item(2, 'fav.safetensors', reason='favourite', favourite=True),
        item(3, 'unknown.safetensors', reason='not_on_civitai', default=False),
        item(4, 'plain.safetensors', reason='other', default=False),
        backed(5, 'saved.safetensors', default=False),
        backed(6, 'half.safetensors', 'unconfirmed'),
        backed(7, 'old-record.safetensors', 'unchecked', default=False),
        backed(8, 'gone.safetensors', 'missing', error='The backup file is not on the drive.'),
        backed(9, 'other-bytes.safetensors', 'changed', error='Its SHA-256 is different now.'),
        backed(10, 'unreadable.safetensors', 'error', error='The drive reported a read error.'),
        item(11, 'flagged.safetensors', why_not='Changed on disk. Check the file first.', default=False),
        backed(12, 'removed.safetensors', in_library=False, default=False, key='', reason='other'),
        backed(13, 'cached.safetensors', uncached=False, default=False),
        item(14, HOSTILE),
    ]


class Changed(ValueError):
    code = 'changed'


class LibBackup(Lib140):
    def __init__(self, items: list[dict[str, Any]] | None = None, state: str = 'connected') -> None:
        super().__init__()
        self.look_state = state
        self.items = items if items is not None else every_item()
        self.store = {'state': 'ok', 'detail': '', 'read_only': False, 'backup_ok': False}
        self.leftovers: list[dict[str, Any]] = []
        self.backup_reads = 0
        self.made: list[tuple] = []  # the calls that change something
        self.refuse = ''  # set_backup_folder raises it
        self.plan_changes = 0  # backup_run raises PlanChanged this many times
        self.status: dict[str, Any] = {'running': False}
        self.planned: list[tuple] = []

    # ---- reading
    def backup_look(self) -> dict[str, Any]:
        off = self.look_state == 'off'
        away = self.look_state in ('off', 'not_connected')
        return {'state': self.look_state, 'message': backups.LOOK[self.look_state], 'path': '' if off else FOLDER,
                'free': None if away else 500 * 1024 ** 3, 'total': None if away else 1000 * 1024 ** 3,
                'leftovers': list(self.leftovers), 'store': dict(self.store)}

    def backup_list(self) -> dict[str, Any]:
        self.backup_reads += 1
        return {'state': self.look_state, 'connected': self.look_state in ('connected', 'read_only'), 'message': '',
                'items': [dict(i) for i in self.items], 'store': dict(self.store)}

    # ---- the folder
    def set_backup_folder(self, parent: str) -> dict[str, Any]:
        self.made.append(('set', parent))
        if self.refuse:
            raise ValueError(self.refuse)
        self.look_state = 'connected'
        return self.backup_look()

    def use_backup_folder(self, new: bool = False) -> None:
        self.made.append(('use', new))
        self.look_state = 'connected'

    def turn_off_backup(self) -> None:
        self.made.append(('off',))
        self.look_state = 'off'

    def restore_backup_store(self) -> None:
        self.made.append(('restore-store',))
        self.store = {'state': 'ok', 'detail': '', 'read_only': False, 'backup_ok': False}

    def rebuild_backup_store(self) -> None:
        self.made.append(('rebuild-store',))
        self.store = {'state': 'ok', 'detail': '', 'read_only': False, 'backup_ok': False}

    # ---- actions
    def backup_plan(self, shas: list[str]) -> dict[str, Any]:
        self.planned.append(('backup', list(shas)))
        out = []
        for n, i in enumerate(x for x in self.items if x['sha256'] in shas):
            refused = n == 1
            out.append({'sha256': i['sha256'], 'key': i['key'], 'name': i['name'], 'path': i['path'],
                        'side': i['side'], 'size': i['size'], 'target': f'{FOLDER}\\{i["sha256"][:16]}\\{i["name"]}',
                        'files': [{'path': i['path'], 'size': i['size'], 'model': True},
                                  {'path': i['path'] + '.json', 'size': 10, 'model': False}],
                        'already_there': False, 'refusal': 'It is larger than this drive can hold.' if refused else '',
                        'warnings': ['A side file is shared and is not copied.'] if n == 0 else [],
                        'included': not refused})
        inc = [i for i in out if i['included']]
        return {'items': out, 'included': len(inc), 'refused': len(out) - len(inc),
                'total_bytes': sum(i['size'] for i in inc), 'free': 500 * 1024 ** 3, 'warnings': [],
                'fingerprint': f'print-{len(self.planned)}'}

    def backup_run(self, shas: list[str], fingerprint: str) -> None:
        self.made.append(('run', list(shas), fingerprint))
        if self.plan_changes:
            self.plan_changes -= 1
            raise Changed('The files changed.')
        self.status = {'running': True, 'op': 'backup-batch', 'name': 'new.safetensors', 'phase': 'copy',
                       'done': 50, 'total': 100, 'batch_done': 0, 'batch_total': 2}

    def backup_check(self, shas: list[str] | None = None) -> None:
        self.made.append(('check', shas))

    def copy_back_plan(self, sha: str, root_id: str, folder: str, new_name: str = '') -> dict[str, Any]:
        self.planned.append(('copy-back', sha, root_id, folder, new_name))
        target = f'/models/{folder}/{new_name or "x.safetensors"}'
        return {'ok': True, 'refusal': '', 'files': [{'path': FOLDER + '\\x.safetensors', 'target': target,
                                                      'size': MIB, 'model': True}],
                'target': target, 'cross': True, 'needs_hash': False,
                'warnings': ['Rescan ComfyUI models (WSL) afterwards to list the file.'], 'fingerprint': 'cb-1'}

    def copy_back(self, sha: str, root_id: str, folder: str, new_name: str = '', fingerprint: Any = None) -> None:
        self.made.append(('copy-back', sha, root_id, folder, new_name, fingerprint))

    def action_status(self) -> dict[str, Any]:
        return dict(self.status)

    def cancel_action(self) -> None:
        self.made.append(('cancel',))

    def verify_again(self, key: str) -> bool:
        self.made.append(('verify', key))
        return True


async def open_backup(user: Any, lib: LibBackup, look: str = 'old') -> tuple[dict[str, Any], Any]:
    lib._settings.ui = look
    h = await (open_page if look == 'new' else _page)(user, lib)
    page = h['page']
    tab = page.backup_tab
    assert tab is not None and lib.backup_reads == 0 and tab.folder is None  # nothing is read until it is opened
    page._switch_tab('backup')
    await until(lambda: tab.folder is not None and not tab._reading)
    return h, tab


async def settle(tab: Any) -> None:
    await asyncio.sleep(0.05)
    await until(lambda: not tab._reading and not tab.working)


def all_texts(el: Any) -> str:
    return '\n'.join(texts(el))


def top(tab: Any) -> str:
    return all_texts(tab._top)


def rows(tab: Any) -> list[Any]:
    return [e for e in tab._list.descendants() if isinstance(e, ui.row) and 'backup-row' in e._classes]


def row(tab: Any, name: str) -> Any:
    return next(r for r in rows(tab) if name in texts(r))


def tick(r: Any) -> Any:
    return next(e for e in r.descendants() if isinstance(e, ui.checkbox))


def names(el: Any) -> list[str]:
    return [e.text for e in el.descendants() if isinstance(e, ui.button)]


def run_both(body: Any) -> None:
    for look in BOTH_LOOKS:
        asyncio.run(body(look))


# ---------------------------------------------------------------- places

def test_the_place_is_a_tab_in_the_old_look_and_a_clean_up_view_in_the_new() -> None:
    async def _run(look: str) -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib, look)
            page = h['page']
            if look == 'new':
                assert 'backup' in [view for view, _b, _c in page.frame._view_tabs]
                assert 'rz-current' in page.frame._places['cleanup']._classes
                assert len(page.frame._places) <= 5  # the design guide's rail
            else:
                assert 'backup' in [t.props.get('name') for t in page.tabs.default_slot.children]
            assert rows(tab)
            done(h)

    run_both(_run)


def test_a_library_without_backups_has_no_backup_place() -> None:
    async def _run(look: str) -> None:
        lib = FakeLibrary()
        lib._settings.ui = look
        async with user_simulation() as user:
            h = await (open_page if look == 'new' else _page)(user, lib)
            page = h['page']
            assert page.backup_tab is None
            page._apply_carry({'place': 'backup'})
            assert page.tabs.value == 'library'
            page.poll_status()
            done(h)

    run_both(_run)


# ---------------------------------------------------------------- the folder

def test_no_folder_yet_shows_one_field_and_the_refusal_stays_next_to_it() -> None:
    async def _run(look: str) -> None:
        lib = LibBackup(state='off')
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib, look)
            assert 'No backup folder yet' in top(tab) and not rows(tab) and lib.backup_reads == 0
            assert names(tab._top) == ['Use this folder']
            click(find_button(tab._top, 'Use this folder'))
            await settle(tab)
            assert 'Type the folder first.' in top(tab) and lib.made == []
            lib.refuse = 'That folder is on the same drive as your models.'
            tab.typed = ' E:\\Backups '
            click(find_button(tab._top, 'Use this folder'))
            await settle(tab)
            assert lib.made == [('set', 'E:\\Backups')] and lib.refuse in top(tab) and not rows(tab)
            lib.refuse = ''
            click(find_button(tab._top, 'Use this folder'))
            await until(lambda: bool(rows(tab)))
            body = top(tab)
            assert 'Connected' in body and FOLDER in body and '500.0 GB free of 1000.0 GB' in body
            assert names(tab._top) == ['Check the backups', 'Look again', 'Change folder', 'Turn off']
            done(h)

    run_both(_run)


def test_each_folder_state_says_what_it_means_and_offers_only_what_works() -> None:
    words = {'not_connected': 'Not connected', 'other_drive': 'Wrong folder', 'copied_drive': 'Copy of the folder',
             'needs_marker': 'Needs your yes', 'read_only': 'Cannot be written to'}

    async def _run(state: str, word: str) -> None:
        lib = LibBackup(state=state)
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib)
            body, btns = top(tab), names(tab._top)
            assert word in body and backups.LOOK[state] in body
            assert ('Check the backups' in btns) == (state == 'read_only')
            back = find_button(tab._list, 'Back up ticked')
            assert back.enabled == (state == 'read_only')  # the store is fine; only writing is in doubt
            copy = find_button(row(tab, 'saved.safetensors'), 'Copy back')
            assert copy.enabled == (state == 'read_only')
            if state == 'not_connected':
                assert 'Connect the backup drive first.' in all_texts(tab._list)
                assert 'Missing' in texts(row(tab, 'gone.safetensors'))  # an earlier result stays
                assert 'Missing' not in texts(row(tab, 'saved.safetensors'))
            if state in ('needs_marker', 'copied_drive'):
                label = 'Yes, this is my backup folder' if state == 'needs_marker' \
                    else 'Give this drive its own identity'
                click(find_button(tab._top, label))
                await settle(tab)
                assert lib.made == [('use', state == 'copied_drive')] and 'Connected' in top(tab)
            done(h)

    for state, word in words.items():
        asyncio.run(_run(state, word))


def test_change_folder_opens_the_field_and_turn_off_says_nothing_is_deleted() -> None:
    async def _run(look: str) -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib, look)
            click(find_button(tab._top, 'Change folder'))
            assert 'Use this folder' in names(tab._top)
            click(find_button(tab._top, 'Cancel'))
            assert 'Use this folder' not in names(tab._top)
            click(find_button(tab._top, 'Turn off'))
            dialog = [e for e in h['client'].layout.descendants() if isinstance(e, ui.dialog)][-1]
            assert 'Nothing on the drive is deleted.' in all_texts(dialog) and lib.made == []
            click(find_button(dialog, 'Turn off'))
            await until(lambda: ('off',) in lib.made)
            await until(lambda: 'No backup folder yet' in top(tab) and not rows(tab))
            done(h)

    run_both(_run)


def test_leftovers_are_listed_and_kept() -> None:
    async def _run() -> None:
        lib = LibBackup()
        lib.leftovers = [{'path': FOLDER + '\\abc\\x.safetensors.rulz-partial-1', 'size': 3 * MIB}]
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib)
            body = top(tab)
            assert 'Unfinished copies on the backup drive (1)' in body and 'does not delete them' in body
            assert 'x.safetensors.rulz-partial-1 · 3.0 MB' in body
            assert not any('Delete' in b for b in names(tab._top))
            done(h)

    asyncio.run(_run())


def test_a_damaged_list_shows_why_and_both_ways_back() -> None:
    async def _run(look: str, label: str, call: str) -> None:
        lib = LibBackup()
        lib.store = {'state': 'damaged', 'detail': 'backups.json is not valid JSON.', 'read_only': True,
                     'backup_ok': True}
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib, look)
            assert 'The list of backups is damaged.' in top(tab) and lib.store['detail'] in top(tab)
            assert not find_button(tab._list, 'Back up ticked').enabled
            assert 'Fix the list of backups first.' in all_texts(tab._list)
            click(find_button(tab._top, label))
            await until(lambda: (call,) in lib.made)
            await until(lambda: 'damaged' not in top(tab) and find_button(tab._list, 'Back up ticked').enabled)
            done(h)

    for look in BOTH_LOOKS:
        asyncio.run(_run(look, 'Use the previous version', 'restore-store'))
    asyncio.run(_run('old', 'Rebuild from the backup drive', 'rebuild-store'))


def test_a_list_of_a_newer_version_asks_for_an_update() -> None:
    async def _run() -> None:
        lib = LibBackup()
        detail = 'The backup list is damaged (it was written by a newer version of the app). It was not changed.'
        lib.store = {'state': 'damaged', 'detail': detail, 'read_only': True, 'backup_ok': True}
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib)
            assert 'Update the app' in top(tab)
            assert 'Use the previous version' not in top(tab) and 'Rebuild from' not in top(tab)
            done(h)

    asyncio.run(_run())


def test_an_unreadable_list_offers_no_repair() -> None:
    async def _run() -> None:
        lib = LibBackup()
        lib.store = {'state': 'unreadable', 'detail': 'Permission denied.', 'read_only': True, 'backup_ok': False}
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib)
            assert 'cannot be read' in top(tab) and 'Permission denied.' in top(tab)
            assert not {'Use the previous version', 'Rebuild from the backup drive'} & set(names(tab._top))
            done(h)

    asyncio.run(_run())


# ---------------------------------------------------------------- the list

def test_the_first_list_the_switch_and_what_each_row_says() -> None:
    async def _run(look: str) -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib, look)
            listed = [i['name'] for i in tab.shown()]
            assert 'plain.safetensors' not in listed and len(rows(tab)) == len(lib.items) - 1
            words = {'new': 'Not backed up', 'saved': 'Backed up', 'half': 'Not confirmed',
                     'old-record': 'Not checked', 'gone': 'Missing', 'other-bytes': 'Changed',
                     'unreadable': 'Could not be read'}
            for name, word in words.items():
                r = row(tab, name + '.safetensors')
                assert word in texts(r), name
                assert ('Copy back' in names(r)) == (name != 'new') and ('Check' in names(r)) == (name != 'new')
            assert 'Back it up again to finish it.' in texts(row(tab, 'half.safetensors'))
            assert 'Its SHA-256 is different now.' in texts(row(tab, 'other-bytes.safetensors'))
            assert 'Not in your library any more.' in texts(row(tab, 'removed.safetensors'))
            assert backup_tab.UNCACHED_TEXT in texts(row(tab, 'cached.safetensors'))
            assert backup_tab.UNCACHED_TEXT not in texts(row(tab, 'saved.safetensors'))
            flagged = row(tab, 'flagged.safetensors')
            assert 'Changed on disk. Check the file first.' in texts(flagged)
            assert not tick(flagged).enabled and not tick(flagged).value
            assert not tick(row(tab, 'saved.safetensors')).enabled  # backed up already
            assert not tick(row(tab, 'removed.safetensors')).enabled
            assert HOSTILE in texts(row(tab, HOSTILE))
            assert not any(isinstance(e, (ui.html, ui.markdown)) for e in tab._list.descendants())
            tab._switch.set_value(True)
            assert 'plain.safetensors' in [i['name'] for i in tab.shown()] and len(rows(tab)) == len(lib.items)
            assert not tick(row(tab, 'plain.safetensors')).value
            done(h)

    run_both(_run)


def test_ticks_follow_the_content_across_redraws() -> None:
    async def _run() -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib)
            defaults = {'new', 'fav', 'half', 'gone', 'other-bytes', 'unreadable'}  # the Library's own `default`
            assert {i['name'] for i in tab.ticked()} == {n + '.safetensors' for n in defaults} | {HOSTILE}
            tick(row(tab, 'new.safetensors')).set_value(False)  # a default that is unticked stays unticked
            tick(row(tab, 'unknown.safetensors')).set_value(True)
            tab._switch.set_value(True)
            tick(row(tab, 'plain.safetensors')).set_value(True)
            tab._switch.set_value(False)
            assert '1 of them not shown here' in tab._summary.text and tab._summary.text.startswith('8 ticked')
            lib.items = [dict(i, size=i['size'] + 1) for i in lib.items]
            tab.refresh(True)
            await settle(tab)
            assert not tick(row(tab, 'new.safetensors')).value and tick(row(tab, 'unknown.safetensors')).value
            find_button(tab._list, 'Back up ticked')
            for sha in [i['sha256'] for i in tab.ticked()]:
                tab._on_tick(sha, False)
            assert not tab._back_btn.enabled and tab._why_off.text == 'Tick the files to back up.'
            done(h)

    asyncio.run(_run())


def test_many_files_are_drawn_a_page_at_a_time() -> None:
    async def _run() -> None:
        lib = LibBackup([item(n, f'm{n:05d}.safetensors') for n in range(1, 20_001)])
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib)
            assert len(rows(tab)) == backup_tab.PAGE_SIZE
            assert tab._summary.text.startswith('20,000 ticked')
            click(find_button(tab._list, 'Show more (19,900 not shown)'))
            assert len(rows(tab)) == 2 * backup_tab.PAGE_SIZE
            done(h)

    asyncio.run(_run())


def test_the_list_is_read_again_only_when_something_changed() -> None:
    async def _run() -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib)
            reads = lib.backup_reads
            tab.refresh()
            await settle(tab)
            assert lib.backup_reads == reads
            lib.version += 1
            tab.set_busy(True)
            tab.refresh()
            await settle(tab)
            assert lib.backup_reads == reads  # not while something runs
            tab.set_busy(False)
            tab.refresh()
            await settle(tab)
            assert lib.backup_reads == reads + 1
            done(h)

    asyncio.run(_run())


def test_buttons_wait_while_something_runs_and_check_takes_one_or_all() -> None:
    async def _run() -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib)
            click(find_button(tab._top, 'Check the backups'))
            await until(lambda: ('check', None) in lib.made)
            r = row(tab, 'saved.safetensors')
            click(find_button(r, 'Check'))
            await until(lambda: ('check', [f'{5:064x}']) in lib.made)
            tab.set_busy(True)
            assert not find_button(r, 'Check').enabled and not find_button(r, 'Copy back').enabled
            assert not find_button(tab._top, 'Turn off').enabled and find_button(tab._top, 'Look again').enabled
            assert not tab._back_btn.enabled and 'running' in tab._why_off.text
            done(h)

    asyncio.run(_run())


# ---------------------------------------------------------------- the backup dialog

async def open_dialog(user: Any, lib: LibBackup, look: str = 'old') -> tuple[dict[str, Any], Any, Any]:
    h, tab = await open_backup(user, lib, look)
    click(find_button(tab._list, 'Back up ticked'))
    bd = h['page'].actions.dialogs[-1]
    await until(lambda: not bd.pending)
    return h, tab, bd


def test_the_plan_says_the_facts_and_what_is_left_out() -> None:
    async def _run(look: str) -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, _tab, bd = await open_dialog(user, lib, look)
            body = all_texts(bd.dialog)
            assert '6 files to back up · 900.0 MB' in body and '500.0 GB free on the backup drive' in body
            assert 'Not backed up (1)' in body and 'larger than this drive can hold' in body
            assert 'A side file is shared and is not copied.' in body and 'Backed up with it:' in body
            for fact in ('originals stay', 'same physical disk', 'WSL\'s own disk is a file', 'Safely remove',
                         'You cannot rescan'):
                assert fact in body, fact
            assert lib.made == [] and find_button(bd.dialog, 'Back up').enabled
            done(h)

    run_both(_run)


def test_cancel_before_the_backup_started_cancels_it() -> None:
    async def _run() -> None:
        lib = LibBackup()
        go, real = threading.Event(), lib.backup_run
        lib.backup_run = lambda *a: (go.wait(5), real(*a))
        async with user_simulation() as user:
            h, _tab, bd = await open_dialog(user, lib)
            click(find_button(bd.dialog, 'Back up'))
            await until(lambda: bd._starting)
            click(find_button(bd.dialog, 'Cancel'))
            await until(lambda: bd.closed)
            assert ('cancel',) not in lib.made
            go.set()
            await until(lambda: ('cancel',) in lib.made)
            done(h)

    asyncio.run(_run())


def test_confirm_progress_cancel_and_result() -> None:
    async def _run() -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, _tab, bd = await open_dialog(user, lib)
            click(find_button(bd.dialog, 'Back up'))
            await until(lambda: bd.stage == 'running')
            assert lib.made[-1][0] == 'run' and lib.made[-1][2] == 'print-1'
            bd._poll()
            body = all_texts(bd.dialog)
            assert 'Backing up new.safetensors' in body and 'File 1 of 2 · copying · 50 B of 100 B' in body
            assert 'also in the middle of a file' in body
            click(find_button(bd.dialog, 'Cancel'))
            assert ('cancel',) in lib.made
            done_row = {'sha256': f'{13:064x}', 'name': 'cached.safetensors', 'path': '/m/cached.safetensors',
                        'to': FOLDER + '\\d\\cached.safetensors', 'adopted': True, 'note': ''}
            left = {'sha256': f'{1:064x}', 'name': 'new.safetensors', 'path': '/m/new.safetensors',
                    'why': 'Not started: the backup stopped before this file.'}
            lib.status = {'running': False, 'last': {'op': 'backup-batch', 'ok': False, 'code': 'cancelled',
                                                     'message': 'Cancelled.', 'time': 5, 'done': [done_row],
                                                     'not_done': [left], 'refused': []}}
            bd._poll()
            assert bd.stage == 'result'
            await until(lambda: bool(bd.cached))
            body = all_texts(bd.dialog)
            assert 'Stopped' in body and 'Backed up (1)' in body and 'It was there already' in body
            assert 'Not backed up (1)' in body and 'Not started' in body and 'Safely remove' in body
            assert backup_tab.UNCACHED_TEXT in body
            assert 'Re-check the original' not in names(bd.dialog)
            done(h)

    asyncio.run(_run())


def test_a_changed_plan_is_shown_again_before_anything_starts() -> None:
    async def _run() -> None:
        lib = LibBackup()
        lib.plan_changes = 1
        async with user_simulation() as user:
            h, _tab, bd = await open_dialog(user, lib)
            click(find_button(bd.dialog, 'Back up'))
            await until(lambda: len(lib.planned) == 2 and not bd.pending)
            assert bd.stage == 'plan' and 'changed since this list was made' in all_texts(bd.dialog)
            done(h)

    asyncio.run(_run())


def test_a_mismatch_offers_a_recheck_of_the_original_never_a_new_hash() -> None:
    async def _run(look: str) -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, _tab, bd = await open_dialog(user, lib, look)
            page = h['page']
            click(find_button(bd.dialog, 'Back up'))
            await until(lambda: bd.stage == 'running')
            first = bd.included[0]
            last = {'op': 'backup-batch', 'ok': False, 'code': 'backup-mismatch', 'time': 7,
                    'message': 'The copy did not match.', 'done': [], 'refused': [],
                    'not_done': [{'sha256': first['sha256'], 'name': first['name'], 'path': first['path'],
                                  'why': 'The copy did not match.'}]}
            lib.status = {'running': False, 'last': last, 'error_code': 'backup-mismatch'}
            bd._poll()
            click(find_button(bd.dialog, 'Re-check the original'))
            assert lib.made[-1] == ('verify', first['key'])
            assert 'Hash the original again' not in names(bd.dialog)
            page._show_result(last, 'backup-mismatch')
            shown = names(page._result_card)
            assert 'Re-check the original' in shown and 'Hash the original again' not in shown
            assert 'Not backed up: ' in all_texts(page._result_card)
            done(h)

    run_both(_run)


# ---------------------------------------------------------------- copy back

def test_original_place_is_the_deepest_source_that_still_holds_it() -> None:
    roots = [FakeRoot(id='a', label='A', side='win', path='C:\\Models', kind='llm'),
             FakeRoot(id='b', label='B', side='win', path='C:\\Models\\loras', kind='comfyui'),
             FakeRoot(id='c', label='C', side='wsl', path='/home/u/models', kind='comfyui')]
    assert original_place(roots, 'win', 'c:\\models\\LORAS\\x\\y\\f.safetensors') == ('b', 'x/y')
    assert original_place(roots, 'win', 'C:\\Models\\f.safetensors') == ('a', '')
    assert original_place(roots, 'wsl', '/home/u/models/loras/f.safetensors') == ('c', 'loras')
    assert original_place(roots, 'wsl', '/home/u/Models/f.safetensors') is None  # Linux names differ by case
    assert original_place(roots, 'win', 'C:\\Models-old\\f.safetensors') is None
    assert original_place(roots, '', '') is None


def dialog_of(h: dict[str, Any]) -> Any:
    return h['page'].actions.dialogs[-1]


def test_copy_back_starts_in_the_folder_the_file_was_in_and_never_speaks_of_holding() -> None:
    async def _run(look: str) -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib, look)
            click(find_button(row(tab, 'saved.safetensors'), 'Copy back'))
            pd = dialog_of(h)
            await until(lambda: pd.plan.get('ok') and not pd.pending)
            assert lib.planned[-1] == ('copy-back', f'{5:064x}', 'wsl-comfyui', 'loras/styles', '')
            body = all_texts(pd.dialog)
            assert 'The folder it was in is chosen.' in body and 'compared with its SHA-256' in body
            assert 'holding folder' not in body and 'Rescan ComfyUI models (WSL)' in body
            name = [e for e in pd.dialog.descendants() if isinstance(e, ui.input)][-1]
            name.set_value('again')  # its change handler asks for the new plan
            await until(lambda: lib.planned[-1][-1] == 'again.safetensors' and not pd.pending)
            click(find_button(pd.dialog, 'Copy back'))
            await until(lambda: any(m[0] == 'copy-back' for m in lib.made))
            assert lib.made[-1] == ('copy-back', f'{5:064x}', 'wsl-comfyui', 'loras/styles', 'again.safetensors',
                                    'cb-1')
            actions = h['page'].actions
            assert actions.last_backup_sha == f'{5:064x}' and actions.last_root_id == 'wsl-comfyui'
            done(h)

    run_both(_run)


def test_copy_back_goes_by_the_backup_not_by_the_file_there_now() -> None:
    async def _run() -> None:
        lib = LibBackup()
        moved = '/home/user/ComfyUI/models/loras/elsewhere/renamed.safetensors'
        lib.items = [dict(backed(5, 'saved.safetensors'), name='renamed.safetensors', path=moved)]
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib)
            click(find_button(row(tab, 'renamed.safetensors'), 'Copy back'))
            pd = dialog_of(h)
            await until(lambda: pd.plan.get('ok') and not pd.pending)
            assert lib.planned[-1] == ('copy-back', f'{5:064x}', 'wsl-comfyui', 'loras/styles', '')
            body = all_texts(pd.dialog)
            assert 'saved.safetensors' in body and 'renamed' not in body
            done(h)

    asyncio.run(_run())


def test_the_result_strip_for_a_copy_back() -> None:
    async def _run(look: str) -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, _tab = await open_backup(user, lib, look)
            page = h['page']
            page.actions.last_root_id, page.actions.last_backup_sha = 'wsl-comfyui', f'{5:064x}'
            page._show_result({'op': 'copy-back', 'ok': True, 'message': 'Copied back.', 'key': None, 'time': 1}, '')
            assert 'Rescan that source' in names(page._result_card)
            page._show_result({'op': 'copy-back', 'ok': False, 'message': 'It did not match.', 'key': None,
                               'time': 2}, 'backup-mismatch')
            assert 'Hash the original again' not in names(page._result_card)
            click(find_button(page._result_card, 'Check the backup'))
            await until(lambda: lib.made and lib.made[-1] == ('check', [f'{5:064x}']))
            done(h)

    run_both(_run)


# ---------------------------------------------------------------- the other places

def test_progress_words_and_the_batch_rules() -> None:
    assert {'backup-batch', 'backup-check'} <= set(BATCH_OPS)
    assert {'backup', 'backup-batch', 'backup-check', 'copy-back'} <= set(OP_LABELS)
    act = {'op': 'backup-check', 'batch_done': 1, 'batch_total': 4, 'done': MIB, 'total': 2 * MIB}
    assert backup_progress(act) == '1 of 4 backups · 1.0 MB of 2.0 MB'
    act = {'op': 'copy-back', 'phase': 'copy', 'done': MIB, 'total': 2 * MIB}
    assert backup_progress(act) == 'copying · 1.0 MB of 2.0 MB'


def test_the_page_reads_again_after_a_change_and_after_a_backup_action_ends() -> None:
    async def _run() -> None:
        lib = LibBackup()
        async with user_simulation() as user:
            h, tab = await open_backup(user, lib)
            page = h['page']
            page.poll_status()
            await settle(tab)
            reads = lib.backup_reads
            lib.version += 1  # a backup, a check or a plugged-in list changes missing_version()
            page.poll_status()
            await until(lambda: lib.backup_reads == reads + 1 and not tab._reading)
            lib.look_state = 'not_connected'  # changes no version
            lib.status = {'running': False, 'error_code': 'not_connected',
                          'last': {'op': 'backup-check', 'ok': False, 'code': 'not_connected', 'time': 11,
                                   'message': 'The backup drive is not connected.'}}
            page.poll_status()
            await until(lambda: 'Not connected' in top(tab))
            done(h)

    asyncio.run(_run())


def test_the_history_marks_only_one_file_rows_of_a_batch() -> None:
    raw = [{'op': 'backup-batch', 'label': 'Back up (batch)', 'batch': 'b1', 'result': 'done'},
           {'op': 'backup', 'label': 'Back up', 'batch': 'b1', 'result': 'done'}]
    assert [r['what'] for r in history_rows(raw)] == ['Back up (batch)', 'Back up (in a batch)']


def test_missing_says_in_your_backup_and_offers_copy_back() -> None:
    backup = {'sha256': f'{5:064x}', 'name': 'saved.safetensors', 'size': MIB, 'state': 'ok',
              'copied_at': 1766000000.0, 'checked_at': 1766000000.0, 'connected': True}

    async def _run(look: str, connected: bool) -> None:
        lib = LibBackup()
        lib.data = answer([missing_item('saved.safetensors', 'backup', backup=dict(backup, connected=connected))])
        lib._settings.ui = look
        async with user_simulation() as user:
            h = await (open_page if look == 'new' else _page)(user, lib)
            page = h['page']
            page._switch_tab('missing')
            tab = page.missing_tab
            await until(lambda: lib.reads > 0 and not tab._reading)
            assert 'In your backup' in all_texts(tab._box) and 'Backed up 20' in all_texts(tab._box)
            btn = find_button(tab._box, 'Copy back')
            assert btn.enabled == connected
            if connected:
                click(btn)
                await until(lambda: bool(page.actions.dialogs))
                pd = dialog_of(h)
                await until(lambda: bool(pd.plan) and not pd.pending)
                assert lib.planned[-1] == ('copy-back', f'{5:064x}', 'wsl-comfyui', 'loras/styles', '')
            else:
                assert 'Connect the backup drive to copy it back.' in all_texts(tab._box)
            done(h)

    for look in BOTH_LOOKS:
        asyncio.run(_run(look, True))
    asyncio.run(_run('old', False))
