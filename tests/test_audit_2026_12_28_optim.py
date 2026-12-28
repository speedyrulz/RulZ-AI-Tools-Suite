"""The speed work of 28 December 2026: the Library table sends one page, a click never reads a big library on the event
loop, long lists of the Runs tab and the dialogs are drawn a part at a time, and what is read or copied once is kept.
Counts, identities and thread ids, not times."""
from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import previews
from rulz_model_library.config import Root, Settings
from rulz_model_library.index import Index
from rulz_model_library.service import Library
from rulz_model_library.ui import batch_dialog, common, library_tab, runs_tab
from test_0100_ui import Lib100, row
from test_0160_backup_ui import LibBackup
from test_030_wiring_ui import click
from test_060_ui import all_buttons, find_button
from test_090_ui import Lib90, run_with, until
from test_ui_actions import _page, texts

PAGE = 100  # entries drawn at first (ui/common.py PAGE_SIZE)
BASES = ['', 'Zeta', 'alpha', 'Alpha', 'Émile', 'beta', '']


def _rec(n: int, **kw: Any) -> dict[str, Any]:
    name = '%s%03d.safetensors' % ('M' if n % 2 else 'm', n)
    path = 'C:\\m\\%s' % name
    return dict({'key': 'win:' + path, 'side': 'win', 'path': path, 'name': name, 'folder': 'C:\\m', 'root_id': 'r1',
                 'root_label': 'Models', 'rel': name, 'size': 100 * (n % 7), 'mtime': 1.5, 'format': 'safetensors',
                 'kind': ('lora', 'vae', 'checkpoint')[n % 3], 'meta': {'ss_base_model_version': BASES[n % len(BASES)]},
                 'sig': 's%d' % n}, **kw)


@pytest.fixture
def lib(tmp_path):
    root = tmp_path / 'models'
    root.mkdir()
    source = Root(id='r1', label='Models', side='win', path=str(root), kind='custom', enabled=True, detected=False)
    made = Library(Settings(roots=[source], hash_auto=False, civitai_auto=False, holding_days=0),
                   data_dir=tmp_path / 'data')
    made._index.upsert_files([_rec(n) for n in range(130)], 1)
    yield made
    made.close()


def _run(lib: Any, check: Any) -> None:
    async def go() -> None:
        async with user_simulation() as user:
            h = await _page(user, lib)
            try:
                await check(h['page'])
            finally:
                h['client'].__exit__(None, None, None)

    asyncio.run(go())


def _more(root: Any) -> Any:
    found = [b for b in all_buttons(root) if (b.text or '').startswith('Show more')]
    assert len(found) <= 1
    return found[0] if found else None


def _tell(table: Any, event: str, args: dict[str, Any]) -> None:
    """What the browser sends."""
    for listener in list(table._event_listeners.values()):
        if listener.type == event:
            table._handle_event({'listener_id': listener.id, 'args': args})


def _turn(tab: Any, **want: Any) -> None:
    now = {'page': 1, 'rowsPerPage': 50, 'sortBy': 'name', 'descending': False, 'rowsNumber': 130, **want}
    _tell(tab._table, 'request', {'pagination': now})


def _tick(tab: Any, added: bool, *keys: str) -> None:
    _tell(tab._table, 'selection', {'added': added, 'keys': list(keys), 'rows': [{'key': k} for k in keys]})


def _keys(tab: Any) -> list[str]:
    return [r['key'] for r in tab._table.rows]


def _ticked(tab: Any) -> set[str]:
    return {r['key'] for r in tab._table.selected}


# ---- the Library table: one page at a time

def test_only_the_page_on_screen_is_sent(lib) -> None:
    async def check(page) -> None:
        tab = page.library_tab
        assert len(tab._drawn_rows) == 130 and len(tab._table.rows) == 50
        assert tab._table.pagination['rowsNumber'] == 130  # the browser asks for the other pages
        first = _keys(tab)
        _turn(tab, page=3)
        assert len(tab._table.rows) == 30 and not set(first) & set(_keys(tab))
        _turn(tab, page=2, rowsPerPage=100)
        assert len(tab._table.rows) == 30 and tab._table.pagination['page'] == 2
        _turn(tab, page=1, rowsPerPage=100000)  # not one of the sizes offered
        assert len(tab._table.rows) == 50

    _run(lib, check)


def test_a_page_turn_is_one_message_of_one_page(lib) -> None:
    async def check(page) -> None:
        tab = page.library_tab
        sent = []
        real = tab._table.update
        tab._table.update = lambda: (sent.append(len(tab._table.rows)), real())[1]
        _turn(tab, page=2)
        assert sent == [50]

    _run(lib, check)


def _as_quasar(rows: list[dict[str, Any]], field: str, down: bool) -> list[str]:
    """Quasar's own rule, written out: numbers as numbers, the rest as lower-case text, equal ones as they were."""
    keyed = [(r[field] if isinstance(r[field], (int, float)) else str(r[field]).lower(), n, r['key'])
             for n, r in enumerate(rows)]
    out: list[tuple] = []
    for one in keyed:  # a plain insertion sort: stable in both directions
        at = len(out)
        while at and (out[at - 1][0] < one[0] if down else out[at - 1][0] > one[0]):
            at -= 1
        out.insert(at, one)
    return [key for _value, _n, key in out]


@pytest.mark.parametrize('column', [c['name'] for c in library_tab.TABLE_COLUMNS])
def test_every_column_sorts_as_the_browser_did(lib, column) -> None:
    field = next(c['field'] for c in library_tab.TABLE_COLUMNS if c['name'] == column)

    async def check(page) -> None:
        tab = page.library_tab
        for down in (False, True):
            seen: list[str] = []
            for n in (1, 2, 3):
                _turn(tab, page=n, sortBy=column, descending=down)
                seen += _keys(tab)
            assert seen == _as_quasar(tab._drawn_rows, field, down)
        _turn(tab, sortBy=None)  # the third click on a header: the library's own order
        assert _keys(tab) == [r['key'] for r in tab._drawn_rows[:50]]

    _run(lib, check)


def test_sort_key_puts_nothing_before_numbers_before_text() -> None:
    values = ['b', None, 10, '', 'A', 9, '\U0001f600', '\uffee', None]
    # the emoji is two units from d83d in the browser's text, so it comes before U+FFEE
    assert sorted(values, key=library_tab.sort_key) == [None, None, 9, 10, '', 'A', 'b', '\U0001f600', '\uffee']


def test_ticks_survive_page_turns_and_count_for_the_whole_list(lib) -> None:
    async def check(page) -> None:
        tab = page.library_tab
        first = _keys(tab)[0]
        _tick(tab, True, first)
        _turn(tab, page=2)
        assert tab.picked == {first} and not _ticked(tab)
        second = _keys(tab)[0]
        _tick(tab, True, second)
        assert tab.picked == {first, second} and _ticked(tab) == {second}
        assert '2 selected' in '\n'.join(texts(tab._pick_bar))
        _turn(tab, page=1)
        assert _ticked(tab) == {first}
        _tick(tab, False, second)  # sent for the page the browser still showed
        assert tab.picked == {first}
        _tick(tab, True, 'win:C:\\elsewhere.safetensors')  # not in the list
        assert tab.picked == {first}
        click(tab._pick_all_btn)
        assert len(tab.picked) == 130 and len(_ticked(tab)) == 50 and not tab._pick_all_btn.enabled
        assert tab._prune_now() == [r['key'] for r in tab._drawn_rows]

    _run(lib, check)


def test_a_file_that_is_hidden_is_unticked_also_on_another_page(lib) -> None:
    async def check(page) -> None:
        tab = page.library_tab
        _turn(tab, page=3)
        last = _keys(tab)[-1]
        _tick(tab, True, last)
        page._apply_search('m000')
        assert tab.picked == set() and len(tab._table.rows) == 1
        assert tab._table.pagination['page'] == 1  # there is no third page any more
        page._apply_search('')
        assert len(tab._table.rows) == 50 and not _ticked(tab)

    _run(lib, check)


# ---- a click never reads a big library on the event loop

def _busy(lib: Library, monkeypatch: Any) -> list[int]:
    """A big library with a job that changes the index all the time. The thread of every read of all records."""
    monkeypatch.setattr(Library, 'READ_AHEAD_FILES', 1)
    seen: list[int] = []
    real = lib._index.all_files

    def read(*a: Any, **kw: Any) -> Any:
        seen.append(threading.get_ident())
        rows = real(*a, **kw)
        lib._index._bump()
        return rows

    monkeypatch.setattr(lib._index, 'all_files', read)
    lib._index._bump()
    return seen


def test_clicks_are_answered_from_the_list_that_was_read_last(lib, monkeypatch) -> None:
    async def check(page) -> None:
        tab = page.library_tab
        key = _rec(7)['key']
        reads = _busy(lib, monkeypatch)
        tab.select_file(key)
        assert tab._detail_sig[0] == key and _rec(7)['name'] in '\n'.join(texts(tab._detail_box))  # drawn already
        page._apply_search('m00')
        assert len(tab._drawn_rows) == 10
        tab._toggle_filter('kind', 'lora')
        assert len(tab._drawn_rows) == 4
        tab._clear_filters()
        assert len(tab._drawn_rows) == 130
        for name in ('duplicates', 'problems', 'library'):
            page._switch_tab(name)
        tab.select_file(key)
        rename = find_button(tab._detail_box, 'Rename')
        assert rename.enabled
        click(rename)
        assert len(page.actions.dialogs) == 1
        assert threading.get_ident() not in reads

    _run(lib, check)


def test_a_click_during_the_first_read_waits_for_it_and_is_drawn_once(lib, monkeypatch) -> None:
    async def check(page) -> None:
        tab = page.library_tab
        monkeypatch.setattr(Library, 'READ_AHEAD_FILES', 1)
        reads: list[int] = []
        inside, go = threading.Event(), threading.Event()
        real = lib._index.all_files

        def slow(*a: Any, **kw: Any) -> Any:
            reads.append(threading.get_ident())
            inside.set()
            assert go.wait(20)
            return real(*a, **kw)

        monkeypatch.setattr(lib._index, 'all_files', slow)
        lib._index._bump()
        worker = threading.Thread(target=lib.read_records)
        worker.start()
        assert inside.wait(20)
        assert lib.last_records() is None  # the old list is let go first
        tab.select_file(_rec(1)['key'])
        tab.select_file(_rec(2)['key'])
        page._apply_search('m002')
        assert tab._detail_sig is None or tab._detail_sig[0] != _rec(2)['key']  # not yet, and the page goes on
        go.set()
        await until(lambda: len(tab._drawn_rows) == 1)
        worker.join(20)
        assert tab._detail_sig[0] == _rec(2)['key']
        assert len(reads) == 1 and threading.get_ident() not in reads

    _run(lib, check)


def test_an_action_on_the_ticked_files_looks_at_the_list_as_it_is_now(lib, monkeypatch) -> None:
    async def check(page) -> None:
        tab = page.library_tab
        a, b = _rec(1)['key'], _rec(3)['key']
        _tick(tab, True, a, b)
        reads = _busy(lib, monkeypatch)
        lib._index.delete_key(b)  # gone since the last read
        asked: list[list[str]] = []
        monkeypatch.setattr(page.actions, 'open_batch', lambda keys, *_a, **_kw: asked.append(list(keys)))
        click(tab._hold_btn)
        await until(lambda: asked)
        assert asked == [[a]] and reads and threading.get_ident() not in reads

    _run(lib, check)


def test_the_users_own_change_is_drawn_from_a_new_read(lib, monkeypatch) -> None:
    lib._index.set_hash('win', _rec(5)['path'], 'ab' * 32, _rec(5)['size'], 1.5)

    async def check(page) -> None:
        tab = page.library_tab
        key = _rec(5)['key']
        tab.select_file(key)
        reads = _busy(lib, monkeypatch)
        await tab._set_family(key, 'base_model', tab._detail_gen, 'My own family')
        drawn = next(r for r in tab._drawn_rows if r['key'] == key)
        assert drawn['base_model'] == 'My own family'
        assert reads and threading.get_ident() not in reads

    _run(lib, check)


def test_the_pictures_of_an_older_list_are_listed_again_with_the_new_one(lib, monkeypatch) -> None:
    """A file is hashed and clicked before the poll drew that: its Civitai picture is found by the hash."""
    sha = 'ab' * 32
    picture = previews.civitai_preview_path(lib._dir, sha)
    picture.parent.mkdir(parents=True, exist_ok=True)
    picture.write_bytes(b'\x89PNG\r\n\x1a\n' + b'\0' * 40)

    async def check(page) -> None:
        tab, key = page.library_tab, _rec(5)['key']
        monkeypatch.setattr(Library, 'READ_AHEAD_FILES', 1)
        page._reading = True  # as if a read ran: the poll draws nothing for now
        lib._index.set_hash('win', _rec(5)['path'], sha, _rec(5)['size'], 1.5)
        tab.select_file(key)
        await until(lambda: tab._pics_cache is not None)
        assert tab._pics_cache[1] == [] and not tab._detail_sig[1]['sha256']  # the older list does not know the hash
        page._reading = False
        page.poll_status()
        await until(lambda: tab._detail_sig[1]['sha256'] == sha and tab._detail_sig[3])
        assert [p['source'] for p in tab._detail_sig[3]] == ['civitai']

    _run(lib, check)


def test_a_list_that_cannot_be_read_is_tried_once_per_change(lib, monkeypatch) -> None:
    async def check(page) -> None:
        tried = []

        def broken(*_a: Any, **_kw: Any) -> Any:
            tried.append(1)
            raise RuntimeError('disk I/O error')

        with monkeypatch.context() as m:
            m.setattr(lib._index, 'all_files', broken)
            for changes in (1, 2):
                lib._index._bump()
                for _ in range(3):  # the poll, once a second
                    with contextlib.suppress(RuntimeError):
                        page.poll_status()
                assert len(tried) == changes

    _run(lib, check)


def test_a_short_list_is_looked_at_right_away(lib) -> None:
    async def check(page) -> None:
        tab = page.library_tab
        lib._index.upsert_files([_rec(500)], 1)
        page._apply_search('m500')
        assert len(tab._drawn_rows) == 1

    _run(lib, check)


def test_shown_from_in_shown_from_goes_back_to_the_outer_list(lib) -> None:
    whole = lib.read_records()
    part = ([], {})
    with lib.shown_from(part):
        with lib.shown_from(whole):
            assert len(lib.files()) == 130
        assert lib.files() == [] and not lib.records_to_read()
    assert len(lib.files()) == 130


# ---- the Runs tab

def _runs(count: int, files: int = 2) -> list[dict[str, Any]]:
    out = []
    for n in range(count):
        r = run_with(files)
        r.update(run_id='r%02d' % n, job='job %02d' % n)
        for f in r['files']:
            f.update(key='r%02d %s' % (n, f['key']), samples=['C:\\s\\a b.png', 'C:\\s\\c.png'], preview='C:\\s\\p.png')
        out.append(r)
    return out


def _jobs(tab: Any) -> list[str]:
    return [t for t in texts(tab._box) if t.startswith('job ')]


def test_the_runs_tab_draws_twenty_runs_with_plain_pictures_that_load_when_seen() -> None:
    lib = Lib90()
    lib.runs = _runs(45)

    async def check(page) -> None:
        tab = page.runs_tab
        await tab.refresh_async(True)
        drawn = list(tab._box.descendants())
        assert not [e for e in drawn if isinstance(e, ui.image)]
        small = [e for e in drawn if e.tag == 'img' and 'sample-pic' in e.classes]
        big = [e for e in drawn if e.tag == 'img' and 'preview-pic' in e.classes]
        assert len(small) == 20 * 2 * 2 and len(big) == 20 * 2
        assert all(e.props['loading'] == 'lazy' for e in small + big)
        assert all(e.props['src'].startswith('/run-picture?path=') for e in small + big)
        assert small[0].props['src'] == runs_tab.picture_url('C:\\s\\a b.png')
        assert len(_jobs(tab)) == 20 and tab._summary.text.startswith('45 runs')
        click(_more(tab._box))
        assert len(_jobs(tab)) == 40 and _more(tab._box).text == 'Show more (5 not shown)'
        tab.set_busy(True)  # with runs that are not drawn
        tab.set_busy(False)
        tab.render()
        assert len(_jobs(tab)) == 40  # a redraw keeps what the user opened
        click(_more(tab._box))
        assert _jobs(tab)[-1] == 'job 44' and _more(tab._box) is None

    _run(lib, check)


def test_a_run_drawn_by_show_more_moves_its_others() -> None:
    lib = Lib90()
    lib.runs = _runs(21)

    async def check(page) -> None:
        tab = page.runs_tab
        await tab.refresh_async(True)
        click(_more(tab._box))
        boxes = [e for e in tab._box.descendants() if isinstance(e, ui.checkbox)]
        boxes[-1].set_value(False)
        move = [b for b in all_buttons(tab._box) if b.text == 'Move the others to Holding'][-1]
        assert move.enabled
        click(move)
        await until(lambda: lib.plan_calls)
        assert lib.plan_calls[-1][0] == [lib.runs[20]['files'][1]['key']]

    _run(lib, check)


# ---- the Backup and Inbox dialogs

def test_the_backup_dialog_draws_a_part_of_a_long_list_and_backs_up_all_of_it() -> None:
    lib = LibBackup()
    shas = ['%064x' % n for n in range(250)]
    items = [{'sha256': sha, 'key': 'k' + sha, 'name': 'file_%03d.st' % n, 'path': 'C:\\file_%03d.st' % n,
              'side': 'win', 'size': 10, 'target': 'E:\\b\\file_%03d.st' % n, 'files': [], 'already_there': False,
              'refusal': '' if n < 130 else 'Too large.', 'warnings': [], 'included': n < 130}
             for n, sha in enumerate(shas)]
    lib.backup_plan = lambda _shas: {'items': items, 'included': 130, 'refused': 120,  # type: ignore[method-assign]
                                     'total_bytes': 1300, 'warnings': [], 'fingerprint': 'fp-1', 'free': 10 ** 9}
    ran: list[tuple] = []
    lib.backup_run = lambda shas, fp: ran.append((list(shas), fp))  # type: ignore[method-assign]

    async def check(page) -> None:
        bd = page.actions.open_backup(shas)
        await until(lambda: not bd.pending)
        assert len([e for e in bd.dialog.descendants() if 'plan-item' in e.classes]) == PAGE
        assert len([e for e in bd.dialog.descendants() if 'refused-item' in e.classes]) == PAGE
        assert sorted(b.text for b in all_buttons(bd.dialog) if (b.text or '').startswith('Show more')) == \
            ['Show more (20 not shown)', 'Show more (30 not shown)']
        await bd._start()
        assert ran == [(shas, 'fp-1')] and bd.stage == 'running'
        assert len(page.actions.backup_keys) == 130
        bd.last = {'op': 'backup-batch', 'ok': True, 'message': 'Done.', 'not_done': [],
                   'done': [{'name': 'file_%03d.st' % n, 'path': 'C:\\x', 'sha256': shas[n]} for n in range(130)]}
        bd.stage = 'result'
        bd._render()
        assert len({t for t in texts(bd.dialog) if t.startswith('file_')}) == PAGE
        click(_more(bd.dialog))
        assert len({t for t in texts(bd.dialog) if t.startswith('file_')}) == 130

    _run(lib, check)


def test_the_inbox_dialog_draws_a_part_of_a_long_list_and_moves_all_of_it() -> None:
    lib = Lib100()
    lib.inbox_path = 'C:\\Downloads'
    lib.rows = [row('win:C:\\Downloads\\file_%03d.safetensors' % n) for n in range(230)]
    lib.refused_keys = {r['key']: 'It is still being written.' for r in lib.rows[120:]}

    async def check(page) -> None:
        tab = page.inbox_tab
        await tab.refresh_async(True)
        tab._move_ticked()
        bd = tab.actions.dialogs[-1]
        await until(lambda: not bd.pending)
        assert len([e for e in bd.dialog.descendants() if 'plan-item' in e.classes]) == PAGE
        assert len([e for e in bd.dialog.descendants() if 'refused-item' in e.classes]) == PAGE
        await bd._start()
        assert len(lib.starts[-1][0]) == 230 and len(bd.refused_in_plan) == 110
        lib.finish(True, '', 'Done.', [{'name': 'file_%03d.safetensors' % n, 'path': 'C:\\x', 'to': 'D:\\y'}
                                       for n in range(120)], [])
        bd._poll()
        assert bd.stage == 'result'
        assert sorted(b.text for b in all_buttons(bd.dialog) if (b.text or '').startswith('Show more')) == \
            ['Show more (10 not shown)', 'Show more (20 not shown)']

    _run(lib, check)


def test_the_dialogs_say_what_they_do_and_show_only_their_own_progress() -> None:
    async def own(page: Any, bd: Any, op: str, words: tuple[str, str], progress: str) -> None:
        await until(lambda: not bd.pending)
        assert (bd.start_text, bd.start_icon) == words and find_button(bd.dialog, words[0]).props['icon'] == words[1]
        await bd._start()
        assert bd.stage == 'running'
        for running, text in (('rename', 'Working'), (op, progress)):
            page.library.action_status = lambda op=running: {
                'running': True, 'op': op, 'name': 'x.st', 'done': 5, 'total': 10, 'batch_done': 1, 'batch_total': 4}
            bd._progress_label.set_text('Working')
            bd._poll()
            assert bd._progress_label.text == text, running

    lib = Lib100()
    lib.inbox_path = 'C:\\Downloads'
    lib.rows = [row('win:C:\\Downloads\\a.safetensors')]

    async def inbox(page) -> None:
        await page.inbox_tab.refresh_async(True)
        page.inbox_tab._move_ticked()
        await own(page, page.actions.dialogs[-1], 'inbox-batch', ('Move files', 'drive_file_move'), 'Moving x.st')

    _run(lib, inbox)

    async def backup(page) -> None:
        bd = page.actions.open_backup([i['sha256'] for i in page.library.items[:1]])
        await own(page, bd, 'backup-batch', ('Back up', 'save'), 'Backing up x.st')

    _run(LibBackup(), backup)
    assert batch_dialog.BatchDialog.op == 'batch'  # that one shows whatever runs, as before


# ---- Duplicates and Problems

def _cards(tab: Any) -> set[int]:
    return {e.id for e in tab._list_box.descendants()}


def test_the_duplicates_tab_copies_no_record_and_sees_every_change_it_shows() -> None:
    class Once:
        """Metadata that must not be copied."""

        def __deepcopy__(self, _memo: Any) -> Any:
            raise AssertionError('a record was copied')

    lib = Lib90()
    files = [dict(r, meta=Once(), mtime=1733000000.0) for r in lib._records[:2]]
    group = {'sha256': 'ab' * 32, 'size': 10, 'wasted': 10, 'count': 2, 'files': files, 'kept': False}
    lib.duplicates = lambda: [group]  # type: ignore[method-assign]

    async def check(page) -> None:
        tab = page.duplicates_tab
        tab.refresh()
        drawn = _cards(tab)
        files[0]['meta'] = Once()  # not on the card
        tab.refresh()
        assert _cards(tab) == drawn
        changes = [(files[1], 'name', 'new.st'), (files[1], 'path', 'D:\\new.st'), (files[1], 'root_label', 'Other'),
                   (files[1], 'is_link', not files[1].get('is_link')), (files[1], 'mtime', 1.0),
                   (files[1], 'actions_allowed', not files[1].get('actions_allowed')),
                   (files[1], 'key', 'win:D:\\new.st'),
                   (group, 'size', 11), (group, 'wasted', 11), (group, 'count', 3), (group, 'sha256', 'cd' * 32),
                   (group, 'kept', True)]
        for thing, field, value in changes:
            thing[field] = value
            tab.refresh()
            now = _cards(tab)
            assert not now & drawn, field
            drawn = now

    _run(lib, check)


def test_the_problems_tab_copies_no_record_and_sees_every_change_it_shows() -> None:
    class Once:
        def __deepcopy__(self, _memo: Any) -> Any:
            raise AssertionError('a record was copied')

    lib = Lib90()
    rec = dict(lib._records[0], meta=Once(), flags=['changed on disk'], repairable=True, header_ok=True, error='',
               hf={'ok': True, 'expected_sha256': 'e' * 64}, sha256='a' * 64, repair_refusal='', repair_blocker='',
               verify={'expected': 'a' * 64, 'found': 'b' * 64, 'checked_at': 1733000000.0})
    lib.problems = lambda: [rec]  # type: ignore[method-assign]

    async def check(page) -> None:
        tab = page.problems_tab
        tab.refresh()
        drawn = _cards(tab)
        rec['meta'] = Once()
        tab.refresh()
        assert _cards(tab) == drawn
        changes = [('name', 'new.st'), ('path', 'D:\\new.st'), ('kind', 'vae'), ('size', 5), ('root_label', 'Other'),
                   ('mtime', 1.0), ('header_ok', False), ('error', 'cut short'), ('sha256', 'c' * 64),
                   ('hf', {'ok': False, 'expected_sha256': 'e' * 64}),
                   ('hf', {'ok': False, 'expected_sha256': 'f' * 64}),
                   ('verify', {'expected': 'a' * 64, 'found': 'd' * 64, 'checked_at': 1733000000.0}),
                   ('verify', {'expected': 'a' * 64, 'found': 'd' * 64, 'checked_at': 1733000100.0}),
                   ('verify', {'expected': 'c' * 64, 'found': 'd' * 64, 'checked_at': 1733000100.0}),
                   ('repair_blocker', 'A repair is open.'), ('repairable', False), ('repair_refusal', 'A link.'),
                   ('is_link', not rec.get('is_link')), ('flags', ['changed on disk', 'copies differ']),
                   ('key', 'win:D:\\new.st')]
        for field, value in changes:
            rec[field] = value
            tab.refresh()
            now = _cards(tab)
            assert not now & drawn, field
            drawn = now

    _run(lib, check)


# ---- stored Civitai answers

def test_a_stored_civitai_answer_is_parsed_once(tmp_path, monkeypatch) -> None:
    index = Index(tmp_path / 'index.sqlite')
    parsed: list[str] = []
    real = json.loads
    monkeypatch.setattr(json, 'loads', lambda s, *a, **kw: (parsed.append(s), real(s, *a, **kw))[1])
    try:
        for n in range(3):
            index.put_civitai('%064x' % n, {'model': 'm%d' % n, 'checked_at': 5.0 + n})
        index._conn().execute("INSERT INTO civitai(sha256, json, checked_at) "
                              "VALUES ('bad', '{', 1), ('list', '[1]', 1)")
        parsed.clear()
        first = index.civitai_map()
        assert len(parsed) == 5 and sorted(a['model'] for a in first.values()) == ['m0', 'm1', 'm2']
        second = index.civitai_map()
        assert len(parsed) == 5 and all(second[sha] is first[sha] for sha in first)
        index.put_civitai('%064x' % 1, {'model': 'other', 'checked_at': 9.0})
        index._conn().execute("DELETE FROM civitai WHERE sha256 = ?", ('%064x' % 2,))
        third = index.civitai_map()
        assert len(parsed) == 6 and third['%064x' % 1] == {'model': 'other', 'checked_at': 9.0}
        assert '%064x' % 2 not in third and '%064x' % 2 not in index._answers
        assert first['%064x' % 1]['model'] == 'm1'  # who still holds the old list sees the old answer
    finally:
        index.close()


def test_a_civitai_answer_without_its_time_gets_the_time_of_its_row(tmp_path) -> None:
    index = Index(tmp_path / 'index.sqlite')
    try:
        conn = index._conn()
        conn.execute("INSERT INTO civitai(sha256, json, checked_at) VALUES ('a', '{\"model\": \"m\"}', 3)")
        assert index.civitai_map()['a']['checked_at'] == 3
        conn.execute("UPDATE civitai SET checked_at = 4")
        assert index.civitai_map()['a']['checked_at'] == 4
    finally:
        index.close()


# ---- the search box shared by the top bar and the Holding tab

def test_typing_waits_and_enter_and_an_emptied_box_do_not(monkeypatch) -> None:
    applied: list[str] = []
    monkeypatch.setattr(common, 'DEBOUNCE_SECONDS', 0.01)

    class Box:
        value = ' now '

    async def go() -> None:
        typing = common.TypedSearch(applied.append)
        typing.typed('m')
        typing.typed(' mo ')
        assert applied == []
        await until(lambda: applied)
        assert applied == ['mo']  # the wait of the first letter was cancelled
        typing.typed('mod')
        typing.enter(Box())
        typing.typed('x')
        typing.typed(None)
        await asyncio.sleep(0.05)
        assert applied == ['mo', 'now', '']

    asyncio.run(go())
    common.TypedSearch(applied.append).typed('no loop')
    assert applied[-1] == 'no loop'
