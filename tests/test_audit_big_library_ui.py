"""A big library on the page: its records are read off the UI loop, one redraw follows a file action, and long lists are
drawn a part at a time. Counts and thread ids, not times."""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library
from rulz_model_library.ui import app_page, theme
from rulz_model_library.ui.batch_dialog import BatchDialog
from test_090_ui import Lib90, dialog_text, until
from test_ui_actions import _page, held_entry, texts

PAGE = 100  # entries drawn at first (ui/common.py PAGE_SIZE)


@pytest.fixture
def lib(tmp_path, make_st):
    root = tmp_path / 'models'
    root.mkdir()
    for i in range(3):
        make_st(root / ('m%d.safetensors' % i), {'w': ('F32', [2 + i])}, {'n': str(i)})
    made = Library(Settings(roots=[Root(id='r1', label='Models', side='win', path=str(root), kind='custom', enabled=True,
                                        detected=False)], hash_auto=False, civitai_auto=False, holding_days=0),
                   data_dir=tmp_path / 'data')
    made.rescan()
    end = time.time() + 30
    while made.scan_status()['running'] or not made.files():
        assert time.time() < end
        time.sleep(0.01)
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


def _readers(lib: Library, monkeypatch: Any) -> list[int]:
    """The thread of every read of all records from now on."""
    seen: list[int] = []
    real = lib._index.all_files
    monkeypatch.setattr(lib._index, 'all_files', lambda *a, **kw: (seen.append(threading.get_ident()), real(*a, **kw))[1])
    return seen


def _more(root: Any) -> Any:
    found = [e for e in root.descendants() if isinstance(e, ui.button) and (e.text or '').startswith('Show more')]
    assert len(found) <= 1
    return found[0] if found else None


def _press(button: Any) -> None:
    for listener in list(button._event_listeners.values()):
        if listener.type == 'click':
            listener.handler(None)


# ---- the records of a big library

def test_a_big_library_is_read_off_the_ui_loop_after_a_change(lib, monkeypatch) -> None:
    async def check(page) -> None:
        monkeypatch.setattr(Library, 'READ_AHEAD_FILES', 1, raising=False)  # three files are a big library here
        readers = _readers(lib, monkeypatch)
        for _ in range(3):
            lib._index._bump()
            page.poll_status()
            await until(lambda: page._last_view_version == lib.view_version())
        assert readers and threading.get_ident() not in readers
        assert len(readers) == 3  # once per change

    _run(lib, check)


def test_a_change_during_the_read_is_drawn_after_the_next_one_and_never_read_on_the_loop(lib, monkeypatch) -> None:
    async def check(page) -> None:
        monkeypatch.setattr(Library, 'READ_AHEAD_FILES', 1, raising=False)
        readers: list[int] = []
        real = lib._index.all_files

        def slow(*a: Any, **kw: Any) -> Any:
            readers.append(threading.get_ident())
            rows = real(*a, **kw)
            if len(readers) == 1:
                lib._index._bump()  # a running job writes to the index all the time
            return rows

        monkeypatch.setattr(lib._index, 'all_files', slow)
        lib._index._bump()
        page.poll_status()
        await until(lambda: not page._reading and len(readers) == 1)
        assert page._last_view_version != lib.view_version()  # the second change is not drawn yet
        page.poll_status()
        await until(lambda: page._last_view_version == lib.view_version())
        assert len(readers) == 2 and threading.get_ident() not in readers

    _run(lib, check)


def test_a_failed_read_does_not_stop_later_redraws(lib, monkeypatch) -> None:
    async def check(page) -> None:
        monkeypatch.setattr(Library, 'READ_AHEAD_FILES', 1, raising=False)
        real = lib._index.all_files

        def broken(*_a: Any, **_kw: Any) -> Any:
            raise OSError('the disk is gone')

        monkeypatch.setattr(lib._index, 'all_files', broken)
        lib._index._bump()
        page.poll_status()
        await until(lambda: not page._reading)
        monkeypatch.setattr(lib._index, 'all_files', real)
        lib._index._bump()
        page.poll_status()
        await until(lambda: page._last_view_version == lib.view_version() and not page._reading)
        assert lib._cache is not None

    _run(lib, check)


def test_the_page_of_a_big_library_opens_from_records_read_off_the_loop(lib, monkeypatch) -> None:
    async def go() -> None:
        monkeypatch.setattr(Library, 'READ_AHEAD_FILES', 1, raising=False)
        async with user_simulation() as user:
            theme.setup()
            pages = []

            class Page(app_page.ModelLibraryPage):
                def __init__(self, library: Any) -> None:
                    super().__init__(library)
                    pages.append(self)

            monkeypatch.setattr(app_page, 'ModelLibraryPage', Page)
            app_page.register_pages(lib)
            lib._index._bump()
            readers = _readers(lib, monkeypatch)
            await user.open('/')
            assert len(readers) == 1 and threading.get_ident() not in readers
            assert len(pages[0].library_tab._table.rows) == 3

    asyncio.run(go())


def test_two_threads_read_the_records_once(lib, monkeypatch) -> None:
    readers: list[int] = []
    real = lib._index.all_files
    inside = threading.Event()

    def slow(*a: Any, **kw: Any) -> Any:
        readers.append(threading.get_ident())
        inside.set()
        time.sleep(0.3)
        return real(*a, **kw)

    monkeypatch.setattr(lib._index, 'all_files', slow)
    lib._index._bump()
    got: list[Any] = []
    first = threading.Thread(target=lambda: got.append(lib.files()))
    first.start()
    assert inside.wait(10)
    got.append(lib.files())
    first.join(10)
    assert len(readers) == 1 and [len(g) for g in got] == [3, 3]


# ---- one redraw after a file action

def test_a_finished_rename_is_drawn_once_with_the_file_still_selected(lib, monkeypatch) -> None:
    async def check(page) -> None:
        rec = next(r for r in lib.files() if r['name'] == 'm1.safetensors')
        page.library_tab.select_file(rec['key'])
        plan = lib.plan_action('rename', key=rec['key'], new_name='renamed.safetensors')
        assert plan['ok'], plan
        lib.rename(rec['key'], 'renamed.safetensors', plan['fingerprint'])
        end = time.monotonic() + 20
        while lib.action_status()['running']:
            assert time.monotonic() < end
            time.sleep(0.01)
        drawn = []
        real = page._refresh_all_data
        page._refresh_all_data = lambda force=True: (drawn.append(force), real(force))[1]
        page.poll_status()
        assert len(drawn) == 1
        assert page.library_tab.selected_key.endswith('renamed.safetensors')
        assert 'renamed.safetensors' in '\n'.join(texts(page.library_tab._detail_box))
        page.poll_status()
        assert len(drawn) == 1

    _run(lib, check)


def test_a_closed_holding_tab_counts_but_does_not_draw_after_an_action(lib, monkeypatch) -> None:
    async def check(page) -> None:
        tab = page.holding_tab
        await until(lambda: tab._was_read)
        monkeypatch.setattr(lib, 'held', lambda: [held_entry(1), held_entry(2)])
        status = dict(lib.action_status(), running=False, last={'op': 'rename', 'ok': True, 'message': 'Renamed.',
                                                               'time': time.time() + 5, 'key': None, 'from_key': None})
        monkeypatch.setattr(lib, 'action_status', lambda: status)
        page.poll_status()
        await until(lambda: len(tab.entries) == 2)
        await asyncio.sleep(0.05)
        assert not list(tab._list_box.descendants())
        page._switch_tab('holding')
        assert 'old_1.safetensors' in '\n'.join(texts(tab._list_box))

    _run(lib, check)


# ---- long lists

def test_the_holding_list_is_drawn_a_part_at_a_time(lib) -> None:
    async def check(page) -> None:
        tab = page.holding_tab
        await until(lambda: tab._was_read)
        tab.entries = [held_entry(1, id='e%03d' % i, entry='x%03d' % i, files=[
            {'name': 'held_%03d.st' % i, 'orig_path': 'C:\\held_%03d.st' % i, 'size': 5, 'present': True}])
            for i in range(230)]
        tab.render()

        def names() -> int:
            return len({t for t in texts(tab._list_box) if t.startswith('held_')})

        assert names() == PAGE and tab._summary.text.startswith('230 held')
        assert _more(tab._list_box).text == 'Show more (130 not shown)'
        _press(_more(tab._list_box))
        assert names() == 2 * PAGE and _more(tab._list_box).text == 'Show more (30 not shown)'
        tab.set_busy(True)
        assert not any(b.enabled for b in tab._busy_btns) and len(tab._busy_btns) >= 2 * PAGE  # the added ones too
        tab.entries = tab.entries[1:]
        tab.render()
        assert names() == 2 * PAGE  # a redraw keeps what the user opened
        _press(_more(tab._list_box))
        assert names() == 229 and _more(tab._list_box) is None

    _run(lib, check)


def _big_plan(n: int) -> dict[str, Any]:
    items = []
    for i in range(n):
        items.append({'key': 'k%d' % i, 'name': 'file_%03d.safetensors' % i, 'path': 'C:\\LLM\\file_%03d.safetensors' % i,
                      'side': 'win', 'size': 100, 'keeper_key': '', 'frees_no_space': False, 'refusal': '',
                      'warnings': [], 'model_ident': None})
    return {'items': items, 'total_bytes': 100 * n, 'fingerprint': 'fp-1'}


def test_a_big_batch_shows_the_files_to_check_first_and_moves_all_of_them() -> None:
    lib = Lib90()
    plan = _big_plan(350)
    plan['items'][340].update(last_copy='only', warnings=['The app knows no other copy.'])
    plan['items'][345].update(warnings=['A workflow uses this file.'])
    lib.plan_batch = lambda keys, keep=None, include_no_space=(): plan  # type: ignore[method-assign]

    async def check(page) -> None:
        keys = [i['key'] for i in plan['items']]
        bd = page.actions.open_batch(keys)
        await until(lambda: not bd.pending)

        def names() -> list[str]:
            return [t for t in texts(bd.dialog) if t.startswith('file_')]

        assert '350 files to move to Holding' in dialog_text(bd)
        assert len(names()) == PAGE and names()[:2] == ['file_340.safetensors', 'file_345.safetensors']
        assert _more(bd.dialog).text == 'Show more (250 not shown)'
        for _ in range(3):
            _press(_more(bd.dialog))
        assert len(set(names())) == 350 and _more(bd.dialog) is None
        await bd._start()
        assert lib.run_calls[-1][0] == keys  # every file of the plan, in its own order

    _run(lib, check)


def test_a_big_batch_result_lists_the_files_that_did_not_move_a_part_at_a_time() -> None:
    lib = Lib90()

    async def check(page) -> None:
        bd: BatchDialog = page.actions.open_batch(['a'])
        await until(lambda: not bd.pending)
        refs = [{'name': 'left_%03d.st' % i, 'path': 'C:\\left_%03d.st' % i, 'key': 'k%d' % i} for i in range(250)]
        bd.last = {'op': 'batch', 'ok': False, 'message': 'Stopped.', 'done': [], 'not_done': refs, 'code': 'changed'}
        bd.stage = 'result'
        bd._render()
        assert len([t for t in texts(bd.dialog) if t.startswith('left_')]) == PAGE
        assert _more(bd.dialog).text == 'Show more (150 not shown)'

    _run(lib, check)


def test_keep_one_copy_and_the_duplicates_and_problems_tabs_draw_a_part_at_a_time(monkeypatch) -> None:
    lib = Lib90()
    groups = [{'sha256': '%064d' % i, 'size': 10, 'keeper_key': 'keep%d' % i, 'delete_keys': ['copy%d' % i],
               'left_alone': [], 'skipped': ''} for i in range(250)]
    lib.keep_one_plan = lambda rule, root_id='': groups  # type: ignore[method-assign]

    async def check(page) -> None:
        kd = page.actions.open_keep_one()
        await until(lambda: not kd.pending)
        ticks = [e for e in kd.dialog.descendants() if isinstance(e, ui.checkbox)]
        assert len(ticks) == PAGE and all(t.value for t in ticks)
        assert '250 of 250 groups ticked' in kd.total_label.text and len(kd._chosen()) == 250
        kd.dialog.close()
        rec = dict(lib._records[0], flags=['bad header'])
        monkeypatch.setattr(lib, 'problems', lambda: [dict(rec, key='p%d' % i, name='bad_%03d.st' % i) for i in range(150)]
                            + [dict(rec, key='worst', name='bad_worst.st', flags=['changed on disk'])])
        page.problems_tab.refresh()
        shown = [t for t in texts(page.problems_tab._list_box) if t.startswith('bad_')]
        assert len(shown) == PAGE and shown[0] == 'bad_worst.st'
        two = [dict(lib._records[0]), dict(lib._records[1])]
        monkeypatch.setattr(lib, 'duplicates', lambda: [{'sha256': '%064d' % i, 'size': 10, 'wasted': 10, 'count': 2,
                                                         'files': two} for i in range(120)])
        page.duplicates_tab.refresh()
        assert page.duplicates_tab._summary.text.startswith('120 duplicate groups')
        assert _more(page.duplicates_tab._list_box).text == 'Show more (20 not shown)'

    _run(lib, check)
