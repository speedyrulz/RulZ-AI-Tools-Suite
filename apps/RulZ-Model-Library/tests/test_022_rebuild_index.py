"""The Settings tab's "Rebuild index": the user asks for a clean index, and it is made at the next start of the app,
before anything uses the index. The request is a small marker file in the data folder; only the process that holds
the instance lock acts on it. The old index.sqlite is kept next to the new one under a name that says it was
replaced on purpose; every file is hashed again. Nothing is swapped while the app runs."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import index as index_mod, instance, main as main_mod, service, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.index import Index
from rulz_model_library.service import Library

from test_ui_actions import _page
from test_ui_pages import FakeLibrary

MARKER = 'index.rebuild-requested'


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def data(tmp_path, make_st):
    """A data folder and a models folder with two files."""
    root = tmp_path / 'models'
    make_st(root / 'a.safetensors', {'w': ('F32', [2])})
    make_st(root / 'b.safetensors', {'w': ('F32', [3])})
    d = tmp_path / 'data'
    d.mkdir()
    return d


@pytest.fixture
def start(tmp_path, data):
    """start(allow=...) is one start of the app on the data folder; every Library is closed at the end. Close one
    before the next start (the index file cannot be renamed while it is open on Windows)."""
    made = []
    root = Root(id='win-t', label='T', side='win', path=str(tmp_path / 'models'), kind='custom')

    def build(allow: bool = True, injected: bool = True) -> Library:
        kw: dict[str, Any] = {'data_dir': data, 'allow_index_rebuild': allow}
        if injected:
            kw['settings'] = Settings(roots=[root], hash_auto=False)
        lib = Library(**kw)
        made.append(lib)
        lib._ready.wait(10)
        lib._startup_thread.join(10)
        return lib

    yield build
    for lib in made:
        lib.close()


def scan_and_wait(library):
    library.rescan()
    wait_until(lambda: not library.scan_status()['running'])
    library._scan_thread.join(10)


def kept_files(folder: Path, label: str = 'before-rebuild') -> list[Path]:
    """The kept main files (not their -wal / -shm)."""
    return sorted(p for p in folder.glob('index.sqlite.%s-*' % label) if not p.name.endswith(('-wal', '-shm')))


def row_count(path) -> int:
    conn = sqlite3.connect('file:%s?mode=ro' % Path(path).as_posix(), uri=True)
    try:
        return conn.execute('SELECT COUNT(*) FROM files').fetchone()[0]
    finally:
        conn.close()


def a_full_index(start) -> bytes:
    """A first start that scans, hashes and stores a Civitai answer, then closes; returns the index file's bytes
    (closed: the -wal is checkpointed into the main file)."""
    lib = start(allow=False)
    scan_and_wait(lib)
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'])
    lib._hash.wait_idle(10)
    sha = next(r['sha256'] for r in lib.files())
    lib._index.put_civitai(sha, {'model': 'M', 'version': 'V'})
    lib.request_index_rebuild()
    assert lib.index_rebuild_pending()
    lib.close()
    path = lib._dir / 'index.sqlite'
    assert not os.path.lexists(str(path) + '-wal') or os.path.getsize(str(path) + '-wal') == 0
    return path.read_bytes()


# ---------------------------------------------------------------- the request

def test_a_request_writes_a_marker_and_cancel_removes_it(start, data):
    lib = start(allow=False)
    assert lib.index_rebuild_pending() is False
    lib.request_index_rebuild()
    marker = data / MARKER
    assert marker.is_file() and lib.index_rebuild_pending() is True
    assert isinstance(json.loads(marker.read_text(encoding='utf-8'))['requested_at'], float)
    assert not [p for p in data.iterdir() if p.name.startswith(MARKER + '.')]  # no temp file left
    lib.request_index_rebuild()  # asking twice is one request
    assert lib.index_rebuild_pending() is True
    lib.cancel_index_rebuild()
    assert not os.path.lexists(marker) and lib.index_rebuild_pending() is False
    lib.cancel_index_rebuild()  # nothing to cancel: no error
    # nothing happens to the index while the app runs
    assert kept_files(data) == []


def test_a_request_and_cancel_are_refused_while_the_library_is_inert(data):
    (data / 'settings.json').write_text('{ not json')
    inert = Library(data_dir=data, allow_index_rebuild=True)
    try:
        assert inert.rebuild_blocker()
        with pytest.raises(ValueError, match='settings file'):
            inert.request_index_rebuild()
        assert not os.path.lexists(data / MARKER)
        (data / MARKER).write_text('{}')  # asked for in an earlier run
        assert inert.index_rebuild_pending() is True
        with pytest.raises(ValueError, match='settings file'):
            inert.cancel_index_rebuild()
        assert os.path.lexists(data / MARKER)  # nothing is changed while inert
    finally:
        inert.close()


def test_the_blocker_names_only_the_inert_state(start, monkeypatch):
    """No busy checks any more: a scan, hashing, a Civitai run or a file action do not stop a request (the rebuild
    happens at the next start, before any of them)."""
    lib = start(allow=False)
    assert lib.rebuild_blocker() == ''
    lib._scan['running'] = True
    lib._act['running'] = True
    lib._civ['running'] = True
    try:
        assert lib.rebuild_blocker() == ''
        lib.request_index_rebuild()
        assert lib.index_rebuild_pending()
    finally:
        lib._scan['running'] = lib._act['running'] = lib._civ['running'] = False


def test_the_live_swap_is_gone(start):
    lib = start(allow=False)
    assert not hasattr(lib, 'rebuild_index')
    assert not hasattr(lib, '_rebuilding')
    assert not hasattr(Index, 'replace_on_purpose')


# ---------------------------------------------------------------- at the next start

def test_a_request_and_a_start_with_the_lock_keep_the_old_index_and_make_an_empty_one(start, data):
    old = a_full_index(start)
    lib = start(allow=True)
    assert not os.path.lexists(data / MARKER)  # consumed
    assert lib.index_rebuild_pending() is False
    (kept,) = kept_files(data)
    assert kept.name.startswith('index.sqlite.before-rebuild-')
    assert kept.read_bytes() == old  # the old index, byte for byte
    assert row_count(kept) == 2
    # the new index is empty: no rows, no hashes, no Civitai answers, no finished scan
    assert lib.files() == [] and lib._index.civitai_map() == {}
    assert lib.scan_status()['finished_at'] is None
    (n,) = lib.notices()
    assert n['id'] == 'index-replaced' and n['kind'] == 'info' and n['kept'].endswith(kept.name)
    assert n['hash_auto'] is False and n['civitai_auto'] is False and isinstance(n['at'], float)
    lib.dismiss_notice('index-replaced')
    assert lib.notices() == []
    # the start-up scan fills it; every file is to be hashed again
    scan_and_wait(lib)
    rows = lib.files()
    assert len(rows) == 2 and all(r['hash_state'] == 'none' and r['sha256'] is None for r in rows)
    assert kept.read_bytes() == old  # and the kept file is not touched by any of that


def test_without_allow_index_rebuild_nothing_happens_and_the_marker_stays(start, data):
    old = a_full_index(start)
    lib = start(allow=False)  # a Library built any other way (tests, a run without the lock)
    assert os.path.lexists(data / MARKER) and lib.index_rebuild_pending()
    assert kept_files(data) == []
    assert len(lib.files()) == 2 and lib.notices() == []
    lib.close()
    assert (data / 'index.sqlite').read_bytes()[:100] == old[:100]


def test_an_inert_start_leaves_the_marker_and_the_index_untouched(start, data):
    old = a_full_index(start)
    (data / 'settings.json').write_text('{ not json')  # a settings problem at the next start
    lib = start(allow=True, injected=False)
    assert lib.settings_status()['problem'] is True
    assert os.path.lexists(data / MARKER)
    assert kept_files(data) == []
    lib.close()
    assert (data / 'index.sqlite').read_bytes() == old


def test_a_second_start_after_a_rebuild_does_not_rebuild_again(start, data):
    a_full_index(start)
    first = start(allow=True)
    scan_and_wait(first)
    first.close()
    second = start(allow=True)
    assert len(kept_files(data)) == 1
    assert len(second.files()) == 2  # the index the first start made and filled
    assert second.notices() == []


def test_the_marker_is_gone_before_the_move_and_a_failed_move_changes_nothing(start, data, monkeypatch):
    old = a_full_index(start)
    marker = data / MARKER
    real = os.rename
    seen = []

    def refuse(src, dst, *a, **k):
        if str(src).endswith('index.sqlite'):
            seen.append(os.path.lexists(marker))
            raise PermissionError(13, 'The file is in use')
        return real(src, dst, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(index_mod.os, 'rename', refuse)
        lib = start(allow=True)
    assert seen == [False]  # the request was consumed before the move was tried
    assert not os.path.lexists(marker)  # so the next start does not try again by itself
    assert kept_files(data) == []
    assert len(lib.files()) == 2  # the old index, in use as usual
    (n,) = lib.notices()
    assert n['id'] == 'index-rebuild-failed' and n['kind'] == 'warn'
    assert 'in use' in n['reason']
    lib.dismiss_notice('index-rebuild-failed')
    assert lib.notices() == []
    lib.close()
    assert row_count(data / 'index.sqlite') == 2 and (data / 'index.sqlite').read_bytes()[:100] == old[:100]


def test_a_new_index_that_cannot_be_made_puts_the_old_one_back(start, data, monkeypatch):
    a_full_index(start)
    real = Index._open_checked
    failed = []

    def flaky(self, check=True):
        if not os.path.lexists(self.path) and not failed:  # the new index, right after the move
            failed.append(1)
            real(self, check)  # it is made on the index's name, then something goes wrong
            raise sqlite3.OperationalError('disk I/O error')
        return real(self, check)

    with monkeypatch.context() as m:
        m.setattr(Index, '_open_checked', flaky)
        lib = start(allow=True)
    assert failed == [1]
    assert not os.path.lexists(data / MARKER)
    assert kept_files(data) == []  # the old index went back to its name
    assert len(lib.files()) == 2 and lib._index.civitai_map() != {}  # and is the one in use
    # what the failed attempt made is kept aside, never deleted, and nothing was overwritten
    assert len(kept_files(data, 'failed-rebuild')) == 1
    (n,) = lib.notices()
    assert n['id'] == 'index-rebuild-failed' and 'disk I/O error' in n['reason']


def test_an_old_index_that_cannot_be_put_back_stops_the_start_and_nothing_is_deleted(tmp_path, monkeypatch):
    """The last way out: the new index failed and the old one cannot go back to its name. The start stops with a
    reason that names the kept file; every file is still there (nothing deleted, nothing overwritten)."""
    path = tmp_path / 'index.sqlite'
    idx = Index(path)
    idx.close()
    old = path.read_bytes()
    real_open, real_replace = Index._open_checked, index_mod.os.replace

    def flaky(self, check=True):
        if not os.path.lexists(self.path):
            real_open(self, check)
            raise sqlite3.OperationalError('disk I/O error')
        return real_open(self, check)

    def no_way_back(src, dst):
        if os.path.basename(str(dst)) == 'index.sqlite':
            raise PermissionError(13, 'Access is denied', str(dst))
        return real_replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(Index, '_open_checked', flaky)
        m.setattr(index_mod.os, 'replace', no_way_back)
        with pytest.raises(index_mod.IndexMoveError, match='before-rebuild') as err:
            Index(path, rebuild=True)
    assert isinstance(err.value.__cause__, PermissionError)
    (kept,) = [p for p in tmp_path.iterdir() if '.before-rebuild-' in p.name and not p.name.endswith(('-wal', '-shm'))]
    assert kept.read_bytes() == old
    assert [p for p in tmp_path.iterdir() if '.failed-rebuild-' in p.name]  # the half-made one, kept aside
    assert not os.path.lexists(path)


def test_a_damaged_index_and_a_request_are_handled_once_by_the_damaged_index_path(start, data):
    a_full_index(start)
    (data / 'index.sqlite').write_bytes(b'this is not a database' * 100)
    for s in ('-wal', '-shm'):
        if os.path.lexists(str(data / 'index.sqlite') + s):
            os.unlink(str(data / 'index.sqlite') + s)
    lib = start(allow=True)
    assert not os.path.lexists(data / MARKER)
    assert kept_files(data) == []  # not moved twice
    assert len(kept_files(data, 'broken')) == 1
    assert [n['id'] for n in lib.notices()] == ['index-rebuilt']


def test_a_marker_that_cannot_be_read_still_counts_and_is_logged(start, data, caplog):
    a_full_index(start)
    (data / MARKER).write_bytes(b'\xff\xfe not json')
    caplog.set_level(logging.WARNING, logger='rulz_model_library')
    lib = start(allow=True)
    assert len(kept_files(data)) == 1 and lib.files() == []
    assert any(MARKER in r.getMessage() for r in caplog.records)


def test_a_marker_that_cannot_be_removed_means_no_rebuild(start, data, monkeypatch):
    a_full_index(start)
    marker = data / MARKER
    real = os.unlink

    def refuse(path, *a, **k):
        if Path(path).name == MARKER:
            raise PermissionError(13, 'Access is denied')
        return real(path, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(service.os, 'unlink', refuse)
        m.setattr(service.os, 'remove', refuse)
        lib = start(allow=True)
    assert kept_files(data) == [] and len(lib.files()) == 2  # else one request could rebuild at every start
    assert os.path.lexists(marker)
    (n,) = lib.notices()
    assert n['id'] == 'index-rebuild-failed' and MARKER in n['reason']


def test_a_marker_that_vanishes_before_it_is_removed_is_no_request(start, data, monkeypatch):
    """Cancelled from another copy of the app at this very moment: there is no request any more."""
    a_full_index(start)
    real = os.unlink

    def vanished(path, *a, **k):
        if Path(path).name == MARKER:
            real(path, *a, **k)  # someone else removed it first
            raise FileNotFoundError(2, 'The system cannot find the file specified', str(path))
        return real(path, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(service.os, 'unlink', vanished)
        lib = start(allow=True)
    assert kept_files(data) == [] and len(lib.files()) == 2  # no rebuild
    assert lib.notices() == []  # and no failure notice
    assert not os.path.lexists(data / MARKER)


def test_a_failed_rebuild_then_the_damaged_index_path_shows_only_the_damaged_index_notice(start, data, monkeypatch):
    """The read-only check could not judge the file, the requested move failed, and the read-write open then found
    damage and moved it aside: the damaged-index notice says what happened, not also "nothing was changed"."""
    a_full_index(start)
    (data / 'index.sqlite').write_bytes(b'this is not a database' * 100)
    for s in ('-wal', '-shm'):
        if os.path.lexists(str(data / 'index.sqlite') + s):
            os.unlink(str(data / 'index.sqlite') + s)
    real = os.rename
    calls = []

    def first_refused(src, dst, *a, **k):
        calls.append(Path(dst).name)
        if len(calls) == 1:
            raise PermissionError(13, 'The file is in use', str(src))
        return real(src, dst, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(Index, '_probe', lambda self: ('unknown', 'database is locked'))
        m.setattr(index_mod.os, 'rename', first_refused)
        lib = start(allow=True)
    assert '.before-rebuild-' in calls[0] and '.broken-' in calls[1]  # the request's move, then the damaged path
    assert kept_files(data) == [] and len(kept_files(data, 'broken')) == 1
    assert [n['id'] for n in lib.notices()] == ['index-rebuilt']
    assert lib._index.rebuild_failed == ''


def test_a_request_with_no_index_yet_just_starts_with_a_new_one(start, data):
    (data / MARKER).write_text('{}')
    lib = start(allow=True)
    assert not os.path.lexists(data / MARKER)
    assert kept_files(data) == [] and lib.notices() == []
    scan_and_wait(lib)
    assert len(lib.files()) == 2


def test_a_taken_name_gets_a_number_and_nothing_is_overwritten(start, data, monkeypatch):
    monkeypatch.setattr(index_mod.time, 'strftime', lambda fmt, *a: '20261208-120000')
    names = []
    for _ in range(3):
        lib = start(allow=True)
        scan_and_wait(lib)
        lib.request_index_rebuild()
        lib.close()
    lib = start(allow=True)
    names = [p.name for p in kept_files(data)]
    assert names == ['index.sqlite.before-rebuild-20261208-120000', 'index.sqlite.before-rebuild-20261208-120000-2',
                     'index.sqlite.before-rebuild-20261208-120000-3']
    assert lib.files() == []


# ---------------------------------------------------------------- main: only the lock holder acts

class _Stop(Exception):
    pass


class RecordingLibrary:
    seen: list[dict[str, Any]] = []

    def __init__(self, *a, **kw):
        RecordingLibrary.seen.append(kw)
        raise _Stop()  # never reaches the server


def test_main_lets_only_the_process_with_the_lock_rebuild(monkeypatch):
    RecordingLibrary.seen = []
    monkeypatch.setattr(main_mod, 'Library', RecordingLibrary)
    monkeypatch.setattr(main_mod, '_port_free', lambda host, port: True)
    try:
        with pytest.raises(_Stop):
            main_mod.main(['--no-browser'])
    finally:
        instance.release()
    assert RecordingLibrary.seen[-1].get('allow_index_rebuild') is True
    monkeypatch.setattr(main_mod.instance, 'acquire', lambda folder: None)  # no lock could be taken
    with pytest.raises(_Stop):
        main_mod.main(['--no-browser'])
    assert RecordingLibrary.seen[-1].get('allow_index_rebuild') is False


def test_a_library_built_without_the_flag_never_acts(data):
    (data / MARKER).write_text('{}')
    lib = Library(Settings(roots=[], hash_auto=False), data_dir=data)
    try:
        assert os.path.lexists(data / MARKER)
    finally:
        lib.close()


# ---------------------------------------------------------------- the Settings tab and the page

class RebuildLibrary(FakeLibrary):
    def __init__(self) -> None:
        super().__init__()
        self.blocker = ''
        self.pending = False
        self.requests = 0
        self.cancels = 0
        self.fail = ''

    def rebuild_blocker(self) -> str:
        return self.blocker

    def index_rebuild_pending(self) -> bool:
        return self.pending

    def request_index_rebuild(self) -> None:
        if self.fail:
            raise ValueError(self.fail)
        self.requests += 1
        self.pending = True

    def cancel_index_rebuild(self) -> None:
        self.cancels += 1
        self.pending = False


def all_texts(client) -> list[str]:
    return [e.text for e in client.elements.values() if hasattr(e, 'text') and isinstance(e.text, str)]


def buttons(client, text) -> list[Any]:
    return [e for e in client.elements.values() if isinstance(e, ui.button) and e.text == text]


PENDING = 'The index will be rebuilt when you restart the app.'


def test_the_settings_tab_asks_first_then_shows_the_request_as_pending() -> None:
    async def _run() -> None:
        lib = RebuildLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab, client = h['page'].settings_tab, h['client']
            (btn,) = buttons(client, 'Rebuild index')
            assert btn.enabled
            assert PENDING not in all_texts(client) and not buttons(client, 'Cancel the rebuild')
            await tab._ask_rebuild()  # the click: asks first, changes nothing
            assert lib.requests == 0
            texts = ' '.join(all_texts(client))
            assert 'hashed again' in texts and 'Civitai' in texts and 'index.sqlite.before-rebuild-<date>' in texts
            assert 'restart' in texts and 'never touched' in texts
            from rulz_model_library.ui.common import fmt_size
            assert fmt_size(lib.totals()['bytes']) in texts  # the size of the whole library is named
            await tab._request_rebuild()  # confirmed
            assert lib.requests == 1
            assert PENDING in all_texts(client)
            assert len(buttons(client, 'Cancel the rebuild')) == 1 and not buttons(client, 'Rebuild index')
            await tab._cancel_rebuild()
            assert lib.cancels == 1 and lib.pending is False
            assert PENDING not in all_texts(client)
            assert len(buttons(client, 'Rebuild index')) == 1 and not buttons(client, 'Cancel the rebuild')
            client.__exit__(None, None, None)

    asyncio.run(_run())


def test_a_pending_request_shows_the_line_and_the_cancel_button_when_the_tab_is_built() -> None:
    async def _run() -> None:
        lib = RebuildLibrary()
        lib.pending = True
        async with user_simulation() as user:
            h = await _page(user, lib)
            client = h['client']
            assert PENDING in all_texts(client)
            (btn,) = buttons(client, 'Cancel the rebuild')
            assert btn.enabled and not buttons(client, 'Rebuild index')
            client.__exit__(None, None, None)

    asyncio.run(_run())


def test_the_buttons_are_off_while_the_settings_have_a_problem() -> None:
    async def _run() -> None:
        lib = RebuildLibrary()
        lib.settings_status = lambda: {'problem': True, 'state': 'damaged'}
        lib.blocker = Library.SETTINGS_PROBLEM
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab, client = h['page'].settings_tab, h['client']
            (btn,) = buttons(client, 'Rebuild index')
            assert not btn.enabled
            await tab._ask_rebuild()  # even if called: nothing is asked
            assert lib.requests == 0
            lib.pending = True
            tab.refresh()
            (cancel,) = buttons(client, 'Cancel the rebuild')
            assert not cancel.enabled
            client.__exit__(None, None, None)

    asyncio.run(_run())


def test_a_refused_request_is_shown_and_nothing_is_pending() -> None:
    async def _run() -> None:
        lib = RebuildLibrary()
        lib.fail = Library.SETTINGS_PROBLEM
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab, client = h['page'].settings_tab, h['client']
            await tab._request_rebuild()
            assert lib.requests == 0 and PENDING not in all_texts(client)
            client.__exit__(None, None, None)

    asyncio.run(_run())


def test_an_older_library_without_the_request_shows_the_button_off() -> None:
    async def _run() -> None:
        lib = FakeLibrary()  # no request_index_rebuild at all
        async with user_simulation() as user:
            h = await _page(user, lib)
            (btn,) = buttons(h['client'], 'Rebuild index')
            assert not btn.enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_page_shows_the_rebuilt_notice_with_its_own_text_and_a_close_button() -> None:
    async def _run() -> None:
        lib = RebuildLibrary()
        lib.dismissed = []

        def notices() -> list[dict[str, Any]]:
            if 'index-replaced' in lib.dismissed:
                return []
            return [{'id': 'index-replaced', 'kind': 'info', 'kept': r'C:\data\index.sqlite.before-rebuild-20261208-120000',
                     'at': 1733000000.0, 'civitai_auto': True, 'hash_auto': False}]

        lib.notices = notices
        lib.dismiss_notice = lambda nid: lib.dismissed.append(nid)
        async with user_simulation() as user:
            h = await _page(user, lib)
            texts = ' '.join(all_texts(h['client']))
            assert 'The library index was rebuilt as you asked.' in texts
            assert 'The old index was kept as index.sqlite.before-rebuild-20261208-120000.' in texts
            assert 'hashed again' in texts
            assert 'Civitai details are fetched again' in texts  # the automatic lookup is on
            assert 'The library index was damaged' not in texts  # not the text of the damaged-index notice
            h['page']._close_notice('index-replaced')
            assert lib.dismissed == ['index-replaced']
            assert 'The library index was rebuilt as you asked.' not in ' '.join(all_texts(h['client']))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_page_shows_a_failed_rebuild_and_it_can_be_closed() -> None:
    async def _run() -> None:
        lib = RebuildLibrary()
        lib.dismissed = []
        text = ('The index could not be rebuilt: the file is in use. Nothing was changed; you can ask again in '
                'Settings.')

        def notices() -> list[dict[str, Any]]:
            if 'index-rebuild-failed' in lib.dismissed:
                return []
            return [{'id': 'index-rebuild-failed', 'kind': 'warn', 'reason': 'the file is in use'}]

        lib.notices = notices
        lib.dismiss_notice = lambda nid: lib.dismissed.append(nid)
        async with user_simulation() as user:
            h = await _page(user, lib)
            assert text in ' '.join(all_texts(h['client']))
            h['page']._close_notice('index-rebuild-failed')
            assert lib.dismissed == ['index-rebuild-failed']
            assert text not in ' '.join(all_texts(h['client']))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
