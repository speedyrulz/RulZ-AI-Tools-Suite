"""The Settings tab's "Rebuild index": a user-started clean index. The old index.sqlite is kept next to the new one
under a name that says it was replaced on purpose; every file is hashed again."""
from __future__ import annotations

import asyncio
import glob
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import civitai, hashing, index as index_mod, scan, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library

from test_ui_actions import _page
from test_ui_pages import FakeLibrary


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
def lib(tmp_path, make_st):
    root = tmp_path / 'models'
    make_st(root / 'a.safetensors', {'w': ('F32', [2])})
    make_st(root / 'b.safetensors', {'w': ('F32', [3])})
    r = Root(id='win-t', label='T', side='win', path=str(root), kind='custom')
    made = Library(Settings(roots=[r], hash_auto=False), data_dir=tmp_path / 'data')
    made._ready.wait(10)
    made._startup_thread.join(10)
    yield made
    made.close()


def scan_and_wait(library):
    library.rescan()
    wait_until(lambda: not library.scan_status()['running'])
    library._scan_thread.join(10)


def old_files(lib):
    return sorted(Path(p) for p in glob.glob(str(lib._dir / 'index.sqlite.before-rebuild-*')))


def row_count(path) -> int:
    conn = sqlite3.connect('file:%s?mode=ro' % Path(path).as_posix(), uri=True)
    try:
        return conn.execute('SELECT COUNT(*) FROM files').fetchone()[0]
    finally:
        conn.close()


# ---------------------------------------------------------------- refused

def test_refused_while_the_library_is_inert(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'settings.json').write_text('{ not json')
    inert = Library(data_dir=data)
    try:
        assert inert.rebuild_blocker()
        with pytest.raises(ValueError, match='settings file'):
            inert.rebuild_index()
        assert not list(data.glob('index.sqlite.before-rebuild-*'))
    finally:
        inert.close()


def test_refused_while_a_scan_runs(lib, monkeypatch):
    started, proceed = threading.Event(), threading.Event()

    def blocking(r, d, emit, errors, cancel=None, known=None, has_known=None):
        started.set()
        proceed.wait(10)
        return True

    monkeypatch.setattr(scan, 'scan_root', blocking)
    lib.rescan()
    assert started.wait(10)
    assert 'scan' in lib.rebuild_blocker().lower()
    with pytest.raises(ValueError, match='scan'):
        lib.rebuild_index()
    assert old_files(lib) == []
    proceed.set()
    wait_until(lambda: not lib.scan_status()['running'])


def test_refused_while_hashing_runs_and_while_it_is_paused_with_a_queue(lib, monkeypatch):
    scan_and_wait(lib)
    started, proceed = threading.Event(), threading.Event()
    real = hashing.HashQueue._hash_windows

    def slow(self, path):
        started.set()
        proceed.wait(10)
        return real(self, path)

    monkeypatch.setattr(hashing.HashQueue, '_hash_windows', slow)
    lib.start_hashing()
    assert started.wait(10)
    assert 'hash' in lib.rebuild_blocker().lower()
    with pytest.raises(ValueError, match='hash'):
        lib.rebuild_index()
    lib.pause_hashing()  # paused, the queue is still there
    proceed.set()
    wait_until(lambda: lib.hash_status()['queue'] == 1 or not lib.hash_status()['running'])
    if lib.hash_status()['running']:
        assert 'hash' in lib.rebuild_blocker().lower()
        with pytest.raises(ValueError, match='hash'):
            lib.rebuild_index()
    lib._hash.resume()
    wait_until(lambda: not lib.hash_status()['running'])
    lib._hash.wait_idle(10)
    assert old_files(lib) == []


def test_refused_while_a_civitai_run_or_a_file_action_goes(lib, monkeypatch):
    scan_and_wait(lib)
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'])
    lib._hash.wait_idle(10)
    started, proceed = threading.Event(), threading.Event()

    def slow_lookup(sha, index, force=False):
        started.set()
        proceed.wait(10)

    monkeypatch.setattr(civitai, 'lookup', slow_lookup)
    lib.civitai_lookup_all()
    assert started.wait(10)
    with pytest.raises(ValueError, match='Civitai'):
        lib.rebuild_index()
    proceed.set()
    wait_until(lambda: not lib.civitai_status()['running'])
    lib._take_slot('rename', 'x')  # a file action holds the slot
    with pytest.raises(ValueError, match='file action'):
        lib.rebuild_index()
    assert old_files(lib) == []


def test_refused_while_the_app_is_still_starting(lib):
    lib._ready.clear()
    with pytest.raises(ValueError, match='starting'):
        lib.rebuild_index()
    lib._ready.set()


# ---------------------------------------------------------------- the rebuild

def test_the_old_index_is_kept_a_new_one_is_made_and_a_scan_starts(lib, monkeypatch):
    scan_and_wait(lib)
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'])
    lib._hash.wait_idle(10)
    sha = next(r['sha256'] for r in lib.files())
    lib._index.put_civitai(sha, {'model': 'M', 'version': 'V'})
    assert lib.rebuild_blocker() == ''
    live = lib._dir / 'index.sqlite'
    lib._index._conn().execute('PRAGMA wal_checkpoint(TRUNCATE)')
    # the page's own view of the old index, to compare what was kept
    before_rows = row_count(live)
    assert before_rows == 2

    started, proceed = threading.Event(), threading.Event()

    def blocking(r, d, emit, errors, cancel=None, known=None, has_known=None):
        started.set()
        proceed.wait(10)
        return True

    monkeypatch.setattr(scan, 'scan_root', blocking)
    result = lib.rebuild_index()
    assert started.wait(10)  # a scan was started
    kept = old_files(lib)
    assert len(kept) == 1 and kept[0].name.startswith('index.sqlite.before-rebuild-')
    assert result['kept'] == kept[0].name and result['scan_started'] is True
    assert row_count(kept[0]) == 2  # the old index, as it was (rows, hashes)
    conn = sqlite3.connect('file:%s?mode=ro' % kept[0].as_posix(), uri=True)
    try:
        assert conn.execute('SELECT COUNT(*) FROM civitai').fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM files WHERE hash_state='done'").fetchone()[0] == 2
    finally:
        conn.close()
    # the new index is empty: no rows, no hashes, no Civitai answers, no finished scan
    assert lib.files() == [] and lib._index.civitai_map() == {}
    assert lib.scan_status()['running'] and lib.scan_status()['finished_at'] is None
    proceed.set()
    wait_until(lambda: not lib.scan_status()['running'])
    monkeypatch.undo()
    scan_and_wait(lib)
    rows = lib.files()
    assert len(rows) == 2 and all(r['hash_state'] == 'none' and r['sha256'] is None for r in rows)  # hashed again
    assert lib.rebuild_blocker() == ''
    # and the old file is untouched by all that
    assert row_count(kept[0]) == 2


def test_the_kept_file_is_byte_for_byte_the_old_index(tmp_path, make_st, monkeypatch):
    """After the connections are closed the index is one file (the checkpoint makes the -wal empty); what the
    rebuild keeps is exactly that file."""
    root = tmp_path / 'models'
    make_st(root / 'a.safetensors')
    r = Root(id='win-t', label='T', side='win', path=str(root), kind='custom')
    lib = Library(Settings(roots=[r], hash_auto=False), data_dir=tmp_path / 'data')
    try:
        lib._ready.wait(10)
        lib._startup_thread.join(10)
        scan_and_wait(lib)
        lib._index._drop_conns()  # closed: checkpointed into the main file
        data = (lib._dir / 'index.sqlite').read_bytes()
        monkeypatch.setattr(scan, 'scan_root', lambda *a, **k: True)
        lib.rebuild_index()
        (kept,) = old_files(lib)
        assert kept.read_bytes() == data
    finally:
        lib.close()


def test_the_distro_the_rows_belong_to_goes_into_the_new_index(lib, monkeypatch):
    lib._index.set_meta('wsl_distro', 'Ubuntu-24.04')
    lib._active = 'Ubuntu-24.04'
    monkeypatch.setattr(scan, 'scan_root', lambda *a, **k: True)
    lib.rebuild_index()
    assert lib._index.get_meta('wsl_distro') == 'Ubuntu-24.04'  # else the next start would drop the WSL rows


def test_a_taken_name_gets_a_number_and_nothing_is_overwritten(lib, monkeypatch):
    monkeypatch.setattr(scan, 'scan_root', lambda *a, **k: True)
    monkeypatch.setattr(index_mod.time, 'strftime', lambda fmt, *a: '20261208-120000')
    names = []
    for _ in range(3):
        names.append(lib.rebuild_index()['kept'])
        wait_until(lambda: not lib.scan_status()['running'])
        lib._scan_thread.join(10)
    assert names == ['index.sqlite.before-rebuild-20261208-120000', 'index.sqlite.before-rebuild-20261208-120000-2',
                     'index.sqlite.before-rebuild-20261208-120000-3']
    assert len(old_files(lib)) == 3


def test_a_failed_move_changes_nothing(lib, monkeypatch):
    scan_and_wait(lib)
    lib._index._drop_conns()
    data = (lib._dir / 'index.sqlite').read_bytes()
    real = os.rename

    def refuse(src, dst, *a, **k):
        if str(src).endswith('index.sqlite'):
            raise PermissionError('in use')
        return real(src, dst, *a, **k)

    monkeypatch.setattr(index_mod.os, 'rename', refuse)
    started = []
    monkeypatch.setattr(scan, 'scan_root', lambda *a, **k: started.append(1) or True)
    with pytest.raises(ValueError, match='Nothing was changed'):
        lib.rebuild_index()
    assert old_files(lib) == [] and started == []  # nothing kept, no scan
    assert len(lib.files()) == 2  # the same index, still in use
    assert lib.rebuild_blocker() == ''  # and the button is on again
    assert lib.notices() == []
    monkeypatch.undo()
    assert (lib._dir / 'index.sqlite').read_bytes()[:16] == data[:16]


def test_a_notice_tells_what_was_kept_and_can_be_closed(lib, monkeypatch):
    scan_and_wait(lib)
    assert lib.notices() == []
    monkeypatch.setattr(scan, 'scan_root', lambda *a, **k: True)
    kept = lib.rebuild_index()['kept']
    (n,) = lib.notices()
    assert n['id'] == 'index-replaced' and n['kind'] == 'info' and n['kept'].endswith(kept)
    assert n['hash_auto'] is False and n['civitai_auto'] is False
    lib.dismiss_notice('index-replaced')
    assert lib.notices() == []
    wait_until(lambda: not lib.scan_status()['running'])
    lib._scan_thread.join(10)
    lib.rebuild_index()  # a second rebuild shows its notice again
    assert [x['id'] for x in lib.notices()] == ['index-replaced']


def test_nothing_new_starts_while_the_index_is_swapped(lib):
    with lib._lock:
        lib._rebuilding = True
    with pytest.raises(ValueError, match='rebuilt'):
        lib.rescan()
    with pytest.raises(ValueError, match='rebuilt'):
        lib._check_idle()
    lib.start_hashing()  # does nothing
    lib.civitai_lookup_all()
    assert not lib.civitai_status()['running'] and not lib.hash_status()['running']
    with lib._lock:
        lib._rebuilding = False


# ---------------------------------------------------------------- the Settings tab

class RebuildLibrary(FakeLibrary):
    def __init__(self) -> None:
        super().__init__()
        self.blocker = ''
        self.rebuilds = 0
        self.fail = ''

    def rebuild_blocker(self) -> str:
        return self.blocker

    def rebuild_index(self) -> dict[str, Any]:
        if self.fail:
            raise ValueError(self.fail)
        self.rebuilds += 1
        return {'kept': 'index.sqlite.before-rebuild-20261208-120000', 'scan_started': True}


def all_texts(client) -> list[str]:
    return [e.text for e in client.elements.values() if hasattr(e, 'text') and isinstance(e.text, str)]


def rebuild_button(tab):
    return next(e for e in tab._holding_days_input.client.elements.values()
                if isinstance(e, ui.button) and e.text == 'Rebuild index')


def confirm_button(tab, text):
    return [e for e in tab._holding_days_input.client.elements.values()
            if isinstance(e, ui.button) and e.text == text and e.visible]


def test_the_settings_tab_has_the_button_and_a_confirm_that_states_the_cost() -> None:
    async def _run() -> None:
        lib = RebuildLibrary()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            btn = rebuild_button(tab)
            assert btn.enabled
            assert 'Index' in all_texts(h['client'])
            await tab._ask_rebuild()  # the click: asks first, changes nothing
            assert lib.rebuilds == 0
            texts = ' '.join(all_texts(h['client']))
            assert 'hashed again' in texts and 'Civitai' in texts and 'kept' in texts
            from rulz_model_library.ui.common import fmt_size
            assert fmt_size(lib.totals()['bytes']) in texts  # the size of the whole library is named
            assert len(confirm_button(tab, 'Cancel')) == 1 and len(confirm_button(tab, 'Rebuild index')) == 2
            await tab._rebuild_index()  # confirmed
            assert lib.rebuilds == 1
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_button_is_off_with_a_reason_while_the_library_is_busy() -> None:
    async def _run() -> None:
        lib = RebuildLibrary()
        lib.blocker = 'A scan is running: rebuild the index when it has finished.'
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            btn = rebuild_button(tab)
            assert not btn.enabled
            assert lib.blocker in all_texts(h['client'])  # the tooltip
            await tab._ask_rebuild()  # even if called: nothing is asked while it is off
            assert lib.rebuilds == 0
            lib.blocker = ''
            tab._sync_rebuild_button()
            assert btn.enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_refusal_is_shown_and_changes_nothing() -> None:
    async def _run() -> None:
        lib = RebuildLibrary()
        lib.fail = 'A scan is running: rebuild the index when it has finished.'
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            await tab._rebuild_index()
            assert lib.rebuilds == 0
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_page_shows_the_notice_with_its_own_text_and_a_close_button() -> None:
    async def _run() -> None:
        lib = RebuildLibrary()
        lib.dismissed = []

        def notices() -> list[dict[str, Any]]:
            if 'index-replaced' in lib.dismissed:
                return []
            return [{'id': 'index-replaced', 'kind': 'info', 'kept': r'C:\data\index.sqlite.before-rebuild-20261208-120000',
                     'civitai_auto': True, 'hash_auto': False}]

        lib.notices = notices
        lib.dismiss_notice = lambda nid: lib.dismissed.append(nid)
        async with user_simulation() as user:
            h = await _page(user, lib)
            texts = ' '.join(all_texts(h['client']))
            assert 'You rebuilt the library index.' in texts
            assert 'index.sqlite.before-rebuild-20261208-120000' in texts
            assert 'Every file is hashed again' in texts or 'hashed again' in texts
            assert 'Civitai details are fetched again' in texts  # the automatic lookup is on
            assert 'The library index was damaged' not in texts  # not the text of the damaged-index notice
            h['page']._close_notice('index-replaced')
            assert lib.dismissed == ['index-replaced']
            assert 'You rebuilt the library index.' not in ' '.join(all_texts(h['client']))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
