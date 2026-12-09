"""B2: a damaged index does not stop the app. It is moved aside (never deleted) and a new one is made; a locked or
otherwise unusable index is not treated as damaged. Every Library here uses the conftest isolation and injected or
stubbed folders."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from rulz_model_library import config, index as index_mod, sources
from rulz_model_library.config import Settings
from rulz_model_library.index import Index
from rulz_model_library.service import Library


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def data(tmp_path):
    d = config.data_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


def rec(n: int) -> dict:
    key = 'win:C:\\m\\file%04d.safetensors' % n
    return {'key': key, 'side': 'win', 'path': key[4:], 'name': 'file%04d.safetensors' % n, 'folder': 'C:\\m',
            'root_id': 'r1', 'root_label': 'R1', 'rel': 'file%04d.safetensors' % n, 'size': n, 'mtime': 1.0,
            'format': 'safetensors', 'kind': 'lora', 'base_model': 'B', 'meta': {'pad': 'x' * 300},
            'tensors': 1, 'header_ok': True, 'error': '', 'is_link': False, 'real_path': key[4:], 'sig': 's',
            'hf': None}


def make_index(path: Path, rows: int = 400) -> None:
    ix = Index(path)
    scan = ix.begin_scan(['r1'])
    for n in range(rows):
        ix.upsert_file(rec(n), scan, commit=False)
    ix.commit()
    ix.close()
    assert not Path(str(path) + '-wal').exists() or Path(str(path) + '-wal').stat().st_size == 0


def kept(data: Path, suffix: str = '') -> list[Path]:
    return sorted(p for p in data.glob('index.sqlite.broken-*') if p.name.endswith(suffix) and (
        suffix or not (p.name.endswith('-wal') or p.name.endswith('-shm'))))


def new_library(data: Path) -> Library:
    return Library(Settings(roots=[], hash_auto=False), data_dir=data)


# ---- a. not a database

def test_a_a_file_that_is_not_a_database_is_kept_and_a_new_index_is_made(data):
    junk = b'this is not an SQLite file at all ' * 200
    (data / 'index.sqlite').write_bytes(junk)
    lib = new_library(data)
    try:
        assert [p.read_bytes() for p in kept(data)] == [junk]
        assert lib.files() == []
        notes = lib.notices()
        assert [n['id'] for n in notes] == ['index-rebuilt']
        assert Path(notes[0]['kept']).name.startswith('index.sqlite.broken-')
        lib.dismiss_notice('index-rebuilt')
        assert lib.notices() == []  # closed: not shown again in this process
    finally:
        lib.close()


# ---- b. a real index with one page overwritten

def test_b_an_index_with_a_damaged_page_is_kept_and_a_new_index_is_made(data):
    path = data / 'index.sqlite'
    make_index(path)
    raw = bytearray(path.read_bytes())
    page = 4096
    assert len(raw) > 10 * page
    raw[3 * page:4 * page] = bytes((i * 37 + 11) % 256 for i in range(page))
    path.write_bytes(bytes(raw))
    lib = new_library(data)
    try:
        assert [p.read_bytes() for p in kept(data)] == [bytes(raw)]
        assert lib._index.rebuilt is not None
        assert lib.files() == []
    finally:
        lib.close()


# ---- c. -wal and -shm move with it

def test_c_wal_and_shm_files_move_with_a_damaged_index(data):
    (data / 'index.sqlite').write_bytes(b'garbage ' * 600)
    (data / 'index.sqlite-wal').write_bytes(b'old wal')
    (data / 'index.sqlite-shm').write_bytes(b'old shm')
    ix = Index(data / 'index.sqlite')
    try:
        assert ix.rebuilt is not None
        main = kept(data)
        assert len(main) == 1
        assert Path(str(main[0]) + '-wal').read_bytes() == b'old wal'  # the data SQLite had not written yet
        # -shm only indexes the -wal and SQLite rewrites it on every open (also read-only): it moves, its bytes don't
        # matter
        assert Path(str(main[0]) + '-shm').exists()
        assert not os.path.exists(str(data / 'index.sqlite-wal')) or \
            (data / 'index.sqlite-wal').read_bytes() != b'old wal'
        ix.set_meta('x', 'y')  # the new index works
        assert ix.get_meta('x') == 'y'
    finally:
        ix.close()


# ---- d. a healthy index is left alone

def test_d_a_healthy_index_is_untouched(data):
    make_index(data / 'index.sqlite', rows=50)
    ix = Index(data / 'index.sqlite')
    try:
        assert ix.rebuilt is None
        assert len(ix.all_files()) == 50
        assert kept(data) == []
    finally:
        ix.close()


# ---- e. locked is not damaged

def test_e_a_locked_index_is_not_moved_and_the_error_is_raised(data, monkeypatch):
    monkeypatch.setattr(index_mod, 'CONNECT_TIMEOUT', 0.5, raising=False)
    path = data / 'index.sqlite'
    other = sqlite3.connect(str(path))
    other.execute('CREATE TABLE t (x)')
    other.commit()
    other.execute('PRAGMA locking_mode=EXCLUSIVE')
    other.execute('BEGIN EXCLUSIVE')
    other.execute('INSERT INTO t VALUES (1)')
    try:
        with pytest.raises(sqlite3.OperationalError, match='locked'):
            Index(path)
        assert kept(data) == [] and path.exists()
    finally:
        other.rollback()
        other.close()


# ---- f. a check that fails once and passes on a second read

def test_f_a_damage_report_that_does_not_repeat_moves_nothing(data, monkeypatch, caplog):
    make_index(data / 'index.sqlite', rows=20)
    answers = [['*** in database main ***', 'Page 3: btreeInitPage() returns error code 11'], ['ok']]
    monkeypatch.setattr(Index, '_quick_check', lambda self, conn: answers.pop(0), raising=False)
    with caplog.at_level('WARNING'):
        ix = Index(data / 'index.sqlite')
    try:
        assert ix.rebuilt is None and kept(data) == []
        assert len(ix.all_files()) == 20
        assert not answers  # it really checked twice
        assert any('second' in r.getMessage() for r in caplog.records)
    finally:
        ix.close()


# ---- what counts as damage

@pytest.mark.parametrize('message, damaged', [
    ('file is not a database', True),
    ('database disk image is malformed', True),
    ('database is locked', False),
    ('unable to open database file', False),
    ('disk I/O error', False),
    ('attempt to write a readonly database', False),
])
def test_only_not_a_database_and_malformed_count_as_damage(message, damaged):
    assert index_mod._is_damage(sqlite3.DatabaseError(message)) is damaged


def test_the_error_code_decides_when_python_has_it():
    e = sqlite3.DatabaseError('whatever the text')
    e.sqlite_errorcode = 26
    assert index_mod._is_damage(e) is True
    e.sqlite_errorcode = 5  # SQLITE_BUSY
    assert index_mod._is_damage(e) is False
    e.sqlite_errorcode = 11 | (1 << 8)  # an extended code of SQLITE_CORRUPT
    assert index_mod._is_damage(e) is True


# ---- moving aside

def test_a_rename_that_fails_raises_and_changes_nothing(data, monkeypatch):
    junk = b'not a database ' * 300
    (data / 'index.sqlite').write_bytes(junk)
    (data / 'index.sqlite-wal').write_bytes(b'wal')

    def refuse(src, dst):
        raise PermissionError('in use')

    monkeypatch.setattr(index_mod.os, 'rename', refuse)
    with pytest.raises(OSError, match='could not be moved aside'):
        Index(data / 'index.sqlite')
    assert (data / 'index.sqlite').read_bytes() == junk
    assert (data / 'index.sqlite-wal').read_bytes() == b'wal'
    assert kept(data) == []


def test_a_rename_that_fails_half_way_is_undone(data, monkeypatch):
    junk = b'not a database ' * 300
    (data / 'index.sqlite').write_bytes(junk)
    (data / 'index.sqlite-wal').write_bytes(b'wal')
    real = os.rename

    def refuse_wal(src, dst):
        if str(src).endswith('-wal'):
            raise PermissionError('in use')
        return real(src, dst)

    monkeypatch.setattr(index_mod.os, 'rename', refuse_wal)
    with pytest.raises(OSError, match='could not be moved aside'):
        Index(data / 'index.sqlite')
    assert (data / 'index.sqlite').read_bytes() == junk
    assert (data / 'index.sqlite-wal').read_bytes() == b'wal'
    assert kept(data) == []


def test_kept_names_never_overwrite_an_earlier_one(data, monkeypatch):
    monkeypatch.setattr(index_mod.time, 'strftime', lambda fmt, *a: '20261208-120000')
    for n in range(2):
        (data / 'index.sqlite').write_bytes(b'junk %d ' % n * 300)
        for side in ('-wal', '-shm'):
            p = data / ('index.sqlite' + side)
            if p.exists():
                p.unlink()
        Index(data / 'index.sqlite').close()
        (data / 'index.sqlite').unlink()
    assert sorted(p.read_bytes()[:6] for p in kept(data)) == [b'junk 0', b'junk 1']


# ---- a settings problem and a damaged index together

def test_a_settings_problem_leaves_a_damaged_index_as_it_is_and_uses_a_scratch_index(data):
    """Nothing is changed in the settings-problem state, the index included: the page gets an empty scratch index."""
    junk = b'junk ' * 500
    (data / 'settings.json').write_bytes(b'{broken')
    (data / 'index.sqlite').write_bytes(junk)
    (data / 'index.sqlite-wal').write_bytes(b'old wal')
    before = sorted(p.name for p in data.iterdir())
    lib = Library(data_dir=data)
    try:
        assert kept(data) == []
        assert (data / 'index.sqlite').read_bytes() == junk
        assert (data / 'index.sqlite-wal').read_bytes() == b'old wal'
        assert lib.files() == [] and lib.totals()['files'] == 0
        st = lib.settings_status()
        assert st['problem'] is True and st['index_damaged'] is True
        assert lib.notices() == []  # no "rebuilt, scanned and hashed again" notice: nothing of that happens
        scratch = Path(lib._index.path).parent
        assert scratch != data and scratch.exists()
    finally:
        lib.close()
    assert not scratch.exists()
    assert (data / 'settings.json').read_bytes() == b'{broken'
    assert (data / 'index.sqlite').read_bytes() == junk
    # SQLite's read-only check may make an index.sqlite-shm (a shared-memory index of the -wal, no data): allowed
    ignore = {'app.log', 'index.sqlite-shm'}
    assert sorted(p.name for p in data.iterdir() if p.name not in ignore) == \
        sorted(n for n in before if n not in ignore)


def test_a_settings_problem_opens_a_healthy_index_as_before(data):
    make_index(data / 'index.sqlite', rows=5)
    (data / 'settings.json').write_bytes(b'{broken')
    lib = Library(data_dir=data)
    try:
        assert Path(lib._index.path) == data / 'index.sqlite'
        assert lib.settings_status()['index_damaged'] is False
        assert len(lib._index.all_files()) == 5
    finally:
        lib.close()


def test_with_repair_off_a_damaged_index_raises_and_nothing_changes(data):
    junk = b'junk ' * 500
    (data / 'index.sqlite').write_bytes(junk)
    with pytest.raises(index_mod.IndexDamaged):
        Index(data / 'index.sqlite', repair=False)
    assert (data / 'index.sqlite').read_bytes() == junk and kept(data) == []


def test_a_second_check_that_cannot_run_is_not_logged_as_passed(data, monkeypatch, caplog):
    make_index(data / 'index.sqlite', rows=3)
    answers = [('damaged', 'quick_check: page 3'), ('unknown', 'database is locked')]
    monkeypatch.setattr(Index, '_probe', lambda self: answers.pop(0))
    with caplog.at_level('WARNING'):
        ix = Index(data / 'index.sqlite')
    try:
        assert ix.rebuilt is None and kept(data) == []
        text = ' '.join(r.getMessage() for r in caplog.records)
        assert 'passed on a second read' not in text
        assert 'could not run' in text
    finally:
        ix.close()


# ---- the page

def test_the_page_shows_the_rebuilt_index_and_the_notice_can_be_closed():
    from nicegui import ui
    from nicegui.testing import user_simulation

    from rulz_model_library.ui import ModelLibraryPage, theme
    from test_ui_pages import FakeLibrary

    class RebuiltLibrary(FakeLibrary):
        def __init__(self) -> None:
            super().__init__()
            self.dismissed: list[str] = []

        def notices(self) -> list[dict[str, Any]]:
            if 'index-rebuilt' in self.dismissed:
                return []
            return [{'id': 'index-rebuilt', 'kind': 'info', 'kept': r'C:\data\index.sqlite.broken-20261208-120000',
                     'reason': 'file is not a database', 'hash_auto': True, 'civitai_auto': True}]

        def dismiss_notice(self, notice_id: str) -> None:
            self.dismissed.append(notice_id)

    lib = RebuiltLibrary()

    async def _run() -> None:
        async with user_simulation() as user:
            theme.setup()
            holder: dict[str, Any] = {}

            @ui.page('/')
            def _p() -> None:
                page = ModelLibraryPage(lib)
                holder['page'] = page
                holder['client'] = ui.context.client
                page.build()

            await user.open('/')
            await user.should_see('The library index was damaged, so a new one was made.')
            await user.should_see('index.sqlite.broken-20261208-120000')
            await user.should_see('Civitai details are fetched again')
            holder['client'].__enter__()
            holder['page']._close_notice('index-rebuilt')
            holder['page'].poll_status()
            await user.should_not_see('The library index was damaged, so a new one was made.')
            holder['client'].__exit__(None, None, None)
            assert lib.dismissed == ['index-rebuilt']

    asyncio.run(_run())


# ---- G2: with repair off, a file that was not verified is never opened read-write

def test_with_repair_off_an_unchecked_index_is_not_opened_read_write(data, monkeypatch):
    make_index(data / 'index.sqlite', rows=3)
    (data / 'index.sqlite-wal').write_bytes(b'wal bytes')
    (data / 'index.sqlite-shm').write_bytes(b'shm bytes')
    before = {p.name: p.read_bytes() for p in data.iterdir() if p.name.startswith('index.sqlite')}
    opened = []
    monkeypatch.setattr(Index, '_probe', lambda self: ('unknown', 'database is locked'))
    monkeypatch.setattr(Index, '_open_checked', lambda self, check=True: opened.append(check))
    with pytest.raises(index_mod.IndexDamaged, match='could not be checked'):
        Index(data / 'index.sqlite', repair=False)
    assert opened == []
    after = {p.name: p.read_bytes() for p in data.iterdir() if p.name.startswith('index.sqlite')}
    assert after == before


def test_with_repair_off_a_missing_index_is_made_as_before(data):
    ix = Index(data / 'index.sqlite', repair=False)
    try:
        assert (data / 'index.sqlite').exists() and ix.all_files() == []
    finally:
        ix.close()


def test_with_repair_on_an_unchecked_index_is_opened_read_write_as_before(data, monkeypatch):
    make_index(data / 'index.sqlite', rows=3)
    opened = []
    real = Index._open_checked
    monkeypatch.setattr(Index, '_probe', lambda self: ('unknown', 'database is locked'))
    monkeypatch.setattr(Index, '_open_checked', lambda self, check=True: (opened.append(check), real(self, check))[1])
    ix = Index(data / 'index.sqlite')
    try:
        assert opened == [True] and len(ix.all_files()) == 3
    finally:
        ix.close()
