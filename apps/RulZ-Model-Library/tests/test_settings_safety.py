"""B1: a settings file that could not be read never leads to files being removed for good, and is never overwritten.

Every Library here uses the conftest isolation (temp data folder, temp holding folders) and stubbed folder detection.
The automatic emptying is turned on where a test says so."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from rulz_model_library import config, fsops, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.index import Index
from rulz_model_library.service import Library

IS_WINDOWS = sys.platform.startswith('win')


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


@pytest.fixture
def detected(monkeypatch):
    """Folder detection never looks at this PC: it answers from this list and records each call."""
    state: dict[str, Any] = {'roots': [], 'calls': 0}

    def detect(s, wsl=True, cancel=None):
        state['calls'] += 1
        return list(state['roots'])

    monkeypatch.setattr(sources, 'detect_roots', detect)
    monkeypatch.setattr(config, 'READ_RETRY_DELAY', 0.01, raising=False)
    return state


@pytest.fixture
def data(tmp_path):
    d = config.data_dir()  # conftest: a temp folder
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def models(tmp_path):
    m = tmp_path / 'models'
    m.mkdir()
    return m


def held_entry(models: Path, name: str, age_days: float) -> str:
    """A real held entry in the temp Windows holding folder, made to look age_days old."""
    hold = Path(os.environ['RULZ_ML_HOLDING_WIN'])
    p = models / name
    p.write_bytes(b'old ' + name.encode())
    st = os.stat(p)
    r = fsops.run_op({'op': 'hold', 'side': 'win', 'path': str(p), 'holding': str(hold), 'root_id': 'win-a',
                      'reason': 'delete', 'roots': [str(models)], 'expect_size': st.st_size,
                      'expect_mtime': st.st_mtime})
    jp = hold / (r['id'] + '.json')
    j = json.loads(jp.read_text())
    j['held_at'] = time.time() - age_days * 86400
    jp.write_text(json.dumps(j))
    return r['id']


def still_held(entry_id: str) -> bool:
    return (Path(os.environ['RULZ_ML_HOLDING_WIN']) / entry_id).exists()


def auto_empty_threads() -> list:
    return [t for t in threading.enumerate() if t.name == 'ml-auto-empty']


def settle(lib: Library) -> None:
    """Let the startup, a first start and an auto-empty that was started finish."""
    wait_until(lambda: lib._ready.is_set())
    if lib._init_thread is not None:
        lib._init_thread.join(10)
    wait_until(lambda: not auto_empty_threads())
    wait_until(lambda: not lib.action_status()['running'])
    time.sleep(0.3)


def root_dict(models: Path) -> dict:
    return {'id': 'win-a', 'label': 'Models', 'side': 'win', 'path': str(models), 'kind': 'custom'}


@contextmanager
def unreadable(path: Path):
    """The file exists, but every open for reading fails with PermissionError while this runs."""
    if IS_WINDOWS:
        import msvcrt
        fd = os.open(str(path), os.O_RDWR | os.O_BINARY)
        size = max(os.path.getsize(path), 1)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, size)  # a locked range refuses reads through any other handle
        try:
            yield
        finally:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, size)
            os.close(fd)
    else:
        if os.geteuid() == 0:
            pytest.skip('root can read a file without read permission')
        mode = path.stat().st_mode
        os.chmod(path, 0)
        try:
            yield
        finally:
            os.chmod(path, mode)


# ---- a. a damaged file: nothing removed, the file untouched

def test_a_damaged_settings_file_empties_nothing_and_stays_as_it_is(data, models, detected, monkeypatch):
    old = held_entry(models, 'old.safetensors', 40)
    bad = b'{"roots": [ this is not json'
    (data / 'settings.json').write_bytes(bad)
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib = Library(data_dir=data)
    try:
        settle(lib)
        assert still_held(old)
        assert (data / 'settings.json').read_bytes() == bad
        assert not list(data.glob('settings.json.broken-*'))
        assert detected['calls'] == 0  # no first-start detection either
        st = lib.settings_status()
        assert st['state'] == 'damaged' and st['problem'] is True
        assert lib.roots() == []
    finally:
        lib.close()
    assert (data / 'settings.json').read_bytes() == bad


# ---- b. an unreadable file: the same, and saving is refused

def test_b_an_unreadable_settings_file_empties_nothing_and_refuses_to_save(data, models, detected, monkeypatch):
    old = held_entry(models, 'old.safetensors', 40)
    good = (json.dumps({'roots': [root_dict(models)], 'holding_days': 30}) + '\n').encode()
    path = data / 'settings.json'
    path.write_bytes(good)
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    with unreadable(path):
        lib = Library(data_dir=data)
        try:
            settle(lib)
            assert still_held(old)
            assert lib.settings_status()['state'] == 'unreadable'
            with pytest.raises(ValueError):
                lib.update_settings(dark=False)
            with pytest.raises(ValueError):
                lib.settings_reset()  # the file is in use: no way out but closing the other program
            with pytest.raises(ValueError):
                lib.settings_use_backup()
        finally:
            lib.close()
    assert path.read_bytes() == good
    assert not list(data.glob('settings.json.broken-*'))


# ---- c. a damaged file with a clean backup

def test_c_damaged_file_with_a_clean_backup_empties_nothing_and_the_backup_can_be_used(data, models, detected,
                                                                                    monkeypatch):
    old = held_entry(models, 'old.safetensors', 40)
    bad = b'\x00\x00garbage'
    backup = (json.dumps({'roots': [root_dict(models)], 'holding_days': 14}, indent=2) + '\n').encode()
    (data / 'settings.json').write_bytes(bad)
    (data / 'settings.json.bak').write_bytes(backup)
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib = Library(data_dir=data)
    try:
        settle(lib)
        assert still_held(old)
        st = lib.settings_status()
        assert st['state'] == 'damaged' and st['backup_at'] is not None
        assert st['backup_roots'] == 1 and st['backup_holding_days'] == 14
        lib.settings_use_backup()
        assert (data / 'settings.json').read_bytes() == backup
        broken = list(data.glob('settings.json.broken-*'))
        assert len(broken) == 1 and broken[0].read_bytes() == bad
        assert lib.settings_status()['resolved'] == 'backup'
        # one way out per run: the second is refused (it would move the good file aside)
        with pytest.raises(ValueError):
            lib.settings_reset()
        with pytest.raises(ValueError):
            lib.settings_use_backup()
        assert lib.roots() == []  # nothing is adopted in this process: the next start reads the file
        time.sleep(0.3)
        assert still_held(old)
    finally:
        lib.close()
    assert (data / 'settings.json').read_bytes() == backup


# ---- d. a holding_days the app does not accept: never, not 30

def test_d_holding_days_as_text_is_invalid_reads_as_never_and_empties_nothing(data, models, detected, monkeypatch):
    old = held_entry(models, 'old.safetensors', 40)
    (data / 'settings.json').write_text(json.dumps({'roots': [root_dict(models)], 'holding_days': '0',
                                                    'hash_auto': False}))
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib = Library(data_dir=data)
    try:
        time.sleep(1.0)  # the old code empties within this time
        assert still_held(old)
        assert lib.settings().holding_days == 0
        settle(lib)
        s, st = config.read_settings(data)
        assert st.state == 'invalid' and st.invalid_fields == ['holding_days'] and s.holding_days == 0
        st = lib.settings_status()
        assert st['state'] == 'invalid' and st['problem'] is False and st['invalid_fields'] == ['holding_days']
        assert [r.id for r in lib.roots()] == ['win-a']  # the rest of the settings work
        lib.update_settings(holding_days=7)  # usable and changeable
        assert json.loads((data / 'settings.json').read_text())['holding_days'] == 7
    finally:
        lib.close()


def test_d2_out_of_range_and_wrong_types_are_invalid_but_unknown_and_absent_keys_are_fine(data):
    (data / 'settings.json').write_text(json.dumps({'port': 70000, 'dark': 'yes', 'holding_days': 99999,
                                                    'roots': [], 'something_new': 1}))
    s, st = config.read_settings(data)
    assert st.state == 'invalid' and sorted(st.invalid_fields) == ['dark', 'holding_days', 'port']
    assert s.port == 8785 and s.dark is True and s.holding_days == 0
    (data / 'settings.json').write_text(json.dumps({'something_new': 1}))
    s, st = config.read_settings(data)
    assert st.state == 'ok' and s.holding_days == 30


# ---- e. a missing file: first start as before, but no emptying in that run

def test_e_missing_file_first_start_saves_detected_folders_and_empties_nothing(data, models, detected, monkeypatch):
    old = held_entry(models, 'old.safetensors', 40)
    detected['roots'] = [Root('win-llm', 'LLM', 'win', str(models), 'llm')]
    assert not (data / 'settings.json').exists()
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib = Library(data_dir=data)
    try:
        wait_until(lambda: (data / 'settings.json').exists())
        saved = json.loads((data / 'settings.json').read_text())
        assert [r['id'] for r in saved['roots']] == ['win-llm']
        time.sleep(1.0)  # the old code empties within this time
        wait_until(lambda: not lib.scan_status()['running'])
        assert still_held(old)
        settle(lib)
        assert lib.settings_status()['state'] == 'missing' and lib.settings_status()['auto_empty'] is False
    finally:
        lib.close()


# ---- f. the owner's real file has no holding_days key: emptying runs as today

def test_f_a_clean_file_without_holding_days_still_empties_old_entries(data, models, detected, monkeypatch):
    old = held_entry(models, 'old.safetensors', 40)
    young = held_entry(models, 'young.safetensors', 2)
    (data / 'settings.json').write_text(json.dumps({'roots': [root_dict(models)], 'hash_auto': False}))
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib = Library(data_dir=data)
    try:
        wait_until(lambda: not still_held(old))
        settle(lib)
        assert still_held(young)
        assert lib.settings_status()['state'] == 'ok'
    finally:
        lib.close()


# ---- g. the backup

def test_g_save_leaves_a_backup_equal_to_the_file_and_a_clean_start_writes_one(data, models, detected):
    config.save_settings(Settings(port=9001), data)
    assert (data / 'settings.json.bak').read_bytes() == (data / 'settings.json').read_bytes()
    assert not list(data.glob('*.tmp'))
    (data / 'settings.json.bak').unlink()
    (data / 'settings.json').write_text(json.dumps({'roots': [root_dict(models)], 'hash_auto': False}))
    lib = Library(data_dir=data)
    try:
        assert (data / 'settings.json.bak').read_bytes() == (data / 'settings.json').read_bytes()
    finally:
        lib.close()


def test_g2_a_failed_backup_write_does_not_fail_the_save(data, monkeypatch):
    real = config._write_atomic

    def no_backup(path, raw):
        if path.name.endswith('.bak'):
            raise PermissionError('backup locked')
        return real(path, raw)

    monkeypatch.setattr(config, '_write_atomic', no_backup)
    config.save_settings(Settings(port=9002), data)
    assert json.loads((data / 'settings.json').read_text())['port'] == 9002


def test_g3_injected_settings_write_no_backup_and_a_problem_start_writes_none(data, models, detected):
    lib = Library(Settings(roots=[], hash_auto=False), data_dir=data)
    lib.close()
    assert not (data / 'settings.json.bak').exists()
    (data / 'settings.json').write_bytes(b'[1, 2]')  # JSON, but not an object
    lib = Library(data_dir=data)
    try:
        assert lib.settings_status()['state'] == 'damaged'
        assert not (data / 'settings.json.bak').exists()
    finally:
        lib.close()


# ---- h. a folder entry that cannot be read: settings problem

def test_h_a_root_without_a_path_is_a_settings_problem(data, models, detected, monkeypatch):
    old = held_entry(models, 'old.safetensors', 40)
    raw = json.dumps({'roots': [{'id': 'win-a', 'side': 'win', 'kind': 'custom'}], 'holding_days': 30}).encode()
    (data / 'settings.json').write_bytes(raw)
    detected['roots'] = [Root('win-llm', 'LLM', 'win', str(models), 'llm')]
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib = Library(data_dir=data)
    try:
        time.sleep(1.0)  # the old code detects, saves and empties within this time
        assert detected['calls'] == 0
        assert still_held(old)
        assert (data / 'settings.json').read_bytes() == raw
        assert lib.roots() == []
        settle(lib)
        st = lib.settings_status()
        assert st['state'] == 'invalid' and st['invalid_fields'] == ['roots'] and st['problem'] is True
    finally:
        lib.close()
    assert (data / 'settings.json').read_bytes() == raw


def test_h2_roots_that_are_not_a_list_are_a_settings_problem(data):
    (data / 'settings.json').write_text(json.dumps({'roots': {'id': 'x'}}))
    _s, st = config.read_settings(data)
    assert st.state == 'invalid' and st.invalid_fields == ['roots'] and st.problem


# ---- i. start with default settings

def test_i_reset_keeps_the_bad_file_and_writes_holding_days_zero(data, detected):
    bad = b'{"port": 8785,'
    (data / 'settings.json').write_bytes(bad)
    lib = Library(data_dir=data)
    try:
        assert lib.settings_status()['backup_at'] is None
        with pytest.raises(ValueError):
            lib.settings_use_backup()  # no backup to use
        lib.settings_reset()
        broken = list(data.glob('settings.json.broken-*'))
        assert len(broken) == 1 and broken[0].read_bytes() == bad
        assert json.loads((data / 'settings.json').read_text()) == {'holding_days': 0}
        assert lib.settings_status()['resolved'] == 'reset'
    finally:
        lib.close()
    s, st = config.read_settings(data)
    assert st.state == 'ok' and s.holding_days == 0 and s.roots == []


def test_i2_a_broken_name_never_overwrites_an_earlier_one(data, monkeypatch):
    monkeypatch.setattr(config.time, 'strftime', lambda fmt, *a: '20261208-120000')
    for n in range(3):
        (data / 'settings.json').write_bytes(b'bad %d' % n)
        config.settings_reset(data)
    kept = sorted(p.read_bytes() for p in data.glob('settings.json.broken-*'))
    assert kept == [b'bad 0', b'bad 1', b'bad 2']


# ---- j. exists but cannot be opened: unreadable, never missing

def test_j_a_file_that_refuses_to_open_is_unreadable_not_missing(data):
    path = data / 'settings.json'
    path.write_text('{}')
    with unreadable(path):
        _s, st = config.read_settings(data)
    assert st.state == 'unreadable' and st.detail


def test_j2_read_settings_changes_nothing(data):
    (data / 'settings.json').write_bytes(b'not json')
    before = sorted(p.name for p in data.iterdir())
    for _ in range(2):
        _s, st = config.read_settings(data)
        assert st.state == 'damaged'
    assert config.load_settings(data) == Settings()
    assert sorted(p.name for p in data.iterdir()) == before


# ---- the settings problem changes nothing at all

def test_the_settings_problem_refuses_every_writer_and_keeps_the_index(data, models, detected, monkeypatch):
    ix = Index(config.index_path(data))
    ix.upsert_file({'key': 'wsl:/m/a.safetensors', 'side': 'wsl', 'path': '/m/a.safetensors', 'name': 'a.safetensors',
                    'folder': '/m', 'root_id': 'wsl-x', 'root_label': 'X', 'rel': 'a.safetensors', 'size': 1,
                    'mtime': 1.0, 'format': 'safetensors', 'kind': 'lora', 'base_model': '', 'meta': {},
                    'tensors': 1, 'header_ok': True, 'error': '', 'is_link': False, 'real_path': '/m/a.safetensors',
                    'sig': 's', 'hf': None}, ix.begin_scan(['wsl-x']))
    ix.set_meta('wsl_distro', 'Old')
    ix.close()
    # the distro in use differs from the stored one: a normal start would drop the WSL rows
    monkeypatch.setattr(Library, '_auto_distro', staticmethod(lambda settings, cancel=None: 'New'))
    bad = b'{{{'
    (data / 'settings.json').write_bytes(bad)
    lib = Library(data_dir=data)
    try:
        settle(lib)
        refused = [
            lambda: lib.save_settings(Settings()),
            lambda: lib.update_settings(dark=False),
            lambda: lib.set_wsl_distro('Debian'),
            lambda: lib.set_root_enabled('win-a', False),
            lambda: lib.add_root('win', str(models)),
            lambda: lib.remove_root('wsl-x'),
            lambda: lib.add_detected_roots([Root('win-llm', 'LLM', 'win', str(models), 'llm')]),
            lambda: lib.rescan(),
            lambda: lib.start_hashing(),
            lambda: lib.civitai_lookup_all(),
            lambda: lib.civitai_lookup('wsl:/m/a.safetensors'),
            lambda: lib.detect_roots(),
            lambda: lib.delete('wsl:/m/a.safetensors'),
            lambda: lib.empty(['win|x|y']),
        ]
        for call in refused:
            with pytest.raises(ValueError, match='settings'):
                call()
        plan = lib.plan_action('delete', key='wsl:/m/a.safetensors')
        assert plan['ok'] is False and 'settings' in plan['refusal']
        assert lib._index.count_side('wsl') == 1 and lib._index.get_meta('wsl_distro') == 'Old'
        assert lib.scan_status()['running'] is False and lib.hash_status()['running'] is False
        assert all(h['expires_at'] is None for h in lib.held())
    finally:
        lib.close()
    assert (data / 'settings.json').read_bytes() == bad
    assert not (data / 'settings.json.bak').exists()


def test_the_invalid_state_notice_is_only_a_notice(data, models, detected):
    (data / 'settings.json').write_text(json.dumps({'roots': [root_dict(models)], 'dark': 'no', 'hash_auto': False}))
    lib = Library(data_dir=data)
    try:
        st = lib.settings_status()
        assert st['state'] == 'invalid' and st['problem'] is False and st['invalid_fields'] == ['dark']
        lib.set_root_enabled('win-a', False)  # works
    finally:
        lib.close()


# ---- the page

def test_the_page_shows_the_settings_problem_and_turns_the_settings_off(data, models, detected):
    from nicegui import ui
    from nicegui.testing import user_simulation

    from rulz_model_library.ui import ModelLibraryPage, theme

    (data / 'settings.json').write_bytes(b'{oops')
    (data / 'settings.json.bak').write_text(json.dumps({'roots': [root_dict(models)], 'holding_days': 14}))
    lib = Library(data_dir=data)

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
            await user.should_see('The settings file is damaged')
            await user.should_see('Nothing was removed or changed')
            await user.should_see('Use the backup from')
            await user.should_see('Start with default settings')
            page = holder['page']
            st = page.settings_tab
            assert st._add_button.enabled is False and st._detect_button.enabled is False
            assert st._holding_days_input.enabled is False and st._hash_auto_switch.enabled is False
            assert page._rescan_btn.enabled is False and page._hash_btn.enabled is False
            holder['client'].__enter__()
            await page._settings_way_out('backup')
            page.poll_status()
            await user.should_see('Restart RulZ Model Library')
            holder['client'].__exit__(None, None, None)

    try:
        asyncio.run(_run())
    finally:
        lib.close()
    assert json.loads((data / 'settings.json').read_text())['holding_days'] == 14


@pytest.mark.parametrize('status, expect, absent', [
    ({'state': 'invalid', 'invalid_fields': ['holding_days', 'dark'], 'problem': False},
     ['could not be read: days to keep deleted files, theme',
      'except that deleted files are now kept until you empty them', 'Settings tab'],
     ['Start with default settings', 'set back to their defaults']),
    ({'state': 'invalid', 'invalid_fields': ['port'], 'problem': False},
     ['could not be read: port', 'The app uses the defaults for them', 'change any setting on the Settings tab'],
     ['set back to their defaults']),
    ({'state': 'missing', 'invalid_fields': [], 'problem': True, 'backup_at': 1.0e9, 'backup_roots': 2,
      'backup_holding_days': 0},
     ['The settings file is missing, but a backup from', 'Use the backup from', 'Start with default settings'],
     ['The settings file is damaged']),
    ({'state': 'damaged', 'invalid_fields': [], 'problem': True, 'backup_at': None, 'index_damaged': True},
     ['The settings file is damaged',
      'The library index could not be checked or looks damaged; it was left as it is.'],
     ['The library index also looks damaged']),
    ({'state': 'unreadable', 'invalid_fields': [], 'problem': True, 'backup_at': 1.0e9},
     ['could not be opened', 'Close the other program', 'Nothing was removed or changed'],
     ['Start with default settings', 'Use the backup from']),
    ({'state': 'damaged', 'invalid_fields': [], 'problem': True, 'backup_at': None},
     ['The settings file is damaged', 'Start with default settings'], ['Use the backup from']),
    ({'state': 'invalid', 'invalid_fields': ['roots'], 'problem': True, 'backup_at': 1.0e9, 'backup_roots': 1,
      'backup_holding_days': 0},
     ['list of folders in the settings file', 'lists 1 folder and keeps deleted files until you empty them'], []),
])
def test_every_settings_banner_renders(status, expect, absent):
    from nicegui import ui
    from nicegui.testing import user_simulation

    from rulz_model_library.ui import ModelLibraryPage, theme
    from test_ui_pages import FakeLibrary

    class StatusLibrary(FakeLibrary):
        def settings_status(self) -> dict[str, Any]:
            return dict({'detail': '', 'backup_at': None, 'backup_roots': None, 'backup_holding_days': None,
                         'resolved': '', 'auto_empty': False}, **status)

        def notices(self) -> list[dict[str, Any]]:
            return []

    lib = StatusLibrary()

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
            for text in expect:
                await user.should_see(text)
            for text in absent:
                await user.should_not_see(text)
            page = holder['page']
            holder['client'].__enter__()
            if status['problem'] and status['state'] != 'unreadable':
                page._confirm_way_out('reset', lib.settings_status())
                await user.should_see('Start with default settings?')
                await user.should_see('Your folders are detected again, as on a first start.')
                if status.get('backup_at'):
                    page._confirm_way_out('backup', lib.settings_status())
                    await user.should_see('Use the backup?')
            if not status['problem']:
                page._close_notice('settings-invalid')
                page.poll_status()
                await user.should_not_see(expect[0])
            holder['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---- F1: a missing settings.json while a clean backup exists is a settings problem, not a first start

def test_f1_missing_file_with_a_clean_backup_is_inert(data, models, detected, monkeypatch):
    old = held_entry(models, 'old.safetensors', 40)
    backup = (json.dumps({'roots': [root_dict(models)], 'holding_days': 0}, indent=2) + '\n').encode()
    (data / 'settings.json.bak').write_bytes(backup)
    detected['roots'] = [Root('win-llm', 'LLM', 'win', str(models), 'llm')]
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib = Library(data_dir=data)
    try:
        time.sleep(1.0)  # the old code detects, saves (and overwrites the backup) within this time
        assert detected['calls'] == 0
        assert not (data / 'settings.json').exists()
        assert (data / 'settings.json.bak').read_bytes() == backup
        assert still_held(old)
        settle(lib)
        st = lib.settings_status()
        assert st['state'] == 'missing' and st['problem'] is True and st['backup_roots'] == 1
        lib.settings_use_backup()
        assert (data / 'settings.json').read_bytes() == backup
        assert not list(data.glob('settings.json.broken-*'))  # there was nothing to keep aside
        assert still_held(old)
    finally:
        lib.close()


def test_f1_missing_file_with_a_clean_backup_can_start_with_defaults(data, detected):
    (data / 'settings.json.bak').write_text(json.dumps({'roots': [], 'holding_days': 9}))
    lib = Library(data_dir=data)
    try:
        assert lib.settings_status()['problem'] is True
        lib.settings_reset()
        assert json.loads((data / 'settings.json').read_text()) == {'holding_days': 0}
        assert not list(data.glob('settings.json.broken-*'))
    finally:
        lib.close()


# ---- G1: a missing settings.json with ANY backup file is a settings problem (a backup proves it is not new)

def unusable_backup_library(data, models, detected, monkeypatch, kind):
    """No settings.json; a backup that is damaged, invalid, or cannot be read now. Returns (lib, backup bytes)."""
    raw = {'damaged': b'{not json', 'invalid': json.dumps({'roots': [], 'holding_days': -1}).encode(),
           'unreadable': json.dumps({'roots': [], 'holding_days': 5}).encode()}[kind]
    bak = data / 'settings.json.bak'
    bak.write_bytes(raw)
    if kind == 'unreadable':
        real = config._read_bytes

        def held(path):
            if Path(path).name == 'settings.json.bak':
                raise PermissionError(13, 'in use by another program')
            return real(path)

        monkeypatch.setattr(config, '_read_bytes', held)
    detected['roots'] = [Root('win-llm', 'LLM', 'win', str(models), 'llm')]
    return Library(data_dir=data), raw


@pytest.mark.parametrize('kind', ['damaged', 'invalid', 'unreadable'])
def test_g1_missing_file_with_an_unusable_backup_is_inert(data, models, detected, monkeypatch, kind):
    lib, raw = unusable_backup_library(data, models, detected, monkeypatch, kind)
    try:
        assert lib._init_thread is None  # no first-start detection was started
        st = lib.settings_status()
        assert st['state'] == 'missing' and st['problem'] is True
        assert st['backup_exists'] is True and st['backup_at'] is None
        assert st['backup_state'] == ('unreadable' if kind == 'unreadable' else kind)
        assert detected['calls'] == 0
        assert not (data / 'settings.json').exists()
        assert (data / 'settings.json.bak').read_bytes() == raw
    finally:
        lib.close()


def test_g1_reset_keeps_the_unusable_backup_aside_and_the_next_start_is_normal(data, models, detected,
                                                                               monkeypatch):
    old = held_entry(models, 'old.safetensors', 40)
    lib, raw = unusable_backup_library(data, models, detected, monkeypatch, 'damaged')
    try:
        lib.settings_reset()
    finally:
        lib.close()
    assert json.loads((data / 'settings.json').read_text()) == {'holding_days': 0}
    assert config.read_settings(data)[1].state == 'ok'
    kept = list(data.glob('settings.json.bak.broken-*'))
    assert len(kept) == 1 and kept[0].read_bytes() == raw
    assert (data / 'settings.json.bak').read_bytes() == raw  # H2: a copy is kept; the backup keeps its own name
    # The next start: settings.json read ok, so automatic emptying may run (the rule: only when settings.json itself
    # read cleanly at start), but holding_days 0 keeps deleted files until they are emptied by hand.
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib2 = Library(data_dir=data)
    try:
        settle(lib2)
        st = lib2.settings_status()
        assert st['problem'] is False and st['auto_empty'] is True
        assert detected['calls'] == 1
        assert [r['id'] for r in json.loads((data / 'settings.json').read_text())['roots']] == ['win-llm']
        assert json.loads((data / 'settings.json').read_text())['holding_days'] == 0
        assert still_held(old)
        wait_until(lambda: not lib2.scan_status()['running'])
    finally:
        lib2.close()


def test_g1_use_backup_refuses_an_unusable_backup_and_changes_nothing(data, models, detected, monkeypatch):
    lib, raw = unusable_backup_library(data, models, detected, monkeypatch, 'damaged')
    try:
        before = sorted(p.name for p in data.iterdir() if p.name != 'app.log')
        with pytest.raises(ValueError):
            lib.settings_use_backup()
        assert sorted(p.name for p in data.iterdir() if p.name != 'app.log') == before
        assert (data / 'settings.json.bak').read_bytes() == raw
        assert lib.settings_status()['resolved'] == ''
    finally:
        lib.close()


def test_g1_a_reset_that_fails_leaves_the_unusable_backup_in_place(data, models, detected, monkeypatch):
    """The new settings.json is written before the backup is moved aside. A reset that fails must not leave the folder
    with neither file: the next start would then be a first start with the 30-day default."""
    lib, raw = unusable_backup_library(data, models, detected, monkeypatch, 'damaged')
    try:
        def refuse(folder, new):
            raise OSError(28, 'No space left on device')

        monkeypatch.setattr(config, '_replace_bad_file', refuse)
        with pytest.raises(OSError):
            lib.settings_reset()
        assert (data / 'settings.json.bak').read_bytes() == raw
        assert not list(data.glob('settings.json.bak.broken-*'))
        assert not list(data.glob('*.broken-*'))  # H2: the copy made first is removed again
        assert not (data / 'settings.json').exists()
        assert lib.settings_status()['resolved'] == ''
        assert config.read_settings(data)[1].problem is True  # the next start is still a settings problem
    finally:
        lib.close()


# ---- F4: an invalid file is never saved by itself

def test_f4_an_invalid_file_with_no_folders_is_not_rewritten_by_first_start_detection(data, models, detected):
    raw = json.dumps({'port': 'bad'}).encode()
    bak = json.dumps({'roots': [], 'holding_days': 0}).encode()
    (data / 'settings.json').write_bytes(raw)
    (data / 'settings.json.bak').write_bytes(bak)
    detected['roots'] = [Root('win-llm', 'LLM', 'win', str(models), 'llm')]
    lib = Library(data_dir=data)
    try:
        assert lib._init_thread is None  # the first-start thread was never started
        wait_until(lambda: lib._ready.is_set())
        assert detected['calls'] == 0
        assert (data / 'settings.json').read_bytes() == raw
        assert (data / 'settings.json.bak').read_bytes() == bak
        assert lib.settings_status()['state'] == 'invalid'
        found = lib.detect_roots()  # by hand it still works and saves
        assert detected['calls'] == 1
        assert lib.add_detected_roots(found) == 1
        assert [r['id'] for r in json.loads((data / 'settings.json').read_text())['roots']] == ['win-llm']
    finally:
        lib.close()


# ---- F5: an invalid holding_days can be confirmed as 0 on the Settings tab

def test_f5_confirming_zero_days_rewrites_an_invalid_file(data, models, detected):
    from nicegui import ui
    from nicegui.testing import user_simulation

    from rulz_model_library.ui import settings_tab, theme

    (data / 'settings.json').write_text(json.dumps({'roots': [root_dict(models)], 'holding_days': 'x',
                                                    'hash_auto': False}))
    lib = Library(data_dir=data)

    async def _run() -> None:
        async with user_simulation() as user:
            theme.setup()
            holder: dict[str, Any] = {}

            @ui.page('/')
            def _p() -> None:
                tab = settings_tab.SettingsTab(lib, theme.PageLook(lib))
                holder['tab'] = tab
                holder['client'] = ui.context.client
                tab.build()

            await user.open('/')
            tab = holder['tab']
            holder['client'].__enter__()
            assert tab._holding_days_input.value == 0
            await tab._save_holding_days()  # the user presses Enter on the unchanged 0
            holder['client'].__exit__(None, None, None)

    try:
        asyncio.run(_run())
        assert json.loads((data / 'settings.json').read_text())['holding_days'] == 0
        assert config.read_settings(data)[1].state == 'ok'
    finally:
        lib.close()


# ---- F7: the way out cleans up after itself and waits for a file held a moment

def test_f7_a_failed_write_leaves_no_temp_file_and_changes_nothing(data, monkeypatch):
    bad = b'{bad'
    (data / 'settings.json').write_bytes(bad)
    (data / 'settings.json.bak').write_text(json.dumps({'holding_days': 3}))

    def full(fd):
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(config.os, 'fsync', full)
    with pytest.raises(OSError):
        config.settings_use_backup(data)
    assert (data / 'settings.json').read_bytes() == bad
    assert not list(data.glob('*.new')) and not list(data.glob('settings.json.broken-*'))


def test_f7_a_replace_refused_twice_then_allowed_succeeds(data, monkeypatch):
    (data / 'settings.json').write_bytes(b'{bad')
    backup = json.dumps({'holding_days': 3}).encode()
    (data / 'settings.json.bak').write_bytes(backup)
    real = os.replace
    calls = {'n': 0}

    def busy(src, dst):
        calls['n'] += 1
        if calls['n'] <= 2:
            raise PermissionError('held by a scanner')
        return real(src, dst)

    monkeypatch.setattr(config.os, 'replace', busy)
    config.settings_use_backup(data)
    assert (data / 'settings.json').read_bytes() == backup
    assert len(list(data.glob('settings.json.broken-*'))) == 1
    assert not list(data.glob('*.new'))


NO_FILE = 'There is no settings file now, so nothing is kept aside.'
NO_FILE_BACKUP_KEPT = 'There is no settings file now. A copy of its backup is kept as settings.json.bak.broken-<date>.'
DAMAGED_KEPT = 'The damaged settings file is kept next to it as settings.json.broken-<date>.'
CURRENT_KEPT = 'The current settings file is kept next to it as settings.json.broken-<date>.'
ITS_BACKUP_KEPT = 'A copy of its backup is kept as settings.json.bak.broken-<date>.'


# (state, backup_at, backup_exists, lines in the "Use the backup" dialog (None: not offered), lines in the reset one)
@pytest.mark.parametrize('state, backup_at, backup_exists, backup_lines, reset_lines', [
    ('missing', 1.0e9, True, [NO_FILE], [NO_FILE_BACKUP_KEPT]),
    ('missing', None, True, None, [NO_FILE_BACKUP_KEPT]),
    ('damaged', 1.0e9, True, [DAMAGED_KEPT], [DAMAGED_KEPT, ITS_BACKUP_KEPT]),
    ('damaged', None, True, None, [DAMAGED_KEPT, ITS_BACKUP_KEPT]),
    ('damaged', None, False, None, [DAMAGED_KEPT]),
    ('invalid', 1.0e9, True, [CURRENT_KEPT], [CURRENT_KEPT, ITS_BACKUP_KEPT]),
])
def test_the_confirm_texts_fit_the_case(state, backup_at, backup_exists, backup_lines, reset_lines):
    from nicegui import ui
    from nicegui.testing import user_simulation

    from rulz_model_library.ui import ModelLibraryPage, theme
    from test_ui_pages import FakeLibrary

    status = {'state': state, 'invalid_fields': ['roots'] if state == 'invalid' else [], 'problem': True,
              'backup_at': backup_at, 'backup_roots': 1 if backup_at else None,
              'backup_holding_days': 3 if backup_at else None, 'detail': '', 'resolved': '', 'auto_empty': False,
              'index_damaged': False, 'backup_exists': backup_exists,
              'backup_state': ('ok' if backup_at else 'damaged') if backup_exists else 'none', 'rewritten': False}
    every_line = {NO_FILE, NO_FILE_BACKUP_KEPT, DAMAGED_KEPT, CURRENT_KEPT, ITS_BACKUP_KEPT}

    class StatusLibrary(FakeLibrary):
        def settings_status(self) -> dict[str, Any]:
            return dict(status)

        def notices(self) -> list[dict[str, Any]]:
            return []

    lib = StatusLibrary()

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
            client = holder['client']
            client.__enter__()
            for which, title, lines in (('backup', 'Use the backup?', backup_lines),
                                        ('reset', 'Start with default settings?', reset_lines)):
                if lines is None:  # the page does not offer this way out
                    continue
                holder['page']._confirm_way_out(which, lib.settings_status())
                dialogs = [e for e in client.elements.values() if isinstance(e, ui.dialog)]
                assert len(dialogs) == 1, which
                texts = [e.text for e in dialogs[0].descendants() if isinstance(e, ui.label)]
                assert title in texts, which
                for line in lines:
                    assert texts.count(line) == 1, (which, line)  # this dialog has the line
                assert not [t for t in texts if t in every_line - set(lines)], which  # and none of the others
                if state != 'damaged':
                    assert not any('damaged settings file' in t for t in texts), which
                dialogs[0].close()
                dialogs[0].delete()
            client.__exit__(None, None, None)

    asyncio.run(_run())


# ---- G1: the banner for a missing file whose backup cannot be used

@pytest.mark.parametrize('state, backup_state, advice', [('missing', 'damaged', False),
                                                        ('missing', 'unreadable', True),
                                                        ('damaged', 'unreadable', True),
                                                        ('damaged', 'damaged', False)])
def test_g1_the_banner_for_an_unusable_backup_offers_only_defaults(state, backup_state, advice):
    from nicegui import ui
    from nicegui.testing import user_simulation

    from rulz_model_library.ui import ModelLibraryPage, theme
    from test_ui_pages import FakeLibrary

    status = {'state': state, 'invalid_fields': [], 'problem': True, 'backup_at': None, 'backup_roots': None,
              'backup_holding_days': None, 'detail': '', 'resolved': '', 'auto_empty': False,
              'index_damaged': False, 'backup_exists': True, 'backup_state': backup_state, 'rewritten': False}

    class StatusLibrary(FakeLibrary):
        def settings_status(self) -> dict[str, Any]:
            return dict(status)

        def notices(self) -> list[dict[str, Any]]:
            return []

    lib = StatusLibrary()

    async def _run() -> None:
        async with user_simulation() as user:
            theme.setup()

            @ui.page('/')
            def _p() -> None:
                ModelLibraryPage(lib).build()

            await user.open('/')
            if state == 'missing':
                await user.should_see('The settings file is missing, and its backup could not be read.')
            else:
                await user.should_see('The settings file is damaged and could not be read.')
            await user.should_see('Start with default settings')
            await user.should_not_see('Use the backup')
            if advice:
                await user.should_see('The backup could not be opened; another program may be using it.')
                await user.should_see('Close the other program')
            else:
                await user.should_not_see('The backup could not be opened')
                await user.should_not_see('Close the other program')

    asyncio.run(_run())


# ---- G3: a save in this run counts for every page, not per Settings tab

def test_g3_the_days_confirmation_is_per_run(data, models, detected):
    from types import SimpleNamespace

    from rulz_model_library.ui import settings_tab

    (data / 'settings.json').write_text(json.dumps({'roots': [root_dict(models)], 'holding_days': 'x',
                                                    'hash_auto': False}))
    lib = Library(data_dir=data)
    try:
        tab = SimpleNamespace(library=lib)  # what a new Settings tab (a reloaded page) looks at
        assert lib.settings_status()['rewritten'] is False
        assert settings_tab.SettingsTab._holding_days_invalid(tab) is True
        lib.update_settings(holding_days=0)
        st = lib.settings_status()
        assert st['rewritten'] is True
        assert st['state'] == 'invalid' and st['invalid_fields'] == ['holding_days']  # as read at start
        assert settings_tab.SettingsTab._holding_days_invalid(SimpleNamespace(library=lib)) is False
    finally:
        lib.close()


# ---- G4: no hard links on this file system and no settings.json: nothing to keep, the way out works

def test_g4_reset_without_hard_links_and_without_a_settings_file(data, monkeypatch):
    def refused(src, dst):
        raise PermissionError(1, 'hard links are not supported here')

    monkeypatch.setattr(config.os, 'link', refused)
    assert config.settings_reset(data) is None
    assert json.loads((data / 'settings.json').read_text()) == {'holding_days': 0}
    assert not list(data.glob('settings.json.broken-*'))


# ---- H1: a link whose target is missing is not "no file"

def dangling_link(link: Path, target: Path) -> None:
    try:
        os.symlink(str(target), str(link))
    except (OSError, NotImplementedError) as e:
        pytest.skip('this platform refuses to create a symlink here: %s' % e)
    assert os.path.lexists(link) and not link.exists()


def test_h1_a_backup_that_links_to_nothing_is_unreadable_not_absent(data, models, detected):
    dangling_link(data / 'settings.json.bak', data / 'gone.json')
    detected['roots'] = [Root('win-llm', 'LLM', 'win', str(models), 'llm')]
    st = config.read_settings(data)[1]
    assert st.state == 'missing' and st.backup_state == 'unreadable' and st.problem is True
    lib = Library(data_dir=data)
    try:
        assert lib._init_thread is None and detected['calls'] == 0
        assert lib.settings_status()['problem'] is True
        assert not (data / 'settings.json').exists()
    finally:
        lib.close()


def test_h1_a_settings_file_that_links_to_nothing_is_unreadable(data, detected):
    dangling_link(data / 'settings.json', data / 'gone.json')
    assert config.read_settings(data)[1].state == 'unreadable'


# ---- H2: "Start with default settings" keeps a copy of whatever backup exists, and the backup keeps its name

def broken_copies(data: Path) -> list[Path]:
    return sorted(data.glob('settings.json.bak.broken-*'))


def test_h2_reset_with_a_clean_backup_keeps_a_copy_and_the_next_start_keeps_it(data, models, detected):
    backup = json.dumps({'roots': [root_dict(models)], 'holding_days': 9}).encode()
    (data / 'settings.json.bak').write_bytes(backup)
    lib = Library(data_dir=data)
    try:
        lib.settings_reset()
    finally:
        lib.close()
    assert (data / 'settings.json.bak').read_bytes() == backup
    copies = broken_copies(data)
    assert len(copies) == 1 and copies[0].read_bytes() == backup
    assert json.loads((data / 'settings.json').read_text()) == {'holding_days': 0}
    lib2 = Library(data_dir=data)  # the next start: ensure_backup replaces settings.json.bak (temp file + replace)
    try:
        settle(lib2)
        assert lib2.settings_status()['state'] == 'ok'
        assert (data / 'settings.json.bak').read_bytes() == (data / 'settings.json').read_bytes()
        assert copies[0].read_bytes() == backup  # a hard-linked copy keeps the old bytes
    finally:
        lib2.close()


def test_h2_a_backup_held_at_start_and_free_at_the_click_is_kept(data, models, detected, monkeypatch):
    real = config._read_bytes
    lib, raw = unusable_backup_library(data, models, detected, monkeypatch, 'unreadable')
    try:
        assert lib.settings_status()['backup_state'] == 'unreadable'
        monkeypatch.setattr(config, '_read_bytes', real)  # the other program let go of it
        lib.settings_reset()
    finally:
        lib.close()
    copies = broken_copies(data)
    assert len(copies) == 1 and copies[0].read_bytes() == raw
    assert (data / 'settings.json.bak').read_bytes() == raw


def test_h2_a_backup_that_can_be_neither_linked_nor_read_refuses_and_changes_nothing(data, models, detected,
                                                                                     monkeypatch):
    real_link = os.link

    def no_link(src, dst, *a, **k):
        if Path(src).name == 'settings.json.bak':
            raise PermissionError(13, 'in use by another program')
        return real_link(src, dst, *a, **k)

    lib, raw = unusable_backup_library(data, models, detected, monkeypatch, 'unreadable')
    monkeypatch.setattr(config.os, 'link', no_link)
    try:
        before = sorted(p.name for p in data.iterdir() if p.name != 'app.log')
        with pytest.raises(ValueError, match='could not be kept aside'):
            lib.settings_reset()
        assert sorted(p.name for p in data.iterdir() if p.name != 'app.log') == before
        assert not (data / 'settings.json').exists()
        assert (data / 'settings.json.bak').read_bytes() == raw
        assert not list(data.glob('*.broken-*'))
        st = lib.settings_status()
        assert st['resolved'] == '' and st['problem'] is True
    finally:
        lib.close()


def test_h2_without_hard_links_the_backup_is_copied_by_bytes(data, models, detected, monkeypatch):
    def refused(src, dst, *a, **k):
        raise PermissionError(1, 'hard links are not supported here')

    lib, raw = unusable_backup_library(data, models, detected, monkeypatch, 'damaged')
    monkeypatch.setattr(config.os, 'link', refused)
    try:
        lib.settings_reset()
    finally:
        lib.close()
    copies = broken_copies(data)
    assert len(copies) == 1 and copies[0].read_bytes() == raw
    assert os.stat(copies[0]).st_nlink == 1  # its own file, not a link
    assert (data / 'settings.json.bak').read_bytes() == raw


def test_h2_a_damaged_file_and_a_damaged_backup_are_both_kept(data, detected):
    (data / 'settings.json').write_bytes(b'{bad file')
    (data / 'settings.json.bak').write_bytes(b'{bad backup')
    lib = Library(data_dir=data)
    try:
        lib.settings_reset()
    finally:
        lib.close()
    kept_file = list(data.glob('settings.json.broken-*'))
    assert len(kept_file) == 1 and kept_file[0].read_bytes() == b'{bad file'
    copies = broken_copies(data)
    assert len(copies) == 1 and copies[0].read_bytes() == b'{bad backup'
    assert json.loads((data / 'settings.json').read_text()) == {'holding_days': 0}


def test_h2_a_backup_that_links_to_nothing_does_not_block_the_reset(data, detected):
    dangling_link(data / 'settings.json.bak', data / 'gone.json')
    lib = Library(data_dir=data)
    try:
        assert lib.settings_status()['problem'] is True
        lib.settings_reset()
    finally:
        lib.close()
    assert config.read_settings(data)[1].state == 'ok'
