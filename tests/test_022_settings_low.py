"""The two low items recorded in 0.2.1.

- a read-only settings.json on Windows: a way out ("Use the backup", "Start with default settings") works, and when it
  fails it leaves no extra copy behind;
- a repeated folder id in settings.json: still dropped without a problem, but the log and the Settings tab say so.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import stat
import sys

import pytest
from nicegui.testing import user_simulation

from rulz_model_library import config, sources
from rulz_model_library.service import Library

from test_ui_actions import _page
from test_ui_pages import FakeLibrary

WINDOWS = sys.platform.startswith('win')
BAD = b'{ this is not json'
GOOD = (json.dumps({'holding_days': 5, 'roots': []}, indent=2) + '\n').encode('utf-8')


def attrs(path) -> int:
    return os.stat(path).st_mode & stat.S_IWRITE


def make_readonly(path) -> None:
    os.chmod(path, stat.S_IREAD)


def unlock_all(folder) -> None:
    for p in folder.iterdir():
        try:
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass


def names(folder) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / 'cfg'
    d.mkdir()
    yield d
    unlock_all(d)


# ---------------------------------------------------------------- low item 1: a read-only settings.json

@pytest.mark.skipif(not WINDOWS, reason='the read-only attribute that blocks a replace is a Windows one')
def test_use_the_backup_works_on_a_read_only_settings_file(folder):
    (folder / 'settings.json').write_bytes(BAD)
    config._write_backup(folder, GOOD)
    make_readonly(folder / 'settings.json')
    kept = config.settings_use_backup(folder)
    assert (folder / 'settings.json').read_bytes() == GOOD
    assert kept.read_bytes() == BAD  # the bad file is kept next to it
    assert kept.name.startswith('settings.json.broken-')
    assert not attrs(kept), 'the kept copy has the read-only attribute the file had'
    assert attrs(folder / 'settings.json')  # the new file can be written by the app
    assert names(folder) == sorted(['settings.json', 'settings.json.bak', kept.name])


@pytest.mark.skipif(not WINDOWS, reason='the read-only attribute that blocks a replace is a Windows one')
def test_start_with_default_settings_works_on_a_read_only_settings_file(folder):
    (folder / 'settings.json').write_bytes(BAD)
    config._write_backup(folder, GOOD)
    make_readonly(folder / 'settings.json')
    kept = config.settings_reset(folder)
    assert json.loads((folder / 'settings.json').read_text()) == {'holding_days': 0}
    assert kept.read_bytes() == BAD
    # the backup is untouched, and a copy of it is kept as the reset always does
    assert (folder / 'settings.json.bak').read_bytes() == GOOD
    assert any(n.startswith('settings.json.bak.broken-') for n in names(folder))


@pytest.mark.skipif(not WINDOWS, reason='the read-only attribute that blocks a replace is a Windows one')
@pytest.mark.parametrize('way', ['backup', 'reset'])
def test_a_way_out_that_fails_leaves_no_extra_copy_and_the_file_as_it_was(folder, monkeypatch, way):
    (folder / 'settings.json').write_bytes(BAD)
    config._write_backup(folder, GOOD)
    make_readonly(folder / 'settings.json')
    before = names(folder)

    def refuse(src, dst):
        raise PermissionError(5, 'Access is denied')

    monkeypatch.setattr(config, '_replace_retrying', refuse)
    with pytest.raises(OSError):
        (config.settings_use_backup if way == 'backup' else config.settings_reset)(folder)
    assert names(folder) == before  # no settings.json.broken-<time>, no .new, no copy of the backup
    assert (folder / 'settings.json').read_bytes() == BAD
    assert not attrs(folder / 'settings.json')  # still read-only, as the user had it


@pytest.mark.skipif(not WINDOWS, reason='the read-only attribute that blocks a replace is a Windows one')
def test_the_library_way_out_works_with_a_read_only_file(folder):
    (folder / 'settings.json').write_bytes(BAD)
    config._write_backup(folder, GOOD)
    make_readonly(folder / 'settings.json')
    lib = Library(data_dir=folder)
    try:
        assert lib.settings_status()['problem'] is True
        lib.settings_use_backup()
        assert lib.settings_status()['resolved'] == 'backup'
        assert (folder / 'settings.json').read_bytes() == GOOD
    finally:
        lib.close()


class Stopped(BaseException):
    """Not an OSError: what an interrupt (Ctrl+C, a thread being stopped) looks like to the swap."""


@pytest.mark.parametrize('way', ['backup', 'reset'])
def test_a_swap_stopped_by_something_other_than_an_os_error_leaves_no_kept_copy(folder, monkeypatch, way):
    (folder / 'settings.json').write_bytes(BAD)
    config._write_backup(folder, GOOD)
    before = names(folder)

    def stop(src, dst):
        raise Stopped()

    with monkeypatch.context() as m:
        m.setattr(config, '_replace_retrying', stop)
        with pytest.raises(Stopped):
            (config.settings_use_backup if way == 'backup' else config.settings_reset)(folder)
    assert names(folder) == before  # no settings.json.broken-<time>, no copy of the backup, no .new
    assert (folder / 'settings.json').read_bytes() == BAD


@pytest.mark.parametrize('way', ['backup', 'reset'])
def test_a_swap_stopped_right_after_the_replace_keeps_the_old_settings(folder, monkeypatch, way):
    """The replace went through, then something stopped the swap before it returned: the kept copy is by then the
    only copy of the old settings.json, so it stays."""
    (folder / 'settings.json').write_bytes(BAD)
    config._write_backup(folder, GOOD)
    real = config._replace_retrying

    def replace_then_stop(src, dst):
        real(src, dst)
        raise Stopped()

    with monkeypatch.context() as m:
        m.setattr(config, '_replace_retrying', replace_then_stop)
        with pytest.raises(Stopped):
            (config.settings_use_backup if way == 'backup' else config.settings_reset)(folder)
    new = GOOD if way == 'backup' else (json.dumps({'holding_days': 0}, indent=2) + '\n').encode('utf-8')
    assert (folder / 'settings.json').read_bytes() == new  # the swap happened
    (kept,) = [p for p in folder.iterdir() if p.name.startswith('settings.json.broken-')]
    assert kept.read_bytes() == BAD  # and the old settings are still there
    assert (folder / 'settings.json.bak').read_bytes() == GOOD
    assert not [p for p in folder.iterdir() if p.name.endswith('.new')]


def test_a_writable_file_goes_the_old_way(folder):
    (folder / 'settings.json').write_bytes(BAD)
    config._write_backup(folder, GOOD)
    kept = config.settings_use_backup(folder)
    assert (folder / 'settings.json').read_bytes() == GOOD and kept.read_bytes() == BAD


def no_lift(name, real):
    """os.chmod that cannot clear the read-only attribute of the file called `name`."""
    def chmod(path, mode, *a, **k):
        if os.path.basename(str(path)) == name and mode & stat.S_IWRITE:
            raise PermissionError(5, 'Access is denied')
        return real(path, mode, *a, **k)
    return chmod


@pytest.mark.skipif(not WINDOWS, reason='the read-only attribute that blocks a replace is a Windows one')
@pytest.mark.parametrize('way', ['backup', 'reset'])
def test_a_read_only_file_whose_attribute_cannot_be_lifted_is_refused_before_anything_is_made(folder, monkeypatch,
                                                                                               way):
    (folder / 'settings.json').write_bytes(BAD)
    config._write_backup(folder, GOOD)
    make_readonly(folder / 'settings.json')
    before = names(folder)
    with monkeypatch.context() as m:
        m.setattr(config.os, 'chmod', no_lift('settings.json', os.chmod))
        with pytest.raises(ValueError, match='Nothing was changed'):
            (config.settings_use_backup if way == 'backup' else config.settings_reset)(folder)
    assert names(folder) == before  # no settings.json.broken-<time> (a read-only link of it could not be removed)
    assert (folder / 'settings.json').read_bytes() == BAD
    assert not attrs(folder / 'settings.json')  # as the user had it
    assert attrs(folder / 'settings.json.bak')


@pytest.mark.skipif(not WINDOWS, reason='the read-only attribute that blocks a replace is a Windows one')
@pytest.mark.parametrize('json_read_only', [False, True])
def test_a_reset_that_fails_with_a_read_only_backup_leaves_no_copy_of_it(folder, monkeypatch, json_read_only):
    (folder / 'settings.json').write_bytes(BAD)
    config._write_backup(folder, GOOD)
    make_readonly(folder / 'settings.json.bak')
    if json_read_only:
        make_readonly(folder / 'settings.json')
    before = names(folder)

    def refuse(src, dst):
        raise PermissionError(5, 'Access is denied')

    with monkeypatch.context() as m:
        m.setattr(config, '_replace_retrying', refuse)
        with pytest.raises(OSError):
            config.settings_reset(folder)
    assert names(folder) == before  # no settings.json.bak.broken-<time> left behind
    assert (folder / 'settings.json.bak').read_bytes() == GOOD
    assert not attrs(folder / 'settings.json.bak')  # read-only again, as the user had it
    assert bool(attrs(folder / 'settings.json')) is not json_read_only


@pytest.mark.skipif(not WINDOWS, reason='the read-only attribute that blocks a replace is a Windows one')
def test_a_read_only_backup_whose_attribute_cannot_be_lifted_refuses_the_reset(folder, monkeypatch):
    (folder / 'settings.json').write_bytes(BAD)
    config._write_backup(folder, GOOD)
    make_readonly(folder / 'settings.json.bak')
    before = names(folder)
    with monkeypatch.context() as m:
        m.setattr(config.os, 'chmod', no_lift('settings.json.bak', os.chmod))
        with pytest.raises(ValueError, match='Nothing was changed'):
            config.settings_reset(folder)
    assert names(folder) == before
    assert (folder / 'settings.json').read_bytes() == BAD
    assert not attrs(folder / 'settings.json.bak')


@pytest.mark.skipif(not WINDOWS, reason='the read-only attribute that blocks a replace is a Windows one')
def test_a_reset_with_a_read_only_backup_works_and_keeps_the_attribute(folder):
    (folder / 'settings.json').write_bytes(BAD)
    config._write_backup(folder, GOOD)
    make_readonly(folder / 'settings.json.bak')
    kept = config.settings_reset(folder)
    assert json.loads((folder / 'settings.json').read_text()) == {'holding_days': 0}
    assert kept.read_bytes() == BAD
    assert (folder / 'settings.json.bak').read_bytes() == GOOD
    assert not attrs(folder / 'settings.json.bak')  # as the user had it
    (copy,) = [p for p in folder.iterdir() if p.name.startswith('settings.json.bak.broken-')]
    assert copy.read_bytes() == GOOD


# ---------------------------------------------------------------- low item 2: a repeated folder id

def two_roots_same_id() -> bytes:
    roots = [{'id': 'win-llm', 'label': 'First', 'side': 'win', 'path': 'C:/a', 'kind': 'custom'},
             {'id': 'win-llm', 'label': 'Second', 'side': 'win', 'path': 'C:/b', 'kind': 'custom'},
             {'id': 'win-other', 'label': 'Other', 'side': 'win', 'path': 'C:/c', 'kind': 'custom'}]
    return json.dumps({'holding_days': 7, 'roots': roots}).encode('utf-8')


def test_a_repeated_id_is_dropped_as_before_and_still_no_problem(folder):
    (folder / 'settings.json').write_bytes(two_roots_same_id())
    s, st = config.read_settings(folder)
    assert [r.label for r in s.roots] == ['First', 'Other']  # the first one stays
    assert st.state == 'ok' and not st.problem and st.invalid_fields == []
    assert st.duplicate_roots == ['win-llm']


def test_no_repeated_id_means_no_note(folder):
    (folder / 'settings.json').write_text(json.dumps({'roots': []}))
    assert config.read_settings(folder)[1].duplicate_roots == []


@pytest.fixture
def no_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


def test_the_library_logs_the_dropped_id_and_offers_a_note_once(folder, caplog, no_detection):
    (folder / 'settings.json').write_bytes(two_roots_same_id())
    caplog.set_level(logging.WARNING, logger='rulz_model_library.service')
    lib = Library(data_dir=folder)
    try:
        assert any('win-llm' in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)
        st = lib.settings_status()
        assert st['duplicate_roots'] == ['win-llm'] and not st['problem'] and st['auto_empty']  # still no inert state
        assert lib.settings_notes() == ['A second folder with the id win-llm in settings.json was ignored.']
        lib.dismiss_notice('duplicate-roots')
        assert lib.settings_notes() == []
    finally:
        lib.close()


def test_a_save_rewrites_the_file_and_the_note_goes(folder, no_detection):
    (folder / 'settings.json').write_bytes(two_roots_same_id())
    lib = Library(data_dir=folder)
    try:
        assert lib.settings_notes()
        lib.update_settings(hash_auto=False)  # the file is now written from memory: the second folder is gone from it
        assert lib.settings_notes() == []
        assert [r['label'] for r in json.loads((folder / 'settings.json').read_text())['roots']] == ['First', 'Other']
    finally:
        lib.close()


def test_the_settings_tab_shows_the_note_and_it_can_be_closed():
    async def _run() -> None:
        lib = FakeLibrary()
        lib.notes = ['A second folder with the id win-llm in settings.json was ignored.']
        lib.settings_notes = lambda: list(lib.notes)
        lib.dismiss_notice = lambda nid: (lib.dismissed.append(nid), lib.notes.clear())
        lib.dismissed = []
        async with user_simulation() as user:
            h = await _page(user, lib)
            texts = [e.text for e in h['client'].elements.values() if hasattr(e, 'text') and isinstance(e.text, str)]
            assert 'A second folder with the id win-llm in settings.json was ignored.' in texts
            h['page'].settings_tab._close_note('duplicate-roots')
            assert lib.dismissed == ['duplicate-roots']
            texts = [e.text for e in h['client'].elements.values() if hasattr(e, 'text') and isinstance(e.text, str)]
            assert 'A second folder with the id win-llm in settings.json was ignored.' not in texts
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


NOTE = 'A second folder with the id win-llm in settings.json was ignored.'


@pytest.mark.parametrize('how', ['toggle', 'distro', 'field', 'switch', 'theme'])
def test_the_note_goes_at_once_after_a_save_on_the_settings_tab(how):
    """The first settings save of the run writes the file without the repeated entry (settings_notes() is empty
    from then on): the tab drops the line at once, not only when it is shown again."""
    async def _run() -> None:
        lib = FakeLibrary()
        lib.notes = [NOTE]
        lib.settings_notes = lambda: list(lib.notes)
        real_save = lib.save_settings

        def save(s) -> None:
            real_save(s)
            lib.notes.clear()  # what Library._write_settings does through _rewritten

        lib.save_settings = save
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab

            def texts() -> list[str]:
                return [e.text for e in h['client'].elements.values() if hasattr(e, 'text') and isinstance(e.text, str)]

            assert NOTE in texts()
            if how == 'toggle':
                await tab._toggle_root('win-llm', False)
            elif how == 'distro':
                await tab._save_wsl_distro('Ubuntu-24.04')
            elif how == 'field':
                await tab._save_fields({'holding_days': 9})
            elif how == 'theme':  # the theme is saved by PageLook.set_dark, which then tells the tab
                await tab._on_theme_toggle('light')  # returns the save coroutine (audit B18)
            else:
                await tab._save_bool('hash_auto', False)
            assert lib.notes == []  # the save went through
            assert NOTE not in texts()
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_library_without_notes_shows_nothing_extra():
    async def _run() -> None:
        lib = FakeLibrary()  # no settings_notes at all (an older stand-in)
        async with user_simulation() as user:
            h = await _page(user, lib)
            texts = [e.text for e in h['client'].elements.values() if hasattr(e, 'text') and isinstance(e.text, str)]
            assert not any('ignored' in t for t in texts)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
