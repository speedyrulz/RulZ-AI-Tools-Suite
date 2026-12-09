"""B13: actions.log is rotated at a size and read at start in a stream; an action that started and never ended is
still found at the next start, also when its start line was in the file that was rotated away."""
from __future__ import annotations

import json
import logging
import pathlib

import pytest

from rulz_model_library import service, sources
from rulz_model_library.config import Settings
from rulz_model_library.service import Library

LIMIT = 4000  # bytes: a test limit in place of the 5 MB


@pytest.fixture(autouse=True)
def small_limit(monkeypatch):
    monkeypatch.setattr(service, 'ACTIONS_LOG_MAX', LIMIT, raising=False)
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def make(tmp_path):
    made = []

    def build():
        lib = Library(Settings(roots=[], hash_auto=False), data_dir=tmp_path / 'data')
        made.append(lib)
        return lib

    yield build
    for lib in made:
        lib.close()


def start(aid, op='delete', pad=''):
    return {'event': 'start', 'action': aid, 'op': op, 'kind': 'hold', 'side': 'win', 'paths': ['C:/x/%s.safetensors' % aid],
            'sizes': [1], 'target': '', 'partials': [], 'pad': pad}


def end(aid, op='delete'):
    return {'event': 'end', 'action': aid, 'op': op, 'ok': True, 'code': '', 'message': '', 'result': None}


def unfinished_warnings(caplog):
    return [r.getMessage() for r in caplog.records if 'did not finish' in r.getMessage()]


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def test_the_log_is_rotated_at_a_size_and_one_old_file_is_kept(make, tmp_path):
    lib = make()
    log = tmp_path / 'data' / 'actions.log'
    for i in range(200):
        lib._log_action(start('a%d' % i, pad='x' * 40))
        lib._log_action(end('a%d' % i))
    old = log.with_name('actions.log.1')
    assert old.is_file(), 'the log grew without a limit'
    assert log.stat().st_size < LIMIT + 1000
    assert old.stat().st_size >= LIMIT
    assert not log.with_name('actions.log.2').exists()  # one generation
    assert not log.with_name('actions.log.new').exists()
    # the newest records are in the current file, the older ones in the kept one
    assert lines(log)[-1]['action'] == 'a199'


def test_an_unfinished_action_is_found_at_the_next_start_also_across_a_rotation(make, tmp_path, caplog):
    lib = make()
    log = tmp_path / 'data' / 'actions.log'
    lib._log_action(start('lost', op='move', pad='x' * 40))  # never ends: the app was killed
    lib._log_action(start('late-end'))  # started before the rotation, ends after it
    lib._log_action(start('early', pad='x' * 40))
    lib._log_action(end('early'))
    for i in range(300):  # many actions: the file is rotated more than once
        lib._log_action(start('n%d' % i, pad='x' * 40))
        lib._log_action(end('n%d' % i))
        if i == 20:
            lib._log_action(end('late-end'))
    assert log.with_name('actions.log.1').is_file()
    lost = [r for r in lines(log) if r.get('action') == 'lost']
    assert [r['event'] for r in lost] == ['start']  # carried to the current file: not only in a rotated-away one
    lib.close()
    caplog.set_level(logging.WARNING, logger='rulz_model_library.service')
    caplog.clear()
    lib2 = make()
    found = unfinished_warnings(caplog)
    assert len(found) == 1 and 'move' in found[0] and 'lost.safetensors' in found[0]
    assert lib2 is not None


def test_a_big_log_from_before_is_rotated_at_the_first_write_and_keeps_its_open_actions(make, tmp_path, caplog):
    data = tmp_path / 'data'
    data.mkdir()
    log = data / 'actions.log'
    with open(log, 'w', encoding='utf-8') as f:
        f.write(json.dumps(start('old-open', op='rename')) + '\n')
        for i in range(300):
            f.write(json.dumps(start('o%d' % i, pad='y' * 40)) + '\n' + json.dumps(end('o%d' % i)) + '\n')
        f.write('not json at all\n')
    assert log.stat().st_size > 10 * LIMIT
    caplog.set_level(logging.WARNING, logger='rulz_model_library.service')
    lib = make()
    assert len(unfinished_warnings(caplog)) == 1  # the start-up check reads it as it is
    lib._log_action(start('fresh'))
    assert log.stat().st_size < LIMIT
    assert log.with_name('actions.log.1').stat().st_size > 10 * LIMIT
    lib.close()
    caplog.clear()
    make()
    found = unfinished_warnings(caplog)
    assert len(found) == 2 and any('rename' in x for x in found)  # old-open and fresh


def test_the_start_up_check_does_not_read_the_whole_file_into_memory(make, tmp_path, monkeypatch, caplog):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'actions.log').write_text(json.dumps(start('open1', op='delete')) + '\n', encoding='utf-8')

    def no_whole_read(self, *a, **k):
        raise AssertionError('actions.log was read in one piece')

    monkeypatch.setattr(pathlib.Path, 'read_text', no_whole_read)
    caplog.set_level(logging.WARNING, logger='rulz_model_library.service')
    make()
    assert len(unfinished_warnings(caplog)) == 1


class Killed(BaseException):
    """Stands in for the app being killed at one step of a rotation (not an OSError: nothing catches it)."""


def kill_at(step, real_replace, real_link):
    """Patches for service.os that stop the rotation at one step, as a kill would."""
    def replace(src, dst, *a, **k):
        s, d = str(src), str(dst)
        if step == 'replace-1' and d.endswith('actions.log.1'):
            raise Killed()
        if step == 'replace-current' and s.endswith('actions.log.new') and d.endswith('actions.log'):
            raise Killed()
        return real_replace(src, dst, *a, **k)

    def link(src, dst, *a, **k):
        if step == 'link':
            raise Killed()
        return real_link(src, dst, *a, **k)

    return replace, link


@pytest.mark.parametrize('step', ['link', 'replace-1', 'replace-current'])
def test_a_kill_at_any_step_of_a_rotation_leaves_every_unfinished_action_in_actions_log(make, tmp_path, monkeypatch,
                                                                                         caplog, step):
    """actions.log is never absent and never loses a line: it is not moved by a rotation, only replaced at the end by
    the new file that carries the unfinished start lines. (Replaces the 0.2.2 stage 3 test of a kill between two
    renames, which read actions.log.1 when actions.log was missing: that state no longer happens.)"""
    lib = make()
    log = tmp_path / 'data' / 'actions.log'
    lib._log_action(start('lost', op='move', pad='x' * 40))  # never ends: the app was killed
    replace, link = kill_at(step, service.os.replace, service.os.link)
    monkeypatch.setattr(service.os, 'replace', replace)
    monkeypatch.setattr(service.os, 'link', link)
    with pytest.raises(Killed):
        for i in range(200):
            lib._log_action(start('n%d' % i, pad='x' * 40))
            lib._log_action(end('n%d' % i))
    assert log.is_file()
    lost = [r for r in lines(log) if r.get('action') == 'lost']
    assert [r['event'] for r in lost] == ['start']
    lib.close()
    caplog.set_level(logging.WARNING, logger='rulz_model_library.service')
    caplog.clear()
    make()
    # (the kill may also have cut the end line of the action being logged at that moment: that one is open too)
    found = [x for x in unfinished_warnings(caplog) if 'lost.safetensors' in x]
    assert len(found) == 1 and 'move' in found[0]


def test_actions_log_1_is_history_only(make, tmp_path, caplog):
    """The start-up check reads actions.log alone: actions.log.1 is an older copy, not a fallback."""
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'actions.log.1').write_text(json.dumps(start('old', op='move')) + '\n', encoding='utf-8')
    caplog.set_level(logging.WARNING, logger='rulz_model_library.service')
    make()
    assert unfinished_warnings(caplog) == []


def test_a_failed_last_swap_keeps_the_current_file_whole_and_a_later_start_finds_the_open_action(make, tmp_path,
                                                                                                 monkeypatch, caplog):
    """The rotation's last step (actions.log.new becomes actions.log) fails: actions.log still holds everything, the
    .new file is gone, and an action that started before the rotation and never ended is found at the next start."""
    lib = make()
    log = tmp_path / 'data' / 'actions.log'
    lib._log_action(start('lost', op='move', pad='x' * 40))  # never ends: the app was killed later
    real = service.os.replace
    refused = []

    def refuse_last(src, dst, *a, **k):
        if str(src).endswith('actions.log.new') and str(dst).endswith('actions.log'):
            refused.append(1)
            raise PermissionError(13, 'The file is in use')
        return real(src, dst, *a, **k)

    monkeypatch.setattr(service.os, 'replace', refuse_last)
    for i in range(60):
        lib._log_action(start('n%d' % i, pad='x' * 40))
        lib._log_action(end('n%d' % i))
    monkeypatch.setattr(service.os, 'replace', real)
    assert refused, 'no rotation was tried'
    assert not log.with_name('actions.log.new').exists()
    ids = [r.get('action') for r in lines(log)]
    assert ids[0] == 'lost' and ids[-1] == 'n59' and len(ids) == 121  # nothing lost, nothing carried twice
    lib.close()
    caplog.set_level(logging.WARNING, logger='rulz_model_library.service')
    caplog.clear()
    make()
    found = unfinished_warnings(caplog)
    assert len(found) == 1 and 'move' in found[0] and 'lost.safetensors' in found[0]


def test_a_rotation_works_without_hard_links_and_after_a_leftover_from_a_kill(make, tmp_path, monkeypatch):
    lib = make()
    log = tmp_path / 'data' / 'actions.log'
    for name in ('actions.log.new', 'actions.log.1.part'):  # what a kill during an earlier rotation may leave
        log.with_name(name).write_text('leftover\n', encoding='utf-8')

    def no_links(src, dst, *a, **k):
        raise OSError(1, 'Operation not permitted')

    monkeypatch.setattr(service.os, 'link', no_links)
    lib._log_action(start('open1', pad='x' * 40))
    for i in range(30):
        lib._log_action(start('n%d' % i, pad='x' * 40))
        lib._log_action(end('n%d' % i))
    old = log.with_name('actions.log.1')
    assert old.is_file() and lines(old)[0]['action'] == 'open1'  # a copy of the bytes
    assert lines(log)[0]['action'] == 'open1'  # carried over
    assert not log.with_name('actions.log.new').exists() and not log.with_name('actions.log.1.part').exists()


def test_a_failed_rotation_loses_nothing_and_does_not_stop_logging(make, tmp_path, monkeypatch):
    lib = make()
    log = tmp_path / 'data' / 'actions.log'
    real = service.os.replace

    def refuse(src, dst, *a, **k):
        if str(dst).endswith('actions.log.1'):
            raise PermissionError('in use')
        return real(src, dst, *a, **k)

    monkeypatch.setattr(service.os, 'replace', refuse)
    for i in range(75):
        lib._log_action(start('a%d' % i, pad='x' * 40))
        lib._log_action(end('a%d' % i))
    assert len(lines(log)) == 150  # every record is there; the file just keeps growing until it can be rotated
    monkeypatch.setattr(service.os, 'replace', real)
    lib._log_action(start('after'))
    lib._log_action(start('after2'))
    assert log.with_name('actions.log.1').is_file()
    ids = [r['action'] for r in lines(log)]
    assert ids[-2:] == ['after', 'after2'] and len(ids) < 150
