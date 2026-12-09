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


def test_a_start_that_was_cut_between_the_two_files_is_still_found(make, tmp_path, caplog):
    """A kill between "the log becomes actions.log.1" and "the new log becomes actions.log"."""
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'actions.log.1').write_text(json.dumps(start('half', op='move')) + '\n', encoding='utf-8')
    caplog.set_level(logging.WARNING, logger='rulz_model_library.service')
    make()
    assert len(unfinished_warnings(caplog)) == 1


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
