"""0.3.0, F10 (small conveniences), the Library side: the setting auto_rescan_minutes, the automatic rescan, the history
of file actions (read from actions.log), the CSV export and the Holding list's 'emptiable' flag."""
from __future__ import annotations

import codecs
import csv
import io
import json
import os
import threading
import time
from pathlib import Path

import pytest

from rulz_model_library import config, service, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library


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
def libs(tmp_path):
    made = []

    def make(roots=(), **kw):
        lib = Library(Settings(roots=list(roots), hash_auto=kw.pop('hash_auto', False), **kw),
                      data_dir=tmp_path / 'data')
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


@pytest.fixture
def tree(tmp_path, make_st):
    a = tmp_path / 'models'
    make_st(a / 'loras' / 'face.safetensors', {'x.lora_A.weight': ('F32', [64])}, {'ss_seed': '1'})
    make_st(a / 'loras' / 'other.safetensors', {'y': ('F32', [8])})
    return {'a': a, 'face': a / 'loras' / 'face.safetensors'}


def roots_for(tree):
    return [Root('win-a', 'Models A', 'win', str(tree['a']), 'custom')]


def scan_and_wait(lib):
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])


def wait_action(lib):
    wait_until(lambda: not lib.action_status()['running'])
    return lib.action_status()


# ---------------------------------------------------------------- the setting

def write_settings(tmp_path, **fields):
    folder = tmp_path / 'cfg'
    folder.mkdir(exist_ok=True)
    (folder / 'settings.json').write_text(json.dumps(fields), encoding='utf-8')
    return folder


def test_the_default_is_off_and_the_field_is_saved_with_the_settings(tmp_path):
    assert Settings().auto_rescan_minutes == 0
    folder = tmp_path / 'cfg'
    config.save_settings(Settings(auto_rescan_minutes=30), folder)
    s, st = config.read_settings(folder)
    assert s.auto_rescan_minutes == 30 and st.state == 'ok'


@pytest.mark.parametrize('value', [0, 5, 60, 1440])
def test_accepted_values(tmp_path, value):
    s, st = config.read_settings(write_settings(tmp_path, auto_rescan_minutes=value, holding_days=7))
    assert s.auto_rescan_minutes == value and st.state == 'ok' and st.invalid_fields == []


@pytest.mark.parametrize('value', [1, 4, 1441, -5, 7.5, '10', True, None, [5]])
def test_an_invalid_value_falls_back_to_off_and_is_an_invalid_field_not_a_problem(tmp_path, value):
    s, st = config.read_settings(write_settings(tmp_path, auto_rescan_minutes=value, holding_days=7, roots=[]))
    assert s.auto_rescan_minutes == 0
    assert st.state == 'invalid' and st.invalid_fields == ['auto_rescan_minutes']
    assert st.problem is False and s.holding_days == 7  # the other fields are kept


def test_a_library_with_an_invalid_value_is_not_inert_and_never_rescans_by_itself(tmp_path, monkeypatch):
    folder = write_settings(tmp_path, auto_rescan_minutes=2, roots=[])
    lib = Library(None, data_dir=folder)
    try:
        assert lib.settings_status()['problem'] is False
        assert lib.settings().auto_rescan_minutes == 0
        assert lib._auto_rescan_tick(lib._started_mono + 10_000) is False
    finally:
        lib.close()


def test_update_settings_takes_the_new_field(libs, tmp_path):
    lib = libs()
    lib.update_settings(auto_rescan_minutes=15)
    assert lib.settings().auto_rescan_minutes == 15
    assert config.read_settings(tmp_path / 'data')[0].auto_rescan_minutes == 15


# ---------------------------------------------------------------- the automatic rescan

def ready(lib):
    assert lib._ready.wait(10)
    return lib._started_mono


def count_rescans(lib, monkeypatch):
    calls = []
    real = lib.rescan
    monkeypatch.setattr(lib, 'rescan', lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    return calls


def test_off_does_nothing(libs, monkeypatch, tree):
    lib = libs(roots_for(tree))
    t0 = ready(lib)
    calls = count_rescans(lib, monkeypatch)
    for step in (100, 10_000, 1_000_000):
        assert lib._auto_rescan_tick(t0 + step) is False
    assert calls == [] and lib._auto_next is None


def test_it_scans_every_n_minutes_after_the_setting_was_first_seen(libs, monkeypatch, tree):
    lib = libs(roots_for(tree), auto_rescan_minutes=10)
    t0 = ready(lib)
    calls = count_rescans(lib, monkeypatch)
    assert lib._auto_rescan_tick(t0 + 100) is False  # seen: the first turn is 10 minutes from now
    assert lib._auto_rescan_tick(t0 + 699) is False
    assert calls == []
    assert lib._auto_rescan_tick(t0 + 701) is True
    assert calls == [()]  # a normal rescan of the folders that are on
    wait_until(lambda: not lib.scan_status()['running'])
    assert lib._auto_rescan_tick(t0 + 710) is False  # the next turn is 10 minutes after this one
    assert lib._auto_rescan_tick(t0 + 701 + 599) is False
    assert lib._auto_rescan_tick(t0 + 701 + 601) is True
    assert len(calls) == 2


def test_the_rescan_really_runs_and_updates_the_index(libs, tree, make_st):
    lib = libs(roots_for(tree), auto_rescan_minutes=5)
    t0 = ready(lib)
    scan_and_wait(lib)
    assert len(lib.files()) == 2
    make_st(tree['a'] / 'loras' / 'new.safetensors', {'z': ('F32', [4])})
    lib._auto_rescan_tick(t0 + 100)
    assert lib._auto_rescan_tick(t0 + 100 + 301) is True
    wait_until(lambda: not lib.scan_status()['running'])
    wait_until(lambda: len(lib.files()) == 3)


def test_never_in_the_first_minute_after_the_start(libs, monkeypatch, tree):
    lib = libs(roots_for(tree), auto_rescan_minutes=5)
    t0 = ready(lib)
    calls = count_rescans(lib, monkeypatch)
    lib._auto_rescan_tick(t0 + 1)
    lib._auto_next = t0 + 10  # due long ago ...
    assert lib._auto_rescan_tick(t0 + 30) is False  # ... but it is still the first minute
    assert lib._auto_rescan_tick(t0 + 59) is False and calls == []
    assert lib._auto_rescan_tick(t0 + 61) is True and len(calls) == 1


def busy_cases(lib, monkeypatch):
    """(name, set busy, set free) for everything that makes the automatic rescan wait."""
    def scan(on):
        lib._scan['running'] = on

    def act(on):
        lib._act['running'] = on

    real_status = lib._hash.status

    def hashing(on):
        monkeypatch.setattr(lib._hash, 'status', (lambda: dict(real_status(), running=True, queue=3)) if on
                            else real_status)

    def queued_only(on):
        monkeypatch.setattr(lib._hash, 'status', (lambda: dict(real_status(), running=False, queue=2)) if on
                            else real_status)

    def rebuild(on):
        if on:
            lib.request_index_rebuild()
        else:
            lib.cancel_index_rebuild()

    def starting(on):
        if on:
            lib._ready.clear()
        else:
            lib._ready.set()

    return [('a scan', scan), ('a file action', act), ('hashing', hashing), ('a hash queue', queued_only),
            ('an index rebuild request', rebuild), ('the start-up', starting)]


@pytest.mark.parametrize('which', range(6))
def test_it_waits_while_anything_else_runs_and_then_still_takes_its_turn(libs, monkeypatch, tree, which):
    lib = libs(roots_for(tree), auto_rescan_minutes=5)
    t0 = ready(lib)
    calls = count_rescans(lib, monkeypatch)
    name, setter = busy_cases(lib, monkeypatch)[which]
    lib._auto_rescan_tick(t0 + 100)
    due = t0 + 100 + 301
    setter(True)
    try:
        assert lib._auto_rescan_tick(due) is False, name
        assert lib._auto_rescan_tick(due + 500) is False, name
        assert calls == []
    finally:
        setter(False)
    assert lib._auto_rescan_tick(due + 501) is True  # the turn was kept, not skipped
    assert len(calls) == 1


def test_a_changed_number_starts_the_wait_again(libs, monkeypatch, tree):
    lib = libs(roots_for(tree), auto_rescan_minutes=10)
    t0 = ready(lib)
    calls = count_rescans(lib, monkeypatch)
    lib._auto_rescan_tick(t0 + 100)
    lib.update_settings(auto_rescan_minutes=30)
    assert lib._auto_rescan_tick(t0 + 800) is False  # would have been due with 10
    assert lib._auto_rescan_tick(t0 + 800 + 1799) is False
    assert lib._auto_rescan_tick(t0 + 800 + 1801) is True and len(calls) == 1
    lib.update_settings(auto_rescan_minutes=0)  # off again
    wait_until(lambda: not lib.scan_status()['running'])
    assert lib._auto_rescan_tick(t0 + 100_000) is False and lib._auto_next is None


def test_a_refused_or_failed_start_is_not_tried_again_sooner_than_n_minutes(libs, monkeypatch, tree):
    lib = libs(roots_for(tree), auto_rescan_minutes=5)
    t0 = ready(lib)
    calls = []

    def refuse(*a, **k):
        calls.append(1)
        raise ValueError('A file action is running: scan when it has finished.')

    monkeypatch.setattr(lib, 'rescan', refuse)
    lib._auto_rescan_tick(t0 + 100)
    assert lib._auto_rescan_tick(t0 + 401) is False and len(calls) == 1
    for step in (402, 500, 700):
        assert lib._auto_rescan_tick(t0 + step) is False
    assert len(calls) == 1  # not again before 5 more minutes
    assert lib._auto_rescan_tick(t0 + 401 + 301) is False and len(calls) == 2


def test_a_failed_scan_is_shown_like_any_failed_scan_and_waits_for_the_next_turn(libs, monkeypatch, tree):
    lib = libs(roots_for(tree), auto_rescan_minutes=5)
    t0 = ready(lib)
    from rulz_model_library import scan as scan_mod

    def boom(*a, **k):
        raise RuntimeError('disk gone')

    monkeypatch.setattr(scan_mod, 'scan_root', boom)
    lib._auto_rescan_tick(t0 + 100)
    assert lib._auto_rescan_tick(t0 + 401) is True
    wait_until(lambda: not lib.scan_status()['running'])
    assert any('disk gone' in e for e in lib.scan_status()['errors'])  # what the page shows for a failed scan
    assert lib._auto_rescan_tick(t0 + 402) is False and lib._auto_rescan_tick(t0 + 600) is False


def test_inert_and_closed_never_rescan(tmp_path, libs, monkeypatch, tree):
    folder = tmp_path / 'bad'
    folder.mkdir()
    (folder / 'settings.json').write_text('{ not json', encoding='utf-8')
    inert = Library(None, data_dir=folder)
    try:
        assert inert.settings_status()['problem'] is True
        inert._settings.auto_rescan_minutes = 5  # even if the number were there
        calls = count_rescans(inert, monkeypatch)
        assert inert._auto_rescan_tick(inert._started_mono + 100_000) is False and calls == []
    finally:
        inert.close()
    lib = libs(roots_for(tree), auto_rescan_minutes=5)
    t0 = ready(lib)
    lib._auto_rescan_tick(t0 + 100)
    lib.close()
    assert lib._auto_rescan_tick(t0 + 100_000) is False


def timers():
    return [t for t in threading.enumerate() if t.name == 'ml-auto-rescan' and t.is_alive()]


def test_the_timer_thread_runs_the_schedule_and_stops_at_close(tmp_path, monkeypatch, tree):
    monkeypatch.setattr(service, 'AUTO_RESCAN_TICK', 0.05)
    before = len(timers())
    lib = Library(Settings(roots=roots_for(tree), hash_auto=False, auto_rescan_minutes=5),
                  data_dir=tmp_path / 'data')
    try:
        assert len(timers()) == before + 1
        assert lib._ready.wait(10)
        clock = [lib._started_mono]
        lib._auto_clock = lambda: clock[0]
        calls = []
        real = lib.rescan
        monkeypatch.setattr(lib, 'rescan', lambda *a, **k: (calls.append(1), real(*a, **k))[1])
        clock[0] += 100  # the timer sees the setting and schedules
        time.sleep(0.4)
        assert calls == []
        clock[0] += 400  # 5 minutes later
        wait_until(lambda: calls, 10)
        wait_until(lambda: not lib.scan_status()['running'])
        time.sleep(0.3)
        assert len(calls) == 1  # one turn per N minutes, however often the timer looks
    finally:
        lib.close()
    wait_until(lambda: len(timers()) == before, 5)


# ---------------------------------------------------------------- the history of file actions

def start(aid, op='delete', paths=('C:/models/a.safetensors',), target='', t=None):
    rec = {'event': 'start', 'action': aid, 'op': op, 'kind': 'hold', 'side': 'win', 'paths': list(paths),
           'sizes': [1] * len(paths), 'target': target, 'partials': []}
    if t is not None:
        rec['time'] = t
    return rec


def end(aid, op='delete', ok=True, message='', code='', t=None):
    rec = {'event': 'end', 'action': aid, 'op': op, 'ok': ok, 'code': code, 'message': message, 'result': None}
    if t is not None:
        rec['time'] = t
    return rec


def put(path: Path, *recs):
    """Raw lines into a log file, each with its own time when it has one (the Library's _log_action stamps now)."""
    with open(path, 'a', encoding='utf-8') as f:
        for r in recs:
            f.write((r if isinstance(r, str) else json.dumps(r)) + '\n')


def test_no_log_gives_an_empty_history(libs):
    assert libs().action_history() == []


def test_one_row_per_action_newest_first_with_what_where_and_how_it_went(libs, tmp_path):
    lib = libs()
    log = tmp_path / 'data' / 'actions.log'
    put(log,
        start('r1', 'rename', ['C:/m/old.safetensors', 'C:/m/old.json'], 'C:/m/new.safetensors', t=1000),
        end('r1', 'rename', message='Renamed to new.safetensors.', t=1001),
        start('m1', 'move', ['C:/m/x.safetensors'], 'D:/other/x.safetensors', t=2000),
        end('m1', 'move', ok=False, message='The copy did not match.', code='mismatch', t=2005),
        start('d1', 'delete', ['C:/m/gone.safetensors', 'C:/m/gone.json'], 'C:/.rulz-model-trash', t=3000),
        end('d1', 'delete', t=3001),
        start('s1', 'restore', ['C:/m/back.safetensors'], 'C:/m/back.safetensors', t=4000),
        end('s1', 'restore', message='Restored back.safetensors.', t=4001),
        start('e1', 'empty', ['C:/.rulz-model-trash/2026/gone.safetensors'], 'C:/.rulz-model-trash', t=5000),
        end('e1', 'empty', t=5002),
        start('lost', 'rename', ['C:/m/lost.safetensors'], 'C:/m/lost2.safetensors', t=6000))
    rows = lib.action_history()
    assert [r['op'] for r in rows] == ['rename', 'empty', 'restore', 'delete', 'move', 'rename']  # newest first
    lost, empty, restore, delete, move, rename = rows
    assert rename['label'] == 'Rename' and rename['name'] == 'old.safetensors' and rename['files'] == 2
    assert rename['from'] == 'C:/m/old.safetensors' and rename['to'] == 'C:/m/new.safetensors'
    assert rename['result'] == 'done' and rename['time'] == 1000 and rename['ended'] == 1001
    assert move['result'] == 'failed' and move['reason'] == 'The copy did not match.'
    assert move['from'] == 'C:/m/x.safetensors' and move['to'] == 'D:/other/x.safetensors'
    assert delete['name'] == 'gone.safetensors' and delete['to'] == 'C:/.rulz-model-trash' and delete['files'] == 2
    assert restore['to'] == 'C:/m/back.safetensors' and restore['from'] == ''
    assert empty['name'] == 'gone.safetensors' and empty['from'].endswith('gone.safetensors') and empty['to'] == ''
    assert lost['result'] == 'unfinished' and lost['ended'] is None and lost['reason'] == ''
    assert all(r['auto'] is False for r in rows)


def test_a_failed_action_without_a_message_names_its_code(libs, tmp_path):
    lib = libs()
    put(tmp_path / 'data' / 'actions.log', start('x', t=10), end('x', ok=False, code='busy', t=11))
    (row,) = lib.action_history()
    assert row['result'] == 'failed' and row['reason'] == 'busy'


def test_the_action_the_worker_is_on_is_running_not_unfinished(libs, tmp_path):
    lib = libs()
    put(tmp_path / 'data' / 'actions.log', start('now', t=10), start('old', t=5))
    lib._current_aid = 'now'
    rows = {r['time']: r for r in lib.action_history()}
    assert rows[10]['result'] == 'running' and rows[5]['result'] == 'unfinished'


def test_a_running_action_is_marked_in_a_real_run(libs, tree):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    seen = []
    real = lib._do_rename

    def slow(info):
        seen.append(lib.action_history())
        return real(info)

    lib._do_rename = slow
    lib.rename('win:' + str(tree['face']), 'smile.safetensors')
    wait_action(lib)
    assert [r['result'] for r in seen[0]] == ['running']
    assert [r['result'] for r in lib.action_history()] == ['done']
    assert lib._current_aid is None


def test_lines_that_cannot_be_read_are_skipped(libs, tmp_path):
    lib = libs()
    put(tmp_path / 'data' / 'actions.log',
        '{ not json', '[1, 2]', '"text"', '42', '',
        {'event': 'start', 'action': 'no-time', 'op': 'delete', 'paths': []},
        {'event': 'start', 'action': 'bad-time', 'op': 'delete', 'time': 'yesterday'},
        {'event': 'start', 'action': 5, 'op': 'delete', 'time': 1},
        {'event': 'end', 'action': 'never-started', 'ok': True, 'time': 2},
        {'event': 'start', 'action': 'odd', 'op': 'rename', 'paths': 'not-a-list', 'target': 7, 'time': 3},
        {'event': 'start', 'action': 'ok1', 'op': 'delete', 'paths': ['C:/m/ok.safetensors', 5, None], 'time': 4},
        {'event': 'cleanup', 'partials': ['x'], 'time': 5},
        {'event': 'empty', 'side': 'win', 'id': 'e', 'ok': True, 'time': 6})
    with open(tmp_path / 'data' / 'actions.log', 'ab') as f:
        f.write(b'\xff\xfe broken bytes\n')
    rows = lib.action_history()
    assert [r['time'] for r in rows] == [4, 3]
    assert rows[0]['name'] == 'ok.safetensors' and rows[0]['files'] == 1
    assert rows[1]['name'] == '' and rows[1]['from'] == '' and rows[1]['to'] == ''


def test_both_log_files_are_read_and_an_action_carried_over_shows_once(libs, tmp_path):
    lib = libs()
    data = tmp_path / 'data'
    put(data / 'actions.log.1', start('old', t=100), end('old', t=101), start('carried', 'move', t=200))
    put(data / 'actions.log', start('carried', 'move', t=200), end('carried', 'move', t=210),
        start('new', t=300), end('new', t=301))
    rows = lib.action_history()
    assert [(r['time'], r['result']) for r in rows] == [(300, 'done'), (200, 'done'), (100, 'done')]


def test_auto_emptied_entries_are_listed_too(libs, tmp_path):
    lib = libs()
    put(tmp_path / 'data' / 'actions.log',
        {'event': 'auto-empty', 'side': 'win', 'holding': 'C:/.rulz-model-trash', 'id': '2026T1', 'ok': True,
         'freed': 5, 'error': '', 'warning': '', 'time': 10},
        {'event': 'auto-empty', 'side': 'win', 'holding': 'C:/.rulz-model-trash', 'id': '2026T2', 'ok': False,
         'freed': 0, 'error': 'It is not held any more', 'warning': '', 'time': 20})
    bad, good = lib.action_history()
    assert good['auto'] and good['result'] == 'done' and good['name'] == '2026T1' and good['label'].startswith('Removed')
    assert bad['result'] == 'failed' and bad['reason'] == 'It is not held any more'


def test_only_the_last_500_actions_are_listed(libs, tmp_path):
    lib = libs()
    log = tmp_path / 'data' / 'actions.log'
    recs = []
    for i in range(650):
        recs += [start('a%d' % i, paths=['C:/m/f%d.safetensors' % i], t=1000 + i), end('a%d' % i, t=1000 + i)]
    put(log, *recs)
    rows = lib.action_history()
    assert len(rows) == 500
    assert rows[0]['name'] == 'f649.safetensors' and rows[-1]['name'] == 'f150.safetensors'
    assert len(lib.action_history(limit=10)) == 10
    assert len(lib.action_history(limit=10_000)) == 500
    assert len(lib.action_history(limit='x')) == 500


def test_the_history_changes_no_file(libs, tmp_path):
    lib = libs()
    log = tmp_path / 'data' / 'actions.log'
    put(log, start('a', t=1), end('a', t=2))
    before = log.read_bytes()
    lib.action_history()
    assert log.read_bytes() == before and not (tmp_path / 'data' / 'actions.log.1').exists()


def test_real_actions_show_up_in_the_history(libs, tree):
    lib = libs(roots_for(tree), holding_days=30)
    scan_and_wait(lib)
    lib.rename('win:' + str(tree['face']), 'smile.safetensors')
    assert wait_action(lib)['last']['ok']
    scan_and_wait(lib)
    smile = 'win:' + str(tree['a'] / 'loras' / 'smile.safetensors')
    lib.delete(smile)
    assert wait_action(lib)['last']['ok']
    entry = lib.held()[0]['entry']
    lib.restore(entry)
    assert wait_action(lib)['last']['ok']
    held = lib.held()
    assert held == []
    scan_and_wait(lib)
    lib.delete('win:' + str(tree['a'] / 'loras' / 'other.safetensors'))
    assert wait_action(lib)['last']['ok']
    lib.empty([lib.held()[0]['entry']])
    assert wait_action(lib)['last']['ok']
    rows = lib.action_history()
    assert [r['op'] for r in rows] == ['empty', 'delete', 'restore', 'delete', 'rename']
    assert all(r['result'] == 'done' for r in rows)
    empty, delete2, restore, delete1, rename = rows
    assert rename['name'] == 'face.safetensors' and rename['to'].endswith('smile.safetensors')
    assert delete1['name'] == 'smile.safetensors' and delete1['from'].endswith('smile.safetensors')
    assert restore['to'].endswith('smile.safetensors') and restore['name'] == 'smile.safetensors'
    assert empty['name'] == 'other.safetensors' and empty['to'] == '' and empty['files'] == 1
    assert Path(empty['from']) == Path(os.environ['RULZ_ML_HOLDING_WIN'])


def test_an_empty_action_of_an_older_log_is_named_from_its_end_line(libs, tmp_path):
    lib = libs()
    old = start('e0', 'empty', paths=[], t=10)  # no paths, no entries: as 0.2.x wrote it
    put(tmp_path / 'data' / 'actions.log', old,
        dict(end('e0', 'empty', t=11), result={'results': [
            {'id': 'i1', 'ok': True, 'removed': ['one.safetensors', 'one.json'], 'holding': 'C:/hold'},
            {'id': 'i2', 'ok': True, 'removed': ['two.safetensors'], 'holding': 'C:/hold'}]}),
        dict(start('e1', 'empty', paths=[], t=20),
             entries=[{'holding': 'C:/hold', 'id': 'i3', 'names': ['three.safetensors', 'three.json']}]))
    newer, older = lib.action_history()
    assert newer['name'] == 'three.safetensors' and newer['files'] == 2 and newer['from'] == 'C:/hold'
    assert newer['result'] == 'unfinished'
    assert older['name'] == 'one.safetensors' and older['files'] == 3 and older['from'] == 'C:/hold'


# ---------------------------------------------------------------- the CSV export

def parse(data: bytes):
    assert data.startswith(codecs.BOM_UTF8)
    return list(csv.reader(io.StringIO(data[len(codecs.BOM_UTF8):].decode('utf-8'), newline='')))


def rec(**over):
    r = {'name': 'a.safetensors', 'kind': 'lora', 'base_model': 'SDXL', 'size': 1234, 'mtime': 1733000000.0,
         'root_label': 'Models A', 'side': 'win', 'path': 'C:\\m\\a.safetensors', 'sha256': 'ab' * 32,
         'hash_state': 'done', 'civitai': {'model': 'Style', 'version': 'v1'}, 'run': {'job': 'job_1'}}
    r.update(over)
    return r


def test_csv_has_the_columns_in_order_a_bom_and_every_field_quoted():
    data = Library.records_csv([rec()])
    rows = parse(data)
    assert rows[0] == ['name', 'kind', 'base model', 'size (bytes)', 'modified', 'source', 'side', 'path', 'sha256',
                       'hash state', 'Civitai model', 'Civitai version', 'linked run', 'favourite', 'tags', 'note', 'used_by',
                       'update_version']
    assert rows[1] == ['a.safetensors', 'lora', 'SDXL', '1234', '2024-11-30T20:53:20Z', 'Models A', 'win',
                       'C:\\m\\a.safetensors', 'ab' * 32, 'done', 'Style', 'v1', 'job_1', '', '', '', '', '']
    body = data[len(codecs.BOM_UTF8):].decode('utf-8')
    for line in body.split('\r\n')[:-1]:
        assert line.startswith('"') and line.endswith('"')  # every field, also the number


def test_csv_missing_parts_are_empty_cells():
    rows = parse(Library.records_csv([rec(civitai=None, run=None, mtime=None, sha256=None, size=None, base_model='')]))
    assert rows[1][2] == '' and rows[1][3] == '0' and rows[1][4] == '' and rows[1][8] == ''
    assert rows[1][10:] == ['', '', '', '', '', '', '', '']


@pytest.mark.parametrize('lead', ['=', '+', '-', '@'])
def test_csv_values_a_spreadsheet_would_run_get_an_apostrophe(lead):
    evil = lead + 'HYPERLINK("http://x","y")'
    rows = parse(Library.records_csv([rec(name=evil, root_label=evil, civitai={'model': evil, 'version': evil},
                                          run={'job': evil}, path=evil)]))
    row = rows[1]
    for i in (0, 5, 7, 10, 11, 12):
        assert row[i] == "'" + evil
    assert row[1] == 'lora'  # the others are left as they are


def test_csv_quotes_commas_quotes_and_newlines_and_keeps_unicode():
    rows = parse(Library.records_csv([rec(name='a, "b"\nc \u00e9\u4e2d.safetensors')]))
    assert rows[1][0] == 'a, "b"\nc \u00e9\u4e2d.safetensors'


def test_csv_exports_exactly_the_filtered_list(libs, tree, make_st):
    make_st(tree['a'] / 'ckpt' / 'big.safetensors', {'w': ('F32', [8])})
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    everything = parse(lib.export_csv())
    assert len(everything) == 1 + 3
    names = parse(lib.export_csv(search='face'))
    assert [r[0] for r in names[1:]] == ['face.safetensors']
    kinds = {r[1] for r in parse(lib.export_csv(kind='lora'))[1:]}
    assert kinds == {'lora'} or len(kinds) == 1
    assert len(parse(lib.export_csv(search='nothing-matches-this'))) == 1  # only the header
    assert [r[0] for r in parse(lib.export_csv(root_id='win-a', search='big'))[1:]] == ['big.safetensors']
    assert parse(lib.export_csv(root_id='other')) == [parse(lib.export_csv())[0]]


def test_csv_writes_no_file(libs, tree, tmp_path):
    lib = libs(roots_for(tree))
    scan_and_wait(lib)
    before = sorted(p.name for p in (tmp_path / 'data').iterdir()) + sorted(os.listdir(tree['a'] / 'loras'))
    lib.export_csv()
    assert sorted(p.name for p in (tmp_path / 'data').iterdir()) + sorted(os.listdir(tree['a'] / 'loras')) == before


# ---------------------------------------------------------------- Holding: the 'emptiable' flag

def test_held_says_which_entries_empty_all_would_remove(libs, tree, tmp_path):
    lib = libs(roots_for(tree), holding_days=30)
    scan_and_wait(lib)
    lib.delete('win:' + str(tree['face']))
    assert wait_action(lib)['last']['ok']
    (good,) = lib.held()
    assert good['emptiable'] is True and good['size'] > 0
    # an entry folder without a journal is an 'orphan': Empty refuses it, so Empty all skips it
    hold = Path(os.environ['RULZ_ML_HOLDING_WIN'])
    orphan = hold / '20260101T000000Z-deadbeef'
    orphan.mkdir()
    (orphan / 'stray.safetensors').write_bytes(b'x' * 10)
    states = {h['state']: h for h in lib.held()}
    assert states['orphan']['emptiable'] is False
    assert states['held']['emptiable'] is True
    plan = lib.plan_empty_entries([h['entry'] for h in lib.held()])
    assert sorted(p['ok'] for p in plan) == [False, True]  # the flag is the same rule as the plan's
