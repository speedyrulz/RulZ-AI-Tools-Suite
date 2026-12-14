"""0.6.0, the Space overview (space.py and Library.space()) and the Library side of the disk health re-check: the flag,
the record, the status, the manual and scheduled start, Hash again and Accept the new contents."""
from __future__ import annotations

import os
import time

import pytest

from rulz_model_library import service, sources, space, verify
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
        lib = Library(Settings(roots=list(roots), hash_auto=False, **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


def hashed_library(libs, tmp_path, make_st, **kw):
    a = tmp_path / 'models'
    make_st(a / 'loras' / 'face.safetensors', {'x.lora_A.weight': ('F32', [64])}, {'ss_seed': '1'})
    make_st(a / 'loras' / 'other.safetensors', {'y': ('F32', [8])})
    lib = libs([Root('win-a', 'Models A', 'win', str(a), 'custom')], **kw)
    wait_until(lib._ready.is_set)
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'] and all(r['hash_state'] == 'done' for r in lib.files()))
    return lib, a


def rec(key, size, root='r1', side='win', real=None, link=False, kind='lora', base='', sha=None, state='none',
        name=None, label=None):
    return {'key': key, 'name': name or key, 'side': side, 'path': '/p/' + key, 'real_path': real or '/p/' + key,
            'size': size, 'root_id': root, 'root_label': label or root.upper(), 'kind': kind, 'base_model': base,
            'is_link': link, 'sha256': sha, 'hash_state': state}


# ---------------------------------------------------------------- space.py (pure)

def test_every_real_file_is_counted_once_and_a_link_adds_nothing():
    records = [rec('a', 100), rec('b', 50), rec('l1', 100, real='/p/a', link=True, root='r2'),
               rec('l2', 100, real='/p/a', link=True)]
    out = space.space(records)
    assert out['total'] == {'files': 2, 'bytes': 150}
    assert [(s['root_id'], s['files'], s['bytes']) for s in out['by_source']] == [('r1', 2, 150)]  # r2 has only a link
    assert sum(e['bytes'] for e in out['by_kind']) == 150 and sum(e['bytes'] for e in out['by_base']) == 150
    # two links to a file that is not indexed are one file
    out = space.space([rec('x', 70, real='/elsewhere/f', link=True), rec('y', 70, real='/elsewhere/f', link=True)])
    assert out['total'] == {'files': 1, 'bytes': 70}


def test_the_lists_are_biggest_first_and_do_not_overlap():
    records = [rec('a', 10, root='r1', kind='lora', base='SDXL'), rec('b', 300, root='r2', kind='checkpoint', base=''),
               rec('c', 40, root='r2', kind='lora', base='SDXL', side='wsl'), rec('d', 5, root='r1', kind='vae')]
    out = space.space(records)
    assert out['total'] == {'files': 4, 'bytes': 355}
    assert [(s['root_id'], s['bytes'], s['files']) for s in out['by_source']] == [('r2', 340, 2), ('r1', 15, 2)]
    assert [(k['kind'], k['bytes']) for k in out['by_kind']] == [('checkpoint', 300), ('lora', 50), ('vae', 5)]
    assert [(b['base_model'], b['bytes']) for b in out['by_base']] == [('', 305), ('SDXL', 50)]  # '' is "Unknown" in the UI
    for key in ('by_source', 'by_kind', 'by_base'):
        assert sum(e['bytes'] for e in out[key]) == out['total']['bytes']
    assert set(out['by_source'][0]) == {'root_id', 'label', 'side', 'files', 'bytes'}


def test_the_20_biggest_real_files():
    records = [rec('f%02d' % n, n + 1) for n in range(30)] + [rec('link', 999, real='/p/f29', link=True)]
    out = space.space(records)
    assert len(out['biggest']) == 20
    assert [b['size'] for b in out['biggest']] == list(range(30, 10, -1))  # the link is not a file of its own
    assert set(out['biggest'][0]) == {'key', 'name', 'side', 'path', 'kind', 'size'}


def test_duplicates_are_counted_like_the_duplicates_tab():
    sha, sha2 = 'a' * 64, 'b' * 64
    records = [rec('a1', 100, sha=sha, state='done', name='one.safetensors'), rec('a2', 100, sha=sha, state='done'),
               rec('a3', 100, sha=sha, state='done'),
               rec('link', 100, sha=sha, state='done', real='/p/a1', link=True),  # a link: not another copy
               rec('b1', 40, sha=sha2, state='done'), rec('b2', 40, sha=sha2, state='done'),
               rec('c1', 500, sha='c' * 64, state='done'), rec('s', 10, sha=sha2, state='stale')]
    out = space.space(records)
    d = out['duplicates']
    assert d['groups'] == 2 and d['bytes'] == 200 + 40
    assert [(g['sha256'], g['count'], g['wasted']) for g in d['top']] == [(sha, 3, 200), (sha2, 2, 40)]
    assert d['top'][0]['name'] == 'one.safetensors'
    many = [rec('x%d' % n, 10 + n, sha='%064x' % n, state='done') for n in range(12)] + \
           [rec('y%d' % n, 10 + n, sha='%064x' % n, state='done') for n in range(12)]
    out = space.space(many)
    assert out['duplicates']['groups'] == 12 and len(out['duplicates']['top']) == 10
    assert out['duplicates']['top'][0]['wasted'] == 21  # most wasted space first


def test_hard_links_count_as_copies():
    sha = 'd' * 64
    out = space.space([rec('h1', 100, sha=sha, state='done'), rec('h2', 100, sha=sha, state='done')])
    assert out['total'] == {'files': 2, 'bytes': 200} and out['duplicates']['bytes'] == 100


def test_holding_is_exactly_what_empty_all_would_remove():
    held = [{'size': 100, 'emptiable': True}, {'size': 50, 'emptiable': False},
            {'size': 7, 'state': 'damaged'}, {'size': 9, 'state': 'orphan'}, {'size': 3, 'state': 'finished'},
            {'size': 11}]
    assert space.space([], held)['holding'] == {'bytes': 114, 'entries': 3, 'not_checked': 0, 'not_checked_bytes': 0}
    assert space.space([], None)['holding'] == {'bytes': 0, 'entries': 0, 'not_checked': 0, 'not_checked_bytes': 0}
    assert space.space([])['total'] == {'files': 0, 'bytes': 0}


def test_the_holding_number_is_the_holding_tabs_number():
    from rulz_model_library.ui import holding_tab
    held = [{'size': 100, 'emptiable': True}, {'size': 50, 'emptiable': False}, {'size': 7, 'state': 'damaged'},
            {'size': 3, 'state': 'finished'}, {'size': 40, 'emptiable': True, 'check_pending': True}]
    assert space.holding_total(held)['bytes'] == holding_tab.empty_all_size(held) == 103


def test_space_leaves_not_checked_entries_out_of_empty_all_and_names_them():
    """0.9.0 round 4: an entry whose kept copy was never confirmed is not Empty-all recoverable space."""
    held = [{'size': 100, 'emptiable': True, 'check_pending': False},
            {'size': 40, 'emptiable': True, 'check_pending': True}, {'size': 5, 'state': 'held', 'check_pending': True}]
    assert space.holding_total(held) == {'bytes': 100, 'entries': 1, 'not_checked': 2, 'not_checked_bytes': 45}


# ---------------------------------------------------------------- Library.space()

def test_library_space_matches_totals_and_writes_nothing(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    lib.held = lambda: [{'size': 12, 'emptiable': True}]
    before = lib._index.revision
    out = lib.space()
    assert out['total']['files'] == lib.totals()['files'] == 2
    assert out['total']['bytes'] == lib.totals()['bytes']
    assert out['holding'] == {'bytes': 12, 'entries': 1, 'not_checked': 0, 'not_checked_bytes': 0}
    assert [s['label'] for s in out['by_source']] == ['Models A']
    assert lib._index.revision == before  # no index write


def test_only_sources_that_are_on_are_counted(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    lib.held = lambda: []
    lib.set_root_enabled('win-a', False)
    assert lib.space()['total'] == {'files': 0, 'bytes': 0}


def test_a_failing_holding_listing_does_not_break_space(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)

    def boom():
        raise RuntimeError('wsl is gone')

    lib.held = boom
    out = lib.space()
    assert out['holding'] == {'bytes': 0, 'entries': 0, 'not_checked': 0, 'not_checked_bytes': 0} and out['total']['files'] == 2


def test_a_symlink_to_an_indexed_file_adds_nothing_in_a_real_library(libs, tmp_path, make_st):
    a = tmp_path / 'models'
    make_st(a / 'real.safetensors', {'w': ('F32', [8])})
    try:
        os.symlink(a / 'real.safetensors', a / 'alias.safetensors')
    except (OSError, NotImplementedError):
        pytest.skip('symlinks are not allowed here')
    lib = libs([Root('win-a', 'A', 'win', str(a), 'custom')])
    wait_until(lib._ready.is_set)
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    lib.held = lambda: []
    out = lib.space()
    assert out['total']['files'] == 1 and out['total']['bytes'] == (a / 'real.safetensors').stat().st_size


# ---------------------------------------------------------------- the re-check, Library side

def tamper(lib, key, fake='e' * 64):
    """Make the stored hash of a file something else, as if the file had changed under it."""
    row = lib._index.get(key)
    lib._index.set_hash(row['side'], row['real_path'], fake, row['size'], row['mtime'])
    return row


def recheck(lib):
    n = lib.start_verify()
    wait_until(lambda: not lib.verify_status()['running'] and lib.verify_status()['last'] is not None)
    return n


def test_a_clean_recheck_stores_ok_and_changes_no_hash(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    hashes = {r['key']: (r['sha256'], r['hash_state']) for r in lib.files()}
    assert all(r['verify'] is None for r in lib.files())
    assert recheck(lib) == 2
    recs = lib.files()
    assert all(r['verify']['state'] == 'ok' and 'changed on disk' not in r['flags'] for r in recs)
    assert {r['key']: (r['sha256'], r['hash_state']) for r in recs} == hashes
    st = lib.verify_status()
    assert st['running'] is False and st['last']['files'] == 2 and st['last']['changed'] == 0
    assert set(st) == {'running', 'done', 'total', 'bytes_done', 'bytes_total', 'last', 'next_due'}
    assert set(recs[0]['verify']) == {'state', 'checked_at', 'expected', 'found', 'error'}


def test_changed_contents_get_the_flag_and_show_in_problems_and_the_filter(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    tamper(lib, key)
    recheck(lib)
    rec_ = lib.file(key)
    assert rec_['flags'] == ['changed on disk'] and rec_['verify']['state'] == 'changed'
    assert rec_['verify']['expected'] == 'e' * 64 and rec_['verify']['found'] != 'e' * 64
    assert [r['key'] for r in lib.problems()] == [key]
    assert [r['key'] for r in lib.files(flag='changed on disk')] == [key]
    assert lib.facets()['flags'] == {'changed on disk': 1}
    assert service.FLAG_ORDER.index('changed on disk') == service.FLAG_ORDER.index('damaged?') + 1
    assert lib.verify_status()['last']['changed'] == 1


def test_a_stale_result_does_not_flag_the_file(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    tamper(lib, key)
    recheck(lib)
    assert lib.file(key)['flags'] == ['changed on disk']
    row = lib._index.get(key)
    # the hash is replaced (a normal hashing pass): the result was made for the old one
    lib._index.set_hash(row['side'], row['real_path'], 'f' * 64, row['size'], row['mtime'])
    assert lib.file(key)['flags'] == [] and lib.file(key)['verify'] is None
    # the file's mtime changes (a rescan saw it): stale too
    tamper(lib, key)
    assert lib.file(key)['flags'] == ['changed on disk']
    lib._index._conn().execute('UPDATE files SET mtime=mtime+10 WHERE key=?', (key,))
    lib._index._conn().commit()
    lib._index._bump()
    assert lib.file(key)['flags'] == []


def test_start_verify_is_refused_while_something_runs_and_while_inert(libs, tmp_path, make_st, monkeypatch):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    with lib._lock:
        lib._scan['running'] = True
    with pytest.raises(ValueError, match='scan'):
        lib.start_verify()
    with lib._lock:
        lib._scan['running'] = False
        lib._act['running'] = True
    with pytest.raises(ValueError, match='file action'):
        lib.start_verify()
    with lib._lock:
        lib._act['running'] = False
    monkeypatch.setattr(lib._hash, 'status', lambda: {'running': True, 'queue': 3, 'mode': 'hash'})
    with pytest.raises(ValueError, match='Hashing'):
        lib.start_verify()
    monkeypatch.undo()
    lib._inert = True
    for call in (lib.start_verify, lambda: lib.verify_again('x'), lambda: lib.accept_new_contents('x')):
        with pytest.raises(ValueError):
            call()


def test_start_verify_while_a_recheck_runs_says_so_and_nothing_is_due_without_hashes(libs, tmp_path, make_st):
    a = tmp_path / 'models'
    make_st(a / 'one.safetensors', {'y': ('F32', [8])})
    lib = libs([Root('win-a', 'A', 'win', str(a), 'custom')])
    wait_until(lib._ready.is_set)
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    assert lib.start_verify() == 0  # nothing has a hash yet
    assert lib.verify_status()['last']['files'] == 0 and lib._verify_last_start() is not None


def test_the_budget_limits_the_files_and_the_next_run_carries_on(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    lib._settings.verify_budget_gb = 10  # the setting is whole GB: use the rows' sizes through the helper instead
    sizes = sorted(r['size'] for r in lib.files())
    rows = lib._index.all_files()
    first = verify.due_rows(rows, {}, {'win-a'}, sizes[0])
    assert len(first) == 1 and first[0]['size'] == sizes[0]
    lib.start_verify()
    wait_until(lambda: lib.verify_status()['last'] is not None and not lib.verify_status()['running'])
    assert lib.verify_status()['last']['files'] == 2


def test_hash_again_rechecks_one_file_and_refuses_an_unhashed_one(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    tamper(lib, key)
    recheck(lib)
    assert lib.file(key)['verify']['state'] == 'changed'
    # put the right hash back (a one-off read error was the cause), then "Hash again" clears the finding
    row = lib._index.get(key)
    import hashlib
    real = hashlib.sha256(open(row['path'], 'rb').read()).hexdigest()
    lib._index.set_hash(row['side'], row['real_path'], real, row['size'], row['mtime'])
    assert lib.file(key)['flags'] == []
    tamper(lib, key, 'e' * 64)
    assert lib.verify_again(key) is True
    wait_until(lambda: lib.file(key)['verify']['state'] == 'changed' and not lib.verify_status()['running'])
    lib._index.set_hash(row['side'], row['real_path'], real, row['size'], row['mtime'])
    assert lib.verify_again(key) is True
    wait_until(lambda: lib.file(key)['verify'] is not None and lib.file(key)['verify']['state'] == 'ok')
    with pytest.raises(ValueError, match='not in the library'):
        lib.verify_again('win:nope')
    lib._index._conn().execute("UPDATE files SET hash_state='stale' WHERE key=?", (key,))
    lib._index._conn().commit()
    with pytest.raises(ValueError, match='Hash this file first'):
        lib.verify_again(key)


def test_accept_the_new_contents_takes_the_found_hash_and_copies_the_notes(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    old = 'e' * 64
    tamper(lib, key, old)
    lib._notes.set(old, note='my note', tags=['kept'], favourite=True)
    recheck(lib)
    found = lib.file(key)['verify']['found']
    before_row = lib._index.get(key)
    res = lib.accept_new_contents(key)
    assert res['ok'] and res['notes'] == 'copied' and 'copied' in res['message']
    r = lib.file(key)
    assert r['sha256'] == found and r['hash_state'] == 'done' and r['flags'] == [] and r['verify']['state'] == 'ok'
    assert (r['note'], r['tags'], r['favourite']) == ('my note', ['kept'], True)
    assert lib._notes.get(old)['note'] == 'my note'  # the old hash keeps its own: other copies may have the old contents
    after = lib._index.get(key)
    assert (after['size'], after['mtime'], after['sha_size']) == (before_row['size'], before_row['mtime'], before_row['size'])
    with pytest.raises(ValueError, match='no changed contents'):
        lib.accept_new_contents(key)  # nothing left to accept


def test_accept_does_not_overwrite_notes_the_new_hash_already_has(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    old = 'e' * 64
    tamper(lib, key, old)
    recheck(lib)
    found = lib.file(key)['verify']['found']
    lib._notes.set(old, note='old note')
    lib._notes.set(found, note='already here')
    res = lib.accept_new_contents(key)
    assert res['notes'] == 'exists' and 'nothing was copied' in res['message']
    assert lib._notes.get(found)['note'] == 'already here' and lib._notes.get(old)['note'] == 'old note'


def test_accept_with_no_notes_says_nothing_about_them(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    tamper(lib, key)
    recheck(lib)
    res = lib.accept_new_contents(key)
    assert res['notes'] == 'none' and 'copied' not in res['message']


def test_accept_refuses_a_file_that_was_not_found_changed(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    with pytest.raises(ValueError, match='no changed contents'):
        lib.accept_new_contents(key)
    recheck(lib)
    with pytest.raises(ValueError, match='no changed contents'):  # a clean result
        lib.accept_new_contents(key)
    with pytest.raises(ValueError, match='not in the library'):
        lib.accept_new_contents('win:nope')


def test_the_model_files_are_never_written_by_a_recheck(libs, tmp_path, make_st):
    lib, root = hashed_library(libs, tmp_path, make_st)
    key = lib.files()[0]['key']
    tamper(lib, key)
    snap = {p: (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob('*.safetensors')}
    recheck(lib)
    lib.accept_new_contents(key)
    assert {p: (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob('*.safetensors')} == snap
    assert sorted(os.listdir(root)) == ['loras']


# ---------------------------------------------------------------- the schedule

def test_the_schedule_starts_a_due_recheck_only_when_the_rescan_could(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st, verify_days=2)
    t0, wall = lib._started_mono, 1_000_000.0
    assert lib._auto_verify_tick(t0 + 10, wall) is False  # the first minute after the start
    assert lib._auto_verify_tick(t0 + 100, wall) is True  # never run: due
    assert lib._verify_last_start() == wall  # set when the run starts
    wait_until(lambda: lib.verify_status()['last'] is not None and not lib.verify_status()['running'])
    assert lib._auto_verify_tick(t0 + 100, wall + 86400) is False  # one day of two
    assert lib._auto_verify_tick(t0 + 100, wall + 2 * 86400) is False  # exactly two days: not older than that
    assert lib._auto_verify_tick(t0 + 100, wall + 2 * 86400 + 5) is True
    assert lib._verify_last_start() == wall + 2 * 86400 + 5


def test_a_stopped_run_is_not_retried_sooner_than_the_days(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st, verify_days=3)
    t0 = lib._started_mono
    assert lib._auto_verify_tick(t0 + 100, 5000.0) is True
    lib._hash.cancel()  # the user stops it
    assert lib._auto_verify_tick(t0 + 200, 5000.0 + 3600) is False and lib._verify_last_start() == 5000.0


def test_the_schedule_is_off_for_zero_days_busy_inert_and_closing(libs, tmp_path, make_st, monkeypatch):
    lib, _ = hashed_library(libs, tmp_path, make_st)  # verify_days 0
    t0 = lib._started_mono
    assert lib._auto_verify_tick(t0 + 100, 10.0 ** 9) is False
    lib._settings.verify_days = 1
    monkeypatch.setattr(lib, '_auto_rescan_busy', lambda: True)
    assert lib._auto_verify_tick(t0 + 100, 10.0 ** 9) is False and lib._verify_last_start() is None
    monkeypatch.undo()
    lib._inert = True
    assert lib._auto_verify_tick(t0 + 100, 10.0 ** 9) is False
    lib._inert = False
    lib._closed = True
    assert lib._auto_verify_tick(t0 + 100, 10.0 ** 9) is False
    lib._closed = False


def test_a_busy_hash_queue_holds_the_schedule_but_a_recheck_in_progress_does_not_hold_the_rescan(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st, verify_days=1)
    t0 = lib._started_mono
    import threading
    gate, started = threading.Event(), threading.Event()
    real = lib._hash._verify_windows

    def slow(job):
        started.set()
        gate.wait(10)
        return real(job)

    lib._hash._verify_windows = slow
    assert lib._auto_verify_tick(t0 + 100, 10.0 ** 9) is True
    assert started.wait(10)
    assert lib._auto_rescan_busy() is False  # a re-check can take hours: scans and file actions are not held back
    assert lib._auto_verify_tick(t0 + 100, 10.0 ** 9 + 10 * 86400) is False  # but a second run does not start on top
    gate.set()
    wait_until(lambda: not lib.verify_status()['running'])


def test_verify_status_reports_the_next_due_date(libs, tmp_path, make_st):
    lib, _ = hashed_library(libs, tmp_path, make_st)
    assert lib.verify_status()['next_due'] is None and lib.verify_status()['last'] is None
    lib._settings.verify_days = 4
    lib._wall = lambda: 777.0
    assert lib.verify_status()['next_due'] == 777.0  # never run: as soon as it is allowed
    lib._index.set_meta('verify_last_start', '1000.0')
    assert lib.verify_status()['next_due'] == 1000.0 + 4 * 86400
