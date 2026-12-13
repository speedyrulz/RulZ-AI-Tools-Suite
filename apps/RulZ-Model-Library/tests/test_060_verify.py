"""0.6.0, the disk health re-check: which files are due, how a read is judged, what is stored, the re-check job in the
hash worker (Windows read and the WSL agent's --nocache), and the settings. No network, no WSL, no real model folders."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time

import pytest

from rulz_model_library import config, fsops, hashing, verify, wsl, wsl_agent
from rulz_model_library.config import Settings
from rulz_model_library.index import Index


def wait_until(fn, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if fn():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out')


def sha_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def add_row(index, side, path, data, root='r', hashed=True, link=False, real=None, sha=None, mtime=None, key=None):
    """A file row (and, when hashed, a current hash: the real one unless sha is given)."""
    size = len(data)
    if mtime is None:
        mtime = os.stat(path).st_mtime if side == 'win' else 1000.0
    key = key or (side + ':' + path)
    index.upsert_file({'key': key, 'side': side, 'path': path, 'name': os.path.basename(path), 'folder': '/x',
                       'root_id': root, 'root_label': root.upper(), 'rel': os.path.basename(path), 'size': size,
                       'mtime': mtime, 'format': 'safetensors', 'kind': 'lora', 'is_link': link,
                       'real_path': real or path}, 1)
    if hashed:
        index.set_hash(side, real or path, sha or sha_of(data), size, mtime)
    return key


def idle(q):
    wait_until(lambda: not q.status()['running'])


@pytest.fixture
def index(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')
    yield ix
    ix.close()


@pytest.fixture
def model(tmp_path):
    p = tmp_path / 'm.safetensors'
    p.write_bytes(b'abc' * 1000)
    return p


def make_queue(index, **kw):
    done = []
    q = hashing.HashQueue(index, lambda: '', on_verify_done=done.append, **kw)
    q.done = done
    return q


def job_for(index, key):
    return verify.job_from_row(index.get(key))


# ---------------------------------------------------------------- which files are due

def row(key, size, sha='a' * 64, root='r', link=False, path=None, real=None, hashed=True, mtime=10.0, side='win'):
    return {'key': key, 'side': side, 'path': path or key, 'real_path': real or path or key, 'size': size,
            'mtime': mtime, 'sha256': sha if hashed else None, 'hash_state': 'done' if hashed else 'none',
            'sha_size': size, 'sha_mtime': mtime, 'root_id': root, 'is_link': link}


def test_only_files_with_a_current_hash_in_a_source_that_is_on_are_due():
    rows = [row('a', 10), row('b', 10, hashed=False), row('c', 10, root='off'),
            dict(row('d', 10), sha_size=11), dict(row('e', 10), sha_mtime=99.0), dict(row('f', 10), hash_state='stale')]
    assert [r['key'] for r in verify.due_rows(rows, {}, {'r'}, 10 ** 9)] == ['a']


def test_a_link_to_an_indexed_file_is_checked_through_the_real_file_once():
    real = row('real', 10, path='/m/real', real='/m/real')
    link = row('link', 10, path='/m/link', real='/m/real', link=True)
    other = row('other', 10, path='/m/o', real='/m/o')
    assert sorted(r['key'] for r in verify.due_rows([real, link, other], {}, {'r'}, 10 ** 9)) == ['other', 'real']
    # a link to a file that is not indexed is the only row of that file: it is checked
    lone = row('lone', 10, path='/m/lone', real='/elsewhere/x', link=True)
    twin = row('twin', 10, path='/m/twin', real='/elsewhere/x', link=True)
    assert [r['key'] for r in verify.due_rows([lone, twin], {}, {'r'}, 10 ** 9)] == ['lone']
    # the real file is in a source that is off: the link is checked instead
    off = row('realoff', 10, path='/m/real', real='/m/real', root='off')
    assert [r['key'] for r in verify.due_rows([off, link], {}, {'r'}, 10 ** 9)] == ['link']


def test_oldest_check_first_then_smallest_first_and_stale_counts_as_never():
    a, b, c, d = row('a', 5), row('b', 1), row('c', 3), row('d', 2)
    v = lambda r, at, **kw: dict(side='win', real_path=r['real_path'], checked_at=at, size=r['size'],
                                 mtime=r['mtime'], expected=r['sha256'], found=r['sha256'], state='ok', error=None, **kw)
    vmap = {('win', 'a'): v(a, 100.0), ('win', 'b'): v(b, 50.0), ('win', 'c'): v(c, 200.0)}
    # d was never checked: first; then b (50), a (100), c (200)
    assert [r['key'] for r in verify.due_rows([a, b, c, d], vmap, {'r'}, 10 ** 9)] == ['d', 'b', 'a', 'c']
    # never checked files are taken smallest first
    e = row('e', 1)
    assert [r['key'] for r in verify.due_rows([a, d, e], {}, {'r'}, 10 ** 9)] == ['e', 'd', 'a']


def test_a_stale_result_is_ignored_and_does_not_count_as_checked():
    a, b = row('a', 5), row('b', 6)
    stale = dict(side='win', real_path='b', checked_at=500.0, size=6, mtime=10.0, expected='f' * 64, found='f' * 64,
                 state='ok', error=None)  # made for another hash: stale
    fresh = dict(stale, real_path='a', size=5, expected=a['sha256'], found=a['sha256'], checked_at=100.0)
    order = [r['key'] for r in verify.due_rows([a, b], {('win', 'a'): fresh, ('win', 'b'): stale}, {'r'}, 10 ** 9)]
    assert order == ['b', 'a']  # b counts as never checked, so it comes first although its stale row is newer
    assert verify.valid_result(a, fresh) is fresh and verify.valid_result(b, stale) is None


def test_the_budget_stops_after_the_file_that_crosses_it():
    rows = [row('a', 40), row('b', 50), row('c', 60), row('d', 70)]
    got = [r['key'] for r in verify.due_rows(rows, {}, {'r'}, 100)]
    assert got == ['a', 'b', 'c']  # 40 + 50 = 90 < 100: c (60) is still checked whole; d waits
    assert [r['key'] for r in verify.due_rows(rows, {}, {'r'}, 40)] == ['a']
    assert [r['key'] for r in verify.due_rows(rows, {}, {'r'}, 41)] == ['a', 'b']
    assert verify.due_rows(rows, {}, {'r'}, 0) == []


def test_the_next_run_carries_on_with_the_files_not_reached():
    rows = [row('a', 40), row('b', 50), row('c', 60)]
    first = verify.due_rows(rows, {}, {'r'}, 45)
    assert [r['key'] for r in first] == ['a', 'b']
    vmap = {('win', r['real_path']): dict(side='win', real_path=r['real_path'], checked_at=1000.0, size=r['size'],
                                          mtime=r['mtime'], expected=r['sha256'], found=r['sha256'], state='ok',
                                          error=None) for r in first}
    assert [r['key'] for r in verify.due_rows(rows, vmap, {'r'}, 45)][0] == 'c'


# ---------------------------------------------------------------- judging and storing

JOB = {'key': 'k', 'side': 'win', 'path': '/p', 'real_path': '/p', 'name': 'p', 'size': 10, 'mtime': 5.0,
       'expected': 'a' * 64}


def test_judge_ok_changed_error_and_nothing():
    ok = {'sha256': 'a' * 64, 'size': 10, 'mtime': 5.0}
    assert verify.judge(JOB, ok) == ('ok', 'a' * 64, None)
    assert verify.judge(JOB, dict(ok, sha256='b' * 64)) == ('changed', 'b' * 64, None)
    assert verify.judge(JOB, {'error': 'boom'}) == ('error', None, 'boom')
    assert verify.judge(JOB, dict(ok, size=11)) is None  # not the file the index row describes: nothing is stored
    assert verify.judge(JOB, dict(ok, mtime=6.0)) is None


def test_put_verify_only_when_the_row_still_has_that_size_mtime_and_hash(index, model):
    data = model.read_bytes()
    key = add_row(index, 'win', str(model), data)
    row_ = index.get(key)
    sha = row_['sha256']
    assert index.put_verify('win', str(model), row_['size'], row_['mtime'], sha, sha, 'ok')
    assert index.verify_map()[('win', str(model))]['state'] == 'ok'
    assert not index.put_verify('win', str(model), row_['size'] + 1, row_['mtime'], sha, sha, 'ok')  # size moved
    assert not index.put_verify('win', str(model), row_['size'], row_['mtime'] + 5, sha, sha, 'ok')  # mtime moved
    assert not index.put_verify('win', str(model), row_['size'], row_['mtime'], 'f' * 64, sha, 'ok')  # other hash
    assert not index.put_verify('win', '/nope', 1, 1.0, sha, sha, 'ok')  # no such row


def test_the_verify_table_is_not_made_without_repair(tmp_path):
    Index(tmp_path / 'a.sqlite').close()
    ix = Index(tmp_path / 'b.sqlite', repair=False)
    try:
        assert ix.verify_map() == {}
        assert ix.put_verify('win', '/x', 1, 1.0, 'a', 'a', 'ok') is False
        names = {r[0] for r in ix._conn().execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert 'verify' not in names and 'files' in names
    finally:
        ix.close()
    ix = Index(tmp_path / 'c.sqlite')
    try:
        assert 'verify' in {r[0] for r in ix._conn().execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        ix.close()


def test_an_error_does_not_replace_an_earlier_changed_finding(index, model):
    key = add_row(index, 'win', str(model), model.read_bytes())
    job = job_for(index, key)
    assert verify.store(index, job, ('changed', 'b' * 64, None))
    assert not verify.store(index, job, ('error', None, 'read error'))
    assert index.get_verify('win', str(model))['state'] == 'changed'
    assert verify.store(index, job, ('ok', job['expected'], None))  # a clean read does replace it
    assert index.get_verify('win', str(model))['state'] == 'ok'


# ---------------------------------------------------------------- the re-check job in the hash worker (Windows)

def test_a_recheck_reads_the_file_through_the_uncached_reader_and_stores_ok(index, model, monkeypatch):
    key = add_row(index, 'win', str(model), model.read_bytes())
    opened = []
    real_open = fsops._open_verify
    monkeypatch.setattr(fsops, '_open_verify', lambda p: opened.append(p) or real_open(p))
    before = index.get(key)
    q = make_queue(index)
    assert q.start_verify([job_for(index, key)]) == 1
    idle(q)
    q.close()
    assert opened == [str(model)]
    v = index.get_verify('win', str(model))
    assert v['state'] == 'ok' and v['found'] == v['expected'] == before['sha256']
    after = index.get(key)  # a re-check never changes the hash columns
    for col in ('sha256', 'hash_state', 'sha_size', 'sha_mtime', 'hash_error'):
        assert after[col] == before[col]
    assert q.done and q.done[0]['files'] == 1 and q.done[0]['bytes'] == 3000 and q.done[0]['changed'] == 0


def test_changed_contents_are_found_and_the_hash_is_left_alone(index, model, monkeypatch):
    key = add_row(index, 'win', str(model), model.read_bytes(), sha='e' * 64)  # the stored hash is not the file's
    monkeypatch.setattr(index, 'set_hash', lambda *a, **k: pytest.fail('a re-check must never call set_hash'))
    monkeypatch.setattr(index, 'set_hash_error', lambda *a, **k: pytest.fail('nor set_hash_error'))
    q = make_queue(index)
    q.start_verify([job_for(index, key)])
    idle(q)
    q.close()
    v = index.get_verify('win', str(model))
    assert v['state'] == 'changed' and v['expected'] == 'e' * 64 and v['found'] == sha_of(model.read_bytes())
    assert index.get(key)['sha256'] == 'e' * 64 and index.get(key)['hash_state'] == 'done'
    assert q.done[0]['changed'] == 1


def test_a_file_changed_since_the_scan_stores_nothing(index, model):
    key = add_row(index, 'win', str(model), model.read_bytes())
    job = job_for(index, key)
    time.sleep(0.02)
    os.utime(model, (time.time() + 50, time.time() + 50))  # a different mtime from the index row
    q = make_queue(index)
    q.start_verify([job])
    idle(q)
    q.close()
    assert index.get_verify('win', str(model)) is None
    assert q.done[0]['files'] == 0 and q.done[0]['skipped'] == 1


def test_a_file_that_changes_while_it_is_read_is_an_error_not_changed(index, model, monkeypatch):
    key = add_row(index, 'win', str(model), model.read_bytes())
    real_open = fsops._open_verify

    def open_and_touch(path):
        f = real_open(path)
        with open(path, 'ab') as w:  # the file grows while it is being read
            w.write(b'more')
        return f

    monkeypatch.setattr(fsops, '_open_verify', open_and_touch)
    q = make_queue(index)
    q.start_verify([job_for(index, key)])
    idle(q)
    q.close()
    v = index.get_verify('win', str(model))
    assert v['state'] == 'error' and 'changed while' in v['error']
    assert q.done[0]['errors'] == 1 and q.done[0]['changed'] == 0


def test_an_unreadable_file_is_an_error_result(index, model, monkeypatch):
    key = add_row(index, 'win', str(model), model.read_bytes())

    def boom(path):
        raise PermissionError('denied')

    monkeypatch.setattr(fsops, '_open_verify', boom)
    q = make_queue(index)
    q.start_verify([job_for(index, key)])
    idle(q)
    q.close()
    v = index.get_verify('win', str(model))
    assert v['state'] == 'error' and 'denied' in v['error']


def test_a_hash_job_queued_later_goes_before_the_waiting_recheck_jobs(index, tmp_path):
    files = []
    for n in range(4):
        p = tmp_path / ('m%d.safetensors' % n)
        p.write_bytes(b'x%d' % n * 100)
        files.append(p)
    keys = [add_row(index, 'win', str(p), p.read_bytes()) for p in files[:3]]
    new = add_row(index, 'win', str(files[3]), files[3].read_bytes(), hashed=False)
    order = []
    q = make_queue(index)
    real_verify, real_hash = q._verify_windows, q._hash_windows

    def verify_one(job):
        order.append('verify:' + job['key'])
        if len(order) == 1:
            q.start([new])  # a hash job arrives while the first re-check job is being read
        return real_verify(job)

    q._verify_windows = verify_one
    q._hash_windows = lambda path: order.append('hash:' + path) or real_hash(path)
    q.start_verify([job_for(index, k) for k in keys])
    idle(q)
    q.close()
    # the hash job goes before the two re-check jobs that were still waiting
    assert [o.split(':')[0] for o in order] == ['verify', 'hash', 'verify', 'verify']
    assert order[1] == 'hash:' + str(files[3])
    assert index.get(new)['sha256']  # and the normal hashing did store its hash
    assert q.done[0]['files'] == 3


def test_pause_holds_the_recheck_jobs_and_cancel_drops_the_rest(index, tmp_path):
    keys = []
    for n in range(3):
        p = tmp_path / ('m%d.safetensors' % n)
        p.write_bytes(b'y%d' % n * 100)
        keys.append(add_row(index, 'win', str(p), p.read_bytes()))
    q = make_queue(index)
    real, seen = q._verify_windows, []
    first, release = threading.Event(), threading.Event()

    def slow(job):
        seen.append(job['key'])
        first.set()
        release.wait(10)
        return real(job)

    q._verify_windows = slow
    q.start_verify([job_for(index, k) for k in keys])
    assert first.wait(10)
    q.pause()  # the shared Pause: nothing more is read
    release.set()
    time.sleep(0.8)
    assert len(seen) == 1 and q.status()['paused'] and q.verify_state()['running']
    q.cancel()  # the shared cancel: the file being read stops and the queue is dropped
    idle(q)
    assert len(seen) == 1 and q.verify_state()['running'] is False and q.status()['mode'] == 'hash'
    assert index.verify_map() == {}
    assert q.done and q.done[-1]['files'] == 0
    q.close()


def test_status_says_verify_while_a_recheck_is_the_current_job(index, model, monkeypatch):
    key = add_row(index, 'win', str(model), model.read_bytes())
    gate, started = threading.Event(), threading.Event()
    q = make_queue(index)
    real = q._verify_windows

    def slow(job):
        started.set()
        gate.wait(10)
        return real(job)

    q._verify_windows = slow
    q.start_verify([job_for(index, key)])
    assert started.wait(10)
    st = q.status()
    assert st['mode'] == 'verify' and st['running'] and st['current'] == key and st['total_bytes'] == 3000
    assert q.verify_state()['running'] and q.current_key() is None  # the row is not shown as "hashing"
    gate.set()
    idle(q)
    q.close()


def test_a_file_blocked_by_a_file_action_is_skipped(index, model):
    key = add_row(index, 'win', str(model), model.read_bytes())
    q = make_queue(index)
    q.release('win', str(model))  # a file action owns it
    assert q.start_verify([job_for(index, key)]) == 0
    q.unblock('win', str(model))
    assert q.start_verify([job_for(index, key)]) == 1
    idle(q)
    q.close()


def test_front_puts_a_file_first_in_line_and_a_queued_file_is_not_added_twice(index, tmp_path):
    keys = []
    for n in range(3):
        p = tmp_path / ('m%d.safetensors' % n)
        p.write_bytes(b'z%d' % n * 100)
        keys.append(add_row(index, 'win', str(p), p.read_bytes()))
    q = make_queue(index)
    q.pause()
    assert q.start_verify([job_for(index, k) for k in keys[:2]]) == 2
    q._gate.clear()
    assert q.start_verify([job_for(index, keys[2])], front=False) == 1
    q._gate.clear()
    assert q.start_verify([job_for(index, keys[0])]) == 0  # already queued
    q._gate.clear()
    assert q.start_verify([job_for(index, keys[2])], front=True) == 0  # queued: moved to the front
    assert [j['key'] for j in q._vpending][:1] == [keys[2]] or q.verify_state()['current'] == keys[2]
    q.close()


def test_normal_hashing_still_stores_the_hash_and_calls_on_idle(index, model):
    key = add_row(index, 'win', str(model), model.read_bytes(), hashed=False)
    idled = []
    q = hashing.HashQueue(index, lambda: '', on_idle=lambda: idled.append(1))
    q.start([key])
    idle(q)
    q.close()
    assert index.get(key)['sha256'] == sha_of(model.read_bytes()) and idled == [1]


def test_a_recheck_only_run_does_not_run_the_after_hashing_hook(index, model):
    key = add_row(index, 'win', str(model), model.read_bytes())
    idled = []
    q = hashing.HashQueue(index, lambda: '', on_idle=lambda: idled.append(1), on_verify_done=lambda s: None)
    q.start_verify([job_for(index, key)])
    idle(q)
    q.close()
    assert idled == []


# ---------------------------------------------------------------- WSL: the agent's hash --nocache

WSL_PATH = '/home/u/m.safetensors'


def wsl_queue(index, monkeypatch, sha, size=100, mtime=1000.0):
    calls = []

    def fake(distro, args, on_line, cancel=None, **kw):
        calls.append(list(args))
        on_line({'type': 'hash', 'sha256': sha, 'size': size, 'mtime': mtime})
        return 0

    monkeypatch.setattr(wsl, 'run_agent', fake)
    q = hashing.HashQueue(index, lambda: 'Ubuntu', on_verify_done=lambda s: None)
    return q, calls


def test_a_wsl_recheck_passes_nocache_and_a_normal_hash_does_not(index, monkeypatch):
    key = add_row(index, 'wsl', WSL_PATH, b'q' * 100, sha='c' * 64)
    q, calls = wsl_queue(index, monkeypatch, 'c' * 64)
    q.start_verify([job_for(index, key)])
    idle(q)
    assert calls == [['hash', '--nocache', WSL_PATH]]
    assert index.get_verify('wsl', WSL_PATH)['state'] == 'ok'
    other = add_row(index, 'wsl', '/home/u/n.safetensors', b'r' * 100, hashed=False)
    q.start([other])
    idle(q)
    q.close()
    assert calls[-1] == ['hash', '/home/u/n.safetensors']


def test_a_wsl_recheck_finds_changed_contents(index, monkeypatch):
    key = add_row(index, 'wsl', WSL_PATH, b'q' * 100, sha='c' * 64)
    q, _ = wsl_queue(index, monkeypatch, 'd' * 64)
    q.start_verify([job_for(index, key)])
    idle(q)
    q.close()
    v = index.get_verify('wsl', WSL_PATH)
    assert v['state'] == 'changed' and v['found'] == 'd' * 64 and index.get(key)['sha256'] == 'c' * 64


def test_a_wsl_recheck_of_a_file_that_is_not_the_row_stores_nothing(index, monkeypatch):
    key = add_row(index, 'wsl', WSL_PATH, b'q' * 100, sha='c' * 64)
    q, _ = wsl_queue(index, monkeypatch, 'd' * 64, size=101)  # the agent saw another size
    q.start_verify([job_for(index, key)])
    idle(q)
    q.close()
    assert index.get_verify('wsl', WSL_PATH) is None


def test_the_agent_drops_cached_pages_only_with_nocache(tmp_path, monkeypatch, capsys):
    p = tmp_path / 'f.bin'
    p.write_bytes(b'hello' * 1000)
    dropped = []
    monkeypatch.setattr(wsl_agent.fsops, '_drop_cache', lambda fd: dropped.append(fd))  # the agent's own import of it
    assert wsl_agent.cmd_hash([str(p)]) == 0
    assert dropped == []
    out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert out[-1]['sha256'] == sha_of(p.read_bytes())
    assert wsl_agent.cmd_hash(['--nocache', str(p)]) == 0
    assert len(dropped) == 1
    out = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert out[-1]['type'] == 'hash' and out[-1]['sha256'] == sha_of(p.read_bytes())
    assert wsl_agent.cmd_hash(['--nocache']) == 2  # still exactly one path
    assert wsl_agent.cmd_hash(['--nocache', str(p), 'x']) == 2


# ---------------------------------------------------------------- settings

def test_the_two_settings_have_defaults_and_fall_back_when_invalid():
    s = Settings()
    assert s.verify_days == 0 and s.verify_budget_gb == 200
    good, bad = config._check_settings({'verify_days': 30, 'verify_budget_gb': 500})
    assert (good.verify_days, good.verify_budget_gb, bad) == (30, 500, [])
    for days in (-1, 366, 1.5, '7', True, None):
        got, bad = config._check_settings({'verify_days': days})
        assert got.verify_days == 0 and bad == ['verify_days'], days
    for gb in (9, 100001, 20.5, '50', False):
        got, bad = config._check_settings({'verify_budget_gb': gb})
        assert got.verify_budget_gb == 200 and bad == ['verify_budget_gb'], gb
    assert config._check_settings({'verify_days': 365, 'verify_budget_gb': 10})[1] == []
    assert config._check_settings({'verify_budget_gb': 100000})[1] == []


def test_the_settings_round_trip_through_the_file(tmp_path):
    config.save_settings(Settings(verify_days=14, verify_budget_gb=75), tmp_path)
    s, st = config.read_settings(tmp_path)
    assert (s.verify_days, s.verify_budget_gb, st.state) == (14, 75, 'ok')


def test_schedule_helpers():
    assert verify.next_due(0, 100.0, 500.0) is None
    assert verify.next_due(7, None, 500.0) == 500.0
    assert verify.next_due(7, 1000.0, 5.0) == 1000.0 + 7 * 86400
    assert verify.is_due(7, None, 5.0) is True
    assert verify.is_due(7, 1000.0, 1000.0 + 7 * 86400) is False
    assert verify.is_due(7, 1000.0, 1000.0 + 7 * 86400 + 1) is True
    assert verify.is_due(0, None, 5.0) is False


# ---------------------------------------------------------------- notes: copy to another hash

def test_notes_copy_to_another_hash_only_when_it_has_none(tmp_path):
    from rulz_model_library.notes import NotesStore
    store = NotesStore(tmp_path)
    old, new, other = 'a' * 64, 'b' * 64, 'c' * 64
    assert store.copy_to(old, new) == 'none'  # the old hash has nothing
    store.set(old, note='n', tags=['t'], favourite=True)
    assert store.copy_to(old, old) == 'none' and store.copy_to(old, 'nothex') == 'none'
    assert store.copy_to(old, new) == 'copied'
    assert (store.get(new)['note'], store.get(new)['tags'], store.get(new)['favourite']) == ('n', ['t'], True)
    assert store.get(old)['note'] == 'n'  # the old hash keeps its own
    store.set(other, note='mine')
    assert store.copy_to(old, other) == 'exists' and store.get(other)['note'] == 'mine'
    assert NotesStore(tmp_path).get(new)['note'] == 'n'  # saved


def test_notes_copy_is_refused_when_the_notes_file_is_read_only(tmp_path):
    from rulz_model_library.notes import NotesStore
    good = NotesStore(tmp_path)
    good.set('a' * 64, note='n')
    (tmp_path / 'notes.json').write_text('not json', encoding='utf-8')
    store = NotesStore(tmp_path)
    assert store.status()['read_only']
    assert store.copy_to('a' * 64, 'b' * 64) == 'none'  # nothing readable to copy from
