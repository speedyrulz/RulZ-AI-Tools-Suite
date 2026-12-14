"""0.9.0 Keep one copy of each: the keeper rules of plan_batch(keep=...), the same-physical-file check, hard links
("frees no space"), the run-time keeper re-check, the put-back when the keeper vanishes with the held file, and
keep_one_plan's rules. Windows files for real on temp folders (conftest holding folders)."""
import dataclasses
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

from rulz_model_library import batch, sources
from rulz_model_library.batch import physical
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library, PlanChanged

IS_WIN = sys.platform.startswith('win')


def wait_until(cond, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


def wait_action(lib):
    wait_until(lambda: not lib.action_status()['running'])
    return lib.action_status()


def scan_and_wait(lib):
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])


def hash_and_wait(lib, keys=None):
    lib.start_hashing(keys)
    wait_until(lambda: not lib.hash_status()['running'])


def log_lines(tmp_path):
    p = tmp_path / 'data' / 'actions.log'
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def libs(tmp_path):
    made = []

    def make(roots, **kw):
        lib = Library(Settings(roots=roots, hash_auto=False, **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


@pytest.fixture
def copies(tmp_path, make_st):
    """The same file in three folders (models oldest, more newest, third between) and one different file."""
    out = {}
    for i, (folder, t) in enumerate((('models', 1000.0), ('more', 3000.0), ('third', 2000.0))):
        p = make_st(tmp_path / folder / 'x.safetensors', {'w': ('F32', [8])}, {'same': 'yes'})
        os.utime(p, (t, t))
        out[folder] = p
    out['other'] = make_st(tmp_path / 'models' / 'y.safetensors', {'w': ('F32', [9])})
    return out


def roots3(tmp_path, kinds=('custom', 'custom', 'custom')):
    return [Root('r-models', 'Models', 'win', str(tmp_path / 'models'), kinds[0]),
            Root('r-more', 'More', 'win', str(tmp_path / 'more'), kinds[1]),
            Root('r-third', 'Third', 'win', str(tmp_path / 'third'), kinds[2])]


def k(p):
    return 'win:' + str(p)


def ready(libs, tmp_path, **kw):
    lib = libs(roots3(tmp_path), **kw)
    scan_and_wait(lib)
    hash_and_wait(lib)
    return lib


# ---------------------------------------------------------------- one physical form

D = ('Ubuntu-24.04',)


@pytest.mark.parametrize('a,b,same', [
    (('win', '\\\\wsl.localhost\\Ubuntu-24.04\\home\\u\\x.st'), ('wsl', '/home/u/x.st'), True),
    (('win', '\\\\wsl$\\Ubuntu-24.04\\home\\u\\x.st'), ('wsl', '/home/u/x.st'), True),
    (('win', '\\\\WSL.LOCALHOST\\ubuntu-24.04\\home\\u\\x.st'), ('wsl', '/home/u/x.st'), True),
    (('win', '\\\\wsl.localhost\\Other\\home\\u\\x.st'), ('wsl', '/home/u/x.st'), False),  # another distro
    (('win', '\\\\wsl.localhost\\Ubuntu-24.04\\home\\u\\X.st'), ('wsl', '/home/u/x.st'), False),  # case kept in WSL
    (('wsl', '/mnt/c/Models/X.st'), ('win', 'C:\\models\\x.st'), True),
    (('win', '\\\\wsl.localhost\\Ubuntu-24.04\\mnt\\c\\Models\\X.st'), ('win', 'C:\\models\\x.st'), True),
    (('wsl', '/mnt/d/Models/X.st'), ('win', 'C:\\models\\x.st'), False),
    (('win', 'C:\\Models\\..\\Models\\X.st'), ('win', 'c:/models/x.st'), True),
    (('wsl', '/home/u/a/../x.st'), ('wsl', '/home/u/x.st'), True),
])
def test_physical_forms(a, b, same):
    assert (physical(*a, distros=D, windows_host=True) == physical(*b, distros=D, windows_host=True)) is same


def test_physical_on_a_linux_host_keeps_win_paths_as_they_are():
    assert physical('win', '/data/X.st', D, windows_host=False) == ('win', '/data/X.st')
    assert physical('win', '/data/X.st', D, windows_host=False) != physical('win', '/data/x.st', D, windows_host=False)


# ---------------------------------------------------------------- keep pairs in plan_batch and delete_many

def test_a_keep_pair_holds_the_copy_and_leaves_the_keeper(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    ans = lib.plan_batch([b], keep={b: a})
    (item,) = ans['items']
    assert item['included'] and item['keeper_key'] == a and not item['frees_no_space'] and item['refusal'] == ''
    lib.delete_many([b], keep={b: a}, fingerprint=ans['fingerprint'])
    last = wait_action(lib)['last']
    assert last['ok'], last
    assert copies['models'].exists() and not copies['more'].exists()


def test_the_keepers_size_and_mtime_are_in_the_fingerprint(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    fp = lib.plan_batch([b], keep={b: a})['fingerprint']
    assert lib.plan_batch([b], keep={b: k(copies['third'])})['fingerprint'] != fp  # another keeper
    assert lib.plan_batch([b])['fingerprint'] != fp  # no keeper
    os.utime(copies['models'], (1500.0, 1500.0))
    scan_and_wait(lib)
    hash_and_wait(lib)
    with pytest.raises(PlanChanged):
        lib.delete_many([b], keep={b: a}, fingerprint=fp)
    assert copies['more'].exists()


def refusal(lib, key, keeper, keys=None):
    ans = lib.plan_batch(keys or [key], keep={key: keeper})
    item = next(i for i in ans['items'] if i['key'] == key)
    assert not item['included']
    return item['refusal']


def test_keeper_without_a_finished_hash(libs, tmp_path, copies):
    lib = libs(roots3(tmp_path))
    scan_and_wait(lib)
    hash_and_wait(lib, [k(copies['more'])])
    assert 'no finished, current hash' in refusal(lib, k(copies['more']), k(copies['models']))
    hash_and_wait(lib, [k(copies['models'])])
    assert refusal_free(lib, k(copies['more']), k(copies['models']))


def refusal_free(lib, key, keeper):
    (item,) = lib.plan_batch([key], keep={key: keeper})['items']
    return item['included'] and item['refusal'] == ''


def test_file_without_a_finished_hash(libs, tmp_path, copies):
    lib = libs(roots3(tmp_path))
    scan_and_wait(lib)
    hash_and_wait(lib, [k(copies['models'])])
    assert 'This file has no finished' in refusal(lib, k(copies['more']), k(copies['models']))


def test_keeper_with_other_contents(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    assert 'other contents' in refusal(lib, k(copies['more']), k(copies['other']))


def test_keeper_in_the_delete_set(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    ans = lib.plan_batch([a, b], keep={b: a})
    items = {i['key']: i for i in ans['items']}
    assert 'also in the list' in items[b]['refusal']
    assert 'kept copy of another file' in items[a]['refusal']
    assert ans['total_bytes'] == 0


def test_keeper_in_a_turned_off_or_hf_folder(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    lib.set_root_enabled('r-models', False)
    assert 'turned off' in refusal(lib, k(copies['more']), k(copies['models']))
    lib.set_root_enabled('r-models', True)
    lib._settings = dataclasses.replace(lib._settings, roots=[dataclasses.replace(r, kind='hf_cache')
                                                              if r.id == 'r-models' else r for r in lib._settings.roots])
    assert 'Hugging Face cache' in refusal(lib, k(copies['more']), k(copies['models']))


def test_keeper_or_file_with_a_problem_flag(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    row = lib._index.get(k(copies['models']))
    assert lib._index.put_verify('win', row['real_path'], row['size'], row['mtime'], row['sha256'], 'f' * 64,
                                 'changed')
    assert 'kept copy has a problem (changed on disk)' in refusal(lib, k(copies['more']), k(copies['models']))
    assert 'This file has a problem (changed on disk)' in refusal(lib, k(copies['models']), k(copies['more']))
    assert refusal_free(lib, k(copies['more']), k(copies['third']))  # 'duplicate' is fine


@pytest.mark.skipif(not IS_WIN, reason='a directory junction')
def test_the_kept_file_seen_through_another_path(libs, tmp_path, copies):
    import _winapi
    alias = tmp_path / 'alias'
    _winapi.CreateJunction(str(tmp_path / 'models'), str(alias))
    lib = libs(roots3(tmp_path) + [Root('r-alias', 'Alias', 'win', str(alias), 'custom')])
    scan_and_wait(lib)
    hash_and_wait(lib)
    via = k(alias / 'x.safetensors')
    assert lib.file(via) is not None
    assert refusal(lib, via, k(copies['models'])) == batch.SAME_FILE
    assert refusal(lib, k(copies['models']), via) == batch.SAME_FILE
    # not paired with it, but still the kept file of another pair: refused too
    ans = lib.plan_batch([k(copies['more']), via], keep={k(copies['more']): k(copies['models'])})
    assert [i['refusal'] for i in ans['items']] == ['', batch.SAME_FILE]
    # two names of one file in one batch: the second is refused
    ans = lib.plan_batch([k(copies['models']), via])
    assert ans['items'][0]['included'] and 'already in this list' in ans['items'][1]['refusal']


def test_a_hard_link_frees_no_space_and_is_left_out_unless_included(libs, tmp_path, copies):
    copies['more'].unlink()
    os.link(copies['models'], copies['more'])
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    (item,) = lib.plan_batch([b], keep={b: a})['items']
    assert item['frees_no_space'] and not item['included'] and item['refusal'] == ''
    with pytest.raises(ValueError, match='None of these'):
        lib.delete_many([b], keep={b: a}, fingerprint=item and lib.plan_batch([b], keep={b: a})['fingerprint'])
    ans = lib.plan_batch([b], keep={b: a}, include_no_space=[b])
    assert ans['items'][0]['included'] and ans['items'][0]['frees_no_space']
    assert ans['total_bytes'] == 0  # moving a hard link frees nothing
    lib.delete_many([b], keep={b: a}, include_no_space=[b], fingerprint=ans['fingerprint'])
    assert wait_action(lib)['last']['ok']
    assert copies['models'].exists() and not copies['more'].exists()


# ---------------------------------------------------------------- run time: the keeper re-check and the put-back

def test_a_keeper_changed_on_disk_stops_the_batch(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b, c = k(copies['models']), k(copies['more']), k(copies['third'])
    fp = lib.plan_batch([b, c], keep={b: a, c: a})['fingerprint']
    with open(copies['models'], 'ab') as f:  # the keeper changes after the dialog: the plan changed (round 5)
        f.write(b'!')
    with pytest.raises(PlanChanged):
        lib.delete_many([b, c], keep={b: a, c: a}, fingerprint=fp)
    os.truncate(copies['models'], os.path.getsize(copies['models']) - 1)
    os.utime(copies['models'], (1000.0, 1000.0))
    fp = lib.plan_batch([b, c], keep={b: a, c: a})['fingerprint']
    real = batch.recheck_source

    def change_then_check(lib_, e):  # the keeper changes while the batch runs, right before its re-check
        with open(copies['models'], 'ab') as f:
            f.write(b'!')
        return real(lib_, e)

    monkeypatch.setattr(batch, 'recheck_source', change_then_check)
    lib.delete_many([b, c], keep={b: a, c: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and last['done_names'] == [] and 'kept copy changed on disk' in last['message']
    assert copies['more'].exists() and copies['third'].exists()


def test_a_keeper_that_left_the_index_stops_the_batch(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b, c = k(copies['models']), k(copies['more']), k(copies['third'])
    real = Library._run_one
    gone = {'done': False}

    def one(self, info, batch=None, before=None):
        out = real(self, info, batch, before)
        if not gone['done']:
            gone['done'] = True
            self._index.delete_key(a)
        return out

    monkeypatch.setattr(Library, '_run_one', one)
    lib.delete_many([b, c], keep={b: a, c: a}, fingerprint=lib.plan_batch([b, c], keep={b: a, c: a})['fingerprint'])
    last = wait_action(lib)['last']
    assert not last['ok'] and last['done_names'] == ['x.safetensors'] and 'not in the library' in last['message']
    assert not copies['more'].exists() and copies['third'].exists()


def test_a_keeper_that_vanishes_with_the_held_file_is_put_back(libs, tmp_path, copies, monkeypatch):
    """A fake where holding the file also takes the keeper away (they were one file): the held file is restored at
    once and the batch stops with the spec's message."""
    lib = ready(libs, tmp_path)
    a, b, c = k(copies['models']), k(copies['more']), k(copies['third'])
    real = lib._op
    away = tmp_path / 'away.safetensors'

    def op(side, req, *args, **kw):
        out = real(side, req, *args, **kw)
        if req.get('op') == 'hold' and not req.get('dry_run'):
            shutil.move(str(copies['models']), str(away))
        return out

    monkeypatch.setattr(lib, '_op', op)
    fp = lib.plan_batch([b, c], keep={b: a, c: a})['fingerprint']
    lib.delete_many([b, c], keep={b: a, c: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and batch.KEEPER_GONE in last['message']
    assert last['done_names'] == [] and last['not_done_names'] == ['x.safetensors', 'x.safetensors']
    assert copies['more'].exists() and copies['third'].exists()  # put back; the next one never went
    assert lib.held() == []
    lines = log_lines(tmp_path)
    bid = lines[0]['action']
    assert [(x['event'], x['op']) for x in lines] == [('start', 'batch'), ('start', 'delete'), ('end', 'delete'),
                                                      ('start', 'batch-check'), ('start', 'restore'),
                                                      ('end', 'restore'), ('end', 'batch-check'), ('end', 'batch')]
    assert all(x.get('batch') == bid for x in lines[1:-1] if x['event'] == 'start')
    assert lines[5]['ok'] is True and lines[6]['ok'] is False and lines[6]['result'] == {'state': 'back'}
    assert lines[3]['held']['id'] and lines[3]['action'] == lines[6]['action']


def test_a_failed_put_back_says_where_the_file_is(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    real = lib._op

    def op(side, req, *args, **kw):
        if req.get('op') == 'restore':
            raise batch.OpFailed('exists', 'blocked (test)')
        out = real(side, req, *args, **kw)
        if req.get('op') == 'hold' and not req.get('dry_run'):
            copies['models'].unlink()
        return out

    monkeypatch.setattr(lib, '_op', op)
    lib.delete_many([b], keep={b: a}, fingerprint=lib.plan_batch([b], keep={b: a})['fingerprint'])
    last = wait_action(lib)['last']
    assert not last['ok'] and 'Putting %s back failed' % copies['more'] in last['message']
    assert 'Restore' in last['message']
    assert 'It was put back' not in last['message']
    assert last['done_names'] == ['x.safetensors'] and len(lib.held()) == 1


# ---------------------------------------------------------------- keep_one_plan

def group(plan, sha=None):
    gs = [g for g in plan if sha is None or g['sha256'] == sha]
    assert len(gs) == 1
    return gs[0]


@pytest.mark.parametrize('rule,root,keeper', [
    ('oldest', '', 'models'), ('newest', '', 'more'), ('folder', 'r-third', 'third'), ('folder', 'r-more', 'more'),
])
def test_keep_one_plan_rules(libs, tmp_path, copies, rule, root, keeper):
    lib = ready(libs, tmp_path)
    g = group(lib.keep_one_plan(rule, root))
    assert g['keeper_key'] == k(copies[keeper])
    assert sorted(g['delete_keys']) == sorted(k(copies[n]) for n in ('models', 'more', 'third') if n != keeper)
    assert g['left_alone'] == [] and g['skipped'] == ''


def test_keep_one_plan_shortest_path_and_ties_by_key(libs, tmp_path, make_st):
    ps = []
    for folder in ('aa', 'b', 'cc'):
        p = make_st(tmp_path / folder / 'x.safetensors', {'w': ('F32', [8])}, {'same': 'yes'})
        os.utime(p, (5000.0, 5000.0))
        ps.append(p)
    lib = libs([Root('r' + f, f, 'win', str(tmp_path / f), 'custom') for f in ('aa', 'b', 'cc')])
    scan_and_wait(lib)
    hash_and_wait(lib)
    assert group(lib.keep_one_plan('shortest'))['keeper_key'] == k(ps[1])
    assert group(lib.keep_one_plan('oldest'))['keeper_key'] == k(ps[0])  # same time: the smaller key
    assert group(lib.keep_one_plan('newest'))['keeper_key'] == k(ps[0])


def test_keep_one_plan_leaves_alone_hf_flagged_and_turned_off_copies(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    lib.set_root_enabled('r-third', False)
    lib._settings = dataclasses.replace(lib._settings, roots=[dataclasses.replace(r, kind='hf_cache')
                                                              if r.id == 'r-more' else r for r in lib._settings.roots])
    g = group(lib.keep_one_plan('newest'))
    reasons = {x['key']: x['reason'] for x in g['left_alone']}
    assert 'look-only' in reasons[k(copies['more'])] and 'turned off' in reasons[k(copies['third'])]
    assert g['keeper_key'] == k(copies['models']) and g['delete_keys'] == []
    assert g['skipped'].startswith('Nothing to move')


def test_keep_one_plan_skips_a_group_with_no_possible_keeper(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    for name in ('models', 'more', 'third'):
        row = lib._index.get(k(copies[name]))
        lib._index.put_verify('win', row['real_path'], row['size'], row['mtime'], row['sha256'], 'f' * 64, 'changed')
    g = group(lib.keep_one_plan('oldest'))
    assert g['keeper_key'] == '' and g['delete_keys'] == [] and len(g['left_alone']) == 3
    assert all('changed on disk' in x['reason'] for x in g['left_alone'])
    assert g['skipped'].startswith('No copy here can be kept')


@pytest.mark.skipif(not IS_WIN, reason='a directory junction')
def test_keep_one_plan_sends_one_name_of_a_file_only(libs, tmp_path, copies):
    import _winapi
    alias = tmp_path / 'alias'
    _winapi.CreateJunction(str(tmp_path / 'more'), str(alias))
    lib = libs(roots3(tmp_path) + [Root('r-alias', 'Alias', 'win', str(alias), 'custom')])
    scan_and_wait(lib)
    hash_and_wait(lib)
    g = group(lib.keep_one_plan('oldest'))
    assert g['keeper_key'] == k(copies['models'])
    assert len(g['delete_keys']) == 2  # more (or its alias) and third
    reasons = [x['reason'] for x in g['left_alone']]
    assert len(reasons) == 1 and 'seen through another path' in reasons[0]


def test_keep_one_plan_refuses_unknown_rules_and_folders(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    with pytest.raises(ValueError, match='Unknown rule'):
        lib.keep_one_plan('largest')
    with pytest.raises(ValueError, match='turned on'):
        lib.keep_one_plan('folder', 'nope')


def test_keep_one_then_delete_many_end_to_end(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    g = group(lib.keep_one_plan('oldest'))
    keep = {d: g['keeper_key'] for d in g['delete_keys']}
    ans = lib.plan_batch(g['delete_keys'], keep=keep)
    assert all(i['included'] for i in ans['items'])
    lib.delete_many(g['delete_keys'], keep=keep, fingerprint=ans['fingerprint'])
    last = wait_action(lib)['last']
    assert last['ok'] and len(last['done_names']) == 2
    assert copies['models'].exists() and not copies['more'].exists() and not copies['third'].exists()
    assert lib.duplicates() == []


# ---------------------------------------------------------------- review fixes (0.9.0 core review)

def fp_of(lib, keys, keep=None):
    return lib.plan_batch(keys, keep=keep)['fingerprint']


@pytest.mark.parametrize('a,b,same', [
    (('win', '\\\\?\\C:\\models\\a.st'), ('win', 'C:\\models\\a.st'), True),
    (('win', '\\\\.\\C:\\models\\a.st'), ('win', 'C:\\models\\a.st'), True),
    (('win', 'C:\\models\\a.st.'), ('win', 'C:\\models\\a.st'), True),
    (('win', 'C:\\models. \\a.st  '), ('win', 'C:\\models\\a.st'), True),
    (('win', 'c:/models//a.st'), ('win', 'C:\\models\\a.st'), True),
    (('win', '\\\\?\\UNC\\wsl.localhost\\Ubuntu-24.04\\mnt\\c\\models\\a.st'), ('win', 'C:\\models\\a.st'), True),
    (('win', '\\\\wsl$\\Debian\\h\\x'), ('win', '\\\\wsl.localhost\\debian\\h\\x'), True),  # any distro
    (('win', '\\\\wsl$\\Debian\\h\\x'), ('wsl', '/h/x'), False),  # another distro than the configured one
    (('win', '\\\\wsl$\\Debian\\h\\x'), ('win', '\\\\wsl$\\Arch\\h\\x'), False),
    (('win', '\\\\wsl$\\Debian\\mnt\\c\\models\\a.st'), ('win', 'C:\\models\\a.st'), True),
    (('wsl', '//mnt/c/models/a.st'), ('win', 'C:\\models\\a.st'), True),
    (('wsl', '/home//u///x.st'), ('wsl', '/home/u/x.st'), True),
])
def test_physical_alias_spellings(a, b, same):
    assert (physical(*a, distros=D, windows_host=True) == physical(*b, distros=D, windows_host=True)) is same


def test_physical_without_any_distro_still_joins_wsl_hosts():
    assert physical('win', '\\\\wsl$\\Ubuntu\\h\\x', (), True) == physical('win', '\\\\wsl.localhost\\Ubuntu\\h\\x',
                                                                           (), True)


@pytest.mark.skipif(not IS_WIN, reason='8.3 short names are a Windows thing')
def test_physical_expands_a_short_name(tmp_path):
    import ctypes
    long_dir = tmp_path / 'averylongfoldername'
    long_dir.mkdir()
    (long_dir / 'a.st').write_bytes(b'x')
    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(long_dir / 'a.st'), buf, 1024)
    if not n or '~' not in buf.value:
        pytest.skip('this volume makes no 8.3 names')
    assert physical('win', buf.value, D) == physical('win', str(long_dir / 'a.st'), D)


def test_a_keep_pair_needs_a_fingerprint(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    with pytest.raises(ValueError, match='fingerprint'):
        lib.delete_many([b], keep={b: a})
    assert copies['more'].exists()


def test_the_index_failing_after_the_move_still_checks_the_keeper_and_puts_back(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    real_op, real_del = lib._op, lib._index.delete_key
    away = tmp_path / 'away.safetensors'

    def op(side, req, *args, **kw):
        out = real_op(side, req, *args, **kw)
        if req.get('op') == 'hold' and not req.get('dry_run'):
            shutil.move(str(copies['models']), str(away))
        return out

    def delete_key(key):
        if key == b:
            raise RuntimeError('index write failed (test)')
        return real_del(key)

    fp = fp_of(lib, [b], {b: a})
    monkeypatch.setattr(lib, '_op', op)
    monkeypatch.setattr(lib._index, 'delete_key', delete_key)
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and batch.KEEPER_GONE in last['message']
    assert copies['more'].exists() and lib.held() == [] and last['done_names'] == []


def test_the_index_failing_after_the_move_reports_the_file_as_moved(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b, c = k(copies['models']), k(copies['more']), k(copies['third'])
    real_del = lib._index.delete_key
    fp = fp_of(lib, [b, c], {b: a, c: a})
    monkeypatch.setattr(lib._index, 'delete_key',
                        lambda key: (_ for _ in ()).throw(RuntimeError('index write failed (test)')) if key == b
                        else real_del(key))
    lib.delete_many([b, c], keep={b: a, c: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and 'was moved to the holding folder, but then' in last['message']
    assert [x['path'] for x in last['done']] == [str(copies['more'])]
    assert [x['path'] for x in last['not_done']] == [str(copies['third'])]
    assert not copies['more'].exists() and copies['third'].exists() and copies['models'].exists()


def test_a_hold_that_moved_but_gave_no_answer_is_found_in_holding(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    real_op = lib._op

    def op(side, req, *args, **kw):
        out = real_op(side, req, *args, **kw)
        if req.get('op') == 'hold' and not req.get('dry_run'):
            raise batch.OpFailed('os', 'the WSL helper stopped responding (test)')
        return out

    fp = fp_of(lib, [b], {b: a})
    monkeypatch.setattr(lib, '_op', op)
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and 'was moved to the holding folder, but then' in last['message']
    assert last['done_names'] == ['x.safetensors'] and not copies['more'].exists() and len(lib.held()) == 1


def test_an_error_in_the_after_move_check_leaves_the_file_held_and_not_checked(libs, tmp_path, copies, monkeypatch):
    """Round 5: an error is not knowing, not "the keeper is gone": nothing is put back, the entry stays pending."""
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    real_op = lib._op

    def op(side, req, *args, **kw):
        if req.get('op') == 'confirm-held':  # the look after the move
            raise RuntimeError('boom (test)')
        return real_op(side, req, *args, **kw)

    fp = fp_of(lib, [b], {b: a})
    monkeypatch.setattr(lib, '_op', op)
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and last['code'] == 'unchecked' and 'could not be looked at (boom (test))' in last['message']
    assert 'It was put back' not in last['message'] and not copies['more'].exists()
    (entry,) = lib.held()
    assert entry['check_pending'] and [r['name'] for r in last['not_checked']] == ['x.safetensors']


def test_the_source_is_checked_again_before_its_turn(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b, c = k(copies['models']), k(copies['more']), k(copies['third'])
    real = Library._run_one
    fp = fp_of(lib, [b, c], {b: a, c: a})

    def one(self, info, batch=None, before=None):
        out = real(self, info, batch, before)
        if info['op'] == 'delete' and info['row']['key'] == b:  # c gets a problem flag after the dialog
            row = self._index.get(c)
            self._index.put_verify('win', row['real_path'], row['size'], row['mtime'], row['sha256'], 'f' * 64,
                                   'changed')
        return out

    monkeypatch.setattr(Library, '_run_one', one)
    lib.delete_many([b, c], keep={b: a, c: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and 'This file has a problem now (changed on disk)' in last['message']
    assert last['done_names'] == ['x.safetensors'] and copies['third'].exists()


def test_a_hash_that_is_no_longer_done_refuses_the_source(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    b, c = k(copies['more']), k(copies['third'])
    real = Library._run_one
    fp = fp_of(lib, [b, c])

    def one(self, info, batch=None, before=None):
        out = real(self, info, batch, before)
        if info['op'] == 'delete' and info['row']['key'] == b:
            row = self._index.get(c)
            self._index.set_hash_error('win', row['real_path'], 'read error (test)')
        return out

    monkeypatch.setattr(Library, '_run_one', one)
    lib.delete_many([b, c], fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and 'no longer has the hash' in last['message'] and copies['third'].exists()


def test_a_source_turned_off_during_the_wait_is_not_moved(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    b = k(copies['more'])
    fp = fp_of(lib, [b])
    real = lib._hash.release

    def release(side, real_path, timeout):
        lib.set_root_enabled('r-more', False)  # the settings change while the file waits for the hash queue
        return real(side, real_path, timeout)

    monkeypatch.setattr(lib._hash, 'release', release)
    lib.delete_many([b], fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and 'turned off' in last['message'] and copies['more'].exists()


def test_the_keeper_recheck_redoes_the_delete_set_link_and_same_file_rules(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    _ans, (e,) = batch.plan(lib, [b], {b: a})
    sha = e['info']['row']['sha256']
    assert batch.recheck_keeper(lib, e, sha) == ''
    assert 'also in the list' in batch.recheck_keeper(lib, dict(e, delete_set={b, a}), sha)
    real = lib._index.get
    monkeypatch.setattr(lib._index, 'get', lambda key: dict(real(key), is_link=True) if key == a else real(key))
    assert 'link now' in batch.recheck_keeper(lib, e, sha)
    monkeypatch.setattr(lib._index, 'get',
                        lambda key: dict(real(key), real_path=str(copies['models'])) if key == b else real(key))
    assert batch.recheck_keeper(lib, e, sha) == batch.SAME_FILE


# ---------------------------------------------------------------- second review (Codex) fixes

def holding_of(entry):
    """An entry of lib.held() (its 'entry' is side|holding|id) or of an op answer (holding, id)."""
    return entry['holding'] if 'holding' in entry else entry['entry'].split('|')[1]


def journal_path(entry):
    return Path(holding_of(entry)) / (entry['id'] + '.json')


def edit_journal(entry, **kw):
    p = journal_path(entry)
    j = json.loads(p.read_text(encoding='utf-8'))
    j.update(kw)
    p.write_text(json.dumps(j), encoding='utf-8')


def test_close_waits_long_enough_for_every_step_of_the_current_file():
    from rulz_model_library import fileops, service
    steps = service.HASH_RELEASE_TIMEOUT + 2 * service.PICKLE_WAIT + 6 * fileops.WSL_IDLE_TIMEOUT
    assert service.BATCH_CLOSE_WAIT >= steps


def test_close_never_closes_the_index_under_a_running_batch(libs, tmp_path, copies, monkeypatch):
    import threading
    from rulz_model_library import service
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    fp = fp_of(lib, [b], {b: a})
    go, inside = threading.Event(), threading.Event()
    real = batch._check_after_move

    def slow_check(*args):
        inside.set()
        go.wait(30)
        return real(*args)

    monkeypatch.setattr(batch, '_check_after_move', slow_check)
    monkeypatch.setattr(service, 'BATCH_CLOSE_WAIT', 0.3)
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    assert inside.wait(30)
    worker = lib._act_thread
    lib.close()  # gives up waiting after 0.3 s here
    assert worker.is_alive() and not lib._index._closed
    go.set()
    worker.join(30)
    assert not worker.is_alive()
    lines = log_lines(tmp_path)
    assert [x['event'] for x in lines if x['op'] == 'batch-check'] == ['start', 'end']
    lib._index.close()


def test_an_unfinished_batch_check_shows_and_holds_back_the_auto_empty(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    fp = fp_of(lib, [b], {b: a})

    def dies(*args):  # the app went away during the check: no end line
        raise RuntimeError('killed (test)')

    monkeypatch.setattr(batch, '_check_after_move', dies)
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    wait_action(lib)
    (entry,) = lib.held()
    assert entry['check_pending']
    hist = [r for r in lib.action_history() if r['op'] == 'batch-check']
    assert [r['result'] for r in hist] == ['unfinished']
    aged_auto_empty(lib, libs, tmp_path, entry, monkeypatch)
    assert journal_path(entry).exists() and not copies['more'].exists()
    assert not [x for x in log_lines(tmp_path) if x.get('event') == 'auto-empty']


def test_a_batch_hold_writes_its_nonce_in_the_journal(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    b = k(copies['more'])
    lib.delete_many([b], fingerprint=fp_of(lib, [b]))
    assert wait_action(lib)['last']['ok']
    (entry,) = lib.held()
    nonce = json.loads(journal_path(entry).read_text(encoding='utf-8'))['nonce']
    assert len(nonce) == 32
    from rulz_model_library import fsops
    (listed,) = fsops.held_list([holding_of(entry)], 'win')
    assert listed['nonce'] == nonce


def test_an_earlier_entry_of_the_same_path_is_not_taken_for_this_hold(libs, tmp_path, copies, make_st, monkeypatch):
    lib = ready(libs, tmp_path)
    b = k(copies['more'])
    lib.delete(b)
    first = wait_action(lib)
    assert first['last']['ok'] and len(lib.held()) == 1
    p = make_st(copies['more'], {'w': ('F32', [8])}, {'same': 'yes'})  # the same path again, right away
    os.utime(p, (3000.0, 3000.0))
    scan_and_wait(lib)
    hash_and_wait(lib)
    real_op = lib._op

    def op(side, req, *args, **kw):
        if req.get('op') == 'hold' and not req.get('dry_run'):
            raise batch.OpFailed('os', 'the WSL helper stopped responding (test)')  # nothing moved
        return real_op(side, req, *args, **kw)

    fp = fp_of(lib, [b])
    monkeypatch.setattr(lib, '_op', op)
    lib.delete_many([b], fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and 'was not moved' in last['message'] and last['done_names'] == []
    assert copies['more'].exists() and len(lib.held()) == 1


def test_an_unfinished_entry_of_this_hold_is_reported_and_nothing_is_put_back(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    real_op = lib._op

    def op(side, req, *args, **kw):
        out = real_op(side, req, *args, **kw)
        if req.get('op') == 'hold' and not req.get('dry_run'):
            edit_journal(out, state='moving')
            raise batch.OpFailed('os', 'the WSL helper stopped responding (test)')
        return out

    fp = fp_of(lib, [b], {b: a})
    monkeypatch.setattr(lib, '_op', op)
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and 'may have been moved' in last['message'] and 'Holding tab' in last['message']
    assert not copies['more'].exists()  # not put back from an entry that did not finish
    assert not [x for x in log_lines(tmp_path) if x.get('op') == 'restore']


def test_closing_during_the_waits_stops_a_windows_hold(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    b = k(copies['more'])
    fp = fp_of(lib, [b])
    real = lib._hash.release

    def release(side, real_path, timeout):
        lib._shutdown.set()  # close() begins while the file waits for the hash queue
        return real(side, real_path, timeout)

    monkeypatch.setattr(lib._hash, 'release', release)
    lib.delete_many([b], fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and 'closing' in last['message'] and copies['more'].exists()


def test_only_the_active_distro_is_untagged():
    import types
    lib = types.SimpleNamespace(_active='Ubuntu', _settings=types.SimpleNamespace(wsl_distro='Debian'))
    ds = batch._distros(lib)
    assert ds == ('Ubuntu',)
    assert physical('win', '\\\\wsl$\\Debian\\h\\x', ds, True) != physical('wsl', '/h/x', ds, True)
    assert physical('win', '\\\\wsl$\\ubuntu\\h\\x', ds, True) == physical('wsl', '/h/x', ds, True)
    assert batch._distros(types.SimpleNamespace(_active='', _settings=lib._settings)) == ()


def test_an_unfinished_batch_check_names_its_holding_entry(libs, tmp_path, copies, monkeypatch, caplog):
    import logging
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    fp = fp_of(lib, [b], {b: a})
    monkeypatch.setattr(batch, '_check_after_move', lambda *args: (_ for _ in ()).throw(RuntimeError('killed (test)')))
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    wait_action(lib)
    (entry,) = lib.held()
    folder = str(Path(holding_of(entry)) / entry['id'])
    lib.close()
    caplog.set_level(logging.WARNING, logger='rulz_model_library.service')
    lib2 = libs(roots3(tmp_path))
    note = [r.getMessage() for r in caplog.records if 'did not finish checking' in r.getMessage()]
    assert len(note) == 1 and entry['id'] in note[0] and holding_of(entry) in note[0]
    (row,) = [r for r in lib2.action_history() if r['op'] == 'batch-check']
    assert row['result'] == 'unfinished' and row['to'] == folder and row['from'] == str(copies['more'])
    assert folder in row['reason'] and 'not removed automatically' in row['reason']


# ---------------------------------------------------------------- round 3: the pending flag in the Holding journal

def aged_auto_empty(lib, libs, tmp_path, entry, monkeypatch):
    """Close lib, make the entry 40 days old, start a Library with auto-empty on (30 days) and wait for it."""
    import threading
    lib.close()
    edit_journal(entry, held_at=time.time() - 40 * 86400)
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib2 = libs(roots3(tmp_path), holding_days=30)
    wait_until(lambda: not any(x.name == 'ml-auto-empty' for x in threading.enumerate()))
    return lib2


def journal_of(entry):
    return json.loads(journal_path(entry).read_text(encoding='utf-8'))


def keeper_gone_on_hold(lib, monkeypatch, copies, tmp_path, refuse_restore=False, kill=False):
    """The real hold, then: the kept copy goes away (refuse_restore: and putting back is refused), or (kill) the
    worker dies right after the move, before anything else runs."""
    real_op = lib._op

    class Killed(BaseException):
        pass

    def op(side, req, *args, **kw):
        if refuse_restore and req.get('op') == 'restore' and not req.get('dry_run'):
            raise batch.OpFailed('os', 'restore refused (test)')
        out = real_op(side, req, *args, **kw)
        if req.get('op') == 'hold' and not req.get('dry_run'):
            if kill:
                raise Killed()
            shutil.move(str(copies['models']), str(tmp_path / 'away.safetensors'))
        return out

    monkeypatch.setattr(lib, '_op', op)


def test_a_kill_right_after_the_move_leaves_the_entry_pending(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    fp = fp_of(lib, [b], {b: a})
    keeper_gone_on_hold(lib, monkeypatch, copies, tmp_path, kill=True)
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    wait_until(lambda: not lib._act_thread.is_alive())
    assert not [x for x in log_lines(tmp_path) if x.get('op') == 'batch-check']  # died before any log line
    (entry,) = lib.held()
    assert journal_of(entry)['check_pending'] is True and entry['check_pending']
    aged_auto_empty(lib, libs, tmp_path, entry, monkeypatch)
    assert journal_path(entry).exists() and not copies['more'].exists()


def test_an_unwritable_actions_log_still_leaves_the_entry_pending(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    fp = fp_of(lib, [b], {b: a})
    monkeypatch.setattr(lib, '_log_action', lambda rec: None)  # every write to actions.log fails (swallowed)
    keeper_gone_on_hold(lib, monkeypatch, copies, tmp_path, refuse_restore=True)
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and 'Putting' in last['message']
    (entry,) = lib.held()
    assert entry['check_pending']
    aged_auto_empty(lib, libs, tmp_path, entry, monkeypatch)
    assert journal_path(entry).exists() and not copies['more'].exists()


def test_a_failed_put_back_leaves_the_entry_pending(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    fp = fp_of(lib, [b], {b: a})
    keeper_gone_on_hold(lib, monkeypatch, copies, tmp_path, refuse_restore=True)
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and 'Putting %s back failed' % copies['more'] in last['message']
    (entry,) = lib.held()
    assert entry['check_pending']
    checks = [x for x in log_lines(tmp_path) if x.get('op') == 'batch-check']
    assert [x['event'] for x in checks] == ['start']  # a stuck file stays an unfinished check in History
    aged_auto_empty(lib, libs, tmp_path, entry, monkeypatch)
    assert journal_path(entry).exists() and not copies['more'].exists()


def test_a_confirmed_keep_pair_is_not_pending_and_auto_empties(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b = k(copies['models']), k(copies['more'])
    lib.delete_many([b], keep={b: a}, fingerprint=fp_of(lib, [b], {b: a}))
    assert wait_action(lib)['last']['ok']
    (entry,) = lib.held()
    assert not entry['check_pending'] and 'check_pending' not in journal_of(entry)
    aged_auto_empty(lib, libs, tmp_path, entry, monkeypatch)
    wait_until(lambda: not journal_path(entry).exists())
    assert copies['models'].exists()


def pending_and_plain(libs, tmp_path, copies, monkeypatch):
    """One pending entry (x from more, kill after the move) and one plain held entry (y)."""
    lib = ready(libs, tmp_path)
    a, b, y = k(copies['models']), k(copies['more']), k(copies['other'])
    fp = fp_of(lib, [b], {b: a})
    real_op = lib._op
    keeper_gone_on_hold(lib, monkeypatch, copies, tmp_path, kill=True)
    lib.delete_many([b], keep={b: a}, fingerprint=fp)
    wait_until(lambda: not lib._act_thread.is_alive())
    monkeypatch.setattr(lib, '_op', real_op)
    lib.delete(y)
    assert wait_action(lib)['last']['ok']
    held = {e['files'][0]['name']: e for e in lib.held()}
    return lib, held['x.safetensors'], held['y.safetensors']


def test_empty_all_leaves_pending_entries_out(libs, tmp_path, copies, monkeypatch):
    from rulz_model_library import service
    from rulz_model_library.ui.actions import plan_empty
    lib, pend, plain = pending_and_plain(libs, tmp_path, copies, monkeypatch)
    ids = [pend['entry'], plain['entry']]
    answers = lib.plan_empty_entries(ids, empty_all=True)
    assert not answers[0]['ok'] and answers[0]['refusal'] == service.EMPTY_ALL_PENDING and answers[1]['ok']
    merged = plan_empty(lib, ids, all_=True)
    assert merged['entry_ids'] == [plain['entry']] and [s['entry'] for s in merged['skipped']] == [pend['entry']]
    assert any('never confirmed' in w for w in merged['warnings'])
    with pytest.raises(ValueError, match='never confirmed'):
        lib.empty([pend['entry']], empty_all=True)
    lib.empty([plain['entry']], merged['fingerprint'], empty_all=True)
    wait_action(lib)
    assert [e['entry'] for e in lib.held()] == [pend['entry']]


def test_a_single_empty_of_a_pending_entry_carries_the_warning(libs, tmp_path, copies, monkeypatch):
    from rulz_model_library import service
    lib, pend, plain = pending_and_plain(libs, tmp_path, copies, monkeypatch)
    ans = lib.plan_action('empty', entry=pend['entry'])
    assert ans['ok'] and ans['warnings'][0] == service.PENDING_WARNING
    assert service.PENDING_WARNING not in lib.plan_action('empty', entry=plain['entry'])['warnings']
    lib.empty([pend['entry']], [ans['fingerprint']])
    assert wait_action(lib)['last']['ok']
    assert not journal_path(pend).exists()


def test_an_old_journal_without_the_field_is_not_pending(libs, tmp_path, copies):
    from rulz_model_library import fsops
    lib = ready(libs, tmp_path)
    lib.delete(k(copies['other']))
    assert wait_action(lib)['last']['ok']
    (entry,) = lib.held()
    assert 'check_pending' not in journal_of(entry) and entry['check_pending'] is False
    holding = holding_of(entry)
    assert fsops.held_list([holding], 'win')[0]['check_pending'] is False
    edit_journal(entry, check_pending=True, held_at=time.time() - 40 * 86400)
    assert fsops.held_list([holding], 'win')[0]['check_pending'] is True
    with pytest.raises(fsops.OpError) as ei:
        fsops.empty(holding, 'win', entry['id'], older_than=time.time() - 30 * 86400)
    assert ei.value.code == 'pending'


def test_confirm_held_clears_only_for_its_own_entry_and_an_unchanged_keeper(libs, tmp_path, copies, monkeypatch):
    from rulz_model_library import fsops
    lib, pend, _plain = pending_and_plain(libs, tmp_path, copies, monkeypatch)
    holding, nonce = holding_of(pend), journal_of(pend)['nonce']
    keeper = lib._index.get(k(copies['models']))
    req = {'op': 'confirm-held', 'side': 'win', 'holding': holding, 'id': pend['id'], 'nonce': nonce,
           'keeper': keeper['path'], 'roots': [str(tmp_path / 'models')], 'expect_size': keeper['size'],
           'expect_mtime': keeper['mtime'],
           'keeper_ident': {x: fsops.ident_of(keeper['path'])[x] for x in fsops.HELD_KEYS}}  # round 4: required
    with pytest.raises(fsops.OpError):
        fsops.run_op(dict(req, nonce='0' * 32))
    ans = fsops.run_op(dict(req, expect_size=keeper['size'] + 1))
    assert ans['exists'] and not ans['confirmed'] and journal_of(pend)['check_pending'] is True
    ans = fsops.run_op(req)
    assert ans['confirmed'] and ans['cleared'] and 'check_pending' not in journal_of(pend)
