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
        lib.delete_many([b], keep={b: a})
    ans = lib.plan_batch([b], keep={b: a}, include_no_space=[b])
    assert ans['items'][0]['included'] and ans['items'][0]['frees_no_space']
    assert ans['total_bytes'] == 0  # moving a hard link frees nothing
    lib.delete_many([b], keep={b: a}, include_no_space=[b], fingerprint=ans['fingerprint'])
    assert wait_action(lib)['last']['ok']
    assert copies['models'].exists() and not copies['more'].exists()


# ---------------------------------------------------------------- run time: the keeper re-check and the put-back

def test_a_keeper_changed_on_disk_stops_the_batch(libs, tmp_path, copies):
    lib = ready(libs, tmp_path)
    a, b, c = k(copies['models']), k(copies['more']), k(copies['third'])
    fp = lib.plan_batch([b, c], keep={b: a, c: a})['fingerprint']
    with open(copies['models'], 'ab') as f:  # the keeper changes after the dialog
        f.write(b'!')
    lib.delete_many([b, c], keep={b: a, c: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and last['done'] == [] and 'kept copy changed on disk' in last['message']
    assert copies['more'].exists() and copies['third'].exists()


def test_a_keeper_that_left_the_index_stops_the_batch(libs, tmp_path, copies, monkeypatch):
    lib = ready(libs, tmp_path)
    a, b, c = k(copies['models']), k(copies['more']), k(copies['third'])
    real = Library._run_one
    gone = {'done': False}

    def one(self, info, batch=None):
        out = real(self, info, batch)
        if not gone['done']:
            gone['done'] = True
            self._index.delete_key(a)
        return out

    monkeypatch.setattr(Library, '_run_one', one)
    lib.delete_many([b, c], keep={b: a, c: a})
    last = wait_action(lib)['last']
    assert not last['ok'] and last['done'] == ['x.safetensors'] and 'not in the library' in last['message']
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
    assert last['done'] == [] and last['not_done'] == ['x.safetensors', 'x.safetensors']
    assert copies['more'].exists() and copies['third'].exists()  # put back; the next one never went
    assert lib.held() == []
    lines = log_lines(tmp_path)
    bid = lines[0]['action']
    assert [(x['event'], x['op']) for x in lines] == [('start', 'batch'), ('start', 'delete'), ('end', 'delete'),
                                                      ('start', 'restore'), ('end', 'restore'), ('end', 'batch')]
    assert all(x.get('batch') == bid for x in lines[1:-1])
    assert lines[4]['ok'] is True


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
    lib.delete_many([b], keep={b: a})
    last = wait_action(lib)['last']
    assert not last['ok'] and 'Putting x.safetensors back failed' in last['message'] and 'Restore' in last['message']
    assert 'It was put back' not in last['message']
    assert last['done'] == ['x.safetensors'] and len(lib.held()) == 1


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
    assert last['ok'] and len(last['done']) == 2
    assert copies['models'].exists() and not copies['more'].exists() and not copies['third'].exists()
    assert lib.duplicates() == []
