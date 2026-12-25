"""0.20.0: keep both on purpose. keeps.py and keep-both.json, the one rule of "kept" and every place that reads it."""

from __future__ import annotations

import hashlib
import json
import os
import threading

import pytest

from rulz_model_library import batch, keeps, sources, space
from rulz_model_library.config import Root, Settings
from rulz_model_library.keeps import KeepStore
from rulz_model_library.service import Library, PlanChanged

from test_fileops_service import hash_and_wait, scan_and_wait, wait_action

A, B = 'a' * 64, 'b' * 64
STALE = 'The copies of this file changed since the list was drawn. Look at it again.'
CHOSEN = 'You chose to keep these copies.'
X = [('win', 'x'), ('win', 'y')]


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def libs(tmp_path):
    made = []

    def make(roots=None):
        if roots is None:
            roots = [Root('win-a', 'Models A', 'win', str(tmp_path / 'models'), 'custom'),
                     Root('win-b', 'Models B', 'win', str(tmp_path / 'more'), 'custom')]
        lib = Library(Settings(roots=roots, hash_auto=False), data_dir=tmp_path / 'data')
        made.append(lib)
        assert lib._ready.wait(30)
        return lib

    yield make
    for lib in made:
        lib.close()


@pytest.fixture
def files(tmp_path, make_st):
    """Two groups: x (two copies, one in each source) and y (two smaller copies), and one file of its own."""
    def st(*parts, rank, size):
        p = tmp_path.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return make_st(p, tensors={'w%d' % rank: ('F32', [size])})

    x = st('models', 'loras', 'x.safetensors', rank=1, size=400)
    (tmp_path / 'more' / 'loras').mkdir(parents=True)
    x2 = tmp_path / 'more' / 'loras' / 'x.safetensors'
    x2.write_bytes(x.read_bytes())
    y = st('models', 'loras', 'y.safetensors', rank=2, size=100)
    y2 = tmp_path / 'models' / 'loras' / 'y-copy.safetensors'
    y2.write_bytes(y.read_bytes())
    st('models', 'loras', 'own.safetensors', rank=3, size=10)
    return {'x': x, 'x2': x2, 'y': y, 'y2': y2}


def sha_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh(lib):
    scan_and_wait(lib)
    hash_and_wait(lib)


def ready(libs):
    lib = libs()
    refresh(lib)
    return lib


def group(lib, path):
    sha = sha_of(path)
    return next((g for g in lib.duplicates() if g['sha256'] == sha), None)


def keys(lib, path):
    return [f['key'] for f in group(lib, path)['files']]


def keep(lib, path):
    lib.keep_copies(sha_of(path), keys(lib, path))


def state(lib, path):
    """(kept, the files of the group with the Duplicate flag, the files of the group)."""
    g = group(lib, path)
    records = [r for r in lib.files() if r['sha256'] == g['sha256']]
    assert all(r['kept_copies'] == g['kept'] for r in records)
    return g['kept'], sum('duplicate' in r['flags'] for r in records), len(records)


def snapshot(tmp_path):
    return {str(p): (p.read_bytes(), p.stat().st_mtime_ns)
            for top in ('models', 'more') for p in tmp_path.joinpath(top).rglob('*') if p.is_file()}


def rec(lib, path):
    return next(r for r in lib.files() if os.path.normcase(r['path']) == os.path.normcase(str(path)))


# ---------------------------------------------------------------- the one rule, everywhere


def test_a_kept_group_counts_nowhere_and_everything_agrees(libs, files, tmp_path):
    lib = ready(libs)
    size_x, size_y = files['x'].stat().st_size, files['y'].stat().st_size
    before_total = lib.space()['total']
    assert lib.totals()['duplicate_bytes'] == size_x + size_y
    disk, version, revision = snapshot(tmp_path), lib.view_version(), lib._index.revision

    keep(lib, files['x'])

    assert lib._index.revision == revision and lib.view_version() != version  # redrawn without any index write
    assert state(lib, files['x']) == (True, 0, 2) and state(lib, files['y']) == (False, 2, 2)
    assert lib.totals()['duplicate_bytes'] == size_y
    assert lib.facets()['flags'] == {'duplicate': 2} and lib.problems() == []
    assert len(lib.files(flag='duplicate')) == 2
    out = lib.space()
    assert out['total'] == before_total
    assert (out['duplicates']['bytes'], out['duplicates']['groups'], out['duplicates']['kept']) == (size_y, 1, 1)
    assert [g['sha256'] for g in out['duplicates']['top']] == [sha_of(files['y'])]

    plan = {g['sha256']: g for g in lib.keep_one_plan('oldest')}
    kept = plan[sha_of(files['x'])]
    assert (kept['skipped'], kept['keeper_key'], kept['delete_keys']) == (CHOSEN, '', [])
    assert sorted(f['key'] for f in kept['left_alone']) == sorted(keys(lib, files['x']))
    assert {f['reason'] for f in kept['left_alone']} == {'Kept on purpose.'}
    other = plan[sha_of(files['y'])]
    assert other['delete_keys'] and not other['skipped']

    assert snapshot(tmp_path) == disk
    assert not list((tmp_path / 'data').glob('notes.json*')) and not list((tmp_path / 'data').glob('overrides.json*'))
    saved = json.loads((tmp_path / 'data' / 'keep-both.json').read_text(encoding='utf-8'))
    assert saved['version'] == 1 and list(saved['items']) == [sha_of(files['x'])]
    entry = saved['items'][sha_of(files['x'])]
    assert set(entry) == {'locations', 'marked_at'}
    assert sorted(tuple(x) for x in entry['locations']) == sorted(r['real_id'] for r in group(lib, files['x'])['files'])


def test_stop_keeping_counts_the_copies_again(libs, files):
    lib = ready(libs)
    total = lib.totals()['duplicate_bytes']
    keep(lib, files['x'])
    version = lib.view_version()
    lib.unkeep_copies(sha_of(files['x']))
    assert lib.view_version() != version
    assert state(lib, files['x']) == (False, 2, 2) and lib.totals()['duplicate_bytes'] == total
    assert lib.space()['duplicates']['kept'] == 0
    lib.unkeep_copies(sha_of(files['x']))  # nothing to give up: not an error


def test_keep_one_pair_of_a_group_marked_meanwhile_is_refused(libs, files):
    lib = ready(libs)
    plan = next(g for g in lib.keep_one_plan('oldest') if g['sha256'] == sha_of(files['x']))
    pairs = {k: plan['keeper_key'] for k in plan['delete_keys']}
    before = lib.plan_batch(list(pairs), pairs)
    assert before['items'][0]['included']
    keep(lib, files['x'])
    after = lib.plan_batch(list(pairs), pairs)
    assert after['items'][0]['refusal'] == CHOSEN and not after['items'][0]['included']
    with pytest.raises(ValueError):
        lib.delete_many(list(pairs), pairs, fingerprint=before['fingerprint'])
    assert files['x'].exists() and files['x2'].exists()


def test_no_mark_while_a_batch_runs(libs, files, monkeypatch):
    lib = ready(libs)
    shown = keys(lib, files['x'])
    plan = lib.keep_one_plan('oldest')
    keep_map = {k: g['keeper_key'] for g in plan for k in g['delete_keys']}
    print_ = lib.plan_batch(list(keep_map), keep_map)['fingerprint']
    go, real = threading.Event(), batch.run_batch
    monkeypatch.setattr(batch, 'run_batch', lambda *a: (go.wait(30), real(*a)))
    lib.delete_many(list(keep_map), keep_map, fingerprint=print_)
    try:
        with pytest.raises(ValueError, match='A file action is running'):
            lib.keep_copies(sha_of(files['x']), shown)
        assert not lib.file(shown[0])['kept_copies']
    finally:
        go.set()
        wait_action(lib)


def test_a_mark_between_the_plan_and_the_start_stops_the_batch(libs, files, monkeypatch):
    lib = ready(libs)
    plan = lib.keep_one_plan('oldest')
    keep_map = {k: g['keeper_key'] for g in plan for k in g['delete_keys']}
    print_ = lib.plan_batch(list(keep_map), keep_map)['fingerprint']
    real = batch.plan

    def slow_plan(*args):
        answer = real(*args)
        keep(lib, files['x'])
        return answer

    monkeypatch.setattr(batch, 'plan', slow_plan)
    with pytest.raises(PlanChanged):
        lib.delete_many(list(keep_map), keep_map, fingerprint=print_)
    assert not lib.action_status()['running'] and all(files[n].exists() for n in ('x', 'x2', 'y', 'y2'))


def test_the_mark_outlives_the_app_and_a_rebuilt_index(libs, files, tmp_path):
    lib = ready(libs)
    keep(lib, files['x'])
    lib.close()
    for p in (tmp_path / 'data').glob('index.sqlite*'):
        p.unlink()
    lib = ready(libs)
    assert state(lib, files['x']) == (True, 0, 2)


# ---------------------------------------------------------------- copies that come and go


def test_a_new_copy_brings_the_whole_group_back(libs, files, tmp_path):
    lib = ready(libs)
    keep(lib, files['x'])
    third = tmp_path / 'models' / 'third.safetensors'
    third.write_bytes(files['x'].read_bytes())
    refresh(lib)
    assert state(lib, files['x']) == (False, 3, 3)
    assert lib.totals()['duplicate_bytes'] == 2 * third.stat().st_size + files['y'].stat().st_size
    third.unlink()
    refresh(lib)
    assert state(lib, files['x']) == (True, 0, 2)  # only the kept ones are there again
    third.write_bytes(files['x'].read_bytes())
    refresh(lib)
    keep(lib, files['x'])
    assert state(lib, files['x']) == (True, 0, 3)


@pytest.mark.parametrize('new', [('models', 'loras', 'renamed.safetensors'), ('models', 'moved', 'x.safetensors')])
def test_a_rename_or_move_outside_the_app_shows_the_group_again(libs, files, tmp_path, new):
    lib = ready(libs)
    keep(lib, files['x'])
    target = tmp_path.joinpath(*new)
    target.parent.mkdir(exist_ok=True)
    os.rename(files['x'], target)
    refresh(lib)
    assert state(lib, target) == (False, 2, 2)
    os.rename(target, files['x'])
    refresh(lib)
    assert state(lib, files['x']) == (True, 0, 2)


@pytest.mark.parametrize('how', ['rename', 'move'])
def test_a_rename_or_move_in_the_app_shows_the_group_again(libs, files, tmp_path, how):
    lib = ready(libs)
    keep(lib, files['x'])
    key = rec(lib, files['x'])['key']
    if how == 'rename':
        lib.rename(key, 'renamed.safetensors')
        new = files['x'].with_name('renamed.safetensors')
    else:
        lib.move(key, 'win-b', 'moved')
        new = tmp_path / 'more' / 'moved' / 'x.safetensors'
    status = wait_action(lib)
    assert status['last']['ok'], status
    refresh(lib)
    assert new.exists() and state(lib, new) == (False, 2, 2)


def test_deleting_and_restoring_one_kept_copy(libs, files, tmp_path):
    third = tmp_path / 'models' / 'third.safetensors'
    third.write_bytes(files['x'].read_bytes())
    lib = ready(libs)
    keep(lib, files['x'])

    def delete(path):
        lib.delete(rec(lib, path)['key'])
        assert wait_action(lib)['last']['ok']

    def restore():
        lib.restore(lib.held()[0]['entry'])
        assert wait_action(lib)['last']['ok']
        refresh(lib)

    delete(third)
    assert state(lib, files['x']) == (True, 0, 2)  # fewer copies, all of them kept ones
    delete(files['x2'])
    assert group(lib, files['x']) is None and lib.space()['duplicates']['kept'] == 0
    restore()
    assert state(lib, files['x'])[:2] == (True, 0)
    restore()
    assert state(lib, files['x']) == (True, 0, 3)


def test_a_link_to_a_kept_copy_adds_no_location(libs, files, tmp_path):
    lib = ready(libs)
    keep(lib, files['x'])
    link = tmp_path / 'models' / 'link.safetensors'
    try:
        os.symlink(files['x'], link)
    except (OSError, NotImplementedError):
        pytest.skip('links cannot be made here')
    refresh(lib)
    assert rec(lib, link)['is_link']
    assert state(lib, files['x']) == (True, 0, 3) and group(lib, files['x'])['count'] == 2
    keep(lib, files['x'])  # marked with the link there: still two locations
    saved = json.loads((tmp_path / 'data' / 'keep-both.json').read_text(encoding='utf-8'))
    assert len(saved['items'][sha_of(files['x'])]['locations']) == 2


def test_a_source_turned_off_and_on(libs, files, tmp_path):
    third = tmp_path / 'models' / 'third.safetensors'
    third.write_bytes(files['x'].read_bytes())
    lib = ready(libs)
    keep(lib, files['x'])
    lib.set_root_enabled('win-b', False)
    assert state(lib, files['x']) == (True, 0, 2)
    lib.set_root_enabled('win-b', True)
    assert state(lib, files['x']) == (True, 0, 3)
    lib.unkeep_copies(sha_of(files['x']))
    lib.set_root_enabled('win-b', False)
    keep(lib, files['x'])  # the copy of the source that is off is not in this mark
    lib.set_root_enabled('win-b', True)
    assert state(lib, files['x']) == (False, 3, 3)


# ---------------------------------------------------------------- refusals


def test_a_card_that_is_no_longer_true_is_refused(libs, files, tmp_path):
    lib = ready(libs)
    sha, shown = sha_of(files['x']), keys(lib, files['x'])
    third = tmp_path / 'models' / 'third.safetensors'
    third.write_bytes(files['x'].read_bytes())
    refresh(lib)  # after the list was drawn
    for wrong_sha, wrong_keys in ((sha, shown), (sha, shown[:1]), (sha, []), (A, shown)):
        with pytest.raises(ValueError) as e:
            lib.keep_copies(wrong_sha, wrong_keys)
        assert str(e.value) == STALE
    assert not (tmp_path / 'data' / 'keep-both.json').exists() and state(lib, files['x']) == (False, 3, 3)


def test_an_inert_library_refuses(tmp_path):
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'settings.json').write_text('garbage', encoding='utf-8')
    lib = Library(data_dir=tmp_path / 'data')
    try:
        assert lib.settings_status()['problem']
        for call in (lambda: lib.keep_copies(A, []), lambda: lib.unkeep_copies(A), lib.restore_keeps_backup):
            with pytest.raises(ValueError):
                call()
        assert not (tmp_path / 'data' / 'keep-both.json').exists()
    finally:
        lib.close()


# ---------------------------------------------------------------- the store


def stored(locations, at=1.0, sha=A, **more):
    return json.dumps({'version': 1, 'items': {sha: dict({'locations': locations, 'marked_at': at}, **more)}})


GOOD = [['win', 'x'], ['wsl:other', 'y']]


@pytest.mark.parametrize('text', [
    'garbage', '[]', '{"items": {}}', '{"version": 2, "items": {}}', '{"version": true, "items": {}}',
    '{"version": 0, "items": {}}', '{"version": 1, "items": {}, "more": 1}', stored(GOOD, sha='A' * 64),
    stored(GOOD, sha=A + '\n'), stored(GOOD, more=1), stored(GOOD[:1]), stored([GOOD[0], GOOD[0]]),
    stored([['mac', 'x'], ['win', 'y']]), stored([['win', ''], ['win', 'y']]), stored([['win', 'x', 'z'], GOOD[0]]),
    stored([['win', 1], GOOD[0]]), stored('x'), stored(GOOD, at=True), stored(GOOD, at='now'),
    stored(GOOD, at=float('nan')), stored(GOOD).replace('1.0', '1' + '0' * 400), '[' * 100000])
def test_anything_but_our_shape_is_damaged_and_never_written(tmp_path, text):
    path = tmp_path / 'keep-both.json'
    path.write_text(text, encoding='utf-8')
    store = KeepStore(tmp_path)
    assert store.status()['state'] == 'damaged' and store.status()['read_only']
    assert store.items() == {} and store.kept({A: [('win', 'x')]}) == set()
    for call in (lambda: store.set(A, X), lambda: store.remove(A)):
        with pytest.raises(ValueError):
            call()
    assert path.read_text(encoding='utf-8') == text and not (tmp_path / 'keep-both.json.bak').exists()


def test_the_store_checks_what_it_writes(tmp_path):
    store = KeepStore(tmp_path)
    assert store.status()['state'] == 'missing' and store.remove(A) is False and store.revision == 0
    for sha, locations in ((None, X), ('zz', X), (A, X[:1]), (A, [('', ''), ('win', 'x')])):
        with pytest.raises(ValueError):
            store.set(sha, locations)
    assert not (tmp_path / 'keep-both.json').exists()
    store.set(A, X)
    assert store.kept({A: {('win', 'x')}, B: {('win', 'x')}}) == {A}
    assert store.kept({A: {('win', 'x'), ('win', 'z')}}) == set()
    assert KeepStore(tmp_path).items()[A]['locations'] == [['win', 'x'], ['win', 'y']]
    copy = store.items()
    copy[A]['locations'].clear()
    assert store.items()[A]['locations']


def test_a_newer_file_says_so(tmp_path):
    (tmp_path / keeps.FILE_NAME).write_text('{"version": 2, "items": {}}', encoding='utf-8')
    assert 'written by a newer version' in KeepStore(tmp_path).status()['detail']


@pytest.mark.parametrize('how', ['damaged', 'newer', 'unreadable'])
def test_a_store_that_cannot_be_used_keeps_nothing(libs, files, tmp_path, how):
    lib = ready(libs)
    keep(lib, files['x'])
    lib.close()
    path = tmp_path / 'data' / 'keep-both.json'
    if how == 'unreadable':
        path.unlink()
        path.mkdir()  # reading it raises OSError
    else:
        path.write_text('garbage' if how == 'damaged' else '{"version": 2, "items": {}}', encoding='utf-8')
    before = None if how == 'unreadable' else path.read_bytes()
    lib = ready(libs)
    assert state(lib, files['x']) == (False, 2, 2) and lib.space()['duplicates']['kept'] == 0
    assert lib.keeps_status()['read_only'] and lib.keeps_status()['detail']
    note = next(n for n in lib.notices() if n['id'] == 'keeps-problem')
    assert note['kind'] == 'warn' and note['state'] == ('unreadable' if how == 'unreadable' else 'damaged')
    with pytest.raises(ValueError, match='cannot be changed this time'):
        keep(lib, files['x'])
    with pytest.raises(ValueError, match='cannot be changed this time'):
        lib.unkeep_copies(sha_of(files['x']))
    assert path.is_dir() if how == 'unreadable' else path.read_bytes() == before
    lib.dismiss_notice('keeps-problem')
    assert not [n for n in lib.notices() if n['id'] == 'keeps-problem']


def test_the_clean_backup_brings_the_marks_back(libs, files, tmp_path):
    lib = ready(libs)
    keep(lib, files['x'])
    keep(lib, files['y'])  # the .bak holds the mark of x alone
    lib.close()
    (tmp_path / 'data' / 'keep-both.json').write_text('garbage', encoding='utf-8')
    lib = ready(libs)
    assert next(n for n in lib.notices() if n['id'] == 'keeps-problem')['backup_ok']
    version = lib.view_version()
    lib.restore_keeps_backup()
    assert lib.view_version() != version and not lib.keeps_status()['read_only']
    assert state(lib, files['x']) == (True, 0, 2) and state(lib, files['y']) == (False, 2, 2)
    assert [p.read_text(encoding='utf-8') for p in (tmp_path / 'data').glob('keep-both.json.broken-*')] == ['garbage']
    with pytest.raises(ValueError, match='not damaged'):
        lib.restore_keeps_backup()


def test_space_skips_only_the_records_that_say_kept():
    def record(key, sha, kept):
        return {'key': key, 'side': 'win', 'real_path': key, 'size': 50, 'sha256': sha, 'hash_state': 'done',
                'kept_copies': kept}

    out = space.space([record('a', A, True), record('b', A, True), record('c', B, False), record('d', B, False)])
    assert out['total'] == {'files': 4, 'bytes': 200}
    assert (out['duplicates']['bytes'], out['duplicates']['groups'], out['duplicates']['kept']) == (50, 1, 1)
