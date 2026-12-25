"""0.21.0 without the page: one save for the tags and favourites of many files (NotesStore.set_many,
Library.set_notes_many) and the warning of a batch move to Holding that no healthy copy would be left."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import pytest

from rulz_model_library import batch, notes, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import NOTES_GONE, NOTES_TOO_MANY, NOTES_UNHASHED, Library, PlanChanged

SHA_A, SHA_B, SHA_C = 'a' * 64, 'b' * 64, 'c' * 64


def wait(cond: Any, timeout: float = 30.0) -> None:
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, 'timed out waiting'
        time.sleep(0.02)


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def libs(tmp_path):
    made = []

    def make(*folders: Path, off: tuple = (), hashed: bool = True) -> Library:
        roots = [Root('r%d' % i, 'Models %d' % i, 'win', str(f), 'custom', enabled='r%d' % i not in off)
                 for i, f in enumerate(folders)]
        lib = Library(Settings(roots=roots, hash_auto=False), data_dir=tmp_path / 'data')
        made.append(lib)
        wait(lib._ready.is_set)
        wait(lambda: not lib.action_status()['running'])
        lib.rescan()
        wait(lambda: not lib.scan_status()['running'])
        if hashed:
            lib.start_hashing()
            wait(lambda: not lib.hash_status()['running'])
        return lib

    yield make
    for lib in made:
        lib.close()


@pytest.fixture
def model(make_st):
    def make(path: Path, seed: int = 4) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        return make_st(path, {'w': ('F32', [seed])}, {'n': str(seed)})

    return make


def copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def key(path: Path) -> str:
    return 'win:' + str(path)


def items(lib: Library, keys: list, **kw: Any) -> dict:
    return {i['key']: i for i in lib.plan_batch(keys, **kw)['items']}


def link(how: Any, target: Path, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        how(target, path)
    except (OSError, NotImplementedError):
        pytest.skip('links cannot be made here')


# ---------------------------------------------------------------- NotesStore.set_many


def saves(store: Any, monkeypatch: Any) -> list:
    done: list = []
    real = store._save
    monkeypatch.setattr(store, '_save', lambda data: (done.append(1), real(data)))
    return done


def test_many_entries_are_saved_once_and_the_backup_is_the_state_before(tmp_path, monkeypatch):
    store = notes.NotesStore(tmp_path)
    store.set(SHA_A, note='mine', tags=['Portrait'])
    store.set(SHA_B, tags=['old'])
    before = (tmp_path / 'notes.json').read_bytes()
    done = saves(store, monkeypatch)
    got = store.set_many([SHA_A, SHA_B, SHA_C, SHA_C], favourite=True, add_tags=['anime'])
    assert got == {'changed': [SHA_A, SHA_B, SHA_C], 'over_limit': []} and len(done) == 1
    assert (tmp_path / 'notes.json.bak').read_bytes() == before
    again = notes.NotesStore(tmp_path)
    assert again.get(SHA_A)['tags'] == ['anime', 'Portrait'] and again.get(SHA_A)['note'] == 'mine'
    assert again.get(SHA_B)['tags'] == ['anime', 'old'] and again.favourites() == {SHA_A, SHA_B, SHA_C}


def test_tags_match_without_case_and_keep_the_spelling_that_is_there(tmp_path):
    store = notes.NotesStore(tmp_path)
    store.set(SHA_A, tags=['Portrait'])
    assert store.set_many([SHA_A], add_tags=['PORTRAIT']) == {'changed': [], 'over_limit': []}
    store.set_many([SHA_B], add_tags=['portrait'])
    assert store.get(SHA_B)['tags'] == ['Portrait']  # the spelling another file uses
    assert store.set_many([SHA_A, SHA_B], remove_tags=['pOrTrAiT'])['changed'] == [SHA_A, SHA_B]
    assert store.items() == {}  # nothing left in an entry: it goes


def test_a_file_over_the_tag_limit_is_left_as_it_is_and_the_others_are_saved(tmp_path):
    store = notes.NotesStore(tmp_path)
    full = ['t%02d' % i for i in range(notes.MAX_TAGS)]
    store.set(SHA_A, tags=full)
    got = store.set_many([SHA_A, SHA_B], favourite=True, add_tags=['one-more'])
    assert got == {'changed': [SHA_B], 'over_limit': [SHA_A]}
    assert store.get(SHA_A)['tags'] == full and not store.get(SHA_A)['favourite']


@pytest.mark.parametrize('kw', [{'add_tags': ['x' * 41]}, {'add_tags': 'word'}, {'remove_tags': [7]},
                                {'favourite': 'yes'}])
def test_an_invalid_value_raises_before_anything_is_written(tmp_path, monkeypatch, kw):
    store = notes.NotesStore(tmp_path)
    store.set(SHA_A, tags=['keep'])
    done = saves(store, monkeypatch)
    with pytest.raises(ValueError):
        store.set_many([SHA_A, SHA_B], **kw)
    with pytest.raises(ValueError):
        store.set_many([SHA_A, 'not-a-sha'], favourite=True)
    assert not done and store.get(SHA_A)['tags'] == ['keep'] and not store.get(SHA_A)['favourite']


def test_nothing_changed_writes_nothing_and_a_damaged_file_is_refused(tmp_path, monkeypatch):
    store = notes.NotesStore(tmp_path)
    store.set(SHA_A, favourite=True)
    done = saves(store, monkeypatch)
    assert store.set_many([SHA_A], favourite=True, remove_tags=['none'])['changed'] == [] and not done
    (tmp_path / 'notes.json').write_text('{', encoding='utf-8')
    broken = notes.NotesStore(tmp_path)
    with pytest.raises(ValueError, match='read-only'):
        broken.set_many([SHA_A], favourite=False)
    assert (tmp_path / 'notes.json').read_text(encoding='utf-8') == '{'


# ---------------------------------------------------------------- Library.set_notes_many


@pytest.fixture
def library(tmp_path, libs, model):
    """one and its copy, two, and three that is scanned but not hashed."""
    root = tmp_path / 'models'
    one = model(root / 'one.safetensors', 4)
    copy(one, root / 'old' / 'one.safetensors')
    model(root / 'two.safetensors', 5)
    lib = libs(root)
    model(root / 'three.safetensors', 6)
    lib.rescan()
    wait(lambda: not lib.scan_status()['running'])
    return lib, root


def test_set_notes_many_says_what_changed_what_was_skipped_and_which_copies_came_along(library):
    lib, root = library
    keys = [key(root / n) for n in ('one.safetensors', 'two.safetensors', 'three.safetensors', 'gone.safetensors')]
    got = lib.set_notes_many(keys, favourite=True, add_tags=['anime'])
    assert got == {'changed': 2, 'others': 1, 'skipped': [
        {'key': keys[2], 'name': 'three.safetensors', 'reason': NOTES_UNHASHED},
        {'key': keys[3], 'name': 'gone.safetensors', 'reason': NOTES_GONE}]}
    recs = {r['rel']: r for r in lib.files()}
    assert recs['old/one.safetensors']['favourite'] and recs['old/one.safetensors']['tags'] == ['anime']
    # set, never toggled
    assert lib.set_notes_many(keys[:2], favourite=True) == {'changed': 0, 'others': 0, 'skipped': []}
    assert lib.set_notes_many(keys[:1], favourite=False)['changed'] == 1
    assert [r['favourite'] for r in lib.files() if r['rel'] == 'two.safetensors'] == [True]
    # both copies ticked: two files, nothing on the side
    both = [keys[0], key(root / 'old' / 'one.safetensors')]
    assert lib.set_notes_many(both, remove_tags=['ANIME']) == {'changed': 2, 'others': 0, 'skipped': []}


def test_a_file_over_the_tag_limit_is_named(library):
    lib, root = library
    one, two = key(root / 'one.safetensors'), key(root / 'two.safetensors')
    lib.set_notes(one, tags=['t%02d' % i for i in range(notes.MAX_TAGS)])
    got = lib.set_notes_many([one, two], add_tags=['more'])
    assert (got['changed'], got['others']) == (1, 0)
    assert got['skipped'] == [{'key': one, 'name': 'one.safetensors', 'reason': NOTES_TOO_MANY}]


def test_set_notes_many_is_refused_with_read_only_notes_and_on_an_inert_library(library, tmp_path, monkeypatch):
    lib, root = library
    one = key(root / 'one.safetensors')
    monkeypatch.setattr(lib._notes, '_read_only', lambda: True)
    with pytest.raises(ValueError, match='read-only'):
        lib.set_notes_many([one], favourite=True)
    monkeypatch.undo()
    assert not lib.files()[0]['favourite']
    lib._inert = 'Another Model Library runs on this folder.'
    with pytest.raises(ValueError):
        lib.set_notes_many([one], favourite=True)
    assert not (tmp_path / 'data' / 'notes.json').exists()


# ---------------------------------------------------------------- the last-copy warning


def warning(item: dict) -> tuple:
    starts = ('This is the only', 'No healthy copy', 'No other healthy', 'This file has no')
    said = [w for w in item['warnings'] if w.startswith(starts)]
    assert len(said) <= 1 and (not said or item['warnings'][0] == said[0])
    return item['last_copy'], said[0] if said else ''


@pytest.fixture
def pair(tmp_path, libs, model):
    a = model(tmp_path / 'models' / 'a.safetensors', 4)
    b = copy(a, tmp_path / 'models' / 'old' / 'b.safetensors')
    return libs(tmp_path / 'models'), a, b


def test_a_healthy_copy_that_stays_means_no_warning(pair):
    lib, a, b = pair
    assert warning(items(lib, [key(a)])[key(a)]) == ('', '')
    assert warning(items(lib, [key(b)])[key(b)]) == ('', '')


def test_the_only_copy_and_an_unhashed_file(tmp_path, libs, model):
    a = model(tmp_path / 'models' / 'a.safetensors', 4)
    lib = libs(tmp_path / 'models')
    assert warning(items(lib, [key(a)])[key(a)]) == ('only', batch.ONLY_COPY)
    b = model(tmp_path / 'models' / 'b.safetensors', 5)
    lib.rescan()
    wait(lambda: not lib.scan_status()['running'])
    assert warning(items(lib, [key(b)])[key(b)]) == ('unknown', batch.COPY_UNKNOWN)


def test_both_copies_ticked(pair):
    lib, a, b = pair
    got = items(lib, [key(a), key(b)])
    for k in (key(a), key(b)):
        assert warning(got[k]) == ('last', 'No healthy copy would be left: the other copy is also in this list.')


def test_a_copy_changed_on_disk_since_the_scan_does_not_count(pair):
    lib, a, b = pair
    with open(b, 'ab') as f:
        f.write(b'more')
    assert warning(items(lib, [key(a)])[key(a)]) == (
        'last', 'No other healthy copy could be confirmed: the other copy could not be checked.')
    os.remove(b)
    assert warning(items(lib, [key(a)])[key(a)])[0] == 'last'


@pytest.mark.parametrize('flag', batch.PROBLEM_FLAGS)
def test_a_copy_with_a_problem_does_not_count(pair, monkeypatch, flag):
    lib, a, b = pair
    real = batch.problem_flags

    def flags(library: Any, row: dict, pickles: Any = None) -> list:
        return [flag] if row['key'] == key(b) else real(library, row, pickles)

    monkeypatch.setattr(batch, 'problem_flags', flags)
    assert warning(items(lib, [key(a)])[key(a)]) == (
        'last', 'No healthy copy would be left: the other copy has a problem (%s).' % flag)


def test_a_really_damaged_copy_does_not_count(tmp_path, libs, make_st):
    a = make_st(tmp_path / 'models' / 'a.safetensors', {'w': ('F32', [64])}, cut=8)
    b = copy(a, tmp_path / 'models' / 'old' / 'b.safetensors')
    lib = libs(tmp_path / 'models')
    assert {r['key']: r['header_ok'] for r in lib.files()} == {key(a): False, key(b): False}
    assert warning(items(lib, [key(a)])[key(a)]) == (
        'last', 'No healthy copy would be left: the other copy has a problem (damaged?).')


def test_one_good_copy_among_bad_ones_is_enough(tmp_path, libs, model):
    a = model(tmp_path / 'models' / 'a.safetensors', 4)
    b = copy(a, tmp_path / 'models' / 'b.safetensors')
    c = copy(a, tmp_path / 'models' / 'c.safetensors')
    lib = libs(tmp_path / 'models')
    os.remove(b)
    assert warning(items(lib, [key(a)])[key(a)]) == ('', '')
    assert warning(items(lib, [key(a), key(c)])[key(a)]) == (
        'last', 'No other healthy copy could be confirmed: every other copy is also in this list or '
                'could not be checked.')


def test_a_link_to_the_ticked_file_is_not_a_copy(tmp_path, libs, model):
    a = model(tmp_path / 'models' / 'a.safetensors', 4)
    b = tmp_path / 'models' / 'links' / 'b.safetensors'
    link(os.symlink, a, b)
    lib = libs(tmp_path / 'models')
    assert warning(items(lib, [key(a)])[key(a)]) == ('only', batch.ONLY_LINKED)
    # only the link moves, the file stays where it is
    assert warning(items(lib, [key(b)])[key(b)]) == ('', '')


def test_a_hard_link_of_the_ticked_file_is_not_a_copy(tmp_path, libs, model):
    a = model(tmp_path / 'models' / 'a.safetensors', 4)
    b = tmp_path / 'models' / 'old' / 'b.safetensors'
    link(os.link, a, b)
    lib = libs(tmp_path / 'models')
    assert warning(items(lib, [key(a)])[key(a)]) == ('only', batch.ONLY_LINKED)


def test_another_listed_path_of_the_ticked_file_is_not_a_copy(tmp_path, libs, model):
    a = model(tmp_path / 'models' / 'a.safetensors', 4)
    other = tmp_path / 'other'
    link(lambda target, path: os.symlink(target, path, target_is_directory=True), tmp_path / 'models', other)
    lib = libs(tmp_path / 'models', other)
    listed = [r for r in lib.files() if r['key'] != key(a)]
    if not listed:
        pytest.skip('the scan lists the file once')
    assert warning(items(lib, [key(a)])[key(a)])[0] == 'only'


def test_a_copy_in_a_turned_off_source_is_not_known_to_be_there(tmp_path, libs, model):
    a = model(tmp_path / 'one' / 'a.safetensors', 4)
    copy(a, tmp_path / 'two' / 'a.safetensors')
    lib = libs(tmp_path / 'one', tmp_path / 'two')
    assert warning(items(lib, [key(a)])[key(a)]) == ('', '')
    lib.set_root_enabled('r1', False)
    wait(lambda: not lib.scan_status()['running'])
    assert warning(items(lib, [key(a)])[key(a)]) == (
        'last', 'No healthy copy would be left: the other copy is in a source that is turned off.')


def test_a_group_kept_on_purpose_warns_only_when_every_copy_goes(pair):
    lib, a, b = pair
    lib.keep_copies(lib.files()[0]['sha256'], [key(a), key(b)])
    assert warning(items(lib, [key(a)])[key(a)]) == ('', '')
    assert warning(items(lib, [key(a), key(b)])[key(b)])[0] == 'last'


def test_keep_one_copy_of_each_says_nothing(pair):
    lib, a, b = pair
    got = items(lib, [key(b)], keep={key(b): key(a)})[key(b)]
    assert got['included'] and warning(got) == ('', '')


def test_the_fingerprint_changes_only_when_the_warning_does(pair):
    lib, a, b = pair
    answer, entries = batch.plan(lib, [key(a)])
    without = [dict(e, item={k: v for k, v in e['item'].items() if k != 'last_copy'}) for e in entries]
    assert batch.fingerprint(without) == answer['fingerprint'] == batch.fingerprint(entries)
    os.remove(b)  # between the dialog and the click
    assert lib.plan_batch([key(a)])['fingerprint'] != answer['fingerprint']
    with pytest.raises(PlanChanged):
        lib.delete_many([key(a)], fingerprint=answer['fingerprint'])
    assert a.exists() and not lib.action_status()['running']


def test_a_rescan_between_the_dialog_and_the_click_still_asks_again(pair):
    lib, a, b = pair
    seen = lib.plan_batch([key(a)])['fingerprint']
    os.remove(b)
    lib.rescan()
    wait(lambda: not lib.scan_status()['running'])
    with pytest.raises(PlanChanged):
        lib.delete_many([key(a)], fingerprint=seen)
    assert a.exists()


def test_a_warning_never_stops_the_move(tmp_path, libs, model):
    a = model(tmp_path / 'models' / 'a.safetensors', 4)
    lib = libs(tmp_path / 'models')
    ans = lib.plan_batch([key(a)])
    assert ans['items'][0]['included'] and ans['items'][0]['last_copy'] == 'only'
    lib.delete_many([key(a)], fingerprint=ans['fingerprint'])
    wait(lambda: not lib.action_status()['running'])
    assert lib.action_status()['last']['ok'] and not a.exists() and len(lib.held()) == 1
    json.dumps(ans)
