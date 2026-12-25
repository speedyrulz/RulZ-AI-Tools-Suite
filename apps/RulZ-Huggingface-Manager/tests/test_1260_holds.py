"""1.26.0, what is held back over a restart (repo_guard.holds in transfers.json): written when it changes and not more
often, read with care, and brought back as it was. The way through the page is in test_1260_purge_ui.py."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_1200_saved import job, list_file, put, stores, wait  # noqa: E402,F401

from rulz_hf_manager import purge, repo_guard, unfinished  # noqa: E402
from rulz_hf_manager.jobs import JobCancelled  # noqa: E402

SHA, SHB = 'a' * 64, 'b' * 64


def content() -> bytes:
    for _ in range(100):
        try:
            return list_file().read_bytes()
        except PermissionError:  # Windows, just while the app puts a new one in its place
            time.sleep(0.01)
    raise AssertionError('it cannot be read')


def in_file() -> list[dict]:
    return json.loads(content()).get('holds', [])


def restart(stores, store=None):  # noqa: F811
    if store:
        store.close(10)
    repo_guard._closed.clear()
    repo_guard._ended_badly.clear()
    return stores()


def closed(repo_id: str = 'u/m') -> str:
    try:
        with repo_guard.writing('model', repo_id):
            return ''
    except repo_guard.RepoBusy as e:
        return str(e)


def fail(e: BaseException, repo_id: str = 'u/m') -> None:
    with pytest.raises(type(e)), repo_guard.writing('model', repo_id):
        raise e


@pytest.mark.parametrize('e, counts', [(OSError(), True), (JobCancelled(), True), (KeyboardInterrupt(), True),
                                       (JobCancelled(changed=False), False), (repo_guard.RepoBusy('x'), False)])
def test_a_short_write_that_ended_badly_is_known_after_a_restart(stores, e, counts):  # noqa: F811
    """It has no job, and so no item."""
    store = stores()
    fail(e)
    before = repo_guard.late('model', 'u/m')
    restart(stores, store)
    assert bool(repo_guard.busy('model', 'U/M')) is counts and abs(repo_guard.late('model', 'u/m') - before) < 5
    assert not closed()


def test_it_is_as_before_the_restart(stores):  # noqa: F811
    store = stores()
    repo_guard.close('model', 'u/m', None, 'the id', frozenset({SHB, SHA}), 1000)
    repo_guard.close('space', 'u/s')
    text = closed()
    store = restart(stores, store)
    assert closed()[:-60] == text[:-60] and text.endswith('does not list them any more.')
    (one, other) = repo_guard.holds()
    assert (one['repo'], one['uid'], one['shas']) == ('u/m', 'the id', [SHA, SHB])
    assert 990 < one['until'] - time.time() < 1010
    assert (other['kind'], other['shas']) == ('space', None)
    repo_guard.looked('model', 'the id', frozenset({SHB}))
    assert closed()
    repo_guard.looked('model', 'the id', frozenset())
    restart(stores, store)
    assert not closed() and [h['repo'] for h in repo_guard.holds()] == ['u/s']


def test_what_is_over_goes_from_the_file(stores, monkeypatch):  # noqa: F811
    store = stores()
    held = repo_guard.close('model', 'u/m', None, 'the id', frozenset({SHA}))
    repo_guard.ended_badly('model', 'u/x')
    assert store.flush() == '' and len(in_file()) == 2
    held.until = repo_guard._ended_badly['model', 'u/x'] = time.monotonic() - 1
    with repo_guard.writing('model', 'u/other'):
        pass
    wait(lambda: not in_file())


def test_the_next_copy_of_the_app_takes_it_over(stores):  # noqa: F811
    first = stores()
    repo_guard.close('model', 'u/m', None, 'the id', frozenset({SHA}))
    assert not first.flush()
    second = stores(ready=False)
    wait(lambda: 'must be closed first' in second.why_not())
    assert 'must be closed first' in second.flush()
    repo_guard._closed.clear()
    first.close(10)
    wait(lambda: not second.why_not())
    assert closed() and second.flush() == ''


# ---------------------------------------------------------------- writing it

def count_writes(monkeypatch) -> list[str]:
    written, real = [], unfinished.write_private

    def write(path, text, sure=False):
        real(path, text, sure)
        written.append(text)
    monkeypatch.setattr(unfinished, 'write_private', write)
    return written


def test_an_upload_that_ends_well_writes_nothing_for_this(stores, monkeypatch):  # noqa: F811
    store, told = stores(), []
    real = repo_guard.on_change
    monkeypatch.setattr(repo_guard, 'on_change', lambda: told.append(1) or real())
    with repo_guard.writing('model', 'u/m'), repo_guard.writing('model', 'u/m'):
        assert repo_guard.busy('model', 'u/m') and repo_guard.others('model')
    fail(JobCancelled(changed=False))
    with repo_guard.purging('model', 'u/m'):
        pass
    repo_guard.looked('model', 'the id', frozenset())
    assert not told and not store._dirty and not list_file().exists()
    fail(OSError())
    assert len(told) == 1
    with repo_guard.writing('model', 'u/m'):
        pass
    assert len(told) == 1
    repo_guard.ended_badly('model', 'u/m', 5)  # (it is held for longer already)
    assert len(told) == 1


def test_flush_waits_for_the_disk(stores, monkeypatch):  # noqa: F811
    store, synced, real, new = stores(), [], os.fsync, list_file().with_suffix('.tmp')
    monkeypatch.setattr(os, 'fsync', lambda fd: synced.append(new.read_bytes()) or time.sleep(0.2) or real(fd))
    repo_guard.close('model', 'u/m', None, 'the id', frozenset({SHA}))
    assert store.flush() == '' and in_file()[0]['shas'] == [SHA]
    assert synced[-1] == content()  # before it took its place: there is no moment without the note on the disk
    put(store, job(1))
    wait(lambda: b'Upload 1' in content())
    assert synced[-1] == content()  # what replaces it has the note too
    repo_guard.looked('model', 'the id', frozenset())
    wait(lambda: not in_file())
    n = len(synced)
    put(store, job(2))
    wait(lambda: b'Upload 2' in content())
    assert len(synced) == n  # (an ordinary change does not need that)


def test_a_write_that_failed_is_tried_again_by_itself(stores, monkeypatch):  # noqa: F811
    stores()
    real, failed = unfinished.write_private, []

    def once(*a, **k):
        if not failed:
            failed.append(1)
            raise OSError(28, 'The disk is full')
        real(*a, **k)
    monkeypatch.setattr(unfinished, 'WRITE_AGAIN_AFTER', 0.05)
    monkeypatch.setattr(unfinished, 'write_private', once)
    fail(OSError())
    wait(lambda: list_file().exists() and in_file())
    assert failed and in_file()[0]['what'] == 'write'


def test_flush_says_why_it_failed(stores, monkeypatch):  # noqa: F811
    store, real = stores(), unfinished.write_private

    def full(*a, **k):
        raise OSError(28, 'The disk is full')
    monkeypatch.setattr(unfinished, 'write_private', full)
    assert store.flush() == unfinished.NOT_NOTED + 'The disk is full.'
    go = threading.Event()
    monkeypatch.setattr(unfinished, 'write_private', lambda *a, **k: go.wait(10) and real(*a, **k))
    assert store.flush(0.1) == unfinished.NOT_NOTED + 'It takes too long.'
    go.set()
    assert store.flush() == ''
    store.close(10)
    assert store.flush() == store.why_not() == 'The app is closing.'


def test_why_there_is_no_list(stores, monkeypatch):  # noqa: F811
    assert 'still starting' in unfinished.Store().why_not()
    list_file().parent.mkdir(parents=True)
    list_file().write_text('{"v":2,"items":[]}')
    store = stores(ready=False)
    wait(lambda: 'newer version' in store.why_not())
    assert 'newer version' in store.flush()
    list_file().unlink()
    monkeypatch.setattr(unfinished, '_take', lambda path: (_ for _ in ()).throw(OSError(22, 'It cannot lock files')))
    store = stores(ready=False)
    wait(lambda: store.why_not() == unfinished.NOT_NOTED + 'It cannot lock files.')


# ---------------------------------------------------------------- nothing in the file is trusted

def good(**more) -> dict:
    return {'what': 'purge', 'kind': 'model', 'repo': 'u/m', 'uid': 'the id', 'shas': [SHA],
            'until': time.time() + 1000, **more}


@pytest.mark.parametrize('bad', [
    7, None, [], {}, {'what': 'x'}, {'what': 7}, {'kind': 'bucket'}, {'kind': []}, {'repo': '../x'}, {'repo': 7},
    {'repo': 'u/' + 'x' * 400}, {'uid': None}, {'uid': 'x' * 300}, {'shas': []}, {'shas': [SHA.upper()]},
    {'shas': [SHA, 7]}, {'shas': SHA}, {'shas': [SHA] * 1001}, {'until': 'x'}, {'until': True}, {'until': float('nan')},
    {'until': 1e300}, {'until': None}])
def test_a_damaged_one_takes_nothing_else_with_it(stores, bad):  # noqa: F811
    bad = {**good(), **bad} if isinstance(bad, dict) and bad else bad
    store = stores()
    put(store, job(1, 'error', error='x', finished=time.time()))
    store.close(10)
    data = {**json.loads(list_file().read_bytes()), 'holds': [bad, good(repo='u/other', more=1)]}
    list_file().write_text(json.dumps(data))
    store = restart(stores)
    assert [i['title'] for i in store.found] == ['Upload 1']
    assert closed('u/other') and [h['repo'] for h in repo_guard.holds()] == ['u/other']


@pytest.mark.parametrize('bad', [7, 'x', {}, None])
def test_no_list_of_them_at_all(bad):
    assert unfinished._parse(json.dumps({'v': 1, 'items': [], 'holds': bad}).encode(), 1.0)[3] == []


def test_a_clock_that_was_set_back_closes_nothing_for_longer(stores):  # noqa: F811
    list_file().parent.mkdir(parents=True)
    far = time.time() + 1e8
    list_file().write_text(json.dumps({'v': 1, 'items': [], 'holds': [
        good(until=far), good(what='write', repo='u/x', shas=None, until=far), good(repo='u/over', until=1.0)]}))
    store = stores()
    assert store.flush() == ''
    left = {h['repo']: h['until'] - time.time() for h in in_file()}  # (so the next start does not begin anew)
    assert left.keys() == {'u/m', 'u/x'}
    assert abs(left['u/m'] - repo_guard.CLOSED) < 10 and abs(left['u/x'] - repo_guard.LATE) < 10


def test_they_are_there_when_every_card_is_damaged(stores, monkeypatch):  # noqa: F811
    list_file().parent.mkdir(parents=True)
    list_file().write_text(json.dumps({'v': 1, 'items': [7], 'holds': [good()]}))
    with monkeypatch.context() as m:
        m.setattr(unfinished, 'write_private', lambda *a: (_ for _ in ()).throw(OSError(28, 'The disk is full')))
        store = stores()
        assert closed() and store.flush() and in_file()  # (until the next write this file is all there is)
    assert store.flush() == '' and in_file()


def test_what_is_taken_over_is_there_before_the_first_write(stores, monkeypatch):  # noqa: F811
    list_file().parent.mkdir(parents=True)
    list_file().write_text(json.dumps({'v': 1, 'items': [], 'holds': [good()]}))
    written = count_writes(monkeypatch)
    store = unfinished.Store()
    put(store, job(1))
    store.start(lambda items: None)
    wait(lambda: written)
    store.close(10)
    assert all(json.loads(text).get('holds') for text in written)


def test_the_most_a_deletion_can_have_fits():
    assert purge.MAX <= unfinished.MAX_SHAS
