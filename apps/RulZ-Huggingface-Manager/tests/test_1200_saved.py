"""1.20.0: the list of unfinished transfers (transfers.json): what goes in, when, and what is taken out of it again."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_1190_cancel import BucketApi, bucket, entries, loop, names, until  # noqa: E402,F401
from test_audit_1213_ui import fresh_settings  # noqa: E402,F401

from rulz_hf_manager import config, hub, jobs, platform_utils, transfers, unfinished  # noqa: E402
from rulz_hf_manager.jobs import Job, JobCancelled, JobManager  # noqa: E402
from rulz_hf_manager.ui import common  # noqa: E402

TOKEN = 'hf_abcdefghijklmnopqrstuvwxyz'
HERE = str(Path(__file__).resolve().parent)  # a full path on every system


def redo(op='download', **args) -> dict:
    default = {
        'download': {'paths': ['d/', 'a.bin'], 'target': HERE, 'since': 1.5},
        'upload': {'files': [[str(Path(HERE, 'a.bin')), 'd/a.bin', 3, 1766500000123456789]], 'message': 'm',
                   'create_pr': False, 'card': None, 'left_out': []},
        'push': {'local_dir': HERE, 'dest': 'd', 'message': 'm', 'create_pr': True, 'count': 2, 'size': 7,
                 'digest': 'x'},
        'sync_up': {'local_dir': HERE, 'remote': 'd/e', 'include': ['*.bin'], 'exclude': [], 'count': 2, 'size': 7,
                    'digest': 'x'},
        'copy_to': {'paths': ['d/'], 'dest_kind': 'model', 'dest_id': 'u/other', 'dest_folder': '',
                    'dest_revision': 'main'}}[op]
    return unfinished.make(op, 'bucket' if op == 'sync_up' else 'model', 'u/m', None, **{**default, **args})


def list_file() -> Path:
    return platform_utils.config_dir() / 'transfers.json'


def items_in(path: Path) -> list[dict]:
    for _ in range(100):
        try:
            return json.loads(path.read_bytes())['items']
        except FileNotFoundError:
            return []
        except PermissionError:  # Windows, just while the app puts a new one in its place
            time.sleep(0.01)
    raise AssertionError(f'{path} cannot be read')


def saved() -> list[dict]:
    return items_in(list_file())


def wait(what, limit: float = 20) -> None:
    end = time.monotonic() + limit
    while not what():
        assert time.monotonic() < end, 'waited too long'
        time.sleep(0.01)


@pytest.fixture
def stores(monkeypatch):
    """Makes stores that run, and ends them. ``store.found`` is what it read."""
    monkeypatch.setattr(unfinished, 'AGAIN_AFTER', 0.05)
    made: list = []

    def start(ready: bool = True) -> unfinished.Store:
        store = unfinished.Store()
        store.found = None
        store.start(lambda items: setattr(store, 'found', items))
        made.append(store)
        if ready:
            wait(lambda: store.found is not None)
        return store
    yield start
    for store in made:
        store.close(10)


def job(n=1, status='running', **fields) -> Job:
    return Job(n, fields.pop('title', f'Upload {n}'), status=status, **{'redo': redo(), **fields})


def put(store, *jobs) -> None:
    for j in jobs:
        store.put(unfinished.item(j, j.status))


# ---------------------------------------------------------------- the file

def test_what_ran_when_the_app_ended_reads_as_interrupted(stores):
    store = stores()
    assert store.found == []
    put(store, job(1, account='bob', started=5e9, created=5e9), job(2, 'queued'),
        job(3, 'error', error=f'no {TOKEN}', message='x', title=f'Push {TOKEN}'),
        job(4, 'cancelled', message='Cancelled.'))
    store.close(10)
    first = list_file().read_bytes()
    assert TOKEN.encode() not in first and first.count(b'\n') == 6  # an item a line
    items = {i['title']: i for i in stores().found}
    assert {k: (i['status'], i['text']) for k, i in items.items()} == {
        'Upload 1': ('interrupted', ''), 'Upload 2': ('interrupted', ''), 'Push hf_...': ('error', 'no hf_...'),
        'Upload 4': ('cancelled', 'Cancelled.')}
    assert items['Upload 1']['redo'] == redo() and items['Upload 1']['user'] == 'bob'
    assert items['Upload 2']['user'] is None


@pytest.mark.skipif(os.name == 'nt', reason='Windows has no such modes: the folder is in the user profile')
def test_only_the_user_can_read_the_file(stores):
    list_file().parent.mkdir(parents=True)
    list_file().with_suffix('.tmp').write_text('')
    list_file().with_suffix('.tmp').chmod(0o644)
    store = stores()
    put(store, job())
    store.close(10)
    assert stat.S_IMODE(list_file().stat().st_mode) == 0o600


@pytest.mark.parametrize('content', [
    b'', b'{"v":1,"items":[', b'[]', b'{"items":[]}', b'{"v":"1","items":[]}', b'{"v":1,"items":{}}', b'\xff\xfe\x00',
    b'7', b'{"v":NaN,"items":[]}', b'{"v":0,"items":[]}', b'{"v":1}', b'{"v":1,"items":[' + b'9' * 5000 + b']}',
    b'{"v":1,"items":' + b'[' * 100_000])
def test_a_damaged_file_is_kept_aside_and_the_app_goes_on(stores, content):
    list_file().parent.mkdir(parents=True)
    list_file().write_bytes(content)
    store = stores()
    assert store.found == []
    put(store, job())
    store.close(10)
    assert len(saved()) == 1
    (kept,) = list_file().parent.glob('transfers.json.broken-*')
    assert kept.read_bytes() == content


@pytest.mark.parametrize('content', ['{"v":2,"items":[],"more":1}', '{"v":2,"items":{"a":1}}', '{"v":3,"transfers":[]}',
                                     '{"v":1.5}', '{"v":1' + '0' * 400 + '}'])
def test_a_file_of_a_newer_version_is_left_alone(stores, caplog, content):
    list_file().parent.mkdir(parents=True)
    list_file().write_text(content)
    store = stores(ready=False)
    put(store, job())
    store.close(10)
    assert store.found is None and list_file().read_text() == content
    assert [p.name for p in list_file().parent.iterdir() if p.suffix != '.lock'] == ['transfers.json']
    assert 'newer version' in caplog.text


def test_a_file_that_cannot_be_read_yet_is_not_written_over(stores, monkeypatch):
    first = stores()
    put(first, job(1))
    first.close(10)
    before, held, real = list_file().read_bytes(), [True], Path.read_bytes

    def read_bytes(self):
        if held[0] and self.name == 'transfers.json':
            held.append(self)
            raise PermissionError('in use')
        return real(self)
    monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    store = stores(ready=False)
    put(store, job(2))
    wait(lambda: len(held) > 3)
    assert real(list_file()) == before
    held[0] = False
    wait(lambda: store.found)
    store.close(10)
    assert {i['title'] for i in saved()} == {'Upload 1', 'Upload 2'}


def test_a_second_copy_of_the_app_leaves_the_file_to_the_first(stores):
    first = stores()
    put(first, job(1))
    wait(saved)
    second = stores(ready=False)
    put(second, job(2))
    time.sleep(0.5)  # ten looks
    assert second.found is None and [i['title'] for i in saved()] == ['Upload 1']
    put(first, job(3))
    first.close(10)
    wait(lambda: second.found is not None)  # it takes over
    assert [(i['title'], i['status']) for i in second.found] == [(f'Upload {n}', 'interrupted') for n in (3, 1)]
    second.close(10)
    assert {i['title'] for i in saved()} == {'Upload 1', 'Upload 2', 'Upload 3'}


@pytest.mark.parametrize('taken', [False, True])
def test_the_lock_on_windows(tmp_path, monkeypatch, taken):
    calls: list = []

    def locking(fd, mode, size):
        calls.append((mode, size, os.lseek(fd, 0, os.SEEK_CUR)))
        if taken:
            raise OSError(13, 'Permission denied')
    monkeypatch.setattr(unfinished, 'msvcrt', NS(locking=locking, LK_NBLCK='lock', LK_UNLCK='unlock'))
    monkeypatch.setattr(unfinished, 'fcntl', None, raising=False)
    fd = unfinished._take(tmp_path / 'x.lock')
    assert (fd is None) == taken and calls == [('lock', 1, 0)]
    if not taken:
        unfinished._let_go(fd)
        assert calls[1:] == [('unlock', 1, 0)]
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize('windows', [False, True])
def test_a_folder_that_cannot_lock_files_is_said_once_and_nothing_is_written(stores, monkeypatch, caplog, windows):
    """Another copy may run there and nobody could tell: its list must not be written over."""
    first = stores()
    put(first, job(1))
    first.close(10)
    before, tries = list_file().read_bytes(), []

    def refuse(*args):
        tries.append(args)
        raise OSError(errno.EINVAL if windows else errno.ENOLCK, 'not here')
    monkeypatch.setattr(unfinished, 'msvcrt', NS(locking=refuse, LK_NBLCK=2) if windows else None)
    monkeypatch.setattr(unfinished, 'fcntl', None if windows else NS(flock=refuse, LOCK_EX=2, LOCK_NB=4), raising=False)
    store = stores(ready=False)
    put(store, job(2))
    wait(lambda: len(tries) > 3)
    store.close(10)
    assert store.found is None and list_file().read_bytes() == before
    assert caplog.text.count('cannot lock files') == 1


def test_a_failed_write_is_logged_once_and_made_up_for(stores, monkeypatch, caplog):
    store, real, tries = stores(), unfinished.write_private, []

    def full(path, text, sure=False):
        tries.append(text)
        raise OSError('No space left on device')
    monkeypatch.setattr(unfinished, 'write_private', full)
    put(store, job(1))
    wait(lambda: len(tries) == 1)
    put(store, job(2))
    wait(lambda: len(tries) == 2)
    monkeypatch.setattr(unfinished, 'write_private', real)
    store.close(10)
    assert len(saved()) == 2 and caplog.text.count('No space left') == 1


def test_a_full_disk_does_not_hold_up_the_end(stores, monkeypatch):
    store = stores()
    monkeypatch.setattr(unfinished, 'write_private', lambda *a, **k: (_ for _ in ()).throw(OSError('full')))
    put(store, job())
    store.close(10)
    assert not store._thread.is_alive()


def test_at_most_100_and_none_older_than_30_days(stores):
    store, now = stores(), time.time()
    put(store, *(job(n, 'error', created=now - 2000, finished=now - 1000 + n) for n in range(120)),
        job(200, 'running', created=now - 90 * 86400, started=now - 90 * 86400), job(201, 'queued', created=now),
        job(202, 'cancelled', created=now - 32 * 86400, finished=now - 31 * 86400))
    store.close(10)
    titles = [i['title'] for i in saved()]
    assert titles == ['Upload 200', 'Upload 201', *(f'Upload {n}' for n in range(119, 21, -1))]  # the oldest went first
    assert 'Upload 200' not in {i['title'] for i in stores().found}  # it ran, but long ago


def test_a_file_is_never_huge(stores, monkeypatch, caplog):
    monkeypatch.setattr(unfinished, 'MAX_BYTES', 60_000)
    store = stores()
    big = redo(paths=[f'folder/file_{i}.bin' for i in range(4000)])
    put(store, job(1, title='huge', redo=big), job(2), job(3, parts={HERE: ['x' * 50] * 1500}))
    store.close(10)
    # "huge" is still said to be interrupted, and the ones after it keep their Retry.
    assert [(i['title'], i['parts'], bool(i['redo']), i['no_retry']) for i in saved()] == [
        ('huge', {}, False, 'lost'), ('Upload 2', {}, True, ''), ('Upload 3', {}, True, '')]
    assert list_file().stat().st_size < 60_000 and 'Too many files in "huge"' in caplog.text
    assert [(i['status'], i['no_retry']) for i in stores().found if i['title'] == 'huge'] == [('interrupted', 'lost')]


def test_many_big_items_leave_room_for_a_word_about_each(stores, monkeypatch):
    big = redo(paths=[f'folder/file_{i}.bin' for i in range(1000)])
    made = [job(n, 'error', created=1e9 + n, finished=time.time() - n, redo=big, error='why') for n in range(9)]
    # Two of them would fit, and then nothing of the others.
    monkeypatch.setattr(unfinished, 'MAX_BYTES', 2 * len(unfinished._dumps(unfinished.item(made[0], 'error'))) + 100)
    store = stores()
    put(store, *made)
    store.close(10)
    assert [bool(i['redo']) for i in saved()] == [True] + [False] * 8
    assert all(i['text'] == 'why' for i in saved())


def test_20000_files_are_saved_quickly_and_not_again_with_every_change(stores, monkeypatch):
    names = [f'run-{i % 50}/sample_{i:06d}.png' for i in range(20_000)]
    files = [[str(Path(HERE, name)), f'c/{name}', i, 10 ** 18 + i] for i, name in enumerate(names)]
    dumped, threads, real = [], set(), json.dumps

    def dumps(x, **kw):
        dumped.append(x['title'])
        threads.add(threading.current_thread().name)
        return real(x, **kw)
    monkeypatch.setattr(unfinished, 'json', NS(loads=json.loads, dumps=dumps))
    store = stores()
    put(store, job(1, title='big', redo=redo('upload', files=files)))
    wait(saved)
    for n in range(2, 5):
        put(store, job(n))
        wait(lambda n=n: len(saved()) == n)
    store.close(10)
    assert dumped.count('big') == 1 and threads == {'unfinished'}  # not on the caller's, the event loop's
    assert list_file().stat().st_size < 5_000_000
    assert next(i for i in stores().found if i['title'] == 'big')['redo']['files'] == files


def test_what_comes_late_does_not_bring_an_item_back(stores):
    store, one = stores(), job()
    put(store, one)
    store.change(one.mark, user='bob')
    assert store.items[one.mark]['user'] == 'bob'
    store.drop(one.mark)
    store.change(one.mark, user='eve')
    assert store.items == {}
    store.close(10)
    assert saved() == []


# ---------------------------------------------------------------- nothing in the file is trusted

@pytest.mark.parametrize('op', ['download', 'upload', 'push', 'sync_up', 'copy_to'])
def test_what_the_app_saves_is_accepted(op):
    assert unfinished.checked(json.loads(json.dumps(redo(op)))) == redo(op)


BAD = [
    ('download', {'op': 'delete'}), ('download', {'op': None}), ('download', {'op': []}), ('download', {'kind': 'x'}),
    ('download', {'kind': ['model']}), ('download', {'repo_id': 'u'}), ('download', {'repo_id': 'u/..'}),
    ('download', {'repo_id': '../m'}), ('download', {'repo_id': 'u/m\n'}), ('download', {'repo_id': 'u/m/x'}),
    ('download', {'revision': ''}), ('download', {'revision': '../x'}), ('download', {'revision': 7}),
    ('download', {'paths': []}), ('download', {'paths': ['../x']}), ('download', {'paths': ['/etc/x']}),
    ('download', {'paths': ['a//b']}), ('download', {'paths': ['']}), ('download', {'paths': ['/']}),
    ('download', {'paths': 'abc'}), ('download', {'paths': [1]}), ('download', {'target': ''}),
    ('download', {'target': 'models'}), ('download', {'target': '.'}), ('download', {'target': None}),
    ('download', {'since': 1e300}), ('download', {'since': 10 ** 400}), ('push', {'count': 10 ** 400}),
    ('upload', {'files': [[HERE, 'a.bin', 1, 10 ** 400]]}), ('upload', {'left_out': ['../x']}),
    ('sync_up', {'size': float('inf')}), ('sync_up', {'digest': 7}), ('download', {'since': 'x'}),
    ('download', {'since': float('nan')}), ('download', {'since': True}),
    ('download', {'token': TOKEN}), ('upload', {'files': []}), ('upload', {'files': [['a.bin', 'a.bin', 1, 1]]}),
    ('upload', {'files': [[HERE, '../a.bin', 1, 1]]}), ('upload', {'files': [[HERE, 'a.bin', -1, 1]]}),
    ('upload', {'files': [[HERE, 'a.bin']]}), ('upload', {'files': {'0': 1}}), ('upload', {'create_pr': 1}),
    ('upload', {'card': 'card'}), ('upload', {'message': None}), ('upload', {'message': 'x' * 5000}),
    ('push', {'local_dir': ''}), ('push', {'local_dir': '.'}), ('push', {'local_dir': 'run'}),
    ('push', {'dest': '../x'}), ('push', {'mirror': True}), ('push', {'count': 1.5}), ('sync_up', {'kind': 'model'}),
    ('sync_up', {'local_dir': '..'}), ('sync_up', {'include': '*.bin'}), ('sync_up', {'exclude': [None]}),
    ('sync_up', {'delete': True}), ('copy_to', {'dest_id': 'x'}), ('copy_to', {'dest_kind': 'disk'}),
    ('copy_to', {'dest_folder': 'a/../..'})]


@pytest.mark.parametrize('op, change', BAD)
def test_what_is_wrong_in_the_file_gets_no_retry(stores, op, change):
    store = stores()
    put(store, job(redo={**redo(op), **change}))
    store.close(10)
    (item,) = stores().found
    assert item['redo'] is None and item['no_retry'] == 'lost' and item['title'] == 'Upload 1'


def test_a_missing_part_of_it_gets_no_retry():
    for key in redo('push'):
        assert unfinished.checked({k: v for k, v in redo('push').items() if k != key}) is None
    assert unfinished.checked(None) is None and unfinished.checked('download') is None


@pytest.mark.parametrize('change', [{'mark': '../../x'}, {'mark': 7}, {'title': None}, {'status': 'done'},
                                    {'status': ['error']}, {'created': 'x'}, {'created': float('inf')},
                                    {'created': 1e300}, {'created': 10 ** 400}, {'created': 3.3e10}])
def test_an_item_that_cannot_be_shown_is_left_out(change):
    good = json.loads(json.dumps(unfinished.item(job(), 'error')))
    assert unfinished._read_item(good) and unfinished._read_item({**good, **change}) is None


def test_one_damaged_item_costs_neither_the_others_nor_the_list(stores, caplog):
    first = stores()
    put(first, *(job(n, 'error', created=time.time() - n) for n in range(1, 5)))
    first.close(10)
    content = json.loads(list_file().read_text())
    content['items'][0]['created'] = 10 ** 400
    content['items'][1].update(finished=1e300, started=10 ** 400, title='half \ud800', text='\udfff', user='\ud800')
    content['items'][2]['redo']['since'] = 10 ** 400
    list_file().write_text(damaged := json.dumps(content))
    store = stores()
    assert [bool(i['redo']) for i in store.found] == [True, False, True]
    odd = store.found[0]
    assert (odd['title'], odd['text'], odd['user'], odd['finished'], odd['started']) == ('half ?', '?', '?', None, None)
    m = JobManager(store=None)
    m._add_earlier(store.found)
    for j in m.jobs:
        json.dumps([j.title, j.error], ensure_ascii=False).encode()  # as it goes to the page
        assert common._job_time(j).endswith('ago')
    wait(lambda: len(saved()) == 3)  # written again at once
    put(store, job(9))  # and the thread goes on
    wait(lambda: len(saved()) == 4)
    (kept,) = list_file().parent.glob('transfers.json.broken-*')
    assert kept.read_text() == damaged and 'is damaged' in caplog.text
    store.close(10)
    assert len(stores().found) == 4 and len(list(list_file().parent.glob('*.broken-*'))) == 1  # not once more


def test_a_partly_damaged_file_stays_until_the_rest_is_written(stores, monkeypatch):
    first = stores()
    put(first, job(1), job(2))
    first.close(10)
    content = json.loads(list_file().read_text())
    content['items'][0]['mark'] = 'odd'
    list_file().write_text(json.dumps(content))
    with monkeypatch.context() as m:
        tries: list = []

        def full(path, text, sure=False):
            tries.append(1)
            raise OSError('disk full')
        m.setattr(unfinished, 'write_private', full)
        store = stores()
        wait(lambda: tries)
        store.close(10)
    assert len(store.found) == 1 and len(stores().found) == 1


@pytest.mark.parametrize('change, wanted', [({}, True), ({'tried': None}, True), ({'tried': False}, False)])
def test_an_item_that_does_not_say_it_was_never_tried_counts_as_tried(change, wanted):
    item = unfinished.item(job(), 'running')
    item.pop('tried')
    assert unfinished._read_item({**item, **change})['tried'] is wanted


@pytest.mark.parametrize('icon', [None, 7, 'x' * 41])
def test_an_odd_icon_is_replaced(icon):
    assert unfinished._read_item({**unfinished.item(job(), 'running'), 'icon': icon})['icon'] == 'sync'


def test_whatever_goes_wrong_with_the_file_the_thread_goes_on(stores, monkeypatch):
    first = stores()
    put(first, job(1))
    first.close(10)
    with monkeypatch.context() as m:
        m.setattr(unfinished, '_read_item', lambda raw: {}['nobody thought of this'])
        store = stores()
    assert store.found == [] and len(list(list_file().parent.glob('*.broken-*'))) == 1
    real, tries = unfinished.write_private, []

    def odd(path, text, sure=False):
        tries.append(text)
        raise TypeError('nor of this')
    monkeypatch.setattr(unfinished, 'write_private', odd)
    put(store, job(2))
    wait(lambda: tries)
    monkeypatch.setattr(unfinished, 'write_private', real)
    put(store, job(3))
    wait(lambda: len(saved()) == 2)


def test_a_file_without_a_date_can_be_retried():
    assert unfinished.checked(redo('upload', files=[[HERE, 'a.bin', 1, -11644473600 * 10 ** 9]]))  # 1601, on Windows


@pytest.mark.parametrize('parts', [{'dl': ['a']}, {HERE: ['../a']}, {HERE: 'a'}, [HERE], {HERE: [1]}, None])
def test_unfinished_files_elsewhere_are_not_believed(parts):
    item = {**unfinished.item(job(), 'running'), 'parts': parts}
    assert unfinished._read_item(item)['parts'] == {}


# ---------------------------------------------------------------- what a job writes, and when

class Notes:
    """In place of a store: every state that would be saved."""

    def __init__(self) -> None:
        self.seen: list = []
        self.closed = threading.Event()

    def put(self, item):
        self.seen.append((item['title'], item['status']))

    def drop(self, mark):
        self.seen.append('drop')

    def keep_only(self, marks):
        self.seen.append(('keep', len(marks)))

    def change(self, mark, **fields):
        self.seen.append(fields)

    def close(self, limit):
        self.seen.append('close')


@pytest.fixture
def noted(loop, monkeypatch):  # noqa: F811
    monkeypatch.setattr(jobs.JobManager, '_note_account', staticmethod(lambda job: None))
    notes = Notes()

    def run(scenario):
        async def with_notes(m):
            m.store = notes
            await scenario(m)
        loop(with_notes)
        return notes.seen
    return run


def test_a_job_is_saved_from_its_start_until_it_ended_well(noted):
    async def scenario(m):
        good = m.submit('good', lambda j: j.set(0.5), redo=redo())
        await until(lambda: good.status == 'done')
        assert good.redo is None  # it can be big

        def fail(j):
            raise RuntimeError('no')
        bad = m.submit('bad', fail, redo=redo())
        await until(lambda: bad.status == 'error')
        assert bad.can_retry
        moved = m.submit('move', fail)
        mirror = m.submit('mirror', fail, no_retry='mirror')
        zipped = m.submit('zip', fail, no_retry='zip')
        await until(lambda: not m.active_count)
        assert not (moved.can_retry or mirror.can_retry or zipped.can_retry)
        m.dismiss(bad)
        assert bad not in m.jobs
        m.clear_finished()
    assert noted(scenario) == [
        ('good', 'queued'), ('good', 'running'), 'drop', ('bad', 'queued'), ('bad', 'running'), ('bad', 'error'),
        ('mirror', 'queued'), ('mirror', 'running'), ('mirror', 'error'), 'drop', ('keep', 0)]


def test_a_retry_takes_the_place_of_the_old_job(noted):
    async def scenario(m):
        def stop(j):
            raise JobCancelled
        old = m.submit('old', stop, redo=redo())
        await until(lambda: old.status == 'cancelled')
        new = m.submit('new', lambda j: None, redo=redo(), instead_of=old)
        assert m.jobs == [new]
        await until(lambda: new.status == 'done')
    assert noted(scenario)[2:5] == [('old', 'cancelled'), 'drop', ('new', 'queued')]


def test_a_job_the_user_cancelled_stays_cancelled_and_one_the_end_cut_off_is_interrupted(noted, monkeypatch):
    stop = threading.Event()
    monkeypatch.setattr(transfers, 'stop_all', lambda limit: stop.set())

    async def scenario(m):
        m._sem = asyncio.Semaphore(2)

        def work(j):
            stop.wait(10)
            raise JobCancelled
        mine = m.submit('mine', work, redo=redo(), stoppable=True)
        cut = m.submit('cut', work, redo=redo(), stoppable=True)
        waiting, dropped = m.submit('waiting', work, redo=redo()), m.submit('dropped', work, redo=redo())
        await until(lambda: cut.status == 'running')
        m.cancel(mine)
        m.cancel(dropped)
        await m.close()
        assert {j.status for j in (mine, cut, waiting, dropped)} == {'cancelled'}
        late = m.submit('late', work, redo=redo())
        assert late.status == 'cancelled'
    seen = noted(scenario)
    ended = dict(x for x in seen if isinstance(x, tuple))
    assert ended == {'mine': 'cancelled', 'cut': 'interrupted', 'waiting': 'interrupted', 'dropped': 'cancelled',
                     'late': 'interrupted'}
    assert seen.index('close') > max(seen.index((n, s)) for n, s in ended.items() if n != 'late')


def test_the_account_is_the_one_of_the_token_the_transfer_ran_with(noted, monkeypatch, fresh_settings):  # noqa: F811
    monkeypatch.setattr(hub, 'account', lambda token: {'t1': 'bob', 't2': 'eve'}.get(token))
    one = job(token_mark=None)
    fields: list = []
    one.save = lambda **f: fields.append(f)
    one.runs_as('t2')
    wait(lambda: fields)
    assert one.account == 'eve' and fields == [{'user': 'eve'}]
    assert 't2' not in repr(one) + one.token_mark
    slow = threading.Event()
    monkeypatch.setattr(hub, 'account', lambda token: slow.wait(10) and 'bob' if token == 't1' else 'eve')
    one.runs_as('t1')
    assert one.account is None and fields[1:] == [{'user': None}]  # at once: it does not run as eve any more
    one.runs_as('t2')  # the token was changed while it waited
    wait(lambda: len(fields) == 3)
    slow.set()
    time.sleep(0.1)
    assert one.account == 'eve' and fields[2:] == [{'user': 'eve'}]
    one.runs_as('t1', first=True)  # what was looked up at the submit comes late
    assert one.account == 'eve' and one.token_mark == jobs.token_mark('t2') and len(fields) == 3


def test_a_name_that_comes_while_the_job_is_saved_is_not_lost(stores, monkeypatch):
    """The file would say "not known" for as long as the job runs."""
    m, one = JobManager(store=stores()), job(token_mark=jobs.token_mark('t'))
    one.save = m._saver(one)
    monkeypatch.setattr(hub, 'account', lambda token: 'bob')
    real = unfinished.item

    def slow_item(j, status):
        made = real(j, status)
        one.runs_as('t')
        time.sleep(0.2)
        return made
    monkeypatch.setattr(unfinished, 'item', slow_item)
    asker = threading.Thread(target=lambda: m._keep(one))
    monkeypatch.setattr(jobs, '_account_lock', threading.RLock())  # (runs_as is called inside it here)
    asker.start()
    asker.join(10)
    wait(lambda: m.store.items[one.mark]['user'] == 'bob')


def test_whose_token_it_is_is_asked_once(monkeypatch):
    asked, answers = [], [RuntimeError('offline'), {'name': 'bob'}]

    class Api:
        def whoami(self, token):
            asked.append(token)
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
    monkeypatch.setattr(hub, 'api', Api)
    monkeypatch.setattr(hub, '_names', {})
    assert hub.account('') == hub.account(None) == '' and not asked
    assert hub.account('t') is None  # not known: asked again next time
    assert [hub.account('t') for _ in range(3)] == ['bob'] * 3 and asked == ['t', 't']


@pytest.mark.parametrize('own', [None, 'settings'])
def test_the_name_a_page_asked_for_is_not_asked_again(monkeypatch, own):
    """With HF_TOKEN or a CLI login the client has no token of its own."""
    asked: list = []

    def whoami(token=None):
        asked.append(token)
        return {'name': 'bob'}
    monkeypatch.setattr(hub, 'api', lambda: NS(token=own, whoami=whoami))
    monkeypatch.setattr(hub, 'current_token', lambda: 'cli')
    monkeypatch.setattr(hub, '_names', {})
    used = own or 'cli'
    assert hub._ask_identity().name == 'bob' and asked == [used]
    assert hub.account(used) == 'bob' and asked == [used] and list(hub._names) == [used]


# ---------------------------------------------------------------- after a restart

def earlier(monkeypatch, *items) -> JobManager:
    m = JobManager(store=Notes())
    m.jobs = [job(1)]
    m._add_earlier(list(items))
    return m


def test_earlier_jobs_come_after_those_of_this_run(monkeypatch):
    def item(title, status, **fields):
        return {**unfinished.item(job(title=title, **fields), status), 'text': 'why'}
    m = earlier(monkeypatch, item('a', 'interrupted', started=5.0), item('b', 'interrupted'), item('c', 'error'),
                item('d', 'cancelled'))
    assert [(j.id, j.title, j.status, j.message, j.error) for j in m.jobs[1:]] == [
        (0, 'a', 'interrupted', jobs.INTERRUPTED, ''), (-1, 'b', 'interrupted', jobs.INTERRUPTED_EARLY, ''),
        (-2, 'c', 'error', '', 'why'), (-3, 'd', 'cancelled', 'why', '')]
    assert all(j.tried is False for j in m.jobs)
    assert m.news == 2 and all(j.can_retry and j.earlier and not j.active for j in m.jobs[1:])


def test_an_interruption_is_mentioned_in_one_run_of_the_app_only(stores):
    def start():
        m = JobManager(store=stores())
        m._add_earlier(m.store.found)
        return m
    first = stores()
    put(first, job(1), job(2, 'error'))
    first.close(10)
    m = start()
    m.store.close(10)  # nobody opened a page
    m = start()
    assert m.mention() == 1 and m.mention() == 0
    put(m.store, job(3))  # interrupted by the end of this run
    m.store.close(10)
    m = start()
    assert m.news == 1 and sorted((j.title, j.mentioned) for j in m.jobs if j.status == 'interrupted') == [
        ('Upload 1', True), ('Upload 3', False)]


def test_what_was_seen_in_the_list_is_remembered(stores):
    m = JobManager(store=stores())
    m._add_earlier([unfinished.item(job(1, redo=None, no_retry='browser'), 'interrupted'),
                    unfinished.item(job(2), 'interrupted')])
    for j in m.jobs:
        m.store.put(unfinished.item(j, j.status))
    version = m.version
    m.saw()
    m.saw()
    assert [j.seen for j in m.jobs] == [True, False] and m.version == version + 1
    m.store.close(10)
    m = JobManager(store=None)
    m._add_earlier(stores().found)
    assert {j.title: j.seen for j in m.jobs} == {'Upload 1': True, 'Upload 2': False}


def test_whether_an_earlier_try_has_started_goes_from_job_to_job_and_into_the_file(stores, loop):  # noqa: F811
    async def scenario(m):
        m.store = stores()
        gate = threading.Event()
        blocker = m.submit('blocker', lambda j: gate.wait(10))
        await until(lambda: blocker.status == 'running')
        fresh = m.submit('fresh', lambda j: None, redo=redo())
        m.cancel(fresh)
        again = m.submit('fresh again', lambda j: None, redo=redo(), instead_of=fresh)
        assert not again.was_tried  # nothing of it has ever run
        old = job(-1, 'interrupted', started=5.0)
        for n in range(3):  # each one waits for its turn and is cancelled
            new = m.submit(f'try {n}', lambda j: None, redo=redo(), instead_of=old)
            assert new.tried and new.started is None
            m.cancel(new)
            old = new
        m.store.close(10)
        assert {i['title']: i['tried'] for i in saved()} == {'fresh again': False, 'try 2': True}
        gate.set()
    loop(scenario)
    m = JobManager(store=None)
    m._add_earlier(stores().found)
    assert {j.title: j.was_tried for j in m.jobs} == {'fresh again': False, 'try 2': True}


def test_what_a_crash_left_is_removed_as_soon_as_the_list_is_read(monkeypatch, tmp_path):
    left = tmp_path / 'a.bin.rulz-0123abcd.part'
    left.write_bytes(b'x')
    earlier(monkeypatch, unfinished.item(job(2, mark='0123abcd', parts={str(tmp_path): ['a.bin']}), 'interrupted'))
    wait(lambda: not left.exists())


def test_no_token_gets_into_the_file_with_the_commit_message(stores):
    store = stores()
    put(store, *(job(redo=redo(op, message=f'from {TOKEN}')) for op in ('upload', 'push')))
    store.close(10)
    assert [i['redo']['message'] for i in saved()] == ['from hf_...'] * 2
    assert TOKEN not in list_file().read_text()


def test_the_unfinished_files_of_a_bucket_download_are_known_before_the_first_one(monkeypatch, tmp_path):
    api = BucketApi({'a.bin': b'aaaa', 'd/b.bin': b'bbbb', 'd/' + 'x' * 250: b'c'})
    monkeypatch.setattr(hub, 'GROUP_FILES', 1)
    seen: list = []
    one = job(mark='0123abcd')
    one.save = lambda **f: seen.append(f)
    api.watch = lambda: seen.append(names(tmp_path))
    bucket(monkeypatch, api).download(entries(api), tmp_path, one)
    assert seen[0] == {'parts': {str(tmp_path): ['a.bin'], str(tmp_path / 'd'): ['b.bin', '0']}}
    assert seen[1] == ['a.bin.rulz-0123abcd.part'] and sum(isinstance(x, dict) for x in seen) == 1


def test_only_the_files_on_the_list_are_removed_after_a_crash(tmp_path):
    mine, other = '.rulz-0123abcd.part', '.rulz-99999999.part'
    (tmp_path / 'dl').mkdir()
    for name in ('a.bin' + mine, 'a.bin' + other, 'a.bin', 'not-listed.bin' + mine):
        (tmp_path / 'dl' / name).write_bytes(b'x')
    parts = {str(tmp_path / 'dl'): ['a.bin', 'gone.bin'], str(tmp_path / 'away'): ['b.bin']}
    one, fields = job(status='interrupted', mark='0123abcd', parts=parts), []
    one.save = lambda **f: fields.append(f)
    transfers.clear_after_crash(one)
    assert names(tmp_path) == sorted(['dl/a.bin', 'dl/a.bin' + other, 'dl/not-listed.bin' + mine])
    assert fields == [{'parts': {str(tmp_path / 'away'): ['b.bin']}}]  # that drive is off: later
    (tmp_path / 'away').mkdir()
    (tmp_path / 'away' / ('b.bin' + mine)).write_bytes(b'x')
    transfers.clear_after_crash(one)
    assert not names(tmp_path / 'away') and one.parts == {}


@pytest.mark.parametrize('status, busy', [('interrupted', False), ('interrupted', True), ('cancelled', False)])
def test_the_library_s_unfinished_files_of_the_job_go_and_no_others(tmp_path, monkeypatch, status, busy):
    notes = tmp_path / '.cache' / 'huggingface' / 'download'
    notes.mkdir(parents=True)
    now = time.time()
    for name, when in (('before', now - 5000), ('mine', now - 900), ('new', now + 50)):
        (notes / f'{name}.incomplete').write_bytes(b'x')
        os.utime(notes / f'{name}.incomplete', (when, when))
    monkeypatch.setattr(transfers, '_app_started', now)
    one = job(status=status, started=now - 1000, redo=redo(target=str(tmp_path)))
    if busy:  # a download writes there now: nothing of it may go
        transfers._enter(tmp_path)
    transfers.clear_after_crash(one)
    left = [p.stem for p in sorted(notes.iterdir())]
    # One that was cancelled was cleared when it ended: what is there now is another job's.
    assert left == (['before', 'new'] if status == 'interrupted' and not busy else ['before', 'mine', 'new'])
    if busy:
        transfers._leave(tmp_path, [], None)
        assert [p.stem for p in notes.iterdir()] == ['before']


# ---------------------------------------------------------------- the settings file is written as before

@pytest.mark.parametrize('windows', [False, True])
def test_the_settings_are_written_as_before(monkeypatch, tmp_path, windows):
    if os.name == 'nt' and not windows:
        pytest.skip('os.O_* modes are not kept on Windows')
    path = tmp_path / 'sub' / 'settings.json'
    monkeypatch.setattr(config, 'IS_WINDOWS', windows)
    monkeypatch.setattr(config, '_settings', config.Settings(token='t', ui='old'))
    monkeypatch.setattr(config, 'settings_path', lambda: path)
    config.save()
    data = json.loads(path.read_text(encoding='utf-8'))
    assert data['token'] == 't' and 'ui' not in data and list(path.parent.iterdir()) == [path]
    if not windows:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
