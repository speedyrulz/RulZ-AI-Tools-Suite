"""The speed audit of 23 December 2026: what is sent together, what is not sent at all, and that the result stays the
same. The numbers in the names of the tests are not times: every test counts requests, bytes or calls."""

from __future__ import annotations

import asyncio
import hashlib
import io
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from fake_hub import COMMIT, FakeHub
from huggingface_hub import HfApi
from nicegui import ui

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_audit_1213_ui import Hub, Page, repo_rows

import rulz_tray
from rulz_hf_manager import depcheck, hub, main, vast
from rulz_hf_manager.jobs import Job
from rulz_hf_manager.ui import browser, vast_page
from rulz_hf_manager.ui.common import KeySelectTable, replace_rows

SMALL = {f'c/{i:02}.txt': f'caption {i}'.encode() for i in range(24)}


@pytest.fixture
def fake(monkeypatch):
    made = []

    def make(files, wait=0.02):
        f = FakeHub(files, wait)
        made.append(f)
        monkeypatch.setattr(hub, 'api', lambda: HfApi(endpoint=f.url, token='hf_test'))
        return f
    yield make
    for f in made:
        f.close()


# ---------------------------------------------------------------- several requests at a time

def test_each_keeps_the_order_and_raises_the_first_error():
    assert hub.each(lambda x: x * 2, range(50)) == [x * 2 for x in range(50)]
    assert hub.each(str, []) == []
    here = []
    hub.each(lambda x: here.append(threading.current_thread()), [1])
    assert here == [threading.current_thread()]

    def fail(x):
        if x in (3, 5):
            raise ValueError(x)
        return x
    with pytest.raises(ValueError, match='3'):
        hub.each(fail, range(20))


# ---------------------------------------------------------------- move and copy

def test_a_move_of_small_files_commits_their_content_and_deletes_the_old_paths(fake):
    f = fake({'u/m': {**SMALL, 'other.txt': b'x'}})
    fs = hub.RepoFS('model', 'u/m')
    fs.move(fs.plan_moves([(hub.Entry('c', True), 'd')]), 'Move')
    done = f.committed()
    assert done.pop(None) == sorted(SMALL)
    assert done == {'d' + p[1:]: data for p, data in SMALL.items()}
    assert f.most > 2 and not [r for r in f.requests if 'preupload' in r[1]]


def test_a_copy_to_another_repo_gives_the_same_commit(fake):
    f = fake({'u/m': dict(SMALL), 'u/n': {}})
    hub.RepoFS('model', 'u/m').copy_to([hub.Entry('c', True)], 'dataset', 'u/n', 'in', job=Job(1, 'x'))
    assert f.commits[-1][0] == 'u/n'
    assert f.committed() == {None: [], **{'in/' + p: data for p, data in SMALL.items()}}


def test_only_a_file_that_is_what_the_list_says_becomes_an_addition(fake):
    f = fake({'u/m': dict(SMALL)})
    f.wrong = {'c/03.txt'}
    fs = hub.RepoFS('model', 'u/m')
    plan = [(e, 'd/' + e.name) for e in fs.list_files('c')] + [(e, 'README.md') for e in fs.list_files('c')[:1]]
    ops = hub.copy_operations(fs.api, fs, plan, fs)
    kept = [o.path_in_repo for o in ops if type(o).__name__ == 'CommitOperationCopy']
    assert kept == ['d/03.txt', 'README.md']  # left to huggingface_hub
    assert [o.path_in_repo for o in ops] == [d for _, d in plan]  # the order of the plan
    big = [(hub.Entry(f'b{i}', False, 5, xet_hash='x', blob_id='1' * 40), f'n{i}') for i in range(3)]
    before = len(f.requests)
    assert {type(o).__name__ for o in hub.copy_operations(fs.api, fs, big, fs)} == {'CommitOperationCopy'}
    assert len(f.requests) == before


def test_a_hub_library_without_these_fields_gets_plain_copies(fake, monkeypatch):
    f = fake({'u/m': dict(SMALL)})
    fs = hub.RepoFS('model', 'u/m')
    plan = [(e, 'd/' + e.name) for e in fs.list_files('c')]
    monkeypatch.setattr(hub, 'CommitOperationAdd', lambda *a, **k: NS())
    before = len(f.requests)
    assert {type(o).__name__ for o in hub.copy_operations(fs.api, fs, plan, fs)} == {'CommitOperationCopy'}
    assert len(f.requests) == before


def test_a_folder_moved_into_itself_is_refused_before_anything_is_asked(monkeypatch):
    monkeypatch.setattr(hub.RepoFS, 'list_files', lambda *a: pytest.fail('asked the Hub'))
    fs = hub.RepoFS('model', 'u/m')
    with pytest.raises(ValueError, match='into itself'):
        fs.plan_moves([(hub.Entry('a', True), 'z'), (hub.Entry('b', True), 'b/c')])


def test_folders_and_files_keep_their_order(monkeypatch):
    monkeypatch.setattr(hub.RepoFS, 'list_files',
                        lambda self, p: time.sleep(0.03 if p == 'a' else 0) or [hub.Entry(f'{p}/1', False)])
    fs = hub.RepoFS('model', 'u/m')
    ticked = [hub.Entry('a', True), hub.Entry('x', False), hub.Entry('b', True), hub.Entry('c', True)]
    assert [e.path for e in fs.expand(ticked)] == ['a/1', 'x', 'b/1', 'c/1']
    assert [(e.path, d) for e, d in fs.plan_moves([(e, 'n/' + e.path) for e in ticked])] == \
        [('a/1', 'n/a/1'), ('x', 'n/x'), ('b/1', 'n/b/1'), ('c/1', 'n/c/1')]


def test_small_files_go_into_a_bucket_in_one_batch(monkeypatch, tmp_path):
    batches, singles = [], []

    def download(repo, path, repo_type, revision):
        if path == 'bad.txt':
            raise OSError('no')
        return str(tmp_path / path)
    info = [NS(path=p, xet_hash=None, lfs=None, size=3) for p in ('a.txt', 'b/c.txt', 'bad.txt')]
    info.append(NS(path='big.bin', xet_hash=None, lfs=NS(sha256='1'), size=3))
    monkeypatch.setattr(hub, 'api', lambda: NS(
        get_paths_info=lambda repo, paths, **k: info, hf_hub_download=download,
        batch_bucket_files=lambda b, **k: batches.append((b, k)), copy_files=lambda s, d: singles.append(s)))
    hub.RepoFS('model', 'u/m').copy_to([hub.Entry(i.path, False) for i in info], 'bucket', 'u/b', 'd', job=Job(1, 'x'))
    assert batches == [('u/b', {'add': [(str(tmp_path / 'a.txt'), 'd/a.txt'), (str(tmp_path / 'b/c.txt'), 'd/c.txt')]})]
    assert singles == ['hf://u/m/bad.txt', 'hf://u/m/big.bin']  # the library copies these, or says why not


def test_a_move_waits_out_the_rate_limit(fake):
    f = fake({'u/m': dict(SMALL)}, wait=0)
    fs = hub.RepoFS('model', 'u/m')
    plan = fs.plan_moves([(hub.Entry('c', True), 'd')])
    f.allowed, f.window = 10, 1  # then 429 until the next second
    fs.move(plan, 'Move')
    assert len(f.committed()) == len(SMALL) + 1 and f.refused


def test_a_hub_that_keeps_refusing_is_not_asked_for_every_file(fake, monkeypatch):
    f = fake({'u/m': dict(SMALL)}, wait=0)
    fs = hub.RepoFS('model', 'u/m')
    plan = fs.plan_moves([(hub.Entry('c', True), 'd')])
    f.allowed, f.window = 0, 0
    monkeypatch.setattr('huggingface_hub.utils._http.time.sleep', lambda s: None)
    assert {type(o).__name__ for o in hub.copy_operations(fs.api, fs, plan, fs)} == {'CommitOperationCopy'}
    assert f.refused <= 8 * 6 + 8


def test_a_lost_connection_costs_only_that_file_a_second_request(fake, monkeypatch):
    f = fake({'u/m': dict(SMALL)}, wait=0)
    fs = hub.RepoFS('model', 'u/m')
    plan = fs.plan_moves([(hub.Entry('c', True), 'd')])
    monkeypatch.setattr('huggingface_hub.utils._http.close_session', lambda: pytest.fail('closed for every thread'))
    session, once = hub.get_session(), []
    real = session.send

    def send(request, **k):
        if request.url.path.endswith('07.txt') and not once:
            once.append(1)
            raise hub.httpx2.ConnectError('no route')
        return real(request, **k)
    monkeypatch.setattr(session, 'send', send)
    f.cut = {'c/03.txt'}
    fs.move(plan, 'Move')
    assert once and not f.cut
    done = f.committed()
    assert done.pop(None) == sorted(SMALL) and done == {'d' + p[1:]: data for p, data in SMALL.items()}
    assert sum('/resolve/' in r[1] for r in f.requests) == len(SMALL) + 1


def test_a_small_file_replaced_by_a_big_one_is_not_read_whole(fake, monkeypatch):
    f = fake({'u/m': {'a.txt': b'small'}})
    fs = hub.RepoFS('model', 'u/m')
    entry = fs.list_dir('')[0]
    f.files['u/m']['a.txt'] = b'x' * 50_000_000
    read = []

    class Sha1:  # the content is hashed as it arrives
        def __init__(self, header):
            assert header == b'blob 5\0'

        def update(self, part):
            read.append(len(part))

        def hexdigest(self):
            pytest.fail('read to the end')
    monkeypatch.setattr(hub, 'hashlib', NS(sha1=Sha1))
    out = io.BytesIO()
    assert hub._read_git_file(fs.api, 'model', 'u/m', entry, None, out) is False
    assert sum(read) <= 5 and len(out.getvalue()) <= 5
    assert hub._git_file_content(fs.api, 'model', 'u/m', entry, None) is None


# ---------------------------------------------------------------- download

def test_small_files_are_downloaded_with_one_request_each(fake, tmp_path):
    f = fake({'u/m': {**SMALL, 'c/deep/er.txt': b'', 'crlf.txt': b'a\r\nb'}})
    fs = hub.RepoFS('model', 'u/m')
    entries = [hub.Entry('c', True), hub.Entry('crlf.txt', False)]
    fs.download(entries, tmp_path / 'out')
    for p, data in f.files['u/m'].items():
        assert (tmp_path / 'out' / p).read_bytes() == data
    assert not [r for r in f.requests if r[0] == 'HEAD'], f.requests
    assert not list((tmp_path / 'out').rglob('*.incomplete'))
    # The library knows these files: a second download reads none of them again.
    f.requests.clear()
    fs.download(entries, tmp_path / 'out')
    assert not [r for r in f.requests if r[0] == 'GET' and '/resolve/' in r[1]], f.requests


def test_a_download_whose_content_is_wrong_is_left_to_the_library(fake, tmp_path, monkeypatch):
    f = fake({'u/m': dict(SMALL)})
    f.wrong = {'c/03.txt'}
    asked = []
    monkeypatch.setattr(HfApi, 'hf_hub_download', lambda self, repo, path, **k: asked.append(path))
    with pytest.raises(RuntimeError, match='1 of 24'):  # the stand-in above wrote nothing
        hub.RepoFS('model', 'u/m').download([hub.Entry('c', True)], tmp_path / 'out')
    assert asked == ['c/03.txt']
    assert not (tmp_path / 'out/c/03.txt').exists()


def test_what_the_library_is_told_about_xet_files_is_taken_back(tmp_path):
    from huggingface_hub import _tree_cache as tc
    files = [hub.Entry(f'{i}.bin', False, 5, sha256='a' * 64, xet_hash='b' * 64) for i in range(3)]
    before = dict(tc._IN_MEMORY_TREE_CACHE)
    with pytest.raises(RuntimeError), hub._known_to_library(files, COMMIT, tmp_path):
        new = [v for k, v in tc._IN_MEMORY_TREE_CACHE.items() if k not in before]
        assert len(new) == 1 and set(new[0]) == {'0.bin', '1.bin', '2.bin'}
        raise RuntimeError
    assert tc._IN_MEMORY_TREE_CACHE == before
    with hub._known_to_library(files, 'main', tmp_path):  # a branch can move
        assert tc._IN_MEMORY_TREE_CACHE == before


# ---------------------------------------------------------------- preview, open by name

def test_a_preview_takes_content_and_commit_from_one_answer(fake):
    f = fake({'u/m': {'a.txt': b'hello'}})
    fs = hub.RepoFS('model', 'u/m')
    entry = fs.list_dir('')[0]
    f.requests.clear()
    assert browser._read_for_preview(fs, 'a.txt', entry) == (b'hello', COMMIT)
    assert len(f.requests) == 1
    entry.xet_hash = 'x'
    assert fs.read_with_sha(entry) is None


@pytest.mark.parametrize('exists, kind', [({'model', 'space'}, 'model'), ({'space', 'dataset'}, 'dataset'),
                                          ({'space', 'bucket'}, 'space'), ({'bucket'}, 'bucket'), (set(), None)])
def test_the_kind_is_the_first_that_exists(monkeypatch, exists, kind):
    asked = []

    def repo_exists(repo, repo_type):
        asked.append(repo_type)
        return repo_type in exists

    def bucket_info(repo):
        if 'bucket' not in exists:
            raise hub.hf_errors.BucketNotFoundError('no', response=NS(headers={}, status_code=404, request=None))
    monkeypatch.setattr(hub, 'api', lambda: NS(repo_exists=repo_exists, bucket_info=bucket_info))
    if kind is None:
        with pytest.raises(ValueError):
            hub.detect_kind('u/x')
    else:
        assert hub.detect_kind('u/x') == kind
    if kind == 'model':
        assert asked == ['model']


# ---------------------------------------------------------------- the listing asked for at the start

@pytest.fixture
def listing(monkeypatch):
    """list_user_repos of a Hub that answers at once; ``n`` counts it."""
    state = NS(n=0, error=None, rows=[NS(type='model', id='me/a', visibility='public', updated_at=None, storage=1),
                                      NS(type='bucket', id='me/b', visibility='public', updated_at=None, storage=1)])

    def rows(namespace=None):
        state.n += 1
        if state.error:
            raise state.error
        return iter(state.rows)
    monkeypatch.setattr(hub, 'api', lambda: NS(list_user_repos=rows, delete_repo=lambda *a, **k: None))
    monkeypatch.setattr(hub, 'whoami', lambda force=False: hub.Identity(name='me'))
    monkeypatch.setattr(hub, 'configured_token', lambda: 'hf_test')
    monkeypatch.setattr(hub, 'token_source', lambda: 'settings')
    return state


def early_is_in():
    hub._early_listing[3].exception(timeout=5)


def test_the_first_page_uses_the_listing_asked_for_at_the_start_once(listing):
    hub.prefetch()
    early_is_in()
    assert [r.id for r in hub.list_namespace('me', ('bucket',))] == ['me/b'] and listing.n == 1
    hub.list_namespace('me')
    assert listing.n == 2


@pytest.mark.parametrize('what', ['error', 'deleted', 'login', 'old', 'other token'])
def test_an_early_listing_that_may_be_wrong_is_not_used(listing, monkeypatch, what):
    if what == 'error':
        listing.error = RuntimeError('no network yet')
    hub.prefetch()
    early_is_in()
    listing.error = None
    if what == 'deleted':
        hub.delete_repo('model', 'me/a')
    elif what == 'login':
        hub.forget_identity()
    elif what == 'old':
        hub._early_listing = (*hub._early_listing[:2], time.monotonic() - 31, hub._early_listing[3])
    elif what == 'other token':
        monkeypatch.setattr(hub, 'configured_token', lambda: 'hf_other')
    assert len(hub.list_namespace('me')) == 2 and listing.n == 2


def test_no_token_asks_nothing_at_the_start(listing, monkeypatch):
    monkeypatch.setattr(hub, 'token_source', lambda: 'none')
    hub.prefetch()
    assert hub._early_listing is None and listing.n == 0


# ---------------------------------------------------------------- My Hub again

def test_my_hub_shows_the_last_listing_while_it_asks_again(monkeypatch):
    first = Hub(monkeypatch, repo_rows())
    seen = []

    async def go():
        await first.open_hub()
        page = Hub(monkeypatch, repo_rows()[:3])
        real = hub.list_namespace

        def look(ns, *a):
            table = page.find(ui.table)[0]
            seen.append(len(table.rows))
            table.selected[:] = table.rows[:2]
            return real(ns, *a)
        monkeypatch.setattr(hub, 'list_namespace', look)
        await page.open_hub()
        assert seen[0] == 4  # the rows of before, while the Hub is asked
        assert len(page.table.rows) == 3 and [r['id'] for r in page.table.selected] == ['me/m0', 'me/m1']
        hub._listings_changed()  # a repo was deleted, renamed...
        seen.clear()
        page = Hub(monkeypatch, repo_rows()[:3])
        real = hub.list_namespace
        monkeypatch.setattr(hub, 'list_namespace', look)
        await page.open_hub()
        assert seen[0] == 0
    asyncio.run(go())


def test_a_listing_from_before_a_change_is_not_remembered():
    key = hub.listing_key('me')
    hub._listings_changed()
    hub.remember_rows(key, repo_rows())
    assert hub.seen_rows(key) is None and hub.seen_rows(hub.listing_key('me')) is None


# ---------------------------------------------------------------- the table sends its rows only when they changed

def sent(table) -> dict:
    """What the browser gets for the table now, as the outbox makes it."""
    assert table.client.outbox.updates.pop(table.id) is table
    return table._to_dict()


def test_ticks_filter_and_loading_bar_do_not_send_the_rows(monkeypatch):
    page = Page(monkeypatch, '/t-rows')

    async def go():
        async def body():
            page.table = KeySelectTable(columns=[{'name': 'n', 'field': 'n'}], rows=[{'n': i} for i in range(9)],
                                        row_key='n', selection='multiple', pagination={'rowsPerPage': 5})
        await page.open(body)
        table = page.table
        assert len(table._to_dict()['props']['rows']) == 9  # the page itself
        table.client.outbox.updates.clear()
        table.client.tab_id = 'tab'

        async def tick(added=True):
            await page.send(table, 'selection', {'added': added, 'keys': [3], 'rows': []})
        await tick()
        out = sent(table)
        assert 'rows' not in out['props'] and out['preserved_props'] == ['rows']
        assert list(out['props']['selected']) == [{'n': 3}] and len(table.rows) == 9
        await page.send(table, 'update:pagination', {'page': 2, 'rowsPerPage': 5})
        assert 'rows' not in sent(table)['props']
        table.filter = 'x'
        assert 'rows' not in sent(table)['props']
        table.set_loading(True)
        assert 'rows' not in sent(table)['props']
        # A message lost with the connection is sent again behind newer updates: it must not bring the loading bar back.
        table.set_loading(False)
        table.set_loading(True)
        lost = sent(table)
        assert lost['props']['loading'] is True
        table.set_loading(False)
        table.rows.append({'n': 9})
        assert 'rows' in sent(table)['props'] and not lost['props'].get('loading') and 'rows' not in lost['props']
        table.rows.pop()
        table.client.outbox.updates.clear()
        # Any update with rows wins, before or after a light one.
        table.update()
        await tick()
        assert 'rows' in sent(table)['props']
        await tick(False)
        table.rows.append({'n': 99})
        assert len(sent(table)['props']['rows']) == 10
        await tick()
        replace_rows(table, [{'n': 1}])
        table.set_loading(False)
        assert len(sent(table)['props']['rows']) == 1
        # Not connected (yet): the page is about to be made from the same data.
        table.client.tab_id = None
        table.set_loading(True)
        assert 'rows' in sent(table)['props']
    asyncio.run(go())


# ---------------------------------------------------------------- start-up

def test_a_passed_check_is_not_repeated_until_something_changes(monkeypatch, tmp_path):
    site = tmp_path / 'site-packages'
    (site / 'nicegui').mkdir(parents=True)
    runs = []
    monkeypatch.setattr(sys, 'path', [*sys.path, str(site)])
    monkeypatch.setattr(sys, 'base_prefix', 'elsewhere')
    monkeypatch.setattr(depcheck, 'problem', lambda *a: runs.append(1))
    monkeypatch.setattr(depcheck, '_imports_work', lambda *a: None, raising=False)
    assert depcheck.main() == 0 and depcheck.main() == 0
    assert len(runs) == 1
    (site / 'nicegui-9.dist-info').mkdir()
    depcheck.main()
    assert len(runs) == 2
    (site / '__pycache__').mkdir()
    depcheck.main()
    depcheck.STAMP.write_bytes(b'\xff\xfe')
    depcheck.main()
    assert len(runs) == 3
    extra = tmp_path / 'libs'  # found through PYTHONPATH or a .pth file
    extra.mkdir()
    monkeypatch.setattr(sys, 'path', [*sys.path, str(extra)])
    depcheck.main()
    depcheck.main()
    assert len(runs) == 4
    (extra / 'nicegui').mkdir()
    depcheck.main()
    extra.rename(tmp_path / 'gone')
    depcheck.main()
    assert len(runs) == 6
    packed = tmp_path / 'more.zip'
    packed.write_bytes(b'1')
    (site / 'broken').symlink_to(tmp_path / 'nowhere') if sys.platform != 'win32' else None
    monkeypatch.setattr(sys, 'path', [*sys.path, str(packed)])
    depcheck.main()
    depcheck.main()
    assert len(runs) == 7
    packed.write_bytes(b'12')
    depcheck.main()
    assert len(runs) == 8
    monkeypatch.setattr(sys, 'base_prefix', sys.prefix)  # not a virtual environment: always checked
    depcheck.main()
    assert len(runs) == 9


@pytest.mark.parametrize('clock', [time, NS(monotonic=lambda: 100.0, perf_counter=time.perf_counter)],
                         ids=['clock', 'same tick'])
def test_a_timer_does_not_join_a_call_older_than_a_kept_list(monkeypatch, clock):
    monkeypatch.setattr(vast, 'time', clock)  # the clock of Windows stands still for 16 ms at a time
    conn, gate, asked = vast.Conn(host='9.9.9.9', port=1), threading.Event(), threading.Event()

    def call(self, cmd, timeout=0):
        asked.set()
        assert gate.wait(10)
        return {'jobs': ['old']}
    monkeypatch.setattr(vast.Remote, 'call', call)
    slow = threading.Thread(target=vast.shared_jobs, args=(conn,))
    slow.start()
    assert asked.wait(10)
    vast.keep_jobs(conn, clock.monotonic(), ['new'])
    threading.Timer(0.3, gate.set).start()
    assert vast.shared_jobs(conn) == {'jobs': ['new']}
    slow.join(10)
    assert vast.shared_jobs(conn) == {'jobs': ['new']}


def test_a_failed_check_is_not_remembered(monkeypatch):
    monkeypatch.setattr(sys, 'base_prefix', 'elsewhere')
    monkeypatch.setattr(depcheck, 'problem', lambda *a: 'something is missing')
    assert depcheck.main() == 1 and not depcheck.STAMP.exists()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def test_a_free_port_is_not_asked_over_http(monkeypatch):
    monkeypatch.setattr(main.urllib.request, 'build_opener', lambda *a: pytest.fail('asked over HTTP'))
    assert main._already_running(free_port(), '::') is False


def test_the_tray_notices_a_free_port_within_a_second():
    began = time.perf_counter()
    assert rulz_tray.port_listens(free_port()) is False
    assert time.perf_counter() - began < 1.0  # Windows takes 2 s to refuse
    with socket.create_server(('127.0.0.1', 0)) as s:
        assert rulz_tray.port_listens(s.getsockname()[1]) is True


# ---------------------------------------------------------------- vast.ai

@pytest.mark.parametrize('sizes, workers', [([1] * 15, 4), ([1] * 16, 8), ([1] * 1000, 8), ([1] * 1001, 4),
                                            ([1] * 20 + [16 * 1024 * 1024], 4), ([], 4)])
def test_many_small_files_go_eight_at_a_time(sizes, workers):
    assert vast.transfer_workers([NS(size=s) for s in sizes]) == workers


def relative_before(path, source):
    """The rule as it was written before it became a lookup."""
    for p in source.paths:
        if path == p or (p in source.dirs and path.startswith(p.rstrip('/') + '/')):
            parent = p.rstrip('/').rpartition('/')[0]
            return path[len(parent) + 1:] if parent else path
    return path.rpartition('/')[2]


def test_relative_paths_are_what_they_were():
    paths = ['a/b', 'a', 'x/y/z.txt', 'a/b/c.txt', 'q/', 'x/y', 'top.txt', 'm/n']
    for order in (paths, paths[::-1]):
        for dirs in (['a/b', 'a', 'q/', 'x/y'], ['a', 'm/n'], []):
            source = vast.Source('model', 'u/m', None, order, dirs)
            for path in ('a/b/c.txt', 'a/b/d/e', 'a/k', 'x/y/z.txt', 'x/y/w', 'q/r', 'top.txt', 'none/f', 'ab/c', 'm/n',
                         'm/n/o'):
                assert vast._relative_to(source)(path) == relative_before(path, source), (path, order, dirs)


@pytest.mark.parametrize('have, add', [(0, 5), (8, 1), (8, 5), (10, 1), (10, 7), (10, 30), (3, 0)])
def test_lines_pushed_together_leave_the_same_log(monkeypatch, have, add):
    page = Page(monkeypatch, '/t-log')

    async def go():
        async def body():
            page.logs = [ui.log(max_lines=10), ui.log(max_lines=10)]
        await page.open(body)
        text = '\n'.join(f'new {i}' for i in range(add))
        for log in page.logs:
            log.push('\n'.join(f'old {i}' for i in range(have)))
        page.logs[0].push(text)
        vast_page.push_lines(page.logs[1], text)
        a, b = ([c.text for c in log.default_slot.children] for log in page.logs)
        assert a == b and len(b) <= 10
        assert all(c.id in page.client.elements for c in page.logs[1].default_slot.children)
        assert sum(isinstance(e, ui.label) for e in page.client.elements.values()) == len(a) + len(b) + \
            len([e for e in page.find(ui.label) if e.parent_slot.parent not in page.logs])
    asyncio.run(go())


def test_the_archive_is_quick_and_complete(monkeypatch, tmp_path):
    import zipfile
    data = b'a,b\n1,2\n' * 5000

    def download(self, entries, local_dir, job=None):
        for name in ('t.csv', 'p.avif'):
            (local_dir / 'f').mkdir(parents=True, exist_ok=True)
            (local_dir / 'f' / name).write_bytes(data)
        return local_dir
    monkeypatch.setattr(hub.RepoFS, 'download', download)
    path, _ = hub.RepoFS('model', 'u/m').download_to_temp([hub.Entry('f', True)])
    with zipfile.ZipFile(path) as z:
        kinds = {Path(i.filename).name: i.compress_type for i in z.infolist()}
        assert kinds == {'t.csv': zipfile.ZIP_DEFLATED, 'p.avif': zipfile.ZIP_STORED}
        assert {hashlib.md5(z.read(i)).digest() for i in z.infolist()} == {hashlib.md5(data).digest()}


@pytest.mark.parametrize('case', ['same', 'old helper', 'list asked meanwhile', 'other instance meanwhile'])
def test_test_shows_the_transfers_that_came_with_the_info(monkeypatch, case):
    from test_vast_183 import A, B, PageHarness
    page = PageHarness(monkeypatch, jobs=[{'id': 'j1', 'state': 'done', 'title': 'Asked for'}])
    real = vast_page.instance_info

    async def info(conn=None):
        out = await real(conn)
        if case == 'list asked meanwhile':
            for button in page.find(ui.button, lambda b: b.props.get('icon') == 'refresh'):
                await page.press(button)
        if case == 'other instance meanwhile':
            vast.save_attached(B)
        return out if case == 'old helper' else {**out, 'jobs': [{'id': 'j1', 'state': 'done', 'title': 'Came along'}]}

    async def go():
        vast.save_attached(A)
        await page.open('/t-info-jobs')
        monkeypatch.setattr(vast_page, 'instance_info', info)
        page.calls.clear()
        await page.press(page.button('Test'))
        assert ('Came along' in page.texts()) == (case == 'same')
        assert ('Asked for' in page.texts()) == (case != 'same')
        assert bool([c for c in page.calls if c[0] == 'jobs']) == (case != 'same')
        if case == 'same':  # what the 5 s timer of any tab reuses is this list, not the one from before Test
            assert vast.shared_jobs(A)['jobs'][0]['title'] == 'Came along'
    asyncio.run(go())
