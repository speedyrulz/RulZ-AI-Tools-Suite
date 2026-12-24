"""1.23.0, one action on many repos (bulk.py): which repos are touched, what stops it, and that the result is true. The
real huggingface_hub over HTTP to a Hub on this computer (bulk_hub.py)."""

from __future__ import annotations

import socket
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from huggingface_hub import errors as hf_errors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bulk_hub import BulkHub  # noqa: E402
from mem_hub import MemHub  # noqa: E402

from rulz_hf_manager import alerts, bulk, config, hub, platform_utils, space, unfinished  # noqa: E402
from rulz_hf_manager.bulk import DONE, FAILED, LEFT, SAME, UNKNOWN, Item, Report  # noqa: E402
from rulz_hf_manager.jobs import Job  # noqa: E402

A, B, C = 'model:u/a', 'dataset:u/b', 'bucket:u/c'


@pytest.fixture(autouse=True)
def own_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')
    monkeypatch.setattr(hub, '_hub_clock', None)


@pytest.fixture
def start(monkeypatch):
    made = []

    def make(repos, **kw) -> BulkHub:
        fake = BulkHub(repos if isinstance(repos, dict) else dict.fromkeys(repos, 'private'), **kw)
        monkeypatch.setattr(hub, '_fixed_api', fake.api())
        made.append(fake)
        return fake
    yield make
    for fake in made:
        fake.close()


def item(repo: str, **kw) -> Item:
    return Item(*repo.split(':'), **kw)


def never() -> bool:
    return False


def quiet(n, item) -> None:
    pass


def look(action, repos, listed_at=None):
    return bulk.look_first(action, [item(r) for r in repos], listed_at, never, quiet)


def do(action, items, stop=never) -> Report:
    report = Report(action, items)
    bulk.run(report, stop, quiet)
    return report


def outcomes(report) -> list[tuple[str, str]]:
    return [(r.item.id, r.outcome) for r in report.results]


def text(report, n=0) -> str:
    return report.results[n].text


# ---------------------------------------------------------------- delete

def test_delete_takes_the_listed_repos_and_no_other(start):
    fake = start([A, B, C, 'space:u/d', 'model:u/keep', 'dataset:u/a'])  # u/a is a model and a dataset
    items, others = look('delete', [A, B, C, 'space:u/d'])
    assert not others and [i.uid for i in items] == [fake.repos[r]['uid'] for r in (A, B, C, 'space:u/d')]
    report = do('delete', items)
    assert [o for _, o in outcomes(report)] == [DONE] * 4 and report.all_good
    assert fake.changes == [('delete', A), ('delete', B), ('delete', C), ('delete', 'space:u/d')]
    assert set(fake.repos) == {'model:u/keep', 'dataset:u/a'}
    assert report.summary() == '4 deleted.'


@pytest.mark.parametrize('repo', [A, C, 'space:u/d'])
@pytest.mark.parametrize('action', ['delete', 'public'])
@pytest.mark.parametrize('when', ['before the question', 'after the question'])
def test_a_renamed_repo_is_left_alone(start, repo, action, when):
    fake = start([repo])
    if when == 'after the question':
        items, _ = look(action, [repo])
    fake.rename(repo, repo.split(':')[0] + ':u/new')
    if when == 'before the question':
        items, others = look(action, [repo])
        assert not items and others[0].outcome == LEFT and 'u/new' in others[0].text
        return
    report = do(action, items)
    assert outcomes(report) == [(repo.split(':')[1], LEFT)] and 'It is called u/new now' in text(report)
    assert not fake.asked_for() and not report.all_good


@pytest.mark.parametrize('action', ['delete', 'public'])
def test_a_repo_made_anew_under_the_same_name_is_left_alone(start, action):
    fake = start([A, C])
    items, _ = look(action, [A, C])
    fake.remake(A)
    fake.remake(C)
    report = do(action, items)
    assert outcomes(report) == [('u/a', LEFT), ('u/c', LEFT)] and 'another repo' in text(report)
    assert not fake.asked_for()


def test_a_repo_made_after_the_list_was_read_is_left_alone(start):
    fake = start([A, B])
    fake.remake(A, '2026-05-01T12:00:00.000Z')
    listed = 1777636800.0  # 2026-05-01T12:00:00Z
    ready, others = look('delete', [A, B], listed - 60)
    assert [i.id for i in ready] == ['u/b'] and others[0].outcome == LEFT and 'after this list' in others[0].text
    assert len(look('delete', [A, B], listed + 60)[0]) == 2


@pytest.mark.parametrize('action', ['delete', 'public'])
@pytest.mark.parametrize('code', [404, 403, 500])
def test_what_cannot_be_looked_up_is_left_alone(start, action, code):
    fake = start([A, B])
    items, _ = look(action, [A, B])
    fake.fail['GET', A] = code
    ready, others = look(action, [A, B])
    assert [i.id for i in ready] == ['u/b'] and others[0].outcome == LEFT and others[0].text
    report = do(action, items)
    assert outcomes(report) == [('u/a', LEFT), ('u/b', DONE)]
    assert [r for _, r in fake.changes] == [B]


def test_an_item_that_was_never_looked_up_is_not_deleted(start):
    fake = start([A])
    assert outcomes(do('delete', [item(A)])) == [('u/a', LEFT)] and not fake.asked_for()


def test_a_hub_that_does_not_say_which_repo_it_is(start):
    fake = start([A])
    items, _ = look('delete', [A])
    fake.repos[A]['uid'] = ''
    assert look('delete', [A])[1][0].outcome == LEFT
    assert outcomes(do('delete', items)) == [('u/a', LEFT)] and not fake.asked_for()


def test_favorites_go_only_with_what_was_really_deleted(start):
    fake = start([A, B, 'model:u/x', 'model:u/y'])
    s = config.get()
    s.favorites = [{'kind': k, 'id': i} for k, i in (r.split(':') for r in fake.repos)]
    s.recent = list(s.favorites)
    items, _ = look('delete', list(fake.repos))
    fake.fail.update({('DELETE', B): 403, ('DELETE', 'model:u/x'): 404})
    report = do('delete', items)
    assert outcomes(report) == [('u/a', DONE), ('u/b', FAILED), ('u/x', FAILED), ('u/y', DONE)]
    assert [f['id'] for f in s.favorites] == [f['id'] for f in s.recent] == ['u/b', 'u/x']
    assert 'Not found, or' in text(report, 2)


def test_a_repo_that_somebody_else_deleted_meanwhile_is_not_called_deleted(start):
    fake = start([A])
    items, _ = look('delete', [A])
    config.get().favorites = [{'kind': 'model', 'id': 'u/a'}]
    fake.fail['DELETE', A] = lambda: fake.repos.pop(A) and 404
    report = do('delete', items)
    assert outcomes(report) == [('u/a', FAILED)] and 'Not found, or' in text(report)
    assert config.get().favorites, 'a 404 also comes for a repo that this token cannot see'


@pytest.mark.parametrize('gone, says', [(True, 'probably deleted'), (False, 'may still be deleted'),
                                        (None, 'could not be checked')])
def test_a_delete_without_a_clear_answer_is_looked_up_and_never_called_failed(start, gone, says):
    fake = start([A, B])
    items, _ = look('delete', [A, B])
    config.get().favorites = [{'kind': 'model', 'id': 'u/a'}]

    def breaks():
        if gone:
            del fake.repos[A]
        elif gone is None:
            fake.fail['GET', A] = 500
        return 502
    fake.fail['DELETE', A] = breaks
    report = do('delete', items)
    assert outcomes(report) == [('u/a', UNKNOWN), ('u/b', DONE)]
    assert says in text(report) and not report.all_good
    assert config.get().favorites, 'a 404 also comes for a repo that this token cannot see any more'
    assert fake.asked_for().count(('DELETE', '/api/repos/delete')) == 2, 'nothing is sent twice'


@pytest.mark.parametrize('then, says', [
    ('remade', 'Another repo is there now.'), ('renamed', 'It is called u/new now.'),
    ('unclear', 'It could not be checked whether it is still there.')])
def test_what_is_there_after_an_unclear_delete_is_told_as_it_is(start, monkeypatch, then, says):
    fake = start([A])
    items, _ = look('delete', [A])

    def breaks():
        if then == 'remade':
            fake.remake(A)
        elif then == 'renamed':
            fake.rename(A, 'model:u/new')
        else:
            monkeypatch.setattr(hub, 'look_at', lambda kind, name: hub.Seen(name, '', 'private'))
        return 502
    fake.fail['DELETE', A] = breaks
    report = do('delete', items)
    assert outcomes(report) == [('u/a', UNKNOWN)] and says in text(report)


def test_a_timeout_the_hub_answers_with_is_no_clear_no(start):
    fake = start([A])
    items, _ = look('delete', [A])
    fake.fail['DELETE', A] = 408
    report = do('delete', items)
    assert outcomes(report) == [('u/a', UNKNOWN)]
    assert '. It was still there' in text(report), 'two sentences'


def test_a_hub_that_never_answers_a_delete_does_not_hang(start, monkeypatch):
    fake = start([A])
    items, _ = look('delete', [A])
    monkeypatch.setattr(hub, 'HTTP_CHANGE_LIMIT', 0.3)
    fake.fail['DELETE', A] = lambda: time.sleep(1.5) or 500
    began = time.monotonic()
    report = do('delete', items)
    assert time.monotonic() - began < 1.4
    assert outcomes(report) == [('u/a', UNKNOWN)] and 'did not answer in time' in text(report)


@pytest.mark.parametrize('action, after', [('public', 'public'), ('private', 'private')])
def test_a_change_that_comes_after_the_wait_is_not_called_failed(start, monkeypatch, action, after):
    """The app gives up waiting and sees the old state, and then the Hub makes the change after all."""
    before = 'private' if action == 'public' else 'public'
    fake = start({A: before})
    items, _ = look('delete', [A])
    monkeypatch.setattr(hub, 'HTTP_CHANGE_LIMIT', 0.3)
    fake.fail['PUT', A] = lambda: time.sleep(1)  # and then it does it
    report = do(action, items)
    assert outcomes(report) == [('u/a', UNKNOWN)]
    assert f'still {before} right after that, but it may still become {after}' in text(report)
    for _ in range(300):
        if fake.repos[A]['visibility'] == after:
            break
        time.sleep(0.01)
    assert fake.repos[A]['visibility'] == after


@pytest.mark.parametrize('code', [401, 429])
def test_the_look_after_an_unclear_delete_stops_the_rest_too(start, code):
    fake = start([A, B])
    items, _ = look('delete', [A, B])

    def breaks():
        fake.fail['GET', A] = code
        return 502
    fake.fail['DELETE', A] = breaks
    report = do('delete', items)
    assert outcomes(report) == [('u/a', UNKNOWN)] and [i.id for i in report.untried] == ['u/b']
    assert str(code) in report.stopped and B in fake.repos


# ---------------------------------------------------------------- the rules that stop it

@pytest.mark.parametrize('action', ['delete', 'private', 'public'])
@pytest.mark.parametrize('method', ['GET', 'PUT'])
@pytest.mark.parametrize('code', [401, 429])
def test_a_refused_token_and_too_many_requests_stop_the_rest(start, action, method, code):
    fake = start(dict.fromkeys(['model:u/1', 'model:u/2', 'model:u/3', 'model:u/4'],
                               'public' if action == 'private' else 'private'))
    items, _ = look('delete', list(fake.repos))
    fake.fail['DELETE' if (action, method) == ('delete', 'PUT') else method, 'model:u/2'] = code
    report = do(action, items)
    assert [i for i, _ in outcomes(report)] == ['u/1', 'u/2'] and report.results[0].outcome == DONE
    assert report.results[1].outcome != DONE and str(code) in report.stopped and not report.cancelled
    assert [i.id for i in report.untried] == ['u/3', 'u/4']
    assert '2 not tried' in report.summary() and not report.all_good
    assert not [r for r in fake.changes if r[1] in ('model:u/3', 'model:u/4')]


@pytest.mark.parametrize('action', ['delete', 'public'])
def test_the_look_before_the_question_stops_too(start, action):
    fake = start([A, B])
    fake.fail['GET', B] = 429
    with pytest.raises(hub.FriendlyError, match='429'):
        look(action, [A, B])
    fake.fail['GET', B] = 401
    with pytest.raises(hub.FriendlyError, match='token was rejected'):
        look(action, [A, B])


def test_other_failures_do_not_stop_the_rest(start):
    fake = start([f'model:u/{n}' for n in range(5)])
    items, _ = look('delete', list(fake.repos))
    fake.fail.update({('DELETE', 'model:u/0'): (403, 'You need the write role'), ('DELETE', 'model:u/2'): 409})
    report = do('delete', items)
    assert [o for _, o in outcomes(report)] == [FAILED, DONE, FAILED, DONE, DONE]
    assert 'You need the write role' in text(report)
    assert report.summary() == '2 failed, 3 deleted.'


def test_cancel_stops_between_two_repos_and_before_the_delete_itself(start):
    fake = start([A, B, C])
    items, _ = look('delete', [A, B, C])
    report = do('delete', items, stop=lambda: len(fake.changes) == 1)
    assert outcomes(report) == [('u/a', DONE)] and report.cancelled
    assert [i.id for i in report.untried] == ['u/b', 'u/c'] and report.summary() == '2 not tried, 1 deleted.'

    looked = len(fake.requests)
    report = do('delete', items[1:], stop=lambda: len(fake.requests) > looked)  # pressed while it is looked up
    assert not report.results and len(report.untried) == 2 and fake.changes == [('delete', A)]


def test_cancel_stops_between_two_that_are_made_private(start):
    fake = start({A: 'public', B: 'public', C: 'public'})
    report = do('private', [item(A), item(B), item(C)], stop=lambda: len(fake.changes) == 1)
    assert outcomes(report) == [('u/a', DONE)] and [i.id for i in report.untried] == ['u/b', 'u/c']
    assert fake.changes == [('private', A)] and report.cancelled


def test_a_fault_of_the_app_is_told_and_does_not_stop_the_rest(start, monkeypatch):
    start([A, B])
    items, _ = look('delete', [A, B])
    real = hub.delete_repo
    monkeypatch.setattr(bulk, '_check', lambda item, stop: 1 / 0 if item.id == 'u/a' else None)
    monkeypatch.setattr(hub, 'delete_repo', real)
    assert outcomes(do('delete', items)) == [('u/a', UNKNOWN), ('u/b', DONE)]


# ---------------------------------------------------------------- private and public

def test_private_is_sent_for_every_repo_and_read_back(start):
    fake = start({A: 'public', B: 'private', C: 'public', 'space:u/s': 'protected'})
    report = do('private', [item(A, visibility='private'), item(B, visibility='private'), item(C),
                            item('space:u/s')])  # the list says that A is private: it is out of date
    assert report.all_good and report.summary() == '4 private now.'
    assert [r for m, r in fake.asked_for()] == ['/api/models/u/a/settings', '/api/datasets/u/b/settings',
                                           '/api/buckets/u/c/settings', '/api/spaces/u/s/settings']
    assert {v['visibility'] for v in fake.repos.values()} == {'private'}
    gets = [p for m, p in fake.requests if m == 'GET' and p.startswith('/api/') and 'harness' not in p]
    assert gets == ['/api/models/u/a', '/api/datasets/u/b', '/api/buckets/u/c', '/api/spaces/u/s']


def test_private_now_is_said_only_for_what_was_read_back(start):
    fake = start(dict.fromkeys([A, B, C, 'space:u/s'], 'public'))
    fake.fail['GET', A] = 500  # cannot be read
    fake.fail['PUT', B] = 200  # says yes and does nothing
    fake.fail['PUT', C] = (403, 'Private repository storage limit reached, please upgrade your plan')
    fake.says_visibility = False  # a Space that only says "private" may be a protected one
    report = do('private', [item(r) for r in fake.repos])
    assert outcomes(report) == [('u/a', UNKNOWN), ('u/b', FAILED), ('u/c', FAILED), ('u/s', UNKNOWN)]
    assert 'could not be checked' in text(report, 0) and 'still public right after' in text(report, 1)
    assert 'storage limit reached' in text(report, 2) and 'still public' in text(report, 2)
    assert 'could not be checked' in text(report, 3)


def test_a_protected_space_that_stays_protected_is_not_called_private(start):
    fake = start({'space:u/s': 'protected'})
    fake.fail['PUT', 'space:u/s'] = 200
    report = do('private', [item('space:u/s')])
    assert outcomes(report) == [('u/s', FAILED)] and 'still protected' in text(report)


def test_private_does_not_follow_a_rename(start):
    fake = start({A: 'public'})
    fake.rename(A, 'model:u/new')
    report = do('private', [item(A)])
    assert outcomes(report) == [('u/a', LEFT)] and not fake.changes and 'another name' in text(report)
    hub.set_private('model', 'u/a', True)  # what the library does without the guard: it follows
    assert fake.changes == [('private', 'model:u/new')]


@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_public_never_follows_a_rename_that_comes_between_the_look_and_the_change(start, monkeypatch, kind):
    repo = f'{kind}:u/a'
    fake = start({repo: 'private'})
    items, _ = look('public', [repo])
    real = hub.set_private

    def renamed_meanwhile(*args):
        fake.rename(repo, f'{kind}:u/new')
        real(*args)
    monkeypatch.setattr(hub, 'set_private', renamed_meanwhile)
    report = do('public', items)
    assert outcomes(report) == [('u/a', LEFT)] and not fake.changes
    assert fake.repos[f'{kind}:u/new']['visibility'] == 'private'


def test_a_rename_right_after_the_change_is_not_read_as_its_result(start):
    """The read-back follows the redirect: what it shows is a repo with another name."""
    fake = start({A: 'public'})

    def renamed():
        fake.rename(A, 'model:u/new')
        fake.repos['model:u/new']['visibility'] = 'private'
        return 200
    fake.fail['PUT', A] = renamed
    report = do('private', [item(A)])
    assert outcomes(report) == [('u/a', UNKNOWN)] and 'It is called u/new now' in text(report)


def test_public_skips_what_is_public_already_and_says_so(start):
    fake = start({A: 'public', B: 'private', C: 'private', 'space:u/s': 'protected'})
    items, others = look('public', list(fake.repos))
    assert [(r.item.id, r.outcome) for r in others] == [('u/a', SAME)]
    assert [(i.id, i.visibility) for i in items] == [('u/b', 'private'), ('u/c', 'private'), ('u/s', 'protected')]
    fake.repos[B]['visibility'] = 'public'  # meanwhile, by somebody else
    report = do('public', items)
    assert outcomes(report) == [('u/b', SAME), ('u/c', DONE), ('u/s', DONE)] and report.all_good
    assert [p for _, p in fake.asked_for()] == ['/api/buckets/u/c/settings', '/api/spaces/u/s/settings']
    assert report.summary() == '2 public now, 1 public already.'


def test_the_look_shows_what_the_repo_is_now(start):
    fake = start({A: 'public'})
    fake.repos[A]['size'] = 5
    (now,), _ = bulk.look_first('delete', [item(A, visibility='private', size=99, hidden=True)], None, never, quiet)
    assert (now.visibility, now.size, now.hidden) == ('public', 5, True)


@pytest.mark.parametrize('ahead', [-600, 0, 600])
def test_when_a_list_was_read_is_told_by_the_clock_of_the_hub(start, monkeypatch, ahead):
    fake = start([A])
    fake.ahead = ahead
    monkeypatch.setattr(hub, 'whoami', lambda: NS(name='u', orgs=[]))
    before = time.time()
    rows = hub.list_namespace('u')
    assert ahead - 3 < rows.read_at - before < ahead + 0.5 and [r.id for r in rows] == ['u/a']
    monkeypatch.setattr(hub, 'whoami', lambda: NS(name='else', orgs=[]))
    for kind in ('list_models', 'list_datasets', 'list_spaces', 'list_buckets'):
        monkeypatch.setattr(hub._fixed_api, kind, lambda **kw: [])
    assert ahead - 3 < hub.list_namespace('u').read_at - before < ahead + 1


def test_a_list_that_was_asked_for_at_the_start_is_as_old_as_it_is(start, monkeypatch):
    start([A])
    monkeypatch.setattr(hub, 'whoami', lambda: NS(name='u', orgs=[]))
    asked = Future()
    asked.set_result([])
    monkeypatch.setattr(hub, '_early_listing',
                        (hub.configured_token(), hub._listing_changes, time.monotonic() - 20, asked))
    hub.look_at('model', 'u/a')
    assert -23 < hub.list_namespace('u').read_at - time.time() < -19


def test_only_the_api_tells_the_time_and_a_strange_date_does_not_matter(monkeypatch):
    def heard(url, **headers):
        hub._read_clock(NS(request=NS(url=NS(path=url)), headers=headers))
    monkeypatch.setattr(hub, '_hub_clock', None)
    assert abs(hub.hub_time(time.monotonic()) - time.time()) < 0.5, 'nothing heard yet: the clock of this PC'
    heard('/u/a/resolve/main/x', date='Thu, 01 Jan 2026 00:00:00 GMT')
    heard('/api/models')
    heard('/api/models', date='yesterday')
    assert hub._hub_clock is None
    heard('/api/models', date='Thu, 01 Jan 2026 00:00:00 GMT')
    assert abs(hub.hub_time(time.monotonic()) - 1767225600) < 0.5


def test_the_guard_is_only_for_changes_and_only_inside(start):
    fake = start([A])
    fake.rename(A, 'model:u/new')
    with hub.only_this_repo():
        assert hub.look_at('model', 'u/a').id == 'u/new'  # reading follows, and shows the new name
        with pytest.raises(hub.OtherRepo):
            hub.set_private('model', 'u/a', False)
        others = []
        thread = threading.Thread(target=lambda: others.append(hub._exact.on))
        thread.start()
        thread.join()
    assert others == [False] and not hub._exact.on


# ---------------------------------------------------------------- downloads

def folder(kind, repo_id) -> Path:
    return Path('dl') / f'{kind}s' / repo_id


def test_the_files_are_listed_for_one_repo_after_the_other(start, monkeypatch, tmp_path):
    fake = start([f'model:u/{n}' for n in range(6)], files={'u/0': {}, 'u/3': {'a/b.bin': b'x' * 10, 'c': b'yy'}})
    ready, report = bulk.look_at_downloads([item(r) for r in fake.repos], lambda k, r: tmp_path / r, [], never, quiet)
    assert fake.most == 1
    assert [d.item.id for d in ready] == ['u/1', 'u/2', 'u/3', 'u/4', 'u/5']
    assert ready[2].need.bytes == 12 and bulk.total(ready).bytes == 12 + 4 * 2
    assert [(r.item.id, r.outcome, r.text) for r in report.results] == [('u/0', LEFT, 'It is empty.')]


def test_two_repos_for_one_folder_are_not_both_started(monkeypatch):
    monkeypatch.setattr(hub, '_fixed_api', MemHub({'x.txt': b'1'}))
    waiting = Job(1, 'd', redo=unfinished.make('download', 'model', 'u/Third', None, paths=['x.txt'],
                                               target=str(folder('model', 'u/Third').absolute()), since=1.0))
    ended = Job(2, 'd', status='done', redo=unfinished.make('download', 'model', 'u/Fourth', None, paths=['x.txt'],
                                                            target=str(folder('model', 'u/Fourth').absolute()),
                                                            since=1.0))
    items = [Item('model', i) for i in ('u/Name', 'u/name', 'u/name.', 'u/third', 'u/Third', 'u/fourth')]
    items.append(Item('dataset', 'u/name'))
    ready, report = bulk.look_at_downloads(items, lambda k, r: folder(k, r).absolute(), [waiting, ended], never, quiet)
    assert [(d.item.kind, d.item.id) for d in ready] == [('model', 'u/Name'), ('model', 'u/fourth'),
                                                         ('dataset', 'u/name')]
    texts = {r.item.id: r.text for r in report.results}
    assert 'same folder as u/Name' in texts['u/name'] and 'same folder as u/Name' in texts['u/name.']
    assert 'same folder as u/Third' in texts['u/third'] and 'already' in texts['u/Third']


@pytest.mark.parametrize('code', [401, 429, 500])
def test_a_size_that_cannot_be_looked_up(start, monkeypatch, tmp_path, code):
    """The files are listed, but not their sizes."""
    fake = start([f'model:u/{n}' for n in range(3)])
    real = hub.RepoFS.files_for_download
    asked = []

    def sizes(fs, entries):
        asked.append(fs.repo_id)
        if fs.repo_id == 'u/1':
            raise hf_errors.HfHubHTTPError('no', response=NS(status_code=code, headers={}, request=None))
        return real(fs, entries)
    monkeypatch.setattr(hub.RepoFS, 'files_for_download', sizes)
    ready, report = bulk.look_at_downloads([item(r) for r in fake.repos], lambda k, r: tmp_path / r, [], never, quiet)
    if code == 500:  # it starts, as on its own page, and it is told
        assert [d.item.id for d in ready] == ['u/0', 'u/1', 'u/2'] and not report.stopped
        assert [bool(d.note) for d in ready] == [False, True, False] and 'free space was not checked' in ready[1].note
        return
    assert asked == ['u/0', 'u/1'] and [d.item.id for d in ready] == ['u/0']
    assert str(code) in report.stopped and outcomes(report) == [('u/1', LEFT)]


@pytest.mark.parametrize('files, empty', [({'.gitattributes': b'x'}, True), ({}, True),
                                          ({'a/.gitattributes': b'x'}, False),
                                          ({'.gitattributes': b'x', 'a': b'y'}, False)])
def test_a_new_repo_has_only_gitattributes_and_counts_as_empty(start, tmp_path, files, empty):
    start([A], files={'u/a': files})
    ready, report = bulk.look_at_downloads([item(A)], lambda k, r: tmp_path / r, [], never, quiet)
    assert (outcomes(report) == [('u/a', LEFT)]) is empty is (not ready)


def test_a_folder_is_known_when_the_download_folder_is_a_relative_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    job = Job(1, 'd', status='running', redo=unfinished.make(
        'download', 'model', 'u/a', None, paths=['x'], target=str(folder('model', 'u/a').absolute()), since=1.0))
    ready, report = bulk.look_at_downloads([item(A)], folder, [job], never, quiet)
    assert not ready and 'already' in report.results[0].text


def test_the_space_is_summed_for_each_drive(monkeypatch, tmp_path):
    """<root>/models is a link to another drive."""
    monkeypatch.setattr(bulk, 'disk_room',
                        lambda p: platform_utils.Room(1, 2, 'D' if 'models' in Path(p).parts else 'C'))
    ready = [bulk.Download(item(r), None, [], tmp_path / f'{r.split(":")[0]}s' / 'u' / 'x', space.Need(n))
             for n, r in enumerate(['model:u/a', 'dataset:u/b', 'model:u/c'], 1)]
    assert [(f, bulk.total(some).bytes) for f, some in bulk.by_drive(ready, tmp_path)] == [
        (tmp_path / 'models' / 'u' / 'x', 4), (tmp_path, 2)]
    assert bulk.by_drive([], tmp_path) == []


def test_cancel_stops_the_listing(start, tmp_path):
    fake = start([f'model:u/{n}' for n in range(4)])
    seen = []
    ready, report = bulk.look_at_downloads([item(r) for r in fake.repos], lambda k, r: tmp_path / r, [],
                                           lambda: len(seen) == 2, lambda n, i: seen.append(i.id))
    assert report.cancelled and [d.item.id for d in ready] == ['u/0', 'u/1']
    assert not [p for _, p in fake.requests if '/u/2' in p]


@pytest.mark.parametrize('code, started, untried', [(404, ['u/0', 'u/2'], []), (401, ['u/0'], ['u/2'])])
def test_a_repo_whose_files_cannot_be_listed(start, tmp_path, code, started, untried):
    fake = start([f'model:u/{n}' for n in range(3)])
    real = fake.more
    fake.more = lambda h, path, body: h.answer(b'{}', code) or True if '/u/1/tree' in path else real(h, path, body)
    ready, report = bulk.look_at_downloads([item(r) for r in fake.repos], lambda k, r: tmp_path / r, [], never, quiet)
    for d in ready:
        report.add(d.item, DONE)
    assert [d.item.id for d in ready] == started and [i.id for i in report.untried] == untried
    assert report.results[0].text and bool(report.stopped) is (code == 401)


# ---------------------------------------------------------------- small things

@pytest.mark.parametrize('namespace, mine, role, ok', [
    ('me', ['me', 'org'], 'write', True), ('org', ['me', 'org'], 'fineGrained', True), ('org', ['me', 'org'], '', True),
    ('ORG', ['me', 'Org'], 'write', True), ('me', ['me'], 'read', False), ('other', ['me'], 'write', False),
    (None, ['me'], 'write', False),
    ('me', [], '', False)])
def test_where_changes_are_offered(namespace, mine, role, ok):
    assert (bulk.why_not(namespace, mine, role) == '') is ok


def test_the_jobs_that_are_busy_with_a_repo():
    up = Job(1, 'Upload to u/a', redo={'op': 'upload', 'kind': 'model', 'repo_id': 'u/a'})
    copy = Job(2, 'Copy to u/a', status='running', redo={'op': 'copy_to', 'kind': 'bucket', 'repo_id': 'u/z',
                                                         'dest_kind': 'model', 'dest_id': 'u/a'})
    moved = Job(3, 'Move in u/a', status='running', repo=('model', 'u/a'))
    over = Job(4, 'Ended', status='done', repo=('model', 'u/a'))
    other = Job(5, 'A dataset', status='running', repo=('dataset', 'u/a'))
    plain = Job(6, 'No repo', status='running')
    assert bulk.jobs_with([item(A)], [up, copy, moved, over, other, plain]) == ['Upload to u/a', 'Copy to u/a',
                                                                                'Move in u/a']


def test_texts():
    items = [item(A, size=1024 ** 3), item(B, size=1024 ** 3), item('model:u/x')]
    assert bulk.sizes(items) == '2.0 GB and 1 of unknown size' and bulk.counted(items) == '2 models, 1 dataset'
    assert bulk.sizes([item(A)]) == '1 of unknown size'


def test_no_token_in_a_reason():
    answer = NS(status_code=403, headers={}, request=None)
    e = hf_errors.HfHubHTTPError('x', response=answer, server_message='hf_abcdefghijklmnop may not')
    assert 'abcdef' not in bulk.reason(e) and 'may not' in bulk.reason(e)


def test_a_bulk_job_holds_quit_and_sleep_and_names_its_alert(monkeypatch):
    from rulz_hf_manager import main, power
    from rulz_hf_manager.jobs import manager
    job = Job(1, 'Delete: 2 models', status='running', limited=False, report=Report('delete', []), started=1.0)
    monkeypatch.setattr(manager, 'jobs', [job])
    assert power.wanted() and 'Delete: 2 models' in main.rulz_status()['what']
    monkeypatch.setattr(alerts, '_alerts', alerts.deque(maxlen=5))
    job.status, job.error, job.finished = 'error', '1 failed, 1 deleted.', 2.0
    alerts.job_finished(job, None)
    assert alerts.recent()[-1]['title'] == 'Not everything was done' and '1 failed' in alerts.recent()[-1]['text']
