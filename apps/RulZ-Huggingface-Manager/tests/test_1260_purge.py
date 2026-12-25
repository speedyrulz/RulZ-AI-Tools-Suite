"""1.26.0, deleting old files for good (purge.py, repo_guard.py): only what was confirmed is sent, once, with the
history left alone, only while nothing changed or writes, and nothing is called gone that the Hub still lists. Over
real HTTP to a Hub on this computer (storage_hub.py); the vast.ai instance is a stand-in."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage_hub import StorageHub, big, commit, sha, small, stored  # noqa: E402

from rulz_hf_manager import bulk, config, hub, purge, remote_agent, repo_guard, storage, transfers, vast  # noqa: E402
from rulz_hf_manager.jobs import JobCancelled  # noqa: E402
from rulz_hf_manager.purge import NoAnswer, NothingSent, Order, Result  # noqa: E402

A = vast.Conn(host='1.1.1.1', port=40001, instance_id=111, label='A 111')
A_MOVED = replace(A, host='1.1.1.9', port=40009)
B = vast.Conn(host='2.2.2.2', port=40002, instance_id=222, label='B 222')
APP = Path(__file__).resolve().parents[1] / 'rulz_hf_manager'
REPOS = ('model:u/r', 'dataset:u/r', 'space:u/r')


@pytest.fixture(autouse=True)
def alone(monkeypatch, tmp_path):
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')
    monkeypatch.setattr(hub, '_hub_clock', None)
    monkeypatch.setattr(purge, 'AFTER_WAITS', (0.0,) * 4)
    monkeypatch.setattr(storage, 'RETRY_WAITS', (0.0, 0.0))
    monkeypatch.setattr(repo_guard, '_purges', {})
    monkeypatch.setattr(repo_guard, '_writes', type(repo_guard._writes)())
    monkeypatch.setattr(repo_guard, '_ended_badly', {})
    monkeypatch.setattr(repo_guard, '_names', {})
    monkeypatch.setattr(repo_guard, '_closed', [])


class World:
    """The Hub with one repo, who is logged in, this app's jobs, and the attached instance."""

    def __init__(self, monkeypatch, repo: str = 'model:u/r', others: tuple[str, ...] = ()) -> None:
        self.fake = StorageHub(repo, others)
        self.fake.lfs += [stored('older', 'a.bin', 7000, 90), stored('young', days=1)]
        monkeypatch.setattr(hub, '_fixed_api', self.fake.api())
        self.ident = NS(namespaces=['u'], token_role='write')
        monkeypatch.setattr(hub, 'whoami', lambda force=False: self.ident)
        self.jobs: list = []
        self.conn: vast.Conn | None = None
        self.saves: list | Exception = []
        self.now: float | None = None  # what the instance's clock says, if it does
        self.asked: list[tuple[str, bool]] = []  # (host, fresh)
        monkeypatch.setattr(vast, 'attached', lambda: self.conn)
        monkeypatch.setattr(vast, 'shared_jobs', self._shared_jobs)
        self.said: list[str] = []
        self.gap = lambda: True  # about_to_send
        self.note = lambda close: close() or ''  # (the list on the disk is in test_1260_guard.py)
        self.closing = threading.Event()
        self.stopped = threading.Event()
        self.shown = self.look()

    def _shared_jobs(self, conn, fresh=False, timeout=45):
        self.asked.append((conn.host, fresh))
        if isinstance(self.saves, Exception):
            raise self.saves
        return {'jobs': self.saves, **({'now': self.now} if self.now else {})}

    def look(self) -> storage.Report:
        return storage.look(*self.fake.repo.split(':'), lambda: False, lambda *a: None)

    def order(self, *contents: str, **more) -> Order:
        chosen = tuple(f for c in contents or ('old',) for f in self.shown.old if f.sha == sha(c))
        return Order(self.shown, chosen, **{'conn': self.conn, **more})

    def run(self, *contents: str, order: Order | None = None, **more) -> Result:
        order = order or self.order(*contents, **more)
        result = Result(order.shown.kind, order.shown.repo_id, order.chosen)
        purge.run(order, result, lambda: self.jobs, lambda: self.stopped.is_set() or self.closing.is_set(),
                  self.closing.is_set, lambda text, n, m: self.said.append(text), lambda: self.gap(),
                  lambda close: self.note(close))
        assert not repo_guard._purges  # whatever happened, the repo is free again
        return result

    def nothing(self, says: str, *contents: str, **more) -> Result:
        """It ends without a request, and says why."""
        r = self.run(*contents, **more)
        assert says in r.stopped and not r.sent and not self.fake.batches
        assert r.summary() == f'Nothing was deleted. {r.stopped}' and not r.all_good
        assert not (r.gone or r.left or r.unknown)
        return r


@pytest.fixture
def world(monkeypatch):
    made = []

    def make(*a, **kw) -> World:
        made.append(World(monkeypatch, *a, **kw))
        return made[-1]
    yield make
    for w in made:
        w.fake.close()


def names(files) -> list[str]:
    return [f.sha for f in files]


# ---------------------------------------------------------------- what is sent

@pytest.mark.parametrize('repo', REPOS)
def test_exactly_the_chosen_files_are_sent_and_the_history_is_left_alone(world, repo):
    w = world(repo)
    refs = dict(w.shown.refs)
    r = w.run('old')
    assert w.fake.batches == [{'deletions': {'sha': [sha('old')], 'rewriteHistory': False}}]
    kind, name = repo.split(':')
    assert [p for m, p in w.fake.requests if m != 'GET'] == [f'/api/{kind}s/{name}/lfs-files/batch']
    assert w.fake.auth == {'Bearer hf_test'}
    assert r.all_good and names(r.gone) == [sha('old')] and not r.warnings
    after = w.look()
    assert after.refs == refs and names(after.old) == [sha('older')]
    assert r.summary() == 'Gone for good: 1 file, 4.9 KB.'
    assert r.notes == ["The large file in use is still in the Hub's list.",
                       'Every branch, tag and pull request has the same commit as before.']


def test_the_stand_in_rewrites_the_history_unless_told_not_to(world):
    """So the test above would see a request without the word."""
    w = world()
    w.fake.delete_large({'sha': [sha('old')]})
    assert w.look().refs != w.shown.refs


def test_several_files_and_the_words_while_it_works(world):
    w = world()
    r = w.run('older', 'old')
    assert w.fake.batches[0]['deletions']['sha'] == [sha('older'), sha('old')]
    assert len(r.gone) == 2 and r.all_good
    assert w.said[0] == 'Looking whether something writes to the repo' and 'Reading what is in use' in w.said
    assert w.said.index('Deleting') < w.said.index('Looking at the result') and 'Waiting for the Hub' not in w.said


# ---------------------------------------------------------------- 1: who, and which files

def test_who_may_do_it(world):
    w = world()
    w.ident.token_role = 'read'
    w.nothing('Your token can only read.')
    w.ident.token_role = ''  # (a fine-grained token: the Hub decides)
    w.ident.namespaces = ['me']
    w.nothing('Only for your own repos')
    w.ident = None
    w.nothing('Add a token with write access')
    assert w.fake.asked.count('tree/c1') == 1  # that of the report


def test_only_files_of_a_report_that_can_be_trusted(world):
    w = world()
    f = w.shown.old[0]
    good = w.order('old')
    w.nothing('do not agree', order=replace(good, shown=replace(w.shown, missing=1)))
    w.nothing('No file is ticked', order=replace(good, chosen=()))
    for chosen in ((f, f), (replace(f, sha=sha('new')),), (replace(f, size=1),), (replace(f, name='x'),)):
        w.nothing('not in this report', order=replace(good, chosen=chosen))
    w.nothing('Buckets', order=replace(good, shown=replace(w.shown, kind='bucket')))


def test_a_thousand_at_most(world, monkeypatch):
    w = world()
    monkeypatch.setattr(purge, 'MAX', 1)
    w.nothing('At most 1 files at a time. Ticked: 2.', 'old', 'older')
    assert w.run('old').all_good


def test_the_limit_is_the_hubs():
    assert purge.MAX == 1000


# ---------------------------------------------------------------- 2: writes of this app

@pytest.mark.parametrize('name', ['u/r', 'U/R'])
def test_a_write_of_this_app_stops_it(world, name):
    w = world()
    with repo_guard.writing('model', name):
        w.nothing('writing to u/r right now')
    assert w.run().all_good


def test_writes_to_other_repos_do_not(world):
    w = world(others=('model:u/other',))
    with repo_guard.writing('model', 'u/other'), repo_guard.writing('dataset', 'u/r'), \
            repo_guard.writing('model', 'u/deleted'), repo_guard.writing('bucket', 'u/r'):
        assert w.run().all_good


def test_a_write_under_an_old_name_stops_it(world):
    w = world()
    w.fake.moved['model:u/before'] = 'model:u/r'
    with repo_guard.writing('model', 'u/before'):
        w.nothing('u/before is this repo under another name')


def test_a_name_that_cannot_be_looked_up_stops_it(world):
    w = world()
    w.fake.fail['GET', 'model:u/x'] = 500, 'broken'
    with repo_guard.writing('model', 'u/x'):
        w.nothing('u/x may be this repo under another name')


def minutes_until(text: str) -> int:
    """From now until the 'HH:MM' behind 'ait until ' in ``text``."""
    until, now = time.strptime(text.split('ait until ')[1][:5], '%H:%M'), time.localtime()
    return (until.tm_hour * 60 + until.tm_min - now.tm_hour * 60 - now.tm_min) % 1440


def http_error(status: int) -> Exception:
    e = RuntimeError(status)
    e.response = NS(status_code=status)
    return e


@pytest.mark.parametrize('e', [
    JobCancelled(changed=False), repo_guard.RepoBusy('x'), hub.OtherRepo('x'), *map(http_error, (400, 403, 412, 429))])
def test_a_write_of_which_nothing_can_come_any_more_is_not_held_against_the_repo(world, e):
    with pytest.raises(type(e)), repo_guard.writing('model', 'u/r'):
        raise e
    assert not repo_guard.busy('model', 'u/r') and world().run().all_good
    # What an earlier one left behind still counts.
    with pytest.raises(OSError), repo_guard.writing('model', 'u/r'):
        raise OSError
    with pytest.raises(type(e)), repo_guard.writing('model', 'u/r'):
        raise e
    assert 'may still save part of it' in repo_guard.busy('model', 'u/r')


@pytest.mark.parametrize('e', [JobCancelled(), *map(http_error, (408, 500, 503)), hub.FriendlyError('x')])
def test_when_in_doubt_it_is(e):
    with pytest.raises(type(e)), repo_guard.writing('model', 'u/r'):
        raise e
    assert 'may still save part of it' in repo_guard.busy('model', 'u/r')


def test_a_push_repeats_requests_so_a_clear_no_says_nothing(world, tmp_path, monkeypatch):
    """The no can be to the second request, and the first, which got no answer, still at work."""
    (tmp_path / 'f.txt').write_text('x')

    def refused(**kw):
        raise http_error(412)
    monkeypatch.setattr(world().fake.api().__class__, 'upload_folder', lambda api, **kw: refused())
    with pytest.raises(RuntimeError):
        fs().upload_folder(tmp_path, '', 'msg', False)
    assert 'may still save part of it' in repo_guard.busy('model', 'u/r')


@pytest.mark.parametrize('end', [RuntimeError, KeyboardInterrupt])
def test_a_write_that_ended_badly_stops_it_for_ten_minutes(world, monkeypatch, end):
    w = world()
    with pytest.raises(end), repo_guard.writing('model', 'U/r'):
        raise end
    r = w.nothing('the Hub may still save part of it. Wait until ')
    assert 9 <= minutes_until(r.stopped) <= 11
    later = time.monotonic() + repo_guard.LATE + 1
    monkeypatch.setattr(repo_guard.time, 'monotonic', lambda: later)
    assert not repo_guard.busy('model', 'u/r') and not repo_guard.others('model')


def job(title='Upload', active=True, repo=None, **redo) -> NS:
    return NS(title=title, active=active, repo=repo, redo=redo or None)


@pytest.mark.parametrize('of', [
    {'repo': ('model', 'u/r')}, {'repo': ('model', 'U/R')}, {'kind': 'model', 'repo_id': 'u/r'},
    {'dest_kind': 'model', 'dest_id': 'u/r'}])
def test_a_job_that_runs_or_waits_stops_it(world, of):
    w = world()
    w.jobs = [job(**of)]
    w.nothing('still busy with the repo: "Upload"')
    w.jobs = [job(active=False, **of), job(repo=('dataset', 'u/r')), job()]
    assert w.run().all_good


def test_a_job_under_an_old_name_stops_it(world):
    w = world()
    w.fake.moved['model:u/before'] = 'model:u/r'
    w.jobs = [job(kind='model', repo_id='u/before')]
    w.nothing('still busy with the repo')


# ---------------------------------------------------------------- 2: the attached instance

def save(state='running', repo='u/r', kind='model', **more) -> dict:
    return {'id': 'j1', 'title': 'Save it', 'state': state, 'direction': 'up', 'target': {'kind': kind, 'repo': repo},
            **more}


@pytest.mark.parametrize('state', ['queued', 'running', 'something new'])
def test_a_save_from_the_instance_stops_it(world, state):
    w = world()
    w.conn, w.saves = A, [save(state)]
    w.nothing('instance is saving to this repo: "Save it"')
    assert w.asked == [('1.1.1.1', True)]


def test_other_transfers_of_the_instance_do_not(world):
    w = world(others=('model:u/other',))
    w.conn = A
    w.saves = [save(s) for s in remote_agent.FINAL] + [
        save(kind='dataset'), save(repo='u/other'), {'id': 'd', 'state': 'running', 'repo': 'u/r', 'kind': 'model'}]
    assert w.run().all_good and len(w.asked) == 2


def test_a_save_to_an_old_name_stops_it(world):
    w = world()
    w.fake.moved['model:u/before'] = 'model:u/r'
    w.conn, w.saves = A, [save(repo='u/before')]
    w.nothing('u/before is this repo under another name')


@pytest.mark.parametrize('answer', [vast.VastError('no way'), [save(target='u/r')], ['?'], None])
def test_an_instance_that_does_not_say_what_it_does(world, answer):
    """Stops it, unless the user was told and went on. An answer that is not understood is none."""
    w = world()
    w.conn, w.saves = A, answer
    w.nothing('(A 111) did not say whether it saves to this repo')
    with pytest.raises(NoAnswer):
        purge.look_for_writers(w.order(), list, lambda: False)
    assert w.run(silent=True).all_good


@pytest.mark.parametrize('state', ['error', 'cancelled', 'stopped'])
@pytest.mark.parametrize('ahead', [0, 5000, -5000])
def test_a_save_that_ended_badly_a_moment_ago_stops_it(world, state, ahead):
    """Its times are by the clock of the instance, which can be far off this computer's."""
    w = world()
    w.now, when = time.time() + ahead, 'last_seen' if state == 'stopped' else 'finished'
    w.conn, w.saves = A, [save(state, started=w.now - 999, **{when: w.now - 540})]
    r = w.nothing('A save of the vast.ai instance to this repo failed or was cut off, and the Hub may still save part '
                  'of it: "Save it". Wait until ')
    assert 0 <= minutes_until(r.stopped) <= 3
    w.saves = [save(state, started=w.now - 999, **{when: w.now - 601})]
    assert w.run().all_good


@pytest.mark.parametrize('more, blocks', [
    ({'state': 'done', 'started': 1.0, 'finished': 0}, False),  # it was all looked at
    ({'state': 'cancelled', 'finished': 0}, False),  # before its process had begun
    ({'state': 'cancelled', 'finished': 0, 'pid': 5}, True), ({'state': 'error', 'started': 1.0}, True),
    ({'state': 'stopped', 'started': 1.0, 'last_seen': 0.0}, False),
    ({'state': 'error', 'started': 1.0, 'finished': 99999}, True)])  # (a clock that was set back)
def test_which_ended_saves_count(world, more, blocks):
    """Without the instance's own time this computer's is taken, and what cannot be told counts."""
    if 'finished' in more:
        more['finished'] += time.time()
    assert len(purge._saves_of({'jobs': [save(**more)]})) == blocks


def test_going_on_without_an_answer_does_not_hide_a_save(world):
    w = world()
    w.conn, w.saves = A, [save()]
    w.nothing('instance is saving', silent=True)


@pytest.mark.parametrize('before, now', [(A, B), (None, A), (A, None)])
def test_another_instance_than_the_one_that_was_asked_about(world, before, now):
    w = world()
    w.conn = now
    w.nothing('The attached vast.ai instance is not the one it was when you were asked. Start again.', conn=before)


def test_the_instance_at_its_new_address(world):
    w = world()
    w.conn = A_MOVED
    assert w.run(conn=A).all_good and {h for h, _ in w.asked} == {'1.1.1.9'}


# ---------------------------------------------------------------- 3 and 4: the new report

@pytest.mark.parametrize('what', ['refs', 'info', 'tree', 'lfs-files', 'discussions'])
@pytest.mark.parametrize('how', [429, 500, 403, 'cut'])
def test_no_new_report(world, what, how):
    w = world()
    w.fake.instead[what] = how
    assert len(w.nothing('').stopped) > 20  # (the reason; its words are those of the report's page)


def test_a_file_in_use_again(world):
    w = world()
    w.fake.trees['c1'].append(big('back.safetensors', 'old', 5000))  # (a commit that the refs do not show)
    w.nothing('"model.safetensors" is in use now')


@pytest.mark.parametrize('group, name, says', [('branches', 'main', 'branch main'), ('branches', 'dev', 'branch dev'),
                                               ('tags', 'v1', 'tag v1'), ('pullRequests', '3', 'pull request 3')])
def test_a_ref_that_is_new_or_moved(world, group, name, says):
    w = world()
    w.fake.trees['c2'] = []
    w.fake.groups[group][name] = 'c2'
    w.nothing(f'has changed since the report was made ({says})')


def test_a_ref_that_is_gone(world):
    w = world()
    w.fake.groups['tags']['v1'] = 'c1'
    w.shown = w.look()
    del w.fake.groups['tags']['v1']
    w.nothing('(tag v1)')


def test_another_file_or_another_repo(world):
    w = world()
    old = next(r for r in w.fake.lfs if r['filename'] == 'model.safetensors' and r['size'] == 5000)
    w.fake.lfs.remove(old)
    w.nothing('not among the files that nothing uses')
    w.fake.lfs.append(old | {'size': 5001})
    w.nothing('another size or date')
    w.fake.lfs[-1] = old | {'pushedAt': stored('old', days=40)['pushedAt']}
    w.nothing('another size or date')
    w.fake.lfs[-1] = old | {'pushedAt': stored('old', days=1)['pushedAt']}
    w.nothing('not among the files that nothing uses')
    w.fake.lfs[-1] = old
    w.fake.lfs.pop(0)
    w.nothing("two lists do not agree now")


def test_a_repo_made_anew_under_the_name(world):
    w = world()
    w.fake.remake('model:u/r')
    w.nothing('another repo now')


def test_a_repo_that_was_renamed(world):
    w = world()
    w.fake.rename('model:u/r', 'model:u/new')
    w.nothing('The repo is called u/new now')


# ---------------------------------------------------------------- 5 and 6: right before it is sent

@pytest.mark.parametrize('what', ['write', 'job', 'save', 'silent'])
def test_a_write_that_began_while_the_report_was_made(world, what):
    w = world()
    w.conn = A
    ended = []

    def begin(text, n, m):
        if text == 'Reading what is in use' and not ended:
            ended.append(1)
            if what == 'write':
                w.fake.moved['model:u/other'] = 'model:u/r'  # (it began before: the guard refuses it now)
                repo_guard._writes['model', 'u/other'] += 1
                repo_guard._names['model', 'u/other'] = 'u/other'
            elif what == 'job':
                w.jobs = [job(repo=('model', 'u/r'))]
            else:
                w.saves = [save()] if what == 'save' else vast.VastError('gone')
    order = w.order()
    result = Result('model', 'u/r', order.chosen)
    purge.run(order, result, lambda: w.jobs, lambda: False, lambda: False, begin, lambda: True,
              lambda close: close() or '')
    assert ended and not result.sent and not w.fake.batches
    assert {'write': 'writing to u/other', 'job': 'still busy', 'save': 'instance is saving',
            'silent': 'did not say'}[what] in result.stopped


def test_a_commit_after_the_new_report(world):
    w = world()
    refs = w.fake.asked.count('refs')

    def third():
        if w.fake.asked.count('refs') == refs + 3:
            w.fake.trees['c2'] = [big('x', 'old', 5000)]
            w.fake.groups['branches']['main'] = 'c2'
    w.fake.instead['refs'] = third
    w.nothing('changed while it was looked at')


def test_the_last_look_must_be_answered(world):
    w = world()
    refs = w.fake.asked.count('refs')
    w.fake.instead['refs'] = lambda: 500 if w.fake.asked.count('refs') >= refs + 3 else None
    w.nothing('could not be read')


# ---------------------------------------------------------------- 7: Cancel

def test_cancelled_while_the_report_is_made(world):
    w = world()
    w.fake.instead['tree'] = lambda: w.stopped.set()
    r = w.nothing('Cancelled.')
    assert r.cancelled


def test_cancelled_right_before_it_is_sent(world):
    w = world()
    w.gap = lambda: False
    assert w.nothing('Cancelled.').cancelled


def test_the_app_closes_before_it_is_sent(world):
    w = world()
    w.fake.instead['tree'] = lambda: w.closing.set()
    assert w.nothing('The app was closing.').cancelled


def test_nothing_that_the_user_does_later_makes_it_look_cancelled(world):
    w = world()
    w.fake.instead['batch'] = lambda: w.stopped.set()
    r = w.run()
    assert r.all_good and not r.cancelled


# ---------------------------------------------------------------- 8: once, whatever the answer

@pytest.mark.parametrize('how', [500, 502, 503, 504, 408, 'cut', 'late'])
@pytest.mark.parametrize('done', [False, True])
def test_no_clear_answer_is_never_asked_again_and_the_list_decides(world, monkeypatch, how, done):
    w = world()
    go = threading.Event()

    def act():
        if done:
            w.fake.drop([sha('old')])
        if how == 'late':
            go.wait(10)
            return 500
        return how
    w.fake.instead['batch'] = act
    if how == 'late':
        monkeypatch.setattr(hub, 'HTTP_CHANGE_LIMIT', 0.3)
    r = w.run()
    go.set()
    assert len(w.fake.batches) == 1 and r.sent and not r.refusal
    assert w.fake.asked.count('batch') == 1
    if done:
        assert r.all_good and names(r.gone) == [sha('old')]
    else:
        assert r.unclear and names(r.unknown) == [sha('old')] and not r.gone and not r.all_good
        assert 'It may still be deleted. Look again in a few minutes.' in r.summary()
        assert 'gone' not in r.summary().lower() and 'nothing was' not in r.summary().lower()


@pytest.mark.parametrize('how', [400, 401, 403, 404, 409, 429])
def test_a_clear_no(world, how):
    w = world()
    w.fake.instead['batch'] = how, 'Not for you'
    r = w.run()
    assert len(w.fake.batches) == 1 and r.refusal and not r.unclear
    assert names(r.left) == [sha('old')] and not r.unknown and not r.gone
    assert 'Not deleted: 1 file' in r.summary() and 'may still' not in r.summary()
    assert 'Waiting for the Hub' not in w.said


def test_a_redirect_is_not_followed(world):
    w = world(others=('model:u/new',))
    w.fake.instead['batch'] = 307, 'moved', {'Location': '/api/models/u/new/lfs-files/batch'}
    r = w.run()
    assert len(w.fake.batches) == 1 and r.refusal == 'It has another name on the Hub now.' and r.left
    assert [p for m, p in w.fake.requests if m == 'POST'] == ['/api/models/u/r/lfs-files/batch']


# ---------------------------------------------------------------- 9: what became of it

def test_a_hub_that_takes_its_time(world):
    w = world()
    w.fake.later = 2
    lists = w.fake.asked.count('lfs-files')
    r = w.run()
    assert r.all_good and w.fake.asked.count('lfs-files') == lists + 1 + 3
    assert w.said.count('Waiting for the Hub') == 2


def test_it_gives_up_waiting(world):
    w = world()
    w.fake.later = 99
    r = w.run('old', 'older')
    assert len(r.unknown) == 2 and not r.left and not r.unclear and not r.all_good and len(w.fake.batches) == 1
    assert w.said.count('Looking at the result') == 5


def test_only_some_are_gone(world):
    w = world()
    w.fake.instead['batch'] = lambda: w.fake.drop([sha('older')]) or 500
    r = w.run('old', 'older')
    assert (names(r.gone), names(r.unknown)) == ([sha('older')], [sha('old')]) and not r.all_good
    assert 'Gone for good: 1 file, 6.8 KB. Still there: 1 file, 4.9 KB.' in r.summary()


@pytest.mark.parametrize('how', [429, 500, 'cut'])
def test_a_result_that_cannot_be_looked_at(world, how):
    w = world()
    w.fake.instead['batch'] = lambda: w.fake.instead.update({'lfs-files': how})
    r = w.run()
    assert r.sent and r.unchecked and not r.seen and not (r.gone or r.left or r.unknown)
    assert r.summary().startswith('It was sent to the Hub, but the result could not be checked. ')
    assert not r.cancelled and 'Nothing was' not in r.summary() and not r.all_good


def test_a_look_that_fails_is_made_again(world):
    w = world()
    fails = [429, 429, 429]
    w.fake.instead['batch'] = lambda: w.fake.instead.update({'refs': lambda: fails.pop() if fails else None})
    r = w.run()
    assert r.all_good and not r.unchecked and not fails


def test_what_an_earlier_look_saw_is_kept_when_the_last_one_fails(world):
    w = world()

    def act():
        w.fake.drop([sha('older')])
        seen = w.fake.asked.count('lfs-files')
        w.fake.instead['lfs-files'] = lambda: 500 if w.fake.asked.count('lfs-files') > seen + 1 else None
    w.fake.instead['batch'] = lambda: act() or 500
    r = w.run('old', 'older')
    assert r.seen and names(r.gone) == [sha('older')] and names(r.unknown) == [sha('old')] and r.unchecked
    assert 'The last look at the result failed.' in r.summary() and not r.all_good


def test_the_app_closes_right_before_it_is_sent(world):
    """``about_to_send`` says no (as ui/purge.py does when the app is closing)."""
    w = world()
    w.gap = lambda: w.closing.set()
    r = w.nothing('The app was closing.')
    assert r.cancelled and not r.closed_until and not repo_guard._closed


def test_the_looks_end_after_a_time(world, monkeypatch):
    w = world()
    w.fake.later = 99
    monkeypatch.setattr(purge, 'AFTER_WAITS', (0.0,) * 50)
    monkeypatch.setattr(purge, 'AFTER_LIMIT', -1.0)  # (0 is not over yet within one step of a coarse clock)
    n = w.fake.asked.count('lfs-files')
    r = w.run()
    assert names(r.unknown) == [sha('old')] and w.fake.asked.count('lfs-files') - n <= 3  # the new report, and a look


def test_closing_the_app_does_not_wait_for_the_next_look(world, monkeypatch):
    w = world()
    w.fake.later = 99
    monkeypatch.setattr(purge, 'AFTER_WAITS', (30.0,))
    threading.Timer(0.3, w.closing.set).start()
    began = time.monotonic()
    r = w.run()
    assert time.monotonic() - began < 15 and r.sent and r.unchecked == 'The app was closing.' and not r.cancelled


@pytest.mark.parametrize('where', ['batch', 'lfs-files'])
def test_the_app_closes_after_it_was_sent(world, where):
    w = world()
    w.fake.later = 99
    n = w.fake.asked.count('lfs-files')
    w.fake.instead[where] = lambda: w.closing.set() if w.fake.batches and (
        where == 'batch' or w.fake.asked.count('lfs-files') > n + 1) else None
    r = w.run()
    assert r.sent and not r.cancelled and r.unchecked == 'The app was closing.' and not r.gone
    assert 'Nothing was' not in r.summary() and 'ancelled' not in r.summary()


def test_a_fault_after_it_was_sent_is_not_called_nothing(world, monkeypatch):
    w = world()
    monkeypatch.setattr(purge, '_look_after', lambda *a: 1 / 0)
    r = w.run()
    assert r.sent and r.unchecked and 'could not be checked' in r.summary() and len(w.fake.batches) == 1


def test_another_repo_under_the_name_afterwards(world):
    w = world()
    w.fake.instead['batch'] = lambda: w.fake.remake('model:u/r')
    r = w.run()
    assert r.unchecked == 'Another repo has this name now.' and not r.gone and not r.all_good


def test_a_file_in_use_that_disappears_is_said_loudly(world):
    w = world()
    w.fake.instead['batch'] = lambda: w.fake.drop([sha('new')])
    r = w.run()
    (text, lost), = r.warnings
    assert '1 file in use is not in the Hub\'s list' in text
    assert lost == [f'model.safetensors (branch main), sha256 {sha("new")[:12]}'] and not r.all_good
    assert r.summary().startswith('1 file in use') and 'model.safetensors (branch main)' in r.summary()


def test_a_file_in_use_that_is_missing_for_a_moment(world):
    w = world()

    def act():
        new = w.fake.lfs.pop(0)
        n = w.fake.asked.count('lfs-files')
        w.fake.instead['lfs-files'] = lambda: (
            w.fake.lfs.insert(0, new) if w.fake.asked.count('lfs-files') == n + 2 else None)
    w.fake.instead['batch'] = act
    r = w.run()
    assert r.all_good and not r.warnings


def test_the_other_ids_of_a_file_in_use_count(world):
    w = world()
    w.fake.instead['batch'] = lambda: w.fake.lfs[0].update(fileOid=sha('x'), oid=sha('new'))
    assert not w.run().warnings


def test_a_commit_that_uses_a_deleted_file_is_said_loudly(world):
    """Between the last look and the request: only the one who committed can save that version."""
    w = world()

    def commit_now():
        w.fake.trees['c2'] = [big('model.safetensors', 'new'), big('back/a.safetensors', 'old', 5000)]
        w.fake.groups['branches']['main'] = 'c2'
        return True
    w.gap = commit_now
    trees = w.fake.asked.count('tree/c1')
    r = w.run()
    (text, lost), = r.warnings
    assert text.startswith('Somebody changed branch main meanwhile. This version has lost the content')
    assert text.endswith('Upload them again:') and lost == ['back/a.safetensors']
    assert names(r.gone) == [sha('old')] and not r.all_good
    assert w.fake.asked.count('tree/c1') == trees + 1  # only the new commit is read


def test_a_lost_file_is_not_to_be_uploaded_while_others_may_still_go(world):
    w = world()

    def act():
        w.fake.drop([sha('old')])
        w.fake.trees['c2'] = [big('back/a.safetensors', 'old', 5000)]
        w.fake.groups['branches']['main'] = 'c2'
        return 500
    w.fake.instead['batch'] = act
    r = w.run('old', 'older')
    text = next(t for t, files in r.warnings if files == ['back/a.safetensors'])
    assert text.endswith('Upload them again, but not yet (see below):') and r.keep_off


def test_a_commit_that_uses_a_file_that_may_still_go(world):
    w = world()
    w.fake.later = 99

    def commit_now():
        w.fake.trees['c2'] = [big('a', 'old', 5000)]
        w.fake.groups['tags']['v9'] = 'c2'
        return True
    w.gap = commit_now
    (text, lost), = w.run().warnings
    assert 'made tag v9' in text and 'may still be deleted' in text and lost == ['a']


def test_a_new_commit_does_not_matter_when_nothing_was_deleted(world):
    w = world()

    def act():
        w.fake.trees['c2'] = [big('a', 'old', 5000)]
        w.fake.groups['branches']['main'] = 'c2'
        return 403, 'Not for you'
    w.fake.instead['batch'] = act
    r = w.run()
    assert r.refusal and names(r.left) == [sha('old')] and not r.warnings
    assert 'Somebody changed branch main meanwhile.' in r.notes and 'tree/c2' not in w.fake.asked


@pytest.mark.parametrize('change, says', [
    (lambda f: f.trees.update(c2=[small('x')]) or f.groups['branches'].update(main='c2'),
     'Somebody changed branch main meanwhile. It uses none of the deleted files.'),
    (lambda f: f.groups['tags'].update(v2='c1'), 'Somebody made tag v2 meanwhile.'),
    (lambda f: f.groups['tags'].pop('v1'), 'Somebody deleted tag v1 meanwhile.')])
def test_other_changes_meanwhile_are_only_noted(world, change, says):
    w = world()
    w.fake.groups['tags']['v1'] = 'c1'
    w.shown = w.look()
    w.fake.instead['batch'] = lambda: change(w.fake) and None
    r = w.run()
    assert says in r.notes and not r.warnings and r.all_good
    assert not any('same commit as before' in n for n in r.notes)


def test_a_new_commit_that_cannot_be_read(world):
    w = world()
    w.fake.instead['tree/c2'] = 500

    def act():
        w.fake.trees['c2'] = []
        w.fake.groups['branches']['main'] = 'c2'
    w.fake.instead['batch'] = act
    r = w.run()
    assert 'could not be checked whether it uses a deleted file' in r.warnings[0][0] and not r.all_good


def test_renamed_right_after_it(world):
    w = world()

    def act():
        w.fake.drop([sha('old')])
        w.fake.rename('model:u/r', 'model:u/new')
    w.fake.instead['batch'] = act
    r = w.run()
    assert r.all_good and 'The repo is called u/new now.' in r.notes


# ---------------------------------------------------------------- repo_guard: writes wait for the end

def during(w: World, do) -> list:
    """``do()`` while the request is under way. What it raised, or None."""
    out: list = []

    def act():
        try:
            do()
            out.append(None)
        except Exception as e:  # noqa: BLE001
            out.append(e)
    w.fake.instead['batch'] = act
    w.run()
    assert len(out) == 1
    return out


def blocked(e) -> bool:
    return isinstance(e, repo_guard.RepoBusy) and 'Old files are being deleted from u/r right now' in str(e)


@pytest.mark.parametrize('name', ['u/r', 'U/R', 'u/before'])
def test_a_write_waits_for_the_end_of_a_deletion(world, name):
    w = world()
    w.fake.moved['model:u/before'] = 'model:u/r'

    def write():
        with repo_guard.writing('model', name):
            raise AssertionError('written')
    assert blocked(during(w, write)[0])


def test_a_write_to_a_name_that_cannot_be_looked_up_waits_too(world):
    w = world()
    w.fake.fail['GET', 'model:u/x'] = 500, 'broken'

    def write():
        with repo_guard.writing('model', 'u/x'):
            pass
    assert 'u/x may be the same repo' in str(during(w, write)[0])


def test_writes_to_other_repos_go_on(world):
    w = world(others=('model:u/other',))

    def write():
        for kind, name in (('model', 'u/other'), ('dataset', 'u/r'), ('bucket', 'u/r')):
            with repo_guard.writing(kind, name):
                pass
    assert during(w, write) == [None]


def write(name: str = 'u/r', kind: str = 'model') -> None:
    with repo_guard.writing(kind, name):
        pass


def held_back(name: str = 'u/r', kind: str = 'model') -> str:
    with pytest.raises(repo_guard.RepoBusy) as e:
        write(name, kind)
    return str(e.value)


def slow(w: World) -> Result:
    """A deletion that the Hub has not made yet when the looks at it are over."""
    w.fake.later = 99
    r = w.run()
    assert names(r.unknown) == [sha('old')]
    return r


ENDS = {'slow': lambda w: setattr(w.fake, 'later', 99), 'no answer': lambda w: w.fake.instead.update(batch=500),
        'time-out': lambda w: w.fake.instead.update(batch=408),
        'no look': lambda w: w.fake.instead.update(batch=lambda: w.fake.instead.update({'lfs-files': 500})),
        'closing': lambda w: w.fake.instead.update(batch=lambda: w.closing.set() or setattr(w.fake, 'later', 99)),
        'another repo': lambda w: w.fake.instead.update(batch=lambda: w.fake.remake('model:u/r'))}


@pytest.mark.parametrize('how', ENDS)
def test_nothing_is_written_while_files_may_still_go(world, monkeypatch, how):
    w = world()
    ENDS[how](w)
    r = w.run()
    text = held_back('U/r')
    assert text.startswith('Old files may still be being deleted from u/r. Wait until ')
    assert text.endswith(', or until a storage report without a warning does not list them any more.')
    assert 59 <= minutes_until(text) <= 61
    for said in ('Do not upload or copy anything to this repo until a storage report without a warning does not '
                 'list this file any more', f'or until {r.closed_until}.'):
        assert said in r.summary()
    write('u/r', 'dataset')
    later = time.monotonic() + repo_guard.CLOSED + 1
    monkeypatch.setattr(repo_guard.time, 'monotonic', lambda: later)
    write()


@pytest.mark.parametrize('fault', [ZeroDivisionError, KeyboardInterrupt])
def test_whatever_happens_after_it_was_sent_the_repo_stays_closed(world, monkeypatch, fault):
    w, r = world(), None

    def fail(*a):
        raise fault
    monkeypatch.setattr(purge, '_look_after', fail)
    try:
        r = w.run()
    except KeyboardInterrupt:
        pass
    assert 'may still be being deleted' in held_back() and (r is None or r.keep_off in r.summary() != '')


def test_there_is_no_moment_in_between(world, monkeypatch):
    """Closed before ``purging`` lets go."""
    w = world()
    seen, real = [], repo_guard.settle
    monkeypatch.setattr(repo_guard, 'settle', lambda *a, **kw: seen.append(list(repo_guard._purges)) or real(*a, **kw))
    slow(w)
    assert seen == [[('model', 'u/r')]]


@pytest.mark.parametrize('how', ['gone', 'refused'])
def test_a_result_that_is_certain_closes_nothing(world, how):
    w = world()
    if how == 'refused':
        w.fake.instead['batch'] = 403, 'Not for you'
    r = w.run()
    assert r.sent and not r.pending and not r.keep_off and 'upload' not in r.summary().lower()
    write()


def test_a_report_that_does_not_list_them_any_more_opens_it(world):
    w = world(others=('model:u/other',))
    w.fake.later = 99
    assert len(w.run('old', 'older').unknown) == 2
    w.fake.drop([sha('old')])
    w.look()
    held_back()  # one is still there
    repo_guard.looked('model', 'another id', frozenset())
    held_back()
    w.fake.drop([sha('older')])
    held_back()  # nobody has looked
    w.look()
    write()


def test_a_report_without_a_file_in_use_does_not_open_it(world):
    """It is not complete, so the others can be missing from it too."""
    w = world()
    slow(w)
    before, w.fake.lfs = w.fake.lfs, []
    assert w.look().missing == 1
    held_back()
    w.fake.lfs = [r for r in before if r['fileOid'] != sha('old')]
    w.look()
    write()


def test_a_result_without_a_file_in_use_does_not_either(world):
    w = world()
    repo_guard.close('model', 'u/r', None, w.shown.uid, frozenset({sha('older')}))  # (an earlier one)
    w.fake.instead['batch'] = lambda: w.fake.lfs.clear() or setattr(w.fake, 'later', 99)
    r = w.run('old')
    assert [c.shas for c in repo_guard._closed] == [{sha('older')}, {sha('old')}]
    assert 'until a storage report without a warning does not list the chosen files' in r.summary()
    assert r.closed_until in r.summary() and not r.all_good


def test_a_report_that_was_not_finished_does_not(world):
    w = world()
    slow(w)
    w.fake.drop([sha('old')])
    w.fake.instead['tree'] = 500
    with pytest.raises(storage.NoReport):
        w.look()
    held_back()


def test_another_deletion_is_not_held_back_and_its_look_counts_too(world):
    w = world()
    slow(w)
    assert not repo_guard.busy('model', 'u/r') and not repo_guard.others('model')
    w.fake.later = 0
    assert w.run().all_good
    write()


@pytest.mark.parametrize('name, says', [
    ('u/before', 'Old files may still be being deleted from u/r, and u/before may be the same repo. Wait until '),
    ('u/x', 'u/x may be the same repo'), ('u/other', None), ('u/gone', None)])
def test_another_name_of_a_closed_repo(world, name, says):
    w = world(others=('model:u/other',))
    w.fake.moved['model:u/before'] = 'model:u/r'
    w.fake.fail['GET', 'model:u/x'] = 500, 'broken'
    slow(w)
    if says:
        assert says in held_back(name)
    else:
        write(name)


# ---------------------------------------------------------------- after a restart

def hold(what: str, left: float, **more) -> dict:
    return {'what': what, 'kind': 'model', 'repo': 'u/r', 'uid': '', 'shas': None, 'until': time.time() + left, **more}


@pytest.mark.parametrize('ends, left', [(300, 5), (-1, None), (99999, 10)])  # (a clock that was set back)
def test_a_write_of_the_last_run_that_ended_badly(world, ends, left):
    purge.take_over([hold('write', ends)])
    if left is None:
        assert not repo_guard.busy('model', 'u/r') and world().run().all_good
    else:
        r = world().nothing('may still save part of it. Wait until ')
        assert left <= minutes_until(r.stopped) <= left + 2
    write()  # (another write is not held back by it)


@pytest.mark.parametrize('ends, left', [(3000, 50), (-1, None), (99999, 60)])
@pytest.mark.parametrize('known', [True, False])
def test_a_deletion_of_the_last_run_closes_the_repo(world, ends, left, known):
    w = world(others=('model:u/other',))
    w.fake.moved['model:u/before'] = 'model:u/r'
    what = {'uid': w.shown.uid, 'shas': [sha('old')]} if known else {}
    purge.take_over([hold('purge', ends, **what)])
    if left is None:
        write()
        return
    text = held_back()
    assert left <= minutes_until(text) <= left + 2
    assert text.startswith('Old files may still be being deleted from u/r. Wait until ')
    assert text.endswith('until a storage report without a warning does not list them any more.') is known
    assert 'u/before may be the same repo' in held_back('u/before')
    w.fake.fail['GET', 'model:u/x'] = 500, 'broken'
    held_back('u/x')
    if known:
        write('u/other')
    write('u/gone')  # (the Hub has no such repo)
    w.look()
    held_back()
    assert w.run().all_good  # another deletion is not held back, and its look at the result counts here too
    if known:
        write()
    else:
        held_back()  # which files it was is not known


def test_one_deletion_per_repo():
    with repo_guard.purging('model', 'u/r'):
        with pytest.raises(repo_guard.RepoBusy), repo_guard.purging('model', 'U/r'):
            pass
        with repo_guard.purging('dataset', 'u/r'):
            pass
    with repo_guard.purging('model', 'u/r'):
        pass


def test_writes_can_be_nested_and_are_counted():
    with repo_guard.writing('model', 'u/r'):
        with repo_guard.writing('model', 'u/r'):
            pass
        assert repo_guard.busy('model', 'u/r') and repo_guard.others('model') == ['u/r']
    assert not repo_guard.busy('model', 'u/r') and not repo_guard.others('model')


# ---------------------------------------------------------------- every write path of the app

def commits_of(w: World) -> list:
    return [p for m, p in w.fake.requests if m in ('POST', 'DELETE', 'PUT') and 'batch' not in p]


def fs(kind='model', repo_id='u/r', revision='main'):
    return hub.RepoFS(kind, repo_id, revision)


HUB_WRITES = {
    'small file': lambda tmp: fs().write_bytes('a.txt', b'x', 'msg'),
    'folder': lambda tmp: fs().upload_folder(tmp, '', 'msg', False),
    'branch': lambda tmp: fs().create_branch('dev', 'main'),
    'delete the repo': lambda tmp: hub.delete_repo('model', 'u/r'),
    'rename the repo': lambda tmp: hub.rename_repo('model', 'u/r', 'u/x'),
    'commit': lambda tmp: fs()._commit([], 'msg', False),
}


@pytest.mark.parametrize('what', HUB_WRITES)
def test_what_this_process_writes_is_held_back(world, tmp_path, what):
    (tmp_path / 'f.txt').write_text('x')
    w = world()
    e = during(w, lambda: HUB_WRITES[what](tmp_path))[0]
    assert blocked(e), e
    assert not commits_of(w)


@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_copying_into_the_repo_is_held_back_at_the_destination(world, kind):
    w = world(others=(f'{kind}:u/other',))
    source = hub.open_fs(kind, 'u/other')
    source.expand = lambda entries: entries
    source.api.download_bucket_files = lambda *a, files, **kw: [Path(p).write_bytes(b'{}') for _, p in files]
    entry = hub.Entry('config.json', False, 2)
    assert blocked(during(w, lambda: source.copy_to([entry], 'model', 'u/r', ''))[0]) and not commits_of(w)


def test_every_change_of_a_repo_stands_inside_a_guard():
    """Read from the code: a new one that forgets it fails here. ``create_repo``, ``duplicate_repo`` and
    ``set_private`` put no file of a repo in use."""
    changes = {'create_commit', 'upload_folder', 'upload_file', 'upload_large_folder', 'create_branch', 'create_tag',
               'create_pull_request', 'delete_repo', 'move_repo', 'delete_file', 'delete_folder', 'delete_files',
               'delete_branch', 'delete_tag', 'super_squash_history', 'merge_pull_request'}
    apis = {'api', 'a', '_api', 'hf'}
    outside, inside = [], 0

    def walk(node, guarded: bool, path: Path) -> None:
        nonlocal inside
        if isinstance(node, ast.With):
            guarded = guarded or any('repo_guard.writing(' in ast.unparse(i.context_expr) for i in node.items)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in changes \
                and ast.unparse(node.func.value).removesuffix('()').split('.')[-1] in apis:
            if guarded:
                inside += 1
            else:
                outside.append(f'{path.name}:{node.lineno} {ast.unparse(node.func)}')
        for child in ast.iter_child_nodes(node):
            walk(child, guarded, path)
    for path in APP.rglob('*.py'):
        if path.name != 'remote_agent.py':  # (runs on the instance: vast.start_upload has the guard, see below)
            walk(ast.parse(path.read_text(encoding='utf-8')), False, path)
    assert not outside and inside == 7


@pytest.mark.parametrize('how', ['start', 'retry'])
def test_a_save_from_the_instance_is_held_back(world, monkeypatch, how):
    called = []

    class Remote:
        def __init__(self, conn):
            pass

        def call(self, cmd, **kw):
            called.append((cmd, repo_guard.busy('model', 'u/r')))
            return {}
    w = world()
    w.conn = A
    monkeypatch.setattr(vast, 'Remote', Remote)
    monkeypatch.setattr(vast, 'upload_token', lambda: ('hf_x', 'limited'))
    monkeypatch.setattr(vast, 'target_privacy', lambda *a: True)
    item = {'path': '/w/a', 'dest': 'a', 'size': 1}

    def begin():
        if how == 'start':
            vast.start_upload([item], 'model', 'u/r', 'Save', A, existing={})
        else:
            vast.retry_upload({'id': 'j', 'target': {'kind': 'model', 'repo': 'u/r'}, 'token_kind': 'limited'}, A)
    assert blocked(during(w, begin)[0]) and not called
    begin()
    assert called == [(how, 'This app is writing to u/r right now. Wait until that has ended.')]


@pytest.mark.parametrize('spec, target', [
    ({'op': 'upload'}, ('model', 'u/r')), ({'op': 'push'}, ('model', 'u/r')),
    ({'op': 'copy_to', 'args': {'dest_kind': 'dataset', 'dest_id': 'u/d'}}, ('dataset', 'u/d')),
    ({'op': 'download'}, None), ({'op': 'browser_zip'}, None)])
def test_what_a_transfer_writes_to(spec, target):
    assert transfers.writes_to({'kind': 'model', 'repo_id': 'u/r', 'args': {}, **spec}) == target


def test_a_transfer_is_held_back_and_a_killed_one_is_remembered(monkeypatch):
    ran = []

    def execute(spec, job, tmp):
        ran.append(repo_guard.busy('model', 'u/r'))
        raise JobCancelled('Cancelled.')
    monkeypatch.setattr(transfers, 'execute', execute)
    spec = {'op': 'upload', 'kind': 'model', 'repo_id': 'u/r', 'args': {}}
    with repo_guard.purging('model', 'u/r'), pytest.raises(repo_guard.RepoBusy):
        transfers.run(dict(spec), NS(cancelling=False))
    assert not ran
    with pytest.raises(JobCancelled):
        transfers.run(dict(spec), NS(cancelling=False))
    assert 'writing to u/r right now' in ran[0] and 'may still save part of it' in repo_guard.busy('model', 'u/r')
    with pytest.raises(JobCancelled):
        transfers.run({**spec, 'op': 'download', 'repo_id': 'u/d'}, NS(cancelling=False))
    assert not repo_guard.busy('model', 'u/d')


@pytest.mark.parametrize('answer, clear', [
    ({'error': 'There is no file to save: nothing was started.'}, True), ({'error': 'OSError: no space'}, False),
    (subprocess.TimeoutExpired('ssh', 1), False), ('Permission denied (publickey).', True),
    ('Host key verification failed.', True), ('Connection closed by remote host', False)])
def test_what_an_instance_says_about_a_save(monkeypatch, answer, clear):
    def ran(self, payload, timeout=90):
        if isinstance(answer, Exception):
            raise answer
        text = answer if isinstance(answer, str) else ''
        return NS(returncode=255 if text else 0, stderr=text.encode(), stdout=json.dumps(answer).encode())
    monkeypatch.setattr(vast.Remote, '_run', ran)
    monkeypatch.setattr(vast, 'reconnect', lambda *a, **kw: None)
    with pytest.raises(vast.VastError) as e, repo_guard.writing('model', 'u/r'):
        vast.Remote(A).call('start')
    assert repo_guard.clear_no(e.value) is clear and bool(repo_guard.busy('model', 'u/r')) is not clear


def test_the_instance_ends_its_refusals_as_the_app_expects():
    problems = [remote_agent.upload_problem({'target': {'kind': kind, 'repo': 'u/r'}, 'items': items}, token)
                for kind, items, token in (('model', [], ''), ('x', [], 't'), ('model', [], 't'))]
    assert all(p.endswith(vast.NOTHING_STARTED) for p in problems)


@pytest.mark.parametrize('written', [True, False])
def test_the_instance_says_what_time_it_is_and_when_a_dead_save_last_worked(monkeypatch, tmp_path, written):
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path))
    (tmp_path / 'j1').mkdir()
    up = {'direction': 'up', 'target': {'kind': 'model', 'repo': 'u/r'}}
    (tmp_path / 'j1' / 'job.json').write_text(json.dumps(up))
    if written:
        (tmp_path / 'j1' / 'status.json').write_text(json.dumps({**up, 'state': 'running', 'started': 5}))
        os.utime(tmp_path / 'j1' / 'status.json', (1000, 1000))
    before = time.time()
    answer = json.loads(json.dumps(remote_agent.COMMANDS['jobs']({})))
    assert before <= answer['now'] <= time.time()
    (st,) = answer['jobs']
    assert st['state'] == 'stopped' and st['last_seen'] == (1000 if written else 0) and not purge._saves_of(answer)
    assert bool(purge._saves_of({**answer, 'now': 1500})) is written


def test_a_refusal_by_the_guard_is_a_clear_no():
    assert bulk._refused(repo_guard.RepoBusy('x'))


def test_the_texts():
    r = Result('model', 'u/r', ())
    r.stopped = 'Why.'
    assert r.summary() == 'Nothing was deleted. Why.' and isinstance(NoAnswer(''), NothingSent)
    assert purge.ref_name('refs/convert/parquet') == 'refs/convert/parquet'
    assert commit('c1') != sha('c1')
