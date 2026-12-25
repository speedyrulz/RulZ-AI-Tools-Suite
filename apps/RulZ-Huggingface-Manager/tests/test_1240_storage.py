"""1.24.0, the storage report (storage.py): a file in use is never on the list, and a check that is not complete gives
no report. Over real HTTP to a Hub on this computer (storage_hub.py)."""

from __future__ import annotations

import ast
import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from storage_hub import StorageHub, big, commit, sha, small, stored  # noqa: E402

from rulz_hf_manager import config, hub, storage  # noqa: E402
from rulz_hf_manager.storage import Amount, NoReport, Stopped  # noqa: E402

APP = Path(__file__).resolve().parents[1] / 'rulz_hf_manager'


@pytest.fixture(autouse=True)
def own_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')
    monkeypatch.setattr(hub, '_hub_clock', None)


@pytest.fixture
def start(monkeypatch):
    made = []

    def make(*a, **kw) -> StorageHub:
        fake = StorageHub(*a, **kw)
        monkeypatch.setattr(hub, '_fixed_api', fake.api())
        made.append(fake)
        return fake
    yield make
    for fake in made:
        fake.close()


def look(fake, stop=lambda: False, tell=lambda *a: None) -> storage.Report:
    return storage.look(*fake.repo.split(':'), stop, tell)


def names(report) -> list[str]:
    return [f.sha for f in report.old]


def refused(fake, says: str) -> None:
    with pytest.raises(NoReport, match=says):
        look(fake)


# ---------------------------------------------------------------- what is on the list

@pytest.mark.parametrize('repo', ['model:u/r', 'dataset:u/r', 'space:u/r'])
def test_the_report(start, repo):
    fake = start(repo)
    fake.lfs += [stored('older', 'a.bin', 7000, 90), stored('young', size=300, days=2)]
    r = look(fake)
    assert (r.kind, r.repo_id, r.uid) == (*repo.split(':'), f'{1:024x}')
    assert [(f.sha, f.name, f.size) for f in r.old] == [(sha('older'), 'a.bin', 7000),
                                                        (sha('old'), 'model.safetensors', 5000)]
    assert abs(r.old[0].pushed.timestamp() - (time.time() - 90 * 86400)) < 5
    assert (r.total, r.used, r.unused, r.young) == (Amount(4, 13300), Amount(1, 1000), Amount(2, 12000),
                                                    Amount(1, 300))
    assert r.trusted and not r.missing and not r.undated and r.stored == 1024 ** 3
    assert r.refs == {'refs/heads/main': commit('c1')} and r.counts['branches'] == 1
    assert abs(r.at.timestamp() - time.time()) < 5


@pytest.mark.parametrize('group, name', [('branches', 'dev'), ('tags', 'v1'), ('converts', 'parquet'),
                                         ('pullRequests', '7'), ('something new', 'x')])
def test_a_file_that_only_one_ref_of_any_kind_has_is_in_use(start, group, name):
    fake = start()
    fake.groups.setdefault(group, {})[name] = 'c2'
    fake.trees['c2'] = [big('deep/down/x.safetensors', 'old', 5000)]
    r = look(fake)
    assert not r.old and r.used == Amount(2, 6000)
    assert commit('c2') in r.refs.values() and len(r.refs) == 2


def test_a_pull_request_that_the_community_page_does_not_show(start):
    fake = start()
    fake.groups['pullRequests'], fake.pulls = {'7': 'c2', '8': 'c1'}, [8]
    fake.trees['c2'] = [big('x', 'old')]
    assert not look(fake).old


def test_trees_are_read_by_commit_and_each_one_once(start):
    fake = start()
    fake.groups |= {'tags': {'v1': 'c1', 'v2': 'c2'}, 'pullRequests': {'1': 'c2'}}
    fake.trees['c2'] = []
    r = look(fake)
    assert sorted(a for a in fake.asked if a.startswith('tree')) == ['tree/c1', 'tree/c2']
    assert len(r.refs) == 4 and names(r) == [sha('old')]


def test_every_page_of_a_tree_of_the_list_and_of_the_pull_requests(start):
    fake = start()
    fake.page = 10
    fake.trees['c1'] = [big(f'd/f{n:03}', f'used {n}') for n in range(95)]
    fake.lfs = [stored(f'used {n}') for n in range(95)] + [stored(f'gone {n}', size=n) for n in range(40)]
    fake.groups['pullRequests'] = {str(n): 'c1' for n in range(1, 121)}
    r = look(fake)
    assert r.used.files == 95 and r.trusted and [f.size for f in r.old] == list(range(39, -1, -1))
    assert fake.asked.count('tree/c1') == 10 and fake.asked.count('lfs-files') == 14
    assert fake.asked.count('discussions') == 3


def test_what_the_hub_calls_a_file_can_be_any_of_its_ids(start):
    """fileOid is the sha256 by the library's word. If it is something else one day, a file in use stays off the list as
    long as the row has its sha256 or its Xet hash."""
    fake = start()
    fake.lfs = [stored('x1', oid=sha('new'), xetHash=None), stored('x2', xetHash=sha('xet new'))]
    assert not look(fake).old
    fake.lfs = [stored('new', fileOid=sha('new').upper())]
    r = look(fake)
    assert not r.old and r.trusted


def test_a_content_that_is_listed_twice_counts_once_with_its_youngest_date(start):
    fake = start()
    fake.lfs = [stored('new'), stored('old', None, 5000, 90), stored('old', 'b', 5000, 80), stored('back', days=90),
                stored('back', days=1), stored('back', days=60)]
    r = look(fake)
    assert [(f.name, f.size) for f in r.old] == [('b', 5000)] and (r.at - r.old[0].pushed).days == 80
    assert r.young.files == 1 and r.total.files == 3
    fake.lfs[1]['size'] = 4999
    refused(fake, 'two sizes')


# ---------------------------------------------------------------- the age

def test_seven_days_by_the_clock_of_the_hub(start):
    fake = start()
    fake.lfs = [stored('new'), stored('old', days=6.99)]
    assert not look(fake).old
    fake.lfs = [stored('new'), stored('old', days=7.01)]
    assert names(look(fake)) == [sha('old')]
    fake.ahead = -86400  # this PC's clock is a day ahead: the file is 6 days old
    r = look(fake)
    assert not r.old and r.young.files == 1


@pytest.mark.parametrize('date', [None, '', 'yesterday', 17, '2026-01-01', '1970-01-01T00:00:00.000Z',
                                  '9999-01-01T00:00:00.000Z'])
def test_a_date_that_says_nothing_counts_as_young(start, date):
    fake = start()
    fake.lfs[1]['pushedAt'] = date
    r = look(fake)
    assert not r.old and r.young == Amount(1, 5000) and r.undated == (date != '9999-01-01T00:00:00.000Z')
    del fake.lfs[1]['pushedAt']
    assert not look(fake).old


def test_no_time_from_the_hub_no_report(start, monkeypatch):
    fake = start()
    monkeypatch.setattr(hub, '_read_clock', lambda response: None)
    hub.install_http_limits()
    try:
        refused(fake, 'what time it is')
    finally:
        monkeypatch.undo()
        hub.install_http_limits()


# ---------------------------------------------------------------- no report

@pytest.fixture
def no_wait(monkeypatch):
    """A failing request is tried again without the seconds in between."""
    monkeypatch.setattr(storage, 'RETRY_WAITS', (0.01, 0.01))


STEPS = ['info', 'discussions', 'refs', 'lfs-files', 'tree/c2']


@pytest.mark.parametrize('step', STEPS)
@pytest.mark.parametrize('how, says', [
    (401, 'token was rejected'), (403, r'refused it \(403\): no'), (404, 'Not found'), (500, 'Hub error 500'),
    (429, 'Rate limited'), ('cut', 'Network problem'), ((200, b'{"x": 1}'), 'does not know'),
    ((200, b'<html>'), 'does not know'), ((200, b'null'), 'does not know')])
def test_a_request_that_fails_ends_it(start, no_wait, step, how, says):
    fake = start()
    fake.groups['tags'] = {'v1': 'c2'}
    fake.trees['c2'] = [big('x', 'old')]
    fake.instead[step] = how
    if step == 'info' and isinstance(how, tuple):
        says = 'did not say which|does not know|could not be read'
    refused(fake, says)
    if how == 429:
        assert fake.asked.count(step) == 1  # not again and again


def test_a_later_page_that_fails_ends_it(start, no_wait):
    for what, rows in (('lfs-files', 'lfs'), ('tree/c1', '')):
        fake = start()
        fake.page = 2
        fake.trees['c1'] = [big(f'f{n}', f'used {n}') for n in range(5)]
        fake.lfs = [stored(f'used {n}') for n in range(5)]
        look(fake)
        for how in (500, 'cut', 404):
            fake.asked.clear()
            fake.instead[what] = lambda: how if fake.asked.count(what) > 1 else None
            refused(fake, 'could not be read')


@pytest.mark.parametrize('how', [500, 502, 503, 504, 'cut'])
def test_a_short_failure_is_tried_again(start, no_wait, how):
    fake = start()
    fake.instead['tree/c1'] = lambda: how if fake.asked.count('tree/c1') < 3 else None
    assert names(look(fake)) == [sha('old')]
    fake.asked.clear()
    fake.instead['tree/c1'] = how
    refused(fake, 'The files of refs/heads/main could not be read')
    assert fake.asked.count('tree/c1') == 3


def test_stop_ends_the_wait_after_a_failure(start, monkeypatch):
    """Whatever the Hub asks for: the library would sleep that long, and nothing could end it."""
    monkeypatch.setattr(storage, 'RETRY_WAITS', (20, 20))
    fake = start()
    fake.instead['tree/c1'] = 503, 'busy', {'Retry-After': '20'}
    stop = threading.Event()
    timer = threading.Timer(0.3, stop.set)
    timer.start()
    t = time.monotonic()
    with pytest.raises(Stopped):
        look(fake, stop=stop.is_set)
    timer.cancel()
    assert time.monotonic() - t < 5 and fake.asked.count('tree/c1') == 1


def test_a_long_retry_after_is_not_waited_for(start, no_wait):
    fake = start()
    fake.instead['refs'] = 503, 'busy', {'Retry-After': '20'}
    t = time.monotonic()
    refused(fake, 'Hub error 503: busy')
    assert time.monotonic() - t < 5 and fake.asked.count('refs') == 3


def test_a_failure_ends_the_wait_of_the_others(start, monkeypatch):
    monkeypatch.setattr(storage, 'RETRY_WAITS', (20, 20))
    fake = start()
    fake.groups['tags'] = {'v1': 'c2'}
    fake.trees['c2'] = []
    fake.instead['tree/c1'] = 503

    def later() -> int:
        until = time.monotonic() + 5
        while 'tree/c1' not in fake.asked and time.monotonic() < until:
            time.sleep(0.01)
        time.sleep(0.2)
        return 403
    fake.instead['tree/c2'] = later
    t = time.monotonic()
    refused(fake, 'The files of refs/tags/v1 could not be read. The Hub refused it')
    assert time.monotonic() - t < 10


def test_too_many_requests_says_how_far_it_got(start):
    fake = start()
    many(fake, 9)
    fake.instead['refs'] = 429
    with pytest.raises(NoReport) as e:
        look(fake)
    assert '(429). Wait a few minutes' in str(e.value) and 'more requests than the Hub allows' in str(e.value)
    fake.instead = {'tree': lambda: 429 if sum(a.startswith('tree') for a in fake.asked) > 5 else None}
    fake.asked.clear()
    refused(fake, r'\(429\) after the files of \d of 10 commits\. Wait a few minutes')
    fake.instead = {'info': lambda: 429 if fake.asked.count('info') > 1 else None}
    fake.asked.clear()
    refused(fake, r'\(429\) after the files of 10 of 10 commits')


def test_pages_that_go_round_in_a_circle(start):
    fake = start()
    usual = fake.more

    def more(handler, path, body):
        if path.endswith('lfs-files'):
            handler.answer(json.dumps(fake.lfs).encode(), headers={
                'Link': f'<{fake.url}{path}?cursor=1>; rel="next"'})
            return True
        return usual(handler, path, body)
    fake.more = more
    refused(fake, 'does not know')


def test_a_pull_request_without_a_ref(start):
    fake = start()
    fake.groups['pullRequests'], fake.pulls = {'1': 'c1'}, [1, 4, 6]
    fake.trees['refs/pr/6'] = [big('x', 'old')]  # it is there after all: is the list of refs not complete?
    refused(fake, 'Pull request 6 is missing from .* but it has files')


def test_a_pull_request_whose_ref_was_deleted_uses_nothing(start):
    """As in huggingface/documentation-images, where five merged ones have none: the Hub answers "Invalid rev id"."""
    fake = start()
    fake.groups['pullRequests'], fake.pulls = {'1': 'c1'}, [1, 4, 6]
    report = look(fake)
    assert report.gone == 2 and names(report) == [sha('old')] and report.trusted
    assert [a for a in fake.asked if 'refs/pr' in a] == ['tree/refs/pr/4', 'tree/refs/pr/6']


@pytest.mark.parametrize('answer', [(404, 'no'), (403, 'no'), 429, 500, 'cut', (
    404, 'Repository not found', {'X-Error-Code': 'RepoNotFound'})])
def test_only_the_clear_answer_says_that_a_pull_request_is_gone(start, no_wait, answer):
    fake = start()
    fake.pulls = [4]
    fake.instead['tree/refs/pr/4'] = answer
    refused(fake, 'The files of pull request 4 could not be read')


def test_refs_in_pages(start):
    """The Hub gives them all at once. If that changes, the files of the refs on page 2 must not look unused."""
    fake = start()
    usual = fake.more

    def more(handler, path, body):
        if path.endswith('/refs'):
            main = {'name': 'main', 'ref': 'refs/heads/main', 'targetCommit': commit('c1')}
            handler.answer(json.dumps({'branches': [main], 'tags': [], 'converts': [], 'pullRequests': []}).encode(),
                           headers={'Link': f'<{fake.url}{path}?cursor=1>; rel="next"'} if paged else None)
            return True
        return usual(handler, path, body)
    fake.more = more
    paged = False
    assert names(look(fake)) == [sha('old')]
    paged = True
    refused(fake, 'does not know')


def test_pull_requests_that_are_not_all_listed(start):
    fake = start()
    usual = fake.more

    def more(handler, path, body):
        if path.endswith('discussions'):
            handler.answer(json.dumps(answer(handler.path)).encode())
            return True
        return usual(handler, path, body)
    fake.more = more
    one = {'num': 1, 'isPullRequest': True}
    fake.groups['pullRequests'] = {'1': 'c1'}
    answer = lambda url: {'count': 3, 'start': 0, 'discussions': [one] if 'p=0' in url else []}  # noqa: E731
    refused(fake, 'broke off')
    answer = lambda url: {'count': 2, 'start': 0 if 'p=0' in url else 1, 'discussions': [one]}  # noqa: E731
    refused(fake, 'not complete')


def test_discussions_that_are_switched_off_are_no_failure(start):
    fake = start()
    fake.groups['pullRequests'] = {'3': 'c2'}  # (the real Hub still lists their refs)
    fake.trees['c2'] = [big('x', 'old')]
    fake.instead['discussions'] = 403, 'Discussions are disabled for this repo'
    assert not look(fake).old
    fake.instead['discussions'] = 404, 'Discussions are disabled for this repo'
    refused(fake, 'pull requests could not be read')
    for text in ('You may not see the discussions', 'Access to discussions is disabled for your account'):
        fake.instead['discussions'] = 403, text
        refused(fake, 'pull requests could not be read')


def test_discussions_that_are_switched_off_while_they_are_read(start):
    fake = start()
    fake.groups['pullRequests'] = {str(n): 'c1' for n in range(1, 61)}
    fake.instead['discussions'] = lambda: (403, 'Discussions are disabled for this repo') \
        if fake.asked.count('discussions') > 1 else None
    refused(fake, 'pull requests could not be read')


def test_a_refs_answer_without_one_of_its_lists_or_without_a_commit(start):
    for group in ('branches', 'tags', 'converts', 'pullRequests'):
        fake = start()
        del fake.groups[group]
        fake.pulls = []
        refused(fake, 'does not know')
    fake = start()
    fake.groups['branches'] = {}
    refused(fake, 'no branch')
    fake = start()
    fake.instead['refs'] = 200, json.dumps({
        'branches': [{'name': 'main', 'ref': 'refs/heads/main', 'targetCommit': 'ab'}],
        'tags': [], 'converts': [], 'pullRequests': []}).encode()
    refused(fake, 'no commit for refs/heads/main')


def test_a_ref_that_is_there_twice(start):
    fake = start()
    fake.instead['refs'] = 200, json.dumps({
        'branches': [{'name': 'main', 'ref': 'refs/heads/main', 'targetCommit': commit(c)} for c in ('c2', 'c1')],
        'tags': [], 'converts': [], 'pullRequests': []}).encode()
    fake.trees['c2'] = [big('x', 'old')]
    refused(fake, 'does not know')


def test_a_ref_that_is_there_twice_beside_a_new_group(start):
    fake = start()
    main = [{'name': 'main', 'ref': 'refs/heads/main', 'targetCommit': commit(c)} for c in ('c2', 'c1')]
    fake.instead['refs'] = 200, json.dumps({
        'branches': main, 'tags': [], 'converts': [], 'pullRequests': [],
        'new': [{'name': 'x', 'ref': 'refs/new/x', 'targetCommit': commit('c1')}]}).encode()
    refused(fake, 'does not know')


def test_a_repo_without_an_id_of_its_own(start):
    fake = start()
    fake.repos['model:u/r']['uid'] = None
    refused(fake, 'did not say which repo')


@pytest.mark.parametrize('row, says', [
    ({'type': 'file', 'path': 'x', 'oid': 'a', 'size': 9, 'xetHash': 'b' * 64}, 'no checksum for the large file "x"'),
    ({'type': 'file', 'path': 'x', 'oid': 'a', 'size': 11 * 1024 ** 2}, 'no checksum for the large file "x"'),
    ({**big('x', 'old'), 'lfs': {}}, 'no checksum for the large file "x"'),
    ({**big('x', 'old'), 'lfs': {'oid': 'b' * 40, 'size': 1}}, 'no checksum for the large file "x"'),
    ({**big('x', 'old'), 'lfs': {'oid': sha('old')}}, 'no size for "x"'),
    ({'type': 'file', 'path': 'x', 'oid': 'a'}, 'no size for "x"'),
    ({'type': 'unknown', 'path': 'x', 'oid': 'a'}, 'does not say what "x" is'),
    ({'path': 'x'}, 'does not know'), ('x', 'does not know')])
def test_a_file_in_a_tree_that_is_not_understood(start, row, says):
    fake = start()
    fake.trees['c1'].append(row)
    if not isinstance(row, dict):
        fake.trees['c1'] = [row]
    refused(fake, says)


@pytest.mark.parametrize('change, says', [
    ({'size': None}, 'no size'), ({'size': '5'}, 'no size'), ({'size': -1}, 'no size'), ({'size': True}, 'no size'),
    ({'fileOid': 'abc'}, 'no checksum'), ({'fileOid': None}, 'no checksum')])
def test_a_row_of_the_list_that_is_not_understood(start, change, says):
    fake = start()
    fake.lfs[1] |= change
    refused(fake, says)


def test_a_file_without_a_name(start):
    """Its name is optional on the Hub."""
    fake = start()
    del fake.lfs[1]['filename'], fake.lfs[1]['ref']
    assert look(fake).old[0].name == ''


# ---------------------------------------------------------------- the repo changes meanwhile

@pytest.mark.parametrize('change', [
    lambda f: f.groups['branches'].update(main='c2'), lambda f: f.groups['tags'].update(v1='c1'),
    lambda f: f.groups['pullRequests'].update({'9': 'c1'}), lambda f: f.groups['branches'].pop('dev'),
    lambda f: f.remake('model:u/r')])
def test_a_change_meanwhile_gives_no_report(start, change):
    fake = start()
    fake.groups['branches']['dev'] = 'c1'
    fake.trees['c2'] = []

    def now() -> None:
        if fake.asked.count('tree/c1') == 1:
            change(fake)
    fake.instead['tree/c1'] = now
    refused(fake, 'changed while it was looked at')


def test_a_rename_meanwhile_gives_no_report(start):
    fake = start()
    fake.instead['refs'] = lambda: fake.rename('model:u/r', 'model:u/new') if fake.asked.count('refs') == 2 else None
    refused(fake, 'changed while it was looked at')


def test_a_repo_that_was_renamed_before_is_reported_under_its_new_name(start):
    fake = start()
    fake.rename('model:u/r', 'model:u/new')
    fake.repo = 'model:u/new'
    r = storage.look('model', 'u/r', lambda: False, lambda *a: None)
    assert r.repo_id == 'u/new' and names(r) == [sha('old')]


# ---------------------------------------------------------------- the two lists

def test_a_file_in_use_that_the_list_lacks_makes_the_report_untrusted(start):
    fake = start()
    fake.lfs.pop(0)
    r = look(fake)
    assert r.missing == 1 and not r.trusted and names(r) == [sha('old')]
    fake.trees['c1'] = [small('README.md')]
    assert look(fake).trusted


# ---------------------------------------------------------------- how it runs

def test_only_reads_are_sent(start):
    fake = start()
    fake.groups['pullRequests'] = {'1': 'c1'}
    look(fake)
    assert {m for m, path in fake.requests} == {'GET'} and not fake.changes and not fake.commits
    assert fake.auth == {'Bearer hf_test'}


def test_only_purge_has_code_that_could_delete():
    """Since 1.26.0 old files can be deleted. The report itself still only reads, the page reaches the deletion through
    the questions of ui/purge.py alone, and the request is written in one place of the app."""
    def words(path) -> set[str]:
        return {n.attr if isinstance(n, ast.Attribute) else n.id for n in ast.walk(ast.parse(
            path.read_text(encoding='utf-8'))) if isinstance(n, (ast.Attribute, ast.Name))}
    page, dialogs = APP / 'ui' / 'storage_page.py', APP / 'ui' / 'purge.py'
    for path in (APP / 'storage.py', page, dialogs):
        text = path.read_text(encoding='utf-8')
        # ('delete' on the page: the button that opens the question.)
        harmless = {'is_deleted', 'on_delete', 'delete_when_hidden'} | ({'delete'} if path == page else set())
        assert not {w for w in words(path) if 'delete' in w} - harmless
        assert not words(path) & {'create_commit', 'only_this_repo', 'get_session'}
        assert 'permanently_delete' not in text and 'lfs-files/' not in text
    assert 'purge' not in words(APP / 'storage.py')
    assert 'purge_ui' in words(page) and not words(page) & {'_send', 'Order'}
    assert [p.name for p in APP.rglob('*.py') if 'lfs-files/' in p.read_text(encoding='utf-8')] == ['purge.py']
    assert 'import ui' not in (APP / 'storage.py').read_text(encoding='utf-8')
    assert 'nicegui' not in (APP / 'purge.py').read_text(encoding='utf-8')


def many(fake, n: int = 40) -> None:
    fake.groups['tags'] = {f'v{i}': f't{i}' for i in range(n)}
    fake.trees |= {f't{i}': [] for i in range(n)}


def test_it_counts_the_commits_and_asks_for_four_at_a_time(start):
    fake = start()
    many(fake)
    fake.wait = 0.01
    said = []
    look(fake, tell=lambda *a: said.append(a))
    assert 1 < fake.most <= storage.COMMITS_AT_ONCE
    assert ('Reading what is in use', 0, 41) in said and ('Reading what is in use', 41, 41) in said


def test_stop_ends_it_soon(start):
    fake = start()
    many(fake)
    fake.wait = 0.02
    stop = threading.Event()
    fake.instead['tree'] = lambda: stop.set() if sum(a.startswith('tree') for a in fake.asked) >= 6 else None
    with pytest.raises(Stopped):
        look(fake, stop=stop.is_set)
    assert sum(a.startswith('tree') for a in fake.asked) <= 6 + storage.COMMITS_AT_ONCE
    with pytest.raises(Stopped):
        look(fake, stop=lambda: True)


def test_stop_at_the_very_end(start):
    fake = start()
    stop = threading.Event()
    fake.instead['refs'] = lambda: stop.set() if fake.asked.count('refs') == 2 else None
    with pytest.raises(Stopped):
        look(fake, stop=stop.is_set)
    assert fake.asked.count('info') == 1


@pytest.mark.parametrize('how, says', [(429, 'Rate limited'), (403, 'refused')])
def test_the_first_failure_ends_the_others_and_is_the_reason(start, how, says):
    """Also when the commit before it is still being read: its long listing must not go on, nor the other commits."""
    fake = start()
    many(fake)
    fake.page = 1
    fake.trees['c1'] = [small(f'f{n}') for n in range(500)]
    fake.wait = 0.005
    fake.instead['tree/t1'] = how
    refused(fake, says)
    assert sum(a.startswith('tree') for a in fake.asked) < 30


def test_buckets_have_no_report():
    with pytest.raises(NoReport, match='no old versions'):
        storage.look('bucket', 'u/b', lambda: False, lambda *a: None)


# ---------------------------------------------------------------- small things

def test_who_gets_a_report():
    assert 'token' in storage.why_not('u', [])
    assert 'your own repos' in storage.why_not('other', ['u', 'org'])
    assert storage.why_not('Org', ['u', 'org']) == ''


@pytest.mark.parametrize('n, text', [(0, '0 B'), (999, '999 B'), (1000, '1 kB'), (548123560, '548 MB'),
                                     (999_999_999, '1 GB'), (11977009063, '12 GB'), (5626190610, '5.63 GB'),
                                     (2_345_000_000_000_000, '2,345 TB')])
def test_sizes_as_the_hub_writes_them(n, text):
    assert storage.hub_size(n) == text
