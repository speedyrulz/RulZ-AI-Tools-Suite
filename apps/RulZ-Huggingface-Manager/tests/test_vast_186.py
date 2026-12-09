"""HF Manager 1.8.6: follow-ups from the 1.8.3 live test.

1. The Send dialog reads the instance afresh (free space, running transfers), not the minute-old cache.
2. The transfer cards move on with the status a running Follow receives (every 2 s), between their own 5 s refreshes.
3. After a Retry, "replaced" counts the whole transfer, not only the retry run.
4. A moved instance whose new address does not answer yet: a plain ``InstanceMoved`` error, not the changed host key
   of the old address (which may be another rental's now), and nothing saved.

No network, no ssh: the fakes of test_vast_183.py / test_vast_184.py."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rulz_hf_manager import hub, remote_agent, vast  # noqa: E402
from rulz_hf_manager.ui import vast_page  # noqa: E402
from test_vast_184 import (  # noqa: E402,F401  (fixtures are used by name)
    DIRECT, DIRECT_R, HOST_KEY_CHANGED, MOVED, MOVED_R, OTHER, PROXY_R, SENTENCE, _card_icons, _card_shows, _page,
    addr, fresh_settings, instance, ssh)

FORGET = "Forget this host's key"


# ---------------------------------------------------------------- 1. the Send dialog's instance line

def test_the_send_dialog_reads_the_instance_afresh(monkeypatch):
    page = _page(monkeypatch)
    monkeypatch.setattr(vast, 'list_source_files', lambda s: [])
    monkeypatch.setattr(vast, 'hf_token', lambda: '')
    now_info = {'gpus': ['RTX'], 'workspace': {'free': 7 * 2 ** 30, 'total': 9 * 2 ** 30}, 'running': 2}
    seen_while_reading = []

    def hook(cmd, conn, args):
        if cmd == 'info' and page.find(page.ui.dialog):
            seen_while_reading.extend(t for t in page.texts() if t.startswith('Checking the instance'))
            return now_info
        return None

    async def main():
        vast.save_attached(DIRECT)
        await page.open('/t-send-fresh-186')
        # What Attach / Test cached a moment ago: no transfer running, little space.
        vast_page._info.update(conn=vast_page._info_key(DIRECT), at=time.time(),
                               info={'gpus': ['RTX'], 'workspace': {'free': 1, 'total': 2}, 'running': 0})
        page.hook = hook

        async def dialog():
            with page.client:
                await vast_page.send_dialog([vast.Source('model', 'u/m')])

        task = asyncio.create_task(dialog())
        await asyncio.sleep(0.05)
        await page.settle()
        line = [t for t in page.texts() if 'transfer(s) running' in t]
        assert line == [f'RTX | {hub.human_size(7 * 2 ** 30)} free | 2 transfer(s) running'], page.texts()
        assert seen_while_reading == ['Checking the instance...']
        task.cancel()  # the test client has no browser to close the dialog
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())


# ---------------------------------------------------------------- 2. the cards move on with a running Follow

RUNNING = {'id': 't1', 'title': 'u/r', 'state': 'running', 'files_done': 1, 'files_total': 4, 'bytes_total': 100,
           'bytes_done': 10, 'partial': 0, 'dest': '/w', 'spawned': 1000.0}


def test_follow_keeps_its_newest_status_while_it_runs(monkeypatch):
    statuses = [{**RUNNING, 'bytes_done': 20}, {**RUNNING, 'bytes_done': 60}, {**RUNNING, 'state': 'done'}]
    seen = []

    def stream(self, cmd, **args):
        for st in statuses:
            yield st
            seen.append(vast.watched_status(DIRECT, 't1'))

    monkeypatch.setattr(vast.Remote, 'stream', stream)
    assert vast.follow('t1', None, DIRECT)['state'] == 'done'
    assert [s['bytes_done'] for s in seen[:2]] == [20, 60]
    assert vast.watched_status(DIRECT, 't1') is None  # dropped when the follow ended
    assert vast.watched_status(OTHER, 't1') is None


def test_with_live_moves_progress_forward_only(monkeypatch):
    monkeypatch.setattr(vast, '_watched', {vast._watch_key(DIRECT, 't1'): {**RUNNING, 'bytes_done': 60, 'partial': 5,
                                                                         'files_done': 2, 'speed': 9e6}})
    st = vast_page.with_live([RUNNING], DIRECT)[0]
    assert (st['bytes_done'], st['partial'], st['files_done'], st['speed']) == (60, 5, 2, 9e6)
    assert vast_page.with_live([RUNNING], OTHER)[0] is RUNNING  # another instance's follow
    newer = {**RUNNING, 'bytes_done': 80, 'files_done': 3}  # the list's own answer is newer: never backwards
    assert vast_page.with_live([newer], DIRECT)[0] is newer
    done = {**RUNNING, 'state': 'done', 'bytes_done': 100}  # another state: the list's answer stands
    assert vast_page.with_live([done], DIRECT)[0] is done


def test_two_manual_connections_on_one_host_do_not_share_a_live_status(monkeypatch):
    a = vast.Conn(host='ssh4.vast.ai', port=40001)
    b = vast.Conn(host='ssh4.vast.ai', port=40002)
    assert a.key == b.key  # host only: why the live status is keyed by the full address
    seen = []

    def stream(self, cmd, **args):
        yield {**RUNNING, 'bytes_done': 60}
        seen.append((vast.watched_status(a, 't1'), vast.watched_status(b, 't1'),
                     vast.watched_status(vast.Conn(host='SSH4.vast.ai', port=40001, user='other'), 't1')))
        yield {**RUNNING, 'state': 'done'}

    monkeypatch.setattr(vast.Remote, 'stream', stream)
    vast.follow('t1', None, a)
    assert seen[0][0]['bytes_done'] == 60 and seen[0][1:] == (None, None)
    assert vast_page.with_live([RUNNING], b)[0] is RUNNING


def test_with_live_never_mixes_runs(monkeypatch):
    """The follow holds the first run's status; the transfer failed and was retried meanwhile, and the list shows the
    retry running with smaller counts: the first run's numbers are not laid over it."""
    first = {**RUNNING, 'bytes_done': 90, 'files_done': 3}
    monkeypatch.setattr(vast, '_watched', {vast._watch_key(DIRECT, 't1'): first})
    retry = {**RUNNING, 'spawned': 2000.0, 'bytes_done': 5, 'files_done': 0}
    assert vast_page.with_live([retry], DIRECT)[0] is retry
    no_marker = {k: v for k, v in RUNNING.items() if k != 'spawned'}  # an older helper's status: no overlay
    assert vast_page.with_live([no_marker], DIRECT)[0] is no_marker
    vast._watched[vast._watch_key(DIRECT, 't1')] = {k: v for k, v in first.items() if k != 'spawned'}
    assert vast_page.with_live([RUNNING], DIRECT)[0] is RUNNING


def test_follow_drops_its_live_status_before_it_waits_to_reconnect(monkeypatch):
    runs = iter([[{**RUNNING, 'bytes_done': 90}], [{**RUNNING, 'state': 'done'}]])
    during_wait = []

    def stream(self, cmd, **args):
        yield from next(runs)
        raise vast.VastError('connection lost')

    def sleep(s):
        during_wait.append(vast.watched_status(DIRECT, 't1'))

    monkeypatch.setattr(vast.Remote, 'stream', stream)
    monkeypatch.setattr(vast.time, 'sleep', sleep)
    monkeypatch.setattr(vast, 'reconnect', lambda c, **kw: None)
    assert vast.follow('t1', None, DIRECT)['state'] == 'done'
    assert during_wait == [None]
    assert vast._watched == {}


def test_the_card_moves_on_between_refreshes(monkeypatch):
    page = _page(monkeypatch)
    page.jobs = [RUNNING]

    async def main():
        vast.save_attached(DIRECT)
        await page.open('/t-live-card-186')
        bar = page.find(page.ui.linear_progress)[0]
        assert bar.value == pytest.approx(0.1)
        monkeypatch.setitem(vast._watched, vast._watch_key(DIRECT, 't1'), {**RUNNING, 'bytes_done': 60,
                                                                             'files_done': 2})
        calls = len(page.calls)
        await page.tick('show_live')
        assert bar.value == pytest.approx(0.6)
        assert any(t.startswith('2/4 files') for t in page.texts())
        assert len(page.calls) == calls  # no ssh call for it

    asyncio.run(main())


# ---------------------------------------------------------------- 3. "replaced" over the whole transfer

def _item(name: str, data: bytes) -> dict:
    return {'kind': 'model', 'repo': 'a/m', 'rev': None, 'path': name, 'size': len(data), 'dest': name,
            'sha256': hashlib.sha256(data).hexdigest(), 'blob_id': None}


class FakeHub:
    def hf_hub_download(self, repo, path, repo_type=None, revision=None, local_dir=None, cache_dir=None):
        target = Path(local_dir, *path.split('/'))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'NEW!')
        return str(target)


def _job(tmp_path, monkeypatch, items) -> Path:
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path / 'jobs'))
    monkeypatch.setattr(remote_agent, 'spawn', lambda *a: 999999)
    folder = tmp_path / 'jobs' / 'j1'
    folder.mkdir(parents=True)
    (folder / 'job.json').write_text(json.dumps({'id': 'j1', 'dest': str(tmp_path / 'dest'), 'mode': 'keep',
                                                 'items': items}))
    for it in items:
        (tmp_path / 'dest').mkdir(exist_ok=True)
        (tmp_path / 'dest' / it['dest']).write_bytes(b'OLD!')  # same size, other content: replaced
    return folder


def test_replaced_adds_up_over_a_retry(tmp_path, monkeypatch):
    a, b = _item('a.bin', b'NEW!'), _item('b.bin', b'NEW!')
    folder = _job(tmp_path, monkeypatch, [a, b])
    hf = FakeHub()
    first = remote_agent.Runner(str(folder))
    first.fetch(hf, None, a)  # replaced; b fails in this run
    first.final_write(state='error', finished=time.time(), error='1 of 2 file(s) failed.')
    assert json.loads((folder / 'status.json').read_text())['replaced'] == 1

    remote_agent.cmd_retry({'id': 'j1', 'token': '', 'source': ''})
    second = remote_agent.Runner(str(folder))
    assert json.loads((folder / 'status.json').read_text())['replaced'] == 1  # its first status keeps it
    second.fetch(hf, None, a)  # a is there now: already there, not replaced again
    second.fetch(hf, None, b)  # replaced in this run
    second.final_write(state='done', finished=time.time())
    st = json.loads((folder / 'status.json').read_text())
    assert (st['replaced'], st['skipped']) == (2, 1)


@pytest.mark.parametrize('old', [{}, {'replaced': None}, {'replaced': 'x'}, {'replaced': -3},
                                 {'replaced': float('inf')}, {'replaced': float('-inf')}, {'replaced': float('nan')},
                                 {'replaced': [1]}, {'replaced': {}}])
def test_a_status_without_a_usable_replaced_starts_at_0(tmp_path, monkeypatch, old):
    folder = _job(tmp_path, monkeypatch, [])
    (folder / 'status.json').write_text(json.dumps({'id': 'j1', 'state': 'queued', **old}))
    assert remote_agent.Runner(str(folder)).replaced == 0


# ---------------------------------------------------------------- 4. moved, and the new address is silent

@pytest.fixture
def moved_silent(monkeypatch, ssh):
    """DIRECT answers with a changed key (another rental's now); vast.ai lists the instance at MOVED (direct) and the
    proxy, and neither answers yet. ``where.answer`` swaps the list."""
    class Where:
        answer = [instance(MOVED_R, PROXY_R)]

    monkeypatch.setattr(vast, 'list_instances', lambda: Where.answer)
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(MOVED): 'timeout', addr(PROXY_R): 'refused'})
    return Where


def test_moved_and_silent_is_a_plain_error_and_nothing_is_saved(moved_silent):
    vast.save_attached(DIRECT)
    with pytest.raises(vast.VastError) as caught:
        vast.Remote(DIRECT).call('info')
    e = caught.value
    assert isinstance(e, vast.InstanceMoved) and not isinstance(e, vast.HostKeyChanged)
    text = str(e)
    assert '1.1.1.9:40009' in text and 'does not answer yet' in text and '1.1.1.1:40001' in text
    assert 'Test again' in text and SENTENCE not in text and 'Forget' not in text
    assert vast.attached() == DIRECT
    assert vast_page.error_text(e, DIRECT) == text  # not treated as a host-key error


def test_a_plain_failure_with_nothing_answering_is_unchanged(monkeypatch, ssh):
    monkeypatch.setattr(vast, 'list_instances', lambda: [instance(MOVED_R)])
    ssh.answers.update({addr(DIRECT): 'refused', addr(MOVED): 'timeout'})
    with pytest.raises(vast.VastError) as caught:
        vast.Remote(DIRECT).call('info')
    assert not isinstance(caught.value, vast.InstanceMoved) and 'Could not connect' in str(caught.value)


def test_follow_leaves_at_once(moved_silent, monkeypatch):
    streams = []

    def stream(self, cmd, **args):
        streams.append(self.conn)
        raise vast.ssh_failure(HOST_KEY_CHANGED, self.conn)
        yield  # a generator, like the real one

    monkeypatch.setattr(vast.Remote, 'stream', stream)
    monkeypatch.setattr(vast.time, 'sleep', lambda s: pytest.fail('follow waited to retry'))
    with pytest.raises(vast.InstanceMoved):
        vast.follow('t1', None, DIRECT)
    assert streams == [DIRECT]


def test_the_card_shows_it_without_forget_and_a_later_test_moves(monkeypatch, ssh):
    real_remote = vast.Remote
    page = _page(monkeypatch)
    monkeypatch.setattr(vast, 'Remote', real_remote)
    where = {'routes': [DIRECT_R, PROXY_R]}  # at first not moved: its own key changed, Forget is offered
    monkeypatch.setattr(vast, 'list_instances', lambda: [instance(*where['routes'])])
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(MOVED): 'timeout', addr(PROXY_R): 'refused'})

    async def main():
        vast.save_attached(DIRECT)
        await page.open('/t-moved-silent-186')
        assert page.button(FORGET)
        where['routes'] = [MOVED_R, PROXY_R]  # restarted: moved, the new address silent yet
        before = len(ssh.calls)
        # The transfer list's refresh (the instance list has one too: it calls no ssh).
        for refresh in page.find(page.ui.button, lambda b: b.props.get('icon') == 'refresh'):
            await page.press(refresh)
        assert ('helper', '1.1.1.1', 40001) in ssh.calls[before:]  # the jobs call went to the attached address
        assert not page.button(FORGET)
        assert _card_shows(page, 'root@1.1.1.1:40001') and _card_icons(page) == ['error']
        assert any('does not answer yet' in t for t in page.texts())
        await page.press(page.button('Test'))
        assert not page.button(FORGET) and vast.attached() == DIRECT
        assert any('does not answer yet' in t for t in page.texts())

        ssh.answers[addr(MOVED)] = 'ok'  # the new address answers now
        await page.press(page.button('Test'))
        assert vast.attached() == MOVED
        assert _card_shows(page, 'root@1.1.1.9:40009') and _card_icons(page) == ['check_circle']

    asyncio.run(main())
