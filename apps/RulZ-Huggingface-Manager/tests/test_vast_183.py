"""HF Manager 1.8.3, the app side: which instance gets the files and the token, checksums in the plan, host keys,
key refusals, bucket links, filters, and two 1.8.2 leftovers (time-out text, Xet download label).

No network, no instance, no token: the Hub and the instance are faked."""

from __future__ import annotations

import asyncio
import inspect
import io
import posixpath
import subprocess
import sys
import threading
import types
from pathlib import Path

import httpx2
import pytest
from huggingface_hub.hf_api import RepoFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulz_hf_manager import config, hub, remote_agent, vast  # noqa: E402
from rulz_hf_manager.platform_utils import config_dir  # noqa: E402
from rulz_hf_manager.ui import vast_page  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')


A = vast.Conn(host='1.1.1.1', port=40001, route='direct', instance_id=111, label='Instance 111 - A')
A_MOVED = vast.Conn(host='1.1.1.9', port=40009, route='direct', instance_id=111, label='Instance 111 - A')
B = vast.Conn(host='2.2.2.2', port=40002, route='direct', instance_id=222, label='Instance 222 - B')
PLAN = vast.Plan([vast.PlanItem('model', 'u/r', None, 'f.bin', 1, 'f.bin')])


@pytest.fixture
def remote_calls(monkeypatch):
    """vast.Remote replaced by a fake that records (command, the Conn it was made for, arguments)."""
    calls: list = []

    class FakeRemote:
        def __init__(self, conn):
            self.conn = conn

        def call(self, cmd, timeout=90, **args):
            calls.append((cmd, self.conn, args))
            return {'id': 'job1', 'state': 'queued'}

    monkeypatch.setattr(vast, 'Remote', FakeRemote)
    monkeypatch.setattr(vast, 'runner_source', lambda: 'runner-src')
    monkeypatch.setattr(hub, 'configured_token', lambda: 'hf_test_token')
    return calls


# ---------------------------------------------------------------- one rule for the instance (B3, B4, B14)

def test_same_instance_by_id_or_by_address():
    assert vast.same_instance(A, A_MOVED)  # a restart moved it: same id, new address
    assert not vast.same_instance(A, B)
    # Two rentals behind vast's proxy: same host and port over time, different instances.
    p1 = vast.Conn(host='ssh4.vast.ai', port=12345, route='proxy', instance_id=1)
    p2 = vast.Conn(host='ssh4.vast.ai', port=12345, route='proxy', instance_id=2)
    assert not vast.same_instance(p1, p2)
    # Manual attaches (no id): host, port and user decide.
    m1 = vast.Conn(host='ssh4.vast.ai', port=12345)
    assert vast.same_instance(m1, vast.Conn(host='ssh4.vast.ai', port=12345, route='manual'))
    m2 = vast.Conn(host='ssh4.vast.ai', port=23456)
    assert m1.key == m2.key  # what Conn.key names (the known-hosts file) is shared...
    assert not vast.same_instance(m1, m2)  # ...but they are two machines
    assert not vast.same_instance(m1, vast.Conn(host='ssh4.vast.ai', port=12345, user='ubuntu'))
    assert not vast.same_instance(A, None) and not vast.same_instance(None, A)


def test_start_goes_to_the_captured_instance(remote_calls):
    vast.save_attached(A)
    st = vast.start_transfer(PLAN, '/workspace', 'keep', 't', A, True)
    assert st['id'] == 'job1'
    cmd, conn, args = remote_calls[0]
    assert cmd == 'start' and conn == A
    assert args['token'] == 'hf_test_token' and args['source'] == 'runner-src'


def test_start_refuses_when_another_instance_was_attached_meanwhile(remote_calls):
    # The audit's repro of B3: the dialog captured A, another tab attached B before Send.
    vast.save_attached(A)
    captured = vast.attached()
    vast.save_attached(B)
    with pytest.raises(vast.VastError) as e:
        vast.start_transfer(PLAN, '/workspace', 'keep', 't', captured, True)
    assert str(e.value) == ('The attached instance changed to Instance 222 - B while this was open: nothing was sent. '
                            'Open Send again.')
    assert remote_calls == []


def test_start_refuses_when_detached_meanwhile(remote_calls):
    with pytest.raises(vast.VastError, match='detached while this was open: nothing was sent'):
        vast.start_transfer(PLAN, '/workspace', 'keep', 't', A, True)
    assert remote_calls == []


def test_start_accepts_the_same_instance_at_a_new_address(remote_calls):
    vast.save_attached(A_MOVED)  # a reconnect saved the instance's new port while the dialog was open
    vast.start_transfer(PLAN, '/workspace', 'keep', 't', A, True)
    assert remote_calls[0][1] == A  # through the dialog's own Conn: Remote reconnects by id if it must


@pytest.mark.parametrize('act, cmd, word', [
    (lambda c: vast.retry_transfer('j1', c, True), 'retry', 'retried'),
    (lambda c: vast.cancel_transfer('j1', c), 'cancel', 'cancelled'),
    (lambda c: vast.forget_transfer('j1', c), 'forget', 'removed'),
])
def test_card_actions_use_the_conn_the_list_was_loaded_for(remote_calls, act, cmd, word):
    vast.save_attached(A)
    act(A)
    assert remote_calls[-1][0] == cmd and remote_calls[-1][1] == A and remote_calls[-1][2]['id'] == 'j1'
    vast.save_attached(B)
    with pytest.raises(vast.VastError, match=f'changed to Instance 222 - B while this was open: nothing was {word}'):
        act(A)
    assert len(remote_calls) == 1


def _fake_ssh(monkeypatch, answers: list[tuple[int, bytes]]):
    """Remote._run answering from a list (exit code, stderr); the last answer repeats."""
    runs: list = []

    def run(self, payload, timeout=90):
        code, err = answers[min(len(runs), len(answers) - 1)]
        runs.append(self.conn)
        return subprocess.CompletedProcess([], code, b'{"state": "running"}\n' if code == 0 else b'', err)

    monkeypatch.setattr(vast.Remote, '_run', run)
    return runs


def _moved_instance(monkeypatch):
    inst = vast.Instance(id=111, status='running', label='Instance 111 - A',
                         routes=[{'route': 'direct', 'host': '1.1.1.9', 'port': 40009}])
    monkeypatch.setattr(vast, 'list_instances', lambda: [inst])
    monkeypatch.setattr(vast, 'reachable', lambda c: True)


def test_reconnect_does_not_attach_an_instance_followed_in_the_background(monkeypatch):
    # The audit's repro of B4: following A while B is attached; A moved, the reconnect must not attach A.
    vast.save_attached(B)
    _moved_instance(monkeypatch)
    runs = _fake_ssh(monkeypatch, [(255, b'ssh: connect to host 1.1.1.1 port 40001: Connection refused'), (0, b'')])
    rem = vast.Remote(A)
    assert rem.call('status', id='x') == {'state': 'running'}
    assert runs[-1].host == '1.1.1.9' and rem.conn.host == '1.1.1.9'
    assert vast.attached() == B


def test_reconnect_saves_the_new_address_of_the_attached_instance(monkeypatch):
    vast.save_attached(A)
    _moved_instance(monkeypatch)
    _fake_ssh(monkeypatch, [(255, b'Connection refused'), (0, b'')])
    vast.Remote(A).call('status', id='x')
    now = vast.attached()
    assert (now.host, now.port, now.instance_id) == ('1.1.1.9', 40009, 111)


def test_send_dialog_helpers_use_the_captured_conn(remote_calls):
    vast.save_attached(B)
    asyncio.run(vast_page.instance_info(A))
    assert remote_calls[-1][0] == 'info' and remote_calls[-1][1] == A


# ---------------------------------------------------------------- B16: the transfer list after Send

def test_send_removes_only_what_was_sent(monkeypatch):
    a, b = vast.Source('model', 'u/a'), vast.Source('model', 'u/b')
    monkeypatch.setattr(vast_page, 'BASKET', [a, b])
    sent = list(vast_page.BASKET)  # what the dialog was opened with
    c = vast.Source('model', 'u/c')
    vast_page.BASKET.append(c)  # added in another tab while the dialog was open
    vast_page.BASKET.remove(b)
    b_again = vast.Source('model', 'u/b')
    vast_page.BASKET.append(b_again)  # removed and added again: a new item, not the one sent
    vast_page.remove_sent(sent)
    assert vast_page.BASKET == [c, b_again] and vast_page.BASKET[1] is b_again


# ---------------------------------------------------------------- B7: the token only for private or gated repos

SUMMARIES = {('model', 'u/pub'): {'private': False, 'gated': False},
             ('model', 'u/priv'): {'private': True, 'gated': False},
             ('model', 'u/gated'): {'private': False, 'gated': 'manual'},
             ('space', 'u/space'): {'private': False, 'gated': None},
             ('bucket', 'u/bucket'): {'private': False},
             ('bucket', 'u/secret'): {'private': True}}


@pytest.fixture
def summaries(monkeypatch):
    looked: list = []

    def repo_summary(kind, repo_id):
        looked.append((kind, repo_id))
        if (kind, repo_id) not in SUMMARIES:
            raise httpx2.ConnectError('no route')
        return SUMMARIES[(kind, repo_id)]

    monkeypatch.setattr(hub, 'repo_summary', repo_summary)
    return looked


def _src(kind, repo_id, *paths):
    return vast.Source(kind, repo_id, None, list(paths))


def test_token_needed(summaries):
    assert vast.token_check([_src('model', 'u/pub'), _src('space', 'u/space'), _src('bucket', 'u/bucket')])[0] is False
    assert vast.token_check([_src('model', 'u/pub'), _src('model', 'u/priv')])[0] is True
    assert vast.token_check([_src('model', 'u/gated')])[0] is True
    assert vast.token_check([_src('bucket', 'u/secret', 'a.bin')])[0] is True
    assert vast.token_check([_src('model', 'u/pub'), _src('dataset', 'u/broken')])[0] is None
    assert vast.token_check([_src('model', 'u/pub'), _src('dataset', 'u/broken')]) == (None, 'u/broken')
    assert vast.token_check([_src('dataset', 'u/broken'), _src('model', 'u/priv')])[0] is True  # goes anyway
    summaries.clear()
    vast.token_check([_src('model', 'u/pub', 'a'), _src('model', 'u/pub', 'b'), _src('model', 'u/pub')])
    assert summaries == [('model', 'u/pub')]  # one lookup per repo


def test_token_note_texts():
    assert vast.token_note(True) == 'Your Hugging Face token is sent: a private or gated repo is in the list.'
    assert vast.token_note(False) == 'No token is sent: every repo is public.'
    assert vast.token_note(None, 'u/broken') == ('No token is sent: could not check whether u/broken is private. '
                                                 'If the transfer fails, use Retry with token.')
    assert vast.token_note(True, have_token=False).startswith('No token is sent: no Hugging Face token is configured')


def test_payload_token_is_empty_when_not_sent(remote_calls, monkeypatch):
    vast.save_attached(A)
    vast.start_transfer(PLAN, '/workspace', 'keep', 't', A, False)
    assert remote_calls[-1][2]['token'] == ''
    vast.start_transfer(PLAN, '/workspace', 'keep', 't', A, True)
    assert remote_calls[-1][2]['token'] == 'hf_test_token'
    vast.retry_transfer('j1', A, False)
    assert remote_calls[-1][2]['token'] == ''
    vast.retry_transfer('j1', A, True)
    assert remote_calls[-1][2]['token'] == 'hf_test_token'


def test_retry_sends_the_token_as_the_start_did():
    assert vast.token_was_sent({'token_sent': True}) is True
    assert vast.token_was_sent({'token_sent': False}) is False
    assert vast.token_was_sent({}) is True  # a job from before 1.8.3: it was started with the token
    assert vast.token_was_sent({'token_sent': None}) is True
    assert vast.offers_token_retry({'state': 'error', 'token_sent': False})
    assert not vast.offers_token_retry({'state': 'stopped', 'token_sent': False})  # a restart, not a missing token
    assert not vast.offers_token_retry({'state': 'error', 'token_sent': True})
    assert not vast.offers_token_retry({'state': 'error'})
    assert not vast.offers_token_retry({'state': 'error', 'token_sent': None})
    assert not vast.offers_token_retry({'state': 'done', 'token_sent': False})
    assert not vast.offers_token_retry({'state': 'running', 'token_sent': False})


def _card_buttons(st: dict, retried: list) -> dict:
    from nicegui import Client, ui
    with Client(ui.page(f'/t-card-{len(retried)}-{st["state"]}-{st.get("token_sent")}')):
        cards = vast_page.TransferCards(ui.column(), lambda *a: None, lambda s: None,
                                        lambda s, with_token=None: retried.append((s['id'], with_token)),
                                        lambda s: None)
        cards.show([st])
        return {b.text: b for b in cards.box.descendants() if isinstance(b, ui.button) and b.text}


def test_card_offers_retry_with_token_only_after_a_tokenless_start():
    base = {'id': 't1', 'title': 'u/r', 'files_done': 0, 'files_total': 3, 'dest': '/workspace'}
    retried: list = []
    buttons = _card_buttons({**base, 'state': 'error', 'token_sent': False}, retried)
    assert 'Retry' in buttons and 'Retry with token' in buttons
    for listener in buttons['Retry with token']._event_listeners.values():
        listener.handler(None)
    assert retried == [('t1', True)]
    assert 'Retry with token' not in _card_buttons({**base, 'state': 'error', 'token_sent': True}, retried)
    assert 'Retry with token' not in _card_buttons({**base, 'state': 'stopped'}, retried)
    assert vast_page.transfer_shape({**base, 'state': 'error', 'token_sent': False}) != \
        vast_page.transfer_shape({**base, 'state': 'error', 'token_sent': True})


# ---------------------------------------------------------------- B6: checksums from the Hub into the job items

def _repo_file(path, size, oid, sha256=None, xet=None):
    kw = {'path': path, 'size': size, 'oid': oid}
    if sha256:
        kw['lfs'] = {'size': size, 'oid': sha256, 'pointerSize': 134}
    if xet:
        kw['xetHash'] = xet
    return RepoFile(**kw)


class FakeTreeApi:
    def __init__(self, files):
        self.files = files

    def list_repo_tree(self, repo_id, path_in_repo=None, recursive=False, **kw):
        prefix = path_in_repo + '/' if path_in_repo else ''
        return iter([f for f in self.files if f.path.startswith(prefix)])

    def get_paths_info(self, repo_id, paths, **kw):
        return [f for f in self.files if f.path in paths]

    def get_bucket_paths_info(self, bucket_id, paths, **kw):
        return [types.SimpleNamespace(type='file', path=p, size=7, xet_hash='h' * 64, mtime=None, uploaded_at=None)
                for p in paths]


FILES = [_repo_file('config.json', 20, 'c' * 40),
         _repo_file('model.safetensors', 1000, 'e' * 40, sha256='d' * 64, xet='x' * 64),
         _repo_file('odd.bin', 5, 'f' * 40, xet='y' * 64)]  # a Xet hash but no LFS info: its blob id is not trusted


def test_entries_carry_checksums():
    fs = hub.RepoFS('model', 'u/r')
    e = fs._entry(FILES[0])
    assert (e.sha256, e.blob_id) == (None, 'c' * 40)
    e = fs._entry(FILES[1])
    assert (e.sha256, e.blob_id) == ('d' * 64, None)  # an LFS file's blob id is its pointer's, not the content's
    e = fs._entry(FILES[2])
    assert (e.sha256, e.blob_id) == (None, None)
    b = hub.BucketFS('bucket', 'u/b')._entry(types.SimpleNamespace(type='file', path='a', size=1, xet_hash='h',
                                                                   mtime=None, uploaded_at=None))
    assert (b.sha256, b.blob_id) == (None, None)


def test_checksums_flow_from_the_hub_into_the_job_items(monkeypatch, remote_calls):
    monkeypatch.setattr(hub, 'api', lambda: FakeTreeApi(FILES))
    whole = vast.list_source_files(vast.Source('model', 'u/r'))
    assert whole == [('config.json', 20, 'config.json', {'sha256': None, 'blob_id': 'c' * 40}),
                     ('model.safetensors', 1000, 'model.safetensors', {'sha256': 'd' * 64, 'blob_id': None}),
                     ('odd.bin', 5, 'odd.bin', {'sha256': None, 'blob_id': None})]
    pasted = vast.list_source_files(vast.Source('model', 'u/r', None, ['model.safetensors']))  # via paths-info
    assert pasted == [('model.safetensors', 1000, 'model.safetensors', {'sha256': 'd' * 64, 'blob_id': None})]
    bucket = vast.list_source_files(vast.Source('bucket', 'u/b', None, ['a/w.bin']))
    assert bucket == [('a/w.bin', 7, 'w.bin', {'sha256': None, 'blob_id': None})]
    plan = vast.build_plan([vast.Source('model', 'u/r')], 'keep', listed={0: whole})
    assert (plan.items[1].sha256, plan.items[1].blob_id) == ('d' * 64, None)
    vast.save_attached(A)
    vast.start_transfer(plan, '/workspace', 'keep', 't', A, False)
    items = remote_calls[-1][2]['job']['items']
    assert (items[0]['sha256'], items[0]['blob_id']) == (None, 'c' * 40)
    assert (items[1]['sha256'], items[1]['blob_id']) == ('d' * 64, None)
    assert (items[2]['sha256'], items[2]['blob_id']) == (None, None)


def test_plan_still_takes_three_tuples():
    plan = vast.build_plan([vast.Source('model', 'u/r')], 'keep', listed={0: [('a.bin', 3, 'a.bin')]})
    assert (plan.items[0].sha256, plan.items[0].blob_id) == (None, None)


@pytest.mark.parametrize('st, tail', [
    ({'skipped': 4, 'skipped_by_size': 1, 'replaced': 2},
     ' (4 already there, 1 of them checked by size only; 2 replaced)'),
    ({'skipped': 4}, ' (4 already there)'),
    ({'skipped': 4, 'skipped_by_size': 4}, ' (4 already there, checked by size only)'),
    ({'replaced': 2}, ' (2 replaced)'),
    ({}, ''),
])
def test_describe_outcome_counts_skipped_and_replaced(st, tail):
    done = {'state': 'done', 'files_done': 12, 'files_total': 12, 'bytes_total': int(3.1 * 1024 ** 3),
            'dest': '/workspace', **st}
    assert vast.describe_outcome(done) == '12 file(s), 3.1 GB on the instance in /workspace' + tail


def test_card_line_shows_replaced():
    line = vast_page.transfer_line({'state': 'done', 'files_done': 3, 'files_total': 3, 'skipped': 1, 'replaced': 1,
                                    'dest': '/w'})
    assert '1 already there' in line and '1 replaced' in line


# ---------------------------------------------------------------- B10: a changed host key

HOST_KEY_CHANGED = (b'@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\r\n'
                    b'@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @\r\n'
                    b'Host key for [1.1.1.1]:40001 has changed and you have requested strict checking.\r\n'
                    b'Host key verification failed.\r\n')


def test_host_key_change_has_a_plain_message(monkeypatch):
    conn = vast.Conn(host='1.1.1.1', port=40001)
    err = vast.ssh_failure(HOST_KEY_CHANGED, conn)
    assert isinstance(err, vast.HostKeyChanged)
    assert 'different host key' in str(err) and "Forget this host's key" in str(err)
    assert vast._ssh_error(HOST_KEY_CHANGED, conn) == str(err)  # the command prompt shows the same text
    assert isinstance(vast.ssh_failure(b'Host key verification failed.', conn), vast.HostKeyChanged)
    _fake_ssh(monkeypatch, [(255, HOST_KEY_CHANGED)])
    with pytest.raises(vast.HostKeyChanged):
        vast.Remote(conn).call('info')


def test_forget_host_key_deletes_only_that_instances_file():
    folder = config_dir() / 'ssh'
    folder.mkdir(parents=True)
    for name in ('known_hosts_111', 'known_hosts_222', 'known_hosts_ssh4.vast.ai', 'other'):
        (folder / name).write_text('x')
    assert vast.forget_host_key(A) is True
    assert sorted(p.name for p in folder.iterdir()) == ['known_hosts_222', 'known_hosts_ssh4.vast.ai', 'other']
    assert vast.forget_host_key(A) is False
    vast.forget_host_key(vast.Conn(host='ssh4.vast.ai', port=1))
    assert sorted(p.name for p in folder.iterdir()) == ['known_hosts_222', 'other']


# ---------------------------------------------------------------- B25: a refused key is not a moved instance

def test_key_refusal_does_not_reconnect(monkeypatch):
    vast.save_attached(A)
    looked: list = []
    monkeypatch.setattr(vast, 'reconnect', lambda c, **kw: looked.append(c))
    _fake_ssh(monkeypatch, [(255, b'root@1.1.1.1: Permission denied (publickey).')])
    with pytest.raises(vast.KeyRefused, match='refused your ssh key'):
        vast.Remote(A).call('info')
    assert looked == []
    _fake_ssh(monkeypatch, [(255, b'ssh: connect to host 1.1.1.1 port 40001: Connection refused')])
    with pytest.raises(vast.VastError, match='Could not connect'):
        vast.Remote(A).call('info')
    assert looked == [A]  # a connection that fails still looks for the instance's new address


def test_follow_stops_at_a_key_refusal(monkeypatch):
    looked, sleeps, streams = [], [], []
    monkeypatch.setattr(vast, 'reconnect', lambda c, **kw: looked.append(c))
    monkeypatch.setattr(vast.time, 'sleep', sleeps.append)

    def stream(self, cmd, **args):
        streams.append(cmd)
        raise vast.KeyRefused('Instance 111 - A refused your ssh key.')
        yield  # never reached: makes this a generator like the real one

    monkeypatch.setattr(vast.Remote, 'stream', stream)
    with pytest.raises(vast.KeyRefused):
        vast.follow('job', conn=A)
    assert looked == [] and sleeps == [] and streams == ['watch']


def test_follow_looks_for_a_moved_instance_once_on_a_changed_host_key(monkeypatch):
    sleeps, looked, hosts = [], [], []
    monkeypatch.setattr(vast.time, 'sleep', sleeps.append)

    def stream(self, cmd, **args):
        hosts.append(self.conn.host)
        if self.conn.host == A.host:  # the old address now belongs to another rental
            raise vast.HostKeyChanged('different host key')
        return iter([{'state': 'done', 'files_done': 1}])

    monkeypatch.setattr(vast.Remote, 'stream', stream)
    monkeypatch.setattr(vast, 'reconnect', lambda c, **kw: looked.append(c) or A_MOVED)
    assert vast.follow('job', conn=A)['state'] == 'done'
    assert hosts == [A.host, A_MOVED.host] and looked == [A] and sleeps == []
    # Not moved (nothing else answers): the plain message at once, no waiting.
    looked.clear()
    monkeypatch.setattr(vast, 'reconnect', lambda c, **kw: looked.append(c))
    with pytest.raises(vast.HostKeyChanged):
        vast.follow('job', conn=A)
    assert looked == [A] and sleeps == []


# ---------------------------------------------------------------- B18: a bucket link names a file or a folder

class FakeBucketApi:
    def __init__(self, files, error=None):
        self.files, self.error, self.calls = files, error, []

    def get_bucket_paths_info(self, bucket_id, paths, **kw):
        self.calls.append(list(paths))
        if self.error:
            raise self.error
        return iter([types.SimpleNamespace(type='file', path=p, size=1) for p in paths if p in self.files])


@pytest.mark.parametrize('link, files, dirs', [
    ('https://huggingface.co/buckets/u/b/ckpt/v1.5', [], ['ckpt/v1.5']),  # a folder with a dot in its name
    ('https://huggingface.co/buckets/u/b/README', ['README'], []),  # a file without an extension
    ('https://huggingface.co/buckets/u/b/ckpt/model.safetensors', ['ckpt/model.safetensors'], []),
])
def test_bucket_link_asks_the_hub_once(monkeypatch, link, files, dirs):
    fake = FakeBucketApi(files)
    monkeypatch.setattr(hub, 'api', lambda: fake)
    s = vast.source_from_text(link)
    assert (s.kind, s.repo_id, s.dirs) == ('bucket', 'u/b', dirs)
    assert len(fake.calls) == 1


def test_bucket_link_falls_back_to_the_dot_rule(monkeypatch):
    fake = FakeBucketApi([], error=httpx2.ConnectError('offline'))
    monkeypatch.setattr(hub, 'api', lambda: fake)
    assert vast.source_from_text('https://huggingface.co/buckets/u/b/x.bin').dirs == []
    assert vast.source_from_text('https://huggingface.co/buckets/u/b/folder').dirs == ['folder']
    fake.calls.clear()
    assert vast.source_from_text('https://huggingface.co/buckets/u/b/v1.5/').dirs == ['v1.5']  # the slash says it
    assert fake.calls == []


# ---------------------------------------------------------------- B23, time-out text, Xet label

def test_filters_ignore_letter_case():
    assert vast.matches('Transformer/Model.SafeTensors', ['*.safetensors'])
    assert vast.matches('vae/x.bin', ['VAE/*'])
    assert vast.matches('Text_Encoder/model.bin', ['text_encoder/*.BIN'])
    assert not vast.matches('vae/x.bin', ['*.safetensors'])


@pytest.mark.parametrize('exc', [httpx2.ReadTimeout('timed out'), httpx2.ConnectTimeout('timed out'),
                                 httpx2.PoolTimeout('timed out')])
def test_hub_time_out_has_a_plain_message(exc):
    assert hub.friendly_error(exc) == ('The Hugging Face Hub did not answer in time. '
                                       'Check your connection and try again.')


class FakeJob:
    def __init__(self):
        self.progress, self.detail, self.details = None, None, []

    def set(self, progress=None, message=None, detail=None):
        if progress is not None:
            self.progress = progress
        if detail is not None:
            self.detail = detail
            self.details.append(detail)


def test_xet_download_label_counts_file_bytes():
    job, size = FakeJob(), 540_262  # 527.6 KB; xet moved 385,024 compressed bytes (376.0 KB) over the network
    bar_class = hub.job_tqdm(job, file_size=size)
    rebuilt = bar_class(desc='model.safetensors: reconstructing file', total=size, unit='B')
    network = bar_class(desc='model.safetensors: downloading bytes', total=size, unit='B')
    rebuilt.update(200_000)
    network.update(300_000)
    rebuilt.update(size - 200_000)
    network.update(85_024)  # xet's last report: file bytes first, then network bytes
    network.close()
    rebuilt.close()
    assert job.detail == '527.6 KB of 527.6 KB' and job.progress == 1.0
    assert all(not d.startswith('376.0 KB') for d in job.details)


def test_plain_http_download_label_still_counts():
    job = FakeJob()
    bar = hub.job_tqdm(job, file_size=2048)(desc='config.json', total=2048, unit='B')
    bar.update(1024)
    assert job.detail == '1.0 KB of 2.0 KB'


def test_one_file_download_ends_at_its_size(monkeypatch, tmp_path):
    class Api:
        def repo_info(self, repo_id, **kw):
            return types.SimpleNamespace(sha='abc')

        def get_paths_info(self, repo_id, paths, **kw):
            return [_repo_file(p, 540_262, 'e' * 40, sha256='d' * 64) for p in paths]

        def hf_hub_download(self, repo_id, filename, local_dir=None, tqdm_class=None, **kw):
            # Only xet's network bar reports (its file bar never got going before the file was done).
            tqdm_class(desc=f'{filename}: downloading bytes', total=540_262, unit='B').update(385_024)
            (Path(local_dir) / filename).write_bytes(b'x' * 540_262)
            return str(Path(local_dir) / filename)

    monkeypatch.setattr(hub, 'api', lambda: Api())
    job = FakeJob()
    hub.RepoFS('model', 'u/r').download([hub.Entry('m.safetensors', False, size=540_262)], tmp_path / 'out', job)
    assert job.detail == '527.6 KB of 527.6 KB' and job.progress == 1.0


# ---------------------------------------------------------------- the command prompt and Retry with token on the page

def test_shell_refusal_texts():
    assert vast_page.shell_refusal(A, A) == ''
    assert vast_page.shell_refusal(A, A_MOVED) == ''  # the same instance at a new address
    assert vast_page.shell_refusal(None, None) == ''  # nothing attached: the prompt says so itself
    assert vast_page.shell_refusal(A, B) == ('[The attached instance changed to Instance 222 - B in another tab: '
                                             'nothing was run. Reload the page.]')
    assert vast_page.shell_refusal(A, None) == ('[The instance was detached in another tab: nothing was run. '
                                                'Reload the page.]')
    assert vast_page.shell_refusal(None, B) == ('[Instance 222 - B was attached in another tab: nothing was run. '
                                                'Reload the page.]')


def test_retry_with_token_needs_a_token(monkeypatch):
    monkeypatch.setattr(vast, 'hf_token', lambda: '')
    assert vast_page.retry_token_problem(True) == ('No Hugging Face token is configured: add one in Settings, '
                                                   'then Retry with token.')
    assert vast_page.retry_token_problem(None) == ''  # plain Retry sends what the start sent
    assert vast_page.retry_token_problem(False) == ''
    monkeypatch.setattr(vast, 'hf_token', lambda: 'hf_test_token')
    assert vast_page.retry_token_problem(True) == ''


class FakeShellRun:
    """vast.ShellRun without ssh. It ends when ``gate`` is set; ``cd <dir>`` ends in /workspace/<dir>."""

    def __init__(self, conn, command, cwd):
        self.conn, self.command, self.cwd = conn, command, cwd
        self.code, self.error, self.stopped = 0, '', False
        self.gate = threading.Event()

    def events(self):
        self.gate.wait(10)
        if self.command.startswith('cd '):
            self.cwd = '/workspace/' + self.command.split()[-1]
        yield 'line', f'ran {self.command}'
        yield 'done', ''

    def send(self, text):
        pass

    def stop(self):
        self.stopped = True
        self.gate.set()


class PageHarness:
    """The vast.ai page in a NiceGUI test client. ssh, the instance and the timers are faked: one-shot timers run
    when ``settle`` is awaited, repeating ones only when a test calls them."""

    def __init__(self, monkeypatch, jobs=None):
        from nicegui import ui
        self.ui = ui
        self.pending, self.repeating, self.runs, self.calls, self.errors, self.follows = [], [], [], [], [], []
        self.asked, self.copied, self.terminals = [], [], []
        self.jobs = jobs or []  # a list, or {instance_id: list}
        self.hook = None  # hook(cmd, conn, args): raise, or return an answer; None falls through to the defaults
        self.answer = True  # what a confirm dialog answers (or a function that returns it)
        harness = self

        class FakeRemote:
            def __init__(self, conn):
                self.conn = conn

            def call(self, cmd, timeout=90, **args):
                harness.calls.append((cmd, self.conn, args))
                if harness.hook and (r := harness.hook(cmd, self.conn, args)) is not None:
                    return r
                if cmd == 'info':
                    return {'gpus': ['RTX'], 'workspace': {'free': 1, 'total': 2}}
                jobs = harness.jobs
                if isinstance(jobs, dict):
                    jobs = jobs.get(self.conn.instance_id, [])
                return {'jobs': jobs} if cmd == 'jobs' else {'id': args.get('id'), 'state': 'queued'}

            def test(self):
                return self.call('info', timeout=60)

        async def confirm(title, message='', **kw):
            harness.asked.append((title, message, kw.get('ok_label')))
            return harness.answer() if callable(harness.answer) else harness.answer

        monkeypatch.setattr(vast_page, 'confirm', confirm)
        monkeypatch.setattr(ui.clipboard, 'write', self.copied.append)
        monkeypatch.setattr(vast, 'open_terminal', lambda conn=None: self.terminals.append(conn) or 'a console window')

        def shell_run(conn, command, cwd):
            harness.runs.append(FakeShellRun(conn, command, cwd))
            return harness.runs[-1]

        monkeypatch.setattr(vast, 'Remote', FakeRemote)
        monkeypatch.setattr(vast, 'ShellRun', shell_run)
        monkeypatch.setattr(vast, 'list_instances', lambda: [])
        monkeypatch.setattr(vast, 'runner_source', lambda: 'runner-src')
        monkeypatch.setattr(vast_page, 'SHELL', {'history': [], 'cwd': {}})
        monkeypatch.setattr(vast_page, 'notify_error', lambda e, prefix='': self.errors.append(str(e)))
        monkeypatch.setattr(vast_page, 'follow_job', lambda job_id, title, conn=None: self.follows.append(job_id))
        monkeypatch.setattr(ui, 'timer', lambda interval, cb, once=False, **kw:
                            (self.pending if once else self.repeating).append(cb))

    async def open(self, path):
        from nicegui import Client
        self.client = Client(self.ui.page(path))
        with self.client:
            await vast_page.vast_page()
        await self.settle()

    async def settle(self):
        for _ in range(5):
            while self.pending:
                with self.client:
                    r = self.pending.pop(0)()
                    if inspect.isawaitable(r):
                        await r
            await asyncio.sleep(0.02)

    def find(self, kind, test=lambda e: True):
        return [e for e in self.client.layout.descendants() if isinstance(e, kind) and test(e)]

    async def press(self, button):
        """Run a button's own on_click, and wait for it."""
        for listener in list(button._event_listeners.values()):
            if listener.type != 'click':
                continue
            for cell in listener.handler.__closure__ or ():
                fn = cell.cell_contents
                if callable(fn) and not isinstance(fn, self.ui.element):
                    with button.parent_slot:  # as NiceGUI does
                        r = fn()
                        if inspect.isawaitable(r):
                            await r
                    return
        raise AssertionError('no click handler')

    async def enter(self, command):
        """Type a command at the prompt and press Run."""
        self.find(self.ui.input, lambda e: 'nvidia-smi' in str(e.props.get('placeholder')))[0].value = command
        await self.press(self.find(self.ui.button, lambda e: e.text == 'Run')[0])

    async def finish(self, proc):
        proc.gate.set()
        drain = next(cb for cb in self.repeating if getattr(cb, '__name__', '') == 'drain_shell')
        for _ in range(500):
            with self.client:
                drain()
            if not self.find(self.ui.button, lambda e: e.text == 'Stop')[0].visible:
                return
            await asyncio.sleep(0.01)
        raise AssertionError('the command did not finish')

    def prompt(self):
        return [e.text for e in self.find(self.ui.label, lambda e: e.text.endswith(' $') or e.text == 'not attached')]

    def log(self):
        log = self.find(self.ui.log)[0]
        return [getattr(e, 'text', '') for e in log.descendants() if getattr(e, 'text', '')]

    def button(self, text):
        found = self.find(self.ui.button, lambda e: e.text == text)
        return found[0] if found else None

    def texts(self):
        return [e.text for e in self.find(self.ui.label)]

    async def tick(self, name):
        """Run one of the page's repeating timers (auto_refresh, drain_shell) once."""
        cb = next(cb for cb in self.repeating if getattr(cb, '__name__', '') == name)
        with self.client:
            r = cb()
            if inspect.isawaitable(r):
                await r
        await self.settle()


def test_prompt_runs_a_command_only_on_the_instance_it_shows(monkeypatch):
    page = PageHarness(monkeypatch)

    async def main():
        vast.save_attached(A)
        await page.open('/t-shell-183')
        await page.enter('cd one')
        assert len(page.runs) == 1 and page.runs[0].conn == A
        vast.save_attached(B)  # another tab attaches a different instance while the command runs
        await page.finish(page.runs[0])
        # The folder it ended in belongs to the instance it ran on, and the prompt still shows that instance.
        assert vast_page.SHELL['cwd'] == {'111': '/workspace/one'}
        assert page.prompt() == ['/workspace/one $']
        await page.enter('rm -rf /workspace/out')
        assert len(page.runs) == 1  # nothing ran on B
        assert page.log()[-1] == ('[The attached instance changed to Instance 222 - B in another tab: nothing was '
                                  'run. Reload the page.]')
        # The refusal sticks: the prompt keeps showing A (as the attached card does) until a reload or Test, so a
        # second Enter does not run the command on B either.
        assert page.prompt() == ['/workspace/one $']
        await page.enter('rm -rf /workspace/out')
        assert len(page.runs) == 1
        vast.save_attached(None)  # detached in another tab
        await page.enter('ls')
        assert len(page.runs) == 1
        assert page.log()[-1] == '[The instance was detached in another tab: nothing was run. Reload the page.]'
        assert page.prompt() == ['/workspace/one $']
        vast.save_attached(A_MOVED)  # A again, moved by a restart: the instance the prompt shows, at its new address
        await page.enter('cd two')
        assert len(page.runs) == 2 and page.runs[1].conn == A_MOVED and page.runs[1].cwd == '/workspace/one'
        await page.finish(page.runs[1])
        assert vast_page.SHELL['cwd'] == {'111': '/workspace/two'}

    asyncio.run(main())


def test_retry_with_token_without_a_token_says_so_and_sends_nothing(monkeypatch):
    job = {'id': 't1', 'title': 'u/r', 'state': 'error', 'token_sent': False, 'files_done': 0, 'files_total': 1,
           'dest': '/workspace'}
    page = PageHarness(monkeypatch, jobs=[job])
    monkeypatch.setattr(vast, 'hf_token', lambda: '')

    def retry_button():
        return page.find(page.ui.button, lambda e: e.text == 'Retry with token')[0]

    async def main():
        vast.save_attached(A)
        await page.open('/t-retry-token-183')
        await page.press(retry_button())
        assert page.errors == ['No Hugging Face token is configured: add one in Settings, then Retry with token.']
        assert not [c for c in page.calls if c[0] == 'retry'] and page.follows == []
        monkeypatch.setattr(vast, 'hf_token', lambda: 'hf_test_token')
        await page.press(retry_button())
        retries = [c for c in page.calls if c[0] == 'retry']
        assert len(retries) == 1 and retries[0][2]['token'] == 'hf_test_token' and page.follows == ['t1']

    asyncio.run(main())


# ---------------------------------------------------------------- review fixes

def _dead_ssh(monkeypatch, stderr: bytes, code: int = 255, write_error: OSError | None = None):
    """subprocess.Popen for an ssh that ended before it read its stdin (as on Windows, where the program is larger
    than the pipe): writing the program fails, ssh's exit code and stderr say why."""
    write_error = write_error or BrokenPipeError(32, 'Broken pipe')

    class Stdin:
        def write(self, data):
            raise write_error

        def close(self):
            raise write_error  # the buffered close flushes the same unwritten bytes again

    class Proc:
        def __init__(self, cmd, stdin=None, stdout=None, stderr=None, creationflags=0):
            stderr.write(stderr_text)
            self.stdin, self.stdout, self.returncode = Stdin(), io.BytesIO(b''), code

        def wait(self, timeout=None):
            return self.returncode

        def poll(self):
            return self.returncode

        def kill(self):
            pass

    stderr_text = stderr
    monkeypatch.setattr(vast.subprocess, 'Popen', Proc)


@pytest.mark.parametrize('stderr, code, write_error, error, match', [
    (HOST_KEY_CHANGED, 255, None, vast.HostKeyChanged, 'different host key'),
    (HOST_KEY_CHANGED, 255, OSError(22, 'Invalid argument'), vast.HostKeyChanged, 'different host key'),  # Windows
    (b'root@1.1.1.1: Permission denied (publickey).', 255, None, vast.KeyRefused, 'refused your ssh key'),
    (b'ssh: connect to host 1.1.1.1 port 40001: Connection refused', 255, None, vast.VastError, 'Could not connect'),
    (b'bash: python3: command not found', 127, None, vast.VastError, 'could not run the helper'),
])
def test_stream_explains_an_ssh_that_ended_before_reading_the_program(monkeypatch, stderr, code, write_error, error,
                                                                       match):
    _dead_ssh(monkeypatch, stderr, code, write_error)
    with pytest.raises(error, match=match):
        list(vast.Remote(A).stream('watch', id='j1'))


def test_follow_gets_the_clear_message_when_ssh_ended_before_reading_the_program(monkeypatch):
    _dead_ssh(monkeypatch, HOST_KEY_CHANGED)
    looked: list = []
    monkeypatch.setattr(vast, 'reconnect', lambda c, **kw: looked.append(c))
    monkeypatch.setattr(vast.time, 'sleep', lambda s: None)
    with pytest.raises(vast.HostKeyChanged):
        vast.follow('j1', conn=A)
    assert looked == [A]  # looked for a moved instance once, as for any changed host key


def test_transfer_list_stays_with_the_instance_the_page_shows(monkeypatch):
    running = {'id': 'a1', 'title': 'u/a', 'state': 'running', 'files_done': 0, 'files_total': 2, 'dest': '/w'}
    other = {'id': 'b1', 'title': 'u/b', 'state': 'error', 'token_sent': False, 'files_done': 0, 'files_total': 1,
             'dest': '/w'}
    page = PageHarness(monkeypatch, jobs={111: [running], 222: [other]})

    def jobs_calls(conn):
        return [c for c in page.calls if c[0] == 'jobs' and vast.same_instance(c[1], conn)]

    async def main():
        vast.save_attached(A)
        await page.open('/t-jobs-elsewhere-183')
        assert page.button('Follow') and jobs_calls(A)
        vast.save_attached(B)  # another tab attaches B
        await page.tick('auto_refresh')
        note = 'Another tab attached Instance 222 - B: reload the page to see its transfers.'
        assert note in page.texts()
        assert not jobs_calls(B) and not page.button('Follow') and not page.button('Retry with token')
        before = len(page.calls)
        await page.tick('auto_refresh')
        assert len(page.calls) == before  # stopped refreshing that list
        # The attached card and the prompt still show A; Test is what moves the page to B.
        assert 'Attached: Instance 111 - A' in page.texts()
        await page.press(page.button('Test'))
        assert 'Attached: Instance 222 - B' in page.texts() and jobs_calls(B) and page.button('Retry with token')
        assert note not in page.texts()

    asyncio.run(main())


def test_cancel_refused_after_another_tab_attached_does_not_switch_the_list(monkeypatch):
    running = {'id': 'a1', 'title': 'u/a', 'state': 'running', 'files_done': 0, 'files_total': 2, 'dest': '/w'}
    page = PageHarness(monkeypatch, jobs={111: [running], 222: []})

    def answer():
        vast.save_attached(B)  # another tab attaches B while the Cancel question is open
        return True

    page.answer = answer

    async def main():
        vast.save_attached(A)
        await page.open('/t-cancel-elsewhere-183')
        await page.press(page.button('Cancel'))
        assert not [c for c in page.calls if c[0] == 'cancel']  # refused before any ssh
        assert any('nothing was cancelled' in e for e in page.errors)
        assert not [c for c in page.calls if c[0] == 'jobs' and vast.same_instance(c[1], B)]
        assert 'Another tab attached Instance 222 - B: reload the page to see its transfers.' in page.texts()

    asyncio.run(main())


def test_copy_ssh_and_open_terminal_use_the_prompts_instance(monkeypatch):
    page = PageHarness(monkeypatch)

    async def main():
        vast.save_attached(A)
        await page.open('/t-copy-ssh-183')
        vast.save_attached(B)
        await page.press(page.button('Copy ssh command'))
        await page.press(page.button('Open terminal'))
        assert page.copied == [] and page.terminals == []
        assert page.errors == [
            'The attached instance changed to Instance 222 - B in another tab: nothing was copied. Reload the page.',
            'The attached instance changed to Instance 222 - B in another tab: no terminal was opened. Reload the '
            'page.']
        vast.save_attached(A_MOVED)  # the same instance at a new address: both go ahead, to the new address
        await page.press(page.button('Copy ssh command'))
        await page.press(page.button('Open terminal'))
        assert page.copied == ['ssh -p 40009 root@1.1.1.9'] and page.terminals == [A_MOVED]

    asyncio.run(main())


def test_a_test_answer_is_not_drawn_on_another_instances_card(monkeypatch):
    page = PageHarness(monkeypatch)
    folder = config_dir() / 'ssh'
    folder.mkdir(parents=True)
    for name in ('known_hosts_111', 'known_hosts_222'):
        (folder / name).write_text('x')

    def hook(cmd, conn, args):
        if cmd == 'info' and conn.instance_id == 111:
            vast.save_attached(B)  # another tab attaches B while A is asked
            raise vast.ssh_failure(HOST_KEY_CHANGED, conn)

    page.hook = hook

    async def main():
        vast.save_attached(A)
        await page.open('/t-test-elsewhere-183')  # the page's start tests A
        assert 'Attached: Instance 222 - B' in page.texts()
        assert not page.button("Forget this host's key")
        assert not [t for t in page.texts() if 'different host key' in t]
        assert sorted(p.name for p in folder.iterdir()) == ['known_hosts_111', 'known_hosts_222']

    asyncio.run(main())


def test_forget_host_key_on_the_card_reports_a_locked_file(monkeypatch):
    page = PageHarness(monkeypatch)
    page.hook = lambda cmd, conn, args: (_ for _ in ()).throw(vast.ssh_failure(HOST_KEY_CHANGED, conn)) \
        if cmd == 'info' else None
    folder = config_dir() / 'ssh'
    folder.mkdir(parents=True)
    (folder / 'known_hosts_111').write_text('x')

    def locked(self, missing_ok=False):
        raise PermissionError(13, 'Permission denied', str(self))

    async def main():
        vast.save_attached(A)
        await page.open('/t-forget-locked-183')
        monkeypatch.setattr(Path, 'unlink', locked)
        await page.press(page.button("Forget this host's key"))
        assert len(page.errors) == 1 and 'Could not delete the saved host key' in page.errors[0]
        assert 'Permission denied' in page.errors[0]

    asyncio.run(main())


def test_forget_host_key_turns_a_locked_file_into_a_plain_error(monkeypatch):
    folder = config_dir() / 'ssh'
    folder.mkdir(parents=True)
    (folder / 'known_hosts_111').write_text('x')

    def locked(self, missing_ok=False):
        raise PermissionError(13, 'Permission denied', str(self))

    monkeypatch.setattr(Path, 'unlink', locked)
    with pytest.raises(vast.VastError, match='Could not delete the saved host key'):
        vast.forget_host_key(A)


def test_attach_keeps_a_changed_host_key(monkeypatch):
    inst = vast.Instance(id=111, status='running', label='Instance 111 - A',
                         routes=[{'route': 'direct', 'host': '1.1.1.1', 'port': 40001},
                                 {'route': 'proxy', 'host': 'ssh4.vast.ai', 'port': 10111}])
    monkeypatch.setattr(vast, 'reconnect', lambda c, **kw: None)
    monkeypatch.setattr(vast, 'list_instances', lambda: [inst])  # Attach looks the instance up afresh first
    runs = _fake_ssh(monkeypatch, [(255, HOST_KEY_CHANGED),
                                   (255, b'ssh: connect to host ssh4.vast.ai: Connection refused')])
    with pytest.raises(vast.HostKeyChanged) as caught:
        vast.attach_instance(inst)
    e = caught.value
    assert e.conn.host == '1.1.1.1' and e.conn.instance_id == 111
    # 1.8.4: a changed host key stops the attach; the proxy route is not tried after it.
    assert [c.host for c in runs] == ['1.1.1.1']
    assert 'different host key' in str(e) and 'Could not connect' not in str(e)
    assert 'press' not in str(e) and 'press' not in e.why  # no card with that button exists while attaching


def test_connect_offers_to_forget_a_changed_host_key_and_connects_again(monkeypatch):
    page = PageHarness(monkeypatch)
    folder = config_dir() / 'ssh'
    folder.mkdir(parents=True)
    for name in ('known_hosts_1.1.1.1', 'known_hosts_222'):
        (folder / name).write_text('x')

    def hook(cmd, conn, args):
        if cmd == 'info' and (folder / 'known_hosts_1.1.1.1').exists():
            raise vast.ssh_failure(HOST_KEY_CHANGED, conn)

    page.hook = hook

    async def main():
        await page.open('/t-connect-host-key-183')
        page.find(page.ui.input, lambda e: 'ssh -p 12345' in str(e.props.get('placeholder')))[0].value = \
            'ssh -p 40001 root@1.1.1.1'
        await page.press(page.button('Connect'))
        assert len(page.asked) == 1
        title, message, ok_label = page.asked[0]
        assert title == "Forget this host's key?" and ok_label == 'Forget key and connect'
        assert 'different host key' in message and 'press' not in message
        assert page.errors == []
        assert sorted(p.name for p in folder.iterdir()) == ['known_hosts_222']
        assert vast.attached() == vast.Conn(host='1.1.1.1', port=40001, route='manual')
        assert 'Attached: root@1.1.1.1:40001' in page.texts()

    asyncio.run(main())


def test_connect_with_a_changed_host_key_does_nothing_when_declined(monkeypatch):
    page = PageHarness(monkeypatch)
    page.answer = False
    page.hook = lambda cmd, conn, args: (_ for _ in ()).throw(vast.ssh_failure(HOST_KEY_CHANGED, conn)) \
        if cmd == 'info' else None
    folder = config_dir() / 'ssh'
    folder.mkdir(parents=True)
    (folder / 'known_hosts_1.1.1.1').write_text('x')

    async def main():
        await page.open('/t-connect-declined-183')
        page.find(page.ui.input, lambda e: 'ssh -p 12345' in str(e.props.get('placeholder')))[0].value = \
            'root@1.1.1.1:40001'
        await page.press(page.button('Connect'))
        assert len(page.asked) == 1 and (folder / 'known_hosts_1.1.1.1').exists() and vast.attached() is None

    asyncio.run(main())


def test_card_is_rebuilt_when_only_token_sent_changed():
    base = {'id': 't1', 'title': 'u/r', 'state': 'cancelled', 'files_done': 0, 'files_total': 3, 'dest': '/w'}
    assert vast_page.transfer_shape({**base, 'token_sent': True}) != \
        vast_page.transfer_shape({**base, 'token_sent': False})
    from nicegui import Client, ui
    retried: list = []
    with Client(ui.page('/t-card-token-sent-183')):
        cards = vast_page.TransferCards(ui.column(), lambda *a: None, lambda s: None,
                                        lambda s, with_token=None: retried.append(vast.token_was_sent(s)),
                                        lambda s: None)
        cards.show([{**base, 'token_sent': True}])
        assert cards.show([{**base, 'token_sent': False}]) is True  # rebuilt: Retry holds the new run's st
        for b in cards.box.descendants():
            if isinstance(b, ui.button) and b.text == 'Retry':
                for listener in b._event_listeners.values():
                    listener.handler(None)
    assert retried == [False]


# ---------------------------------------------------------------- the instance list from /api/v1 (v0 answers 410)

def _row(iid, status='running'):
    return {'id': iid, 'actual_status': status, 'label': f'i{iid}', 'gpu_name': 'RTX', 'num_gpus': 1,
            'ssh_host': 'ssh4.vast.ai', 'ssh_port': 10000 + iid}


def _fake_api(monkeypatch, pages):
    """vast._api_get answering from ``pages`` in turn (the last repeats); returns the paths asked for."""
    asked: list = []

    def get(path, key):
        asked.append(path)
        return pages[min(len(asked), len(pages)) - 1]

    monkeypatch.setattr(vast, 'api_key', lambda: 'k')
    monkeypatch.setattr(vast, '_api_get', get)
    return asked


def test_instance_list_reads_every_v1_page(monkeypatch):
    asked = _fake_api(monkeypatch, [
        {'instances': [_row(1), _row(2)], 'next_token': 'a/b+c=', 'total_instances': 3},
        {'instances': [_row(3, 'exited')], 'next_token': None, 'total_instances': 3}])
    found = vast.list_instances()
    assert asked == ['/api/v1/instances/?limit=25', '/api/v1/instances/?limit=25&after_token=a%2Fb%2Bc%3D']
    assert [i.id for i in found] == [2, 1, 3]  # running first, newest first
    assert found[0].routes == [{'route': 'proxy', 'host': 'ssh4.vast.ai', 'port': 10002}]


@pytest.mark.parametrize('pages, match', [
    ([{'instances': [_row(1)], 'next_token': 't1'}, {'instances': [_row(2)], 'next_token': 't1'}], 'same page'),
    ([{'instances': [_row(1)], 'next_token': 't1', 'total_instances': 2},
      {'instances': [], 'total_instances': 2}], 'says there are 2'),
    ([{'detail': 'nope'}], 'could not read'),
    # second review (Codex, Sonnet): rows the app cannot read, a token cycle, a count given on an earlier page only
    ([{'instances': [_row(1), {'actual_status': 'running'}]}], 'without a usable id'),
    ([{'instances': [_row(1), {**_row(2), 'id': 'abc'}]}], 'without a usable id'),
    ([{'instances': [_row(1), 'junk']}], 'without a usable id'),
    ([{'instances': [_row(1)], 'next_token': 'a'}, {'instances': [_row(2)], 'next_token': 'b'},
      {'instances': [_row(3)], 'next_token': 'a'}, {'instances': [_row(4)]}], 'same page'),
    ([{'instances': [_row(1)], 'next_token': 't1', 'total_instances': 3},
      {'instances': [_row(2)]}], 'says there are 3'),
    # third review (Codex): a digit isdigit() accepts but int() refuses; a count that changes between pages
    ([{'instances': [_row(1), {**_row(2), 'id': '²'}]}], 'without a usable id'),
    ([{'instances': [_row(1)], 'next_token': 't1', 'total_instances': 3},
      {'instances': [_row(2)], 'total_instances': 2}], 'changed while it was read'),
])
def test_instance_list_refuses_a_partial_answer(monkeypatch, pages, match):
    _fake_api(monkeypatch, pages)
    with pytest.raises(vast.VastError, match=match):
        vast.list_instances()


def test_instance_list_stops_after_the_page_cap(monkeypatch):
    asked: list = []
    monkeypatch.setattr(vast, 'api_key', lambda: 'k')
    monkeypatch.setattr(vast, '_api_get', lambda path, key: asked.append(path) or
                        {'instances': [_row(len(asked))], 'next_token': f't{len(asked)}'})
    with pytest.raises(vast.VastError, match='kept sending more pages'):
        vast.list_instances()
    assert len(asked) == vast.INSTANCE_PAGES


class _Answer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize('env, url', [
    ('http://127.0.0.1:9/', 'http://127.0.0.1:9/api/v1/instances/?limit=25'),
    (None, 'https://console.vast.ai/api/v1/instances/?limit=25'),
])
def test_instance_list_url_is_from_the_server_root(monkeypatch, env, url):
    if env is None:
        monkeypatch.delenv('VAST_URL', raising=False)
    else:
        monkeypatch.setenv('VAST_URL', env)
    monkeypatch.setattr(vast, 'api_key', lambda: 'k')
    sent: list = []

    def urlopen(req, timeout=None):
        sent.append(req)
        return _Answer(b'{"instances": [], "next_token": null, "total_instances": 0}')

    monkeypatch.setattr(vast.urllib.request, 'urlopen', urlopen)
    assert vast.list_instances() == []
    assert [r.full_url for r in sent] == [url] and sent[0].get_header('Authorization') == 'Bearer k'


def test_instance_list_accepts_a_numeric_text_id(monkeypatch):
    _fake_api(monkeypatch, [{'instances': [{**_row(7), 'id': '7'}], 'total_instances': 1}])
    assert [i.id for i in vast.list_instances()] == [7]


@pytest.mark.parametrize('body', [b'<html>busy</html>', b'\xff\xfe not utf-8'])
def test_an_unreadable_vast_answer_is_a_plain_error(monkeypatch, body):
    monkeypatch.setattr(vast, 'api_key', lambda: 'k')
    monkeypatch.setattr(vast.urllib.request, 'urlopen', lambda req, timeout=None: _Answer(body))
    with pytest.raises(vast.VastError, match='could not read'):
        vast.list_instances()


@pytest.mark.parametrize('folder, info, hub', [
    ('/workspace/custom', None, '/workspace/custom/hub'),
    ('/workspace/.hf_home/hub', None, '/workspace/.hf_home/hub'),
    ('/workspace/.hf_home/hub/', None, '/workspace/.hf_home/hub'),
    ('/workspace/hub/.', None, '/workspace/hub'),  # the instance normalizes the folder first (remote_agent.expand)
    ('', {'hf_home': ['/workspace/.hf_home']}, '/workspace/.hf_home/hub'),
    ('', {'hf_home': []}, 'HF_HOME/hub'),
    (None, None, 'HF_HOME/hub'),
])
def test_cache_example_shows_where_the_instance_puts_the_files(folder, info, hub):
    """The Send dialog's example for the Hugging Face cache layout follows the folder box, like remote_agent's
    Runner.cache_dir (live test and second review, 2026-12-09: it showed the detected HF_HOME instead)."""
    assert vast_page.cache_hub_dir(folder, info) == hub
    if folder:
        runner = remote_agent.Runner.__new__(remote_agent.Runner)
        runner.dest = posixpath.normpath(folder)  # what remote_agent.expand gives the runner on Linux
        assert runner.cache_dir().replace('\\', '/').rstrip('/') == hub  # remote_agent runs on Linux; os.path here


@pytest.mark.parametrize('code, match', [(401, 'refused the API key'), (403, 'refused the API key'),
                                         (410, 'vast.ai answered 410 Gone')])
def test_instance_list_errors_stay_plain(monkeypatch, code, match):
    monkeypatch.setattr(vast, 'api_key', lambda: 'k')

    def urlopen(req, timeout=None):
        raise vast.urllib.error.HTTPError(req.full_url, code, 'Gone' if code == 410 else 'Forbidden', {}, None)

    monkeypatch.setattr(vast.urllib.request, 'urlopen', urlopen)
    with pytest.raises(vast.VastError, match=match):
        vast.list_instances()


# ---------------------------------------------------------------- an error from an address the instance has left

def test_a_stale_address_error_is_not_drawn_on_the_card(monkeypatch):
    page = PageHarness(monkeypatch)

    def hook(cmd, conn, args):
        if cmd == 'jobs' and conn.host == A.host:
            vast.save_attached(A_MOVED)  # another tab reconnected A at its new address meanwhile
            raise vast.ssh_failure(HOST_KEY_CHANGED, conn)  # the old address is another rental now

    page.hook = hook

    async def main():
        vast.save_attached(A)
        await page.open('/t-stale-jobs-error-183')
        assert not page.button("Forget this host's key")
        assert not [t for t in page.texts() if 'different host key' in t]
        await page.press(page.find(page.ui.button, lambda e: e.props.get('icon') == 'refresh')[-1])
        assert [c[1].host for c in page.calls if c[0] == 'jobs'] == [A.host, A_MOVED.host]

    asyncio.run(main())


def test_a_stale_address_test_error_is_not_drawn_on_the_card(monkeypatch):
    page = PageHarness(monkeypatch)

    def hook(cmd, conn, args):
        if cmd == 'info' and conn.host == A.host:
            vast.save_attached(A_MOVED)
            raise vast.ssh_failure(HOST_KEY_CHANGED, conn)

    page.hook = hook

    async def main():
        vast.save_attached(A)
        await page.open('/t-stale-test-error-183')
        assert not page.button("Forget this host's key")
        assert not [t for t in page.texts() if 'different host key' in t]
        assert any('root@1.1.1.9:40009' in t for t in page.texts())  # the card shows the new address

    asyncio.run(main())
