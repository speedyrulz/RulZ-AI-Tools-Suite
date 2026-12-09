"""HF Manager 1.8.4: a changed host key on an address the instance still uses stops the app. It does not go round it
through the instance's other ssh route (live test on a rental, 1.8.3: the direct route's key changed, the app moved to
vast's proxy without a word). An instance that really moved after a restart is still found at its new address.

No network, no ssh: ``vast.subprocess.run`` is faked per address, one level below ``Remote._run``, ``reconnect`` and
``reachable``, so those run for real."""

from __future__ import annotations

import asyncio
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulz_hf_manager import config, vast  # noqa: E402

HOST_KEY_CHANGED = (b'@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\r\n'
                    b'@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @\r\n'
                    b'Host key for [1.1.1.1]:40001 has changed and you have requested strict checking.\r\n'
                    b'Host key verification failed.\r\n')
SENTENCE = 'answered with a different host key than last time'

DIRECT_R = {'route': 'direct', 'host': '1.1.1.1', 'port': 40001}
PROXY_R = {'route': 'proxy', 'host': 'ssh4.vast.ai', 'port': 10111}
MOVED_R = {'route': 'direct', 'host': '1.1.1.9', 'port': 40009}  # the direct route after a restart
TITLE = 'A 111 - RTX'


def instance(*routes: dict, status: str = 'running', iid: int = 111, label: str = 'A') -> vast.Instance:
    """The instance as list_instances gives it (routes in the order vast.routes() makes them: direct, then proxy)."""
    return vast.Instance(id=iid, label=label, gpu='RTX', status=status, routes=[dict(r) for r in routes])


def conn(r: dict) -> vast.Conn:
    """The Conn the app makes for a route (attach_instance and reconnect build it like this)."""
    return vast.Conn(host=r['host'], port=r['port'], route=r['route'], instance_id=111, label=TITLE)


DIRECT, PROXY, MOVED = conn(DIRECT_R), conn(PROXY_R), conn(MOVED_R)
OTHER = vast.Conn(host='2.2.2.2', port=40002, route='direct', instance_id=222, label='B 222 - RTX')
INFO = {'gpus': ['RTX'], 'workspace': {'free': 1, 'total': 2}}


def addr(r: dict | vast.Conn) -> tuple[str, int]:
    return (r['host'], r['port']) if isinstance(r, dict) else (r.host, r.port)


class FakeSsh:
    """``subprocess.run`` for ssh, answering per address (host, port): 'ok', 'key-changed', 'refused', 'key-refused'
    or 'timeout', a dict of those per kind ({'probe': 'ok', 'helper': 'timeout'}), or a function that returns one
    when asked. ``calls`` records every contact
    as (kind, host, port): 'probe' is reachable's ``echo rulz-ok``, 'helper' is Remote._run piping the helper in. An
    address without an answer fails the test."""

    def __init__(self) -> None:
        self.answers: dict[tuple[str, int], str | dict[str, str]] = {}
        self.calls: list[tuple[str, str, int]] = []

    def __call__(self, cmd, input=None, timeout=None, **kw):  # noqa: A002  (subprocess.run's own name)
        port = int(cmd[cmd.index('-p') + 1])
        host = next(m.group(1) for a in cmd if (m := re.fullmatch(r'[\w.\-]+@([\w.\-]+)', str(a))))
        kind = 'probe' if cmd[-1] == 'echo rulz-ok' else 'helper' if input is not None else 'other'
        self.calls.append((kind, host, port))
        answer = self.answers.get((host, port))
        if isinstance(answer, dict):
            answer = answer.get(kind)
        if callable(answer):  # an answer that depends on the moment (e.g. on the saved host key)
            answer = answer()
        if answer is None:
            raise AssertionError(f'ssh to an address the test did not expect: {host}:{port}')
        if answer == 'timeout':
            raise subprocess.TimeoutExpired(cmd, timeout)
        if answer == 'ok':
            out = b'rulz-ok\n' if kind == 'probe' else b'{"gpus": ["RTX"], "workspace": {"free": 1, "total": 2}}\n'
            return subprocess.CompletedProcess(cmd, 0, out, b'')
        err = {'key-changed': HOST_KEY_CHANGED,
               'refused': f'ssh: connect to host {host} port {port}: Connection refused'.encode(),
               'key-refused': f'root@{host}: Permission denied (publickey).'.encode()}[answer]
        return subprocess.CompletedProcess(cmd, 255, b'', err)

    def hosts(self) -> list[str]:
        return [h for _, h, _ in self.calls]


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')


@pytest.fixture(autouse=True)
def ssh(monkeypatch) -> FakeSsh:
    fake = FakeSsh()
    monkeypatch.setattr(vast, 'ssh_exe', lambda: 'ssh')
    monkeypatch.setattr(vast.subprocess, 'run', fake)

    def no_popen(*a, **kw):
        raise AssertionError('a real ssh process was started')

    monkeypatch.setattr(vast.subprocess, 'Popen', no_popen)
    return fake


@pytest.fixture
def lookup(monkeypatch):
    """list_instances answering ``lookup.answer`` (a list, or an exception to raise); ``lookup.count`` counts calls."""
    class Lookup:
        answer: list | BaseException = []
        count = 0

    def list_instances():
        Lookup.count += 1
        if isinstance(Lookup.answer, BaseException):
            raise Lookup.answer
        return Lookup.answer

    monkeypatch.setattr(vast, 'list_instances', list_instances)
    return Lookup


# ---------------------------------------------------------------- the live case: the direct route's key changed

def test_changed_key_on_the_attached_route_stops_and_does_not_use_the_proxy(ssh, lookup):
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(PROXY): 'ok'})
    lookup.answer = [instance(DIRECT_R, PROXY_R)]
    vast.save_attached(DIRECT)
    rem = vast.Remote(DIRECT)
    with pytest.raises(vast.HostKeyChanged) as caught:
        rem.call('info')
    assert caught.value.conn == DIRECT
    assert vast.attached() == DIRECT and rem.conn == DIRECT
    assert ssh.calls == [('helper', '1.1.1.1', 40001)]  # the helper ran once; nothing probed, the proxy never
    assert lookup.count == 1  # looked up once: the instance still uses the address, so it did not move


def test_follow_stops_at_once_on_a_changed_key_and_does_not_use_the_proxy(monkeypatch, ssh, lookup):
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(PROXY): 'ok'})
    lookup.answer = [instance(DIRECT_R, PROXY_R)]
    streamed, sleeps = [], []
    monkeypatch.setattr(vast.time, 'sleep', sleeps.append)

    def stream(self, cmd, **args):  # Remote.stream runs ssh with Popen: faked per address here
        streamed.append(addr(self.conn))
        if addr(self.conn) == addr(DIRECT):
            raise vast.ssh_failure(HOST_KEY_CHANGED, self.conn)
        yield {'state': 'done', 'files_done': 1}

    monkeypatch.setattr(vast.Remote, 'stream', stream)
    vast.save_attached(DIRECT)
    with pytest.raises(vast.HostKeyChanged) as caught:
        vast.follow('job', conn=DIRECT)
    assert caught.value.conn == DIRECT
    assert streamed == [addr(DIRECT)] and ssh.calls == [] and sleeps == []  # proxy neither streamed nor probed
    assert vast.attached() == DIRECT


def test_follow_leaves_at_once_when_its_reconnect_finds_a_changed_key(monkeypatch, ssh, lookup):
    # The watch lost the connection (no key problem), and the reconnect's probe then meets a changed key: no more
    # tries (waiting never changes a key) and no way round it through the proxy.
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(PROXY): 'ok'})
    lookup.answer = [instance(DIRECT_R, PROXY_R)]
    streamed, sleeps = [], []
    monkeypatch.setattr(vast.time, 'sleep', sleeps.append)

    def stream(self, cmd, **args):
        streamed.append(addr(self.conn))
        if addr(self.conn) == addr(DIRECT):
            raise vast.VastError('Instance 111 stopped answering.')
        yield {'state': 'done', 'files_done': 1}

    monkeypatch.setattr(vast.Remote, 'stream', stream)
    with pytest.raises(vast.HostKeyChanged) as caught:
        vast.follow('job', conn=DIRECT)
    assert caught.value.conn == DIRECT
    assert streamed == [addr(DIRECT)] and ssh.calls == [('probe', '1.1.1.1', 40001)] and len(sleeps) == 1


def test_attach_stops_at_a_changed_key_and_does_not_try_the_proxy(ssh, lookup):
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(PROXY): 'ok'})
    inst = instance(DIRECT_R, PROXY_R)
    lookup.answer = [inst]
    with pytest.raises(vast.HostKeyChanged) as caught:
        vast.attach_instance(inst)
    e = caught.value
    assert e.conn == DIRECT
    assert str(e) == e.why and str(e).startswith('Could not reach the instance.\ndirect: ')
    assert SENTENCE in str(e) and 'press' not in str(e)  # no card with that button exists while attaching
    assert ssh.calls == [('helper', '1.1.1.1', 40001)]
    assert lookup.count == 1  # one fresh lookup before the routes; no nested reconnect (the loop tries every route)
    assert vast.attached() is None


def test_attach_lists_earlier_failures_and_stops_at_a_changed_key(ssh, lookup):
    ssh.answers.update({addr(DIRECT): 'refused', addr(PROXY): 'key-changed'})
    inst = instance(DIRECT_R, PROXY_R)
    lookup.answer = [inst]
    with pytest.raises(vast.HostKeyChanged) as caught:
        vast.attach_instance(inst)
    e = caught.value
    assert e.conn == PROXY
    lines = str(e).split('\n')
    assert lines[0] == 'Could not reach the instance.'
    assert lines[1].startswith('direct: Could not connect') and lines[2].startswith('proxy: ') and SENTENCE in lines[2]
    assert ssh.calls == [('helper', '1.1.1.1', 40001), ('helper', 'ssh4.vast.ai', 10111)]
    assert lookup.count == 1 and vast.attached() is None


def test_attach_saves_the_first_route_that_answers(ssh, lookup):
    ssh.answers.update({addr(DIRECT): 'timeout', addr(PROXY): 'ok'})
    inst = instance(DIRECT_R, PROXY_R)
    lookup.answer = [inst]
    got, info = vast.attach_instance(inst)
    assert got == PROXY and info == INFO and vast.attached() == PROXY
    assert ssh.calls == [('helper', '1.1.1.1', 40001), ('helper', 'ssh4.vast.ai', 10111)]
    assert lookup.count == 1


# ---------------------------------------------------------------- Attach from a list loaded earlier (stale)

def test_attach_uses_the_routes_of_a_fresh_lookup(ssh, lookup):
    # The page's list still has the old address; the instance moved since (restart).
    ssh.answers.update({addr(DIRECT): 'ok', addr(MOVED): 'ok', addr(PROXY): 'ok'})
    stale = instance(DIRECT_R)
    lookup.answer = [instance(MOVED_R, PROXY_R)]
    got, info = vast.attach_instance(stale)
    assert got == MOVED and info == INFO and vast.attached() == MOVED
    assert ssh.calls == [('helper', '1.1.1.9', 40009)]  # the old address never contacted
    assert lookup.count == 1


def test_attach_from_a_stale_list_does_not_stop_at_an_address_the_instance_left(ssh, lookup):
    # The old address went to another rental (a different key), but vast.ai no longer lists it for this instance.
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(MOVED): 'ok', addr(PROXY): 'ok'})
    stale = instance(DIRECT_R, PROXY_R)
    lookup.answer = [instance(MOVED_R, PROXY_R)]
    got, info = vast.attach_instance(stale)
    assert got == MOVED and vast.attached() == MOVED
    assert ssh.calls == [('helper', '1.1.1.9', 40009)]


@pytest.mark.parametrize('answer', [
    vast.VastError('Could not reach vast.ai: offline'),
    TimeoutError('The read operation timed out'),
    [],  # not found
    [instance(MOVED_R, iid=999)],  # only another instance
])
def test_attach_uses_the_given_routes_when_the_lookup_fails_or_misses(ssh, lookup, answer):
    ssh.answers.update({addr(DIRECT): 'ok', addr(MOVED): 'ok'})
    lookup.answer = answer
    got, info = vast.attach_instance(instance(DIRECT_R, PROXY_R))
    assert got == DIRECT and info == INFO and vast.attached() == DIRECT
    assert ssh.calls == [('helper', '1.1.1.1', 40001)] and lookup.count == 1


@pytest.mark.parametrize('fresh, message', [
    (instance(DIRECT_R, status='exited'), 'Instance 111 is exited: start it on vast.ai first.'),
    (instance(status='running'), 'Instance 111 has no ssh address yet'),
])
def test_attach_refuses_what_a_fresh_lookup_says(ssh, lookup, fresh, message):
    ssh.answers.update({addr(DIRECT): 'ok'})
    lookup.answer = [fresh]
    with pytest.raises(vast.VastError) as caught:
        vast.attach_instance(instance(DIRECT_R))
    assert str(caught.value).startswith(message)
    assert ssh.calls == [] and vast.attached() is None


def test_remote_without_reconnect_does_not_look_the_instance_up(ssh, lookup):
    ssh.answers.update({addr(DIRECT): 'refused', addr(PROXY): 'ok'})
    lookup.answer = [instance(DIRECT_R, PROXY_R)]
    with pytest.raises(vast.VastError, match='Could not connect'):
        vast.Remote(DIRECT, reconnect=False).call('info')
    assert lookup.count == 0 and ssh.calls == [('helper', '1.1.1.1', 40001)]


# ---------------------------------------------------------------- the proxy attached, its key changed

def test_changed_key_on_the_attached_proxy_does_not_use_the_direct_route(ssh, lookup):
    ssh.answers.update({addr(DIRECT): 'ok', addr(PROXY): 'key-changed'})
    lookup.answer = [instance(DIRECT_R, PROXY_R)]
    vast.save_attached(PROXY)
    with pytest.raises(vast.HostKeyChanged) as caught:
        vast.Remote(PROXY).call('info')
    assert caught.value.conn == PROXY
    assert ssh.calls == [('helper', 'ssh4.vast.ai', 10111)]
    assert vast.attached() == PROXY


# ---------------------------------------------------------------- the instance really moved

@pytest.mark.parametrize('attached_before, attached_after', [(DIRECT, MOVED), (OTHER, OTHER)])
def test_moved_instance_is_found_at_its_new_address(ssh, lookup, attached_before, attached_after):
    # 1.1.1.1:40001 went to another rental (a different key); the instance now lists 1.1.1.9:40009 and the proxy.
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(MOVED): 'ok', addr(PROXY): 'ok'})
    lookup.answer = [instance(MOVED_R, PROXY_R)]
    vast.save_attached(attached_before)
    rem = vast.Remote(DIRECT)
    assert rem.call('info') == INFO
    assert rem.conn == MOVED
    assert vast.attached() == attached_after  # saved only when it is the attached instance, as in 1.8.3
    assert ssh.calls == [('helper', '1.1.1.1', 40001), ('probe', '1.1.1.9', 40009), ('helper', '1.1.1.9', 40009)]


def test_follow_finds_a_moved_instance(monkeypatch, ssh, lookup):
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(MOVED): 'ok', addr(PROXY): 'ok'})
    lookup.answer = [instance(MOVED_R, PROXY_R)]
    streamed, sleeps = [], []
    monkeypatch.setattr(vast.time, 'sleep', sleeps.append)

    def stream(self, cmd, **args):
        streamed.append(addr(self.conn))
        if addr(self.conn) == addr(DIRECT):
            raise vast.ssh_failure(HOST_KEY_CHANGED, self.conn)
        yield {'state': 'done', 'files_done': 1}

    monkeypatch.setattr(vast.Remote, 'stream', stream)
    vast.save_attached(DIRECT)
    assert vast.follow('job', conn=DIRECT)['state'] == 'done'
    assert streamed == [addr(DIRECT), addr(MOVED)] and sleeps == []
    assert ssh.calls == [('probe', '1.1.1.9', 40009)] and vast.attached() == MOVED


@pytest.mark.parametrize('attached_before, attached_after', [(DIRECT, MOVED), (OTHER, OTHER)])
def test_moved_instance_whose_new_route_shows_a_changed_key_stops_there(ssh, lookup, attached_before,
                                                                        attached_after):
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(MOVED): 'key-changed', addr(PROXY): 'ok'})
    lookup.answer = [instance(MOVED_R, PROXY_R)]
    vast.save_attached(attached_before)
    with pytest.raises(vast.HostKeyChanged) as caught:
        vast.Remote(DIRECT).call('info')
    assert caught.value.conn == MOVED  # the candidate whose key changed, not passed over for the proxy
    assert ssh.calls == [('helper', '1.1.1.1', 40001), ('probe', '1.1.1.9', 40009)]
    # Round 2 (F3): the instance left 1.1.1.1:40001, so its address now is 1.1.1.9:40009: that becomes the attached
    # one, and "Forget this host's key" and the next call go there, never back to the old address (maybe another
    # rental by now). Not when the instance is only followed in the background.
    assert vast.attached() == attached_after


@pytest.mark.parametrize('routes, changed, attached_after', [
    ((MOVED_R, PROXY_R), MOVED, MOVED),  # 1.1.1.1:40001 no longer listed: moved, the new address is saved
    ((DIRECT_R, PROXY_R), PROXY, DIRECT),  # still listed (it only refused): the proxy's key changed, nothing saved
])
def test_a_refused_address_and_a_changed_key_on_another_route(ssh, lookup, routes, changed, attached_after):
    ssh.answers.update({addr(DIRECT): 'refused', addr(MOVED): 'key-changed', addr(PROXY): 'key-changed'})
    lookup.answer = [instance(*routes)]
    vast.save_attached(DIRECT)
    with pytest.raises(vast.HostKeyChanged) as caught:
        vast.Remote(DIRECT).call('info')
    assert caught.value.conn == changed
    assert vast.attached() == attached_after


@pytest.mark.parametrize('probe_answer', ['ok', 'key-changed'])
def test_a_late_reconnect_does_not_overwrite_a_newer_address(ssh, lookup, probe_answer):
    # Round 3 (R2): while this reconnect probes N, another tab reconnects the same instance to M and saves it.
    m = vast.Conn(host='1.1.1.7', port=40007, route='direct', instance_id=111, label=TITLE)

    def probe():
        vast.save_attached(m)
        return probe_answer

    ssh.answers.update({addr(DIRECT): 'key-changed', addr(MOVED): {'probe': probe, 'helper': 'ok'}})
    lookup.answer = [instance(MOVED_R, PROXY_R)]
    vast.save_attached(DIRECT)
    if probe_answer == 'ok':
        assert vast.Remote(DIRECT).call('info') == INFO
    else:
        with pytest.raises(vast.HostKeyChanged):
            vast.Remote(DIRECT).call('info')
    assert vast.attached() == m


# ---------------------------------------------------------------- "moved" needs positive evidence (round 2, F1)

@pytest.mark.parametrize('failing, listed', [
    (DIRECT, (PROXY_R,)),  # vast's row lost its public IP / port: the direct route is just missing, not moved
    (PROXY, (MOVED_R,)),  # the mirror: no proxy in the row
    (vast.Conn(host='1.1.1.1', port=40001, route='manual', instance_id=111, label=TITLE), (MOVED_R, PROXY_R)),
])
def test_a_changed_key_is_not_a_move_without_a_new_route_of_its_kind(ssh, lookup, failing, listed):
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(PROXY): 'key-changed', addr(MOVED): 'ok'})
    ssh.answers[addr(failing)] = 'key-changed'
    lookup.answer = [instance(*listed)]
    vast.save_attached(failing)
    rem = vast.Remote(failing)
    with pytest.raises(vast.HostKeyChanged) as caught:
        rem.call('info')
    assert caught.value.conn == failing and rem.conn == failing
    assert ssh.calls == [('helper', failing.host, failing.port)]  # nothing else contacted
    assert vast.attached() == failing and lookup.count == 1


# ---------------------------------------------------------------- fail closed: "moved" only from a good lookup

@pytest.mark.parametrize('answer', [
    vast.VastError('Could not reach vast.ai: offline'),
    TimeoutError('The read operation timed out'),  # a lookup that raises anything at all
    [],  # the instance is not on the account (any more)
    [instance(MOVED_R, PROXY_R, iid=999)],  # only another instance
    [instance(MOVED_R, PROXY_R, status='exited')],  # stopped
])
def test_changed_key_with_no_good_lookup_switches_nothing(ssh, lookup, answer):
    ssh.answers.update({addr(DIRECT): 'key-changed', addr(MOVED): 'ok', addr(PROXY): 'ok'})
    lookup.answer = answer
    vast.save_attached(DIRECT)
    rem = vast.Remote(DIRECT)
    with pytest.raises(vast.HostKeyChanged) as caught:
        rem.call('info')
    assert caught.value.conn == DIRECT and rem.conn == DIRECT
    assert ssh.calls == [('helper', '1.1.1.1', 40001)]
    assert vast.attached() == DIRECT and lookup.count == 1


def test_a_refused_connection_still_looks_for_another_route(ssh, lookup):
    # Unchanged from 1.8.3: only a changed host key stops; a route that does not answer is gone round.
    ssh.answers.update({addr(DIRECT): 'refused', addr(PROXY): 'ok'})
    lookup.answer = [instance(DIRECT_R, PROXY_R)]
    vast.save_attached(DIRECT)
    rem = vast.Remote(DIRECT)
    assert rem.call('info') == INFO
    assert rem.conn == PROXY and vast.attached() == PROXY
    assert ssh.calls == [('helper', '1.1.1.1', 40001), ('probe', '1.1.1.1', 40001), ('probe', 'ssh4.vast.ai', 10111),
                         ('helper', 'ssh4.vast.ai', 10111)]


def test_a_call_that_times_out_after_a_reconnect_is_a_plain_error(ssh, lookup):
    # The new address answers the probe, then the call itself runs out of time: a VastError naming the new address's
    # instance title (renamed on vast.ai meanwhile here), not a raw subprocess.TimeoutExpired.
    ssh.answers.update({addr(DIRECT): 'refused', addr(MOVED): {'probe': 'ok', 'helper': 'timeout'}})
    lookup.answer = [instance(MOVED_R, label='A2')]
    rem = vast.Remote(DIRECT)
    with pytest.raises(vast.VastError) as caught:
        rem.call('info', timeout=45)
    assert str(caught.value) == 'A2 111 - RTX (1.1.1.9:40009) did not answer within 45 s.'
    assert addr(rem.conn) == addr(MOVED)
    assert ssh.calls == [('helper', '1.1.1.1', 40001), ('probe', '1.1.1.9', 40009), ('helper', '1.1.1.9', 40009)]


# ---------------------------------------------------------------- reachable

@pytest.mark.parametrize('answer, result', [('ok', True), ('timeout', False), ('refused', False),
                                            ('key-refused', False)])
def test_reachable(ssh, answer, result):
    ssh.answers[addr(DIRECT)] = answer
    assert vast.reachable(DIRECT) is result
    assert ssh.calls == [('probe', '1.1.1.1', 40001)]


def test_reachable_raises_on_a_changed_host_key(ssh):
    ssh.answers[addr(DIRECT)] = 'key-changed'
    with pytest.raises(vast.HostKeyChanged) as caught:
        vast.reachable(DIRECT)
    assert caught.value.conn == DIRECT and SENTENCE in str(caught.value)


def test_reachable_without_an_ssh_program_is_false(monkeypatch, ssh):
    def missing():
        raise vast.VastError('No ssh program found.')

    monkeypatch.setattr(vast, 'ssh_exe', missing)
    assert vast.reachable(DIRECT) is False and ssh.calls == []


# ---------------------------------------------------------------- the message names the address

def test_changed_key_message_names_the_address_once():
    e = vast.ssh_failure(HOST_KEY_CHANGED, DIRECT)
    assert e.why.startswith(f'{TITLE} (1.1.1.1:40001) {SENTENCE}, so ssh stopped (nothing was sent).')
    assert str(e).count('1.1.1.1:40001') == 1 and e.why.count('1.1.1.1:40001') == 1
    assert "press Test on the attached instance on the vast.ai page, then \"Forget this host's key\"" in str(e) \
        and 'press' not in e.why
    manual = vast.Conn(host='1.1.1.1', port=40001)  # its title is the address already
    m = vast.ssh_failure(HOST_KEY_CHANGED, manual)
    assert m.why.startswith(f'root@1.1.1.1:40001 {SENTENCE}, so ssh stopped (nothing was sent).')
    assert str(m).count('1.1.1.1:40001') == 1


@pytest.mark.parametrize('conn, where', [
    (DIRECT, 'A 111 - RTX (1.1.1.1:40001)'),
    (vast.Conn(host='1.1.1.1', port=40001), 'root@1.1.1.1:40001'),
    (vast.Conn(host='1.1.1.1', port=40001, user='ubuntu'), 'ubuntu@1.1.1.1:40001'),
    # An exact check: port 4000 is not "already in" a title that holds 1.1.1.1:40001.
    (vast.Conn(host='1.1.1.1', port=4000, label='root@1.1.1.1:40001'), 'root@1.1.1.1:40001 (1.1.1.1:4000)'),
])
def test_where_names_the_address_once(conn, where):
    assert conn.where == where
    assert vast.ssh_failure(HOST_KEY_CHANGED, conn).why.startswith(f'{where} {SENTENCE}')


def test_a_time_out_names_the_address_once(monkeypatch):
    def run(self, payload, timeout=90):
        raise subprocess.TimeoutExpired('ssh', timeout)

    monkeypatch.setattr(vast.Remote, '_run', run)
    with pytest.raises(vast.VastError) as caught:
        vast.Remote(vast.Conn(host='1.1.1.1', port=40001)).call('info', timeout=30)
    assert str(caught.value) == 'root@1.1.1.1:40001 did not answer within 30 s.'
    with pytest.raises(vast.VastError) as caught:
        vast.Remote(DIRECT).call('info', timeout=30)
    assert str(caught.value) == 'A 111 - RTX (1.1.1.1:40001) did not answer within 30 s.'


# ---------------------------------------------------------------- round 2 (F3): the page after a move to a changed key

def _page(monkeypatch):
    """The vast.ai page harness of the 1.8.3 tests (NiceGUI test client, faked Remote, confirm and timers)."""
    from test_vast_183 import PageHarness
    return PageHarness(monkeypatch)


def _moved_to_a_changed_key(cmd_at_old):
    """A page hook: ``cmd_at_old`` at the old address finds the instance moved (reconnect saved the new address) and
    the new address answering with a changed host key, as the real reconnect does since round 2."""
    def hook(cmd, conn, args):
        if cmd == cmd_at_old and addr(conn) == addr(DIRECT):
            vast.save_attached(MOVED)
            raise vast.ssh_failure(HOST_KEY_CHANGED, MOVED)
    return hook


def _card_texts(page) -> list[str]:
    return [t for t in page.texts() if SENTENCE in t]


def _card_shows(page, address: str) -> bool:
    """Whether the attached card's address line is for ``address`` (``user@host:port (route) | GPU | ...``)."""
    return any(t.startswith(f'{address} (') for t in page.texts())


def _card_icons(page) -> list[str]:
    """The icons on the attached card: 'check_circle' (answers) or 'error'."""
    label = page.find(page.ui.label, lambda e: e.text.startswith('Attached: '))[0]
    row = label.parent_slot.parent.parent_slot.parent  # label -> its column -> the card's row
    return [e.props.get('name') for e in row.descendants() if isinstance(e, page.ui.icon)]


@pytest.mark.parametrize('cmd_at_old', ['info', 'jobs'])  # Test (the page's start), the transfer list's refresh
def test_a_changed_key_at_the_new_address_is_drawn_on_the_card(monkeypatch, cmd_at_old):
    page = _page(monkeypatch)
    page.hook = _moved_to_a_changed_key(cmd_at_old)

    async def main():
        vast.save_attached(DIRECT)
        await page.open(f'/t-moved-key-{cmd_at_old}-184')
        # The card shows the new address with the host-key error and the Forget button, not a green check.
        assert page.button("Forget this host's key")
        assert _card_shows(page, 'root@1.1.1.9:40009') and not _card_shows(page, 'root@1.1.1.1:40001')
        assert any('(1.1.1.9:40009)' in t for t in _card_texts(page))
        assert _card_icons(page) == ['error']

    asyncio.run(main())


def test_a_changed_key_at_another_route_gets_no_forget_button(monkeypatch, ssh):
    """Round 3 (R1), real Remote / reconnect / reachable: the attached direct route only refuses, vast.ai still lists
    it and the proxy, and the proxy answers with a changed key. Its message is shown on the direct route's card, but
    without Forget: that and the Test after it would act on the direct route, not on the proxy."""
    real_remote = vast.Remote
    page = _page(monkeypatch)
    monkeypatch.setattr(vast, 'Remote', real_remote)
    monkeypatch.setattr(vast, 'list_instances', lambda: [instance(DIRECT_R, PROXY_R)])
    ssh.answers.update({addr(DIRECT): 'refused', addr(PROXY): 'key-changed'})

    async def main():
        vast.save_attached(DIRECT)
        await page.open('/t-other-route-key-184')
        assert vast.attached() == DIRECT
        assert _card_shows(page, 'root@1.1.1.1:40001') and _card_icons(page) == ['error']
        assert any('(ssh4.vast.ai:10111)' in t for t in _card_texts(page))
        assert not page.button("Forget this host's key")

    asyncio.run(main())


def test_forget_after_a_move_to_a_changed_key_talks_to_the_new_address_only(monkeypatch, ssh):
    """End to end with the real Remote, reconnect and reachable (ssh faked per address): A attached, A shows a
    changed key, vast.ai lists the instance at N, N shows a changed key too. The card offers Forget for N; after it,
    Test goes to N, never back to A (maybe another rental by now), and never to the proxy."""
    real_remote = vast.Remote
    page = _page(monkeypatch)
    monkeypatch.setattr(vast, 'Remote', real_remote)
    monkeypatch.setattr(vast, 'list_instances', lambda: [instance(MOVED_R, PROXY_R)])
    known = vast.known_hosts_file(DIRECT)
    known.parent.mkdir(parents=True, exist_ok=True)
    known.write_text('saved keys of instance 111')
    # Until the key is forgotten both addresses show a changed key; then N (the instance) accepts us, and A (another
    # rental now) would take the new key but refuse ours.
    ssh.answers.update({addr(DIRECT): lambda: 'key-changed' if known.exists() else 'key-refused',
                        addr(MOVED): lambda: 'key-changed' if known.exists() else 'ok',
                        addr(PROXY): 'ok'})

    async def main():
        vast.save_attached(DIRECT)
        await page.open('/t-moved-key-forget-184')
        assert vast.attached() == MOVED
        assert page.button("Forget this host's key") and _card_icons(page) == ['error']
        assert _card_shows(page, 'root@1.1.1.9:40009')
        before = len(ssh.calls)
        assert ssh.calls[0] == ('helper', '1.1.1.1', 40001)
        await page.press(page.button("Forget this host's key"))
        assert [a[0] for a in page.asked] == ["Forget this host's key?"]
        assert not known.exists()
        after = ssh.calls[before:]
        assert after and all(host == '1.1.1.9' for _, host, _ in after)  # the Test went to N, never to A
        assert 'ssh4.vast.ai' not in ssh.hosts()
        assert not page.button("Forget this host's key") and page.errors == [] and _card_icons(page) == ['check_circle']
        assert _card_shows(page, 'root@1.1.1.9:40009') and vast.attached() == MOVED

    asyncio.run(main())
