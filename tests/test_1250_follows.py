"""HF Manager 1.25.0, followed transfers after a restart of the app: what is remembered, on which instance it is looked
for, and what is claimed about it. The instance is a stand-in; no network, no ssh."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest
from nicegui import Client, ui

from rulz_hf_manager import alerts, config, jobs, unfinished, vast
from rulz_hf_manager.jobs import Job, JobInterrupted, JobManager
from rulz_hf_manager.platform_utils import config_dir
from rulz_hf_manager.ui import common, follows, vast_page
import test_1180_kits_ui
from test_audit_1213_ui import vast_harness

A = vast.Conn(host='1.1.1.1', port=40001, route='direct', instance_id=111, label='A 111')
A_MOVED = vast.Conn(host='1.1.1.9', port=40009, route='proxy', instance_id=111, label='A 111')
B = vast.Conn(host='2.2.2.2', port=40002, route='direct', instance_id=222, label='B 222')
BY_HAND = vast.Conn(host='1.1.1.1', port=40001, route='direct')  # the address of A, typed in: no id
NOW = 1_700_000_000.0
START_AFTER = follows.START_AFTER  # as the app has it: the tests do not wait


def status(job_id: str, state: str = 'running', **more) -> dict:
    """As the helper says it; the clock is the instance's."""
    return {'id': job_id, 'state': state, 'title': job_id, 'created': NOW, 'started': NOW, 'files_total': 2,
            'files_done': 1, 'bytes_total': 100, 'bytes_done': 50, **more}


def done(job_id: str, seconds: float = 3600, **more) -> dict:
    return status(job_id, 'done', files_done=2, bytes_done=100, finished=NOW + seconds, dest='/workspace/models',
                  **more)


SAVE = {'direction': 'up', 'verified': 2, 'verified_at': NOW + 90, 'listed_at': NOW, 'target': 'u/r'}


class Instance:
    """Its transfers, and what was asked of which address."""

    def __init__(self, monkeypatch) -> None:
        self.jobs: dict[str, dict] = {}
        self.asked: list[tuple[str, str]] = []  # (command, host)
        self.fails: list[BaseException] = []  # what the next calls raise
        self.watch_fails: BaseException | None = None
        self.held = threading.Event()  # set: a running transfer ends its watch
        self.gate: threading.Event | None = None  # a call that waits for this
        world = self

        class Remote:
            def __init__(self, conn, reconnect=True):
                self.conn = conn

            def call(self, cmd, timeout=90, **args):
                world.asked.append((cmd, self.conn.host))
                if world.gate is not None:
                    world.gate.wait(10)
                if world.fails:
                    raise world.fails.pop(0)
                return {'jobs': [dict(st) for st in world.jobs.values()]}

            def stream(self, cmd, id, interval=2, timeout=900):  # noqa: A002
                world.asked.append((cmd, self.conn.host))
                if world.watch_fails is not None:
                    raise world.watch_fails
                yield dict(world.jobs[id])
                world.held.wait(10)
                yield dict(world.jobs[id])
        monkeypatch.setattr(vast, 'Remote', Remote)

    def end(self, *states: dict) -> None:
        for st in states:
            self.jobs[st['id']] = st
        self.held.set()


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setattr(jobs, 'manager', JobManager(store=unfinished.Store()))
    monkeypatch.setattr(follows, 'manager', jobs.manager)
    monkeypatch.setattr(follows, 'START_AFTER', 0)
    monkeypatch.setattr(follows, 'WAITS', (0.01,) * 5)
    monkeypatch.setattr(follows, '_again', False)
    monkeypatch.setattr(follows, '_blind', {})
    monkeypatch.setattr(alerts, '_alerts', type(alerts._alerts)(maxlen=alerts._alerts.maxlen))
    monkeypatch.setattr(config.get(), 'alerts', True)
    vast.save_attached(A)
    box = Instance(monkeypatch)
    yield box
    box.held.set()
    if box.gate is not None:
        box.gate.set()
    vast.save_attached(None)


def note(job_id: str, conn: vast.Conn = A, saves: bool = False, age: float = 600, title: str = '') -> None:
    """Followed by an earlier run of the app."""
    jobs.manager.store.put_follow(
        follows._note(conn, job_id, title or f'To vast.ai: {job_id}', saves, time.time() - age))


def remembered() -> list[str]:
    return sorted(f['id'] for f in jobs.manager.store.follows().values())


def cards() -> list[tuple[str, str, str]]:
    return [(j.title, j.status, j.message) for j in jobs.manager.jobs]


async def until(what, limit: float = 10) -> None:
    end = time.monotonic() + limit
    while not what():
        assert time.monotonic() < end, 'waited too long'
        await asyncio.sleep(0.005)


async def ended() -> None:
    await until(lambda: jobs.manager.jobs and not jobs.manager.active_count)
    await asyncio.sleep(0.02)


# ---------------------------------------------------------------- following, and what is remembered of it

def test_a_follow_is_remembered_until_its_outcome_is_known(world):
    async def main():
        world.jobs['t1'] = status('t1')
        job = follows.start('t1', 'To vast.ai: x', A, False)
        assert follows.running(A, 't1') is job and follows.running(A_MOVED, 't1') is job
        assert follows.running(B, 't1') is None is follows.running(BY_HAND, 't1')
        (f,) = jobs.manager.store.follows().values()
        assert {k: v for k, v in f.items() if k != 'since'} == {
            'kind': 'send', 'id': 't1', 'title': 'To vast.ai: x', 'instance': 111, 'host': None, 'port': None,
            'user': None}
        await until(lambda: job.progress == 0.5)
        world.end(done('t1'))
        await ended()
        assert job.status == 'done' and remembered() == []
        assert [a['kind'] for a in alerts.recent()] == ['ok']
    asyncio.run(main())


@pytest.mark.parametrize('st, status_, kinds', [
    (status('t1', 'error', error='No space left', finished=NOW + 5), 'error', ['error']),
    (status('t1', 'cancelled', finished=NOW + 500), 'cancelled', [])])
def test_a_failed_and_a_cancelled_one_are_forgotten_too(world, st, status_, kinds):
    async def main():
        world.end(st)
        job = follows.start('t1', 'To vast.ai: x', A, False)
        await ended()
        assert job.status == status_ and remembered() == [] and [a['kind'] for a in alerts.recent()] == kinds
    asyncio.run(main())


def test_a_lost_connection_claims_no_failure_and_the_follow_is_kept(world):
    world.watch_fails = vast.KeyRefused('The instance refused the key.')

    async def main():
        job = follows.start('t1', 'To vast.ai: x', A, False)
        await ended()
        assert (job.status, job.message) == ('interrupted', follows.NOT_REACHED) and job.error is None or not job.error
        assert 'refused the key' in job.detail and alerts.recent() == [] and remembered() == ['t1']
        jobs.manager.dismiss(job)  # the user is done with it
        assert remembered() == [] and jobs.manager.jobs == []
    asyncio.run(main())


def test_clear_finished_forgets_what_was_lost_but_not_what_runs(world):
    async def main():
        world.jobs['t2'] = status('t2')
        running = follows.start('t2', 'To vast.ai: y', A, False)
        await until(lambda: running.progress)
        world.watch_fails = vast.KeyRefused('no')
        lost = follows.start('t1', 'To vast.ai: x', A, False)
        await until(lambda: not lost.active)
        jobs.manager.clear_finished()
        assert jobs.manager.jobs == [running] and remembered() == ['t2']
        world.end(done('t2'))
        await ended()
    asyncio.run(main())


def test_the_alert_goes_by_the_transfers_own_time(world):
    """A quick one that a follow lasted long for gets none, a long one that was followed for a moment gets it."""
    async def main():
        note('quick', age=9000)
        note('long', age=20)
        world.end(done('quick', 5), done('long', 45))
        await follows._ask_again()
        await ended()
        assert [a['text'] for a in alerts.recent()] == ['To vast.ai: long']
        assert {j.title: j.elapsed for j in jobs.manager.jobs} == {'To vast.ai: quick': 5, 'To vast.ai: long': 45}
    asyncio.run(main())


# ---------------------------------------------------------------- the connection goes while the app runs

def lose_sight(monkeypatch, *why: BaseException, seen: bool = True) -> None:
    """The next follows lose their transfer, after a first status of it when ``seen``."""
    left, real = list(why), vast.follow

    def follow(job_id, job=None, conn=None):
        if not left:
            return real(job_id, job, conn)
        if seen:
            vast.report(job, status(job_id))
        raise left.pop(0)
    monkeypatch.setattr(vast, 'follow', follow)


TIMEOUT = vast.VastError('Connection timed out')


def test_a_follow_that_lost_its_connection_is_taken_up_again_without_a_page(world, monkeypatch):
    lose_sight(monkeypatch, TIMEOUT, TIMEOUT)

    async def main():
        world.end(done('t1'), done('t2', **SAVE, left_out={'linked': {'count': 1, 'names': ['a']}}))
        world.gate = threading.Event()
        world.fails = [TIMEOUT]
        lost = [follows.start('t1', 'To vast.ai: x', A, False), follows.start('t2', 'From vast.ai: y', A, True)]
        await until(lambda: world.asked and not any(j.active for j in lost))
        await asyncio.sleep(0.02)
        assert [(j.status, j.message) for j in lost] == [('interrupted', follows.NOT_REACHED)] * 2
        assert alerts.recent() == [] and remembered() == ['t1', 't2']
        assert len([t for t in asyncio.all_tasks() if t.get_name() == 'follows']) == 1  # one round of tries for both
        world.gate.set()
        await until(lambda: not remembered())
        await ended()
        assert world.asked == [('jobs', '1.1.1.1')] * 2
        assert sorted(state for _t, state, _m in cards()) == ['done', 'done']  # in the place of the lost ones
        assert sorted(a['kind'] for a in alerts.recent()) == ['ok', 'warning']
    asyncio.run(main())


def test_the_tries_end_and_leave_the_card_as_it_is(world, monkeypatch):
    lose_sight(monkeypatch, TIMEOUT)

    async def main():
        world.fails = [TIMEOUT] * 20
        job = follows.start('t1', 'To vast.ai: x', A, False)
        await until(lambda: len(world.asked) == 6)
        await asyncio.sleep(0.1)
        assert len(world.asked) == 6 and jobs.manager.jobs == [job] and remembered() == ['t1']
        assert job.message == follows.NOT_REACHED and alerts.recent() == []
    asyncio.run(main())


@pytest.mark.parametrize('why, seen', [
    (vast.KeyRefused('no'), True), (vast.HostKeyChanged('Another host key.', A), False)])
def test_what_waiting_does_not_change_is_not_asked_again(world, monkeypatch, why, seen):
    lose_sight(monkeypatch, why, seen=seen)

    async def main():
        follows.start('t1', 'To vast.ai: x', A, False)
        await ended()
        await asyncio.sleep(0.05)
        assert world.asked == [] and remembered() == ['t1']
    asyncio.run(main())


def test_one_lost_before_its_first_status_is_taken_up_again(world, monkeypatch):
    lose_sight(monkeypatch, TIMEOUT, seen=False)

    async def main():
        world.end(done('t1'))
        follows.start('t1', 'To vast.ai: x', A, False)
        await until(lambda: not remembered())
        await ended()
        assert [state for _t, state, _m in cards()] == ['done'] and not follows._blind
    asyncio.run(main())


def test_a_clock_that_stands_still_or_goes_back_loses_no_transfer(world, monkeypatch):
    """Those of Windows move in steps of 16 ms, and the time of day can be set back while the app runs."""
    lose_sight(monkeypatch, TIMEOUT, seen=False)

    async def main():
        world.end(done('t1'))
        job = follows.start('t1', 'To vast.ai: x', A, False)
        job.created += 3600
        await until(lambda: not remembered())
        await ended()
        assert [state for _t, state, _m in cards()] == ['done']
    asyncio.run(main())


def test_one_that_can_never_be_watched_is_left_alone_after_a_few_rounds(world, monkeypatch):
    lose_sight(monkeypatch, *[TIMEOUT] * 50, seen=False)

    async def main():
        world.jobs = {'t1': status('t1')}  # the instance lists it as running, and that is all
        follows.start('t1', 'To vast.ai: x', A, False)
        await until(lambda: len(world.asked) >= follows.BLIND)
        await asyncio.sleep(0.2)
        assert world.asked == [('jobs', '1.1.1.1')] * follows.BLIND and remembered() == ['t1']
        assert [state for _t, state, _m in cards()] == ['interrupted'] and alerts.recent() == []
    asyncio.run(main())


def test_one_lost_while_the_tries_for_another_run_gets_all_of_them(world, monkeypatch):
    lose_sight(monkeypatch, TIMEOUT, TIMEOUT)

    async def main():
        world.fails = [TIMEOUT] * 40
        follows.start('t1', 'To vast.ai: x', A, False)
        await until(lambda: len(world.asked) == 4)
        before = len(world.asked)
        follows.start('t2', 'To vast.ai: y', A, False)
        await until(lambda: follows._asking.done())
        assert len(world.asked) - before >= len(follows.WAITS) + 1
    asyncio.run(main())


@pytest.mark.parametrize('clock_off', [0, -3600])
def test_one_lost_while_the_instance_answers_is_asked_for_again(world, monkeypatch, clock_off):
    """The answer may be older than that follow, so it is not used for it, whatever the time of day says; but the round
    goes on."""
    lose_sight(monkeypatch, TIMEOUT)

    async def main():
        world.end(done('t1'), done('t2'))
        note('t2')
        world.gate = threading.Event()
        follows.begin()
        await until(lambda: world.asked)
        lost = follows.start('t1', 'To vast.ai: x', A, False)
        lost.created += clock_off
        await until(lambda: lost.status == 'interrupted')
        await asyncio.sleep(0.02)
        world.gate.set()
        await until(lambda: not remembered())
        await ended()
        assert len(world.asked) == 2 and sorted(state for _t, state, _m in cards()) == ['done', 'done']
    asyncio.run(main())


# ---------------------------------------------------------------- after a restart

def test_the_app_wires_it_up(monkeypatch):
    from nicegui import app

    from rulz_hf_manager import main
    from rulz_hf_manager.ui import browser, dashboard, settings_page, theme  # noqa: F401  (their own hooks)
    started: list = []
    monkeypatch.setattr(jobs.manager, 'on_restored', None)
    monkeypatch.setattr(app, 'on_startup', started.append)
    monkeypatch.setattr(app, 'on_shutdown', lambda fn: None)
    monkeypatch.setattr(app, 'add_middleware', lambda *a, **kw: None)
    monkeypatch.setattr(ui, 'run', lambda **kw: None)
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(main, 'choose_port', lambda port, *a: ('start', port))
    monkeypatch.setattr(main, '_port_free', lambda host, port: True)
    main.main(['--no-browser'])
    assert jobs.manager.on_restored is follows.begin and jobs.manager.restore in started


def test_the_window_comes_first(world, monkeypatch):
    assert START_AFTER >= 1
    monkeypatch.setattr(follows, 'START_AFTER', 0.3)

    async def main():
        note('t1')
        world.end(done('t1'))
        follows.begin()
        await asyncio.sleep(0.1)
        assert world.asked == []
        await until(lambda: world.asked)
        await ended()
    asyncio.run(main())


def test_the_start_uses_no_list_that_a_page_read_before(world):
    async def main():
        note('t1')
        await asyncio.to_thread(vast.shared_jobs, A)  # without it
        world.end(done('t1'))
        await follows._ask_again()
        await ended()
        assert world.asked == [('jobs', '1.1.1.1')] * 2 and cards()[0][1] == 'done'
    asyncio.run(main())


def test_following_again_does_not_make_an_entry_younger(world):
    """Else one that never gets its answer would stay for ever. What it is (a send, a save) stays too."""
    def entries() -> list[dict]:
        return sorted(jobs.manager.store.follows().values(), key=lambda f: f['id'])

    async def main():
        note('t1', age=9000)
        note('t2', age=8000, saves=True)
        before = entries()
        world.fails = [TIMEOUT] * 6
        await follows._ask_again()  # not reached
        await ended()
        assert entries() == before
        await asyncio.sleep(0.02)
        world.jobs.update(t1=status('t1'), t2=status('t2'))
        follows.heard(A, list(world.jobs.values()), time.perf_counter())  # and followed again
        assert entries() == before and jobs.manager.active_count == 2
        world.end(done('t1'), done('t2'))
        await ended()
    asyncio.run(main())


def test_all_are_asked_for_in_one_call_and_each_gets_its_true_outcome(world):
    async def main():
        note('running')
        note('fine')
        note('broken')
        note('stopped')
        note('gone')
        note('saved', saves=True, title='From vast.ai: out')
        note('elsewhere', B)
        world.jobs['running'] = status('running')
        for st in (done('fine'), status('broken', 'error', error='No space left', finished=NOW + 5), status('nobody'),
                   status('stopped', 'stopped', error='The transfer process ended unexpectedly.'),
                   done('saved', 90, **SAVE, left_out={'linked': {'count': 1, 'names': ['a']}})):
            world.jobs[st['id']] = st
        await follows._ask_again()
        await until(lambda: jobs.manager.active_count == 1)
        await asyncio.sleep(0.02)
        assert world.asked == [('jobs', '1.1.1.1'), ('watch', '1.1.1.1')]
        got = {title: (state, message) for title, state, message in cards()}
        assert got['To vast.ai: running'][0] == 'running' and len(got) == 6
        assert got['To vast.ai: fine'] == ('done', '2/2 files') and got['To vast.ai: broken'][0] == 'error'
        assert got['To vast.ai: stopped'][0] == 'error'
        assert got['To vast.ai: gone'] == ('interrupted', 'The instance does not know this transfer any more.')
        assert got['From vast.ai: out'][0] == 'done' and 'NOT saved' in got['From vast.ai: out'][1]
        said = sorted((a['title'], a['text'].split(':')[1].strip()) for a in alerts.recent())
        assert said == [('Some files were NOT saved', 'out'), ('Transfer failed', 'broken'),
                        ('Transfer failed', 'stopped'), ('Transfer finished', 'fine')]
        assert remembered() == ['elsewhere', 'running']
        # Each alert comes once: what is heard again starts nothing.
        follows.heard(A, list(world.jobs.values()), time.perf_counter())
        await follows._ask_again()
        assert len(jobs.manager.jobs) == 6 and len(alerts.recent()) == 4
        world.end(done('running'))
        await ended()
        assert len(alerts.recent()) == 5 and remembered() == ['elsewhere']
    asyncio.run(main())


@pytest.mark.parametrize('attached', [None, B, BY_HAND])
def test_on_another_instance_nothing_is_asked_and_the_entries_wait(world, attached):
    async def main():
        note('t1')
        vast.save_attached(attached)
        await follows._ask_again()
        if attached is not None:
            follows.heard(attached, [done('t1')], time.perf_counter())  # it even has one of that name
        assert world.asked == [] and jobs.manager.jobs == [] and remembered() == ['t1']
        # A list of the instance that comes when another one is attached already is not used either.
        follows.heard(A, [done('t1')], time.perf_counter())
        assert jobs.manager.jobs == [] and remembered() == ['t1']
    asyncio.run(main())


@pytest.mark.parametrize('listed', [[], [done('t1')]])
def test_a_late_list_of_the_instance_before_says_nothing_about_this_one(world, listed):
    async def main():
        note('t1')
        follows.heard(B, listed, time.perf_counter())  # A is attached by now
        assert jobs.manager.jobs == [] and remembered() == ['t1']
    asyncio.run(main())


def test_an_instance_without_an_id_is_known_by_its_whole_address(world):
    note('t1', BY_HAND)
    moved = vast.Conn(host='1.1.1.1', port=40002, route='direct')
    for conn, count in ((A, 0), (moved, 0), (B, 0), (BY_HAND, 1)):
        assert len(follows._waiting(conn)) == count, conn


def test_the_same_instance_attached_again_later_at_a_new_port(world):
    async def main():
        note('t1')
        vast.save_attached(None)
        await follows._ask_again()
        vast.save_attached(A_MOVED)
        world.end(done('t1'))
        follows.heard(A_MOVED, [status('t1')], time.perf_counter())
        await ended()
        assert world.asked == [('watch', '1.1.1.9')] and cards()[0][1] == 'done' and remembered() == []
    asyncio.run(main())


def test_an_instance_that_is_off_is_asked_a_few_times_then_the_card_says_so(world):
    async def main():
        note('t1')
        note('t2')
        world.fails = [vast.VastError('Connection timed out')] * 6
        await follows._ask_again()
        await ended()
        assert world.asked == [('jobs', '1.1.1.1')] * 6
        assert {(state, message) for _t, state, message in cards()} == {
            ('interrupted', 'The instance could not be reached. Look on the vast.ai page.')}
        assert alerts.recent() == [] and remembered() == ['t1', 't2']  # the next answer of it tells
        await asyncio.sleep(0.02)
        world.end(done('t1'), done('t2'))
        follows.heard(A, list(world.jobs.values()), time.perf_counter())
        assert len(jobs.manager.jobs) == 2  # in the place of the interrupted ones
        await ended()
        assert {state for _t, state, _m in cards()} == {'done'} and len(alerts.recent()) == 2 and not remembered()
    asyncio.run(main())


def test_the_waits_grow_and_are_about_ten_minutes_with_the_tries():
    assert list(follows.WAITS) == sorted(follows.WAITS) and 6 * 60 <= sum(follows.WAITS) <= 10 * 60


def test_it_answers_on_a_later_try(world):
    async def main():
        note('t1')
        world.fails = [vast.VastError('Connection timed out')] * 2
        world.end(done('t1'))
        await follows._ask_again()
        await ended()
        assert len(world.asked) == 3 and cards()[0][1] == 'done' and len(jobs.manager.jobs) == 1
    asyncio.run(main())


@pytest.mark.parametrize('why', [vast.KeyRefused('The key was refused.'), vast.HostKeyChanged('Another host key.', A)])
def test_a_refused_or_changed_key_is_not_tried_again(world, why):
    async def main():
        note('t1')
        world.fails = [why] * 6
        await follows._ask_again()
        await ended()
        assert len(world.asked) == 1 and cards()[0][1] == 'interrupted' and remembered() == ['t1']
        assert alerts.recent() == []
    asyncio.run(main())


@pytest.mark.parametrize('then', [None, B])
def test_detached_or_another_one_attached_between_the_tries(world, monkeypatch, then):
    monkeypatch.setattr(follows, 'WAITS', (0.1,) * 5)

    async def main():
        note('t1')
        world.fails = [vast.VastError('Connection timed out')] * 6
        task = asyncio.ensure_future(follows._ask_again())
        await until(lambda: world.asked)
        vast.save_attached(then)
        await task
        assert world.asked == [('jobs', '1.1.1.1')] and jobs.manager.jobs == [] and remembered() == ['t1']
    asyncio.run(main())


def test_another_one_attached_while_the_first_is_being_asked(world):
    async def main():
        note('t1')
        world.gate = threading.Event()
        world.jobs['t1'] = done('t1')
        task = asyncio.ensure_future(follows._ask_again())
        await until(lambda: world.asked)
        vast.save_attached(B)
        world.gate.set()
        await task
        assert jobs.manager.jobs == [] and remembered() == ['t1']
    asyncio.run(main())


def test_a_page_that_opens_at_the_same_moment_makes_no_second_follow(world):
    async def main():
        note('t1')
        world.jobs['t1'] = status('t1')
        world.gate = threading.Event()
        task = asyncio.ensure_future(follows._ask_again())
        await until(lambda: world.asked)
        follows.heard(A, [status('t1')], time.perf_counter())  # tab 1, tab 2
        follows.heard(A, [status('t1')], time.perf_counter())
        world.gate.set()
        await task
        assert len(jobs.manager.jobs) == 1
        await until(lambda: jobs.manager.jobs[0].progress)
        world.end(done('t1'))
        await ended()
        assert len(jobs.manager.jobs) == 1 and len(alerts.recent()) == 1
        assert [cmd for cmd, _h in world.asked] == ['jobs', 'watch']
    asyncio.run(main())


def test_a_list_shared_between_tabs_says_when_it_was_asked_for(world, monkeypatch):
    """Not when it came: a call can take a minute, and a transfer that began meanwhile is not in it."""
    began, call, before = [], vast.Remote.call, time.perf_counter()
    monkeypatch.setattr(vast.Remote, 'call', lambda *a, **kw: began.append(time.perf_counter()) or call(*a, **kw))
    first = vast.shared_jobs(A, fresh=True)
    assert before <= first['asked'] <= began[0] and vast.shared_jobs(A)['asked'] == first['asked']
    assert world.asked == [('jobs', '1.1.1.1')]  # the second one was shared
    world.watch_fails = vast.KeyRefused('no')

    async def main():
        job = follows.start('t1', 'To vast.ai: x', A, False)
        await ended()
        for asked in (vast.shared_jobs(A)['asked'], float('-inf')):
            follows.heard(A, [], asked)
            assert jobs.manager.jobs == [job] and remembered() == ['t1']
    asyncio.run(main())


def test_a_list_from_before_a_follow_says_nothing_about_it(world):
    """The page asked for the list, a send started and lost its connection, then the list came: not "unknown"."""
    world.watch_fails = vast.KeyRefused('no')

    async def main():
        asked = time.perf_counter() - 5
        job = follows.start('t1', 'To vast.ai: x', A, False)
        await ended()
        follows.heard(A, [], asked)
        assert jobs.manager.jobs == [job] and job.message == follows.NOT_REACHED and remembered() == ['t1']
        await asyncio.sleep(0.05)
        follows.heard(A, [], time.perf_counter())
        await ended()
        assert [j.message for j in jobs.manager.jobs] == [follows.UNKNOWN] and remembered() == []
    asyncio.run(main())


def test_a_retry_on_the_instance_is_followed_anew_and_the_failed_card_stays(world):
    async def main():
        world.end(status('t1', 'error', error='No space left', finished=NOW + 5))
        follows.start('t1', 'To vast.ai: x', A, False)
        await ended()
        world.jobs['t1'] = done('t1', 60)
        follows.start('t1', 'To vast.ai: x', A, False)
        await ended()
        assert [state for _t, state, _m in cards()] == ['done', 'error']
        assert [a['kind'] for a in alerts.recent()] == ['error', 'ok']
    asyncio.run(main())


def test_forgetting_it_on_the_instance_forgets_it_here(world):
    world.watch_fails = vast.KeyRefused('no')

    async def main():
        follows.start('t1', 'To vast.ai: x', A, False)
        await ended()
        follows.forget(A, 't1')
        assert jobs.manager.jobs == [] and remembered() == []
    asyncio.run(main())


def test_a_slow_instance_holds_up_neither_the_loop_nor_the_workers(world):
    async def main():
        note('t1')
        world.gate = threading.Event()
        before = time.monotonic()
        follows.begin()
        await until(lambda: world.asked)
        assert not any(t.name.startswith('asyncio_') and t.is_alive() for t in threading.enumerate())  # its own thread
        assert time.monotonic() - before < 5
        assert all(t.daemon for t in threading.enumerate() if t.name == 'follows')  # the end of the app waits for none
        world.end(done('t1'))
        world.gate.set()
        await ended()
    asyncio.run(main())


def test_an_outcome_that_comes_while_the_app_closes_is_told_at_the_next_start(world):
    async def main():
        world.jobs['t1'] = status('t1')
        job = follows.start('t1', 'To vast.ai: x', A, False)
        await until(lambda: job.progress)
        assert not job.works_here  # Quit does not ask because of it, and it keeps nothing awake
        jobs.manager._closing = True
        world.end(done('t1'))
        await ended()
        assert remembered() == ['t1']
    asyncio.run(main())


def test_the_start_of_the_app_does_it_once_the_file_is_read(world):
    """Two runs of the app, with the real file."""
    async def first():
        manager = jobs.manager
        await manager.restore()
        world.jobs['t1'] = status('t1')
        job = follows.start('t1', 'To vast.ai: x', A, False)
        await until(lambda: job.progress)
        await asyncio.to_thread(manager.store.close, 10)
        manager._closing = True
        world.end(done('t1'))
        await ended()  # its thread must not go on in the second run, as it could not in another process

    async def second():
        manager = JobManager(store=unfinished.Store())
        jobs.manager = follows.manager = manager
        manager.on_restored = follows.begin
        await manager.restore()
        await until(lambda: manager.jobs)
        await ended()
        assert cards()[0][:2] == ('To vast.ai: x', 'done') and len(alerts.recent()) == 1
        await asyncio.to_thread(manager.store.close, 10)
    asyncio.run(first())
    follows._following.clear()
    alerts._alerts.clear()
    asyncio.run(second())
    assert 'follows' not in json.loads((config_dir() / 'transfers.json').read_text('utf-8'))


# ---------------------------------------------------------------- the vast.ai page

def test_the_page_follows_again_with_the_lists_it_reads(monkeypatch, world):
    """Attached or tested again later, or the page opened: no second follow, whichever tab, and none for the page's own
    buttons (follow_job is not even called)."""
    page = vast_harness(monkeypatch)
    page.jobs = [done('t1'), status('t2', 'error', error='No space left', finished=NOW + 9)]

    async def main():
        note('t1')
        note('t3', B)
        for n in range(2):
            await page.open(f'/t-1250-{n}')
            await ended()
        assert [card[:2] for card in cards()] == [('To vast.ai: t1', 'done')]
        assert len(alerts.recent()) == 1 and page.follows == []
        assert remembered() == ['t3']
    asyncio.run(main())


def test_attached_or_tested_again_later_the_page_catches_up(monkeypatch, world):
    """With the list that comes along with the instance's info: no other list is read."""
    monkeypatch.setattr(vast, 'api_key', lambda: 'k')
    inst = vast.Instance(id=111, status='running', label='Instance 111 - A',
                         routes=[{'route': 'direct', 'host': '1.1.1.1', 'port': 40001}])
    page = vast_harness(monkeypatch)
    monkeypatch.setattr(vast, 'list_instances', lambda: [inst])

    async def main():
        await page.open('/t-1250-later')
        page.hook = lambda cmd, conn, args: {'gpus': ['RTX'], 'jobs': page.jobs} if cmd == 'info' else None
        monkeypatch.setattr(vast, 'attach_instance', lambda inst: vast.attach_manual(A))
        page.calls.clear()
        for n, press in enumerate((['Test'], ['Detach', 'Attach'])):
            note(f't{n}')
            page.jobs = [done(f't{n}')]
            for text in press:
                await page.press(page.button(text))
            await ended()
            assert cards()[0][:2] == (f'To vast.ai: t{n}', 'done') and remembered() == []
        assert not [c for c in page.calls if c[0] == 'jobs']
    asyncio.run(main())


@pytest.mark.parametrize('kept', [False, True])  # it came along with the answer to Test or Attach
def test_a_list_another_tab_read_a_moment_ago_says_nothing_about_a_newer_follow(monkeypatch, world, kept):
    page = vast_harness(monkeypatch)
    page.jobs = [status('other')]
    lose_sight(monkeypatch, vast.KeyRefused('no'))

    async def main():
        await page.open('/t-1250-shared')
        if kept:
            vast.keep_jobs(A, time.monotonic(), [status('other')])
            assert 'asked' not in vast.shared_jobs(A)
        job = follows.start('t1', 'To vast.ai: x', A, False)
        await ended()
        refresh = next(cb for cb in page.repeating if getattr(cb, '__name__', '') == 'auto_refresh')
        read = len(page.calls)
        with page.client:
            await refresh()
        assert len(page.calls) == read  # the shared list, from before the follow
        assert jobs.manager.jobs == [job] and job.message == follows.NOT_REACHED and remembered() == ['t1']
    asyncio.run(main())


def test_removed_on_the_page_it_is_forgotten_here(monkeypatch, world):
    page = vast_harness(monkeypatch)
    page.jobs = [done('t1')]
    lose_sight(monkeypatch, vast.KeyRefused('no'))
    monkeypatch.setattr(vast, 'forget_transfer', lambda job_id, conn: page.jobs.clear())

    async def main():
        await page.open('/t-1250-forget')
        follows.start('t1', 'To vast.ai: x', A, False)
        await ended()
        (button,) = page.find(ui.button, lambda e: e.props.get('icon') == 'delete_outline')
        monkeypatch.setattr(follows, 'heard', lambda *a: None)  # the list read after it is not what does it
        await page.press(button)
        assert jobs.manager.jobs == [] and remembered() == []
    asyncio.run(main())


# ---------------------------------------------------------------- the tab is closed before the start has its answer

def closes_its_tab(page, answer=None):
    def call(*args, **kw):
        page.client._deleted = True
        return answer
    return call


def test_a_send_whose_tab_was_closed_is_followed(monkeypatch, world):
    dialog = test_1180_kits_ui.World(monkeypatch)
    lose_sight(monkeypatch, vast.KeyRefused('no'))  # (it stays as it is)

    async def main():
        task = await dialog.send_plain(vast.Source('model', 'u/a'))
        monkeypatch.setattr(vast, 'start_transfer', closes_its_tab(dialog.page, {'id': 't1'}))
        await dialog.press(dialog.button('Send'))
        await asyncio.wait_for(task, 5)
        await ended()
        assert dialog.page.follows == [] and remembered() == ['t1']
        assert [title for title, _s, _m in cards()] == ['To vast.ai: u/a (whole model)']
    asyncio.run(main())


@pytest.mark.parametrize('st, title, saves', [
    (status('t1', 'error', error='x'), 'To vast.ai: t1', False),
    (status('t1', 'error', error='x', direction='up'), 'From vast.ai: t1', True)])
def test_a_retry_whose_tab_was_closed_is_followed(monkeypatch, world, st, title, saves):
    page = vast_harness(monkeypatch)
    page.jobs = [st]
    lose_sight(monkeypatch, vast.KeyRefused('no'))  # (it stays as it is)
    monkeypatch.setattr(vast, 'retry_transfer', closes_its_tab(page))
    monkeypatch.setattr(vast, 'retry_upload', closes_its_tab(page))
    monkeypatch.setattr(vast, 'upload_token_problem', lambda: (None, ''))

    async def main():
        await page.open('/t-1250-retry')
        await page.press(page.button('Retry'))
        await ended()
        assert [card[0] for card in cards()] == [title] and page.follows == []
        assert [f['kind'] == 'save' for f in jobs.manager.store.follows().values()] == [saves]
    asyncio.run(main())


def test_a_closed_tab_starts_no_second_follow(world):
    async def main():
        world.jobs['t1'] = status('t1')
        client = Client(ui.page('/t-1250-closed'))
        client._deleted = True
        for _ in range(2):
            vast_page.follow_started(client, 't1', 'To vast.ai: x', A)
        assert len(jobs.manager.jobs) == 1
        world.end(done('t1'))
        await ended()
    asyncio.run(main())


def test_the_pages_follow_button_shares_the_follow_of_the_start(monkeypatch, world):
    toasts = []
    monkeypatch.setattr(ui, 'notify', lambda text, **kw: toasts.append(text))

    async def main():
        note('t1')
        world.jobs['t1'] = status('t1')
        await follows._ask_again()
        with Client(ui.page('/t-1250-button')):
            job = vast_page.follow_job('t1', 'To vast.ai: t1', A)
        assert [job] == jobs.manager.jobs and toasts == ['Already followed in the Activity panel']
        world.end(done('t1'))
        await ended()
    asyncio.run(main())


def test_a_page_does_not_call_a_lost_follow_a_failure(monkeypatch, world):
    toasts = []
    monkeypatch.setattr(ui, 'notify', lambda text, **kw: toasts.append((text, kw.get('type'))))
    monkeypatch.setattr(common, 'notify_error', lambda *a, **kw: toasts.append(('failed', 'negative')))
    monkeypatch.setattr(common, 'manager', jobs.manager)
    world.watch_fails = vast.KeyRefused('no')

    async def main():
        with Client(ui.page('/t-1250-lost')):
            monkeypatch.setattr(common, 'in_client', lambda c, fn: fn())
            vast_page.follow_job('t1', 'To vast.ai: t1', A)
        await ended()
        assert toasts[1:] == [(f'To vast.ai: t1: {follows.NOT_REACHED}', 'warning')]  # after "Started"
    asyncio.run(main())


# ---------------------------------------------------------------- the file

def content(*entries, **more) -> bytes:
    return json.dumps({'v': unfinished.VERSION, 'items': [], 'follows': list(entries), **more}).encode()


GOOD = unfinished.follow('send', 't1', 'To vast.ai: x', 111, 'h', 1, 'root', 1000.0)
BY_ADDRESS = unfinished.follow('save', 't2', 'From vast.ai: y', None, 'Host.Example', 22, 'root', 1000.0)


def test_nothing_private_is_kept():
    assert set(GOOD) == {'kind', 'id', 'title', 'instance', 'host', 'port', 'user', 'since'}
    assert GOOD['host'] is GOOD['port'] is GOOD['user'] is None
    assert BY_ADDRESS['host'] == 'host.example' and BY_ADDRESS['port'] == 22
    token = 'hf_' + 'a' * 34
    assert token not in unfinished.follow('send', 't', f'To {token}', 1, None, None, None, 1.0)['title']


def test_what_is_written_is_read_again():
    items, whole, found, _holds = unfinished._parse(content(GOOD, BY_ADDRESS), 2000.0)
    assert items == {} and whole and list(found.values()) == [GOOD, BY_ADDRESS]


@pytest.mark.parametrize('bad', [
    None, 'x', {}, {**GOOD, 'instance': None}, {**GOOD, 'instance': '111'}, {**GOOD, 'instance': True},
    {**GOOD, 'host': 'h'}, {**GOOD, 'id': '../x'}, {**GOOD, 'id': '-' * 300}, {**GOOD, 'id': 5}, {**GOOD, 'title': ''},
    {**GOOD, 'kind': 'other'}, {**GOOD, 'since': 'x'}, {**GOOD, 'since': None}, {**BY_ADDRESS, 'port': None},
    {**BY_ADDRESS, 'host': ''}, {**BY_ADDRESS, 'user': None}, {k: v for k, v in GOOD.items() if k != 'since'}])
def test_a_damaged_one_is_left_out_and_the_rest_stays(bad):
    items, whole, found, _holds = unfinished._parse(content(bad, BY_ADDRESS), 2000.0)
    assert whole and list(found.values()) == [BY_ADDRESS]


def test_one_older_than_thirty_days_is_dropped():
    late = 1000.0 + unfinished.MAX_AGE + 1
    assert unfinished._parse(content(GOOD), late)[2] == {} != unfinished._parse(content(GOOD), late - 2)[2]


def test_an_old_one_is_not_written_either():
    young = {**GOOD, 'id': 't9', 'since': time.time()}
    old = {**GOOD, 'since': time.time() - unfinished.MAX_AGE - 60}
    assert [f['id'] for f in json.loads(unfinished.Store()._content([], [old, young]))['follows']] == ['t9']


@pytest.mark.parametrize('retried', [False, True])
def test_one_that_ended_before_the_file_could_be_read_does_not_come_back(retried):
    """Another copy of the app had the file: its entry would be told a second time."""
    path = config_dir() / 'transfers.json'
    config_dir().mkdir(parents=True, exist_ok=True)
    entries = [{**GOOD, 'id': t, 'since': time.time()} for t in ('over', 'again', 'other')]
    left = ['again', 'other'] if retried else ['other']
    path.write_bytes(content(*entries))
    store, read = unfinished.Store(), threading.Event()
    store.drop_follow(unfinished.follow_key(entries[0]))
    store.drop_follow(unfinished.follow_key(entries[1]))
    if retried:
        store.put_follow(entries[1])
    store.start(lambda items: read.set())
    assert read.wait(10)
    assert sorted(f['id'] for f in store.follows().values()) == left
    store.close(10)
    assert sorted(f['id'] for f in json.loads(path.read_text('utf-8'))['follows']) == left


def test_a_file_without_follows_is_read_and_written_as_before():
    items, whole, found, _holds = unfinished._parse(b'{"v":%d,"items":[]}' % unfinished.VERSION, 1.0)
    assert (items, whole, found) == ({}, True, {})
    assert 'follows' not in unfinished.Store()._content([], [])
    assert unfinished._parse(b'{"v":%d,"items":[],"follows":7}' % unfinished.VERSION, 1.0)[2] == {}


def test_the_follows_survive_damaged_items_in_the_file():
    config_dir().mkdir(parents=True, exist_ok=True)
    path = config_dir() / 'transfers.json'
    path.write_bytes(json.dumps({'v': unfinished.VERSION, 'items': ['damaged'],
                                 'follows': [{**GOOD, 'since': time.time()}]}).encode())
    store, read = unfinished.Store(), threading.Event()
    store.start(lambda items: read.set())
    assert read.wait(10)
    assert [f['id'] for f in store.follows().values()] == ['t1']
    store.close(10)
    assert [f['id'] for f in json.loads(path.read_text('utf-8'))['follows']] == ['t1']


# ---------------------------------------------------------------- a job that does not know how its work ends

def test_an_interrupted_job_is_neither_a_success_nor_a_failure(monkeypatch):
    called = []
    monkeypatch.setattr(alerts, 'add', lambda *a: called.append(a))

    async def main():
        manager = JobManager()

        def work(job: Job) -> None:
            raise JobInterrupted('Not known.', 'why')
        job = manager.submit('x', work, limited=False, on_success=lambda j: called.append('success'))
        await until(lambda: not job.active)
        assert (job.status, job.message, job.detail, job.can_retry) == ('interrupted', 'Not known.', 'why', False)
        assert called == [] and not job.error and job.unsure
    asyncio.run(main())
