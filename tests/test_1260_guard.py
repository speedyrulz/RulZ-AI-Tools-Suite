"""1.26.0, what the app knows of a write that ended badly: from the transfer's own process (the real one, over a small
Hub on this computer), and from transfers.json after a restart."""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_1190_transfers import (Running, _script, fake, folder_spec, posix, real_child, until,  # noqa: E402,F401
                                 upload_spec)
from test_1200_saved import job, list_file, put, redo, stores, wait  # noqa: E402,F401
from test_audit_1213_ui import fresh_settings  # noqa: E402,F401

from rulz_hf_manager import hub, repo_guard, transfers, unfinished  # noqa: E402
from rulz_hf_manager.jobs import JobCancelled, JobManager  # noqa: E402


@pytest.fixture(autouse=True)
def alone(monkeypatch):
    for name, value in {'_purges': {}, '_writes': type(repo_guard._writes)(), '_ended_badly': {}, '_names': {},
                        '_closed': []}.items():
        monkeypatch.setattr(repo_guard, name, value)


def held_against(repo_id: str = 'u/m') -> bool:
    return 'may still save part of it' in repo_guard.busy('model', repo_id)


# ---------------------------------------------------------------- the transfer's own process

@pytest.mark.parametrize('step', ['preupload', 'commit'])
def test_a_cancelled_upload_counts_only_when_something_may_have_been_saved(fake, tmp_path, step):  # noqa: F811
    fake.hold[step] = threading.Event()
    r = Running(upload_spec(tmp_path))
    assert fake.held.wait(30)
    r.cancel()
    assert r.end().error.changed is held_against() is (step == 'commit')


def test_a_cancel_before_the_process_starts_does_not_count(fake, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(hub, 'current_token', lambda: started.wait(10) and 'hf_x')
    started = threading.Event()
    r = Running(upload_spec(tmp_path))
    r.job.cancelling = True
    started.set()
    assert isinstance(r.end().error, JobCancelled) and not held_against()


def test_an_account_that_changed_does_not_count(fake, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr('rulz_hf_manager.jobs.Job.runs_as', lambda *a: (_ for _ in ()).throw(
        hub.FriendlyError('Not started, and nothing was sent.')))
    assert 'Not started' in str(Running(upload_spec(tmp_path)).end().error) and not held_against()


def test_a_no_of_the_hub_does_not_count(fake, tmp_path):  # noqa: F811
    r = Running({**upload_spec(tmp_path), 'repo_id': 'u/gone'}).end()
    assert 'Repository not found' in str(r.error) and not held_against('u/gone')


def test_a_no_to_a_push_does(fake, tmp_path):  # noqa: F811
    """It repeats a commit that got no answer: this can be the no to the second one."""
    (tmp_path / 'run').mkdir()
    (tmp_path / 'run' / 'one.txt').write_bytes(b'1')
    spec = transfers.make('push', 'model', 'u/gone', None, local_dir=tmp_path / 'run', dest='', message='Push',
                          mirror=False, create_pr=False)
    assert 'Repository not found' in str(Running(spec).end().error) and held_against('u/gone')


@posix
@pytest.mark.parametrize('says, counts', [
    ('exit 7', False), ("""echo '{"event": "ready"}'; exit 7""", False),
    ("""echo '{"event": "saving", "saving": true}'; exit 7""", True),
    ("""echo '{"event": "saving", "saving": true}'; echo '{"event": "error", "text": "x"}'""", True),
    ("""echo '{"event": "saving", "saving": true}'; echo '{"event": "error", "text": "x", "clear_no": true}'""",
     False)])
def test_what_the_process_said_before_it_ended(monkeypatch, tmp_path, fake, says, counts):  # noqa: F811
    monkeypatch.setattr(transfers.sys, 'executable', _script(tmp_path, says))
    assert isinstance(Running(upload_spec(tmp_path)).end().error, hub.FriendlyError) and held_against() is counts


@posix
def test_what_was_not_read_to_the_end_counts(monkeypatch, tmp_path, fake):  # noqa: F811
    """Something still holds its output open: it may have said more."""
    for limit in ('STOP_GRACE', 'KILL_LIMIT'):
        monkeypatch.setattr(transfers, limit, 0.3)
    monkeypatch.setattr(transfers, '_kill', lambda proc: os.kill(proc.pid, signal.SIGKILL))
    monkeypatch.setattr(transfers.sys, 'executable', _script(tmp_path, """echo '{"event": "ready"}'; sleep 3 & wait"""))
    r = Running(upload_spec(tmp_path))
    r.pid()
    time.sleep(0.5)
    r.cancel()
    assert str(r.end().error) == 'Cancelled.' and held_against()


# ---------------------------------------------------------------- what is written down

def ran(**fields) -> dict:
    """The item of a job that runs, as it is in the file."""
    return json.loads(json.dumps(unfinished.item(job(started=1000.0, **fields), 'running')))


@pytest.mark.parametrize('fields, writes', [
    ({'redo': redo('upload')}, ('model', 'u/m')), ({'redo': redo('push')}, ('model', 'u/m')),
    ({'redo': redo('sync_up')}, None), ({'redo': redo('copy_to')}, ('model', 'u/other')),
    ({'redo': redo('download'), 'repo': ('model', 'u/m')}, None),
    ({'redo': None, 'no_retry': 'browser', 'repo': ('model', 'u/m')}, ('model', 'u/m')),
    ({'redo': None, 'no_retry': 'mirror', 'repo': ('model', 'u/m')}, ('model', 'u/m')),
    ({'redo': None, 'no_retry': 'purge', 'repo': ('space', 'u/m')}, None),
    ({'redo': None, 'no_retry': 'purge_sent', 'repo': ('space', 'u/m')}, None),  # (that one is in the holds)
    ({'redo': None, 'no_retry': 'sync_down', 'repo': ('bucket', 'u/m')}, None), ({'redo': None}, None)])
def test_what_a_job_that_was_cut_off_wrote_to(fields, writes):
    raw = ran(**fields)
    for i in (raw, unfinished._stub(raw)):  # (a Retry that was dropped for its size does not take it away)
        hold = unfinished._cut_off(i, 5000.0)
        assert (hold and (hold['what'], hold['kind'], hold['repo'], hold['until'])) == (
            writes and ('write', *writes, 5000.0 + repo_guard.LATE))
    if fields['redo']:  # written by 1.25
        hold = unfinished._cut_off({k: v for k, v in raw.items() if k != 'writes'}, 0.0)
        assert (hold and (hold['kind'], hold['repo'], hold['until'])) == (writes and (*writes, 1000 + repo_guard.LATE))
    for ended in ('queued', 'error', 'cancelled', 'interrupted'):  # (what those left behind is in the holds)
        assert unfinished._cut_off({**raw, 'status': ended}, 5000.0) is None


@pytest.mark.parametrize('bad', [7, 'model', ['model'], ['x', 'u/m'], ['model', '../x'], ['model', 7]])
def test_what_is_not_a_repo_is_not_used(bad):
    raw = {**ran(redo=None, no_retry='browser', repo=('model', 'u/m')), 'writes': bad}
    assert unfinished._read_item(raw) and unfinished._cut_off(raw, 5000.0) is None


# ---------------------------------------------------------------- the app was killed

def killed(stores, ago: float, beat: float, **fields) -> None:  # noqa: F811
    """transfers.json as a killed app leaves it: written ``ago`` seconds ago, and the last sign was ``beat`` ago."""
    store, now = stores(), time.time()
    put(store, job(started=now - ago, created=now - ago, **{'redo': redo('upload'), **fields}))
    wait(lambda: list_file().exists())
    data = list_file().read_bytes()
    store.close(10)
    list_file().write_bytes(data)
    os.utime(list_file(), (now - ago, now - ago))
    os.utime(list_file().with_suffix('.lock'), (now - beat, now - beat))


def start_again(stores):  # noqa: F811
    """The job that the next start finds, if any. The store has ended again after that."""
    repo_guard._closed.clear()
    repo_guard._ended_badly.clear()
    store, m = stores(), JobManager(store=None)
    m._add_earlier(store.found)
    store.close(10)
    return m.jobs[0] if m.jobs else None


@pytest.mark.parametrize('beat, counts', [(100, True), (700, False)])
def test_a_killed_app_is_known_to_have_run_until_its_last_sign(stores, beat, counts):  # noqa: F811
    killed(stores, 9000, beat)
    assert start_again(stores).status == 'interrupted'
    assert held_against() is counts
    if counts:
        assert abs(repo_guard.late('model', 'u/m') - (repo_guard.LATE - beat + unfinished.BEAT)) < 5


def test_the_time_is_written_down_so_that_the_next_start_does_not_count_anew(stores):  # noqa: F811
    killed(stores, 9000, 300)
    start_again(stores)
    left = repo_guard.late('model', 'u/m')
    os.utime(list_file())
    os.utime(list_file().with_suffix('.lock'))
    start_again(stores)
    assert abs(repo_guard.late('model', 'u/m') - left) < 5 and 200 < left < 400


def test_a_sign_is_given_while_a_job_runs_and_only_then(stores, monkeypatch):  # noqa: F811
    monkeypatch.setattr(unfinished, 'BEAT', 0.05)
    store = stores()
    lock = list_file().with_suffix('.lock')
    put(store, job(1, 'error', error='x', finished=time.time()))
    wait(lambda: list_file().exists())
    os.utime(lock, (1000, 1000))
    time.sleep(0.4)
    assert lock.stat().st_mtime == 1000
    put(store, job(2))
    wait(lambda: b'Upload 2' in list_file().read_bytes())
    before = list_file().stat().st_mtime_ns
    os.utime(lock, (1000, 1000))
    wait(lambda: abs(lock.stat().st_mtime - time.time()) < 5)
    assert list_file().stat().st_mtime_ns == before  # not the whole list each time
