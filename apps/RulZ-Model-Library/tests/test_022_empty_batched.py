"""P7 (0.2.2): Empty and Empty all start the WSL helper once per holding folder for the dialog's plan, once per
holding folder for the confirm, and once per small batch of entries for the removal (before: 3 starts per entry).

What is refused and why, the fingerprints, the per-entry `expect` checked at the moment of deleting and the result per
id stay as they were. On Linux (WSL) the helper runs for real (python3 on this machine); on Windows the same fsops
operation runs in this process, through JSON both ways like the helper. Every holding folder is a pytest temp folder
(conftest); the automatic emptying is off unless a test turns it on."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from rulz_model_library import fileops, fsops, sources, wsl
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library, PlanChanged
from rulz_model_library.ui import actions

IS_WIN = sys.platform.startswith('win')
DISTRO = 'Ubuntu-24.04'
DAY = 86400.0
MAX_CHARS = 8000  # the brief's cap for one request on the Windows command line
MAX_IDS = 25
NOT_PRIVATE = 'The holding folder is not private to you (test).'


def wait_until(cond, timeout=60.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


def wait_action(lib):
    wait_until(lambda: not lib.action_status()['running'])
    return lib.action_status()


def log_lines(tmp_path):
    p = tmp_path / 'data' / 'actions.log'
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


class Agent:
    """Counts every WSL helper start (wsl.run_agent). On Linux the real helper runs; on Windows the fsops operation
    runs in this process with the helper's JSON in and out. before(req), when set, runs before each start."""

    def __init__(self, monkeypatch) -> None:
        self.reqs: list[dict] = []
        self.args: list[list[str]] = []
        self.before = None
        self.fake = None  # fake(req) -> a line to answer with instead of running the helper (None: run it)
        real = wsl.run_agent

        def run_agent(distro, args, on_line, cancel=None, **kw):
            req = json.loads(args[1]) if len(args) == 2 and args[0] == 'fileop' else {'op': 'agent:' + args[0]}
            self.reqs.append(req)
            self.args.append(list(args))
            if self.before is not None:
                self.before(req)
            line = self.fake(req) if self.fake is not None else None
            if line is not None:
                on_line(line)
                return -1 if line.get('type') == 'error' else 0
            if not IS_WIN:
                return real(distro, args, on_line, cancel, **kw)
            try:
                out = dict(json.loads(json.dumps(fsops.run_op(req))), type='result')
            except fsops.OpError as e:
                out = {'type': 'error', 'path': '', 'message': e.message, 'code': e.code}
            except OSError as e:
                out = {'type': 'error', 'path': '', 'message': str(e), 'code': 'os'}
            on_line(out)
            return 0

        monkeypatch.setattr(wsl, 'run_agent', run_agent)

    def mark(self) -> int:
        return len(self.reqs)

    def ops(self, op: str, since: int = 0) -> list[dict]:
        return [r for r in self.reqs[since:] if r.get('op') == op]

    def empty_args(self) -> list[str]:
        return [a[1] for a in self.args if a[0] == 'fileop' and json.loads(a[1]).get('op') == 'empty']


@pytest.fixture
def agent(monkeypatch):
    return Agent(monkeypatch)


@pytest.fixture
def models(tmp_path):
    m = tmp_path / 'models'
    m.mkdir()
    return m


@pytest.fixture
def hold_dir():
    return Path(os.environ['RULZ_ML_HOLDING_WSL'])


@pytest.fixture
def make_lib(tmp_path):
    made = []
    (tmp_path / 'win-models').mkdir(exist_ok=True)

    def make(**kw):
        lib = Library(Settings(roots=[Root('win-a', 'Models A', 'win', str(tmp_path / 'win-models'), 'custom')],
                               hash_auto=False, wsl_distro=DISTRO, **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


def hold_one(models: Path, holding: Path, name: str, sides=(), side: str = 'wsl') -> str:
    """Hold models/<name> (and its side files <stem><suffix>) in holding, as Delete does; returns the entry id."""
    p = models / name
    p.write_bytes(b'model bytes of ' + name.encode())
    stem = name[:-len('.safetensors')]
    for s in sides:
        (models / (stem + s)).write_bytes(b'side file ' + s.encode())
    st = os.stat(p)
    r = fsops.run_op({'op': 'hold', 'side': side, 'path': str(p), 'holding': str(holding), 'root_id': 'm',
                      'reason': 'delete', 'roots': [str(models)], 'expect_size': st.st_size,
                      'expect_mtime': st.st_mtime})
    return r['id']


def swap(holding: Path, eid: str, name: str) -> None:
    """Another file under the same name in the entry (new bytes, new size, new inode)."""
    p = holding / eid / name
    tmp = holding / eid / (name + '.new')
    tmp.write_bytes(b'swapped in after the plan ' * 3)
    os.replace(tmp, p)


def edit_journal(holding: Path, eid: str, **kw) -> None:
    jp = holding / (eid + '.json')
    j = json.loads(jp.read_text(encoding='utf-8'))
    j.update(kw)
    jp.write_text(json.dumps(j), encoding='utf-8')


def entries_by_id(lib) -> dict[str, str]:
    return {e['id']: e['entry'] for e in lib.held()}


def list_both(lib, monkeypatch, first: Path, second: Path) -> dict[str, str]:
    """held() lists one WSL holding folder (the override): list the second one too and keep both in the Library's
    latest list, as entries of two holding folders are."""
    monkeypatch.setenv('RULZ_ML_HOLDING_WSL', str(second).replace('\\', '/'))
    b = entries_by_id(lib)
    kept = dict(lib._held_seen)
    monkeypatch.setenv('RULZ_ML_HOLDING_WSL', str(first).replace('\\', '/'))
    a = entries_by_id(lib)
    lib._held_seen.update(kept)
    return {**a, **b}


def flow(lib, agent: Agent, entries: list[str]):
    """The dialog's plan, the confirm and the work, with the helper starts of each (the worker only removes)."""
    start = agent.mark()
    plan = actions.plan_empty(lib, entries)
    planned = agent.mark()
    assert all(r['op'] == 'held-list' for r in agent.reqs[start:planned])
    lib.empty(plan['entry_ids'], plan['fingerprint'])
    st = wait_action(lib)
    later = agent.reqs[planned:]
    counts = {'plan': planned - start, 'confirm': len(agent.ops('held-list', planned)),
              'work': len(agent.ops('empty', planned))}
    assert len(later) == counts['confirm'] + counts['work'], [r['op'] for r in later]
    return plan, st, counts


class PerEntry:
    """The Library seen through plan_action only, like a library object without the batched plan."""

    def __init__(self, lib) -> None:
        self._lib = lib

    def plan_action(self, *a, **kw):
        return self._lib.plan_action(*a, **kw)


# ---- helper starts: plan, confirm, work

@pytest.mark.parametrize('n', [1, 3, 10])
def test_emptying_n_entries_of_one_wsl_holding_folder_starts_the_helper_three_times(n, make_lib, agent, models,
                                                                                     hold_dir):
    ids = [hold_one(models, hold_dir, 'model%02d.safetensors' % i, sides=('.json',)) for i in range(n)]
    lib = make_lib()
    seen = entries_by_id(lib)
    assert sorted(seen) == sorted(ids)
    plan, st, counts = flow(lib, agent, [seen[i] for i in ids])
    assert plan['ok'] and plan['entry_ids'] == [seen[i] for i in ids] and len(plan['files']) == 2 * n
    assert st['last']['ok'], st
    print('helper starts for %d entries: %s' % (n, counts))
    assert counts == {'plan': 1, 'confirm': 1, 'work': 1}, counts
    assert lib.held() == []
    # every entry still goes with its own expect: the files the dialog listed, with their identity
    (req,) = agent.ops('empty')
    assert req['ids'] == ids and sorted(req['expect']) == sorted(ids)
    for k, i in enumerate(ids):
        names = sorted(f['name'] for f in req['expect'][i])
        assert names == ['model%02d.json' % k, 'model%02d.safetensors' % k]
        assert all({'size', 'mtime_ns', 'ino', 'dev'} <= set(f) for f in req['expect'][i])


def test_entries_of_two_holding_folders_start_the_helper_twice_per_step(make_lib, agent, models, hold_dir, tmp_path,
                                                                        monkeypatch):
    other = tmp_path / 'holding-wsl-b'
    a = [hold_one(models, hold_dir, 'a%d.safetensors' % i) for i in range(3)]
    b = [hold_one(models, other, 'b%d.safetensors' % i) for i in range(2)]
    lib = make_lib()
    seen = list_both(lib, monkeypatch, hold_dir, other)
    order = [seen[a[0]], seen[b[0]], seen[a[1]], seen[b[1]], seen[a[2]]]
    plan, st, counts = flow(lib, agent, order)
    assert plan['ok'] and plan['entry_ids'] == order and len(plan['fingerprint']) == 5
    assert st['last']['ok'], st
    print('helper starts for 3 + 2 entries in two holding folders: %s' % counts)
    assert counts == {'plan': 2, 'confirm': 2, 'work': 2}, counts
    assert os.listdir(hold_dir) == [] and os.listdir(other) == []


def test_windows_holding_entries_are_listed_once_and_removed_in_one_operation(make_lib, agent, models, tmp_path,
                                                                              monkeypatch):
    """No helper on the Windows side, but the same code paths: one listing per step, one removal for all."""
    hold_win = Path(os.environ['RULZ_ML_HOLDING_WIN'])
    ids = [hold_one(models, hold_win, 'w%d.safetensors' % i, sides=('.json',), side='win') for i in range(5)]
    calls: list[dict] = []
    real = fileops.run_win

    def run_win(req, *a, **kw):
        calls.append(dict(req))
        return real(req, *a, **kw)

    monkeypatch.setattr(fileops, 'run_win', run_win)
    lib = make_lib()
    seen = entries_by_id(lib)
    start = len(calls)
    plan = actions.plan_empty(lib, [seen[i] for i in ids])
    planned = len(calls)
    lib.empty(plan['entry_ids'], plan['fingerprint'])
    assert wait_action(lib)['last']['ok']
    ops = [c['op'] for c in calls[start:]]
    print('Windows-side operations for 5 entries: %s' % ops)
    assert ops[:planned - start] == ['held-list'] and ops[planned - start:] == ['held-list', 'empty']
    assert calls[-1]['ids'] == ids and sorted(calls[-1]['expect']) == sorted(ids)
    assert entries_by_id(lib) == {}
    assert [r['op'] for r in agent.reqs] == ['held-list', 'held-list']  # WSL: only the two held() listings


# ---- the same answers as before

def test_the_batched_plan_answers_exactly_like_the_plan_per_entry(make_lib, agent, models, hold_dir, tmp_path,
                                                                  monkeypatch):
    other = tmp_path / 'holding-wsl-b'
    good1 = hold_one(models, hold_dir, 'good1.safetensors', sides=('.json',))
    gone = hold_one(models, hold_dir, 'gone.safetensors')
    swapped = hold_one(models, hold_dir, 'swapped.safetensors', sides=('.preview.png',))
    good2 = hold_one(models, hold_dir, 'good2.safetensors')
    private = hold_one(models, other, 'elsewhere.safetensors')
    damaged, orphan = '20260101T000000Z-00000001', '20260101T000000Z-00000002'
    (hold_dir / (damaged + '.json')).write_bytes(b'{not json')
    (hold_dir / damaged).mkdir()
    (hold_dir / damaged / 'big.safetensors').write_bytes(b'x' * 10)
    (hold_dir / orphan).mkdir()
    (hold_dir / orphan / 'lost.safetensors').write_bytes(b'y')
    lib = make_lib()
    seen = list_both(lib, monkeypatch, hold_dir, other)
    real_problem = lib._win_holding_problem
    other_norm = os.path.normcase(os.path.normpath(str(other)))
    monkeypatch.setattr(lib, '_win_holding_problem', lambda h, create=False: NOT_PRIVATE if
                        os.path.normcase(os.path.normpath(h)) == other_norm else real_problem(h, create))
    before_swap = lib.plan_action('empty', entry=seen[swapped])['fingerprint']
    # after the Holding tab's listing: one entry is removed, a file of another is replaced
    assert fsops.run_op({'op': 'empty', 'side': 'wsl', 'holding': str(hold_dir), 'ids': [gone]})['results'][0]['ok']
    swap(hold_dir, swapped, 'swapped.safetensors')
    unknown = 'wsl|%s|20260101T000000Z-0000000f' % hold_dir
    ids = [seen[good1], seen[damaged], seen[orphan], seen[gone], seen[swapped], seen[private], unknown, seen[good2]]

    start = agent.mark()
    batched = lib.plan_empty_entries(ids)
    assert [r['op'] for r in agent.reqs[start:]] == ['held-list', 'held-list']  # one per holding folder
    per_entry = [lib.plan_action('empty', entry=e) for e in ids]
    assert batched == per_entry
    assert [p['ok'] for p in batched] == [True, False, False, False, True, False, False, True]
    reasons = [p['refusal'] for p in batched]
    assert 'cannot be used' in reasons[1] and 'no journal' in reasons[2]
    assert reasons[3] == 'That holding entry is not there any more: refresh the Holding tab.'
    assert reasons[5] == NOT_PRIVATE
    assert reasons[6] == 'That holding entry is not in the latest list: refresh the Holding tab.'
    assert batched[4]['fingerprint'] not in ('', before_swap)  # the plan shows the file that is there now
    now_size = len(b'swapped in after the plan ' * 3)  # in 'ident'; 'size' is the one the journal recorded
    assert any(f['path'].endswith('swapped.safetensors') and f['ident']['size'] == now_size
               for f in batched[4]['files'])
    # the dialog's plan is the same through either path
    assert actions.plan_empty(lib, ids) == actions.plan_empty(PerEntry(lib), ids)

    # the confirm refuses the whole call at the first unusable entry, with its own reason; nothing is removed
    good = [0, 4, 7]
    for call, reason in (([ids[0], ids[1], ids[7]], reasons[1]), ([ids[3], ids[1]], reasons[3]),
                         ([ids[0], ids[5]], reasons[5]), ([ids[6], ids[0]], reasons[6])):
        with pytest.raises(ValueError) as err:
            lib.empty(call, [batched[ids.index(c)]['fingerprint'] for c in call])
        assert str(err.value) == reason
    assert agent.ops('empty') == []
    # a confirm built from either plan is accepted
    lib.empty([ids[k] for k in good], [per_entry[0]['fingerprint'], batched[4]['fingerprint'],
                                      per_entry[7]['fingerprint']])
    st = wait_action(lib)
    assert st['last']['ok'], st
    assert set(entries_by_id(lib)) == {damaged, orphan}
    assert (hold_dir / orphan / 'lost.safetensors').read_bytes() == b'y'
    assert (other / private).is_dir()


def test_a_file_changed_between_the_plan_and_the_confirm_refuses_the_confirm(make_lib, agent, models, hold_dir):
    ids = [hold_one(models, hold_dir, 'm%d.safetensors' % i, sides=('.json',)) for i in range(3)]
    lib = make_lib()
    seen = entries_by_id(lib)
    entries = [seen[i] for i in ids]
    plan = actions.plan_empty(lib, entries)
    assert plan['ok'] and len(plan['fingerprint']) == 3
    swap(hold_dir, ids[1], 'm1.json')
    start = agent.mark()
    with pytest.raises(PlanChanged):
        lib.empty(plan['entry_ids'], plan['fingerprint'])
    assert [r['op'] for r in agent.reqs[start:]] == ['held-list']  # the confirm lists the folder again itself
    assert sorted(entries_by_id(lib)) == sorted(ids)
    assert all(len(os.listdir(hold_dir / i)) == 2 for i in ids)
    plan2 = actions.plan_empty(lib, entries)
    assert plan2['fingerprint'][1] != plan['fingerprint'][1]
    assert [plan2['fingerprint'][k] for k in (0, 2)] == [plan['fingerprint'][k] for k in (0, 2)]
    lib.empty(plan2['entry_ids'], plan2['fingerprint'])
    assert wait_action(lib)['last']['ok']
    assert lib.held() == []


# ---- long lists: small requests, a result per id

def test_a_long_list_goes_in_small_requests_and_one_failure_leaves_the_others_removed(make_lib, agent, models,
                                                                                     hold_dir, tmp_path):
    stem = 'a-rather-long-model-file-name-' * 2
    names = ['%02d-%s' % (i, stem) for i in range(60)]
    ids = [hold_one(models, hold_dir, n + '.safetensors', sides=('.json', '.preview.png')) for n in names]
    lib = make_lib()
    seen = entries_by_id(lib)
    victim = ids[37]

    def before(req):  # changed after the confirm, right before its own removal
        if req.get('op') == 'empty' and victim in req.get('ids', []):
            swap(hold_dir, victim, names[37] + '.json')

    agent.before = before
    plan, st, counts = flow(lib, agent, [seen[i] for i in ids])
    assert plan['ok'] and len(plan['entry_ids']) == 60
    batches = agent.ops('empty')
    sizes = [len(subprocess.list2cmdline([a])) for a in agent.empty_args()]
    print('60 entries: %s, %d removal requests of %s ids, %s characters'
          % (counts, len(batches), [len(b['ids']) for b in batches], sizes))
    assert counts['plan'] == 1 and counts['confirm'] == 1
    assert 60 / MAX_IDS + 1 < len(batches) < 60  # split by size, not one per entry
    assert max(sizes) <= MAX_CHARS and max(len(b['ids']) for b in batches) <= MAX_IDS
    assert [i for b in batches for i in b['ids']] == ids  # every id once, in order
    assert all(sorted(b['expect']) == sorted(b['ids']) for b in batches)
    # one failing id: the others are removed, and each id has its own result
    assert not st['last']['ok'] and victim in st['last']['message']
    events = [x for x in log_lines(tmp_path) if x.get('event') == 'empty']
    assert sorted(x['id'] for x in events) == sorted(ids)
    assert [x['id'] for x in events if not x['ok']] == [victim]
    assert list(entries_by_id(lib)) == [victim]


def test_the_auto_empty_removes_in_batches_and_rechecks_each_entry(models, hold_dir, tmp_path, agent, monkeypatch):
    ids = [hold_one(models, hold_dir, 'old%02d.safetensors' % i) for i in range(30)]
    for i in ids:
        edit_journal(hold_dir, i, held_at=time.time() - 40 * DAY)
    young = hold_one(models, hold_dir, 'young.safetensors')
    flipped = ids[7]

    def before(req):  # after the listing, before its removal: no longer 'held'
        if req.get('op') == 'empty' and flipped in req.get('ids', []):
            edit_journal(hold_dir, flipped, state='moving')

    agent.before = before
    (tmp_path / 'win-models').mkdir()
    monkeypatch.setattr(Library, 'AUTO_EMPTY', True)
    lib = Library(Settings(roots=[Root('win-a', 'Models A', 'win', str(tmp_path / 'win-models'), 'custom')],
                           hash_auto=False, wsl_distro=DISTRO, holding_days=30), data_dir=tmp_path / 'data')
    try:
        wait_until(lambda: len([x for x in log_lines(tmp_path) if x.get('event') == 'auto-empty']) == 30)
        wait_until(lambda: not lib.action_status()['running'])
    finally:
        lib.close()
    batches = agent.ops('empty')
    print('auto-empty of 30 entries: %d removal requests of %s ids' % (len(batches), [len(b['ids']) for b in batches]))
    assert [len(b['ids']) for b in batches] == [25, 5]
    assert all(isinstance(b.get('older_than'), float) and 'expect' not in b for b in batches)
    events = [x for x in log_lines(tmp_path) if x.get('event') == 'auto-empty']
    assert [x['id'] for x in events if not x['ok']] == [flipped]
    assert sorted(os.listdir(hold_dir)) == sorted([flipped, flipped + '.json', young, young + '.json'])


def test_a_batch_the_helper_fails_as_a_whole_fails_each_of_its_ids_and_the_next_batch_runs(make_lib, agent,
                                                                                          models, hold_dir, tmp_path):
    ids = [hold_one(models, hold_dir, 'x%02d.safetensors' % i) for i in range(30)]
    lib = make_lib()
    seen = entries_by_id(lib)
    first = []

    def fake(req):  # the first removal request: the helper stops answering (no code: run_agent's own error)
        if req.get('op') == 'empty' and not first:
            first.append(req['ids'])
            return {'type': 'error', 'path': '', 'message': 'The WSL helper stopped answering.'}
        return None

    agent.fake = fake
    plan, st, counts = flow(lib, agent, [seen[i] for i in ids])
    assert counts == {'plan': 1, 'confirm': 1, 'work': 2}, counts
    assert first == [ids[:MAX_IDS]]
    events = [x for x in log_lines(tmp_path) if x.get('event') == 'empty']
    assert [x['id'] for x in events] == ids  # one result per id
    assert all(not x['ok'] and x['error'].startswith('The WSL helper stopped answering. The step may still have '
                                                     'finished inside WSL') for x in events[:MAX_IDS])
    assert all(x['ok'] for x in events[MAX_IDS:])
    assert not st['last']['ok']
    assert sorted(entries_by_id(lib)) == sorted(ids[:MAX_IDS])  # the failed batch was really not run


def test_empty_refuses_no_entries_whatever_it_is_given(make_lib, agent):
    """'Choose an entry.' for an empty list, and for an empty iterable too (it is made a list first)."""
    lib = make_lib()
    for nothing in ([], (), iter([]), (e for e in [])):
        with pytest.raises(ValueError) as e:
            lib.empty(nothing)
        assert str(e.value) == 'Choose an entry.'
    assert lib.action_status()['running'] is False


def test_every_id_sent_gets_a_result(make_lib, agent, monkeypatch):
    lib = make_lib()
    monkeypatch.setattr(lib, '_op', lambda side, req, *a, **kw: {'results': [{'id': req['ids'][0], 'ok': True,
                                                                               'freed': 1}]})
    out = lib._empty_ids('win', str(Path('/h')), ['20260101T000000Z-0000000a', '20260101T000000Z-0000000b'])
    assert [(r['id'], r['ok']) for r in out] == [('20260101T000000Z-0000000a', True),
                                                ('20260101T000000Z-0000000b', False)]
    assert out[1]['error'] == 'No result came back for this entry: refresh the Holding tab.'


def test_an_entry_whose_own_request_is_over_the_cap_goes_alone_and_whole(make_lib, agent, models, hold_dir):
    a, big, c = (hold_one(models, hold_dir, '%s.safetensors' % n) for n in ('a', 'big', 'c'))
    lib = make_lib()
    listed = {e['id']: e for e in fsops.run_op({'op': 'held-list', 'side': 'wsl',
                                                'holdings': [str(hold_dir)]})['entries']}
    expect = {i: [dict(f['ident'], name=f['name']) for f in listed[i]['files']] for i in (a, big, c)}
    extra = [{'name': 'n%03d-%s.json' % (k, 'x' * 150), 'size': 1, 'mtime_ns': 1, 'ino': 1, 'dev': 1}
             for k in range(60)]
    expect[big] = expect[big] + extra  # the confirmed list as it was: never trimmed
    holding = listed[a]['holding']
    out = lib._empty_ids('wsl', holding, [a, big, c], expect=expect)
    reqs = agent.ops('empty')
    assert [r['ids'] for r in reqs] == [[a], [big], [c]]
    assert reqs[1]['expect'] == {big: expect[big]}
    assert len(subprocess.list2cmdline([agent.empty_args()[1]])) > MAX_CHARS
    assert [(r['id'], r['ok']) for r in out] == [(a, True), (big, False), (c, True)]
    assert out[1]['code'] == 'changed'  # the files are not the confirmed ones: nothing of it was removed
    assert (hold_dir / big / 'big.safetensors').exists()


def test_a_listing_that_fails_is_asked_once_per_call_and_refuses_each_entry(make_lib, agent, models, hold_dir):
    ids = [hold_one(models, hold_dir, 'l%d.safetensors' % i) for i in range(5)]
    lib = make_lib()
    seen = entries_by_id(lib)
    entries = [seen[i] for i in ids]
    why = 'The holding folder cannot be read.'
    agent.fake = lambda req: {'type': 'error', 'path': '', 'code': 'os', 'message': why} \
        if req.get('op') == 'held-list' else None
    start = agent.mark()
    batched = lib.plan_empty_entries(entries)
    assert agent.mark() - start == 1
    assert [(p['ok'], p['refusal']) for p in batched] == [(False, why)] * 5
    assert batched == [lib.plan_action('empty', entry=e) for e in entries]
    start = agent.mark()
    with pytest.raises(ValueError) as err:
        lib.empty(entries, [p['fingerprint'] for p in batched])
    assert str(err.value) == why and agent.mark() - start == 1
    assert agent.ops('empty') == []
    assert all((hold_dir / i).is_dir() for i in ids)


# ---- the operation itself: many ids in one run

def test_one_id_that_raises_does_not_stop_the_others_in_one_operation(models, hold_dir, monkeypatch):
    ids = [hold_one(models, hold_dir, 'r%d.safetensors' % i) for i in range(3)]
    real = fsops.empty

    def empty(holding, side, eid, *a, **kw):
        if eid == ids[1]:
            raise TypeError('unexpected')
        return real(holding, side, eid, *a, **kw)

    monkeypatch.setattr(fsops, 'empty', empty)
    res = fsops.run_op({'op': 'empty', 'side': 'wsl', 'holding': str(hold_dir), 'ids': ids})['results']
    assert [(r['id'], r['ok']) for r in res] == [(ids[0], True), (ids[1], False), (ids[2], True)]
    assert res[1]['code'] == 'invalid' and res[1]['error'] == 'bad request: unexpected'
    assert not (hold_dir / ids[0]).exists() and (hold_dir / ids[1]).is_dir() and not (hold_dir / ids[2]).exists()


def test_a_request_without_a_holding_folder_is_refused_as_a_whole(models, hold_dir):
    """A fault of the request itself (no holding folder) refuses the operation, as before 0.2.2, rather than
    becoming one 'bad request' result per id."""
    ids = [hold_one(models, hold_dir, 'h%d.safetensors' % i) for i in range(2)]
    with pytest.raises(fsops.OpError) as e:
        fsops.run_op({'op': 'empty', 'side': 'wsl', 'ids': ids})
    assert e.value.code == 'invalid' and 'holding' in e.value.message
    assert all((hold_dir / i).is_dir() for i in ids)


def test_the_operation_reports_progress_after_each_id(models, hold_dir):
    ids = [hold_one(models, hold_dir, 'p%d.safetensors' % i) for i in range(3)]
    done: list[tuple] = []
    res = fsops.run_op({'op': 'empty', 'side': 'wsl', 'holding': str(hold_dir), 'ids': ids + ['not-an-entry']},
                       progress=lambda n, phase: done.append((n, phase)))
    assert [r['ok'] for r in res['results']] == [True, True, True, False]
    assert done == [(1, 'empty')] * 4  # the agent's heartbeat grows per entry: its stall timer runs per entry


# ---- plan_empty uses the batched plan when the library has it

def test_plan_empty_asks_the_batched_plan_once_when_the_library_has_it():
    class Both:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        def plan_empty_entries(self, entry_ids):
            self.calls.append(list(entry_ids))
            return [{'ok': True, 'refusal': '', 'fingerprint': 'fp-a', 'warnings': ['w'],
                     'files': [{'path': '/h/a', 'size': 1, 'model': True}]},
                    {'ok': False, 'refusal': 'This folder has no journal.', 'fingerprint': '', 'warnings': [],
                     'files': []}]

        def plan_action(self, *a, **kw):
            raise AssertionError('planned per entry')

    lib = Both()
    plan = actions.plan_empty(lib, ['e1', 'e2'], names={'e2': 'lost.safetensors'})
    assert lib.calls == [['e1', 'e2']]
    assert plan['ok'] and plan['entry_ids'] == ['e1'] and plan['fingerprint'] == ['fp-a']
    assert plan['skipped'] == [{'entry': 'e2', 'name': 'lost.safetensors', 'reason': 'This folder has no journal.'}]


def test_plan_empty_counts_a_failing_batched_plan_as_a_refusal_of_every_entry():
    class Boom:
        def plan_empty_entries(self, entry_ids):
            raise ValueError('The holding folder cannot be read.')

        def plan_action(self, *a, **kw):
            raise AssertionError('planned per entry')

    plan = actions.plan_empty(Boom(), ['e1', 'e2'])
    assert plan['ok'] is False and plan['entry_ids'] == []
    assert [s['reason'] for s in plan['skipped']] == ['The holding folder cannot be read.'] * 2
