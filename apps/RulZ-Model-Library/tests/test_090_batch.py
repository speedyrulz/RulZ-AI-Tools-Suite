"""0.9.0 batch move to Holding (batch.py, Library.plan_batch / delete_many): Windows files for real on temp folders,
WSL files through a fake agent, the new hold-plan list op in process, through the real agent script (run as a local
python process) and through a mocked wsl.run_agent. Holding folders are temp folders (conftest)."""
import io
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from rulz_model_library import batch, fileops, fsops, service, sources, wsl
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library, PlanChanged

IS_WIN = sys.platform.startswith('win')


def wait_until(cond, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


def wait_action(lib):
    wait_until(lambda: not lib.action_status()['running'])
    return lib.action_status()


def scan_and_wait(lib):
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])


def hash_and_wait(lib, keys=None):
    lib.start_hashing(keys)
    wait_until(lambda: not lib.hash_status()['running'])


def log_lines(tmp_path):
    p = tmp_path / 'data' / 'actions.log'
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def libs(tmp_path):
    made = []

    def make(roots, **kw):
        lib = Library(Settings(roots=roots, hash_auto=kw.pop('hash_auto', False), **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


@pytest.fixture
def three(tmp_path, make_st):
    a = tmp_path / 'models'
    for i, n in enumerate(('a', 'b', 'c')):
        make_st(a / (n + '.safetensors'), {'w': ('F32', [4 + i])}, {'n': n})
    (a / 'a.preview.png').write_bytes(b'png')
    return a


def win_key(p):
    return 'win:' + str(p)


ROOT_ID = 'win-a'


def roots_for(folder):
    return [Root(ROOT_ID, 'Models A', 'win', str(folder), 'custom')]


# ---------------------------------------------------------------- the shared per-file body

def test_single_delete_still_logs_and_reports_as_before(libs, three, tmp_path, monkeypatch):
    lib = libs(roots_for(three))
    scan_and_wait(lib)
    calls = []
    real = Library._run_one
    monkeypatch.setattr(Library, '_run_one', lambda self, info, batch=None, before=None: calls.append(batch) or real(self, info, batch, before))
    key = win_key(three / 'a.safetensors')
    lib.delete(key)
    st = wait_action(lib)
    assert calls == [None]
    assert st['last']['ok'] and st['last']['op'] == 'delete' and st['last']['from_key'] == key
    assert set(st['last']) == {'op', 'ok', 'message', 'time', 'key', 'from_key'}
    lines = log_lines(tmp_path)
    assert [x['event'] for x in lines] == ['start', 'end']
    assert all('batch' not in x for x in lines)
    assert set(lines[0]) == {'event', 'action', 'op', 'kind', 'side', 'paths', 'sizes', 'target', 'partials',
                             'entries', 'time'}
    assert lines[0]['paths'] == [str(three / 'a.safetensors'), str(three / 'a.preview.png')]


def test_the_batch_runs_each_file_through_the_shared_body(libs, three, monkeypatch):
    lib = libs(roots_for(three))
    scan_and_wait(lib)
    calls = []
    real = Library._run_one
    monkeypatch.setattr(Library, '_run_one',
                        lambda self, info, batch=None, before=None: calls.append((info['op'], batch)) or real(self, info, batch, before))
    keys = [win_key(three / (n + '.safetensors')) for n in 'abc']
    lib.delete_many(keys, fingerprint=lib.plan_batch(keys)['fingerprint'])
    st = wait_action(lib)
    assert st['last']['ok'], st
    bid = calls[0][1]
    assert bid and calls == [('delete', bid)] * 3


# ---------------------------------------------------------------- planning

def test_plan_batch_lists_each_refusal_with_its_reason(libs, three, tmp_path, make_st):
    off = tmp_path / 'off'
    make_st(off / 'x.safetensors', {'w': ('F32', [2])})
    hf = tmp_path / 'hf'
    make_st(hf / 'h.safetensors', {'w': ('F32', [3])})
    lib = libs(roots_for(three) + [Root('win-off', 'Off', 'win', str(off), 'custom'),
                                   Root('win-h', 'HF', 'win', str(hf), 'custom')])
    scan_and_wait(lib)
    lib.set_root_enabled('win-off', False)
    import dataclasses
    lib._settings = dataclasses.replace(lib._settings, roots=[dataclasses.replace(r, kind='hf_cache')
                                                              if r.id == 'win-h' else r for r in lib._settings.roots])
    keys = [win_key(three / 'a.safetensors'), win_key(off / 'x.safetensors'), win_key(hf / 'h.safetensors'),
            'win:C:\\nowhere\\gone.safetensors', win_key(three / 'b.safetensors')]
    ans = lib.plan_batch(keys)
    items = {i['key']: i for i in ans['items']}
    assert [i['key'] for i in ans['items']] == keys
    assert items[keys[0]]['refusal'] == '' and items[keys[0]]['included']
    assert 'turned off' in items[keys[1]]['refusal'] and not items[keys[1]]['included']
    assert 'look-only' in items[keys[2]]['refusal']
    assert 'not in the library' in items[keys[3]]['refusal']
    assert items[keys[4]]['included']
    assert any('frees no space until the holding folder is emptied' in w for w in items[keys[0]]['warnings'])
    assert ans['total_bytes'] == items[keys[0]]['size'] + items[keys[4]]['size']
    assert items[keys[0]]['model_ident']['size'] == items[keys[0]]['size']
    assert set(items[keys[0]]) >= {'key', 'name', 'path', 'side', 'size', 'keeper_key', 'frees_no_space', 'refusal',
                                   'warnings', 'model_ident'}
    # nothing moved by a plan
    hold = Path(os.environ['RULZ_ML_HOLDING_WIN'])
    assert (three / 'a.safetensors').exists() and (not hold.exists() or os.listdir(hold) == [])


def test_the_same_key_twice_is_planned_once(libs, three):
    lib = libs(roots_for(three))
    scan_and_wait(lib)
    k = win_key(three / 'a.safetensors')
    assert [i['key'] for i in lib.plan_batch([k, k])['items']] == [k]


# ---------------------------------------------------------------- running

def test_delete_many_holds_each_file_in_its_own_entry_and_logs_the_batch(libs, three, tmp_path):
    lib = libs(roots_for(three))
    scan_and_wait(lib)
    keys = [win_key(three / (n + '.safetensors')) for n in 'abc']
    plan = lib.plan_batch(keys)
    lib.delete_many(keys, fingerprint=plan['fingerprint'])
    st = wait_action(lib)
    last = st['last']
    assert last['ok'] and last['op'] == 'batch' and last['done_names'] == ['a.safetensors', 'b.safetensors', 'c.safetensors']
    assert last['not_done_names'] == [] and last['key'] is None and last['from_key'] is None
    assert set(last) == {'op', 'ok', 'message', 'code', 'time', 'done', 'not_done', 'done_names', 'not_done_names',
                         'key', 'from_key', 'not_checked'}
    assert last['not_checked'] == []
    assert last['done'][0] == {'name': 'a.safetensors', 'path': str(three / 'a.safetensors'), 'key': keys[0]}
    assert st['op'] == 'batch' and st['done'] == 3 and st['total'] == 3
    assert os.listdir(three) == []  # the side file went with its model
    held = lib.held()
    assert len(held) == 3 and {h['reason'] for h in held} == {'delete'}
    assert all(lib.file(k) is None for k in keys)
    lines = log_lines(tmp_path)
    assert lines[0]['event'] == 'start' and lines[0]['op'] == 'batch' and len(lines[0]['paths']) == 3
    bid = lines[0]['action']
    assert lines[-1] == dict(lines[-1], event='end', action=bid, op='batch', ok=True)
    files = lines[1:-1]
    assert [x['event'] for x in files] == ['start', 'end'] * 3
    assert all(x['batch'] == bid for x in files) and all(x['op'] == 'delete' for x in files)
    assert len({x['action'] for x in files}) == 3
    hist = lib.action_history()
    brow = [r for r in hist if r['op'] == 'batch']
    assert len(brow) == 1 and brow[0]['label'] == 'Delete (batch)' and brow[0]['files'] == 3
    assert brow[0]['result'] == 'done' and brow[0]['batch'] == bid
    frows = [r for r in hist if r['op'] == 'delete']
    assert len(frows) == 3 and all(r['batch'] == bid and r['result'] == 'done' for r in frows)


def test_a_changed_file_refuses_the_batch_before_anything_moves(libs, three):
    lib = libs(roots_for(three))
    scan_and_wait(lib)
    keys = [win_key(three / (n + '.safetensors')) for n in 'abc']
    fp = lib.plan_batch(keys)['fingerprint']
    with open(three / 'c.safetensors', 'ab') as f:
        f.write(b'more')
    with pytest.raises(PlanChanged):
        lib.delete_many(keys, fingerprint=fp)
    assert sorted(os.listdir(three)) == ['a.preview.png', 'a.safetensors', 'b.safetensors', 'c.safetensors']
    assert not lib.action_status()['running']


def test_side_files_are_not_in_the_batch_fingerprint(libs, three):
    lib = libs(roots_for(three))
    scan_and_wait(lib)
    keys = [win_key(three / 'b.safetensors')]
    fp = lib.plan_batch(keys)['fingerprint']
    (three / 'b.preview.png').write_bytes(b'new side file')
    assert lib.plan_batch(keys)['fingerprint'] == fp
    lib.delete_many(keys, fingerprint=fp)
    assert wait_action(lib)['last']['ok']
    assert not (three / 'b.preview.png').exists()  # it went with its model


def test_the_first_failure_stops_the_batch_and_done_files_stay_held(libs, three, monkeypatch):
    lib = libs(roots_for(three))
    scan_and_wait(lib)
    keys = [win_key(three / (n + '.safetensors')) for n in 'abc']
    fp = lib.plan_batch(keys)['fingerprint']
    real = lib._plan

    def plan(op, key='', **kw):
        if threading.current_thread().name == 'ml-action' and key == keys[1]:
            with open(three / 'b.safetensors', 'ab') as f:  # changed on disk right before its turn
                f.write(b'x')
        return real(op, key=key, **kw)

    monkeypatch.setattr(lib, '_plan', plan)
    lib.delete_many(keys, fingerprint=fp)
    last = wait_action(lib)['last']
    assert not last['ok'] and last['done_names'] == ['a.safetensors']
    assert last['not_done_names'] == ['b.safetensors', 'c.safetensors']
    assert 'b.safetensors was not moved' in last['message'] and 'stay in Holding' in last['message']
    assert (three / 'b.safetensors').exists() and (three / 'c.safetensors').exists()
    assert not (three / 'a.safetensors').exists() and len(lib.held()) == 1


@pytest.mark.parametrize('how', ['cancel', 'closing'])
def test_cancel_or_closing_stops_between_files(libs, three, monkeypatch, how):
    lib = libs(roots_for(three))
    scan_and_wait(lib)
    keys = [win_key(three / (n + '.safetensors')) for n in 'abc']
    real = Library._run_one

    def one(self, info, batch=None, before=None):
        out = real(self, info, batch, before)  # the file in progress finishes
        if how == 'cancel':
            self.cancel_action()
        else:
            self._shutdown.set()
        return out

    monkeypatch.setattr(Library, '_run_one', one)
    lib.delete_many(keys)
    last = wait_action(lib)['last']
    assert not last['ok'] and last['done_names'] == ['a.safetensors']
    assert last['not_done_names'] == ['b.safetensors', 'c.safetensors']
    assert ('Cancelled' if how == 'cancel' else 'closing') in last['message']
    assert lib.action_status()['error_code'] == 'cancelled'
    lib._shutdown.clear()


def test_status_while_the_batch_runs(libs, three, monkeypatch):
    lib = libs(roots_for(three))
    scan_and_wait(lib)
    keys = [win_key(three / (n + '.safetensors')) for n in 'abc']
    seen = []
    real = Library._do_hold

    def hold(self, info):
        st = self.action_status()
        hist = {r['op']: r['result'] for r in self.action_history()}
        seen.append((st['op'], st['name'], st['done'], st['total'], self._current_aid is not None, hist.get('batch')))
        return real(self, info)

    monkeypatch.setattr(Library, '_do_hold', hold)
    lib.delete_many(keys)
    wait_action(lib)
    assert seen == [('batch', 'a.safetensors', 0, 3, True, 'running'), ('batch', 'b.safetensors', 1, 3, True, 'running'),
                    ('batch', 'c.safetensors', 2, 3, True, 'running')]
    assert lib._current_aid is None and lib._current_batch is None


def test_delete_many_needs_files_and_an_idle_library(libs, three):
    lib = libs(roots_for(three))
    scan_and_wait(lib)
    with pytest.raises(ValueError, match='Choose'):
        lib.delete_many([])
    with pytest.raises(ValueError, match='None of these'):
        lib.delete_many(['win:C:\\nowhere\\x.safetensors'])


# ---------------------------------------------------------------- actions.log: start-up check and History

def test_an_unfinished_batch_is_seen_at_start_and_in_history(tmp_path, caplog):
    data = tmp_path / 'data'
    data.mkdir()
    t = time.time()
    recs = [{'event': 'start', 'action': 'b' * 12, 'op': 'batch', 'kind': 'batch', 'side': None,
             'paths': ['C:\\m\\a.safetensors', 'C:\\m\\b.safetensors'], 'sizes': [1, 2], 'target': '', 'partials': [],
             'entries': [], 'time': t},
            {'event': 'start', 'action': 'f' * 12, 'op': 'delete', 'kind': 'hold', 'side': 'win',
             'paths': ['C:\\m\\a.safetensors'], 'sizes': [1], 'target': 'C:\\h', 'partials': [], 'entries': [],
             'batch': 'b' * 12, 'time': t + 1},
            {'event': 'end', 'action': 'f' * 12, 'op': 'delete', 'ok': True, 'code': '', 'message': 'Moved.',
             'result': {'id': 'x'}, 'batch': 'b' * 12, 'time': t + 2}]
    (data / 'actions.log').write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')
    assert list(Library._open_actions(data / 'actions.log')) == ['b' * 12]
    with caplog.at_level('WARNING'):
        lib = Library(Settings(roots=[]), data_dir=data)
    try:
        assert any('did not finish' in r.getMessage() and 'batch' in r.getMessage() for r in caplog.records)
        hist = lib.action_history()
        assert [(r['op'], r['result'], r['batch']) for r in hist] == [('delete', 'done', 'b' * 12),
                                                                     ('batch', 'unfinished', 'b' * 12)]
        assert hist[1]['files'] == 2 and hist[1]['name'] == 'a.safetensors'
    finally:
        lib.close()


def test_a_rotation_carries_an_open_batch(tmp_path, monkeypatch):
    lib = Library(Settings(roots=[]), data_dir=tmp_path / 'data')
    try:
        monkeypatch.setattr(service, 'ACTIONS_LOG_MAX', 10)
        lib._log_action({'event': 'start', 'action': 'b' * 12, 'op': 'batch', 'paths': []})
        lib._log_action({'event': 'start', 'action': 'f' * 12, 'op': 'delete', 'batch': 'b' * 12, 'paths': []})
        lib._log_action({'event': 'end', 'action': 'f' * 12, 'op': 'delete', 'ok': True, 'batch': 'b' * 12})
        lib._log_action({'event': 'x'})  # this write rotates first
        carried = [json.loads(x) for x in (tmp_path / 'data' / 'actions.log').read_text().splitlines()]
        assert carried[0]['action'] == 'b' * 12 and carried[0]['op'] == 'batch'
        assert {r['op']: r['result'] for r in lib.action_history()}['batch'] == 'unfinished'
    finally:
        lib.close()


# ---------------------------------------------------------------- the hold-plan list op (WSL side)

def _hold_req(path, roots, holding, **kw):
    return dict({'op': 'hold', 'path': str(path), 'roots': roots, 'expect_size': os.stat(path).st_size,
                 'expect_mtime': os.stat(path).st_mtime, 'holding': holding, 'root_id': 'r', 'reason': 'delete',
                 'sha256': None, 'all_roots': roots}, **kw)


@pytest.fixture
def plan_tree(tmp_path, make_st):
    m = tmp_path / 'wm'
    make_st(m / 'one.safetensors', {'w': ('F32', [2])})
    make_st(m / 'two.safetensors', {'w': ('F32', [3])})
    (m / 'two.json').write_text('{}')
    hold = Path(os.environ['RULZ_ML_HOLDING_WSL'])
    return m, [str(m)], str(hold)


def _plan_request(m, roots, hold):
    return {'op': 'hold-plan', 'dry_run': True, 'roots': roots,
            'requests': [_hold_req(m / 'one.safetensors', roots, hold),
                         dict(_hold_req(m / 'two.safetensors', roots, hold), expect_size=1),  # changed: refused
                         {'op': 'rename', 'path': str(m / 'one.safetensors')},  # not a hold: refused
                         # dry_run off and a verify: still only planned
                         _hold_req(m / 'two.safetensors', roots, hold, dry_run=False, verify=[])],
            'idents': [str(m / 'one.safetensors'), str(m.parent / 'outside.safetensors')]}


def _check_plan_answer(res, m):
    r = res['results']
    assert [x['ok'] for x in r] == [True, False, False, True]
    assert r[0]['plan']['files'][0]['orig_path'] == str(m / 'one.safetensors')
    assert r[1]['code'] == 'changed' and 'changed on disk' in r[1]['error']
    assert r[2]['code'] == 'invalid'
    assert [f['name'] for f in r[3]['plan']['files']] == ['two.safetensors', 'two.json']
    assert 'id' not in r[3]['plan']
    one = os.lstat(m / 'one.safetensors')
    assert res['idents'][str(m / 'one.safetensors')]['ino'] == one.st_ino
    assert res['idents'][str(m.parent / 'outside.safetensors')] is None
    assert sorted(os.listdir(m)) == ['one.safetensors', 'two.json', 'two.safetensors']
    hold = Path(os.environ['RULZ_ML_HOLDING_WSL'])
    assert not hold.exists() or os.listdir(hold) == []


def test_hold_plan_op_answers_each_request_on_its_own_and_moves_nothing(plan_tree):
    m, roots, hold = plan_tree
    steps = []
    res = fsops.run_op(dict(_plan_request(m, roots, hold), side='wsl'), progress=lambda n, p: steps.append((n, p)))
    _check_plan_answer(res, m)
    assert steps == [(1, 'hold-plan')] * 4


def test_the_agent_reads_hold_plan_from_stdin(plan_tree, monkeypatch, capsys):
    from rulz_model_library import wsl_agent
    m, roots, hold = plan_tree
    data = json.dumps(_plan_request(m, roots, hold)).encode()
    monkeypatch.setattr(sys, 'stdin', type('In', (), {'buffer': io.BytesIO(data)})())
    assert wsl_agent.cmd_fileop(['-']) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.strip()]
    res = [x for x in lines if x.get('type') == 'result']
    assert len(res) == 1
    _check_plan_answer(res[0], m)


def test_the_agent_reads_nothing_but_hold_plan_from_stdin(plan_tree, monkeypatch, capsys):
    from rulz_model_library import wsl_agent
    m, roots, hold = plan_tree
    req = dict(_hold_req(m / 'one.safetensors', roots, hold))  # a real hold
    monkeypatch.setattr(sys, 'stdin', type('In', (), {'buffer': io.BytesIO(json.dumps(req).encode())})())
    assert wsl_agent.cmd_fileop(['-']) == 2
    assert (m / 'one.safetensors').exists()


def test_hold_plan_through_the_real_agent_process_on_stdin(plan_tree, monkeypatch):
    m, roots, hold = plan_tree
    seen = []
    real = wsl.run_agent

    def run_agent(distro, args, on_line, cancel=None, **kw):
        seen.append((list(args), kw.get('input_data') is not None, kw.get('cancel_grace')))
        return real(distro, args, on_line, cancel, **kw)

    monkeypatch.setattr(wsl, 'agent_command', lambda distro, args: [sys.executable, str(wsl.AGENT), *args])
    monkeypatch.setattr(wsl, 'run_agent', run_agent)
    res = fileops.run_wsl('Test', _plan_request(m, roots, hold))
    assert seen == [(['fileop', '-'], True, None)]
    _check_plan_answer(res, m)


# ---------------------------------------------------------------- WSL files: one agent run plans the batch

WROOT = Root('wsl-m', 'WSL models', 'wsl', '/home/u/models', 'custom')
WSL_FILES = ['/home/u/models/a.safetensors', '/home/u/models/b.safetensors', '/home/u/models/c.safetensors']


class WslAgent:
    """Scan answers three WSL files; hold-plan, hold (dry and real) and stat are answered from a small model of the
    folder. refuse: paths whose hold dry run is refused."""

    def __init__(self, monkeypatch):
        self.present = set(WSL_FILES)
        self.refuse = set()
        self.launches = []
        monkeypatch.setattr(wsl, 'run_agent', self.run_agent)

    @staticmethod
    def ident(path):
        return {'size': 90, 'mtime_ns': 1733000000500000000, 'ino': 100 + WSL_FILES.index(path), 'dev': 9}

    def hold_answer(self, r, dry):
        p = r['path']
        if p not in self.present:
            raise fsops.OpError('changed', 'The file is not there any more: rescan first.')
        if p in self.refuse:
            raise fsops.OpError('os', 'The folder of this file cannot be read (test).')
        out = {'holding': r['holding'], 'shared': '',
               'files': [{'orig_path': p, 'name': p.rsplit('/', 1)[1], 'size': 90, 'model': True,
                          'ident': self.ident(p)}]}
        if not dry:
            self.present.discard(p)
            out.update(id='20261213T000000Z-%08x' % WSL_FILES.index(p))
        return out

    def run_agent(self, distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None, cancel_grace=0,
                  input_data=None):
        if args[0] == 'scan':
            for p in WSL_FILES:
                on_line({'type': 'file', 'root': '/home/u/models', 'path': p, 'size': 90, 'mtime': 1733000000.5,
                         'is_link': False, 'real_path': p, 'format': 'safetensors', 'error': '',
                         'header': {'metadata': {}, 'tensor_count': 1, 'tensor_hints': {}, 'sig': 's'}})
            on_line({'type': 'done', 'count': len(WSL_FILES)})
            return 0
        assert args[0] == 'fileop'
        req = json.loads(input_data.decode() if args[1] == '-' else args[1])
        self.launches.append((req['op'], bool(req.get('dry_run')), args[1] == '-'))
        try:
            if req['op'] == 'hold-plan':
                results = []
                for r in req['requests']:
                    try:
                        results.append({'ok': True, 'plan': self.hold_answer(r, True)})
                    except fsops.OpError as e:
                        results.append({'ok': False, 'code': e.code, 'error': e.message})
                out = {'results': results, 'idents': {}}
            elif req['op'] == 'hold':
                out = self.hold_answer(req, bool(req.get('dry_run')))
            elif req['op'] == 'held-list':
                out = {'entries': []}
            else:
                raise AssertionError(req['op'])
        except fsops.OpError as e:
            on_line({'type': 'error', 'message': e.message, 'code': e.code})
            return 0
        on_line(dict(out, type='result'))
        return 0


def test_wsl_files_are_planned_in_one_agent_run(libs, monkeypatch):
    fake = WslAgent(monkeypatch)
    fake.refuse.add(WSL_FILES[1])
    lib = libs([WROOT], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    keys = ['wsl:' + p for p in WSL_FILES]
    ans = lib.plan_batch(keys)
    assert fake.launches == [('hold-plan', True, True)]  # one run, the list on stdin, no single dry runs
    assert [i['refusal'] for i in ans['items']] == ['', 'The folder of this file cannot be read (test).', '']
    assert [i['included'] for i in ans['items']] == [True, False, True]
    assert ans['items'][0]['model_ident'] == WslAgent.ident(WSL_FILES[0])


def test_a_failed_hold_plan_run_refuses_each_wsl_file(libs, monkeypatch):
    fake = WslAgent(monkeypatch)
    lib = libs([WROOT], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)

    def dead(distro, args, on_line, cancel=None, **kw):
        on_line({'type': 'error', 'path': '', 'message': 'the WSL helper stopped responding'})
        return -1

    monkeypatch.setattr(wsl, 'run_agent', dead)
    ans = lib.plan_batch(['wsl:' + p for p in WSL_FILES])
    assert all('stopped responding' in i['refusal'] for i in ans['items'])
    assert fake.launches == []


def test_wsl_batch_runs_each_file_through_the_agent(libs, monkeypatch):
    fake = WslAgent(monkeypatch)
    lib = libs([WROOT], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    keys = ['wsl:' + p for p in WSL_FILES]
    fp = lib.plan_batch(keys)['fingerprint']
    fake.launches.clear()
    lib.delete_many(keys, fingerprint=fp)
    last = wait_action(lib)['last']
    assert last['ok'], last
    # the confirm plans the list again in one run; then per file a fresh dry run and the real hold
    assert fake.launches == [('hold-plan', True, True)] + [('hold', True, False), ('hold', False, False)] * 3
    assert fake.present == set()


# ---------------------------------------------------------------- same-stem models: each file is planned again

def test_same_stem_models_are_each_planned_again_before_their_hold(libs, tmp_path, make_st, make_gguf):
    """x.safetensors and x.gguf share x.png: the first is held without it, then the second gains it as its side
    file. The batch plans each file again right before its hold, so the second is not refused as changed."""
    m = tmp_path / 'models'
    make_st(m / 'x.safetensors', {'w': ('F32', [4])})
    make_gguf(m / 'x.gguf')
    (m / 'x.png').write_bytes(b'png')
    lib = libs(roots_for(m))
    scan_and_wait(lib)
    keys = [win_key(m / 'x.safetensors'), win_key(m / 'x.gguf')]
    ans = lib.plan_batch(keys)
    assert all(i['included'] for i in ans['items'])
    assert any('shared' in w for w in ans['items'][1]['warnings'])
    lib.delete_many(keys, fingerprint=ans['fingerprint'])
    last = wait_action(lib)['last']
    assert last['ok'], last
    assert os.listdir(m) == []  # the side file went with the second model
    held = {h['files'][0]['name']: [f['name'] for f in h['files']] for h in lib.held()}
    assert held == {'x.safetensors': ['x.safetensors'], 'x.gguf': ['x.gguf', 'x.png']}


# ---------------------------------------------------------------- WSL keep pairs

class WslKeepAgent(WslAgent):
    """WslAgent plus hashes (a and b the same contents, c other), stat, idents and restore. hardlink: b shares a's
    device and inode. vanish: holding b takes a away too."""

    def __init__(self, monkeypatch):
        super().__init__(monkeypatch)
        self.hardlink = False
        self.vanish = False
        self.confirms = []

    def ident(self, path):
        if self.hardlink and path == WSL_FILES[1]:
            path = WSL_FILES[0]
        return {'size': 90, 'mtime_ns': 1733000000500000000, 'ino': 100 + WSL_FILES.index(path), 'dev': 9}

    def hold_answer(self, r, dry):
        out = super().hold_answer(r, dry)
        if not dry and self.vanish and r['path'] == WSL_FILES[1]:
            self.present.discard(WSL_FILES[0])
        return out

    def run_agent(self, distro, args, on_line, cancel=None, idle_timeout=None, stall_timeout=None, cancel_grace=0,
                  input_data=None):
        if args[0] == 'hash':
            p = args[-1]
            sha = ('a' if p != WSL_FILES[2] else 'c') * 64
            on_line({'type': 'hash', 'sha256': sha, 'size': 90, 'mtime': 1733000000.5})
            return 0
        if args[0] == 'fileop' and args[1] != '-':
            req = json.loads(args[1])
            if req['op'] == 'stat':
                self.launches.append(('stat', False, False))
                p = req['path']
                out = {'exists': False} if p not in self.present else {
                    'exists': True, 'is_link': False, 'is_file': True, 'st_dev': 9, 'size': 90,
                    'mtime': 1733000000.5}
                on_line(dict(out, type='result'))
                return 0
            if req['op'] == 'confirm-held':  # 0.9.0 round 3: the keeper look and the journal clear in one run
                self.launches.append(('confirm-held', False, False))
                there = req['keeper'] in self.present
                self.confirms.append(req)
                on_line({'type': 'result', 'exists': there, 'size': 90 if there else None,
                         'mtime': 1733000000.5 if there else None, 'confirmed': there, 'cleared': there,
                         'reason': '' if there else 'The kept copy is not there.'})
                return 0
            if req['op'] == 'restore':
                self.launches.append(('restore', bool(req.get('dry_run')), False))
                assert req['verify'][0]['dest'] == WSL_FILES[1]
                self.present.add(WSL_FILES[1])
                on_line({'type': 'result', 'files': [{'path': WSL_FILES[1]}], 'skipped': []})
                return 0
        if args[0] == 'fileop' and args[1] == '-':
            req = json.loads(input_data.decode())
            self.launches.append(('hold-plan', True, True))
            results = []
            for r in req['requests']:
                results.append({'ok': True, 'plan': self.hold_answer(r, True)})
            idents = {p: self.ident(p) for p in req['idents']}
            on_line({'type': 'result', 'results': results, 'idents': idents})
            return 0
        return super().run_agent(distro, args, on_line, cancel, idle_timeout, stall_timeout, cancel_grace,
                                 input_data)


def wsl_keep_lib(libs, monkeypatch):
    fake = WslKeepAgent(monkeypatch)
    lib = libs([WROOT], wsl_distro='Ubuntu-24.04')
    scan_and_wait(lib)
    hash_and_wait(lib)
    return fake, lib, ['wsl:' + p for p in WSL_FILES]


def test_wsl_keep_pair_checks_the_keeper_before_and_after(libs, monkeypatch):
    fake, lib, (a, b, c) = wsl_keep_lib(libs, monkeypatch)
    ans = lib.plan_batch([b], keep={b: a})
    assert ans['items'][0]['included'] and not ans['items'][0]['frees_no_space']
    assert 'other contents' in lib.plan_batch([c], keep={c: a})['items'][0]['refusal']
    fake.launches.clear()
    lib.delete_many([b], keep={b: a}, fingerprint=ans['fingerprint'])
    last = wait_action(lib)['last']
    assert last['ok'], last
    assert fake.launches == [('hold-plan', True, True), ('stat', False, False), ('hold', True, False),
                             ('hold', False, False), ('confirm-held', False, False)]
    (conf,) = fake.confirms
    assert conf['keeper'] == WSL_FILES[0] and conf['id'] and len(conf['nonce']) == 32
    assert fake.present == {WSL_FILES[0], WSL_FILES[2]}


def test_wsl_hard_link_frees_no_space(libs, monkeypatch):
    fake, lib, (a, b, c) = wsl_keep_lib(libs, monkeypatch)
    fake.hardlink = True
    (item,) = lib.plan_batch([b], keep={b: a})['items']
    assert item['frees_no_space'] and not item['included']


def test_wsl_keeper_that_vanishes_is_put_back(libs, monkeypatch):
    fake, lib, (a, b, c) = wsl_keep_lib(libs, monkeypatch)
    fake.vanish = True
    lib.delete_many([b], keep={b: a}, fingerprint=lib.plan_batch([b], keep={b: a})['fingerprint'])
    last = wait_action(lib)['last']
    assert not last['ok'] and batch.KEEPER_GONE in last['message'] and last['not_done_names'] == ['b.safetensors']
    assert ('restore', False, False) in fake.launches and WSL_FILES[1] in fake.present


# ---------------------------------------------------------------- closing during a batch (review fix 1)

def test_closing_during_a_wsl_hold_still_puts_the_file_back(libs, monkeypatch):
    fake, lib, (a, b, c) = wsl_keep_lib(libs, monkeypatch)
    fake.vanish = True
    real = fake.hold_answer

    def hold_answer(r, dry):
        out = real(r, dry)
        if not dry:
            lib._shutdown.set()  # close() begins while the file is moving
        return out

    fake.hold_answer = hold_answer
    lib.delete_many([b], keep={b: a}, fingerprint=lib.plan_batch([b], keep={b: a})['fingerprint'])
    last = wait_action(lib)['last']
    assert not last['ok'] and batch.KEEPER_GONE in last['message']
    assert WSL_FILES[1] in fake.present and ('restore', False, False) in fake.launches


def test_closing_during_a_wsl_hold_finishes_that_file_and_starts_no_other(libs, monkeypatch):
    fake, lib, (a, b, c) = wsl_keep_lib(libs, monkeypatch)
    real = fake.hold_answer

    def hold_answer(r, dry):
        out = real(r, dry)
        if not dry:
            lib._shutdown.set()
        return out

    fake.hold_answer = hold_answer
    fp = lib.plan_batch([b, c], keep={b: a})['fingerprint']
    lib.delete_many([b, c], keep={b: a}, fingerprint=fp)
    last = wait_action(lib)['last']
    assert last['message'].startswith('Stopped: the app is closing.')
    assert last['done_names'] == ['b.safetensors'] and last['not_done_names'] == ['c.safetensors']
    assert fake.present == {WSL_FILES[0], WSL_FILES[2]}
    assert [x for x in fake.launches if x[0] == 'hold' and not x[1]] == [('hold', False, False)]
