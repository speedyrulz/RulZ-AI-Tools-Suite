"""0.40.1: a reused job name no longer blocks the local queue, and the export log follows the name."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from rulz_optimizer import bridge, lineage
from test_audit_2026_12_ui import (env, open_run_and_propose, make_run,  # noqa: F401 (env is a fixture)
                                   runs_buttons, settle, wait_for, with_trainer)

CONFIG = """import yaml
class TrainConfig:
    def __init__(self, d):
        self.d = dict(d)
        self.job_name = d.get('job_name', '')
        self.output_dir = d.get('output_dir', 'output')
        self.resume_state = d.get('resume_state', '')
    @classmethod
    def load(cls, p): return cls(yaml.safe_load(open(p, encoding='utf-8')) or {})
    def validate(self): pass
    def to_dict(self): return dict(self.d, job_name=self.job_name)
"""

QUEUE = """import contextlib, json
class TrainQueue:
    def __init__(self, path):
        self.path = path
        self.held = False
        self.lock = self._lock()
    @contextlib.contextmanager
    def _lock(self):
        self.held = True
        yield
        self.held = False
    def snapshot(self):
        assert self.held, 'read without the lock'
        try:
            return json.loads(self.path.read_text())
        except OSError:
            return {'waiting': []}
    def add(self, config, label=''):
        assert self.held, 'added without the lock'
        data = self.snapshot()
        data['waiting'].append({'job': config['job_name'], 'config': config})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data))
        return {'id': 'x1', 'job': config['job_name']}
"""

# the trainer's rule in short: a taken name takes the next free one; a run carrying on its own state keeps it
RUNPLAN = """import os
from pathlib import Path
def name_in(name, names):
    return name in set(names)
def _holds(folder):
    return folder.is_dir() and any(p.suffix == '.safetensors' for p in folder.iterdir())
def _free(name, busy, out):
    return next(c for c in (f'{name}_{n:03d}' for n in range(1, 99)) if c not in busy and not _holds(Path(out) / c))
def job_name_taken(name, out, resume='', busy=()):
    d = Path(out) / name
    return None if not _holds(d) or resume else _free(name, set(busy), out)
def settle_job_name(cfg, busy=(), in_use=()):
    if cfg.resume_state:
        return None
    old = cfg.job_name
    if old in in_use:
        cfg.job_name = _free(old, set(busy), cfg.output_dir)
        return old, 'is already running or queued'
    free = job_name_taken(old, cfg.output_dir, '', busy)
    if free is None:
        return None
    cfg.job_name = free
    return old, "already has an earlier run's files"
"""


def make_trainer(tmp_path: Path, runplan: bool = True) -> Path:
    root = tmp_path / 'trainer'
    pkg = root / 'rulztrainer'
    pkg.mkdir(parents=True)
    for name, text in (('__init__.py', ''), ('config.py', CONFIG), ('train_queue.py', QUEUE),
                       ('runplan.py', RUNPLAN if runplan else '')):
        (pkg / name).write_text(text, encoding='utf-8')
    return root


def install(root: Path) -> bridge.TrainerInstall:
    return bridge.TrainerInstall(root, Path(sys.executable), None)


def queue(root: Path, job: str, **extra):
    cfg = root.parent / 'c.yaml'
    cfg.write_text(json.dumps({'job_name': job, **extra}), encoding='utf-8')
    return bridge.queue_local(install(root), cfg, 'lbl')


def waiting(root: Path) -> list[str]:
    return [e['job'] for e in json.loads((root / 'output' / '_queue.json').read_text())['waiting']]


def put_lora(root: Path, job: str) -> None:
    (root / 'output' / job).mkdir(parents=True)
    (root / 'output' / job / 'a.safetensors').write_bytes(b'x')


def test_a_waiting_name_gets_the_next_free_one(tmp_path):
    root = make_trainer(tmp_path)
    first = queue(root, 'anna')
    second = queue(root, 'anna')
    assert first[0] and first.job == 'anna' and 'because' not in first[1]
    ok, message = second
    assert ok and second.job == 'anna_001' and waiting(root) == ['anna', 'anna_001']
    assert "It is named 'anna_001' because 'anna' is already running or queued." in message and 'WebUI' in message


def test_a_name_with_an_earlier_runs_files_gets_a_new_one(tmp_path):
    root = make_trainer(tmp_path)
    put_lora(root, 'anna')  # found from the config's relative output_dir: the helper works in the trainer's folder
    result = queue(root, 'anna')
    assert result.job == 'anna_001' and waiting(root) == ['anna_001']


@pytest.mark.parametrize('alive', [True, False])
def test_the_running_job_counts_only_while_its_process_lives(tmp_path, alive):
    root = make_trainer(tmp_path)
    (root / 'psutil.py').write_text(
        'class Process:\n'
        '    def __init__(self, pid):\n'
        '        if pid != 7: raise ValueError(pid)\n'
        '    def create_time(self): return 100.0\n', encoding='utf-8')
    (root / '.webui_job.json').write_text(json.dumps(
        {'pid': 7, 'create_time': 100.0 if alive else 500.0, 'job_dir': str(root / 'output' / 'anna')}),
        encoding='utf-8')
    assert queue(root, 'anna').job == ('anna_001' if alive else 'anna')


def test_a_run_carrying_on_its_own_state_is_refused_while_queued(tmp_path):
    root = make_trainer(tmp_path)
    assert queue(root, 'anna')[0]
    ok, message = queue(root, 'anna', resume_state='output/anna/state_10')
    assert not ok and message.startswith('Not queued:') and 'training state' in message and waiting(root) == ['anna']


def test_an_older_trainer_refuses_a_taken_name(tmp_path):
    root = make_trainer(tmp_path, runplan=False)
    assert queue(root, 'anna')[0]
    ok, message = queue(root, 'anna')
    assert not ok and 'already running or queued' in message and 'Pick another job name' in message
    put_lora(root, 'ben')
    ok, message = queue(root, 'ben')
    assert not ok and "earlier run's files" in message
    (root / 'output' / 'cara' / 'state_5').mkdir(parents=True)
    assert not queue(root, 'cara')[0]
    assert queue(root, 'dora')[0] and waiting(root) == ['anna', 'dora']


@pytest.mark.parametrize('name,renamed', [('j', False), ('j_001', True)])
def test_vast_reads_the_queued_name(tmp_path, monkeypatch, name, renamed):
    root = make_trainer(tmp_path)
    (root / 'scripts' / 'vast').mkdir(parents=True)
    (root / 'scripts' / 'vast' / 'rulz_fleet.py').write_text('', encoding='utf-8')
    out = json.dumps({'queued': [{'id': '1', 'job': name}]})
    monkeypatch.setattr(bridge, '_run', lambda *a: (0, out))
    result = bridge.queue_vast(install(root), tmp_path / 'c.yaml', 'j', [])
    ok, message = result
    assert ok and result.job == name and name in message
    assert ("because 'j' was taken" in message) is renamed


def test_the_export_log_has_the_name_the_queue_gave(env):
    def renamed(inst, path, label):
        return bridge.QueueResult(True, 'Queued anna_001.', 'anna_001')

    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'queue_local', renamed)

    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        make_run(base, 'runA')
        await open_run_and_propose(h, base)
        h.click(runs_buttons(h)['Queue locally'])

        def rows():
            path = lineage.exports_path()
            return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []

        await wait_for(lambda: rows(), what='the export log line')
        await settle(0.1)
        [row] = rows()  # no line under the name that was not used: it may be another run's
        assert row['job'] == 'anna_001' and row['fixes'] and row['values']
    env(scenario)


def test_an_older_trainers_own_folder_rule_is_used(tmp_path):
    """RulZ AI Trainer before 4.140.0 has job_name_taken (which also counts probe pictures) but no settle_job_name."""
    root = make_trainer(tmp_path)
    (root / 'rulztrainer' / 'runplan.py').write_text(
        'from pathlib import Path\n'
        'def job_name_taken(name, out, resume="", busy=()):\n'
        '    return name + "_2" if (Path(out) / name / "probes").is_dir() and not resume else None\n', encoding='utf-8')
    (root / 'output' / 'eva' / 'probes').mkdir(parents=True)
    assert not queue(root, 'eva')[0]
    assert queue(root, 'eva', resume_state='output/eva/state_10')[0]


def test_an_older_trainer_may_carry_a_run_on_from_its_own_state(tmp_path):
    root = make_trainer(tmp_path, runplan=False)
    (root / 'output' / 'ben' / 'state_10').mkdir(parents=True)
    assert queue(root, 'ben', resume_state='output/ben/state_10')[0]
    assert not queue(root, 'ben', resume_state='output/other/state_10')[0]
