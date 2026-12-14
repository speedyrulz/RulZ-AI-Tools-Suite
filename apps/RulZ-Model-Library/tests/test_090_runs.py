"""0.9.0 LoRA run view (Library.runs_view, batch.file_number): runs with at least two linked files, the epoch or step
of each file from its name, a preview next to the file, and sample pictures only for the RulZ Trainer's own layout
(<job>_<step:06d>.safetensors, <job folder>/samples/step<step:06d>_<i>.png, as apps/RulzTrainer writes them)."""
import json
import time

import pytest

from rulz_model_library import sources
from rulz_model_library.batch import file_number
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library

PNG = b'\x89PNG\r\n\x1a\n' + b'\0' * 32


def wait_until(cond, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.mark.parametrize('name,folder,job,want', [
    ('job1_000100.safetensors', '', 'job1', {'step': 100, 'epoch': None, 'trainer': True}),
    ('job1_best.safetensors', '', 'job1', {'step': None, 'epoch': None, 'trainer': False}),
    ('job1.safetensors', '', 'job1', {'step': None, 'epoch': None, 'trainer': False}),
    ('face_v2-000004.safetensors', '', '', {'step': None, 'epoch': 4, 'trainer': False}),
    ('face_epoch12.safetensors', '', '', {'step': None, 'epoch': 12, 'trainer': False}),
    ('face-e3.safetensors', '', '', {'step': None, 'epoch': 3, 'trainer': False}),
    ('face_step2500.safetensors', '', '', {'step': 2500, 'epoch': None, 'trainer': False}),
    ('job1_race_a_000300.safetensors', '', 'job1', {'step': 300, 'epoch': None, 'trainer': False}),
    ('lora.safetensors', 'C:\\out\\job\\state_000200', '', {'step': 200, 'epoch': None, 'trainer': False}),
    ('lora.safetensors', '', '', {'step': None, 'epoch': None, 'trainer': False}),
])
def test_file_number(name, folder, job, want):
    assert file_number(name, folder, job) == want


@pytest.fixture
def trainer(tmp_path, make_st):
    out = tmp_path / 'out'
    job = out / 'job1'
    for i, step in enumerate((200, 100)):
        make_st(job / ('job1_%06d.safetensors' % step), {'w': ('F32', [4 + i])}, {'s': str(step)})
    make_st(job / 'job1.safetensors', {'w': ('F32', [7])})
    (job / 'job1_000100.png').write_bytes(PNG)  # the preview next to a file
    samples = job / 'samples'
    samples.mkdir()
    for n in ('step000100_1.png', 'step000100_0.png', 'step000200_0.png', 'race_a_step000100_0.png', 'notes.txt'):
        (samples / n).write_bytes(PNG if n.endswith('.png') else b'x')
    (samples / 'step000200_1.png').write_bytes(b'not a picture')
    # a second run with one file only: not listed
    make_st(out / 'job2' / 'job2_000050.safetensors', {'w': ('F32', [11])})
    hist = out / '_history'
    hist.mkdir()
    for rid, j, started in (('run-1', 'job1', 1000.0), ('run-2', 'job2', 2000.0)):
        (hist / (rid + '.json')).write_text(json.dumps({
            'id': rid, 'job': j, 'job_dir': str(out / j), 'started': started, 'arch': 'flux2',
            'config_all': {'trigger_word': 'ohwx'}}))
    return out


def test_runs_view(tmp_path, trainer):
    lib = Library(Settings(roots=[Root('t', 'Trainer', 'win', str(trainer), 'trainer')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    try:
        lib.rescan()
        wait_until(lambda: not lib.scan_status()['running'])
        wait_until(lambda: lib.file('win:' + str(trainer / 'job1' / 'job1.safetensors'))['run'] is not None)
        (run,) = lib.runs_view()
        assert run['run_id'] == 'run-1' and run['job'] == 'job1' and run['started'] == 1000.0
        assert run['trigger_word'] == 'ohwx'
        names = [f['name'] for f in run['files']]
        assert names == ['job1_000100.safetensors', 'job1_000200.safetensors', 'job1.safetensors']
        f100, f200, final = run['files']
        assert f100['step'] == 100 and f100['epoch'] is None and f100['side'] == 'win' and f100['how'] == 'folder'
        assert f100['key'] == 'win:' + str(trainer / 'job1' / 'job1_000100.safetensors') and f100['size'] > 0
        assert f100['preview'] == str(trainer / 'job1' / 'job1_000100.png')
        samples = trainer / 'job1' / 'samples'
        assert f100['samples'] == [str(samples / 'step000100_0.png'), str(samples / 'step000100_1.png')]
        assert f200['samples'] == [str(samples / 'step000200_0.png')] and f200['preview'] == ''
        assert final['step'] is None and final['samples'] == []
        assert set(f100) == {'key', 'name', 'path', 'side', 'size', 'mtime', 'epoch', 'step', 'how', 'preview',
                             'samples'}
    finally:
        lib.close()
