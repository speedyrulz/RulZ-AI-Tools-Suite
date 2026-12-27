"""Audit 2026-12-26: logs the trainer moved aside, the best LoRA's step, fixes the trainer refuses, and files read
without parsing what is not used.

No trainer, network or GPU is used."""
import json
import os
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
import yaml

from rulz_optimizer import _trainer_helper as helper
from rulz_optimizer import bridge, diagnose, estimate, export, heldout, marks, runs
from rulz_optimizer.knowledge import load
from rulz_optimizer.trainer_keys import DEFAULTS
from rulz_optimizer.ui import runs_page
from test_audit_2026_12_r2_ui_runs import open_page, race_files, row, write_run
from test_audit_2026_12_ui import env, wait_for, with_trainer  # noqa: F401 (env is a fixture)
from test_heldout import make, probe, sweep

APP = Path(__file__).resolve().parents[1]
TRAINER = APP.parent / 'RulzTrainer'
K = load(APP / 'knowledge')


# ---------------------------------------------------------------------------------------------------------------------
# a run that went on in its own folder: the trainer moved its earlier log aside
# ---------------------------------------------------------------------------------------------------------------------

LINE = '12:00:00 INFO step {}/2800 loss 0.2 avg 0.2 lr 1.0e-04 grad 0.1\n'
SWEPT = '12:00:00 INFO Region sweep at step {}: training pictures learned face 30%\n'
RESUMED = '12:30:00 INFO Resumed training state from out/r/state_001000 at step 1000\n'
FIRST = SWEPT.format(0) + ''.join(LINE.format(s) + (SWEPT.format(s) if s % 500 == 0 else '') for s in range(10, 2001, 10))
SECOND = RESUMED + ''.join(LINE.format(s) for s in range(1010, 2401, 10))
# steps 1500 and 2000 were thrown away by the resume at 1000, and the run is not swept again before 2500
SWEEPS = [sweep(0, first=True), sweep(500, 0.20, 0.18), sweep(1000, 0.30, 0.27), sweep(1500, 0.55, 0.28),
          sweep(2000, 0.80, 0.25)]


def resumed_run(base, name, *logs):
    """A run of these log parts (name, text), the oldest first; each was last written an hour after the one before."""
    path = make(base, name, probes=[probe(500, 40), probe(1000, 60)], rows=SWEEPS, status={'done': False, 'step': 2400},
                steps=2800, log_every=10)
    for i, (file, text) in enumerate(logs):
        (path / file).write_text(text, encoding='utf-8')
        os.utime(path / file, (1_700_000_000 + 3600 * i,) * 2)
    return runs.load_run(path)


def test_a_log_moved_aside_by_a_resume_counts_as_one_log_does(tmp_path):
    whole = resumed_run(tmp_path, 'a', ('train.log', FIRST + SECOND))
    parts = resumed_run(tmp_path, 'b', ('train_segment1.log', FIRST), ('train.log', SECOND))
    assert parts.loss_series == whole.loss_series and parts.loss_series[0][0] == 10 and len(parts.loss_series) == 240
    assert parts.lr_series == whole.lr_series
    for run in (whole, parts):
        assert [r.step for r in runs.sweep_rows(run)] == [0, 500, 1000]
        assert heldout.peak(runs.sweep_rows(run)) == (1000, 0.27)
        assert 'memorized' not in {f.symptom for f in diagnose.live_findings(run) + diagnose.detect(run)}


def test_an_out_of_memory_try_is_still_known_after_the_trainers_retry(tmp_path):
    note = ('[oom recovery] try 1 of 3: the last try ran out of {} at step 1200; carrying on from the newest state: '
            'carried on from state_001000, same settings. Its logs: train_oom1.log, console_oom1.log.\n')
    crashed = FIRST[:FIRST.index('step 1210/')].rsplit('\n', 1)[0] + '\n'
    said = crashed + 'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n'
    gpu, ram = note.format('GPU memory'), note.format('system memory')
    for name, logs in {'line': (('train_oom1.log', said), ('train.log', SECOND)),
                       'note': (('train_oom1.log', crashed), ('train.log', gpu + SECOND))}.items():
        run = resumed_run(tmp_path, name, *logs)
        assert 'out_of_memory' in {f.symptom for f in diagnose.detect(run)}, name
        assert run.loss_series[0][0] == 10
    # more block swap, the first fix, makes a run that ran out of system memory worse
    run = resumed_run(tmp_path, 'ram', ('train_oom1.log', crashed), ('train.log', ram + SECOND))
    assert 'out_of_memory' not in {f.symptom for f in diagnose.detect(run)}


def test_log_parts_are_read_in_the_order_they_were_written(tmp_path):
    names = ['train_segment1.log', 'train_oom1.log', 'train_segment2.log', 'train_segment10.log', 'train.log']
    for i, name in enumerate(names):
        (tmp_path / name).write_text('', encoding='utf-8')
        os.utime(tmp_path / name, (1_700_000_000 + 60 * i,) * 2)
    for other in ('train_notes.log', 'train_segment.log', 'console_segment1.log', 'train_segment1.log.bak'):
        (tmp_path / other).write_text(LINE.format(5), encoding='utf-8')
    assert [p.name for p in runs._log_parts(tmp_path)] == names
    for name in names:
        os.utime(tmp_path / name, (1_700_000_000,) * 2)  # copied without their times
    segments = [p.name for p in runs._log_parts(tmp_path) if 'segment' in p.name]
    assert segments == ['train_segment1.log', 'train_segment2.log', 'train_segment10.log']
    assert runs._log_parts(tmp_path)[-1].name == 'train.log'
    assert [p.name for p in runs._log_parts(tmp_path / 'gone')] == ['train.log']


def test_logs_an_earlier_run_left_in_the_folder_are_not_read(tmp_path):
    """The trainer gives a name again once its folder holds no LoRA, state or picture: old logs may still lie there."""
    old = FIRST + 'torch.OutOfMemoryError: CUDA out of memory\n'
    fresh = '12:00:00 WARNING no face found in 1 image\n' + ''.join(LINE.format(s) for s in range(10, 301, 10))
    run = resumed_run(tmp_path, 'r', ('train_segment1.log', old), ('train_segment2.log', SECOND), ('train.log', fresh))
    assert [s for s, _ in run.loss_series] == list(range(10, 301, 10))
    assert run.errors == ['12:00:00 WARNING no face found in 1 image']
    # that run went on in its turn, and its next part has not trained yet
    run = resumed_run(tmp_path, 's', ('train_segment1.log', old), ('train_segment2.log', fresh),
                      ('train.log', '12:30:00 INFO Loading the model\n'))
    assert len(run.loss_series) == 30 and not any('memory' in e for e in run.errors)


def test_a_stop_before_the_run_went_on_is_not_how_it_ended(tmp_path):
    """The next part may end before its resume line: a crash while the model loads is not the user's stop."""
    run = resumed_run(tmp_path, 'r', ('train_segment1.log', FIRST + '12:00:00 INFO Stop requested at step 2000\n'),
                      ('train.log', '12:30:00 INFO Loading the model\n'))
    assert run.stopped_at is None and len(run.loss_series) == 200
    run = resumed_run(tmp_path, 's', ('train_segment1.log', FIRST),
                      ('train.log', SECOND + '12:40:00 INFO Stop requested at step 2400\n'))
    assert run.stopped_at == 2400


# ---------------------------------------------------------------------------------------------------------------------
# the trainer's own best LoRA
# ---------------------------------------------------------------------------------------------------------------------

def lora(path, step=None):
    """A .safetensors file without tensors, its header as the trainer writes it."""
    head = json.dumps({'__metadata__': {} if step is None else {'format': 'pt', 'ss_steps': str(step)}}).encode()
    Path(path).write_bytes(struct.pack('<Q', len(head)) + head)


CURVE = [probe(250, 40), probe(500, 60), probe(750, 75), probe(1000, 90), probe(1250, 80), probe(1500, 70)]
ENDED = {'done': True, 'step': 1500}


def test_the_best_lora_is_offered_when_its_steps_own_file_is_gone(tmp_path):
    path = make(tmp_path, probes=CURVE, rows=None, files=['r_001250.safetensors', 'r_001500.safetensors'], status=ENDED)
    lora(path / 'r_best.safetensors', 1000)
    run = runs.load_run(path)
    assert [c.step for c in run.checkpoints if c.kind == 'best'] == [1000]
    best = runs.best_points(run)['combined']
    assert best.step == 1000
    assert [c.path.name for c in runs_page._checkpoints_near(run, best)] == ['r_best.safetensors']
    found = diagnose.usable_step(run)
    assert [c.path.name for c in runs_page.usable_checkpoints(run, found)] == ['r_best.safetensors']
    (path / 'r_001000.safetensors').write_bytes(b'lora')  # the step's own file comes first
    run = runs.load_run(path)
    assert [c.path.name for c in runs_page._checkpoints_near(run, best)] == ['r_001000.safetensors']


def test_a_best_lora_from_after_it_went_wrong_is_not_the_usable_step(tmp_path):
    probes = [probe(1000, 80), probe(1040, 90, body_missing=2)]
    path = make(tmp_path, probes=probes, rows=None, files=[], status=ENDED)
    lora(path / 'r_best.safetensors', 1040)
    run = runs.load_run(path)
    assert runs_page.usable_checkpoints(run, diagnose.usable_step(run)) == []


def test_both_files_of_a_two_expert_best_are_offered(tmp_path):
    path = make(tmp_path, probes=CURVE, rows=None, files=[], status=ENDED)
    for expert in ('high', 'low'):
        lora(path / f'r_best_{expert}_noise.safetensors', 1000)
    run = runs.load_run(path)
    assert [c.expert for c in runs_page._checkpoints_near(run, runs.best_points(run)['face'])] == ['high', 'low']


def test_a_races_winner_offers_its_own_best_only(tmp_path):
    path = race_files(tmp_path, 'A', [])
    lora(path / 'rr_A_best.safetensors', 800)
    run = runs.load_run(path)
    assert runs_page._checkpoints_near(run, runs.best_points(run)['combined']) == []
    lora(path / 'rr_B_best.safetensors', 800)
    run = runs.load_run(path)
    assert [c.path.name for c in runs_page._checkpoints_near(run, runs.best_points(run)['combined'])] == ['rr_B_best.safetensors']


@pytest.mark.parametrize('content', [b'', b'lora', b'\xff' * 40, struct.pack('<Q', 500) + b'{"__meta', struct.pack('<Q', 2) + b'[]',
                                     struct.pack('<Q', 22) + b'{"__metadata__": null}'],
                         ids=['empty', 'short', 'not a header', 'cut off', 'a list', 'no metadata'])
def test_a_best_lora_that_cannot_be_read_has_no_step(tmp_path, content):
    (tmp_path / 'r_best.safetensors').write_bytes(content)
    assert runs._saved_step(tmp_path / 'r_best.safetensors') is None
    lora(tmp_path / 'r_best.safetensors')  # an old file that does not say
    assert runs._saved_step(tmp_path / 'r_best.safetensors') is None
    assert runs._saved_step(tmp_path / 'gone.safetensors') is None


def test_a_downloaded_run_copies_the_best_lora(env):
    """The Fleet's default rules bring only the best LoRA of a run to this PC."""
    with_trainer(env, env.tmp)
    copied = []
    env.monkeypatch.setattr(bridge, 'comfy_target', lambda inst, src, arch, name: copied.append((src.name, name)) or
                            {'ok': True, 'state': 'same', 'target': 'x'})
    base = env.tmp / 'runs'
    lora(make(base, probes=CURVE, rows=None, files=[], status=ENDED) / 'r_best.safetensors', 1000)

    async def scenario(h):
        await open_page(h, base, 'r')
        assert any(t.startswith('Best combined: step 1000') and t.endswith('checkpoint r_best.safetensors')
                   for t in h.labels('runs'))
        assert 'Checkpoint r_best.safetensors' in h.labels('runs')
        h.click(h.button('Copy usable step to ComfyUI', 'runs'))
        await wait_for(lambda: bool(copied), what='the copy')
        assert copied[0][0] == 'r_best.safetensors' and '1000' in copied[0][1]
    env(scenario)


def test_a_file_left_elsewhere_is_not_called_never_saved(tmp_path):
    probes = [probe(500, 60), probe(1000, 90, body_missing=2)]
    saved = ['/workspace/output/r/r_000500.safetensors', 'C:\\out\\r\\r_001000.safetensors', '/w/r/r_best.safetensors', 7]
    path = make(tmp_path, probes=probes, rows=None, files=[], status={**ENDED, 'saved': saved})
    lora(path / 'r_best.safetensors', 1000)
    run = runs.load_run(path)
    found = diagnose.usable_step(run)
    assert runs_page.usable_checkpoints(run, found) == []
    assert runs_page.no_checkpoint_text(run, found) == 'Saved, but not in this folder: r_000500.safetensors.'
    for listed in (saved[1:], None, 'x'):
        run.status['saved'] = listed
        assert runs_page.no_checkpoint_text(run, found) == 'No checkpoint was saved near step 500.'


# ---------------------------------------------------------------------------------------------------------------------
# fixes the trainer refuses beside the run's other settings
# ---------------------------------------------------------------------------------------------------------------------

PROBED = {'probe_every': 250, 'face_refs': ['x'], 'body_refs': ['x'], 'probe_face_prompt': 'portrait photo of jane',
          'probe_body_prompt': 'full body photo of jane'}


def offered(key, symptom, config, model='krea2'):
    return [p.fix.set[key].value for p in diagnose.propose(K, model, [symptom], config) if key in p.fix.set]


@pytest.mark.parametrize('config', [{'finetune': True}, {'multi_gpu': 'data_parallel'}, {'multi_gpu': 'model_split'},
                                    {'gradient_checkpointing': False}])
def test_no_block_swap_where_the_trainer_refuses_it(config):
    for model in K.models:
        assert offered('block_swap', 'out_of_memory', config, model) == [], model
        assert diagnose.propose(K, model, ['out_of_memory'], config), 'the other fixes stay'
    assert offered('block_swap', 'out_of_memory', {'finetune': False, 'multi_gpu': 'off', 'gradient_checkpointing': True})
    assert offered('block_swap', 'out_of_memory', {})


def test_no_isolation_on_a_fine_tune():
    for model in K.models:
        assert offered('isolation', 'everyone_same_face', {'finetune': True}, model) == [], model
    assert offered('isolation', 'everyone_same_face', {'finetune': False})


def test_no_rotation_adapter_on_a_dora_run():
    for symptom in ('no_likeness', 'slow_likeness'):
        for model in K.models:
            assert 'oft' not in offered('network_type', symptom, {'dora': True}, model), (model, symptom)
    assert 'oft' in offered('network_type', 'slow_likeness', {'dora': False}, 'qwen_image21') + \
        offered('network_type', 'slow_likeness', {'dora': False}, 'krea2')


@pytest.mark.parametrize('change, fits', [
    ({}, True), ({'probe_every': 0}, False), ({'face_refs': [], 'body_refs': []}, False),
    ({'probe_body_prompt': ''}, False), ({'probe_body_prompt': 'a photo of jane outside'}, False),
    ({'probe_body_expect': 'none'}, False), ({'probe_body_prompt': '', 'probe_face_prompt': 'a Close-up  of jane'}, True),
    ({'probe_body_prompt': 'jane at the beach', 'probe_body_expect': 'full'}, True),
    ({'probe_body_prompt': '', 'probe_checks': ['standing_plain']}, True),
    ({'probe_body_prompt': '', 'isolation': True, 'datasets': [{'probe_body_prompt': 'full body of jane'}]}, True),
    ({'probe_body_prompt': '', 'isolation': False, 'datasets': [{'probe_body_prompt': 'full body of jane'}]}, False)])
def test_the_kept_share_is_only_offered_where_the_prompt_check_runs(change, fits):
    assert bool(offered('likeness_best_min_kept', 'lost_framing', {**PROBED, **change})) is fits


def test_the_frame_words_are_the_trainers():
    source = TRAINER / 'rulztrainer' / 'promptcheck.py'
    if not source.is_file():
        pytest.skip('no RulZ AI Trainer beside the app')
    block = re.search(r'^_WORDS = \(\n(.*?)^\)\n', source.read_text(encoding='utf-8'), re.M | re.S).group(1)
    words = [w for w in re.findall(r'"([^"]+)"', block) if w not in ('full', 'upper', 'headshot')]
    assert sorted(diagnose.FRAME_WORDS) == sorted([*words, 'headshot'])


# ---------------------------------------------------------------------------------------------------------------------
# reading only what is used: the trainer writes all of its settings into each run's config.yaml
# ---------------------------------------------------------------------------------------------------------------------

def parsed_sizes(monkeypatch, module):
    """The lengths of the YAML texts the module parses from now on."""
    sizes = []
    original = module.load_yaml
    monkeypatch.setattr(module, 'load_yaml', lambda text: sizes.append(len(text)) or original(text))
    return sizes


def library(base, name, **config):
    path = write_run(base, name, [row(100, 50)], steps=100, datasets=[{'path': 'C:/data/jane', 'resolutions': [1.0]}])
    text = yaml.safe_dump({**DEFAULTS, 'job_name': name, 'model_arch': 'krea2', 'batch_size': 2, **config}, sort_keys=False)
    (path / 'config.yaml').write_text(text, encoding='utf-8')
    return path


def test_only_races_are_parsed_when_the_other_seed_is_looked_for(tmp_path, monkeypatch):
    monkeypatch.setattr(runs_page, '_race_configs', {})
    sizes = parsed_sizes(monkeypatch, runs_page)
    plain = library(tmp_path, 'plain')
    assert 'race_configs: []' in (plain / 'config.yaml').read_text(encoding='utf-8')
    assert runs_page._race_config_of(plain) is None and sizes == []
    rows = [{'name': 'a'}, {'name': 'b', 'learning_rate': 5e-5}]
    race = library(tmp_path, 'race', race=True, race_configs=rows)
    assert runs_page._race_config_of(race)[1]['race_configs'] == rows and len(sizes) == 1
    # written another way: parsed, and not kept when it is no race
    (plain / 'config.yaml').write_text('{"job_name": "plain", "race_configs": []}', encoding='utf-8')
    assert runs_page._race_config_of(plain) is None and len(sizes) == 2
    assert runs_page._race_configs[str(plain / 'config.yaml')][1] is None


def test_the_speed_of_a_run_needs_few_of_its_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(estimate, 'SPEED_CACHE', {})
    datasets = [{'path': 'C:/data/jane', 'trigger': 'jane', 'resolutions': [0.25, 1.0]}, {'path': 'C:/data/bob'}]
    path = library(tmp_path, 'run', resolutions=[0.5], datasets=datasets)
    status = {'done': True, 'run_id': 'x1', 'clock': {'v': 1, 'rows': [[0, 0, 0], [100, 100, 200]]}}
    (path / 'status.json').write_text(json.dumps(status), encoding='utf-8')
    sizes = parsed_sizes(monkeypatch, export)
    speed, = estimate.run_speeds([tmp_path])
    whole = export.load_trainer_config(path / 'config.yaml')
    assert (speed.arch, speed.seconds_per_step, speed.batch_size, speed.run_id) == ('krea2', 2.0, 2, 'x1')
    assert speed.resolution == estimate.training_sizes(whole) == (512, 724, 1024)
    assert len(sizes) == 2 and sizes[0] < sizes[1] / 10


SHARED = ['C:/data/jane']


@pytest.mark.parametrize('text, light', [
    (yaml.safe_dump({**DEFAULTS, 'race': True, 'datasets': [{'path': 'a', 'text': 'x\n\nrace: 5\n'}], 'resolution': 768}), True),
    (yaml.safe_dump({'a': 'long words ' * 30, 'race': False, 'model_arch': 'krea2', 'batch_size': None}), True),
    ('# note\nrace: true\n\ndatasets:\n  - path: x\n# more\n  - path: y\n\nsteps: 5', True),
    (yaml.safe_dump({'datasets': SHARED, 'face_refs': SHARED, 'race': False}), True),  # the reference is the other's
    (yaml.safe_dump({'body_refs': SHARED, 'datasets': SHARED}), False),
    ('{"race": true,\n"model_arch": "krea2"}\n', False), ('"race": true\nbatch_size: 2\n', False),
    ('---\nrace: true\n', False), ('steps: 5\n', False), ('race : true\nbatch_size: 2\n', False), ('', False)])
def test_a_config_read_in_part_says_the_same(tmp_path, text, light):
    path = tmp_path / 'config.yaml'
    path.write_text(text, encoding='utf-8')
    whole, some = export.load_trainer_config(path), export.load_trainer_config(path, estimate.SPEED_KEYS)
    assert {k: v for k, v in some.items() if k in estimate.SPEED_KEYS} == \
        {k: v for k, v in whole.items() if k in estimate.SPEED_KEYS}
    assert (export._load_only(text, estimate.SPEED_KEYS) is not None) is light


def test_the_run_id_is_read_without_the_rest_of_the_status(tmp_path, monkeypatch):
    status = {'done': True, 'run_id': '20261226-"ä"', 'error': 'said "run_id": "no" here',
              'probes': [{'step': s, 'combined': 0.5} for s in range(500)]}
    (tmp_path / 'status.json').write_text(json.dumps(status), encoding='utf-8')
    sizes = []
    original = json.loads
    monkeypatch.setattr(json, 'loads', lambda text, **kw: sizes.append(len(text)) or original(text, **kw))
    assert helper._read_status_run_id(tmp_path) == '20261226-"ä"'
    assert len(sizes) == 1 and sizes[0] < 50


@pytest.mark.parametrize('text', [
    '{"a": {"run_id": "inner"}, "run_id": "outer"}', '{"run_id": 12}', '{"run_id": true}', '{"run_id": null}', '{"run_id": " "}',
    '{"run_id": "x", "probes": [', '{"error": "run_id"}', '[{"run_id": 5}]', '', '{"run_id": "x"}\n'])
def test_a_run_id_is_what_the_whole_status_says(tmp_path, text):
    (tmp_path / 'status.json').write_text(text, encoding='utf-8')
    assert helper._read_status_run_id(tmp_path) == marks.run_id_of(tmp_path)
