"""Regression tests for the second 2026-12 audit: reading and diagnosing runs (runs-1 to runs-12)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import yaml

from rulz_optimizer import advisor, diagnose, lineage, runs
from test_audit_2026_12_ui import env, find_runs, wait_for  # noqa: F401  (env is a fixture)


def make(tmp_path, rows=(), config=None, status=None, log=(), files=(), probes=(), name='job'):
    """A run folder as the trainer leaves it, loaded. files: empty checkpoints; probes: empty probe images."""
    path = tmp_path / name
    (path / 'probes').mkdir(parents=True)
    cfg = {'job_name': name, 'model_arch': 'krea2', **(config or {})}
    (path / 'config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
    (path / 'status.json').write_text(json.dumps(status or {}), encoding='utf-8')
    (path / 'likeness.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    (path / 'train.log').write_text(''.join(line + '\n' for line in log), encoding='utf-8')
    for file in files:
        (path / f'{file}.safetensors').write_bytes(b'')
    for image in probes:
        (path / 'probes' / image).write_bytes(b'')
    return runs.load_run(path)


def row(step, score, racer='', **more):
    out = {'step': step, 'face_norm': score, 'combined_ema': score, 'scale': {'face': [10, 80]}, **more}
    return {**out, 'images': [f'{racer}_step{step:06d}_face_0.png']} if racer else out


def symptoms(findings):
    return {f.symptom for f in findings}


def of_racer(findings, symptom):
    """The racers a symptom was reported for ('' : for the run)."""
    return sorted(f.detail.split(':')[0] if f.detail[1:2] == ':' else '' for f in findings if f.symptom == symptom)


# ---------------------------------------------------------------- runs-1: raw scores under the *_norm keys

def test_runs1_an_empty_scale_means_raw_scores(tmp_path):
    raw = make(tmp_path, [row(s, v, scale={}) for s, v in ((100, 15), (200, 25), (300, 35))], name='raw')
    assert {p.scale for p in raw.probes} == {'raw'}
    found = symptoms(diagnose.detect(raw))
    assert 'raw_score_scale' in found and not found & {'no_likeness', 'slow_likeness'}
    norm = make(tmp_path, [row(s, v) for s, v in ((100, 5), (200, 10), (300, 15))], name='norm')
    assert {p.scale for p in norm.probes} == {'norm'} and 'no_likeness' in symptoms(diagnose.detect(norm))


def test_runs1_rows_without_a_scale_key_still_go_by_their_keys(tmp_path):
    old = make(tmp_path, [{'step': 1, 'face_norm': 5, 'combined': 5}, {'step': 2, 'combined_norm': 5, 'scale': {}}])
    assert [p.scale for p in old.probes] == ['norm', 'norm']


# ---------------------------------------------------------------- runs-2: "nan" as a word only

@pytest.mark.parametrize('line', [
    r'WARNING Skipping unreadable image D:\datasets\nancy\img01.jpg',
    'WARNING Skipping unreadable image /data/fernanda/img01.jpg',
    'WARNING The captions are predominantly tags',
    'WARNING finetune_step_in_backward: each layer steps as soon as its gradient is complete, and a layer whose '
    'gradient is not finite is left out of its step while the others step'])
def test_runs2_harmless_warnings_are_no_divergence(tmp_path, line):
    run = make(tmp_path, log=[line])
    assert run.errors and 'nan_or_diverged' not in symptoms(diagnose.detect(run) + diagnose.live_findings(run))


@pytest.mark.parametrize('line', [
    'WARNING Step 12 left out: its gradients are not finite; the LoRA is unchanged (1 in a row)',
    'WARNING Step 12: 3 layer(s) left out, their gradients are not finite; the other 9 stepped in the backward pass',
    'WARNING 4 step(s) of this run were left out for non-finite gradients',
    'ERROR Nothing saved after the error: the LoRA holds non-finite weights at step 12',
    'ERROR The gradients were not finite for 25 steps in a row: the run is diverging.',
    'ERROR loss is NaN', 'step 10/100 loss nan avg 0.1 lr 1e-4'])
def test_runs2_real_divergence_is_still_found(tmp_path, line):
    assert 'nan_or_diverged' in symptoms(diagnose.detect(make(tmp_path, log=[line])))


# ---------------------------------------------------------------- runs-3 / runs-7: checkpoint and image names

def test_runs3_both_files_of_an_expert_pair_are_checkpoints(tmp_path):
    names = [f'job{part}_{e}_noise' for part in ('_000200', '_best', '') for e in ('high', 'low')]
    run = make(tmp_path, files=names)
    assert {(c.step, c.kind, c.expert) for c in run.checkpoints} == {
        (step, kind, e) for step, kind in ((200, 'periodic'), (None, 'best'), (None, 'final')) for e in ('high', 'low')}


def test_runs3_an_extra_rank_keeps_its_step(tmp_path):
    run = make(tmp_path, files=['job_000200', 'job_000200_r16', 'jobs_000300', 'job_switch1_sigmoid_000400'])
    assert [(c.path.stem, c.step) for c in run.checkpoints] == [('job_000200', 200), ('job_000200_r16', 200)]


def test_runs7_preset_and_per_person_probe_images_are_listed_faces_first(tmp_path):
    images = ['step000200_check-full_studio_0.png', 'step000200_check-headshot_neutral_0.png', 'step000200_face_0.png',
              'step000200_body_0.png', 'step000200_anna_face_0.png', 'step000200_anna_check-upper_cafe_0.png']
    run = make(tmp_path, probes=images)
    listed = [p.name for p in run.probe_images[200]]
    assert sorted(listed) == sorted(images)
    assert not any('check-' in n for n in listed[:3])
    assert [p.name for p in runs.probe_images_of(run)[200]] == listed  # no person is taken for a racer


def test_runs7_racer_prefix_is_still_read(tmp_path):
    run = make(tmp_path, probes=['low_lr_step000200_check-full_studio_0.png', 'low_lr_step000200_anna_face_0.png'])
    assert set(run.probe_images_by_racer) == {('low_lr', 200)}


def test_runs7_per_person_best_files_are_checkpoints(tmp_path):
    run = make(tmp_path, files=['job_best_anna', 'job_best_face_anna', 'job_low_best'])
    assert {c.path.stem: c.kind for c in run.checkpoints} == {
        'job_best_anna': 'best_anna', 'job_best_face_anna': 'best_face_anna', 'job_low_best': 'racer'}


# ---------------------------------------------------------------- runs-4: a resume from an earlier state

def test_runs4_probes_a_resume_went_back_over_are_gone(tmp_path):
    rows = [row(s, v) for s, v in ((500, 30), (1000, 50), (1200, 70), (1500, 80), (1200, 55), (1500, 66), (2000, 60))]
    run = make(tmp_path, rows)
    assert [(p.step, p.combined) for p in run.probes] == [(500, 30), (1000, 50), (1200, 55), (1500, 66), (2000, 60)]
    best = runs.best_points(run)['combined']
    assert (best.step, best.combined) == (1500, 66)


def test_runs4_racers_sharing_step_numbers_replace_only_their_own_rows(tmp_path):
    rows = [row(100, 1, 'a'), row(200, 2, 'a'), row(100, 3, 'b'), row(200, 4, 'b'), row(200, 5, 'a'), row(300, 6)]
    run = make(tmp_path, rows)
    assert [(p.racer, p.step, p.combined) for p in run.probes] == [
        ('a', 100, 1), ('b', 100, 3), ('b', 200, 4), ('a', 200, 5), ('', 300, 6)]


# ---------------------------------------------------------------- runs-5: the next config starts fresh

def test_runs5_next_config_does_not_resume_the_old_run(tmp_path):
    run = make(tmp_path, config={'resume_state': '/out/job/state_001000', 'resume_force': True,
                                 'finetune_resume': 'delta.safetensors', 'resume_from': 'start.safetensors'})
    cfg = diagnose.next_config(run, [], [])
    assert not {'resume_state', 'resume_force', 'finetune_resume'} & set(cfg)
    assert cfg['resume_from'] == 'start.safetensors'  # a chosen starting LoRA stays
    assert run.config['resume_state']


# ---------------------------------------------------------------- runs-6: the probe table for the AI

def table(knowledge, run):
    text = advisor.build_context(knowledge, 'krea2', run=run)
    rows = [[c.strip() for c in line.strip('|').split('|')] for line in text.splitlines() if line.startswith('|')]
    start = next(i for i, r in enumerate(rows) if 'step' in r and 'combined' in r)
    return rows[start], rows[start + 2:]


@pytest.mark.parametrize('n', [50, 51, 52, 200])
def test_runs6_the_ai_gets_the_best_and_the_last_probe(tmp_path, knowledge, n):
    values = [20 + i / 10 for i in range(n)]
    values[n - 4], values[-1] = 90, 5
    head, rows = table(knowledge, make(tmp_path, [row(20 * (i + 1), v) for i, v in enumerate(values)]))
    steps = [int(r[0]) for r in rows]
    assert head[0] == 'step' and steps[-1] == 20 * n and 20 * (n - 3) in steps
    assert steps == sorted(set(steps)) and len(steps) <= 60


def test_runs6_every_racer_is_named_and_none_is_left_out(tmp_path, knowledge):
    rows = [row(10 * i, v + i / 10, racer) for i in range(1, 41) for racer, v in (('a', 50), ('b', 20))]
    head, shown = table(knowledge, make(tmp_path, rows))
    column = head.index('racer')
    for racer in ('a', 'b'):
        steps = [int(r[head.index('step')]) for r in shown if r[column] == racer]
        assert steps == sorted(set(steps)) and steps[-1] == 400


# ---------------------------------------------------------------- runs-8 / runs-9: races

def test_runs8_the_last_one_racing_keeps_its_later_probes_without_a_winner(tmp_path):
    rows = [row(100, 60, 'a'), row(100, 40, 'b'), row(200, 70, 'a'), row(300, 45), row(400, 20)]
    race = {'names': ['a', 'b'], 'winner': None, 'last': 'a', 'alive': ['a']}
    run = make(tmp_path, rows, status={'race': race})
    assert of_racer(diagnose.live_findings(run), 'peaked_early') == ['a']
    assert [p.step for p in runs.main_probes(run)] == [100, 200, 300, 400]
    assert runs.best_points(run)['combined'].step == 200
    # a winner that is not the last one racing does not get those rows
    run.race = {**race, 'winner': 'b'}
    assert [p.step for p in runs.main_probes(run)] == [100]


RACE_ROWS = [row(100, 40, 'a'), row(100, 40, 'b'), row(200, 50, 'a'), row(200, 50, 'b')]


def test_runs9_a_racers_loss_and_rate_are_its_own(tmp_path):
    log = ['INFO [a] step 10/200 loss nan avg 0.1 lr 1.00e-04 grad 1', 'INFO [b] step 10/200 loss 0.1 avg 0.1 lr 1.00e-07 grad 1',
           'INFO [a] step 20/200 loss 0.1 avg 0.1 lr 1.00e-04 grad 1', 'INFO [b] step 20/200 loss 0.1 avg 0.1 lr 1.00e-07 grad 1']
    run = make(tmp_path, RACE_ROWS, log=log, config={
        'optimizer': 'adamw8bit', 'race_configs': [{'name': 'a'}, {'name': 'b', 'optimizer': 'automagic3'}]})
    found = diagnose.detect(run)
    assert of_racer(found, 'nan_or_diverged') == ['a']
    assert of_racer(found, 'lr_collapsed') == ['b']
    assert of_racer(diagnose.live_findings(run), 'nan_or_diverged') == ['a']


def test_runs9_what_the_whole_run_reports_is_said_once(tmp_path):
    log = ['WARNING Step 12 left out: its gradients are not finite; the LoRA is unchanged (1 in a row)',
           'torch.OutOfMemoryError: CUDA out of memory']
    run = make(tmp_path, RACE_ROWS, log=log, status={'skipped_steps': 1})
    for found in (diagnose.detect(run), diagnose.live_findings(run)):
        assert of_racer(found, 'nan_or_diverged') == [''] and of_racer(found, 'out_of_memory') == ['']
        assert 'no_likeness_probes' not in symptoms(found)


def test_runs9_lines_after_the_race_belong_to_the_last_one_racing(tmp_path):
    race = {'names': ['a', 'b'], 'winner': 'a', 'last': 'a'}
    log = ['INFO [a] step 100/300 loss 0.1 avg 0.1 lr 1e-4', 'INFO step 300/300 loss nan avg 0.1 lr 1e-4']
    run = make(tmp_path, RACE_ROWS + [row(300, 55)], log=log, status={'race': race})
    assert of_racer(diagnose.detect(run), 'nan_or_diverged') == ['a']


# ---------------------------------------------------------------- runs-10 to runs-12

@pytest.mark.parametrize('change', [{'isolation_keep_optimizer': True}, {'optimizer': 'hull'}])
def test_runs10_no_adamw_rate_for_an_optimizer_isolation_keeps(tmp_path, knowledge, change):
    config = {'optimizer': 'automagic3', 'learning_rate': 1e-4, 'isolation': True, 'dop_weight': 1.0,
              'network_type': 'lora', 'lora_rank': 32, 'lora_alpha': 1}
    assert diagnose.alpha_findings(make(tmp_path, config=config, name='swapped'), knowledge)
    assert not diagnose.alpha_findings(make(tmp_path, config={**config, **change}), knowledge)


def test_runs11_a_crashed_run_is_told_from_a_finished_one(tmp_path):
    rows = [row(100, 50), row(200, 60)]
    parent = make(tmp_path, rows, status={'done': True}, name='parent')
    crashed = make(tmp_path, rows, status={'done': True, 'stage': 'error', 'error': 'disk full'}, name='crashed')
    assert crashed.finished  # (it stops the live check)
    assert lineage.compare(parent, crashed).verdict != lineage.compare(parent, parent).verdict
    assert 'disk full' in runs.run_error(crashed) and not runs.run_error(parent)
    assert runs.run_error(make(tmp_path, status={'done': True, 'stage': 'error'}, name='no-text'))
    assert isinstance(runs.run_error(make(tmp_path, status={'error': {'a': 1}}, name='odd')), str)


def test_runs11_the_run_page_shows_why_the_run_stopped(env):
    make(env.tmp / 'runs', [row(100, 50), row(200, 60)], name='crashed',
         status={'done': True, 'stage': 'error', 'error': 'disk full'}, log=[f'WARNING note {i}' for i in range(8)])

    async def scenario(h):
        select = await find_runs(h, env.tmp / 'runs')
        select.set_value(str(env.tmp / 'runs' / 'crashed'))
        await wait_for(lambda: 'What the numbers show' in h.labels('runs'), what='the run page')
        text = '\n'.join(h.labels('runs'))
        assert 'disk full' in text and '| finished |' not in text
    env(scenario)


def test_runs12_the_base_models_own_miss_does_not_count(tmp_path):
    one = make(tmp_path, [row(0, 0, body_missing=2), row(100, 40, body_missing=1), row(200, 60)], name='one')
    assert 'lost_framing' not in symptoms(diagnose.detect(one))
    two = make(tmp_path, [row(0, 0), row(100, 40, body_missing=1), row(200, 60, body_missing=1)], name='two')
    assert 'lost_framing' in symptoms(diagnose.detect(two))


# ---------------------------------------------------------------- review of the fixes

OLD_ROWS = [row(500, 30), row(1000, 50), row(1200, 70), row(1500, 80)]
LINE = '12:00:00 INFO step {}/2000 loss 0.1 avg 0.1 lr 1e-4'
RESUMED = '12:00:00 INFO Resumed training state from out/job/state_001000 at step 1000'


@pytest.mark.parametrize('new, after, steps', [
    ([], 1050, [500, 1000]),  # not probed again yet
    ([row(1250, 55), row(1500, 56)], 1510, [500, 1000, 1250, 1500]),  # another probe grid
])
def test_probes_after_the_resumed_state_are_gone(tmp_path, new, after, steps):
    run = make(tmp_path, OLD_ROWS + new, log=[LINE.format(1500), RESUMED, LINE.format(after)])
    assert [p.step for p in run.probes] == steps


def test_a_resume_after_a_crash_keeps_what_came_after_it(tmp_path):
    run = make(tmp_path, OLD_ROWS, log=[LINE.format(1010), RESUMED, LINE.format(1010), LINE.format(1500)])
    assert [p.step for p in run.probes] == [500, 1000, 1200, 1500]


@pytest.mark.parametrize('resumed', [[RESUMED], []])
def test_warnings_of_the_abandoned_steps_are_gone(tmp_path, resumed):
    warning = '12:00:00 WARNING Step {} left out: its gradients are not finite'
    run = make(tmp_path, log=[LINE.format(1000), warning.format(900), warning.format(1200), LINE.format(1300), *resumed,
                              LINE.format(1010)])
    assert run.errors == [warning.format(900)]


def test_race_rows_without_a_name_have_their_own_settings(tmp_path):
    rows = [row(s, 10 + s / 10, r) for s in (100, 200) for r in ('c1', 'c2')]
    log = [f'12:00:00 INFO [{r}] step {s}/200 loss 0.1 avg 0.1 lr 1e-7' for s in range(10, 201, 10) for r in ('c1', 'c2')]
    run = make(tmp_path, rows, {'optimizer': 'adamw8bit', 'race_configs': [{}, {'optimizer': 'automagic3'}]}, log=log)
    assert any(f.detail.startswith('c2: Automagic') for f in diagnose.detect(run))
