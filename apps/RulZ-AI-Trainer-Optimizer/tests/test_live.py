import json
import os
from pathlib import Path
from rulz_optimizer.dataset_scan import scan
from rulz_optimizer.diagnose import LIVE_SYMPTOMS, PEAK_DROP, live_findings
from rulz_optimizer.knowledge import Rule, Setting
from rulz_optimizer.recommend import Goals, recommend
from rulz_optimizer.runs import data_age_text, data_time, load_run


def make_run(tmp_path, combined=(), done=False, lr_count=0, lr=1e-3, optimizer='automagic3', loss_lines=(), extra_log=()):
    (tmp_path / 'config.yaml').write_text(f'job_name: live\nmodel_arch: krea2\noptimizer: {optimizer}\n', encoding='utf-8')
    (tmp_path / 'status.json').write_text(json.dumps({'done': True} if done else {'step': 1}), encoding='utf-8')
    rows = [{'step': (i + 1) * 100, 'combined_norm': c, 'face_norm': c, 'scale': {'a': 1}} for i, c in enumerate(combined)]
    (tmp_path / 'likeness.jsonl').write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
    lines = [f'step {i + 1}/1000 loss 0.1 avg 0.1 lr {lr}' for i in range(lr_count)]
    lines += [f'step {i + 1}/1000 loss {v} avg 0.1 lr 0.001' for i, v in enumerate(loss_lines)]
    (tmp_path / 'train.log').write_text('\n'.join(lines + list(extra_log)), encoding='utf-8')
    return load_run(tmp_path)


def symptoms(run):
    return {f.symptom for f in live_findings(run)}


def test_finished_run_has_none(tmp_path):
    run = make_run(tmp_path, combined=(60, 60, 40, 30, 20), done=True, lr_count=30, lr=1e-7, extra_log=['out of memory'])
    assert live_findings(run) == []


def test_peaked_and_falling_needs_two_probes_after_the_peak(tmp_path):
    assert 'peaked_early' not in symptoms(make_run(tmp_path, combined=(40, 60, 45)))  # one probe after
    found = live_findings(make_run(tmp_path, combined=(40, 60, 50, 45)))  # two probes after, drop 15
    assert [f.symptom for f in found] == ['peaked_early']
    assert found[0].detail == 'Likeness peaked at step 200 and has dropped 15 points since.'


def test_small_drop_not_reported(tmp_path):
    assert 'peaked_early' not in symptoms(make_run(tmp_path, combined=(60, 58, 60 - PEAK_DROP + 1)))


def test_peak_late_still_reported(tmp_path):
    # the peak is at 80% of the probes so far (detect's EARLY_FRACTION would not call it early); it still counts
    run = make_run(tmp_path, combined=(10, 20, 30, 40, 50, 60, 70, 80, 90, 70, 60, 50))
    assert 'peaked_early' in symptoms(run)


def test_lr_collapsed_needs_twenty_values(tmp_path):
    assert 'lr_collapsed' not in symptoms(make_run(tmp_path, lr_count=19, lr=1e-7))
    assert 'lr_collapsed' in symptoms(make_run(tmp_path, lr_count=20, lr=1e-7))


def test_nan_and_oom_reported(tmp_path):
    assert 'nan_or_diverged' in symptoms(make_run(tmp_path, loss_lines=(0.1, float('nan'))))
    run = make_run(tmp_path, extra_log=['RuntimeError: CUDA out of memory. Tried to allocate'])
    assert 'out_of_memory' in symptoms(run)


def test_only_live_symptoms(tmp_path):
    # no probes (no_likeness_probes), low likeness (no_likeness), a rising run (slow_likeness)
    assert live_findings(make_run(tmp_path)) == []
    run = make_run(tmp_path, combined=(5, 6, 7, 8))
    assert symptoms(run) == set()
    assert symptoms(run) <= set(LIVE_SYMPTOMS)


def test_data_time(tmp_path):
    run = make_run(tmp_path)
    old = 1_000_000_000
    for name in ('status.json', 'likeness.jsonl'):
        os.utime(tmp_path / name, (old, old))
    os.utime(tmp_path / 'train.log', (old + 500, old + 500))
    assert data_time(run) == old + 500
    (tmp_path / 'train.log').unlink()
    assert data_time(run) == old
    assert data_time(load_run(tmp_path / 'missing')) is None
    empty = tmp_path / 'empty'
    empty.mkdir()
    assert data_time(load_run(empty)) is None


def test_data_age_text():
    assert data_age_text(0) == 'just now' and data_age_text(59.9) == 'just now'
    assert data_age_text(60) == '1 min ago' and data_age_text(3 * 60 + 5) == '3 min ago'
    assert data_age_text(59 * 60 + 59) == '59 min ago'
    assert data_age_text(3600) == '1 h 0 min ago' and data_age_text(2 * 3600 + 5 * 60) == '2 h 5 min ago'
    assert data_age_text(24 * 3600) == '1 day ago' and data_age_text(3 * 86400 + 100) == '3 days ago'


def test_patience_added_with_probes_on(knowledge, dataset):
    rec = recommend(knowledge, 'krea2', scan([dataset]), Goals())
    assert rec.config()['probe_every'] > 0 and rec.config()['likeness_patience'] == 5
    assert rec.choices['likeness_patience'].origin == 'trainer_wizard'


def test_patience_not_added_with_probes_off(knowledge):
    rec = recommend(knowledge, 'krea2', None, Goals())
    assert rec.config()['probe_every'] == 0 and 'likeness_patience' not in rec.config()


def test_base_value_wins(knowledge, dataset):
    knowledge.models['krea2'].base['likeness_patience'] = Setting('likeness_patience', 3, 'why', 'DOC', [])
    assert recommend(knowledge, 'krea2', scan([dataset]), Goals()).config()['likeness_patience'] == 3


def test_rule_value_wins(knowledge, dataset):
    knowledge.models['krea2'].adjust.append(
        Rule('patient', {'images_min': 1}, {'likeness_patience': Setting('likeness_patience', 9, 'why', 'DOC', [])}, None))
    assert recommend(knowledge, 'krea2', scan([dataset]), Goals()).config()['likeness_patience'] == 9
