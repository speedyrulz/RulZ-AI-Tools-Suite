import json
import os
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from rulz_optimizer import lineage
from rulz_optimizer.knowledge import Fix, Setting
from rulz_optimizer.diagnose import Proposal
from rulz_optimizer.runs import load_run


def make_run(folder: Path, job='job', rows=(), done=True, config=None):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'config.yaml').write_text(yaml.safe_dump({'job_name': job, **(config or {})}), encoding='utf-8')
    (folder / 'status.json').write_text(json.dumps({'done': done}), encoding='utf-8')
    (folder / 'likeness.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    return load_run(folder)


def row(step, face=50, body=50, combined=50, face_seeds=None, body_seeds=None, norm=True):
    suffix = '_norm' if norm else ''
    out = {'step': step, 'face' + suffix: face, 'body' + suffix: body, 'combined' + suffix: combined}
    if face_seeds:
        out['face_norm_seeds'] = face_seeds
    if body_seeds:
        out['body_norm_seeds'] = body_seeds
    return out


def proposal(symptom, **settings):
    sets = {k: Setting(k, v[1], 'why', 'high', [], op=v[0]) for k, v in settings.items()}
    return Proposal(symptom, Fix(sets, None, 'why', 'high', []))


def test_record_then_find_newest_wins(tmp_path):
    log = tmp_path / 'log' / 'exports.jsonl'
    parent = make_run(tmp_path / 'p', job='base')
    props = [proposal('Too hot', learning_rate=('mul', 0.5), rank=(None, 16))]
    now = datetime(2026, 12, 13, 10, 30, 5, 999)
    first = lineage.record_export('base_v1', parent, props, [0], tmp_path / 'a.yaml', now=now, path=log)
    lineage.record_export('other_v1', parent, props, [0], tmp_path / 'o.yaml', path=log)
    lineage.record_export('base_v1', parent, props, [], tmp_path / 'b.yaml', path=log)
    assert first.time == '2026-12-13T10:30:05'
    assert first.parent_path == str(parent.path) and first.parent_job == 'base'
    assert first.fixes == [{'symptom': 'Too hot', 'set': {'learning_rate': 'mul 0.5', 'rank': '= 16'}}]
    assert len(log.read_text(encoding='utf-8').splitlines()) == 3
    found = lineage.find_parent('base_v1', path=log)
    assert found.config_path == str(tmp_path / 'b.yaml') and found.fixes == []
    assert lineage.find_parent('other_v1', path=log).config_path == str(tmp_path / 'o.yaml')
    assert lineage.find_parent('nope', path=log) is None


def test_out_of_range_chosen_ignored(tmp_path):
    log = tmp_path / 'e.jsonl'
    parent = make_run(tmp_path / 'p')
    props = [proposal('A', x=('mul', 2))]
    record = lineage.record_export('j', parent, props, [-1, 0, 5, 0], tmp_path / 'c.yaml', path=log)
    assert [f['symptom'] for f in record.fixes] == ['A', 'A']


def test_unicode_written_as_is(tmp_path):
    log = tmp_path / 'e.jsonl'
    parent = make_run(tmp_path / 'p')
    lineage.record_export('j', parent, [proposal('Café', x=(None, 1))], [0], tmp_path / 'c.yaml', path=log)
    assert 'Café' in log.read_text(encoding='utf-8')


def test_default_path_uses_config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'cfg'))
    assert lineage.exports_path() == tmp_path / 'cfg' / lineage.EXPORTS_NAME
    parent = make_run(tmp_path / 'p')
    lineage.record_export('j', parent, [], [], 'c.yaml')
    assert lineage.find_parent('j').parent_job == 'job'


def test_write_error_raises(tmp_path):
    blocker = tmp_path / 'file'
    blocker.write_text('x', encoding='utf-8')
    parent = make_run(tmp_path / 'p')
    with pytest.raises(OSError):
        lineage.record_export('j', parent, [], [], 'c.yaml', path=blocker / 'sub' / 'e.jsonl')


def test_damaged_lines_skipped(tmp_path):
    log = tmp_path / 'e.jsonl'
    good = {'job': 'j', 'parent_path': 'p', 'parent_job': 'pj', 'fixes': [], 'config_path': 'c', 'time': 't'}
    missing = dict(good)
    del missing['parent_job']
    bad_type = dict(good, fixes='nope')
    log.write_text('\n'.join(['', 'garbage{', json.dumps(good), '   ', json.dumps(missing), json.dumps(bad_type),
                              '[1, 2]', '']), encoding='utf-8')
    assert lineage.find_parent('j', path=log).parent_job == 'pj'
    log.write_text(json.dumps(missing) + '\n', encoding='utf-8')
    assert lineage.find_parent('j', path=log) is None


def test_missing_file_is_none(tmp_path):
    assert lineage.find_parent('j', path=tmp_path / 'none.jsonl') is None


def test_reads_only_tail(tmp_path, monkeypatch):
    log = tmp_path / 'e.jsonl'
    parent = make_run(tmp_path / 'p')
    lineage.record_export('old', parent, [], [], 'c.yaml', path=log)
    for i in range(30):
        lineage.record_export(f'filler{i}', parent, [], [], 'c.yaml', path=log)
    lineage.record_export('new', parent, [], [], 'c.yaml', path=log)
    monkeypatch.setattr(lineage, 'TAIL_BYTES', 600)
    assert log.stat().st_size > 600
    assert lineage.find_parent('new', path=log) is not None
    assert lineage.find_parent('old', path=log) is None  # beyond the tail
    monkeypatch.setattr(lineage, 'TAIL_BYTES', 10)  # only a cut line: nothing usable, no crash
    assert lineage.find_parent('new', path=log) is None


def record(parent_path, parent_job='pj'):
    return lineage.ExportRecord('j', str(parent_path), parent_job, [], 'c', 't')


def test_locate_by_path(tmp_path):
    folder = tmp_path / 'run'
    make_run(folder)
    assert lineage.locate_parent_run(record(folder)) == folder
    only_status = tmp_path / 'st'
    only_status.mkdir()
    (only_status / 'status.json').write_text('{}', encoding='utf-8')
    assert lineage.locate_parent_run(record(only_status)) == only_status


def test_locate_by_candidates(tmp_path):
    gone = tmp_path / 'gone'
    a = tmp_path / 'a'
    make_run(a, job='other')
    b = tmp_path / 'b'
    make_run(b, job='pj')
    named = tmp_path / 'pj'
    named.mkdir()
    assert lineage.locate_parent_run(record(gone), [a, b]) == b
    assert lineage.locate_parent_run(record(gone), [a, named, b]) == named
    assert lineage.locate_parent_run(record(gone), [a, tmp_path / 'unreadable']) is None
    assert lineage.locate_parent_run(record(gone)) is None
    assert lineage.locate_parent_run(record('')) is None


def compare_runs(tmp_path, parent_rows, child_rows, done=True, parent_cfg=None, child_cfg=None):
    parent = make_run(tmp_path / 'p', job='p', rows=parent_rows, config=parent_cfg)
    child = make_run(tmp_path / 'c', job='c', rows=child_rows, done=done, config=child_cfg)
    return lineage.compare(parent, child)


def test_verdict_no_probes(tmp_path):
    result = compare_runs(tmp_path, [row(100)], [])
    assert result.verdict == 'Not enough likeness probes to compare.'
    assert result.child.scale == '' and result.child.combined is None
    assert result.deltas == {'face': None, 'body': None, 'combined': None}


def test_verdict_scales(tmp_path):
    result = compare_runs(tmp_path, [row(100, norm=False)], [row(100)])
    assert result.verdict == 'Scores are on different scales, so they cannot be compared.'
    assert result.parent.scale == 'raw' and result.child.scale == 'norm'
    both_raw = compare_runs(tmp_path / 'x', [row(100, norm=False)], [row(100, norm=False)])
    assert 'different scales' in both_raw.verdict


def test_verdict_better_worse_close(tmp_path):
    better = compare_runs(tmp_path / 'a', [row(100, 40, 40, 40)], [row(200, 60, 55, 50)])
    assert better.verdict == 'Better: combined likeness +10.0 (best step 100 -> 200).'
    assert better.deltas == {'face': 20, 'body': 15, 'combined': 10}
    assert better.parent.best_step == 100 and better.child.best_step == 200 and better.finished
    worse = compare_runs(tmp_path / 'b', [row(100, combined=60)], [row(300, combined=50)])
    assert worse.verdict == 'Worse: combined likeness -10.0 (best step 100 -> 300).'
    close = compare_runs(tmp_path / 'c', [row(100, combined=50)], [row(100, combined=53.5)])
    assert close.verdict == 'Too close to call: combined likeness moved +3.5, inside the probe noise.'
    edge = compare_runs(tmp_path / 'd', [row(100, combined=50)], [row(100, combined=54)])
    assert edge.verdict.startswith('Better')


def test_seed_range_widens_close_band(tmp_path):
    wide = row(100, combined=50, face_seeds=[30, 50], body_seeds=[40])  # range 20 -> band 10
    result = compare_runs(tmp_path / 'a', [wide], [row(100, combined=59)])
    assert result.verdict.startswith('Too close to call') and '+9.0' in result.verdict
    result = compare_runs(tmp_path / 'b', [row(100, combined=50)], [dict(wide, combined_norm=61)])
    assert result.verdict.startswith('Better')
    one_seed = compare_runs(tmp_path / 'c', [row(100, combined=50, face_seeds=[10])], [row(100, combined=55)])
    assert one_seed.verdict.startswith('Better')  # one seed has no range


def test_still_going_suffix(tmp_path):
    result = compare_runs(tmp_path / 'a', [row(100, combined=50)], [row(100, combined=70)], done=False)
    assert result.verdict.endswith(' The new run is still going.') and not result.finished
    nothing = compare_runs(tmp_path / 'b', [], [], done=False)
    assert nothing.verdict == 'Not enough likeness probes to compare. The new run is still going.'


def test_settings_diff_and_fixes(tmp_path):
    parent = make_run(tmp_path / 'p', job='p', config={'lr': 1e-4, 'rank': 16, 'flag': True, 'xs': [1, 2], 'gone': 1,
                                                       'same': 2.0})
    child = make_run(tmp_path / 'c', job='c', config={'lr': 0.0001, 'rank': 16.0, 'flag': 1, 'xs': (1.0, 2.0),
                                                      'new': 'a', 'same': 2})
    rec = lineage.ExportRecord('c', str(parent.path), 'p', [{'symptom': 'S', 'set': {}}], 'x', 't')
    result = lineage.compare(parent, child, rec)
    assert result.settings == [('flag', True, 1), ('gone', 1, None), ('new', None, 'a')]
    assert result.fixes == [{'symptom': 'S', 'set': {}}]
    assert lineage.compare(parent, child).fixes == []


def test_face_and_body_seeds_are_not_mixed(tmp_path):
    """A steady face at 90 and a steady body at 50 have no seed spread: a 10-point gain is Better, not too close."""
    steady = row(100, combined=50, face_seeds=[90, 90], body_seeds=[50, 50])
    result = compare_runs(tmp_path, [steady], [row(200, combined=60)])
    assert result.verdict.startswith('Better')


def test_child_is_never_its_own_parent(tmp_path):
    """A next config that kept its parent's job name: the child folder is skipped, by recorded path and by name."""
    child = tmp_path / 'pj'
    make_run(child, job='pj')
    assert lineage.locate_parent_run(record(child), [child], exclude=child) is None
    other = tmp_path / 'older'
    make_run(other, job='pj')
    assert lineage.locate_parent_run(record(child), [child, other], exclude=child) == other


def test_tail_starting_on_a_whole_line_keeps_it(tmp_path, monkeypatch):
    log = tmp_path / 'e.jsonl'
    parent = make_run(tmp_path / 'p')
    lineage.record_export('first', parent, [], [], 'c.yaml', path=log)
    lineage.record_export('wanted', parent, [], [], 'c.yaml', path=log)
    last = log.read_bytes().split(b'\n')[-2] + b'\n'  # the whole 'wanted' line
    monkeypatch.setattr(lineage, 'TAIL_BYTES', len(last))  # the tail starts exactly at its first byte
    assert lineage.find_parent('wanted', path=log) is not None
    monkeypatch.setattr(lineage, 'TAIL_BYTES', len(last) - 1)  # one byte short: a cut line, skipped
    assert lineage.find_parent('wanted', path=log) is None


# ---------------------------------------------------------------- a job name used twice (0.40.1)

def _export(log, parent, tmp_path, lr, now, arch='krea2', job='anna_v2'):
    return lineage.record_export(job, parent, [proposal('Hot', learning_rate=(None, lr))], [0], tmp_path / 'c.yaml',
                                 now=now, path=log, cfg={'learning_rate': lr, 'model_arch': arch, 'job_name': job})


def _child(tmp_path, when, **config):
    child = make_run(tmp_path / 'child', job='anna_v2', config={'model_arch': 'krea2', **config})
    stamp = when.timestamp()
    os.utime(child.path / 'config.yaml', (stamp, stamp))
    return child


def test_record_holds_arch_and_changed_values(tmp_path):
    log = tmp_path / 'e.jsonl'
    record = _export(log, make_run(tmp_path / 'p'), tmp_path, 1e-4, datetime(2026, 12, 1))
    assert record.arch == 'krea2' and record.values == {'learning_rate': 1e-4}
    found = lineage.find_parent('anna_v2', path=log)
    assert found.arch == 'krea2' and found.values == {'learning_rate': 1e-4} and not found.differs


def test_find_parent_skips_newer_records_and_other_models(tmp_path):
    log, parent = tmp_path / 'e.jsonl', make_run(tmp_path / 'p')
    _export(log, parent, tmp_path, 0.001, datetime(2026, 12, 1, 9))
    _export(log, parent, tmp_path, 0.001, datetime(2026, 12, 1, 10), arch='other')
    _export(log, parent, tmp_path, 0.001, datetime(2026, 12, 3))  # exported after the run started
    child = _child(tmp_path, datetime(2026, 12, 2), learning_rate=0.001)
    found = lineage.find_parent('anna_v2', path=log, run=child)
    assert found.time == '2026-12-01T09:00:00' and not found.differs
    assert lineage.find_parent('anna_v2', path=log).time == '2026-12-03T00:00:00'


def test_find_parent_prefers_the_record_with_the_runs_settings(tmp_path):
    log, parent = tmp_path / 'e.jsonl', make_run(tmp_path / 'p')
    _export(log, parent, tmp_path, 0.001, datetime(2026, 12, 1, 9))
    _export(log, parent, tmp_path, 0.002, datetime(2026, 12, 1, 10))
    child = _child(tmp_path, datetime(2026, 12, 2), learning_rate=1e-3)
    found = lineage.find_parent('anna_v2', path=log, run=child)
    assert found.values == {'learning_rate': 0.001} and not found.differs
    other = _child(tmp_path, datetime(2026, 12, 2), learning_rate=0.5)
    found = lineage.find_parent('anna_v2', path=log, run=other)
    assert found.values == {'learning_rate': 0.002} and found.differs


def test_old_and_bad_lines_are_still_read(tmp_path):
    log = tmp_path / 'e.jsonl'
    row = {'job': 'anna_v2', 'parent_path': 'p', 'parent_job': 'base', 'fixes': [], 'config_path': 'c',
           'time': '2026-12-01T09:00:00'}
    log.write_text(json.dumps(row) + '\n' + json.dumps({**row, 'arch': 5, 'values': [1], 'time': 'soon'}) + '\n',
                   encoding='utf-8')
    child = _child(tmp_path, datetime(2026, 12, 2), learning_rate=0.5)
    found = lineage.find_parent('anna_v2', path=log, run=child)
    assert found.time == 'soon' and found.arch == '' and found.values == {} and not found.differs


def test_a_line_without_values_does_not_beat_one_that_matches(tmp_path):
    log, run_dir = tmp_path / 'e.jsonl', tmp_path / 'x_v2'
    run_dir.mkdir()
    (run_dir / 'config.yaml').write_text('job_name: x_v2\nlearning_rate: 0.0001\n', encoding='utf-8')
    child = load_run(run_dir)
    a, b = load_run(tmp_path / 'a'), load_run(tmp_path / 'b')
    fix = [proposal('Hot', learning_rate=(None, 0.0001))]
    lineage.record_export('x_v2', a, fix, [0], 'c.yaml', path=log, cfg={'learning_rate': 0.0001})
    lineage.record_export('x_v2', b, [], [], 'c.yaml', path=log, cfg={'learning_rate': 0.0002})
    found = lineage.find_parent('x_v2', path=log, run=child)
    assert found.parent_path == str(a.path) and not found.differs
