"""Remembered flaw ticks (flaws.py) and the flaws of two runs, before and after (lineage.flaw_results)."""
import json
import threading

from rulz_optimizer import flaws, lineage
from rulz_optimizer.lineage import CANNOT, GONE, NEW, NOT_REVIEWED, STILL, ExportRecord, flaw_results
from test_lineage import make_run, row

KINDS = {'burned': 'visual', 'plastic_skin': 'visual', 'memorized': 'metric', 'lost_framing': 'both',
         'no_likeness': 'both', 'peaked_early': 'metric', 'lr_collapsed': 'metric', 'nan_or_diverged': 'metric',
         'out_of_memory': 'metric'}


def setup(monkeypatch, tmp_path):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'cfg'))
    return tmp_path / 'cfg' / 'flaws.json'


def test_save_get_and_empty_entry_is_removed(tmp_path, monkeypatch):
    path = setup(monkeypatch, tmp_path)
    assert flaws.get('k') is None
    flaws.change('k', {'burned': True, 'from_the_future': True}, False, 'job', tmp_path)
    entry = flaws.get('k')
    assert entry['ticked'] == ['burned', 'from_the_future'] and entry['reviewed'] is False
    assert entry['job'] == 'job' and entry['folder'] == str(tmp_path) and entry['time']
    flaws.change('k', {'burned': False, 'from_the_future': False}, True, 'job', tmp_path)
    assert flaws.get('k')['reviewed'] is True
    flaws.change('k', reviewed=False, job='job', folder=tmp_path)
    assert json.loads(path.read_text(encoding='utf-8')) == {}


def test_odd_entries_are_cleaned_and_a_damaged_file_is_moved_aside(tmp_path, monkeypatch):
    path = setup(monkeypatch, tmp_path)
    path.parent.mkdir()
    path.write_text(json.dumps({'a': 5, 'b': {'ticked': 'burned', 'reviewed': 'yes'},
                                'c': {'ticked': [1, '', 'burned'], 'job': 7}}), encoding='utf-8')
    assert flaws.get('a') is None and flaws.get('b') is None
    assert flaws.get('c') == {'ticked': ['burned'], 'reviewed': False, 'job': '', 'folder': '', 'time': ''}
    path.write_text('{broken', encoding='utf-8')
    assert flaws.get('c') is None
    flaws.change('k', {'burned': True})
    assert list(path.parent.glob('flaws.unreadable-*.json'))
    assert flaws.get('k')['ticked'] == ['burned']


def test_saves_run_in_the_order_asked(tmp_path, monkeypatch):
    setup(monkeypatch, tmp_path)
    real, gate = flaws.change, threading.Event()

    def slow_first(key, ticks, *rest):
        if ticks == {'one': True}:
            gate.wait(5)
        real(key, ticks, *rest)

    monkeypatch.setattr(flaws, 'change', slow_first)
    flaws.change_later('k', {'one': True})
    flaws.change_later('k', {'one': False, 'two': True})
    gate.set()
    assert flaws.after_saves(flaws.get, 'k')['ticked'] == ['two']


def test_a_change_keeps_what_it_did_not_touch(tmp_path, monkeypatch):
    setup(monkeypatch, tmp_path)
    flaws.change('k', {'burned': True, 'from_the_future': True}, True)
    flaws.change('k', {'plastic_skin': True})
    entry = flaws.get('k')
    assert entry['ticked'] == ['burned', 'from_the_future', 'plastic_skin'] and entry['reviewed'] is True
    flaws.change('k', {'burned': False})
    assert flaws.get('k')['ticked'] == ['from_the_future', 'plastic_skin'] and flaws.get('k')['reviewed'] is True


def pair(tmp_path, parent_rows=(), child_rows=(), done=True, config=None, child_config=None):
    return (make_run(tmp_path / 'p', 'p', parent_rows, config=config),
            make_run(tmp_path / 'c', 'c', child_rows, done=done, config=child_config or config))


def record(*symptoms):
    return ExportRecord('c', '', 'p', [{'symptom': s, 'set': {}} for s in symptoms], '', '')


def results(parent, child, rec=None, p=None, c=None):
    return {r.symptom: r for r in flaw_results(parent, child, rec, p, c, KINDS)}


def entry(*ticked, reviewed=False):
    return {'ticked': list(ticked), 'reviewed': reviewed}


def test_ticked_flaws_gone_still_new_and_not_reviewed(tmp_path):
    parent, child = pair(tmp_path)
    got = results(parent, child, None, entry('burned', reviewed=True), entry(reviewed=True))
    assert got['burned'].status == GONE and got['burned'].kind == lineage.SEEN
    assert results(parent, child, None, entry('burned'), entry())['burned'].status == NOT_REVIEWED
    assert results(parent, child, None, entry('burned'), entry('burned'))['burned'].status == STILL
    assert results(parent, child, None, entry(reviewed=True), entry('burned'))['burned'].status == NEW
    unseen = results(parent, child, None, None, entry('burned'))['burned']
    assert unseen.status == NOT_REVIEWED and unseen.reason == 'In the new run; the earlier run was not reviewed.'


def test_a_fixed_flaw_counts_as_had_and_unknown_ids_are_left_out(tmp_path):
    parent, child = pair(tmp_path)
    got = results(parent, child, record('plastic_skin', 'retired_flaw'), entry('nope'), entry(reviewed=True))
    assert got['plastic_skin'].status == GONE
    assert got['retired_flaw'].status == CANNOT
    assert 'nope' not in got
    assert results(parent, child, record('plastic_skin'), None, entry('plastic_skin'))['plastic_skin'].status == STILL


def test_memorized_needs_scores_after_step_0_in_both_runs(tmp_path):
    copying = [{**row(100), 'copy': 0.9}]
    clean = [{**row(100), 'copy': 0.1}]
    parent, child = pair(tmp_path, copying, [{**row(0), 'copy': 0.1}, row(100)])
    got = results(parent, child)['memorized']
    assert got.status == CANNOT and got.reason == 'The new run has no copy scores after step 0.'
    assert got.kind == lineage.NUMBERS
    parent, child = pair(tmp_path / 'b', copying, clean)
    assert results(parent, child)['memorized'].status == GONE
    parent, child = pair(tmp_path / 'c', clean, copying)
    assert results(parent, child)['memorized'].status == NEW
    parent, child = pair(tmp_path / 'd', [row(100)], copying)
    got = results(parent, child)['memorized']
    assert got.status == CANNOT and 'the earlier run has no copy' in got.reason


def body_row(step, probes=4, missing=0, **check):
    """A likeness.jsonl row as the trainer writes it: body_probes and body_missing are on every row."""
    return {**row(step), 'body_probes': probes, 'body_missing': missing, 'prompt_check': check}


def test_lost_framing_needs_body_probes_or_a_prompt_check(tmp_path):
    lost = [body_row(100, missing=1), body_row(200, missing=1)]
    fine = [body_row(100), body_row(200)]
    bare = [body_row(100, probes=0), body_row(200, probes=0)]  # a face-only run
    parent, child = pair(tmp_path, lost, bare)
    got = results(parent, child, c=entry(reviewed=True))['lost_framing']
    assert got.status == CANNOT and got.reason == 'The new run has fewer than two body probes.'
    parent, child = pair(tmp_path / 'b', lost, fine)
    assert results(parent, child, c=entry(reviewed=True))['lost_framing'].status == GONE
    # for a flaw of both kinds the numbers alone do not clear it: the new run has to be looked at too
    assert results(parent, child)['lost_framing'].status == NOT_REVIEWED
    # seen only by eye before: missing body probes do not matter
    parent, child = pair(tmp_path / 'c', bare, bare)
    assert results(parent, child, p=entry('lost_framing'), c=entry(reviewed=True))['lost_framing'].status == GONE


def test_lost_framing_is_judged_by_the_signal_that_showed_it(tmp_path):
    lost = [body_row(100, missing=1), body_row(200, missing=1)]
    drifted = [body_row(100, probes=0, drift_share=0.8)]
    shrunk = [body_row(100, probes=0, kept_share=0.1)]
    drift_ok = [body_row(100, probes=0, drift_share=0.0)]
    kept_ok = [body_row(100, probes=0, kept_share=0.9)]
    bodies_only = [body_row(100), body_row(200)]
    cases = [(lost, drift_ok, 'has fewer than two body probes'), (drifted, bodies_only, 'has no prompt drift check'),
             (drifted, kept_ok, 'has no prompt drift check'), (shrunk, drift_ok, 'has no kept share')]
    for i, (before, after, lacks) in enumerate(cases):
        parent, child = pair(tmp_path / str(i), before, after)
        got = results(parent, child, c=entry(reviewed=True))['lost_framing']
        assert got.status == CANNOT and f'The new run {lacks}' in got.reason, i
        # and the other way round: not "new" against a run that did not measure it
        got = results(*pair(tmp_path / f'r{i}', after, before), None, entry(reviewed=True))['lost_framing']
        assert got.status == CANNOT and f'the earlier run {lacks}' in got.reason, i
    for i, (before, after) in enumerate([(drifted, drift_ok), (shrunk, kept_ok)]):
        parent, child = pair(tmp_path / f'g{i}', before, after)
        assert results(parent, child, c=entry(reviewed=True))['lost_framing'].status == GONE


def test_memorized_is_judged_by_the_score_that_showed_it(tmp_path):
    copying = [{**row(100), 'copy': 0.9, 'face_over': 0.6}]
    face = [{**row(100), 'face_over': 0.6}]
    parent, child = pair(tmp_path, copying, face)
    got = results(parent, child)['memorized']
    assert got.status == CANNOT and got.reason == 'The new run has no copy scores after step 0.'
    over = [{**row(100), 'face_over': 1.4, 'body_over': 1.4}]
    parent, child = pair(tmp_path / 'b', over, face)
    got = results(parent, child)['memorized']
    assert got.status == CANNOT and got.reason == 'The new run has no body overfit scores after step 0.'
    parent, child = pair(tmp_path / 'c', face, over)
    got = results(parent, child)['memorized']
    assert got.status == CANNOT and 'the earlier run has no body overfit scores' in got.reason


def test_other_number_flaws_are_judged_by_the_signal_that_showed_them(tmp_path):
    spread = [row(s, face_seeds=[20, 80]) for s in (100, 200, 300)]
    one_seed = [row(s) for s in (100, 200, 300)]
    got = results(*pair(tmp_path, spread, one_seed))['likeness_unstable']
    assert got.status == CANNOT and got.reason == 'The new run has no face scores from several seeds.'
    from rulz_optimizer.runs import load_run
    parent, child = pair(tmp_path / 'b')
    log = tmp_path / 'b' / 'p' / 'train.log'
    log.write_text('step 1/9 loss nan avg nan lr 1e-4\n', encoding='utf-8')
    (tmp_path / 'b' / 'c' / 'train.log').write_text('Loading the model\n', encoding='utf-8')
    parent, child = load_run(tmp_path / 'b' / 'p'), load_run(tmp_path / 'b' / 'c')
    assert parent.loss_series and not child.loss_series
    got = results(parent, child)['nan_or_diverged']
    assert got.status == CANNOT and 'The new run has no logged loss values' in got.reason


def test_new_from_numbers_needs_the_earlier_run_looked_at_when_it_can_be_seen(tmp_path):
    lost = [body_row(100, missing=1), body_row(200, missing=1)]
    fine = [body_row(100), body_row(200)]
    parent, child = pair(tmp_path, fine, lost)
    got = results(parent, child)['lost_framing']
    assert got.status == NOT_REVIEWED and got.reason == 'In the new run; the earlier run was not reviewed.'
    assert results(parent, child, p=entry(reviewed=True))['lost_framing'].status == NEW


def test_a_flaw_known_only_from_the_fix_says_so(tmp_path):
    parent, child = pair(tmp_path)
    got = results(parent, child, record('plastic_skin'), None, entry(reviewed=True))['plastic_skin']
    assert got.status == GONE and got.reason.startswith('The fix was for this flaw.')
    assert results(parent, child, record('plastic_skin'))['plastic_skin'].status == NOT_REVIEWED
    got = results(parent, child, record('plastic_skin'), entry('plastic_skin'), entry(reviewed=True))['plastic_skin']
    assert got.status == GONE and got.reason == ''


def test_likeness_needs_three_scored_probes(tmp_path):
    peaked = [row(100, combined=70), row(200, combined=60), row(1000, combined=40)]
    steady = [row(100, combined=40), row(200, combined=50), row(1000, combined=60)]
    parent, child = pair(tmp_path, peaked, steady[:2])
    assert results(parent, child)['peaked_early'].status == CANNOT
    parent, child = pair(tmp_path / 'b', peaked, steady)
    assert results(parent, child)['peaked_early'].status == GONE


def test_learning_rate_and_log_signals(tmp_path):
    parent, child = pair(tmp_path, config={'optimizer': 'automagic5'}, child_config={'optimizer': 'adamw'})
    (tmp_path / 'p' / 'train.log').write_text('step 1/9 loss 1.0 avg 1 lr 1e-7\nCUDA out of memory\n', encoding='utf-8')
    from rulz_optimizer.runs import load_run
    parent = load_run(tmp_path / 'p')
    got = results(parent, child)
    assert got['lr_collapsed'].status == CANNOT and 'Automagic or Keel' in got['lr_collapsed'].reason
    assert got['out_of_memory'].status == CANNOT and got['out_of_memory'].reason == 'The new run has no training log.'
    (tmp_path / 'c' / 'train.log').write_text('step 1/9 loss 0.5 avg 1 lr 1e-4\n', encoding='utf-8')
    assert results(parent, load_run(tmp_path / 'c'))['out_of_memory'].status == GONE


def test_an_unfinished_or_crashed_child_never_claims_gone(tmp_path):
    parent, child = pair(tmp_path, done=False)
    got = results(parent, child, None, entry('burned'), entry(reviewed=True))['burned']
    assert got.status == CANNOT and got.reason == 'The new run is not finished.'
    assert results(parent, child, None, entry('burned'), entry('burned'))['burned'].status == STILL
    (tmp_path / 'c' / 'status.json').write_text(json.dumps({'done': True, 'stage': 'error'}), encoding='utf-8')
    from rulz_optimizer.runs import load_run
    got = results(parent, load_run(tmp_path / 'c'), None, entry('burned'), entry(reviewed=True))['burned']
    assert got.status == CANNOT and got.reason == 'The new run stopped with an error.'


def test_old_export_lines_work(tmp_path):
    parent, child = pair(tmp_path)
    log = tmp_path / 'e.jsonl'
    log.write_text(json.dumps({'job': 'c', 'parent_path': str(parent.path), 'parent_job': 'p', 'config_path': '',
                               'time': '2026-01-01T00:00:00',
                               'fixes': [{'symptom': 'burned'}, {'set': {}}, {'symptom': 3}]}) + '\n', encoding='utf-8')
    rec = lineage.find_parent('c', path=log)
    got = results(parent, child, rec, None, entry(reviewed=True))
    assert list(got) == ['burned'] and got['burned'].status == GONE


def test_a_look_taken_before_the_run_finished_does_not_count(tmp_path, monkeypatch):
    setup(monkeypatch, tmp_path)
    from rulz_optimizer.runs import load_run

    def status(**kw):
        (tmp_path / 'c' / 'status.json').write_text(json.dumps(kw), encoding='utf-8')
        return load_run(tmp_path / 'c')

    parent, _ = pair(tmp_path)

    def look(child):
        flaws.change('k', reviewed=False)
        flaws.change('k', reviewed=True, seen=flaws.seen_state(child))
        flaws.change('k', {'plastic_skin': True})  # a later tick does not renew the look
        return flaws.get('k')

    early = look(status(done=False, step=100))
    done = status(done=True, stage='finished', step=2000, total=2000)
    got = results(parent, done, None, entry('burned'), early)['burned']
    assert got.status == NOT_REVIEWED and got.reason == 'The new run has changed since you looked at it.'
    assert results(parent, done, None, entry('burned'), look(done))['burned'].status == GONE
    # resumed with more steps and finished again
    more = status(done=True, stage='finished', step=3000, total=3000)
    assert results(parent, more, None, entry('burned'), look(done))['burned'].status == NOT_REVIEWED
    # the earlier run too: what was not ticked in an early look is not "new"
    child = status(done=True)
    old = {**entry(reviewed=True), 'seen': {'step': 100, 'finished': False}}
    assert results(parent, child, None, old, entry('burned'))['burned'].status == NOT_REVIEWED


def test_a_run_the_user_stopped_early_never_claims_gone(tmp_path):
    from rulz_optimizer.runs import load_run
    peaked = [row(100, combined=70), row(200, combined=60), row(1000, combined=40)]
    steady = [row(100, combined=40), row(200, combined=50), row(300, combined=60)]
    parent, _ = pair(tmp_path, peaked, steady)
    folder = tmp_path / 'c'

    def child(log, step=300):
        (folder / 'status.json').write_text(json.dumps({'done': True, 'stage': 'finished', 'step': step,
                                                        'total': 2000}), encoding='utf-8')
        (folder / 'train.log').write_text(log, encoding='utf-8')
        return results(parent, load_run(folder))['peaked_early']

    stop = '2026-01-01 00:00:00 INFO Stop requested at step 300\n'
    got = child(stop)
    assert got.status == CANNOT and got.reason == 'The new run was stopped early.'
    # the trainer's own early stop is its normal end
    assert child('Likeness controller: no improvement for 5 probes, stopping at step 300\n').status == GONE
    # went on after the stop: resumed, or started again in the same folder
    assert child(stop + 'Resumed training state from x at step 300\n', 800).status == GONE
    assert child(stop + 'step 800/2000 loss 0.5 avg 0.5 lr 1e-4\n', 800).status == GONE
    # a stop at the last step leaves nothing out
    assert child('INFO Stop requested at step 2000\n', 2000).status == GONE


def test_a_file_nested_without_end_has_no_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(flaws, 'flaws_path', lambda: tmp_path / 'flaws.json')
    (tmp_path / 'flaws.json').write_text('[' * 200_000, encoding='utf-8')
    assert flaws.get('any run') is None
