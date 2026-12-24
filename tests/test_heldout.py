"""0.43.0: held-out results (RulZ AI Trainer's region_sweep*.jsonl) and the best usable step."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from nicegui import ui

from rulz_optimizer import bridge, diagnose, heldout, runs, settings
from rulz_optimizer.knowledge import load
from rulz_optimizer.ui import runs_page
from test_audit_2026_12_r2_ui_runs import open_page, write_run
from test_audit_2026_12_ui import env, settle, wait_for, with_trainer  # noqa: F401 (env is a fixture)
from test_ui_new_look import all_els, use_page_buttons

COLUMNS = ('face', 'hair', 'skin', 'clothes', 'background', 'subject')


def sweep(step, train=0.0, held=0.0, *, first=False, late=False, config=None, **regions):
    """One row as regionsweep._summarise writes it; regions: name=(train, held) for that region alone."""
    t, h = {c: train for c in COLUMNS}, {c: held for c in COLUMNS}
    for name, (a, b) in regions.items():
        t[name], h[name] = a, b
    row = {'step': step, 'epoch': round(step / 100, 3), 'train': t, 'held': h,
           'gap': {c: None if t[c] is None or h[c] is None else round(t[c] - h[c], 5) for c in COLUMNS},
           'first': first, 'swept': 14, 'pictures': 12, 'held_pictures': 2, 'seconds': 3.2, 'new_best': False,
           'best': None, 'since_best': 0, 'flat': {}, 'late': late, 'stop': False}
    if config:
        row.update(config=config, index=0 if config == 'A' else 1)
    return row


GROWING = [sweep(0, first=True), sweep(200, 0.30, 0.25), sweep(400, 0.45, 0.33),
           sweep(600, 0.55, 0.30, face=(0.70, 0.28)), sweep(800, 0.62, 0.29, face=(0.80, 0.27))]


def probe(step, combined, **more):
    """One likeness.jsonl row as likeness.ProbeRecord writes it (the fields read here)."""
    return {'step': step, 'combined_norm_ema': combined, 'face_norm': combined, 'body_norm': combined, 'copy': 0.3,
            'copy_baseline': 0.4, 'body_probes': 4, 'body_missing': 0,
            'prompt_check': {'drift_share': 0.0, 'kept_share': 1.0}, 'face_over': 0.8, 'body_over': 0.7,
            'face_clarity': 0.5, 'body_clarity': 0.4, **more}


PROBES = [probe(0, 0, prompt_check={'drift_share': None, 'kept_share': None, 'base': True}), probe(200, 40),
          probe(400, 60, face_over=1.2, face_clarity=0.4), probe(600, 70, body_missing=1),
          probe(800, 80, copy=0.82, copy_baseline=0.65)]


def make(base, name='r', probes=PROBES, rows=GROWING, sweep_file='region_sweep.jsonl', files=None, status=None, **config):
    config = {'holdout_images': 2, 'region_sweep_every': 0, 'steps': 800, **config}
    files = [f'{name}_000400.safetensors', f'{name}_000800.safetensors'] if files is None else files
    path = write_run(base, name, probes, status or {'done': True, 'step': 800}, files, **config)
    if rows is not None:
        (path / sweep_file).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    return path


def memorized(run):
    return next((f for f in diagnose.detect(run) if f.symptom == 'memorized'), None)


# ---------------------------------------------------------------------------------------------------------------------
# reading

def test_damaged_lines_are_ignored_and_no_file_is_nothing(tmp_path):
    path = make(tmp_path, rows=None)
    assert runs.load_run(path).sweeps == {}
    good = json.dumps(sweep(200, 0.3, 0.2))
    (path / 'region_sweep.jsonl').write_bytes(
        ('\n[1]\n{broken\n{"step": "x", "train": {}}\n{"step": 5}\n' + good + '\n'
         '{"step": 300, "train": {"face": "a", "hair": true, "skin": 7}, "held": null}\n').encode() + b'\xff\xfe{"ste')
    rows = runs.load_run(path).sweeps['']
    assert [r.step for r in rows] == [200, 300] and rows[1].train == {} and rows[0].held['face'] == 0.2


def test_a_resume_replaces_the_repeated_steps(tmp_path):
    rows = [sweep(0, first=True), sweep(200, 0.3, 0.1), sweep(400, 0.9, 0.1), sweep(600, 0.9, 0.0),
            sweep(400, 0.4, 0.3), sweep(400, 0.41, 0.31)]
    got = runs.load_run(make(tmp_path, rows=rows)).sweeps['']
    assert [(r.step, r.train['face']) for r in got] == [(0, 0.0), (200, 0.3), (400, 0.41)]


def test_a_resume_not_back_at_a_swept_step_drops_the_abandoned_ones(tmp_path):
    path = make(tmp_path, probes=[probe(200, 40)])
    (path / 'train.log').write_text('step 600/800 loss 0.1 avg 0.1 lr 1e-4\n'
                                    'Resumed training state from x at step 200\n'
                                    'step 250/800 loss 0.1 avg 0.1 lr 1e-4\n', encoding='utf-8')
    assert [r.step for r in runs.load_run(path).sweeps['']] == [0, 200]


def test_sweeps_a_resume_threw_away_are_dropped_by_the_log(tmp_path):
    """The trainer's sweep state keeps its own schedule, so after a resume from step 200 it next sweeps at 800: nothing
    in the file says that the rows of 400 and 600 are from weights that were thrown away."""
    rows = [sweep(0, first=True), sweep(200, 0.3, 0.25), sweep(400, 0.5, 0.45), sweep(600, 0.8, 0.2),
            sweep(800, 0.4, 0.35)]
    path = make(tmp_path, probes=[probe(200, 40)], rows=rows)
    said = 'INFO Region sweep at step {}: training pictures learned face 30%\n'
    (path / 'train.log').write_text(
        ''.join(said.format(s) for s in (0, 200, 400, 600)) + 'step 600/800 loss 0.1 avg 0.1 lr 1e-4\n'
        'Resumed training state from x at step 200\n' + said.format(800) + 'step 800/800 loss 0.1 avg 0.1 lr 1e-4\n',
        encoding='utf-8')
    got = runs.load_run(path).sweeps['']
    assert [r.step for r in got] == [0, 200, 800] and heldout.peak(got) == (800, 0.35)


def test_a_stale_file_of_a_run_without_sweeps_is_not_read(tmp_path):
    assert runs.load_run(make(tmp_path, holdout_images=0, region_sweep_every=0)).sweeps == {}


def test_a_race_reads_each_rows_own_file(tmp_path):
    status = {'done': True, 'race': {'winner': 'B', 'last': 'B', 'names': ['A', 'B'], 'best_step': {}}}
    probes = [probe(s, c, racer=n) for n in 'AB' for s, c in ((200, 40), (800, 50))]
    path = make(tmp_path, probes=probes, rows=None, status=status)
    for i, (name, rows) in enumerate((('A', [sweep(200, 0.1, 0.1, config='A'), sweep(800, 0.1, 0.1, config='A')]),
                                      ('B', [sweep(200, 0.3, 0.25, config='B'), sweep(800, 0.6, 0.3, config='B')]))):
        (path / f'region_sweep.race{i}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    (path / 'region_sweep.jsonl').write_text(json.dumps(sweep(900, 0.9, 0.0)) + '\n', encoding='utf-8')
    run = runs.load_run(path)
    assert set(run.sweeps) == {'A', 'B'} and [r.step for r in runs.sweep_rows(run)] == [200, 800]
    found = [f for f in diagnose.detect(run) if f.symptom == 'memorized']
    assert len(found) == 1 and found[0].detail.startswith('B: Memorized region')


# ---------------------------------------------------------------------------------------------------------------------
# the gap rule and the peak

@pytest.mark.parametrize('start,end,found', [
    ((0.20, 0.20), (0.35, 0.20), True),   # rise 15, ends at 15
    ((0.20, 0.20), (0.34, 0.20), False),  # ends at 14
    ((0.30, 0.20), (0.44, 0.20), False),  # ends at 24 but rose only 14
    ((0.20, 0.30), (0.30, 0.20), False),  # rose 20, ends at 10
])
def test_the_gap_rule(tmp_path, start, end, found):
    rows = [sweep(0, first=True), sweep(200, *start), sweep(400, *end)]
    run = runs.load_run(make(tmp_path, probes=[probe(400, 50)], rows=rows))
    assert (memorized(run) is not None) is found


def test_only_the_region_that_grew_most_is_judged_as_in_the_trainers_report(tmp_path):
    # face rises 40 points but ends at 10; hair would pass, but the trainer's report looks at the largest rise only
    rows = [sweep(0, first=True), sweep(200, face=(0.0, 0.3), hair=(0.05, 0.0)),
            sweep(400, face=(0.3, 0.2), hair=(0.25, 0.0))]
    assert memorized(runs.load_run(make(tmp_path, probes=[probe(400, 50)], rows=rows))) is None


def test_the_memorized_finding_names_the_region(tmp_path):
    rows = [sweep(0, first=True), sweep(200, 0.2, 0.2), sweep(400, 0.2, 0.2, hair=(0.6, 0.2))]
    finding = memorized(runs.load_run(make(tmp_path, probes=[probe(400, 50)], rows=rows)))
    assert finding.evidence['region'] == 'hair' and 'Memorized region: hair.' in finding.detail
    assert '40 points' in finding.detail


def test_a_copy_finding_also_names_the_region(tmp_path):
    finding = memorized(runs.load_run(make(tmp_path)))
    assert finding.detail.startswith('Copy score 0.82 at step 800') and 'Memorized region: face.' in finding.detail


def test_late_and_first_rows_give_no_finding_and_no_peak(tmp_path):
    rows = [sweep(0, first=True, late=True), sweep(200, 0.2, 0.2, late=True), sweep(400, 0.9, 0.2, late=True)]
    run = runs.load_run(make(tmp_path, probes=[probe(400, 50)], rows=rows))
    assert memorized(run) is None and heldout.peak(run.sweeps['']) is None
    assert 'already trained model' in runs_page.heldout_line(run, run.sweeps[''])


def test_the_peak_and_no_held_out_photos(tmp_path):
    run = runs.load_run(make(tmp_path / 'a'))
    assert heldout.peak(run.sweeps['']) == (400, 0.33)
    assert 'peaked at step 400 (33%)' in runs_page.heldout_line(run, run.sweeps[''])
    rows = [sweep(200, 0.3, None)]
    none = runs.load_run(make(tmp_path / 'b', rows=rows, holdout_images=0, region_sweep_every=1))
    assert runs_page.heldout_line(none, none.sweeps['']).startswith('No held-out photos')


# ---------------------------------------------------------------------------------------------------------------------
# the usable step

def test_the_usable_step_and_what_came_after(tmp_path):
    run = runs.load_run(make(tmp_path))
    found = diagnose.usable_step(run)
    assert (found.best.step, found.point.step) == (800, 400)
    assert found.after == {'body': 600, 'copy': 800}
    assert [c.path.name for c in runs_page.usable_checkpoints(run, found)] == ['r_000400.safetensors']


def test_a_failed_prompt_check_rules_a_step_out_and_notes_do_not(tmp_path):
    probes = [probe(200, 40, face_over=3.0, face_clarity=0.01),
              probe(400, 60, prompt_check={'drift_share': 0.5, 'kept_share': 0.5})]
    found = diagnose.usable_step(runs.load_run(make(tmp_path, probes=probes)))
    assert found.point.step == 200 and found.after == {'prompt': 400}
    assert any('overfit' in n for n in runs_page.usable_notes(found, found.point))


def test_missing_checks_are_not_counted_as_passed(tmp_path):
    bare = {'step': 200, 'combined_norm_ema': 50}
    found = diagnose.usable_step(runs.load_run(make(tmp_path, probes=[bare], rows=None)))
    assert diagnose.checks_made(found.point) == []
    assert diagnose.checks_made(diagnose.usable_step(
        runs.load_run(make(tmp_path / 'b', probes=[probe(200, 5, body_probes=0)]))).point) == ['copy', 'prompt']


def test_no_checkpoint_from_after_it_went_wrong(tmp_path):
    probes = [probe(1000, 60), probe(1040, 70, body_missing=2)]
    run = runs.load_run(make(tmp_path, probes=probes, files=['r_001040.safetensors'], steps=2000,
                             status={'done': True, 'step': 2000}))
    assert runs_page.usable_checkpoints(run, diagnose.usable_step(run)) == []


def test_the_final_save_of_the_step_the_run_ended_at(tmp_path):
    run = runs.load_run(make(tmp_path, probes=[probe(800, 60)], files=['r.safetensors']))
    assert [c.path.name for c in runs_page.usable_checkpoints(run, diagnose.usable_step(run))] == ['r.safetensors']


# ---------------------------------------------------------------------------------------------------------------------
# the shorter run

def test_the_shorter_run_is_offered_unticked(tmp_path):
    run = runs.load_run(make(tmp_path))
    offer = diagnose.shorter_run(run, [], 250)
    assert offer.unticked and offer.fix.set['steps'].value == 500 and offer.alternative_of is None
    assert diagnose.next_config(run, [offer], [0])['steps'] == 500
    assert diagnose.shorter_run(run, [], 1000) is None  # not shorter than the run
    k = load()
    longer = diagnose.propose(k, 'krea2', ['slow_likeness'], run.config)
    with_steps = next(i for i, p in enumerate(longer) if 'steps' in p.fix.set)
    assert diagnose.shorter_run(run, longer).alternative_of == with_steps


def test_no_shorter_run_without_trouble_or_while_running(tmp_path):
    fine = runs.load_run(make(tmp_path / 'a', probes=[probe(400, 60), probe(800, 50)], rows=None))
    assert diagnose.shorter_run(fine, []) is None
    live = runs.load_run(make(tmp_path / 'b', status={'done': False, 'step': 800}))
    assert diagnose.shorter_run(live, []) is None


@pytest.mark.parametrize('gaps,offered', [
    ({200: 0.0, 400: 0.40, 800: 0.30}, False),  # it grew before the usable step and shrank after it
    ({200: 0.0, 400: 0.40, 800: 0.42}, False),  # it stayed about the same after it
    ({200: 0.0, 800: 0.40}, False),  # not known whether it grew before or after step 400
    ({200: 0.0, 400: 0.10, 800: 0.40}, True),
])
def test_the_shorter_run_needs_a_gap_that_grew_after_the_usable_step(tmp_path, gaps, offered):
    rows = [sweep(0, first=True)] + [sweep(s, g, 0.0) for s, g in gaps.items()]
    run = runs.load_run(make(tmp_path, probes=[probe(400, 70), probe(800, 60)], rows=rows))
    offer = diagnose.shorter_run(run, [])
    assert (offer is not None) is offered
    if offered:
        assert 'the gap to the held-out photos grew later' in offer.fix.why


@pytest.mark.parametrize('files', [['r_000750.safetensors', 'r.safetensors'], ['r_000800.safetensors', 'r.safetensors']])
def test_the_final_save_wins_over_a_checkpoint_near_the_step_the_run_ended_at(tmp_path, files):
    run = runs.load_run(make(tmp_path, probes=[probe(800, 70)], rows=None, files=files))
    assert [c.path.name for c in runs_page.usable_checkpoints(run, diagnose.usable_step(run))] == ['r.safetensors']


@pytest.mark.parametrize('keys', [{'network_type'}, {'isolation'}, {'dop_weight'}, {'automagic_max_lr'}])
def test_a_network_type_or_isolation_change_changes_the_schedule(keys):
    fix = diagnose.Fix({k: diagnose.Setting(k, True, 'why', 'REP', []) for k in keys}, None, 'why', 'REP', [])
    assert diagnose.changes_schedule(fix)


def test_what_changes_the_schedule():
    k = load()
    fixes = [p.fix for p in diagnose.propose(k, 'krea2', ['memorized', 'slow_likeness'], {})]
    assert any(diagnose.changes_schedule(f) for f in fixes)
    for fix in fixes:
        assert diagnose.changes_schedule(fix) == bool({'learning_rate', 'optimizer', 'lora_rank', 'lora_alpha', 'timestep_sampling',
                                                     'timestep_shift', 'network_type', 'isolation'} & set(fix.set))


# ---------------------------------------------------------------------------------------------------------------------
# the page

@pytest.mark.parametrize('look', ['old', 'new'])
def test_the_page_shows_the_usable_step_and_copies_it(env, tmp_path, look):
    if look == 'new':
        settings.get().ui = 'new'
    with_trainer(env, tmp_path)
    copied = []
    env.monkeypatch.setattr(bridge, 'comfy_target', lambda inst, src, arch, name: copied.append((src.name, name)) or
                            {'ok': True, 'state': 'same', 'target': 'x'})
    base = env.tmp / 'runs'
    make(base)

    async def scenario(h):
        use_page_buttons(h)
        await open_page(h, base, 'r')
        text = h.labels('runs')
        assert 'Best usable step' in text
        assert 'Usable: Step 400, combined score 60.000.' in text
        assert any(t.startswith('Best scoring step: 800') and 'copies a training photo' in t for t in text)
        assert any(t.startswith('Went wrong after step 400') and 'from step 600' in t for t in text)
        assert any('peaked at step 400' in t for t in text)
        h.click(h.button('Copy usable step to ComfyUI', 'runs'))
        await wait_for(lambda: bool(copied), what='the copy')
        assert copied[0][0] == 'r_000400.safetensors' and '400' in copied[0][1]
    env(scenario)


def test_the_shorter_run_hides_while_a_learning_rate_fix_is_ticked(env):
    base = env.tmp / 'runs'
    make(base)

    async def scenario(h):
        await open_page(h, base, 'r')
        h.click(h.button('Propose fixes', 'runs'))
        await wait_for(lambda: 'Export the next config' in h.labels('runs'), what='the proposals')
        def rows():
            """(checkbox, the row's labels) of every proposal."""
            boxes = [b for b in all_els(h, ui.checkbox) if not b.text]  # the hidden row too
            return [(b, [x.text for x in b.parent_slot.parent.descendants() if isinstance(x, ui.label)]) for b in boxes]

        offer, texts = next((b, t) for b, t in rows() if 'shorter run' in t)
        row = offer.parent_slot.parent
        assert not offer.value and 'Optional, not ticked for you' in texts
        rate = next(b for b, texts in rows() if any(t.startswith('learning_rate') for t in texts))
        for b, _ in rows():  # nothing that changes the schedule stays ticked
            if b is not offer:
                b.set_value(False)
        assert row.visible and not offer.value
        offer.set_value(True)
        rate.set_value(True)
        await settle(0.1)
        assert not row.visible and not offer.value
        rate.set_value(False)
        assert row.visible and not offer.value, 'it comes back unticked'
    env(scenario)


@pytest.mark.parametrize('look', ['old', 'new'])
def test_an_old_run_shows_no_new_section(env, look):
    if look == 'new':
        settings.get().ui = 'new'
    base = env.tmp / 'runs'
    write_run(base, 'old', [{'step': 100, 'combined_norm_ema': 50}])

    async def scenario(h):
        use_page_buttons(h)
        await open_page(h, base, 'old')
        assert 'Best usable step' not in h.labels('runs')
    env(scenario)


def test_no_usable_step_and_no_checkpoint_are_said(env):
    base = env.tmp / 'runs'
    make(base, 'bad', probes=[probe(200, 40, body_missing=4)], rows=None)
    make(base, 'gone', probes=[probe(200, 40)], rows=None, files=[])

    async def scenario(h):
        select = await open_page(h, base, 'bad')
        assert any(t.startswith('No usable step:') for t in h.labels('runs'))
        select.set_value(str(base / 'gone'))
        await wait_for(lambda: 'No checkpoint was saved near step 200.' in h.labels('runs'), what='the other run')
        assert 'Held-out photos: no results to judge yet.' in h.labels('runs')
    env(scenario)


def test_a_flaw_shown_by_the_gap_is_only_gone_when_the_new_run_measured_it(tmp_path):
    from rulz_optimizer import lineage
    calm = [probe(s, 50 + s / 50) for s in (200, 400, 600)]
    parent = runs.load_run(make(tmp_path, 'p', probes=calm))
    assert memorized(parent).evidence['signals'] == ['gap']
    without = runs.load_run(make(tmp_path, 'c1', probes=calm, rows=None))
    level = runs.load_run(make(tmp_path, 'c2', probes=calm, rows=[sweep(0, first=True), *(
        sweep(s, 0.3, 0.28) for s in (200, 400, 600))]))

    def result(child):
        return next(r for r in lineage.flaw_results(parent, child) if r.symptom == 'memorized')
    assert result(without).status == lineage.CANNOT and 'held-out' in result(without).reason
    assert result(level).status == lineage.GONE
