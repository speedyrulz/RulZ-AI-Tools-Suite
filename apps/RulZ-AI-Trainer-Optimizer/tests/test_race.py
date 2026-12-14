"""Race a disputed setting: rows, race config, cost and verdict (race.py), and the recommend() pins hook."""
import json
import pytest
import yaml
from rulz_optimizer import race
from rulz_optimizer.export import build_config
from rulz_optimizer.knowledge import RaceSide, Setting
from rulz_optimizer.recommend import Goals, recommend
from rulz_optimizer.runs import load_run
from rulz_optimizer.trainer_keys import DEFAULTS


def _setting(key, value, op=None):
    return Setting(key, value, 'why', 'DISP', ['test'], op)


def _side(name, **values):
    return RaceSide(name, 'why', {k: _setting(k, v) for k, v in values.items()}, 'DISP', ['test'])


def _dispute(knowledge, key, value, *sides, model='krea2'):
    entry = knowledge.models[model].base.get(key) or _setting(key, value)
    entry.value, entry.confidence, entry.race_sides = value, 'DISP', list(sides)
    knowledge.models[model].base[key] = entry
    return entry


def test_rows_for_a_learning_rate_dispute(knowledge):
    _dispute(knowledge, 'learning_rate', 1e-4, _side('low', learning_rate=5e-5), _side('high', learning_rate=2e-4))
    rec = recommend(knowledge, 'krea2', None, Goals())
    assert race.race_rows(knowledge, rec, 'learning_rate') == [
        {'name': 'current'}, {'name': 'low', 'learning_rate': 5e-5}, {'name': 'high', 'learning_rate': 2e-4},
        {'name': 'twin'}]
    assert race.race_rows(knowledge, rec, 'learning_rate', ['high'], twin=False) == [
        {'name': 'current'}, {'name': 'high', 'learning_rate': 2e-4}]
    assert list(race.raceable(knowledge, 'krea2')) == ['learning_rate']
    assert [s.name for s in race.sides_of(knowledge, 'krea2', 'learning_rate')] == ['low', 'high']
    assert race.sides_of(knowledge, 'krea2', 'lora_rank') == [] and race.sides_of(knowledge, 'nope', 'x') == []


def test_row_errors(knowledge):
    rec = recommend(knowledge, 'krea2', None, Goals())
    with pytest.raises(ValueError, match='no race sides'):
        race.race_rows(knowledge, rec, 'learning_rate')
    _dispute(knowledge, 'learning_rate', 1e-4, _side('same', learning_rate=1e-4), _side('low', learning_rate=5e-5))
    rec = recommend(knowledge, 'krea2', None, Goals())
    with pytest.raises(ValueError, match='No race side named nope'):
        race.race_rows(knowledge, rec, 'learning_rate', ['nope'])
    with pytest.raises(ValueError, match='gives the current settings'):
        race.race_rows(knowledge, rec, 'learning_rate', ['same'])
    # all sides: one that changes nothing is left out
    assert [r['name'] for r in race.race_rows(knowledge, rec, 'learning_rate')] == ['current', 'low', 'twin']
    with pytest.raises(ValueError, match='nothing to race'):
        race.race_rows(knowledge, rec, 'learning_rate', [], twin=True)


def test_side_that_changes_a_shared_setting_is_refused(knowledge):
    # the recommender turns isolation off for Krea OFT; isolation is shared by every row of a race
    _dispute(knowledge, 'network_type', 'lora', _side('oft', network_type='oft'))
    rec = recommend(knowledge, 'krea2', None, Goals())
    with pytest.raises(ValueError, match='isolation.*separate runs'):
        race.race_rows(knowledge, rec, 'network_type')


def test_automagic_side_keeps_its_rate_and_unpinned_rate_drops_to_default(knowledge):
    _dispute(knowledge, 'learning_rate', 2e-4, _side('x', learning_rate=3e-4))
    _dispute(knowledge, 'optimizer', 'adamw8bit', _side('pinned', optimizer='automagic3', learning_rate=3e-4),
             _side('bare', optimizer='automagic3'))
    rec = recommend(knowledge, 'krea2', None, Goals())
    rec.choices['isolation'].value = False  # (with isolation the trainer would train automagic as AdamW)
    assert rec.config()['learning_rate'] == 2e-4
    rows = race.race_rows(knowledge, rec, 'optimizer', twin=False)
    # pinned: the source's rate survives the rule that drops learning_rate under automagic
    assert rows[1] == {'name': 'pinned', 'optimizer': 'automagic3', 'learning_rate': 3e-4}
    # not pinned: the recommender leaves learning_rate out, so the trainer's default runs; the row must say so
    assert rows[2] == {'name': 'bare', 'optimizer': 'automagic3', 'learning_rate': DEFAULTS['learning_rate']}


def test_pins_hook_keeps_old_behaviour(knowledge, dataset):
    from rulz_optimizer.dataset_scan import scan
    s = scan([dataset])
    for goals in (Goals(), Goals(focus='face'), Goals(vram_gb=8)):
        assert recommend(knowledge, 'krea2', s, goals).config() == recommend(knowledge, 'krea2', s, goals, None).config()
        assert recommend(knowledge, 'krea2', s, goals).config() == recommend(knowledge, 'krea2', s, goals, {}).config()
    assert recommend(knowledge, 'krea2', s, Goals()).scan is s
    pinned = recommend(knowledge, 'krea2', s, Goals(), {'lora_rank': _setting('lora_rank', 4)})
    assert pinned.config()['lora_rank'] == 4 and pinned.choices['lora_rank'].origin == 'race_side'


def test_rows_follow_the_scan_and_ignore_page_edits(knowledge, dataset):
    from rulz_optimizer.dataset_scan import scan
    # the tiny-dataset rule sets rank 8; a side pins rank 4
    _dispute(knowledge, 'lora_rank', 16, _side('r4', lora_rank=4), _side('r16', lora_rank=16))
    rec = recommend(knowledge, 'krea2', scan([dataset]), Goals())
    assert rec.config()['lora_rank'] == 8
    assert race.race_rows(knowledge, rec, 'lora_rank', twin=False) == [
        {'name': 'current'}, {'name': 'r4', 'lora_rank': 4}, {'name': 'r16', 'lora_rank': 16}]
    # a setting changed on the page is not one the side changes: the row does not reset it
    rec.choices['learning_rate'].value = 3e-4
    assert race.race_rows(knowledge, rec, 'lora_rank', ['r4'], twin=False)[1] == {'name': 'r4', 'lora_rank': 4}


def test_multiplier_side(knowledge):
    entry = _dispute(knowledge, 'lora_alpha', 16.0)
    entry.race_sides = [RaceSide('half', 'why', {'lora_alpha': _setting('lora_alpha', 0.5, 'mul')}, 'DISP', [])]
    rec = recommend(knowledge, 'krea2', None, Goals())
    assert race.race_rows(knowledge, rec, 'lora_alpha', twin=False)[1] == {'name': 'half', 'lora_alpha': 8.0}


def _cfg(knowledge, **extra):
    cfg = build_config(recommend(knowledge, 'krea2', None, Goals()), 'job')
    cfg.update({'face_refs': ['/refs'], 'probe_every': 100, 'steps': 1050, 'seed': 42}, **extra)
    return cfg


def test_race_config(knowledge):
    cfg = _cfg(knowledge, race_follow=True)
    before = json.dumps(cfg, sort_keys=True)
    rows = [{'name': 'current'}, {'name': 'low', 'learning_rate': 5e-5}, {'name': 'twin'}]
    out, notes = race.race_config(cfg, rows, seed=1234)
    assert json.dumps(cfg, sort_keys=True) == before  # the input is not changed
    assert out['race'] is True and out['race_configs'] == rows and out['race_configs'] is not rows
    assert (out['race_drop_lowest'], out['race_warmup_probes'], out['race_patience_drop']) == (False, 0, False)
    assert out['steps'] == 1100 and out['seed'] == 1234 and out['race_follow'] is False
    assert 'race_drop_margin' not in out and 'race_drop_confidence' not in out
    text = ' '.join(notes)
    assert 'from 1050 to 1100' in text and '3 rows x 1100 steps = 3300' in text and 'seed 42' in text
    out, notes = race.race_config(_cfg(knowledge, steps=1000), rows)
    assert out['steps'] == 1000 and out['seed'] == 42 and not any('raised' in n for n in notes)
    assert 'seed 1234' in notes[-1]
    assert yaml.safe_load(yaml.safe_dump(out)) == out  # plain YAML values


@pytest.mark.parametrize(('change', 'reason'), [
    ({'probe_every': 0}, 'probe_every'), ({'probe_every': None}, 'probe_every'),
    ({'face_refs': [], 'body_refs': []}, 'references'), ({'resume_state': 'x'}, 'fresh'),
    ({'resume_from': 'x.safetensors'}, 'fresh'), ({'resolution_step_up': True}, 'resolution_step_up'),
    ({'optimizer': 'prodigyplus'}, 'prodigyplus'), ({'network_type': 'delora'}, 'delora'),
    ({'network_type': 'psoft'}, 'psoft')])
def test_race_config_refusals(knowledge, change, reason):
    cfg = _cfg(knowledge)
    cfg.update(change)
    if change.get('probe_every', 1) is None:
        cfg.pop('probe_every')
    with pytest.raises(ValueError, match=reason):
        race.race_config(cfg, [{'name': 'current'}, {'name': 'twin'}])


@pytest.mark.parametrize(('rows', 'reason'), [
    ([{'name': 'current'}], 'two rows'),
    ([{'name': 'current'}, {'name': 'bad name'}], 'letters'),
    ([{'name': 'a'}, {'name': 'a'}], 'twice'),
    ([{'name': 'current'}, {'name': 'b', 'steps': 10}], 'shares'),
    ([{'name': 'current'}, {'name': 'b', 'optimizer': 'prodigyplus'}], 'prodigyplus')])
def test_race_config_row_refusals(knowledge, rows, reason):
    with pytest.raises(ValueError, match=reason):
        race.race_config(_cfg(knowledge), rows)


def test_seed_and_cost():
    assert race.second_seed(42) == 1234 and race.second_seed(1234) == 42 and race.second_seed(None) == 42
    assert race.race_cost([{}, {}, {}], 2000) == 6000 and race.race_cost([], 100) == 0


def _race_run(tmp_path, scores, names=('current', 'side', 'twin'), steps=2000, done=True, seed=42):
    """A race run folder: scores = {racer: [(step, combined)]} written as normalised probe rows."""
    cfg = {'job_name': 'r', 'model_arch': 'krea2', 'race': True, 'steps': steps, 'seed': seed,
           'race_configs': [{'name': n} for n in names]}
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
    (tmp_path / 'status.json').write_text(json.dumps({'done': done}), encoding='utf-8')
    lines = [json.dumps({'step': step, 'racer': racer, 'combined_norm_ema': value, 'face_norm': value})
             for racer, points in scores.items() for step, value in points]
    (tmp_path / 'likeness.jsonl').write_text('\n'.join(lines), encoding='utf-8')
    return load_run(tmp_path)


def _halves(early, late):
    return [(500, early), (900, early), (1000, late), (1500, late), (2000, late)]


def test_verdict_ahead(tmp_path):
    run = _race_run(tmp_path, {'current': _halves(90, 50), 'side': _halves(0, 56), 'twin': _halves(0, 51)})
    v = race.race_verdict(run)
    assert (v.reference, v.ruler, v.ruler_from_twin, v.from_step, v.next_seed) == ('current', 4.0, False, 1000, 1234)
    by = {r.name: r for r in v.racers}
    assert by['side'].verdict == race.AHEAD and by['side'].gap == pytest.approx(6.0) and by['side'].probes == 3
    assert by['current'].verdict == race.REFERENCE and by['twin'].verdict == race.NOISE_RULER
    assert 'side is ahead of current by 6.0 points' in v.text and 'seed 1234' in v.text and 'one race' in v.text


def test_verdict_twin_sets_the_ruler_and_close_names_no_winner(tmp_path):
    run = _race_run(tmp_path, {'current': _halves(0, 50), 'side': _halves(0, 54.5), 'twin': _halves(0, 45)})
    v = race.race_verdict(run)
    assert v.ruler == pytest.approx(5.0) and v.ruler_from_twin
    assert [r.verdict for r in v.racers if r.name == 'side'] == [race.CLOSE]
    assert 'Too close to call' in v.text and 'ahead' not in v.text.replace('is ahead (or behind)', '')
    assert 'seed 1234' in v.text


def test_verdict_behind_without_twin_and_first_row_reference(tmp_path):
    run = _race_run(tmp_path, {'a': _halves(0, 60), 'b': _halves(0, 52)}, names=('a', 'b'), seed=1234)
    v = race.race_verdict(run)
    assert v.reference == 'a' and v.ruler == 4.0 and v.next_seed == 42
    assert [r.verdict for r in v.racers] == [race.REFERENCE, race.BEHIND]
    assert 'No twin row' in v.text and 'b is behind a by 8.0 points' in v.text


def test_verdict_running_race_without_enough_probes(tmp_path):
    run = _race_run(tmp_path, {'current': [(500, 40), (1000, 45)], 'side': [(500, 41)]}, done=False)
    v = race.race_verdict(run)
    by = {r.name: r for r in v.racers}
    assert by['current'].mean == 45 and by['side'].verdict == race.NOT_ENOUGH and by['twin'].verdict == race.NOT_ENOUGH
    assert 'still running' in v.text and 'Not enough probes yet for side' in v.text
    assert 'twin row has no probe' in v.text
    run = _race_run(tmp_path, {'side': [(1500, 41)]}, done=False)
    v = race.race_verdict(run)
    assert 'Not enough probes yet: current has no probe' in v.text
    assert not any(r.verdict in (race.AHEAD, race.BEHIND, race.CLOSE) for r in v.racers)


def test_verdict_finished_race_with_a_row_that_left(tmp_path):
    run = _race_run(tmp_path, {'current': _halves(0, 50), 'side': [(500, 30)], 'twin': _halves(0, 51)})
    v = race.race_verdict(run)
    assert [r.verdict for r in v.racers if r.name == 'side'] == [race.LEFT]
    assert 'side left the race' in v.text and 'Not enough probes' not in v.text


def test_verdict_needs_named_rows():
    from pathlib import Path
    # the stock fixture has a race record ({'winner': 'a'}) but no rows to compare
    run = load_run(Path(__file__).resolve().parent / 'fixtures' / 'run')
    assert race.race_verdict(run) is None


def test_automagic_under_isolation_is_refused(knowledge):
    _dispute(knowledge, 'optimizer', 'adamw8bit', _side('am', optimizer='automagic3', learning_rate=1e-4))
    rec = recommend(knowledge, 'krea2', None, Goals())
    assert rec.config()['isolation'] is True  # the wizard turns it on with a trigger
    with pytest.raises(ValueError, match='Isolation on.*AdamW'):
        race.race_rows(knowledge, rec, 'optimizer')
    rec.choices['isolation'].value = False  # turned off on the page
    assert race.race_rows(knowledge, rec, 'optimizer', twin=False)[1]['optimizer'] == 'automagic3'
    cfg = _cfg(knowledge, isolation=True)
    with pytest.raises(ValueError, match='AdamW'):
        race.race_config(cfg, [{'name': 'current'}, {'name': 'am', 'optimizer': 'keel'}])
    for safe in ({'isolation_keep_optimizer': True}, {'isolation': False}):
        race.race_config(_cfg(knowledge, **{'isolation': True, **safe}),
                         [{'name': 'current'}, {'name': 'am', 'optimizer': 'keel'}])
    race.race_config(cfg, [{'name': 'current'}, {'name': 'am', 'optimizer': 'keel', 'dop_weight': 0.0}])


def test_verdict_not_a_race(tmp_path):
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump({'job_name': 'plain', 'steps': 1000}), encoding='utf-8')
    (tmp_path / 'likeness.jsonl').write_text(json.dumps({'step': 500, 'combined_norm_ema': 40}), encoding='utf-8')
    assert race.race_verdict(load_run(tmp_path)) is None


def test_verdict_dropped_row_is_never_ahead(tmp_path):
    _race_run(tmp_path, {'current': _halves(0, 50), 'side': [(500, 30), (1000, 60)], 'twin': _halves(0, 51)})
    (tmp_path / 'status.json').write_text(json.dumps({'done': True, 'race': {'dropped': {'side': 1000}}}),
                                          encoding='utf-8')
    v = race.race_verdict(load_run(tmp_path))
    assert [r.verdict for r in v.racers if r.name == 'side'] == [race.LEFT]


def test_verdict_running_race_compares_the_steps_every_row_reached(tmp_path):
    run = _race_run(tmp_path, {'current': [(1000, 50), (1500, 70)], 'side': [(1000, 55)]}, names=('current', 'side'),
                    done=False)
    by = {r.name: r for r in race.race_verdict(run).racers}
    assert by['current'].mean == 50 and by['side'].gap == pytest.approx(5.0) and by['side'].verdict == race.AHEAD


def test_race_config_turns_drift_drops_off():
    cfg = {'steps': 2000, 'probe_every': 200, 'face_refs': ['F:/refs'], 'race_drop_drift': 0.5}
    out, _ = race.race_config(cfg, [{'name': 'current'}, {'name': 'side', 'learning_rate': 2e-4}])
    assert out['race_drop_drift'] == 0.0 and out['race_drop_lowest'] is False


def test_verdict_rows_the_trainer_lists_as_finished_did_not_leave(tmp_path):
    # the trainer's real record after a no-drop race: rows that trained all their steps sit in dropped AND finished
    _race_run(tmp_path, {'current': _halves(0, 50), 'side': _halves(0, 60), 'twin': _halves(0, 51)})
    state = {'dropped': {'current': 2, 'side': 2}, 'finished': ['current', 'side'], 'drifted': []}
    (tmp_path / 'status.json').write_text(json.dumps({'done': True, 'race': state}), encoding='utf-8')
    by = {r.name: r for r in race.race_verdict(load_run(tmp_path)).racers}
    assert by['current'].verdict == race.REFERENCE and by['side'].verdict == race.AHEAD


def test_verdict_counts_the_last_rows_probes_under_the_runs_own_names(tmp_path):
    # the trainer's real record (Klein race 2026-12-14): the last row left trains on under the run's own names, so its
    # final probes carry no racer; they are that row's, and earlier unlabelled probes are not
    _race_run(tmp_path, {'current': _halves(0, 50), 'twin': _halves(0, 51), 'side': [(500, 0), (900, 0), (1000, 54), (1500, 54)],
                         '': [(0, 99), (2000, 66)]})
    state = {'dropped': {'current': 4, 'twin': 4}, 'finished': ['current', 'twin'], 'alive': ['side'], 'drifted': []}
    (tmp_path / 'status.json').write_text(json.dumps({'done': True, 'race': state}), encoding='utf-8')
    by = {r.name: r for r in race.race_verdict(load_run(tmp_path)).racers}
    assert by['side'].probes == 3 and by['side'].mean == pytest.approx(58.0) and by['side'].verdict == race.AHEAD
    assert by['current'].probes == 3 and by['current'].mean == pytest.approx(50.0)
