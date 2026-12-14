from datetime import date

from rulz_optimizer.gaps import Gap, all_gaps, model_gaps
from rulz_optimizer.knowledge import load

TODAY = date(2026, 12, 13)
KINDS = ['guess', 'reported', 'disputed', 'old_source', 'no_measured', 'open_question']


def write_kb(root, models):
    (root / 'models').mkdir(parents=True, exist_ok=True)
    (root / 'general.yaml').write_text('symptoms: []\n', encoding='utf-8')
    for model_id, text in models.items():
        (root / 'models' / f'{model_id}.yaml').write_text(text, encoding='utf-8')
    return load(root)


def model_yaml(model_id, name=None, base='{}', rest=''):
    return f"""id: {model_id}
name: {name or 'Name ' + model_id}
kind: image
updated: 2026-11-16
summary: Test.
steps: {{epochs: 1}}
base: {base}
{rest}
"""


def one_model(tmp_path, model_id='m1', **kwargs):
    k = write_kb(tmp_path, {model_id: model_yaml(model_id, **kwargs)})
    return k, model_gaps(k, model_id, TODAY)


def test_each_gap_kind_with_texts(tmp_path):
    base = ('{lora_rank: {value: 16, confidence: GUESS}, learning_rate: {value: 0.0001, confidence: REP}, '
            'alpha: {value: 1, confidence: DISP}, network: {value: lora, confidence: MEAS}}')
    rest = """adjust:
  - id: tiny_dataset
    when: {images_max: 15}
    set: {learning_rate: {value: 0.00005, confidence: REP}}
sources:
  test: {where: Test run, date: '2026-12', people: 1}
"""
    _, gaps = one_model(tmp_path, base=base, rest=rest)
    assert [g.kind for g in gaps.gaps] == ['guess', 'reported', 'reported', 'disputed']
    assert gaps.gaps[0] == Gap('guess', 'lora_rank',
                               'lora_rank (base): Guess, no evidence. A test run would settle it.')
    assert gaps.gaps[1] == Gap('reported', 'learning_rate', 'learning_rate (base): one source only.')
    assert gaps.gaps[2] == Gap('reported', 'learning_rate', 'learning_rate (rule tiny_dataset): one source only.')
    assert gaps.gaps[3] == Gap('disputed', 'alpha', 'alpha (base): sources disagree.')
    assert gaps.counts == {'guess': 1, 'reported': 2, 'disputed': 1, 'old_source': 0, 'no_measured': 0,
                           'open_question': 0}
    assert gaps.settings == 4
    assert gaps.measured == 1
    assert gaps.newest_source == '2026-12'


def test_old_source_boundary_and_date_forms(tmp_path):
    rest = """sources:
  old: {where: Old paper, date: '2026-05'}
  month: {date: '2026-06'}
  day_old: {where: Day, date: '2026-06-12'}
  boundary_str: {where: Edge, date: '2026-06-13'}
  boundary_obj: {where: Edge object, date: 2026-06-13}
  stamp: {where: Stamp, date: 2026-06-01 10:00:00}
  bad: {where: Bad, date: soon}
  missing: {where: No date}
  fresh: {where: Fresh, date: '2026-12-01'}
"""
    _, gaps = one_model(tmp_path, rest=rest)
    old = [g for g in gaps.gaps if g.kind == 'old_source']
    assert [g.key for g in old] == ['old', 'month', 'day_old', 'stamp']
    assert old[0].text == 'Old paper (2026-05) is more than 6 months old.'
    assert old[1].text == 'month (2026-06) is more than 6 months old.'
    assert old[3].text == 'Stamp (2026-06-01) is more than 6 months old.'
    assert gaps.counts['old_source'] == 4
    assert gaps.newest_source == '2026-12-01'


def test_no_measured_present_and_absent(tmp_path):
    guess = '{lora_rank: {value: 16, confidence: GUESS}}'
    _, gaps = one_model(tmp_path, base=guess)
    assert [g.kind for g in gaps.gaps] == ['guess', 'no_measured']
    assert gaps.gaps[1].text == 'Nothing on this model is measured in our own runs yet.'
    _, gaps = one_model(tmp_path, base='{lora_rank: {value: 16, confidence: MEAS}}')
    assert gaps.counts['no_measured'] == 0
    _, gaps = one_model(tmp_path, base=guess, rest="facts:\n  - {text: Seen in run, confidence: MEAS}\n")
    assert gaps.counts['no_measured'] == 0
    assert gaps.measured == 1


def test_open_questions_and_gap_order(tmp_path):
    rest = """sources:
  old: {where: Old, date: '2026-01'}
open_questions:
  - Is rank 16 enough?
  - Does 1e-4 overcook?
"""
    _, gaps = one_model(tmp_path, base='{lora_rank: {value: 16, confidence: GUESS}}', rest=rest)
    assert [g.kind for g in gaps.gaps] == ['guess', 'old_source', 'no_measured', 'open_question', 'open_question']
    assert gaps.gaps[-2].text == 'Is rank 16 enough?'
    assert gaps.gaps[-1].text == 'Does 1e-4 overcook?'


def test_counts_all_zero_when_nothing_to_say(tmp_path):
    _, gaps = one_model(tmp_path, base='{lora_rank: {value: 16, confidence: MEAS}}')
    assert gaps.gaps == []
    assert gaps.counts == {kind: 0 for kind in KINDS}
    assert gaps.newest_source is None


def test_empty_model_has_no_measured_gap_and_zero_counts(tmp_path):
    _, gaps = one_model(tmp_path)
    assert gaps.settings == 0 and gaps.measured == 0
    assert gaps.counts == {**{kind: 0 for kind in KINDS}, 'no_measured': 1}


def test_all_gaps_ordering(tmp_path):
    k = write_kb(tmp_path, {
        'z1': model_yaml('z1', name='Alpha model', base='{a: {value: 1, confidence: GUESS}, b: {value: 1, confidence: GUESS}}'),
        'a1': model_yaml('a1', name='Zed model', base='{a: {value: 1, confidence: GUESS}, b: {value: 1, confidence: GUESS}}'),
        'm1': model_yaml('m1', name='Mid', base='{a: {value: 1, confidence: REP}}'),
        'n1': model_yaml('n1', name='Nothing', base='{a: {value: 1, confidence: MEAS}}'),
    })
    result = all_gaps(k, TODAY)
    assert [g.model_id for g in result] == ['z1', 'a1', 'm1', 'n1']


def test_odd_data_does_not_raise(tmp_path):
    rest = """facts:
  - just a string
  - 42
sources: {bad: plain text}
open_questions: [42, '']
adjust:
  - id: odd
    when: {images_max: 3}
    set: {lora_rank: {value: 8, confidence: GUESS}}
"""
    k, gaps = one_model(tmp_path, base='{}', rest=rest)
    assert gaps.counts['open_question'] == 0
    assert gaps.counts['old_source'] == 0
    assert gaps.counts['guess'] == 1
    assert gaps.gaps[0].text == 'lora_rank (rule odd): Guess, no evidence. A test run would settle it.'
    assert len(all_gaps(k, TODAY)) == 1


def test_all_gaps_runs_on_real_knowledge():
    result = all_gaps(load(), TODAY)
    assert len(result) == len(load().models)
    assert all(set(g.counts) == set(KINDS) for g in result)


def test_steps_entry_counts_like_a_setting(tmp_path):
    """The step count is its own entry (steps:), beside base and the rules: its confidence counts too."""
    text = model_yaml('m1').replace('steps: {epochs: 1}', 'steps: {epochs: 1, why: x, confidence: GUESS}')
    k = write_kb(tmp_path / 'a', {'m1': text})
    g = model_gaps(k, 'm1', TODAY)
    assert Gap('guess', 'steps', 'steps (step count): Guess, no evidence. A test run would settle it.') in g.gaps
    assert g.counts['guess'] == 1 and g.settings == 1
    text = model_yaml('m1').replace('steps: {epochs: 1}', 'steps: {epochs: 1, why: x, confidence: MEAS}')
    g = model_gaps(write_kb(tmp_path / 'b', {'m1': text}), 'm1', TODAY)
    assert g.measured == 1 and g.counts['no_measured'] == 0
